"""In-flight calibration from catalog stars: the cross-dispersion profile and the response correction."""
from __future__ import annotations

import json
import logging
import os
import shutil
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
from astropy.table import Table
from scipy.ndimage import gaussian_filter1d

from . import flatfix, kernels, profiles, sources
from .config import WAVE_RANGE, Config
from .geometry import Response

log = logging.getLogger(__name__)
FOCUS = "2026-10-18"   # day of the focus change: the general profile uses later exposures


def _stars(folder: Path, snr: float = 150.0, contam: float = 0.03) -> tuple | None:
    """Clean stars of one product: unsaturated, bright, with little modeled contamination."""
    meta = json.loads((folder / "meta.json").read_text())
    t, r = Table.read(folder / "sources.fits"), np.load(folder / "rows.npz")
    rows = {k: r[k] for k in r.files}
    pick = []
    for i in np.flatnonzero((np.asarray(t["star"])) & ~np.asarray(t["sat"]) & (np.asarray(t["snr"]) > snr)):
        s = slice(rows["start"][i], rows["start"][i + 1])
        o = rows["own"][s]
        if s.stop - s.start > 100 and np.nansum(abs(rows["contam"][s])) < contam * np.nansum(o):
            pick.append(i)
    return (meta, t, rows, pick) if pick else None


def _psf_samples(folder: Path) -> tuple[np.ndarray, np.ndarray] | None:
    got = _stars(folder)
    if got is None:
        return None
    dx, val = [], []
    _, t, rows, pick = got
    lib = profiles.used(rows)
    axis = profiles.STEP * (np.arange(lib.shape[1]) - lib.shape[1] // 2)
    res = np.load(folder / "residual.npy")
    for i in pick[:12]:
        s = slice(rows["start"][i], rows["start"][i + 1])
        y, x, own = rows["y"][s], rows["x"][s].astype(float), rows["own"][s].astype(float)
        sub = own > 0.3 * np.nanmax(own)
        y, x, own = y[sub][::3], x[sub][::3], own[sub][::3]
        c = np.rint(x).astype(int)[:, None] + np.arange(-29, 30)
        ok = (c >= 0) & (c < 4088)
        d = c - x[:, None]
        v = np.asarray(res[y[:, None], np.clip(c, 0, 4087)], float) / own[:, None] + np.interp(d, axis, lib[t["kind"][i]])
        dx.append(d[ok])
        val.append(v[ok])
    return np.concatenate(dx), np.concatenate(val)


def measure_psf(folders: list[Path], element: str, nproc: int = 3, wings: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    """Median pixel value over row rate as a function of the distance to the trace, for clean stars."""
    with ProcessPoolExecutor(nproc) as ex:
        got = [g for g in ex.map(_psf_samples, folders) if g is not None]
    if not got:
        raise ValueError(f"no clean {element} stars in {len(folders)} products")
    dx, val = zip(*got, strict=True)
    dx, val = np.concatenate(dx), np.concatenate(val)
    good = np.isfinite(val)
    dx, val = dx[good], val[good]
    k = np.rint((dx + profiles.HALF) / profiles.STEP).astype(int)
    order = np.argsort(k)
    cuts = np.searchsorted(k[order], np.arange(len(profiles.GRID) + 1))
    p = np.array([np.median(val[order[a:b]]) if b - a > 10 else np.nan for a, b in zip(cuts[:-1], cuts[1:], strict=True)])
    p = np.interp(profiles.GRID, profiles.GRID[np.isfinite(p)], p[np.isfinite(p)])
    p = np.where(abs(profiles.GRID) > 5, gaussian_filter1d(p, 8), gaussian_filter1d(p, 1))
    p = np.maximum(0.5 * (p + p[::-1]), 0)
    if wings is not None:
        return profiles.with_wings(p, *wings)
    return p / (p.sum() * profiles.STEP)


#: Distances (px) between which the wings are averaged.
RINGS = np.array([3, 4, 5, 6.5, 8, 10, 12, 14.5, 17, 20, 23, 26, 29, 33, 37, 42, 48, 55])


def _wing_samples(folder: Path) -> list[np.ndarray]:
    """Per star of 14.5 to 17 mag: median light per pixel over the star's rate in each ring, clear of other sources."""
    t, q = Table.read(folder / "sources.fits"), np.load(folder / "rows.npz")
    rows = {k: q[k] for k in q.files}
    res, lib = np.load(folder / "residual.npy").astype(np.float32), profiles.used(rows)
    axis = profiles.STEP * (np.arange(lib.shape[1]) - lib.shape[1] // 2)
    x, own, kind = rows["x"].astype(float), rows["own"].astype(float), np.asarray(t["kind"], np.int32)
    model = np.zeros_like(res)
    kernels.add(model, rows["start"], rows["y"], x, own, kind, rows["half"], lib)
    out = []
    for i in np.flatnonzero(np.asarray(t["star"]) & (t["mag"] > 14.5) & (t["mag"] < 17)):
        s = slice(rows["start"][i], rows["start"][i + 1])
        o = own[s]
        # grism traces have about 900 rows, prism traces a few hundred with a peaked response
        k = o > 0.35 * np.nanmax(o) if s.stop - s.start > 60 else np.zeros(0, bool)
        if k.sum() < 30:
            continue
        step = 2 if k.sum() > 200 else 1
        y, xx, o = rows["y"][s][k][::step], x[s][k][::step], o[k][::step]
        if xx.min() < 58 or xx.max() > 4029:
            continue
        c = np.rint(xx).astype(int)[:, None] + np.arange(-56, 57)
        d = c - xx[:, None]
        mine = o[:, None] * np.interp(d, axis, lib[kind[i]], left=0, right=0) * (abs(d) <= rows["half"][i] + 0.5)
        left, others = res[y[:, None], c] + mine, model[y[:, None], c] - mine
        clear = np.isfinite(left) & (abs(others) < np.maximum(0.004 * o[:, None], 0.01))
        v = np.full(len(RINGS) - 1, np.nan)
        for j, (a, b) in enumerate(zip(RINGS[:-1], RINGS[1:], strict=True)):
            g = clear & (abs(d) >= a) & (abs(d) < b)
            if g.sum() > 40:
                v[j] = np.median((left / o[:, None])[g])
        out.append(v)
    return out


def measure_wings(folders: list[Path], nproc: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Distance (px) and light per pixel of the wings of a point source, in units of its rate per row."""
    with ProcessPoolExecutor(nproc) as ex:
        v = np.array([x for got in ex.map(_wing_samples, folders) for x in got])
    if len(v) < 20:
        raise ValueError(f"only {len(v)} stars for the wings")
    level = np.nanmedian(v, axis=0)
    log.info("wings from %d stars, light per pixel over the row rate x 1000: %s", len(v),
             ", ".join(f"{a:g}-{b:g} px {1e3 * x:.2f}" for a, b, x in zip(RINGS[:-1], RINGS[1:], level, strict=True)))
    return np.sqrt(RINGS[:-1] * RINGS[1:]), level


def star_sed(flux: np.ndarray, pivot: np.ndarray, wave: np.ndarray) -> np.ndarray:
    """f_lambda (erg/s/cm2/A) of a star from its photometry (nJy): the model star that fits the bands best, bent to meet every band.

    A straight line between the bands misses the hump of cool stars at 1.6 um and the drop below 0.9 um.
    """
    d = _models()
    names = {v: k for k, v in sources.PIVOT.items()}
    ok = np.isfinite(flux) & (flux > 0) & np.array([names[int(v)] in d for v in pivot])
    if ok.sum() < 2:
        return np.full(len(wave), np.nan)
    band = np.array([d[names[int(v)]] for v in pivot[ok]])                # synthetic f_nu [band, model]
    y = np.log(flux[ok].astype(float))[:, None] - np.log(band)
    best = int(np.argmin(((y - y.mean(0)) ** 2).sum(0)))
    order = np.argsort(pivot[ok])
    bend = np.exp(np.interp(wave, pivot[ok][order], y[order, best]))
    return bend * np.interp(wave, d["wave"], d["flux"][best]) * 1e-32 * 2.99792458e18 / 14000.0**2


@cache
def _models() -> dict[str, np.ndarray]:
    """BT-Settl stars of 2600 to 7000 K (log g 4.5) from 0.6 to 2.05 um, f_lambda, and their f_nu in the Roman bands."""
    return dict(np.load(Path(__file__).parent / "data" / "star_models.npz"))


def profile_path(cfg: Config, element: str, program: int, day: str) -> Path:
    """Point-source profile of the exposures of a program on one day (yyyy-mm-dd), or the general one when none was measured.

    Stars were 25 to 30% broader before the focus change of 2026-10-18, and twice as broad in program 1028 on 2026-11-05. One
    profile for all dates lost 10 to 30% of the flux of those exposures.
    """
    own = cfg.calib / f"psf_{element}_{int(program):05d}_{day}.npz"
    return own if own.exists() else cfg.psf(element)


def star_curves(cfg: Config, folder: Path, day: str, snr: float = 100.0) -> list[dict]:
    """Rate over the CRDS response and the star's own SED along the wavelength, for the clean stars of one product.

    The rate is measured as in :func:`romanspec.extract.single`: same profile, width and weights.
    """
    got = _stars(folder, snr, 0.05)
    if got is None:
        return []
    meta, t, rows, pick = got
    if meta["catalog"] != sources.fingerprint(cfg, meta["field"]):   # other source numbers
        return []
    element = meta["element"]
    cat = sources.load(cfg, meta["field"])
    number = {int(i): n for n, i in enumerate(cat["id"])}
    base = Response(cfg, element, meta["sca"], corrected=False)
    table = profiles.load(profile_path(cfg, element, int(folder.name[1:6]), day))[:1]
    old, grid = profiles.used(rows), np.linspace(*WAVE_RANGE[element], NBIN + 1)
    res, err = (np.load(folder / f"{n}.npy") for n in ("residual", "error"))
    out = []
    for i in pick:
        n = number.get(int(t["id"][i]))
        if n is None:
            continue
        s = slice(rows["start"][i], rows["start"][i + 1])
        y, x = rows["y"][s], rows["x"][s].astype(float)
        lo, hi, y0 = max(0, int(x.min()) - 82), min(4088, int(x.max()) + 83), int(y[0])
        r, e = (np.array(v[y0:y[-1] + 1, lo:hi], np.float32) for v in (res, err))
        iv = np.where(np.isfinite(r) & (e > 0), 1 / np.maximum(e, 1e-6) ** 2, 0).astype(np.float32)
        r, one = np.nan_to_num(r), (np.array([0, len(y)]), (y - y0).astype(np.int32), x - lo)
        star = np.zeros_like(r)
        kernels.add(star, *one, rows["own"][s].astype(float), np.array([t["kind"][i]], np.int32), rows["half"][i:i + 1], old)
        weights = iv * (1 + np.float32(meta["noise_slope"]) * np.maximum(star, 0))   # without the noise of the star itself, as in kernels.horne
        rate, w = kernels.horne(r + star, weights, *one, np.zeros(len(y)), np.zeros(1, np.int32), np.array([10]), table)
        wave, dwave = rows["wave"][s].astype(float), rows["dwave"][s].astype(float)
        crds = base(wave, dwave)
        expect = star_sed(cat["flux"][n], cat["pivot"], wave) * crds
        ok = (w > 0) & (crds > 0.01 * crds.max()) & np.isfinite(expect)
        if ok.sum() < 100:
            continue
        b = np.digitize(wave[ok], grid) - 1
        num, den, k, row, column = (np.bincount(b, v, NBIN + 1)[:NBIN] for v in (rate[ok], expect[ok], None, y[ok].astype(float), x[ok]))
        curve = np.where(k > 1, num / np.where(den > 0, den, 1), np.nan)
        place = [np.where(k > 1, v / np.maximum(k, 1), np.nan) for v in (row, column)]
        out.append({"curve": curve.astype(np.float32), "sca": meta["sca"], "id": int(t["id"][i]), "field": meta["field"], "mag": float(t["mag"][i]),
                    "x": float(x.mean()), "y": float(y.mean()), "program": int(folder.name[1:6]), "day": day, "element": element,
                    "row": place[0].astype(np.float32), "column": place[1].astype(np.float32)})
    return out


#: Wavelength bins of the response, and stars that a detector needs for a curve of its own.
NBIN, NSTAR = 80, 60
#: Where the curve of a detector follows every bin instead of 3 to either side (Angstrom): outside these limits the band edges lie at a different
#: wavelength on each detector. Smoothed there, the grism was 25% low on detector 9 and 10% high on detector 1 at 1.9 um (2026-12-24).
EDGES = {"grism": (10600.0, 18000.0), "prism": (8300.0, 16900.0)}
#: Wavelength windows for the smooth flat, and the cells per detector side whose medians are fitted.
WINDOWS = {"grism": np.linspace(10500, 18500, 9), "prism": np.linspace(8300, 17500, 8)}
NCELL = 10


def fit_flat(curves: np.ndarray, row: np.ndarray, column: np.ndarray, sca: np.ndarray, star: np.ndarray, element: str) -> np.ndarray:
    """Coefficients ``[detector, term]`` of :func:`flatfix.terms`: how the flux of a star changes with its place on a detector.

    Only stars with four or more spectra count, each against its own median per wavelength window: errors of the catalog drop out. ``star``
    is a number per star. Every wavelength of a spectrum counts at the pixel where it falls.
    """
    grid = np.linspace(*WAVE_RANGE[element], NBIN + 1)
    mid, edges = 0.5 * (grid[1:] + grid[:-1]), WINDOWS[element]
    pick = [(mid > a) & (mid < b) for a, b in zip(edges[:-1], edges[1:], strict=True)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        common = np.array([np.nanmedian(curves[sca == s], axis=0) if (sca == s).any() else np.full(NBIN, np.nan) for s in range(1, 19)])
        value, y, x = (np.stack([f(v[:, k], axis=1) for k in pick], 1) for f, v in
                       ((np.nanmedian, curves / common[sca - 1]), (np.nanmean, row), (np.nanmean, column)))
        value = np.log(np.clip(value, 0.3, 3))
        order = np.argsort(star, kind="stable")
        cut = np.flatnonzero(np.diff(star[order])) + 1
        for group in np.split(order, cut):
            value[group] = value[group] - np.nanmedian(value[group], axis=0) if len(group) > 3 else np.nan
    out = np.zeros((18, flatfix.terms(0.0, 0.0).shape[-1]))
    for s in range(1, 19):
        mine = sca == s
        level, weight, place, window = [], [], [], []
        for j in range(len(pick)):
            ok = mine & np.isfinite(value[:, j]) & np.isfinite(x[:, j])
            cell = (x[ok, j] * NCELL // 4088).astype(int) * NCELL + (y[ok, j] * NCELL // 4088).astype(int)
            v, px, py = value[ok, j], x[ok, j], y[ok, j]
            o = np.argsort(cell)
            for g in np.split(o, np.flatnonzero(np.diff(cell[o])) + 1):
                if len(g) >= 12:
                    m = np.median(v[g])
                    level.append(m)
                    weight.append(1 / np.hypot(1.25 * 1.4826 * np.median(abs(v[g] - m)) / np.sqrt(len(g)), 0.003))
                    place.append((px[g].mean(), py[g].mean()))
                    window.append(j)
        if len(level) < 60:
            log.warning("%s detector %d: only %d places with stars, no smooth flat", element, s, len(level))
            continue
        w = np.array(weight)[:, None]
        a = np.hstack([np.eye(len(pick))[window], flatfix.terms(*np.array(place).T)]) * w
        ridge = np.diag([1e-6] * len(pick) + [1e-3] * out.shape[1])
        out[s - 1] = np.linalg.solve(a.T @ a + ridge, a.T @ (np.array(level) * w[:, 0]))[len(pick):]
    return out


def without_flat(curves: np.ndarray, row: np.ndarray, column: np.ndarray, sca: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    """Star curves divided by the smooth flat at the pixels where each wavelength falls."""
    return curves / np.exp(np.einsum("sbt,st->sb", flatfix.terms(column, row), coefficients[sca - 1])).astype(np.float32)


def fit_response(curves: np.ndarray, sca: np.ndarray, element: str) -> dict[str, np.ndarray]:
    """Correction to the CRDS response, one smooth curve per detector: medians over stars, each star counted once with its level.

    A curve is the common shape times a smooth ratio to it, so that a detector with few stars at one end follows the others there.
    """
    grid = np.linspace(*WAVE_RANGE[element], NBIN + 1)
    mid = 0.5 * (grid[1:] + grid[:-1])
    core = (mid > np.percentile(mid, 35)) & (mid < np.percentile(mid, 70))
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        level = np.nanmedian(curves[:, core], axis=1)
        shape = np.nanmedian(curves / level[:, None], axis=0)
        ok = np.isfinite(shape) & (np.isfinite(curves).sum(0) > 0.2 * len(curves))
        shape = np.interp(mid, mid[ok], gaussian_filter1d(shape[ok], 0.7))
        out = np.empty((18, NBIN))
        for s in range(1, 19):
            mine = curves[sca == s]
            if len(mine) < NSTAR:
                out[s - 1] = shape * (np.nanmedian(level[sca == s]) if len(mine) > 3 else np.nanmedian(level))
                continue
            ratio = np.nanmedian(mine / shape, axis=0)
            good = np.isfinite(ratio) & (np.isfinite(mine).sum(0) > max(20, 0.2 * len(mine)))
            inner, outer = (gaussian_filter1d(ratio[good], n, mode="nearest") for n in (3, 0.7))
            near = np.clip(np.maximum(EDGES[element][0] - mid[good], mid[good] - EDGES[element][1]) / 400, 0, 1)
            out[s - 1] = shape * np.interp(mid, mid[good], inner * (1 - near) + outer * near)
    return {"wave": mid, "curve": out, "shape": shape, "scale": np.nanmedian(out[:, core] / shape[core], axis=1), "n": np.bincount(sca, minlength=19)[1:]}


def _curves(args: tuple) -> list[dict]:
    return star_curves(*args)


def products(cfg: Config, element: str) -> tuple[list[Path], dict[str, str]]:
    """Finished products to calibrate on, and the day of every image: those of the run, or of the latest run that has any."""
    index = Table.read(cfg.index)
    day = {str(s): str(d)[:10] for s, d in zip(index["stem"], index["start"], strict=True)}
    for source in (cfg.work / f"detectors{cfg.run}", *sorted(cfg.work.glob("detectors*"), reverse=True)):
        folders = [p.parent for p in sorted(source.glob(f"*/*_{element}/meta.json"))]
        if folders:
            log.info("%s: calibrating run %s on %d products in %s", element, cfg.run, len(folders), source)
            return folders, day
    raise ValueError(f"no finished {element} products under {cfg.work}")


def _pick(v: list, n: int) -> list:
    return [v[i] for i in np.random.default_rng(0).permutation(len(v))[:n]]


def measure_profiles(cfg: Config, element: str, nproc: int = 3, nmax: int = 144) -> None:
    """One profile per program and day (up to 72 products each) and a general one from the days after the focus change."""
    folders, day = products(cfg, element)
    out = own_folder(cfg)
    late = [f for f in folders if day[f.name] > FOCUS] or folders
    wings = measure_wings(_pick(late, nmax // 3), nproc)
    np.savez(out / f"psf_{element}.npz", psf=measure_psf(_pick(late, nmax), element, nproc, wings))
    groups: dict[tuple[str, str], list[Path]] = {}
    for f in folders:
        groups.setdefault((f.name[1:6], day[f.name]), []).append(f)
    for (program, d), v in groups.items():
        if len(v) < 18:
            continue
        try:
            psf = measure_psf(_pick(v, 72), element, nproc, wings)
        except ValueError as e:
            log.warning("no profile of its own for %s %s %s: %s", element, program, d, e)
            continue
        np.savez(out / f"psf_{element}_{program}_{d}.npz", psf=psf)
        log.info("%s %s %s: half of the light within %.2f px", element, program, d, np.interp(0.75, np.cumsum(psf) * profiles.STEP, profiles.GRID))


def own_folder(cfg: Config) -> Path:
    """Folder that a calibration is written to. A first one starts as a copy of the calibration of the package, which is never written to."""
    out = cfg.calib_own
    if not out.exists():
        used = cfg.calib
        out.mkdir(parents=True)
        for f in used.iterdir() if used != out else ():
            if f.suffix in (".npz", ".ecsv"):
                shutil.copy2(f, out / f.name)
    return out


def _write(path: Path, **arrays: np.ndarray) -> None:
    """Replace a calibration file in one step. The folder of a new run starts as links to the one before: those are replaced, not followed."""
    part = path.with_name(f".{path.stem}.{os.getpid()}.npz")
    np.savez(part, **arrays)
    part.replace(path)


def calibrate(cfg: Config, element: str, nproc: int = 3, nmax: int = 144, response_only: bool = False) -> None:
    """Measure the profiles, then the smooth flat and the response on up to ``nmax`` products per detector, and write ``cfg.calib``.

    The products may have been made with another calibration: the light of each star is taken from the image again. Only products made
    with the catalog in use count. ``response_only`` keeps profiles and flat: after an imaging release with other star fluxes (v3.3 had
    stars 10% too faint, and all spectra followed, 2026-12-25).
    """
    own_folder(cfg)
    if not response_only:
        measure_profiles(cfg, element, nproc)
    folders, day = products(cfg, element)
    jobs = [(cfg, f, day[f.name]) for s in range(1, 19) for f in _pick([f for f in folders if f"_wfi{s:02d}_" in f.name], nmax)]
    with ProcessPoolExecutor(nproc) as ex:
        got = [c for v in ex.map(_curves, jobs, chunksize=4) for c in v]
    curves, row, column, sca = (np.array([c[n] for c in got]) for n in ("curve", "row", "column", "sca"))
    field, mag = (np.array([c[n] for c in got]) for n in ("field", "mag"))
    if response_only:
        flat = np.load(flatfix.flat_path(cfg, element))["coefficients"]
    else:
        flat = fit_flat(curves, row, column, sca, np.unique([f"{c['field']}_{c['id']}" for c in got], return_inverse=True)[1], element)
        _write(flatfix.flat_path(cfg, element), coefficients=flat)
    curves = without_flat(curves, row, column, sca, flat)
    r = fit_response(curves, sca, element)
    _write(cfg.response(element), **r)
    log.info("%s response: %d star spectra, level per detector %.3f to %.3f", element, len(got), r["scale"].min(), r["scale"].max())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        level = np.nanmedian(curves / r["curve"][sca - 1], axis=1)
    for f in np.unique(field):
        log.info("%s %s: level by magnitude %s", element, f, "  ".join(
            f"{a} {np.nanmedian(level[k]):.3f} ({k.sum()})" for a in range(16, 23) if (k := (field == f) & (np.floor(mag) == a)).sum() > 30))
