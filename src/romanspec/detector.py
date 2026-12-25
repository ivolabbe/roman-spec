"""Reduction of one L2 detector image: sky, trace alignment and a contamination model of every catalog source.

The product holds the residual image (data - sky - all source models) and each source's own model per row. An
extraction adds the own model of its target back, so any source is extracted with all others subtracted.
"""
from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO

import numpy as np
from astropy.table import Table
from roman_wfi_grizli.products import open_exposure
from scipy.ndimage import distance_transform_edt, median_filter, zoom

from . import calibrate, flatfix, kernels, orders, profiles, register, sources
from .config import Config
from .geometry import NPIX, Geometry, Response, residual_basis, rows_from_samples

log = logging.getLogger(__name__)
#: Flag JUMP_DET. In unguided exposures the ramp fit takes a drifting star for a cosmic ray and flags its whole trace: without those pixels
#: stars of 16 to 17 mag came out 26 times too bright, with them 1.00 (program 1042, prism). They are kept on the traces. Off the
#: traces they are cosmic rays. They have no part in the noise model (:class:`Noise`).
JUMP = 4
MAG_LIMIT = {"grism": 23.5, "prism": 24.5}   # faintest source in the contamination model
MESH = 64                                    # px, sky mesh


class Outside(ValueError):
    """The image has nothing to reduce: no release catalog covers it, or no trace of a source falls on it. Not a failure."""


def replace(path: Path, write: Callable[[BinaryIO], object]) -> None:
    """Write a file beside ``path`` and rename it: a reader has the old file or the new one, never a half-written one."""
    part = path.with_name(f".{path.name}.{os.getpid()}")
    with part.open("wb") as f:
        write(f)
        f.flush()
        os.fsync(f.fileno())   # on the file servers before it has its name: another node saw an empty rows.npz seconds after the rename (2026-12-25)
    part.rename(path)


def sky_model(image: np.ndarray, use: np.ndarray, mesh: tuple[int, int] = (MESH, MESH), smooth: tuple[int, int] = (5, 5)) -> np.ndarray:
    """Smooth sky: medians of the unmasked pixels per cell (rows, columns), holes filled from the nearest cell, median filter."""
    ny, nx = (NPIX // m + 1 for m in mesh)
    grid = np.full((ny, nx), np.nan)
    for j in range(ny):
        for i in range(nx):
            box = np.s_[j * mesh[0]:(j + 1) * mesh[0], i * mesh[1]:(i + 1) * mesh[1]]
            v = image[box][use[box]]
            if v.size > 0.1 * mesh[0] * mesh[1]:
                grid[j, i] = np.median(v)
    hole = ~np.isfinite(grid)
    if hole.all():
        raise ValueError("no sky pixels")
    near = distance_transform_edt(hole, return_distances=False, return_indices=True)
    grid = median_filter(grid[tuple(near)], smooth)
    full = zoom(np.pad(grid, 1, mode="edge"), mesh, order=1, grid_mode=True, mode="nearest")
    return full[mesh[0]:mesh[0] + NPIX, mesh[1]:mesh[1] + NPIX].astype(np.float32)


def glow_model(image: np.ndarray, use: np.ndarray) -> np.ndarray:
    """Sky on two scales: the smooth one, then what is left in cells of 128 rows (along the dispersion) by 32 columns.

    Glow of very bright stars varies by the pixel noise over 100 px, which the first grid cannot follow: it left errors of
    -0.4 to +1.4 times the noise, and the fit answered with zero flux for the galaxies there (A3128 wfi05, 2026-12-23).
    """
    sky = sky_model(image, use)
    return sky + sky_model(image - sky, use, (128, 32), (3, 1))


class Noise:
    """Pixel variance as a function of the expected signal instead of the measured one.

    The error plane of an L2 image is computed from each pixel's own counts: a pixel that fluctuates high gets a larger
    error and less weight, and every inverse-variance mean comes out low (-0.018 DN/s per row at empty positions of the
    A3128 grism images, -0.75 sigma after 18 exposures). Here ``err^2 = q (a + b signal)``: ``a`` and ``b`` are fitted over
    the image, and ``q``, the pixel's own quality (shorter ramps, noisy pixels), is taken at its measured signal, which
    removes the correlation; the variance is then evaluated at the modeled signal.

    ``fit``: pixels that define ``a`` and ``b``. Pixels flagged as jumps have shorter ramps and larger errors, and in a drifting exposure they
    are the bright ones: with them ``b`` came out up to 40% too steep and ``a`` negative, the correlation returned with the other sign,
    and sources of 22 to 24 mag came out 1 to 2% too bright in the prism and 8 to 44% in the grism (2026-12-24).
    """

    def __init__(self, data: np.ndarray, err: np.ndarray, good: np.ndarray, fit: np.ndarray | None = None) -> None:
        fit = good if fit is None else fit
        d, v = data[fit][::7], err[fit][::7].astype(float) ** 2
        cuts = np.quantile(d, np.concatenate((np.linspace(0.005, 0.95, 40), [0.98, 0.99, 0.995, 0.998, 0.9995])))
        k = np.digitize(d, cuts)
        x = np.array([np.median(d[k == i]) for i in range(1, len(cuts))])
        y = np.array([np.median(v[k == i]) for i in range(1, len(cuts))])
        self.b, self.a = np.polyfit(x, y, 1, w=1 / y)
        self.floor = 0.2 * float(np.median(y))
        self.quality = np.where(good, err.astype(float) ** 2 / self._expected(data), 1).astype(np.float32)

    def _expected(self, signal: np.ndarray) -> np.ndarray:
        return np.maximum(self.a + self.b * signal, self.floor)

    def slope(self, sky: float) -> float:
        """Variance per unit of signal, relative to the variance at the level of the sky."""
        return float(max(self.b, 0.0) / self._expected(np.array(sky)))

    def variance(self, signal: np.ndarray) -> np.ndarray:
        return (self.quality * self._expected(signal)).astype(np.float32)


def jumps(dq: np.ndarray) -> np.ndarray:
    """Pixels flagged as jumps; none where most of the image is flagged, because then the flag does not single out cosmic rays.

    r0104207001001019003_0001 (1042, prism) has it on 99% of all pixels, and its stars, lines and widths are right (flux 1.00 and 1.01): five of its
    images failed in every run with "no sky pixels", the others took their sky from 0.5% of the pixels (2026-12-24).
    """
    flagged = (dq & JUMP) > 0
    return flagged if flagged.mean() < 0.5 else np.zeros_like(flagged)


def keep_jumps(good: np.ndarray, jump: np.ndarray, expected: np.ndarray, noise: float) -> np.ndarray:
    """Good pixels without those flagged as jumps, except where a source is expected to be brighter than the noise (see ``JUMP``)."""
    return good & (~jump | (expected > noise))


def local_scatter(pull: np.ndarray, good: np.ndarray, ny: int = 56, nx: int = 8) -> np.ndarray:
    """Factor (>= 1) by which residuals exceed their errors in cells of ``ny`` rows x ``nx`` columns.

    Unmodeled light (bright-star bows, saturated cores, missing sources) leaves residuals far above the noise; the
    root-mean-square pull per cell, clipped at 20, carries that into the errors so that such exposures lose weight.
    """
    cut = np.where(good, np.clip(pull, -20, 20), 0)[:NPIX // ny * ny, :NPIX // nx * nx]
    use = good[:cut.shape[0], :cut.shape[1]]
    shape = (cut.shape[0] // ny, ny, cut.shape[1] // nx, nx)
    n = use.reshape(shape).sum(axis=(1, 3))
    rms = np.sqrt((cut**2).reshape(shape).sum(axis=(1, 3)) / np.maximum(n, 1))
    # scatter of the rms itself: 5% for 448 pixels; only a clear excess counts
    factor = np.where(rms > 1.25, rms, 1.0)
    full = np.repeat(np.repeat(factor, ny, axis=0), nx, axis=1)
    return np.pad(full, ((0, NPIX - full.shape[0]), (0, NPIX - full.shape[1])), mode="edge").astype(np.float32)


def _template(src: dict, rows: object, response: Response) -> np.ndarray:
    out = np.zeros(len(rows.y))
    for i in range(len(rows.start) - 1):
        s = rows.slice(i)
        if s.stop > s.start:
            out[s] = sources.flambda(src["flux"][i], src["pivot"], rows.wave[s])
    return out * response(rows.wave, rows.dwave)


def saturated_cores(res: np.ndarray, good: np.ndarray, rows: object, own: np.ndarray, kind: np.ndarray, half: np.ndarray, tables: np.ndarray,
                    src: dict, core: float = 6.0) -> np.ndarray:
    """Pixels within ``core`` px of bright stellar traces whose center holds much less light than their wings imply.

    The brightest stars saturate the detector along the trace. A fit to the core then makes the whole star too faint and
    leaves its wings in the image; without the core the wings set the brightness.
    """
    bad = np.zeros(res.shape, bool)
    offsets = np.arange(-25, 26)
    for i in np.flatnonzero(src["star"] & (src["mag"] < 15.5)):
        s = rows.slice(i)
        if s.stop - s.start < 100:   # a corner of the detector: too short for the 41-row means below
            continue
        y, x, o = rows.y[s], rows.x[s], own[s]
        c = np.rint(x).astype(int)[:, None] + offsets
        ok = (c >= 0) & (c < NPIX)
        c = np.clip(c, 0, NPIX - 1)
        d = c - x[:, None]
        p = np.interp(d, profiles.GRID, tables[kind[i]])
        v, use = res[y[:, None], c] + o[:, None] * p * (abs(d) <= half[i] + 0.5), ok & good[y[:, None], c]
        rates = []
        for part in (use & (abs(d) < 2.5), use & (abs(d) > 8) & (abs(d) < 24)):
            f, w = np.where(part, v * p, 0).sum(1), np.where(part, p * p, 0).sum(1)
            k = np.ones(41)
            rates.append(np.convolve(f, k, "same") / np.maximum(np.convolve(w, k, "same"), 1e-30))
        rows_bad = rates[0] < 0.7 * rates[1]
        if rows_bad.mean() < 0.02:
            continue
        near = rows_bad[:, None] & ok & (abs(d) <= core)
        bad[np.broadcast_to(y[:, None], c.shape)[near], c[near]] = True
    return bad


#: Largest offset of a trace that is searched (px). On 2026-09-29 (program 1062) the traces lie -2.7 to +3.9 px off, depending on the detector: a search
#: to 2 px failed on detector 7 and stopped 0.5 px short on 16. Eight images of other days change by at most 0.01 px (2026-12-24).
ALIGN = 5.0


def _align(res: np.ndarray, ivar: np.ndarray, rows: object, own: np.ndarray, kind: np.ndarray, half: np.ndarray,
           tables: np.ndarray, snr: np.ndarray, limit: float = 60.0, nmax: int = 150) -> tuple[np.ndarray, dict]:
    """Residual x offset of the traces: per-source centroids in four wavelength quarters, robust linear fit."""
    points, values, weights = [], [], []
    trial = np.arange(-ALIGN, ALIGN + 0.01, 0.25)
    pick = np.argsort(-snr)[:nmax]
    for i in pick[snr[pick] > limit]:
        s = rows.slice(i)
        if s.stop - s.start < 100:
            continue
        for part in np.array_split(np.arange(s.start, s.stop), 4):
            c = np.array([kernels.match(res, ivar, rows.y[part], rows.x[part], own[part], kind[i], half[i], tables, kind[i], d)
                          for d in trial])
            k = int(np.argmax(c))
            if 0 < k < len(trial) - 1:
                a, b, d = c[k - 1:k + 2]
                points.append((rows.x[part].mean(), rows.y[part].mean(), rows.wave[part].mean()))
                values.append(trial[k] + 0.25 * 0.5 * (a - d) / (a - 2 * b + d))
                weights.append(1.0)
    if len(values) < 24:
        return np.zeros(4), {"align_n": len(values), "align_rms": np.nan}
    a, v = residual_basis(*np.array(points).T), np.array(values)
    w = np.ones(len(v))
    ridge = np.diag([0.0, 1.0, 1.0, 1.0])
    for _ in range(12):
        coef = np.linalg.solve((a * w[:, None]).T @ a + ridge, (a * w[:, None]).T @ v)
        r = v - a @ coef
        sig = max(1.4826 * np.median(abs(r)), 0.02)
        w = np.where(abs(r) < 5 * sig, 1 / (1 + (r / (2 * sig)) ** 2), 0)
    return coef, {"align_n": int((w > 0).sum()), "align_rms": float(sig)}


def cross_orders(cfg: Config, path: Path, traces: np.ndarray) -> tuple[np.ndarray, int]:
    """Bows and halos that bright stars throw across a grism image (DN/s), from the calibrated model of ``roman_wfi_grizli``.

    Off-detector stars count too. Without it these bands crossed the spectra of others and passed for broad lines (167 such
    sources were flagged by eye on 2026-12-23). ``traces``: pixels with the light of catalog sources, kept out of the fit, so that it cannot absorb them.
    """
    from roman_wfi_grizli import model_cross_orders
    got = model_cross_orders(str(path), catalogue=Table.read(cfg.gaia / "gaia_dr3.fits"), mask=traces, method="auto")
    return np.nan_to_num(got.model).astype(np.float32), int(np.sum(got.used))


def current(cfg: Config, stem: str) -> bool:
    """Whether nothing is left to do for an image: its product was made with the catalog in use, or it has nothing to reduce.

    Products without ``noise_slope`` are from before 2026-12-25: the extraction needs it.
    """
    out = cfg.product(stem)
    if (out / "meta.json").exists():
        meta = json.loads((out / "meta.json").read_text())
        return "noise_slope" in meta and meta.get("catalog") == sources.fingerprint(cfg, meta["field"]) and meta.get("repair", "") == register.mark(cfg, stem.split("_wfi")[0])
    return (out / "skip.json").exists() and json.loads((out / "skip.json").read_text())["releases"] == cfg.releases()


def _skip(cfg: Config, stem: str, why: str) -> Outside:
    """Note that an image has nothing to reduce with the releases in use, and return the exception to raise."""
    out = cfg.product(stem)
    out.mkdir(parents=True, exist_ok=True)
    (out / "meta.json").unlink(missing_ok=True)   # made with an older catalog
    replace(out / "skip.json", lambda f: f.write(json.dumps({"why": why, "releases": cfg.releases()}).encode()))
    return Outside(f"{stem}: {why}")


def reduce(cfg: Config, path: str | Path, iterations: int = 5, overwrite: bool = False, corrected: bool = True,
           mag_limit: float | None = None) -> Path:
    """Reduce one detector image and return its product directory (kept when it was made with the catalog in use).

    ``meta.json`` marks a finished product: it goes before the first file changes and comes back after the last one. An extraction
    that read while an image was made again once stopped on half a file (2026-12-23).
    """
    path = Path(path)
    stem = path.name.removesuffix("_cal.asdf")
    out = cfg.product(stem)
    if not overwrite and current(cfg, stem):
        return out
    t0 = time.time()
    reg = cfg.registration(stem.split("_wfi")[0])
    if not reg.exists():
        raise FileNotFoundError(f"no stellar registration {reg}; run `romanspec register {stem.split('_wfi')[0]}`")
    with open_exposure(path) as exp:
        day = str(exp.obstime.isot)[:10]
        data = np.array(exp.science, np.float32)
        err = np.array(exp.error, np.float32)
        dq = exp.dq.astype(np.uint32)
        jump = jumps(dq)
        good = ((dq & ~np.uint32(JUMP)) == 0) & np.isfinite(data) & np.isfinite(err) & (err > 0)
        geo = Geometry(exp, reg)
        ra0, dec0 = (float(v) for v in exp.wcs(2043.5, 2043.5, with_bounding_box=False))
        field = sources.field_at(cfg, ra0, dec0)
        if field is None:
            raise _skip(cfg, stem, f"no release catalog covers {ra0:.4f} {dec0:.4f}")
        cat = sources.load(cfg, field)
        limit = mag_limit or MAG_LIMIT[geo.element]
        near = (np.hypot((cat["ra"] - ra0) * np.cos(np.deg2rad(dec0)), cat["dec"] - dec0) < 0.13) & (cat["mag"] < limit)
        src = {k: (v if k == "pivot" else v[near]) for k, v in cat.items()}
        wave, tx, ty = geo.sample(src["ra"], src["dec"])
    rows = rows_from_samples(wave, tx, ty)
    has = np.diff(rows.start) > 0
    src = {k: (v if k == "pivot" else v[has]) for k, v in src.items()}
    tx, ty = tx[has], ty[has]
    rows.start = np.append(0, np.cumsum(np.diff(rows.start)[has]))
    if not len(rows.y):
        raise _skip(cfg, stem, "no source traces on the detector")
    response = Response(cfg, geo.element, geo.exposure_sca, corrected)
    exposure = stem.split("_wfi")[0]
    if "profile" in register.repairs(cfg).get(exposure, {}):
        tables = profiles.library(np.load(register.profile_file(cfg, exposure))["psf"])
    else:
        tables = profiles.load(calibrate.profile_path(cfg, geo.element, int(stem[1:6]), day))
    kind = profiles.index_for(src["r50"], src["star"])
    start_kind = kind.copy()
    half = profiles.reach(src["mag"], kind)
    template = _template(src, rows, response)
    own = template.copy()

    model = np.zeros((NPIX, NPIX), np.float32)
    kernels.add(model, rows.start, rows.y, rows.x, own, kind, half, tables)
    expected = model.copy()
    noise = float(np.median(err[good & ~jump]))
    unflagged = good & ~jump
    good = keep_jumps(good, jump, expected, noise)
    cross, nstar = cross_orders(cfg, path, expected > 0.3 * noise) if geo.element == "grism" else (np.zeros_like(model), 0)
    pixel_noise = Noise(data, err, good, unflagged)
    data = data - cross
    extra, extra_error, hits = cross, 0.05 * cross, 0   # light that is no first order, and what its models leave
    if geo.element == "grism":   # zeroth orders of stars, off the detector too: before the source fits, which would take them for their own light
        with open_exposure(path, lazy=True) as exp:
            zero = orders.model(exp, reg, orders.parents(cfg, field), response, data, err, good)
        data = data - zero.model
        good &= ~zero.mask
        extra, extra_error, hits = cross + zero.model, np.hypot(extra_error, zero.error), len(zero.hits)
    sky = sky_model(data, good & (model < 0.15 * noise))
    data = data - flatfix.pattern(cfg, geo.element, geo.exposure_sca, float(np.median(sky)))
    # a floor on the relative error keeps bright cores (undersampled profile, interpolation) from dominating the fit
    info: dict = {}
    snr = np.zeros(len(kind))
    correction = np.zeros(4)
    for it in range(iterations):
        if it in (1, 2):
            good &= ~saturated_cores(data - sky - model, good, rows, own, kind, half, tables, src)
        res = data - sky - model
        res[~good] = 0
        iv = np.where(good, 1 / (pixel_noise.variance(sky + model + extra) + (0.05 * model) ** 2 + extra_error**2), 0).astype(np.float32)
        rate, weight = kernels.horne(res, iv, rows.start, rows.y, rows.x, own, kind, half, tables)
        cumulative = np.append(0, np.cumsum(rate * template * weight)), np.append(0, np.cumsum(template**2 * weight))
        num, den = (np.diff(c[rows.start]) for c in cumulative)
        snr = num / np.sqrt(np.maximum(den, 1e-30))
        if it in (1, 2):  # sizes and alignment, once the neighbors are roughly right
            # only where the source dominates its own trace: next to a brighter one, a free size absorbs the neighbor
            other, _ = kernels.horne(model, iv, rows.start, rows.y, rows.x, -own, kind, half, tables)
            share = np.array([np.sum(abs(other[rows.slice(i)])) / max(np.sum(own[rows.slice(i)]), 1e-30) for i in range(len(kind))])
            alone = share < 0.2
            for i in np.flatnonzero((snr > 40) & ~src["star"] & alone):
                s = rows.slice(i)
                c = [kernels.match(res, iv, rows.y[s], rows.x[s], own[s], kind[i], half[i], tables, k, 0.0)
                     if abs(k - start_kind[i]) <= 2 else -1 for k in range(len(profiles.RADII))]
                kind[i] = int(np.argmax(c))
            step, info = _align(res, iv, rows, own, kind, half, tables, np.where(alone, snr, 0))
            correction = correction + step
            rows = rows_from_samples(wave, tx, ty, correction)
            rate, weight = kernels.horne(res, iv, rows.start, rows.y, rows.x, own, kind, half, tables)
        own = kernels.smooth_amplitude(rows.start, rate, weight, template, own, 4.0, 12.0, 3, 64, 0.8)
        model[:] = 0
        kernels.add(model, rows.start, rows.y, rows.x, own, kind, half, tables)
        if it in (1, iterations - 2):
            # sources are masked by their photometry too: one that the fit has set to zero is not sky
            sky = glow_model(data - model, good & (np.maximum(model, expected) < 0.3 * noise))
    res = data - sky - model
    err = np.sqrt(pixel_noise.variance(sky + model + extra) + extra_error**2)
    iv = np.where(good, 1 / (err**2 + (0.05 * model) ** 2), 0).astype(np.float32)
    # contamination along each trace: all models but the own one, the arcs of bright stars and zeroth orders, seen through the source's profile
    contam, _ = kernels.horne(model + extra, iv, rows.start, rows.y, rows.x, -own, kind, half, tables)
    quiet = good & (model < 0.3 * noise)
    chi_sky = float(1.4826 * np.median(abs(res[quiet] / err[quiet])))
    total = np.sqrt(err**2 + (0.05 * model) ** 2) * max(1.0, chi_sky)
    inflate = local_scatter(res / np.where(good, total, 1), good)
    info.update(stem=stem, path=str(path), field=field, catalog=sources.fingerprint(cfg, field), made=time.time(), element=geo.element, sca=geo.exposure_sca, nsource=len(kind),
                noise=noise, noise_slope=pixel_noise.slope(float(np.median(sky))), sky=float(np.median(sky)), cross_stars=nstar, zeroth_orders=hits, cross_max=float(np.percentile(cross, 99.9)), correction=correction.tolist(),
                repair=register.mark(cfg, exposure), chi_sky=chi_sky, inflated=float((inflate > 1).mean()), corrected=corrected,
                seconds=round(time.time() - t0, 1), exptime=_exptime(path))
    out.mkdir(parents=True, exist_ok=True)
    for old in ("meta.json", "skip.json"):
        (out / old).unlink(missing_ok=True)
    replace(out / "residual.npy", lambda f: np.save(f, np.where(good, res, np.nan).astype(np.float16)))
    replace(out / "error.npy", lambda f: np.save(f, np.where(good, err * max(1.0, chi_sky) * inflate, np.nan).astype(np.float16)))
    replace(out / "rows.npz", lambda f: np.savez(
        f, start=rows.start, y=rows.y, x=rows.x.astype(np.float32), wave=rows.wave.astype(np.float32), dwave=rows.dwave.astype(np.float32),
        own=own.astype(np.float32), template=template.astype(np.float32), contam=contam.astype(np.float32), half=half, tables=tables.astype(np.float32)))
    table = Table({"id": src["id"], "ra": src["ra"], "dec": src["dec"], "mag": src["mag"], "star": src["star"], "sat": src["sat"], "kind": kind, "snr": snr})
    replace(out / "sources.fits", lambda f: table.write(f, format="fits"))
    replace(out / "meta.json", lambda f: f.write(json.dumps(info, indent=1).encode()))
    log.info("%s: %s, %d sources < %.1f mag, sky %.3f DN/s, x offset %+.2f px (rms %.2f, n=%d), sky chi %.2f, inflated %.0f%%, %.0f s", stem,
             field, len(kind), limit, info["sky"], correction[0], info.get("align_rms", np.nan), info.get("align_n", 0),
             info["chi_sky"], 100 * info["inflated"], info["seconds"])
    if not 0.7 < info["chi_sky"] < 1.4:
        log.warning("%s: scatter of empty pixels is %.2f times the error plane (expected about 1)", stem, info["chi_sky"])
    if abs(correction[0]) > 1.5:
        log.warning("%s: x offset %.2f px after the stellar registration (expected below 1)", stem, correction[0])
    return out


def _exptime(path: Path) -> float:
    import asdf
    with asdf.open(path, lazy_load=True) as af:
        return float(af["roman"]["meta"]["exposure"]["exposure_time"])
