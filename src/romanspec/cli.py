"""Command line. ``romanspec run FIELD`` does all steps for a field of the configuration (:mod:`romanspec.pipeline`); each step is also a
command of its own: ``index``, ``gaia``, ``refs``, ``pointing``, ``register``, ``reduce``, ``extract``, ``measure``. ``submit`` writes a SLURM array for one."""
from __future__ import annotations

import argparse
import glob
import logging
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from astropy.table import Table
from scipy.spatial import cKDTree

from . import broad as br
from . import classify, config, contamination, cost, deliver, extract, logs, pipeline, quality, redshift, register, sources
from . import detector as det
from . import index as ix
from . import lines as ln

log = logging.getLogger("romanspec")
#: What `romanspec --help` says, in plain text.
ABOUT = ("Roman WFI grism and prism spectra by sky position, from L2 images. `romanspec run FIELD` does all steps for a field of the "
         "configuration; each step is also a command of its own (index, gaia, refs, pointing, register, reduce, extract, measure), and "
         "`romanspec run FIELD --plan` prints them with the options of the field. `submit` writes a SLURM array for one.")
EXPLAINED = redshift.COLUMNS | classify.COLUMNS | {"z_measured": ("", "redshift at which the line fluxes and widths were measured: z_prior where it exists, else z")}
CONTINUUM_SNR = 3.0  # median S/N per bin above which the flux level is compared with the photometry


def _task() -> str:
    return os.environ.get("SLURM_ARRAY_TASK_ID", "")


def _select(index: Table, a: argparse.Namespace) -> Table:
    ok = np.ones(len(index), bool)
    if a.element:
        ok &= np.asarray(index["element"]).astype(str) == a.element
    if a.program:
        ok &= np.isin(np.asarray(index["program"]).astype(str), [f"{int(p):05d}" for p in a.program])
    if a.match:
        ok &= np.array([re.search(a.match, str(s)) is not None for s in index["stem"]])
    if a.near:   # whole exposures: all detectors are aligned together
        exposure = np.asarray(index["exposure"]).astype(str)
        ok &= np.isin(exposure, exposure[ix.in_area(index, *a.near)])
    return index[ok]


def _run(function: str, args: tuple) -> tuple[str, str]:
    try:
        return "ok", str({"reduce": det.reduce, "register": register.register}[function](*args))
    except det.Outside as e:
        return "skipped", str(e)
    except (ValueError, FileNotFoundError, OSError) as e:
        return "failed", f"{args[1] if function == 'reduce' else args[2]}: {type(e).__name__}: {e}"


def pool(function: str, jobs: list[tuple], nproc: int) -> list[str]:
    """Run jobs in parallel; failures are logged and returned, they do not stop the others."""
    if nproc <= 1 or len(jobs) <= 1:
        results = [_run(function, j) for j in jobs]
    else:
        with ProcessPoolExecutor(min(nproc, len(jobs))) as ex:
            results = [f.result() for f in as_completed([ex.submit(_run, function, j) for j in jobs])]
    failed = [m for s, m in results if s == "failed"]
    skipped = [m for s, m in results if s == "skipped"]
    log.info("%s: %d done, %d with nothing to reduce, %d failed", function, len(results) - len(failed) - len(skipped), len(skipped), len(failed))
    for m in failed:
        log.warning("%s failed: %s", function, m)
    return failed


#: Good bins of a spectrum that is delivered, as the check of the site asks: 1 in 1,000 sources only grazes the edge of a detector (2026-12-24).
FEWEST_BINS = 60


def targets(cfg: config.Config, a: argparse.Namespace) -> Table:
    """Positions requested on the command line: --pos, --id, --list or --area."""
    if a.pos:
        t = Table(rows=[(f"{r:.5f}_{d:+.5f}", r, d) for r, d in a.pos], names=("name", "ra", "dec"))
    elif a.list:
        t = Table.read(a.list)
        t.rename_columns(t.colnames, [c.lower() for c in t.colnames])
        if "name" not in t.colnames:
            t["name"] = [str(v) for v in (t["id"] if "id" in t.colnames else np.arange(len(t)))]
        t = t["name", "ra", "dec"]
    else:
        field = a.id[0] if a.id else a.field or sources.field_at(cfg, a.area[0], a.area[1])
        if field is None:
            raise SystemExit("no release catalog covers this area; give positions with --list")
        s = sources.load(cfg, field)
        if a.id:
            ok = np.isin(s["id"], [int(i) for i in a.id[1:]])
        else:
            ok = np.hypot((s["ra"] - a.area[0]) * np.cos(np.deg2rad(a.area[1])), s["dec"] - a.area[1]) * 3600 < a.area[2]
            ok &= s["mag"] < a.maglim
        t = Table({"name": [f"{field}_{i}" for i in s["id"][ok]], "ra": s["ra"][ok], "dec": s["dec"][ok]})
    if not len(t):
        raise SystemExit("no targets match the request")
    return t


def _photometry(cfg: config.Config, ra: float, dec: float) -> tuple[dict, tuple | None]:
    field = sources.field_at(cfg, ra, dec, 0.02)
    if field is None:
        return {}, None
    s = sources.load(cfg, field)
    d = np.hypot((s["ra"] - ra) * np.cos(np.deg2rad(dec)), s["dec"] - dec) * 3600
    i = int(np.argmin(d))
    if d[i] > extract.MATCH:
        return {"FIELD": field}, None
    return ({"FIELD": field, "CATID": int(s["id"][i]), "MAG": float(s["mag"][i]), "STAR": bool(s["star"][i]), "Z_PHOT": float(s["z_phot"][i]),
             "Z_SPEC": float(s["z_spec"][i])}, (s["pivot"], s["flux"][i].astype(float)))


AGREE = 3.0   # factor between spectrum and photometry up to which a spectrum without a line is kept


def _extract_one(cfg: config.Config, index: Table, row: tuple, elements: tuple, out: Path, plots: bool,
                 snr_min: float, zfit: bool, only_lines: bool) -> tuple[list[dict], list[dict]]:
    from .plot import line_fits, quicklook, rolls
    name, ra, dec = str(row[0]), float(row[1]), float(row[2])
    result, found = [], []
    head, phot = _photometry(cfg, ra, dec)
    for e in elements:
        if only_lines:
            peak, nexp = extract.quick_peak(cfg, index, ra, dec, e)
            if peak < ln.SNR_QUICK:
                if nexp:
                    result.append({"name": name, "element": e, "nexp": nexp, "quick_snr": peak, "searched_only": True})
                continue
        spec = extract.extract(cfg, index, ra, dec, e)
        if spec is None:
            continue
        band = extract.in_core(e, spec.wave) & np.isfinite(spec.flux)
        keep = spec.snr >= snr_min and np.isfinite(spec.flux).sum() >= FEWEST_BINS
        ratio = contam = np.nan
        if band.any():
            level = np.nanmedian(spec.flux[band])
            if phot is not None and np.isfinite(phot[1]).any():
                expect = sources.flambda(phot[1], phot[0], spec.wave[band])
                ratio, level = float(np.nanmedian(spec.flux[band] / expect)), np.median(expect)
            contam = float(np.nanmedian(spec.contam[band]) / level)
        peaks = ln.find(spec)
        own = sources.flambda(phot[1], phot[0], spec.wave) if phot is not None and np.isfinite(phot[1]).any() else np.full(len(spec.wave), np.nan)
        spec.trust = contamination.pieces(spec.wave, spec.flux, spec.err, spec.contam, spec.crossing, own, e)
        if phot is not None:
            for p in peaks:
                if ln.over_photometry(p.wave, p.flux, p.flux_err, *phot):
                    ln.reject(p, "photometry")
        if head.get("STAR", False):
            ln.reject_weak_in_star(peaks, e)
        credible = [p for p in peaks if p.credible]
        found += ln.as_rows(name, e, peaks)
        z = None
        if zfit and credible:  # catalog stars too: unresolved AGN carry the star flag (J269-LRD1)
            z = redshift.fit(spec.wave, np.diff(spec.edges), spec.flux, spec.err, extract.in_band(e, spec.wave))
        q = redshift.quality(z, contam, ratio if spec.snr > CONTINUUM_SNR else 1.0) if z else 0
        # light of a neighbor has a high S/N too: without a line, a spectrum has to agree with the photometry of its source (of the
        # grism spectra fainter than 23 mag that were kept for their S/N alone, none did, 2026-12-23)
        keep = keep and not (np.isfinite(ratio) and not 1 / AGREE < ratio < AGREE)
        keep = bool(credible) if only_lines else keep or bool(credible)
        first = credible[0] if credible else None
        result.append({"name": name, "ra": ra, "dec": dec, "element": e, "nexp": spec.info["n_exposures"], "snr": spec.snr,
                       "error_scale": spec.info["error_scale"], "one_sided": spec.info["one_sided"], "flux_ratio": ratio, "contam": contam,
                       "mag": head.get("MAG", np.nan), "star": bool(head.get("STAR", False)), "z_phot": head.get("Z_PHOT", np.nan),
                       "z_spec": head.get("Z_SPEC", np.nan), "z": z["z"] if z else np.nan, "z_err": z["z_err"] if z else np.nan,
                       "zq": q, "dchi2": z["dchi2"] if z else np.nan, "margin": z["margin"] if z else np.nan,
                       "lines": z["best_lines"] if z else "", "broad": bool(z and z["broad"]), "n_credible": len(credible),
                       "tier": min((p.tier for p in credible), default=""), "contam_class": contamination.overall(spec.trust), "line_contam_class": contamination.at_line(spec.trust, spec.wave, first.wave) if first else -1,
                       "suspect": first.suspect if first else 0, "n_suspect": sum(p.suspect & 3 > 0 for p in credible),
                       "crossing_snr": spec.crossing_snr, "line_wave": first.wave if first else np.nan, "line_snr": first.snr if first else np.nan,
                       "line_flux": first.flux if first else np.nan,
                       "size": float(extract.profiles.RADII[spec.info["kind"]] * extract.profiles.PIXEL), "written": keep})
        if e == "prism":
            result[-1] |= classify.star_flag(spec.edges[:-1], spec.flux, spec.err, spec.snr, result[-1]["size"])
            if sum(p.tier == "A" and p.snr >= ln.SNR_SECURE[e] for p in credible) > 1:   # a quasar at z = 2.17 (pfac_3867001996) was called a star
                result[-1] |= {"star_spec": 0, "star_spec_type": ""}
        if keep:
            extract.write(spec, out / f"{name}_{e}.fits", {**head, "TARGET": name, **({"Z_LINE": z["z"], "Z_QUAL": q} if z else {})})
            if z and credible:
                measure_file(out / f"{name}_{e}.fits", z["z"], phot)
            if plots:
                line_fits(out / f"{name}_{e}.fits", out / "rolls" / f"{name}_{e}_lines.png")
                points = None if phot is None else (phot[0], phot[1] * 1e-32 * 2.99792458e18 / phot[0] ** 2)
                quicklook(spec, out / f"{name}_{e}.png", name + (f"   z = {z['z']:.4f} (quality {q})" if q >= 2 else ""), points,
                          z["z"] if q >= 2 else None)
                rolls(out / f"{name}_{e}.fits", out / "rolls" / f"{name}_{e}.png")
    return result, found


def cmd_extract(cfg: config.Config, a: argparse.Namespace) -> None:
    """Reduce what is missing for the requested positions, then extract and combine them; ``done_<task>.txt`` marks a task that finished."""
    _extract(cfg, a)
    (Path(a.out) / f"done_{_task() or 0}.txt").write_text(time.strftime("%Y-%m-%dT%H:%M:%S\n"))   # read by slurm/again.sh


def _extract(cfg: config.Config, a: argparse.Namespace) -> None:
    index, t0 = ix.load(cfg), time.time()
    t = targets(cfg, a)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"code_{_task() or 0}.txt").write_text(f"{deliver.commit()} {cfg.run or '-'} {cfg.release_name(a.field) if a.field else '-'}\n")   # checked when a delivery is frozen
    if a.patches:   # equal work per task, cut once before the launch: the index may grow while the tasks run
        p = np.load(a.patches)
        mine = set(p["name"][p["task"] == int(_task() or 0)].tolist())
        t = t[np.array([str(n) in mine for n in t["name"]], bool)]
        if len(t) != len(mine):
            raise SystemExit(f"{a.patches} lists {len(mine)} sources for this task, the catalog has {len(t)} of them")
    elif a.array and _task():
        # one contiguous patch of sky per task: neighbors share detector images, which stay cached
        stripe = np.floor(np.asarray(t["dec"], float) / 0.05)
        order = np.lexsort((np.asarray(t["ra"], float), stripe))
        t = t[np.sort(np.array_split(order, a.array)[int(_task())])] if len(t) >= a.array else t[int(_task())::a.array]
        if not len(t):
            return
    elements = (a.element,) if a.element else config.ELEMENTS
    need: dict[str, None] = {}
    have: dict[Path, None] = {}
    reach = np.zeros(len(t), bool)
    for i, r in enumerate(t):
        for e in elements:
            done, missing = extract.products_for(cfg, index, float(r["ra"]), float(r["dec"]), e)
            have.update(dict.fromkeys(done))
            need.update(dict.fromkeys(missing))
            reach[i] |= bool(done or missing)
    log.info("%d targets; %d detector images still to reduce", len(t), len(need))
    if need and a.no_reduce:
        log.warning("%d nearby images have no product and are left out (--no-reduce)", len(need))
    elif need:
        if len(need) > a.max_reduce:
            raise SystemExit(f"{len(need)} images to reduce is more than --max-reduce {a.max_reduce}: "
                             "run `romanspec submit ... reduce` first")
        exposures = sorted({Path(p).name.split("_wfi")[0] for p in need})
        pool("register", [(cfg, index, e) for e in exposures if not cfg.registration(e).exists()], a.nproc)
        pool("reduce", [(cfg, p) for p in need], a.nproc)
    if a.array and len(t) > 20 and have:
        gb = extract.preload(list(have), 2 * a.nproc)
        log.info("%d images of this patch in shared memory (%.1f GB), %.0f s", len(have), gb, time.time() - t0)
    out = Path(a.out)
    # a source without an image in reach has no spectrum: 0.04 core seconds each to find that out, 100,000 of them in one task of PFAC (2026-12-24)
    jobs = [(cfg, index, tuple(r), elements, out, not a.no_plots, a.snr_min, not a.no_redshift, a.lines_only) for r in t["name", "ra", "dec"][reach]]
    rows: list[dict] = []
    peaks: list[dict] = []
    if a.nproc > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(min(a.nproc, len(jobs))) as ex:
            for r in ex.map(_extract_one, *zip(*jobs, strict=True), chunksize=max(1, min(8, len(jobs) // (8 * a.nproc)))):
                rows, peaks = rows + r[0], peaks + r[1]
    else:
        for j in jobs:
            r = _extract_one(*j)
            rows, peaks = rows + r[0], peaks + r[1]
    if not rows:
        log.warning("no spectra: none of the positions falls on a reduced image")
        return
    out.mkdir(parents=True, exist_ok=True)
    empty = [r for r in rows if r.pop("searched_only", False)]
    rows = [r for r in rows if "quick_snr" not in r]
    if empty:  # searched without a peak: needed for the completeness, one short row each
        Table(rows=empty).write(out / f"searched{'_' + _task() if a.array else ''}.ecsv", overwrite=True)
        log.info("quick search: %d of %d sources without a peak above S/N %g", len(empty), len(empty) + len(rows), ln.SNR_QUICK)
    if not rows:
        log.info("no source with a peak")
        return
    tab = Table(rows=rows)
    tab.write(out / f"summary{'_' + _task() if a.array else ''}.ecsv", overwrite=True)
    if peaks:
        Table(rows=peaks).write(out / f"lines{'_' + _task() if a.array else ''}.ecsv", overwrite=True)
    if len(tab) <= 30:
        for r in tab:
            log.info("%s %s: %d exposures, S/N %.1f per bin, flux/photometry %.2f, contamination/photometry %.2f, %d credible lines, z %.4f (quality %d: %s)",
                     r["name"], r["element"], r["nexp"], r["snr"], r["flux_ratio"], r["contam"], r["n_credible"], r["z"], r["zq"], r["lines"] or "no lines")
    log.info("%d spectra of %d targets, %d with a credible line, %d written to %s, %.0f s", len(tab), len(t),
             int(np.sum(tab["n_credible"] > 0)), int(np.sum(tab["written"])), out, time.time() - t0)
    if a.element:
        cost.record(cfg, a.element, len(tab), int(np.sum(tab["nexp"])), len(have), a.nproc, time.time() - t0)


def _refit(path: str, contam: float, ratio: float, snr: float, z_phot: float = np.nan) -> dict:
    from astropy.io import fits
    d = fits.getdata(path, "SPEC1D")
    e = fits.getheader(path)["ELEMENT"]
    wave = np.asarray(d["wave"], float)
    z = redshift.fit(wave, np.asarray(d["wave_hi"] - d["wave_lo"], float), np.asarray(d["flux"], float),
                                       np.asarray(d["err"], float), extract.in_band(e, wave), z_phot=z_phot)
    if z is None:
        return {"z": np.nan, "z_err": np.nan, "zq": 0, "dchi2": np.nan, "margin": np.nan, "lines": "", "broad": False} | redshift.NO_PRIOR
    return {"z": z["z"], "z_err": z["z_err"], "zq": redshift.quality(z, contam, ratio if snr > CONTINUUM_SNR else 1.0), "dchi2": z["dchi2"], "margin": z["margin"],
            "lines": z["best_lines"], "broad": z["broad"]} | z.get("prior", redshift.NO_PRIOR)


def cmd_redshift(cfg: config.Config, a: argparse.Namespace) -> None:
    """Fit the redshifts of all written spectra of an extraction again and update its summary tables."""
    files = sorted(Path(a.dir).glob("summary*.ecsv"))
    files = files[int(_task())::a.array] if a.array and _task() else files
    for f in files:
        t = Table.read(f)
        w = np.flatnonzero(t["written"] & (t["n_credible"] > 0)) if "n_credible" in t.colnames else np.flatnonzero(t["written"])
        paths = [str(Path(a.dir) / f"{t['name'][i]}_{t['element'][i]}.fits") for i in w]
        with ProcessPoolExecutor(a.nproc) as ex:
            new = list(ex.map(_refit, paths, t["contam"][w].tolist(), t["flux_ratio"][w].tolist(), t["snr"][w].tolist(),
                              np.ma.filled(np.ma.asarray(t["z_phot"][w], float), np.nan).tolist(), chunksize=4))
        t["lines"] = np.asarray(t["lines"]).astype("U120")
        for k, v in redshift.NO_PRIOR.items():
            if k not in t.colnames:
                t[k] = np.full(len(t), v, dtype="U120" if isinstance(v, str) else None)
        for i, r in zip(w, new, strict=True):
            for k, v in r.items():
                t[k][i] = v
        t.write(f, overwrite=True)
        log.info("%s: %d redshifts, %d with quality 3, %d with quality 2", f.name, len(w), sum(r["zq"] == 3 for r in new),
                 sum(r["zq"] == 2 for r in new))


def _roll_figure(f: Path) -> str:
    from .plot import line_fits, rolls
    out = f.parent / "rolls" / f"{f.stem}.jpg"
    try:
        if not out.exists():
            rolls(f, out, dpi=65)
        line_fits(f, out.with_name(f"{f.stem}_lines.png"), dpi=70)
    except (KeyError, ValueError, OSError) as e:
        return f"{f.name}: {type(e).__name__}: {e}"
    return ""


def summaries(folder: Path, most: int = 2000) -> list[Path]:
    """Summary tables of an extraction, by name. Never list the directory: it holds up to 160,000 spectra, and 240 tasks that
    listed it at once took an hour each to find that they had nothing to do (EDF-N prism, 2026-12-23)."""
    return [f for f in [folder / "summary.ecsv", *(folder / f"summary_{i}.ecsv" for i in range(most))] if f.exists()]


def cmd_rolls(cfg: config.Config, a: argparse.Namespace) -> None:
    """Diagnostic figure (per position angle and per exposure) of every spectrum in a directory, under ``rolls/``."""
    t0, files = time.time(), []
    for f in summaries(Path(a.dir)):
        t = Table.read(f)
        files += [Path(a.dir) / f"{r['name']}_{r['element']}.fits" for r in t[np.asarray(t["written"], bool)]]
    files = files[int(_task())::a.array] if a.array and _task() else files
    with ProcessPoolExecutor(a.nproc) as ex:
        failed = [m for m in ex.map(_roll_figure, files, chunksize=4) if m]
    for m in failed:
        log.warning("no roll figure: %s", m)
    log.info("%d roll figures, %d failed, %.0f s", len(files) - len(failed), len(failed), time.time() - t0)


def measure_file(f: Path, z: float, phot: tuple | None) -> dict:
    """Measure the lines of one written spectrum at ``z``, store every model in its LINEFIT extension, return the measurements."""
    from astropy.io import fits
    with fits.open(f) as h:
        d, element = h["SPEC1D"].data, h[0].header["ELEMENT"]
        kind = int(np.argmin(abs(extract.profiles.RADII * extract.profiles.PIXEL - h[0].header["PROFR50"])))
        field = str(h[0].header.get("FIELD", ""))
        lo, hi, flux, err = (np.asarray(d[k], float) for k in ("wave_lo", "wave_hi", "flux", "err"))
        hdus = [x.copy() for x in h if x.name not in ("LINEFIT", "LINESPEC")]
    wave = 0.5 * (lo + hi)
    expect = None if phot is None or not np.isfinite(phot[1]).any() else phot
    values, models = br.measure(wave, hi - lo, flux, err, z, kind, element, expect, field)
    if values.get("broad"):
        fit = next(m for m in models if m.chosen and m.line == values["bl_line"])
        curve = np.zeros(len(wave))
        curve[fit.where] = fit.curves["broad"]
        values["bl_focus"] = br.focus(next(x.data for x in hdus if x.name == "SPEC2D"), curve, fit.where)
    values.setdefault("bl_focus", np.nan)   # the column exists in a delivery without a broad line too
    if models:
        hdus.append(fits.BinTableHDU(Table(br.to_table(models, len(wave))), name="LINEFIT"))
        flat, noise, _ = ln.flatten(wave, flux, err, element)   # the data that the curves are drawn on
        hdus.append(fits.BinTableHDU(Table({"flux": (flat * 1e18).astype(np.float32), "err": (noise * 1e18).astype(np.float32)}), name="LINESPEC"))
    part = f.with_suffix(".part")
    fits.HDUList(hdus).writeto(part, overwrite=True)
    part.rename(f)
    return values


def _measure_row(cfg: config.Config, folder: Path, name: str, element: str, ra: float, dec: float, refit: bool, z: float, contam: float,
                 ratio: float, snr: float, z_phot: float) -> dict:
    f = folder / f"{name}_{element}.fits"
    row = {"name": name, "element": element}
    if refit:
        r = _refit(str(f), contam, ratio, snr, z_phot)
        z = r["z"]
        row |= r
    if not np.isfinite(z):
        return row
    try:
        at = row.get("z_prior", np.nan)   # right more often than z (EDF-N grism: 82 against 71% of 495 known redshifts, 2026-12-23)
        at = at if np.isfinite(at) else z
        return row | {"z": z, "z_measured": at} | measure_file(f, at, _photometry(cfg, ra, dec)[1])
    except ValueError as err:   # a failed fit (LinAlgError included), collected by cmd_measure, which writes the other sources and then raises
        return row | {"z": z, "broad": 0, "failure": f"{type(err).__name__}: {err}"}


def star_like(cfg: config.Config, names: np.ndarray, ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    """Whether the photometry of each source (``<field>_<id>``) is fitted better by a stellar model than by galaxies.

    Absorption bands of cool stars look like broad lines once the continuum is filtered (decision of 2026-12-23). The newest table of the site
    counts, whatever release it was made for: ids change from one release to the next, so stars are matched by position. A field without
    a table is an error: with a warning only, eight deliveries went without this flag (2026-12-24).
    """
    out = np.zeros(len(names), bool)
    field_of = np.array([str(n).rpartition("_")[0] for n in names])
    for field in sorted(set(field_of) & set(cfg.catalogs)) if cfg.stars else ():
        found = glob.glob(cfg.stars.format(field=field))
        if not found:
            raise FileNotFoundError(f"{field}: no table of stellar fits {cfg.stars.format(field=field)}")
        f = max(found, key=lambda p: [int(x) for x in re.findall(r"\d+", Path(p).parent.name)])
        t = Table.read(f)
        star = np.unique(np.asarray(t["id"], np.int64)[np.asarray(t["flag_phoenix"]) > 0])
        where = sources.positions(cfg, re.search(r"[a-z0-9]+_roman_v[0-9.]*[0-9]", t.meta["h5"]).group())
        is_star = np.isin(where["id"], star)
        mine, c = field_of == field, np.cos(np.deg2rad(np.median(dec[field_of == field])))
        sep, _ = cKDTree(np.c_[where["ra"][is_star] * c, where["dec"][is_star]]).query(np.c_[ra[mine] * c, dec[mine]])
        out[mine] = sep * 3600 < 0.3
        log.info("%s: %d stars by color in %s, %d of %d sources match", field, is_star.sum(), f, out[mine].sum(), mine.sum())
    return out


def complete(t: Table) -> None:
    """Add the columns of the broad-line fit that no source of this table has, empty: a patch with one narrow line stopped a delivery (2026-12-24)."""
    for c in deliver.NEEDED:
        if c not in t.colnames and c not in ("bl_good", "star_any"):   # these two are made for every table
            t[c] = [""] * len(t) if c in ("bl_line", "bl_model") else [0] * len(t) if c in ("broad", "bl_fwhm_narrow_lim") else [np.nan] * len(t)


def cmd_measure(cfg: config.Config, a: argparse.Namespace) -> None:
    """Redshifts, line fluxes, widths and the broad-line test for all spectra with a credible line: ``measured*.ecsv``."""
    files, t0 = summaries(Path(a.dir)), time.time()
    files = files[int(_task())::a.array] if a.array and _task() else files
    failed = []
    for f in files:
        t = Table.read(f)
        t = t[np.asarray(t["written"], bool) & (t["n_credible"] > 0)]
        if not len(t):
            continue
        k = len(t)
        with ProcessPoolExecutor(a.nproc) as ex:
            rows = list(ex.map(_measure_row, [cfg] * k, [Path(a.dir)] * k, *([v.item() if hasattr(v, "item") else str(v) for v in t[c]] for c in
                               ("name", "element", "ra", "dec")), [not a.keep_z] * k, *(t[c].tolist() for c in ("z", "contam", "flux_ratio", "snr")),
                               np.ma.filled(np.ma.asarray(t["z_phot"], float), np.nan).tolist(), chunksize=4))
        failed += [f"{r['name']} ({r.pop('failure')})" for r in rows if "failure" in r]
        keys = list(dict.fromkeys(key for r in rows for key in r))
        blank = {key: next(("" if isinstance(r[key], str) else np.nan if isinstance(r[key], float) else 0) for r in rows if key in r) for key in keys}
        out = Table({key: [r.get(key, blank[key]) for r in rows] for key in keys})
        complete(out)
        for c in ("ra", "dec", "mag", "star", "tier", "n_credible", "line_wave", "line_snr", "z_phot", "size", "contam", "flux_ratio"):
            out[c] = t[c]
        if "broad" in out.colnames:
            quasar = np.asarray(t["n_credible"]) >= 2   # lines that no star has: 49 of 49 with a spectroscopic redshift in COSMOS (2026-12-24)
            if "star_spec" in t.colnames:
                quasar &= np.ma.filled(np.ma.asarray(t["star_spec"], float), np.nan) != 1
            out["star_any"] = ~quasar & (np.asarray(t["star"], bool) | star_like(cfg, np.asarray(t["name"]), np.asarray(t["ra"], float), np.asarray(t["dec"], float)))
            out["bl_good"] = (out["broad"] > 0) & (t["contam"] < 1) & (t["flux_ratio"] > 0.5) & (t["flux_ratio"] < 2) & ~out["star_any"]
            if "bl_focus" in out.colnames:
                out["bl_good"] &= np.nan_to_num(np.asarray(out["bl_focus"], float)) >= br.FOCUS
        for c in out.colnames:
            unit, out[c].info.description = EXPLAINED.get(c) or br.describe(c)
            if unit:
                out[c].unit = unit
        table = f.with_name(f.name.replace("summary", "measured"))
        table.unlink(missing_ok=True)   # the file may be a hard link into another version
        out.write(table)
        f.with_name(f.name.replace("summary", "measure_code").replace(".ecsv", ".txt")).write_text(deliver.commit() + "\n")
        n = np.asarray(out["broad"]) if "broad" in out.colnames else np.zeros(k)
        log.info("%s: %d sources, %d with a single broad line, %d with a second component, %.0f s", f.name, k, (n == 1).sum(), (n == 2).sum(), time.time() - t0)
    if failed:
        raise RuntimeError(f"{len(failed)} sources without a measurement: {', '.join(failed[:20])}")


def _minutes(limit: str) -> float:
    """A SLURM time limit in minutes: ``13``, ``13:00`` (min:s) or ``00:13:00``."""
    p = [float(x) for x in str(limit).split(":")]
    return p[0] if len(p) == 1 else p[0] + p[1] / 60 if len(p) == 2 else 60 * p[0] + p[1] + p[2] / 60


def cmd_submit(cfg: config.Config, a: argparse.Namespace) -> None:
    """Write (and with --go submit) a SLURM array for ``register``, ``reduce`` or ``extract``."""
    if not a.rest or a.rest[0] not in ("register", "reduce", "extract", "redshift", "rolls", "pointing", "measure"):
        raise SystemExit("usage: romanspec submit --tasks N [--go] register|reduce|extract|redshift|rolls [options]")
    what = a.rest[0]
    logdir = cfg.work / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    # of the configuration (`slurm:`): the account, shell lines that prepare the environment, and the command, by default this Python
    here = {"here": str(cfg.path.parent) if cfg.path else "", "python": sys.executable, "config": str(cfg.path or "")}
    account = f"\n#SBATCH --account={cfg.slurm['account']}" if cfg.slurm.get("account") else ""
    setup = str(cfg.slurm.get("setup", "")).format(**here)
    command = str(cfg.slurm.get("command", "{python} -W ignore -m romanspec.cli" + (" --config {config}" if cfg.path else ""))).format(**here)
    pin = os.environ.get("ROMANSPEC_PIN", "")   # the release of the chain that submits: its tasks keep it (config.Config.catalog)
    text = f"""#!/bin/bash
#SBATCH --job-name=rspec_{what}{account}
#SBATCH --comment={a.comment or what}
#SBATCH --array=0-{a.tasks - 1}
#SBATCH --cpus-per-task={a.cpus}
#SBATCH --mem={a.mem}
#SBATCH --time={a.time}
#SBATCH --output={logdir}/{what}_%A_%a.out
# {a.note}
{setup}
{f"export ROMANSPEC_PIN={pin}" if pin else ""}
{command} {" ".join(a.rest)} --array {a.tasks} --nproc {a.cpus}
"""
    # a name of its own for every call: chains started side by side got each other's commands (2026-12-24)
    with tempfile.NamedTemporaryFile("w", dir=logdir, prefix=f"{what}_{time.strftime('%Y%m%dT%H%M%S')}_", suffix=".sbatch", delete=False) as f:
        f.write(text)
    script = Path(f.name)
    log.info("wrote %s", script)
    if a.go:
        # A plugin of OzStar rewrites the partitions named in a script, and every list with milan in it to the milan ones: thousands of tasks
        # waited there while skylake stood half empty (2026-12-24). So one array for each group of partitions, with every n-th task.
        groups, ids = (a.partition or "").split("/")[:a.tasks], []
        for n, group in enumerate(groups):
            # a group of slower nodes asks for more time, `skylake*1.6`: with the time of the faster ones a task ended 3 s after its limit (2026-12-25)
            group, _, factor = group.partition("*")
            longer = str(int(np.ceil(_minutes(a.time) * float(factor)))) if factor else ""
            # a task whose dependency failed is cancelled: left pending, it kept every new chain of its field from starting
            options = [f"--{k}={v}" for k, v in (("partition", group), ("time", longer), ("dependency", a.dependency), ("kill-on-invalid-dep", "yes" if a.dependency else "")) if v]
            done = subprocess.run(["sbatch", *options, f"--array={n}-{a.tasks - 1}:{len(groups)}", str(script)], check=True, capture_output=True, text=True)
            ids.append(re.findall(r"\d+", done.stdout)[-1])
        log.info("Submitted batch job %s", ":".join(ids))   # as a dependency takes them


def parser() -> argparse.ArgumentParser:
    """Command-line options."""
    p = argparse.ArgumentParser(prog="romanspec", description=ABOUT)
    p.add_argument("--config")
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("-q", "--quiet", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    def add(name: str, doc: str, select: bool = False) -> argparse.ArgumentParser:
        s = sub.add_parser(name, help=doc, description=doc)
        s.add_argument("--nproc", type=int, default=2)
        s.add_argument("--array", type=int, help="number of array tasks; this one is $SLURM_ARRAY_TASK_ID")
        s.add_argument("--element", choices=config.ELEMENTS)
        if select:
            s.add_argument("--program", nargs="+")
            s.add_argument("--match", help="regular expression on the image name")
            s.add_argument("--near", nargs=3, type=float, metavar=("RA", "DEC", "RADIUS_ARCSEC"), help="only exposures of this area")
            s.add_argument("--overwrite", action="store_true")
        return s

    add("index", "index the L2 images on disk")
    add("pointing", "store the pointing keywords of the images (fast traces for faint sources)", True)
    add("gaia", "fetch the Gaia stars around all pointings (login node)", True)
    add("register", "fit the pointing shift per exposure", True)
    s = add("reduce", "sky, alignment and contamination model per detector image", True)
    s.add_argument("--uncorrected", action="store_true", help="ignore the stored response correction (first pass)")
    s = add("calibrate", "measure profile and response on stars in the finished products")
    s.add_argument("--response-only", action="store_true", help="keep profiles and flat: after an imaging release with other star fluxes")
    s = add("extract", "extract by position, catalog id, list or area")
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--pos", nargs=2, type=float, action="append", metavar=("RA", "DEC"))
    g.add_argument("--id", nargs="+", metavar="FIELD ID", help="field name, then catalog ids")
    g.add_argument("--list", help="table with ra, dec and optional name or id")
    g.add_argument("--area", nargs=3, type=float, metavar=("RA", "DEC", "RADIUS_ARCSEC"))
    s.add_argument("--field", help="catalog for --area (default: the one covering its center)")
    s.add_argument("--maglim", type=float, default=22.0, help="faintest source of --area")
    s.add_argument("--patches", help="table of slurm/plan.py patches: the sources of each task")
    s.add_argument("--snr-min", type=float, default=0.0, help="write only spectra with this median S/N per bin, or with a credible line")
    s.add_argument("--out", default="spectra")
    s.add_argument("--no-plots", action="store_true")
    s.add_argument("--no-redshift", action="store_true")
    s.add_argument("--lines-only", action="store_true", help="write only spectra with a credible emission line")
    s.add_argument("--no-reduce", action="store_true", help="use finished products only")
    s.add_argument("--max-reduce", type=int, default=60)
    s = add("redshift", "refit the redshifts of an extraction directory")
    s.add_argument("dir")
    s = add("measure", "redshifts, line fluxes, widths and broad-line test for a directory of spectra")
    s.add_argument("dir")
    s.add_argument("--keep-z", action="store_true", help="keep the redshifts of the summary tables")
    s = add("rolls", "diagnostic figure per position angle and per exposure for a directory of spectra")
    s.add_argument("dir")
    s = add("freeze", "delivery from out/<field>_<element>_<version>, checked by the contract of the site; it becomes the newest")
    s.add_argument("field")
    s.add_argument("version")
    s.add_argument("--images", type=int, required=True, help="number of detector images of the field, for the next scan")
    s = add("quality", "quality plot of finished deliveries, for the Data quality page")
    s.add_argument("dirs", nargs="+")
    s = add("summary", "write SUMMARY.json of finished deliveries again")
    s.add_argument("dirs", nargs="+")
    s = sub.add_parser("run", help="all steps for a field of the configuration, some of them, or again from one of them",
                       description="Steps: " + ", ".join(f"{i + 1} {n}" for i, n in enumerate(pipeline.NAMES)) + ". Without --from it goes on after the last "
                       "step that finished. --plan prints the steps, their state and the command of each.")
    s.add_argument("field")
    s.add_argument("--element", choices=config.ELEMENTS, help="default: the elements that the field names, else both")
    s.add_argument("--from", dest="first", metavar="STEP", help="start at this step (name or number), also when it finished before")
    s.add_argument("--to", dest="last", metavar="STEP", help="stop after this step")
    s.add_argument("--only", metavar="STEP", help="this step alone")
    s.add_argument("--plan", action="store_true", help="print the steps and their commands, run nothing")
    s.add_argument("--force", action="store_true", help="align and reduce again what exists")
    s.add_argument("--out", help="folder of the spectra (default: out/<field>_<element> beside work/)")
    s.add_argument("--nproc", type=int, default=2)
    sub.add_parser("refs", help="fetch the response file of the prism from CRDS (internet)")
    s = sub.add_parser("catalog", help="make the source catalog of a field from the public source catalogs of MAST (*_cat.parquet)",
                       description="Joins the catalogs of any number of skycells, bands and visits into the table that the configuration names "
                       "as the catalog of a field. No configuration is needed. Limits: see romanspec/catalog.py.")
    s.add_argument("files", nargs="+", help="*_cat.parquet files of the archive")
    s.add_argument("--out", required=True, help="the table to write, e.g. catalog.fits")
    s.add_argument("--radius", type=float, default=0.25, help="arcsec: entries this close are one source (default 0.25)")
    s = sub.add_parser("submit", help="SLURM array for register, reduce or extract; options of that command follow")
    s.add_argument("--tasks", type=int, required=True)
    s.add_argument("--cpus", type=int, default=1)
    s.add_argument("--mem", default="4G")
    s.add_argument("--time", default="01:00:00")
    s.add_argument("--note", default="")
    s.add_argument("--partition")
    s.add_argument("--dependency")
    s.add_argument("--comment", default="", help="SLURM comment: names the chain, so that a second one is not started")
    s.add_argument("--go", action="store_true", help="submit; without it only the script is written")
    s.add_argument("rest", nargs=argparse.REMAINDER)
    return p


def main(argv: list[str] | None = None) -> int:
    """Entry point; returns 1 when some items of `register` or `reduce` failed."""
    a = parser().parse_args(argv)
    if a.command == "catalog":   # before any configuration exists: the catalog is one of its inputs
        from . import catalog
        logging.basicConfig(level=logging.WARNING if a.quiet else logging.INFO, format="%(message)s")
        catalog.write(a.files, a.out, a.radius)
        return 0
    cfg = config.load(a.config)
    logs.setup(cfg.work / "logs" / f"{a.command}_{time.strftime('%Y%m%dT%H%M%S')}_{os.getpid()}.log", a.verbose, a.quiet)
    if a.command == "run":
        first = pipeline.number(a.only or a.first) if a.only or a.first else None
        last = pipeline.number(a.only or a.last) if a.only or a.last else len(pipeline.STEPS) - 1
        front = ["--config", str(cfg.path), *(["-v"] if a.verbose else []), *(["-q"] if a.quiet else [])]
        return max(pipeline.run(cfg, t, first, last, lambda c: main(front + c), a.plan)
                   for t in pipeline.targets(cfg, a.field, a.element, a.out, a.nproc, a.force))
    if a.command == "refs":
        from roman_wfi_grizli.download import CRDS_REFERENCES, download
        f = Path(cfg.absflux["prism"])
        log.info("response of the prism: %s", download(f"{CRDS_REFERENCES}/{f.name}", f))
    elif a.command == "index":
        t = ix.build(cfg, a.nproc)
        for e in config.ELEMENTS:
            log.info("%s: %d images", e, int((np.asarray(t["element"]).astype(str) == e).sum()))
    elif a.command == "extract":
        cmd_extract(cfg, a)
    elif a.command == "redshift":
        cmd_redshift(cfg, a)
    elif a.command == "measure":
        cmd_measure(cfg, a)
    elif a.command == "rolls":
        cmd_rolls(cfg, a)
    elif a.command == "submit":
        cmd_submit(cfg, a)
    elif a.command == "freeze":
        deliver.freeze(cfg, a.field, a.element, a.version, a.images)
    elif a.command == "quality":
        for d in a.dirs:
            quality.delivery(cfg, Path(d))
    elif a.command == "summary":
        for d in a.dirs:
            s = deliver.describe(cfg, Path(d))
            log.info("%s: flux over photometry %s; %s", Path(d).name, s["flux_over_photometry"], " ".join(s["changes"]))
    elif a.command == "calibrate":
        from .calibrate import calibrate
        for e in (a.element,) if a.element else config.ELEMENTS:
            calibrate(cfg, e, a.nproc, response_only=a.response_only)
    else:
        index = ix.load(cfg)
        rows = _select(index, a)
        part = slice(int(_task()), None, a.array) if a.array and _task() else slice(None)
        if a.command == "gaia":
            log.info("wrote %s", register.fetch_gaia(cfg, rows))
        elif a.command == "pointing":
            with ProcessPoolExecutor(a.nproc) as ex:
                list(ex.map(ix.write_pointing, [cfg] * len(rows[part]), [str(p) for p in rows["path"][part]], chunksize=4))
        elif a.command == "register":
            jobs = [(cfg, index, e, a.overwrite) for e in sorted({str(e) for e in rows["exposure"]})[part]]
            return int(bool(pool("register", jobs, a.nproc)))
        else:
            jobs = [(cfg, str(p), 5, a.overwrite, not a.uncorrected) for p in rows["path"][part]]
            return int(bool(pool("reduce", jobs, a.nproc)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
