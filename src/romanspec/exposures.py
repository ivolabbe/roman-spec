"""Quality of every spectroscopic exposure, measured on its stars and on known emission lines, and the decision whether it is coadded.

    python -m romanspec.exposures standards                    # known lines of the newest deliveries -> work/exposures/standards.fits
    python -m romanspec.exposures measure --array N [--extra GLOB]   # one JSON per exposure
    python -m romanspec.exposures table                        # work/exposures.ecsv, repairs.yaml and exposures/exclude.yaml

No header keyword enters a decision (decision of 2026-12-24: "Dont assume based on headers, measure every exposure. Then decide."): unguided
exposures are often sharp, guided ones are not always.
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import yaml
from astropy.table import Table
from scipy.optimize import curve_fit
from scipy.special import ndtr

from . import config, logs, register
from .config import Config
from .geometry import NPIX, Geometry, Response, rows_from_samples

log = logging.getLogger("romanspec.exposures")
JUMP = 4                       # DQ bit JUMP_DET: a drifting star looks like a cosmic ray to the ramp fit
BINS = {"grism": ((10500, 12000), (13000, 14500), (15500, 17000), (17000, 18500)), "prism": ((8500, 10000), (10500, 12000), (13000, 14500), (15500, 17500))}
MAGS = {"grism": (14.5, 17.3), "prism": (15.0, 18.0)}   # Gaia G of the stars: bright, not saturated
HY, HX = 40, 12                # half size of a line stamp: rows, columns
KY, KX = 14, 9                 # the part of each stamp that is stored
FINE = np.arange(-12, 12.01, 0.1)
#: Limits. An exposure is one of about ten at a position in the shallowest fields (EDF-S, A3128: 8 to 12% of the weight), so a flux that
#: is wrong by 10% in it moves the stack by 1%, and lines wider by a quarter widen the stack by 2%. Sharp exposures scatter by 2% in
#: width and star flux and by 3% in line flux (633 exposures, 2026-12-24): the limits lie far outside that.
FLUX = 0.10          # largest error of the flux: of stars (bright, their pixels flagged as jumps) and of lines (faint) in an own-shape extraction
PROFILE = 0.10       # light of the stars lost with the trace profile in use (of the program and day, or the general one): beyond it the exposure
#                      gets its own. Only for losses: where the one in use seemed 12% too broad (1062, 1088 prism), an own one left larger residuals
WIDTH = 2.0          # trace width over the sharp exposures: beyond it the profile of the exposure is not one shape for all detectors
LINE_WIDTH = 1.25    # line width along the dispersion: a blurred line stays blurred, whatever the extraction does
SHIFT = 0.5          # rows (one output bin is about a row): a larger offset of the lines is corrected; it would widen the stack by 1%
SHIFT_MOST = 3.0     # rows: beyond it the lines of the exposure are not identified with certainty
SCATTER = 0.5        # px: offsets of the stars within a detector, after its median; the common alignment cannot follow more
NOISE = 1.25         # scatter of empty pixels over the error: the weight of an exposure rests on its errors
MOVED = (0.5, 1.05)  # share of jump pixels on star traces, trace width: only an exposure that moved is judged by its line stack, because
                     # the line stacks of single pointings differ by 10 to 20% for sharp exposures too (neighbors' light)


EXCLUDE = Path(__file__).parent / "data" / "exclude.yaml"
SHIFT_ERROR = 0.2     # rows, bootstrap over the lines: a shift is applied only when it is known better than this


def pixel_profile(x: np.ndarray, core: float, center: float, a: float, b: float, wide: float) -> np.ndarray:
    """Light per pixel of a Gaussian core and a wide Gaussian, integrated over the pixel."""
    one = lambda s: ndtr((x - center + 0.5) / s) - ndtr((x - center - 0.5) / s)  # noqa: E731
    return a * one(core) + b * one(wide)


def _star(v: np.ndarray, dx: np.ndarray, wave: np.ndarray, bins: tuple, start: float) -> list[list[float]] | None:
    """Per wavelength bin: core sigma, core and wing light, wing sigma, and the center (px)."""
    out = []
    for lo, hi in bins:
        m = (wave > lo) & (wave < hi)
        if m.sum() < 12:
            return None
        c = start
        for _ in range(8):
            a = np.where(abs(dx[m] - c) < 3.5, np.nan_to_num(v[m]), 0)
            if a.sum() <= 0:
                return None
            c = float((a * dx[m]).sum() / a.sum())
        level = np.nansum(np.where(abs(dx[m] - c) < 6, v[m], np.nan), 1)
        level = np.convolve(np.pad(level, 15, "edge"), np.ones(31) / 31, "valid")
        use = np.isfinite(v[m]) & (abs(dx[m] - c) < 12) & (level[:, None] > 0)
        x, z = (dx[m] - c)[use], np.clip((v[m] / np.where(level > 0, level, 1)[:, None])[use], -1, 2)
        best = None
        for s0 in (0.6, 2.5, 5.0):
            try:
                p, _ = curve_fit(pixel_profile, x, z, [s0, 0, 0.9, 0.15, 5.0], bounds=([0.2, -5, 0, 0, 2.5], [9, 5, 3, 3, 12]), max_nfev=200)
            except (RuntimeError, ValueError):
                continue
            r = float(((z - pixel_profile(x, *p)) ** 2).sum())
            best = (r, p) if best is None or r < best[0] else best
        if best is None:
            return None
        out.append([float(best[1][0]), float(best[1][2]), float(best[1][3]), float(best[1][4]), c + float(best[1][1])])
    return out


def _image(exp: object) -> tuple[np.ndarray, ...]:
    data, err = np.array(exp.science, np.float32), np.array(exp.error, np.float32)
    dq = exp.dq.astype(np.uint32)
    ok = ((dq & ~np.uint32(JUMP)) == 0) & np.isfinite(data) & np.isfinite(err) & (err > 0)
    data -= np.median(data[ok][::11])
    return data, err, ok, ok & ((dq & JUMP) > 0)


def stars(geo: Geometry, gaia: Table, image: tuple, response: Response, year: float, most: int = 12) -> list[dict]:
    """Trace profile, offset and flux of the isolated Gaia stars of one image."""
    data, err, ok, jump = image
    el = geo.element
    ra0, dec0 = (float(v) for v in geo.exposure.wcs(2043.5, 2043.5, with_bounding_box=False))
    c = np.cos(np.deg2rad(dec0))
    q = gaia[(np.hypot((gaia["ra"] - ra0) * c, gaia["dec"] - dec0) < 0.11) & (gaia["phot_g_mean_mag"] < 19.3)]
    if not len(q):
        return []
    dt = year - 2016
    ra = np.asarray(q["ra"] + np.nan_to_num(np.ma.filled(q["pmra"], 0)) * dt / 3.6e6 / c, float)
    dec = np.asarray(q["dec"] + np.nan_to_num(np.ma.filled(q["pmdec"], 0)) * dt / 3.6e6, float)
    g = np.asarray(q["phot_g_mean_mag"], float)
    wave, tx, ty = geo.sample(ra, dec)
    mx, my = np.nanmean(tx, 1), np.nanmean(ty, 1)
    off, out = np.arange(-60, 61), []
    noise = float(np.median(err[ok][::101]))
    for i in np.argsort(g):
        if not MAGS[el][0] < g[i] < MAGS[el][1] or len(out) >= most:
            continue
        near = (abs(mx - mx[i]) < 25) & (abs(my - my[i]) < 1100) & (g < g[i] + 2)
        near[i] = False
        if near.any():
            continue
        r = rows_from_samples(wave, tx[i:i + 1], ty[i:i + 1])
        if len(r.y) < (600 if el == "grism" else 150):
            continue
        col = np.rint(r.x).astype(int)[:, None] + off
        inside = (col >= 0) & (col < NPIX)
        col = np.clip(col, 0, NPIX - 1)
        dx = col - r.x[:, None]
        v = np.where(inside & ok[r.y[:, None], col], data[r.y[:, None], col], np.nan)
        v -= np.nanmedian(np.where(abs(dx) > 25, v, np.nan), 1)[:, None]
        mid = (r.wave > 13000) & (r.wave < 15000)
        whole = (r.wave > (11500 if el == "grism" else 10500)) & (r.wave < 16500)
        s = np.convolve(np.nan_to_num(np.nanmedian(v[whole], 0)), np.ones(3) / 3, "same")
        s[:15] = s[-15:] = 0
        j = int(np.argmax(s))
        if s[j] < 5 * noise / np.sqrt(3 * whole.sum()):
            continue
        fit = _star(v, dx, r.wave, BINS[el], float(off[j]))
        if fit is None:
            continue
        p0 = float(np.median([f[4] for f in fit]))
        trace = abs(dx - p0) < 3
        rate = np.nansum(np.where(abs(dx - p0) < 8, v, np.nan), 1)[mid] / np.maximum(response(r.wave[mid], r.dwave[mid]), 1e-30)
        out.append({"sca": geo.exposure_sca, "id": str(q["source_id"][i]), "g": float(g[i]), "x0": p0, "fit": fit, "flux": float(np.nanmedian(rate)),
                    "jump": float(jump[r.y[:, None], col][trace & inside].mean()), "bad": float((~ok)[r.y[:, None], col][trace & inside].mean())})
    return out


def line_stamps(geo: Geometry, lines: Table, image: tuple, response: Response, shift: float) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, float, int]]:
    """Cutouts around known lines over their expected counts, centered; valid and flagged pixels, weight, and the row of the line."""
    data, err, ok, jump = image
    ra0, dec0 = (float(v) for v in geo.exposure.wcs(2043.5, 2043.5, with_bounding_box=False))
    which = np.flatnonzero(np.hypot((lines["ra"] - ra0) * np.cos(np.deg2rad(dec0)), lines["dec"] - dec0) < 0.13)
    q = lines[which]
    if not len(q):
        return []
    wave, tx, ty = geo.sample(np.asarray(q["ra"], float), np.asarray(q["dec"], float))
    out = []
    for i in range(len(q)):
        r = rows_from_samples(wave, tx[i:i + 1], ty[i:i + 1])
        if len(r.y) < 100:
            continue
        o = np.argsort(r.wave)
        w0 = float(q["wave"][i])
        if not r.wave[o[0]] < w0 < r.wave[o[-1]]:
            continue
        y0 = float(np.interp(w0, r.wave[o], r.y[o]))
        k = int(np.argmin(abs(r.y - y0)))
        x0 = float(r.x[k]) + shift
        yc, xc = int(np.rint(y0)), int(np.rint(x0))
        if not (HY + 1 < yc < NPIX - HY - 2 and HX + 1 < xc < NPIX - HX - 2):
            continue
        counts = float(q["flux"][i]) / r.dwave[k] * float(response(r.wave[k:k + 1], r.dwave[k:k + 1])[0])
        box = np.s_[yc - HY - 1:yc + HY + 2, xc - HX - 1:xc + HX + 2]
        good = ok[box]
        a = np.where(good, data[box], np.nan)
        side = np.r_[0:HY - 9, HY + 12:2 * HY + 3]
        with np.errstate(all="ignore"):
            a = a - np.nanmedian(a[side], 0)
        # to the center of the middle pixel by linear interpolation
        fy, fx = y0 - yc, x0 - xc
        sh = lambda u: _move(u, fy, fx)  # noqa: E731
        e = float(np.median(err[box][good])) if good.any() else np.nan
        if counts > 0 and e > 0 and np.isfinite(a).mean() > 0.9:
            out.append((sh(np.nan_to_num(a)) / counts, sh(good.astype(np.float32)), jump[box][1:-1, 1:-1], 1 / ((e / counts) ** 2 + 0.01), int(which[i])))
    return out


def _move(u: np.ndarray, fy: float, fx: float) -> np.ndarray:
    """Value at (+fy, +fx) from the pixel centers, one pixel trimmed on each side."""
    y0, x0 = int(np.floor(fy)), int(np.floor(fx))
    wy, wx = fy - y0, fx - x0
    n, m = u.shape
    p = lambda a, b: u[1 + a:n - 1 + a, 1 + b:m - 1 + b]  # noqa: E731
    return (1 - wy) * ((1 - wx) * p(y0, x0) + wx * p(y0, x0 + 1)) + wy * ((1 - wx) * p(y0 + 1, x0) + wx * p(y0 + 1, x0 + 1))


def stack(stamps: list[tuple], drop: bool = False) -> np.ndarray:
    """Weighted mean of the stamps with outliers clipped; ``drop`` leaves the JUMP_DET pixels out."""
    a = np.array([s[0] for s in stamps])
    ok = np.array([s[1] for s in stamps]) > 0.99
    if drop:
        ok &= ~np.array([s[2] for s in stamps])
    w = np.array([s[3] for s in stamps])[:, None, None] * ok
    for _ in range(2):
        m = (w * a).sum(0) / np.maximum(w.sum(0), 1e-30)
        w = np.where(abs(a - m) * np.sqrt(np.array([s[3] for s in stamps]))[:, None, None] < 6 + 0.5 * abs(m) * np.sqrt(np.array([s[3] for s in stamps]))[:, None, None], w, 0)
    return ((w * a).sum(0) / np.maximum(w.sum(0), 1e-30)).astype(np.float32)


def measure(cfg: Config, name: str, paths: list[str], standards: Table) -> dict:
    """Everything that decides about one exposure, from its images; written to ``work/exposures/<name>.json`` and ``.npz``."""
    from roman_wfi_grizli.products import open_exposure
    gaia, reg = Table.read(cfg.gaia / "gaia_dr3.fits"), cfg.registration(name)
    found, noise, images, info = [], [], [], {}
    for path in paths:
        with open_exposure(path) as exp:
            geo, image = Geometry(exp, reg if reg.exists() else None), _image(exp)
            data, err, ok, jump = image
            year = float(np.round(exp.obstime.jyear, 3)) if hasattr(exp.obstime, "jyear") else 2026.9
            response = Response(cfg, geo.element, geo.exposure_sca)
            found += stars(geo, gaia, image, response, year)
            pair = ok[::3, 1:] & ok[::3, :-1]
            d = (data[::3, 1:] - data[::3, :-1])[pair]
            noise.append([geo.exposure_sca, float(1.4826 * np.median(abs(d)) / np.sqrt(2) / np.median(err[::3, 1:][pair])), float(np.median(err[::3, 1:][pair]))])
            q = standards[np.asarray(standards["element"]).astype(str) == geo.element]
            info = {"element": geo.element, "start": str(getattr(exp.obstime, "isot", exp.obstime))[:19]}
            # the reduction aligns the traces of each detector on its sources (detector._align); here on its stars
            own = [s["x0"] for s in found if s["sca"] == geo.exposure_sca]
            shift = float(np.median(own)) if len(own) >= 4 else 0.0
            images.append([(*v, geo.exposure_sca) for v in line_stamps(geo, q, image, response, shift)])
    stamps = [s for im in images for s in im]
    out = cfg.work / "exposures"
    out.mkdir(parents=True, exist_ok=True)
    if len(stamps) >= 8:
        np.savez_compressed(out / f"{name}.npz", keep=stack(stamps), drop=stack(stamps, True), jump=np.mean([s[2] for s in stamps], 0).astype(np.float32))
        cut = np.s_[HY - KY:HY + KY + 1, HX - KX:HX + KX + 1]
        np.savez(out / f"{name}_lines.npz", stamp=np.array([s[0][cut] for s in stamps], np.float32), valid=np.array([s[1][cut] > 0.99 for s in stamps]),
                 weight=np.array([s[3] for s in stamps], np.float32), line=np.array([s[4] for s in stamps]), sca=np.array([s[5] for s in stamps]))
    d = {"name": name, **info, "registered": reg.exists(), "line_shift": register.line_shift(reg) if reg.exists() else 0.0, "images": len(paths), "stars": found, "noise": noise, "lines": len(stamps),
         "line_snr": float(np.sqrt(sum(s[3] for s in stamps)))}
    (out / f"{name}.json").write_text(json.dumps(d))
    return d


def standards(cfg: Config, snr: float = 15.0) -> Table:
    """Bright lines of compact, clean sources in the newest deliveries of all fields."""
    rows = []
    for f in sorted((cfg.root / "deliver").glob("LATEST_*")):
        folder = Path(f.read_text().strip())
        t = Table.read(folder / "summary.fits")
        k = (t["n_credible"] > 0) & (t["line_snr"] > snr) & (np.asarray(t["size"], float) < 0.2) & ~np.asarray(t["star"], bool) & (np.asarray(t["contam"], float) < 0.5)
        k &= np.asarray(t["tier"]).astype(str) == "A"
        rows += [(str(r["name"]), str(r["element"]), float(r["ra"]), float(r["dec"]), float(r["line_wave"]), float(r["line_flux"]), float(r["line_snr"])) for r in t[k]]
    out = Table(rows=rows, names=("name", "element", "ra", "dec", "wave", "flux", "snr"))
    (cfg.work / "exposures").mkdir(parents=True, exist_ok=True)
    out.write(cfg.work / "exposures/standards.fits", overwrite=True)
    return out


def listing(cfg: Config, extra: str = "") -> dict[str, list[str]]:
    """Images on disk by exposure: the index, and more files (a pattern), which are measured without being used."""
    got = defaultdict(list)
    for r in Table.read(cfg.index):
        got[str(r["exposure"])].append(str(r["path"]))
    for p in sorted(glob.glob(extra)) if extra else []:
        got[Path(p).name.split("_wfi")[0]].append(p)
    return dict(sorted(got.items()))


def _light(fit: list[float]) -> np.ndarray:
    """Trace profile of a star (light per px on ``FINE``, centered), from the numbers of :func:`_star`."""
    core, a, b, wide, _ = fit
    p = pixel_profile(FINE, core, 0.0, a, b, wide)
    return p / (p.sum() * 0.1)


def _found(cfg: Config, d: dict, start: str) -> float:
    """Light of the stars of an exposure that an extraction finds with the trace profile in use."""
    from . import calibrate, profiles
    p = np.interp(FINE, profiles.GRID, profiles.load(calibrate.profile_path(cfg, d["element"], int(d["name"][1:6]), start[:10]))[0])
    p /= p.sum() * 0.1
    return float(np.median([np.mean([(_light(b) * p).sum() / (p * p).sum() for b in s["fit"]]) for s in d["stars"]]))


def _r80(p: np.ndarray) -> float:
    """Distance (px) from the trace that holds 80% of the light within 12 px."""
    half = np.cumsum((p + p[::-1])[len(p) // 2:]) - 0.5 * (p + p[::-1])[len(p) // 2]
    return float(np.interp(0.8, half / half[-1], FINE[len(p) // 2:]))


def _center(s: np.ndarray, start: tuple[float, float] | None = None) -> tuple[float, float, float, float]:
    """Center (rows, columns from the predicted place) and sigma (rows, columns) of a line stack, in a Gaussian window that follows them."""
    y, x = np.mgrid[-HY:HY + 1, -HX:HX + 1].astype(float)
    if start is None:   # the brightest 5 x 5 px
        k = np.ones(5)
        b = np.apply_along_axis(np.convolve, 0, np.apply_along_axis(np.convolve, 1, s, k, "same"), k, "same")
        b[:3], b[-3:], b[:, :3], b[:, -3:] = -9, -9, -9, -9
        start = tuple(float(v) for v in (y.flat[int(np.argmax(b))], x.flat[int(np.argmax(b))]))
    (cy, cx), sy, sx = start, 2.0, 2.0
    for _ in range(60):
        w = np.exp(-0.5 * (((y - cy) / sy) ** 2 + ((x - cx) / sx) ** 2)) * s
        t = w.sum()
        if t <= 0:
            return np.nan, np.nan, np.nan, np.nan
        ny, nx = float((w * y).sum() / t), float((w * x).sum() / t)
        vy, vx = float((w * (y - ny) ** 2).sum() / t), float((w * (x - nx) ** 2).sum() / t)
        cy, cx = float(np.clip(ny, -HY + 4, HY - 4)), float(np.clip(nx, -HX + 2, HX - 2))
        # for a Gaussian the windowed variance is half of its own when the window has its size
        sy, sx = (float(np.clip(np.sqrt(2 * max(v, 0.05)), 0.7, top)) for v, top in ((vy, 12.0), (vx, 6.0)))
    return cy, cx, sy, sx


def recovered(s: np.ndarray, ref: np.ndarray, dy: float = 0.0, dx: float = 0.0) -> float:
    """Line flux that an extraction with the reference shape finds in ``s``, over that of the reference; ``dy, dx``: where it looks."""
    from scipy.ndimage import shift
    box = np.s_[HY - 9:HY + 10, HX - 7:HX + 8]
    p = shift(ref, (dy, dx), order=1)[box]
    return float((s[box] * p).sum() / (ref[box] ** 2).sum())


def _clean(total: dict[int, list]) -> tuple[dict[int, np.ndarray], np.ndarray]:
    """Reference stamps of the lines that look like a line (over their flux), and their median shape.

    The cutouts contain the light of neighbors, which changes with the roll angle: a line that sits on such light in the reference is
    too faint in every exposure at another angle.
    """
    ref = {k: np.where(t[1] > 0, t[0] / np.maximum(t[1], 1e-30), 0) for k, t in total.items() if t[2] >= 4}
    if len(ref) < 30:
        return {}, np.zeros((2 * KY + 1, 2 * KX + 1))
    a = np.array(list(ref.values()))
    core = np.s_[:, KY - 9:KY + 10, KX - 6:KX + 7]
    shape = np.median(a, 0)
    for _ in range(3):
        p = shape[core[1:]]
        flux = (a[core] * p).sum((1, 2)) / (p**2).sum()
        like = (a[core] * p).sum((1, 2)) / np.sqrt((a[core] ** 2).sum((1, 2)) * (p**2).sum()).clip(1e-9)
        good = (like > 0.85) & (flux > 0.4) & (flux < 2.5)
        if good.sum() < 20:
            break
        shape = np.median(a[good] / flux[good, None, None], 0)
    return {k: v for k, v, g in zip(ref, a, good, strict=True) if g}, shape


def _paired(c: dict[str, np.ndarray], ref: dict[int, np.ndarray], shape: np.ndarray) -> dict[str, float]:
    """Median line of an exposure against the same clean lines in the sharp exposures."""
    core = np.s_[KY - 9:KY + 10, KX - 6:KX + 7]
    p = shape[core]
    norm = lambda v: float((v[core] * p).sum() / (p**2).sum())  # noqa: E731
    k = [i for i, (n, v) in enumerate(zip(c["line"], c["valid"], strict=True)) if int(n) in ref and v[KY - 4:KY + 5, KX - 4:KX + 5].mean() > 0.9]
    if len(k) < 20:
        return {"n_pair": len(k)}
    b = np.array([ref[int(c["line"][i])] for i in k])
    size = np.array([norm(v) for v in b])
    a = np.where(c["valid"][k], c["stamp"][k], np.nan) / size[:, None, None]
    b = b / size[:, None, None]
    bright, sca = c["weight"][k] > np.median(c["weight"][k]), c["sca"][k]
    full = lambda v: np.pad(np.nan_to_num(v), ((HY - KY,) * 2, (HX - KX,) * 2))  # noqa: E731
    mid = lambda v: np.nanmedian(v, 0)  # noqa: E731
    s, m = full(mid(a)), full(mid(b))
    my, mx, msy, msx = _center(m, (0.0, 0.0))
    cy, cx, sy, sx = _center(s)
    dy = []
    for z in np.unique(sca):
        if (sca == z).sum() >= 15:
            dy.append(_center(full(mid(a[sca == z])), (cy, cx))[0] - _center(full(mid(b[sca == z])), (0.0, 0.0))[0])
    # what an extraction with the shape of this exposure finds: all the light of the line, wherever it went within the aperture
    def total(v: np.ndarray, y: float, x: float) -> float:
        yy, xx = np.mgrid[-HY:HY + 1, -HX:HX + 1]
        return float((v * np.clip(6.5 + 0.5 - abs(yy - y), 0, 1) * np.clip(4.5 + 0.5 - abs(xx - x), 0, 1)).sum())
    whole = total(s, cy, cx) / total(m, my, mx)
    one = np.array([norm(np.nan_to_num(v)) for v in a])
    parts = [recovered(full(mid(a[q])), full(mid(b[q])), cy - my, cx - mx) for q in (bright, ~bright)]
    return {"n_pair": len(k), "line_flux": recovered(s, m), "line_flux_centered": recovered(s, m, cy - my, cx - mx), "line_dy": cy - my, "line_dx": cx - mx,
            "line_width_y": sy / msy, "line_width_x": sx / msx, "line_err": float(1.2533 * 1.4826 * np.median(abs(one - np.median(one))) / np.sqrt(len(k))),
            "line_dy_sca": float(1.4826 * np.median(abs(np.array(dy) - np.median(dy)))) if len(dy) >= 4 else np.nan, "line_own": whole,
            "line_own_snr": float(whole / np.sqrt(sy / msy * sx / msx)), "line_faint_bright": parts[1] / parts[0] if parts[0] > 0 else np.nan}


def _shift_error(c: dict[str, np.ndarray], ref: dict[int, np.ndarray], shape: np.ndarray, times: int = 40) -> float:
    """Error of ``line_dy``: half the 16 to 84% range over samples of the lines, drawn with replacement."""
    rng, i = np.random.default_rng(0), np.flatnonzero([int(k) in ref for k in c["line"]])
    got = [_paired({k: v[q] for k, v in c.items()}, ref, shape).get("line_dy", np.nan) for q in (rng.choice(i, len(i)) for _ in range(times))]
    return float(np.diff(np.nanpercentile(got, [16, 84]))[0] / 2) if np.isfinite(got).sum() > times / 2 else np.nan


def _inside(centers: dict[str, list[float]], ra: float, dec: float) -> bool:
    """Whether a detector lies in the area of a field (``slurm/fields.yaml``: center in degrees, radius in arcsec), as ``slurm/plan.py`` cuts."""
    return any(np.hypot((a - ra) * np.cos(np.deg2rad(d)), d - dec) <= size / 3600 + 0.15 for a, d, size in centers.values())


def gather(cfg: Config) -> Table:
    """All measurements in one table, each against the same detector (stars) or field (lines) in the sharp half of the exposures."""
    idx = Table.read(cfg.index)
    first = {str(e): i for i, e in enumerate(np.asarray(idx["exposure"]).astype(str))}
    centers = {f: v["area"] for f, v in cfg.fields.items()}
    got = {}
    for f in sorted((cfg.work / "exposures").glob("r*.json")):
        d = json.loads(f.read_text())
        i = first.get(d["name"])
        if i is None or _inside(centers, float(idx["ra"][i]), float(idx["dec"][i])):
            got[d["name"]] = d
    light = {n: [[_light(b) for b in s["fit"]] for s in d["stars"]] for n, d in got.items()}
    r80 = {n: np.array([[_r80(p) for p in s] for s in v]) for n, v in light.items()}
    rows = []
    for el in ("grism", "prism"):
        names = [n for n in got if got[n]["element"] == el and len(got[n]["stars"]) >= 5]
        sharp = {n for n in names if n in first and np.median(r80[n]) <= np.median([np.median(r80[m]) for m in names])}
        pool: dict[tuple, list] = defaultdict(list)
        flux: dict[str, list] = defaultdict(list)
        for n in sharp:
            for s, p in zip(got[n]["stars"], light[n], strict=True):
                flux[s["id"]].append(s["flux"])
                for b in range(4):
                    pool[s["sca"], b].append(p[b])
        ref = {k: np.median(v, 0) for k, v in pool.items() if len(v) >= 8}
        size = {k: _r80(v) for k, v in ref.items()}
        # for the lines: every exposure that is as sharp as these within 8%, so that each field has its own
        ratio = {n: np.median([np.mean([q[b] / size[z["sca"], b] for b in range(4)]) for z, q in zip(got[n]["stars"], r80[n], strict=True) if all((z["sca"], b) in ref for b in range(4))] or [9]) for n in names}
        sharp = {n for n in names if n in first and got[n]["registered"] and ratio[n] < 1.08}   # without a registration the lines are in the wrong place
        # a field without two exposures in the sharpest half has its star fluxes from these: all 24 of EDF-S went untested, two bad ones among them (2026-12-24)
        near: dict[str, list] = defaultdict(list)
        for n in sharp:
            for s in got[n]["stars"]:
                near[s["id"]].append(s["flux"])
        for k, v in near.items():
            if len(flux[k]) < 2 <= len(v):
                flux[k] = v
        where = {}
        for n in names:
            i = first.get(n)
            ra, dec = (float(idx["ra"][i]), float(idx["dec"][i])) if i is not None else (264.3, 73.1)
            where[n] = min(centers, key=lambda f: np.hypot((centers[f][0] - ra) * np.cos(np.deg2rad(dec)), centers[f][1] - dec))
        # each known line as the sharp exposures see it; an exposure is compared with the same lines in the others
        cuts = {n: dict(np.load(cfg.work / f"exposures/{n}_lines.npz")) for n in names if (cfg.work / f"exposures/{n}_lines.npz").exists()}
        total: dict[int, list] = defaultdict(lambda: [0.0, 0.0, 0])
        for n in sharp & set(cuts):
            c = cuts[n]
            for a, v, w, k in zip(c["stamp"], c["valid"], c["weight"], c["line"], strict=True):
                t = total[int(k)]
                t[0], t[1], t[2] = t[0] + w * np.where(v, a, 0), t[1] + w * v, t[2] + 1
        ref_lines, shape = _clean(total)
        log.info("%s: %d of %d known lines are clean", el, len(ref_lines), len(total))
        for n in names:
            d, i = got[n], first.get(n)
            q = [(s, p, r) for s, p, r in zip(d["stars"], light[n], r80[n], strict=True) if all((s["sca"], b) in ref for b in range(4))]
            loss = np.array([np.mean([(p[b] * ref[s["sca"], b]).sum() / (ref[s["sca"], b] ** 2).sum() for b in range(4)]) for s, p, _ in q])
            wide = np.array([np.mean([r[b] / size[s["sca"], b] for b in range(4)]) for s, _, r in q])
            x0 = np.array([s["x0"] for s, *_ in q])
            f = np.array([(s["flux"] / np.median(flux[s["id"]]), s["g"], s["jump"]) for s, *_ in q if len(flux[s["id"]]) >= 2 and s["bad"] < 0.04 and s["g"] > MAGS[el][0] + 1]).reshape(-1, 3)   # not saturated
            spread = lambda v: float(1.4826 * np.median(abs(v - np.median(v)))) if len(v) else np.nan  # noqa: E731
            row = {"exposure": n, "element": el, "program": int(n[1:6]), "field": where[n], "start": str(idx["start"][i])[:19] if i is not None else d.get("start", ""),
                   "exptime": float(idx["exptime"][i]) if i is not None else np.nan, "pa": float(idx["pa"][i]) if i is not None else np.nan,
                   "registered": d["registered"], "line_shift": d.get("line_shift", 0.0), "images": d["images"], "n_star": len(q), "width": float(np.median(wide)), "width_sca": spread(np.array([np.median(wide[[s["sca"] == k for s, *_ in q]]) for k in {s["sca"] for s, *_ in q}])),
                   "star_recovered": float(np.median(loss)), "star_dx": float(np.median(x0)), "star_dx_scatter": spread(x0),
                   "star_dx_left": spread(np.array([x - np.median(x0[[t[0]["sca"] == s["sca"] for t in q]]) for x, (s, *_) in zip(x0, q, strict=True)])), "star_flux": float(np.median(f[:, 0])) if len(f) else np.nan,
                   "star_flux_n": len(f), "jump": float(np.nanmedian([s["jump"] for s, *_ in q])) if q else np.nan, "bad": float(np.median([s["bad"] for s, *_ in q])),
                   "noise": float(np.median([v[1] for v in d["noise"]])), "err": float(np.median([v[2] for v in d["noise"]])), "n_line": d["lines"], "line_snr": d["line_snr"]}
            row |= dict.fromkeys(("line_flux", "line_dy", "line_dx", "line_width_y", "line_width_x", "line_flux_centered", "line_err", "line_dy_err", "line_dy_sca", "line_own", "line_own_snr", "line_faint_bright"), np.nan) | {"n_pair": 0}
            row["star_found"] = _found(cfg, d, row["start"])
            if n in cuts:
                row |= _paired(cuts[n], ref_lines, shape)
                if abs(row["line_dy"]) > SHIFT:
                    row["line_dy_err"] = _shift_error(cuts[n], ref_lines, shape)
            rows.append(row)
    return Table(rows=rows)


def verdict(r: dict, rejected: bool = False) -> tuple[str, str, str]:
    """Verdict (``use``, ``repair`` or ``reject``), the repairs (``profile``, ``shift``) and the numbers behind them, for one row of the table.

    An exposure that is ``rejected`` already gets no allowance for the error of its line flux. Otherwise one on the limit comes and goes with
    the other exposures: r0108801001001011001_0016 went from 0.843 to 0.849 and would have been used (2026-12-25).
    """
    if not r["n_star"] >= 15:
        return "reject", "", f"only {r['n_star']} usable stars"
    known = lambda k: np.isfinite(r[k])  # noqa: E731
    lines = r["registered"] and r["n_pair"] >= 20 and known("line_own")
    moved = not r["jump"] <= MOVED[0] or r["width"] > MOVED[1]   # an unknown share counts as moved
    faults, repair = [] if r["registered"] else ["no stellar registration, so its lines could not be tested"], []
    if r["width"] > WIDTH:
        faults.append(f"traces {r['width']:.1f} times as wide")
    if r["width"] > 1.3 and not known("star_flux") and not lines:
        faults.append(f"traces {r['width']:.1f} times as wide and no common star or line to check the flux")
    if known("star_flux") and abs(r["star_flux"] - 1) > FLUX:
        faults.append(f"star flux {r['star_flux']:.2f}")
    if r["star_dx_left"] > SCATTER:
        faults.append(f"stars scatter by {r['star_dx_left']:.1f} px within a detector")
    if r["noise"] > NOISE:
        faults.append(f"noise {r['noise']:.2f} times the error")
    if lines and moved:
        if abs(r["line_own"] - 1) > FLUX + (0 if rejected else 2 * r["line_err"]):
            faults.append(f"line flux {r['line_own']:.2f}")
        if r["line_width_y"] > LINE_WIDTH:
            faults.append(f"lines {r['line_width_y']:.2f} times as wide")
        if abs(r["line_dy"]) > SHIFT_MOST:
            faults.append(f"lines off by {r['line_dy']:+.1f} rows")
    if r["star_found"] < 1 - PROFILE:
        repair.append("profile")
    if lines and moved and abs(r["line_dy"]) > SHIFT:
        repair.append("shift")
        if not r["line_dy_err"] < SHIFT_ERROR:
            faults.append(f"lines off by {r['line_dy']:+.1f} rows, known to {r['line_dy_err']:.2f} only")
    if faults:
        return "reject", "", ", ".join(faults)
    why = [f"the trace profile in use finds {r['star_found']:.2f} of the light"] if "profile" in repair else []
    why += [f"lines off by {r['line_dy']:+.1f} rows"] if "shift" in repair else []
    return ("repair", "+".join(repair), ", ".join(why)) if repair else ("use", "", "" if known("star_flux") else "star flux not tested: no star in two sharp exposures")


def exclusions(t: Table, old: str, repaired: dict[str, dict]) -> str:
    """Text of ``slurm/exclude.yaml`` from the verdicts, with the comments of the old one; ``index.left_out`` reads it."""
    out = {str(r["exposure"]): f"measured: {r['why']}" for r in t if r["verdict"] == "reject"}
    out |= {str(r["exposure"]): f"not repaired yet ({r['repair']}): {r['why']}" for r in t if r["verdict"] == "repair" and not set(r["repair"].split("+")) <= set(repaired.get(str(r["exposure"]), {}))}
    head = "".join(x + "\n" for x in old.split("\n") if x.startswith("#"))
    return head + yaml.safe_dump({"exposures": out, "days": [], "programs": {}}, width=200, sort_keys=False)


def decide(cfg: Config, t: Table) -> list[str]:
    """Add the verdicts, make the repairs, and write the exclusions to ``cfg.work/exposures/exclude.yaml``; returns the exposures to measure again.

    The file replaces ``slurm/exclude.yaml`` once its differences were read. A repair is made when the limits ask for it and it passes its own
    test; from then on it is in ``work/repairs.yaml``, and the images of the exposure are reduced again (:func:`romanspec.detector.current`).
    """
    done, again = {k: dict(v) for k, v in register.repairs(cfg).items()}, []
    rows, before = [], (yaml.safe_load(EXCLUDE.read_text()) or {}).get("exposures") or {}
    for r in t:
        name = str(r["exposure"])
        v = verdict(dict(zip(t.colnames, r, strict=True)), rejected=name in before)
        if v[0] == "repair" and "profile" in v[1] and "profile" not in done.get(name, {}):
            light = own_profile(cfg, name, str(r["element"]))
            if abs(light - 1) > FLUX / 2:
                v = "reject", "", f"{v[2]}, its own profile {light:.2f}"
            else:
                done.setdefault(name, {})["profile"] = round(light, 3)
                log.info("%s: own trace profile, light found %.2f -> %.2f", name, r["star_found"], light)
        elif v[0] != "repair" or "profile" not in v[1]:   # the profile of the day was made again and fits now
            done.get(name, {}).pop("profile", None)
        if v[0] == "repair" and "shift" in v[1]:
            f = cfg.registration(name)
            if abs(register.line_shift(f) - r["line_shift"]) < 0.01:   # else it was moved after it was measured
                register.shift(f, float(r["line_dy"]))
                log.info("%s: moved by %+.2f +- %.2f rows along the dispersion", name, r["line_dy"], r["line_dy_err"])
            done.setdefault(name, {})["shift"] = round(register.line_shift(f), 3)   # also when an earlier run stopped before it was noted
            again.append(name)
        rows.append(v)
    for k, column in enumerate(("verdict", "repair", "why")):
        t[column] = [str(v[k]) for v in rows]
    done = {k: v for k, v in done.items() if v}
    if done != register.repairs(cfg):
        f = cfg.work / "repairs.yaml"
        f.with_suffix(".new").write_text(yaml.safe_dump(done))
        f.with_suffix(".new").replace(f)
    (cfg.work / "exposures/exclude.yaml").write_text(exclusions(t, EXCLUDE.read_text(), done))
    return again


def _profile(cfg: Config, stars: list[dict], element: str) -> np.ndarray:
    """Trace profile of some stars of an exposure, with the wings of the common one."""
    from . import profiles
    common = np.load(cfg.psf(element))["psf"] if cfg.psf(element).exists() else profiles.gaussians()
    mid = np.median([pixel_profile(profiles.GRID, f[0], 0.0, f[1], f[2], f[3]) / (f[1] + f[2]) for s in stars for f in s["fit"]], 0)
    near = abs(profiles.GRID) < 12
    mid *= common[near].sum() / mid[near].sum()
    w = np.clip((abs(profiles.GRID) - 6) / 4, 0, 1)
    p = mid * (1 - w) + common * w
    return p / (p.sum() * profiles.STEP)


def own_profile(cfg: Config, name: str, element: str) -> float:
    """Write the trace profile of one exposure (:func:`register.profile_file`); returns the light that the profile of one half of the stars finds of the other half."""
    from . import profiles
    found = json.loads((cfg.work / f"exposures/{name}.json").read_text())["stars"]
    np.savez(register.profile_file(cfg, name), psf=_profile(cfg, found, element))
    half = [np.interp(FINE, profiles.GRID, _profile(cfg, found[k::2], element)) for k in (0, 1)]
    half = [p / (p.sum() * 0.1) for p in half]   # as _light
    light = [np.median([(_light(f) * half[1 - k]).sum() / (half[1 - k] ** 2).sum() for s in found[k::2] for f in s["fit"]]) for k in (0, 1)]
    return float(max(light, key=lambda v: abs(v - 1)))   # the worse half


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("command", choices=("standards", "measure", "count", "table"))
    p.add_argument("--array", type=int, default=1)
    p.add_argument("--nproc", type=int, default=1, help="exposures measured at once after a repair (table)")
    p.add_argument("--extra", default="", help="more L2 images to measure, a file pattern")
    p.add_argument("--match", default="", help="only exposures with this in the name")
    p.add_argument("--again", action="store_true", help="measure exposures that have a result too")
    a = p.parse_args(argv)
    cfg = config.load()
    logs.setup(cfg.work / "logs" / f"exposures_{a.command}_{os.environ.get('SLURM_ARRAY_TASK_ID', 0)}_{os.getpid()}.log")
    if a.command == "standards":
        log.info("%d known lines", len(standards(cfg)))
        return
    if a.command == "table":
        t = gather(cfg)
        moved, files = decide(cfg, t), listing(cfg, a.extra)
        if moved:   # a shift is right when the lines are found in their place afterwards
            lines = Table.read(cfg.work / "exposures/standards.fits")
            with ProcessPoolExecutor(a.nproc, get_context("spawn")) as pool:
                list(pool.map(measure, [cfg] * len(moved), moved, [files[n] for n in moved], [lines] * len(moved)))
            t = gather(cfg)
            for n in decide(cfg, t):
                raise RuntimeError(f"{n} is still off after its shift")
        t.write(cfg.work / "exposures.ecsv", overwrite=True)
        return
    todo = [(n, f) for n, f in listing(cfg, a.extra).items() if a.match in n]
    if a.command == "count":
        print(len(todo))
        return
    lines = Table.read(cfg.work / "exposures/standards.fits")
    # the share of a task is fixed before finished exposures are skipped: the list would shrink while others run
    mine = todo[int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))::a.array] if a.array > 1 else todo
    for n, f in mine:
        if not a.again and (cfg.work / f"exposures/{n}.json").exists():
            continue
        d = measure(cfg, n, f, lines)
        log.info("%s: %d images, %d stars, %d lines", n, len(f), len(d["stars"]), d["lines"])


if __name__ == "__main__":
    main()
