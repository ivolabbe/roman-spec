"""Zeroth orders of the grism: where bright sources throw a second, compact image, how it looks, and how bright it is.

The zeroth order of a source lies about 1384 rows below it, so parents above the detector count too. In the spectrum of another source it
is a spot of some 500 Angstrom that passes for an emission line. Positions: GDPS optical model of 2026-12-14 (order 0). Shape and
brightness: stacks of stars in our own images (:func:`stack`). The idea of an empirical template with a slow rise, a sharp end and a knot is
that of the community pipeline github.com/brantr/roman-grism-analysis (docs/findings.md, December 2026).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
from astropy.table import Table
from roman_wfi_grizli import gdps
from roman_wfi_grizli.field import FieldRegistration
from roman_wfi_grizli.roman_trace import _select_model

from scipy.ndimage import gaussian_filter, shift
from scipy.spatial import cKDTree

from . import sources
from .config import Config
from .geometry import NPIX

log = logging.getLogger(__name__)
WAVE0 = 15000.0          # Angstrom, wavelength of the reference position
FAINT = 0.2              # a zeroth order is left out when its peak stays below this many times the pixel noise
FIT = 10.0               # predicted S/N from which its brightness is fitted, not only predicted
BOUNDS = (0.5, 1.6)      # fitted over predicted brightness (the scatter of single stars is 0.2)
WRONG = 0.10             # relative error of the model of a single star (profile and position), see ``Zeroth.error``
PIXEL_PSF = 1.25         # px, half-light radius that the catalogs give for a point source


@cache
def templates() -> dict[str, np.ndarray]:
    """``shape [18, row, col]`` of unit sum with its ``rows`` and ``cols`` around the position, ``fraction [18]`` of the first-order counts, and
    ``offset [18, (y, x), (1, u, v)]`` of the measured position from the optical model, with u, v = (pixel - 2044) / 2044.

    From 15,805 images of 984 stars of 15.3 to 17.3 mag in A3128 and PFAC (programs 1061 and 1088, 63 exposures, 2026-12-23).
    """
    return dict(np.load(Path(__file__).parent / "data" / "zeroth_order.npz"))


@dataclass
class Zeroth:
    """Zeroth orders on one detector image."""

    model: np.ndarray     # DN/s, to be subtracted
    error: np.ndarray     # DN/s, what the model may be wrong by; belongs into the variance
    mask: np.ndarray      # pixels where that exceeds three times the noise
    hits: Table           # parent (index), x, y, counts, fitted over predicted counts (nan: only predicted)


def positions(exposure: object, registration: Path | None, ra: np.ndarray, dec: np.ndarray, order: int = 0, wave: np.ndarray | tuple = (WAVE0,)) -> tuple[np.ndarray, np.ndarray]:
    """Detector position ``x, y [source, wave]`` of an order for sources anywhere around the detector; NaN where the model has none.

    A source beyond the calibrated margin of this detector is traced from the nearest detector whose margin holds it.
    """
    ra, dec = np.atleast_1d(np.asarray(ra, float)), np.atleast_1d(np.asarray(dec, float))
    model, own = _select_model("G150", None), int(exposure.detector[-2:])
    x, y = np.full((2, len(ra), len(wave)), np.nan)
    fx, fy = gdps.field_angles(exposure, ra, dec)
    focal = np.stack((fx, fy), axis=-1) * 3600
    near = np.isfinite(fx) & (abs(model.field_pixels(own, focal) - NPIX / 2) < (2800, 4300)).all(axis=1)
    apart = np.array([np.linalg.norm(model.field_pixels(s, focal) - NPIX / 2, axis=1) for s in range(1, 19)])
    apart[own - 1] -= 1000    # its own detector first, as for the first order
    todo = near.copy()
    for rank in range(4):
        sca = np.argsort(apart, axis=0)[rank] + 1
        for s in np.unique(sca[todo]):
            i = np.flatnonzero(todo & (sca == s))
            px, py = model.field_to_sca(int(s), fx[i], fy[i])
            ux, uy = model.distortion.transform(int(s), px, py, inverse=True)
            ok = np.isfinite(ux) & np.isfinite(uy)
            if ok.any():
                t = model.trace(int(s), px[ok], py[ok], order=order, wavelength=np.asarray(wave, float), output_detector=own)
                x[i[ok]], y[i[ok]] = t.x, t.y
                todo[i[ok]] = False
    if registration is not None:
        dx, dy = FieldRegistration.read(registration).shift
        x, y = x + dx, y + dy
    return x, y


def beyond(cat: dict[str, np.ndarray], gaia: Table, gmax: float = 17.5, epoch: float = 2026.9) -> dict[str, np.ndarray]:
    """Gaia stars more than 60 arcsec outside the catalog, in the form of the catalog (inside, ``sources.add_gaia`` has added them).

    Their zeroth orders reach detectors that the catalog covers. Band fluxes from color relations of the stars in the catalog.
    """
    cosd = np.cos(np.deg2rad(np.median(cat["dec"])))
    g = {k: np.ma.filled(np.ma.asarray(gaia[k], float), np.nan) for k in ("ra", "dec", "pmra", "pmdec", "phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag")}
    ra = g["ra"] + np.nan_to_num(g["pmra"]) * (epoch - 2016) / 3.6e6 / np.cos(np.deg2rad(g["dec"]))
    dec = g["dec"] + np.nan_to_num(g["pmdec"]) * (epoch - 2016) / 3.6e6
    mag, color = g["phot_g_mean_mag"], g["phot_bp_mean_mag"] - g["phot_rp_mean_mag"]
    color = np.where(np.isfinite(color), color, np.nanmedian(color))
    sep, near = cKDTree(np.column_stack((cat["ra"] * cosd, cat["dec"]))).query(np.column_stack((ra * cosd, dec)))
    ok = (sep * 3600 < 0.4) & cat["star"][near] & ~cat["sat"][near] & (mag > 16) & (mag < 18.5)
    reach = (abs(dec - np.median(cat["dec"])) < np.ptp(cat["dec"]) / 2 + 0.3) & (abs(ra - np.median(cat["ra"])) * cosd < np.ptp(cat["ra"]) * cosd / 2 + 0.3)
    new = (sep * 3600 >= 60) & (mag < gmax) & reach
    flux = np.full((int(new.sum()), len(cat["pivot"])), np.nan)
    if ok.sum() >= 30:
        x = np.clip(color, *np.percentile(color[ok], [1, 99]))
        for b in range(len(cat["pivot"])):
            with np.errstate(invalid="ignore", divide="ignore"):
                y = 31.4 - 2.5 * np.log10(cat["flux"][near, b]) - mag
            use = ok & np.isfinite(y)
            if use.sum() >= 30:
                use &= abs(y - np.median(y[use])) < 1.5
                flux[:, b] = 10 ** (0.4 * (31.4 - mag[new] - np.polyval(np.polyfit(x[use], y[use], 2), x[new])))
    keep = np.isfinite(flux).any(axis=1)
    n, ref = int(keep.sum()), int(np.argmin(abs(cat["pivot"] - 15770)))
    with np.errstate(divide="ignore", invalid="ignore"):
        faint = 31.4 - 2.5 * np.log10(np.where(np.isfinite(flux[:, ref]), flux[:, ref], np.nanmax(flux, axis=1, initial=1e-9)))
    return {"id": -np.flatnonzero(new)[keep] - 1, "ra": ra[new][keep], "dec": dec[new][keep], "r50": np.full(n, 0.14), "star": np.ones(n, bool),
            "mag": faint[keep], "flux": flux[keep], "pivot": cat["pivot"]}


_PARENTS: dict[str, dict[str, np.ndarray]] = {}


def parents(cfg: Config, field: str) -> dict[str, np.ndarray]:
    """All sources that may throw a zeroth order on an image of a field: its catalog and the Gaia stars around it. Read once per process."""
    name = str(sources.cache_file(cfg, field))
    if name not in _PARENTS:
        cat, around = sources.load(cfg, field), None
        if (cfg.gaia / "gaia_dr3.fits").exists():
            around = beyond(cat, Table.read(cfg.gaia / "gaia_dr3.fits"))
        keys = ("id", "ra", "dec", "r50", "star", "mag", "flux")
        _PARENTS[name] = {k: cat[k] if around is None else np.concatenate((cat[k], around[k])) for k in keys} | {"pivot": cat["pivot"]}
    return _PARENTS[name]


def first_order_counts(cat: dict[str, np.ndarray], response: object, step: float = 10.8) -> np.ndarray:
    """Counts (DN/s) of the whole first order of each source, from its broadband SED."""
    wave = np.arange(9700.0, 19400.0, step)
    r = response(wave, np.full(len(wave), step))
    return np.array([np.sum(sources.flambda(f, cat["pivot"], wave) * r) if (np.isfinite(f) & (f > 0)).any() else 0.0 for f in cat["flux"]])


def _stamp(sca: int, blur: float, dy: float, dx: float) -> np.ndarray:
    t = templates()["shape"][sca - 1]
    return shift(gaussian_filter(t, blur) if blur > 0 else t, (dy, dx), order=1)


def _brightness(data: np.ndarray, weight: np.ndarray, stamp: np.ndarray) -> tuple[float, float]:
    """Counts and their error by least squares, with a free level in every column: first orders run along the columns and drop out."""
    total = np.maximum(weight.sum(0), 1e-30)
    t, d = stamp - (weight * stamp).sum(0) / total, data - (weight * data).sum(0) / total
    info = (weight * t * t).sum()
    return (float((weight * t * d).sum() / info), float(info**-0.5)) if info > 0 else (np.nan, np.inf)


def model(exposure: object, registration: Path | None, cat: dict[str, np.ndarray], response: object, data: np.ndarray, err: np.ndarray, good: np.ndarray) -> Zeroth:
    """Zeroth orders of all sources of ``cat`` on a grism image.

    Args:
        exposure: open L2 exposure (``roman_wfi_grizli.products.open_exposure``), for pointing and detector.
        registration: stellar registration of the exposure.
        cat: catalog of the field, not cut at the detector (``sources.load``, with :func:`beyond` for the stars around it).
        response: ``geometry.Response`` of this detector.
        data, err, good: image without bright-star cross orders (DN/s), its error, and the pixels to use. The first orders are still in it:
            subtract the zeroth orders before sources are fitted, because a source whose trace is hit takes the spot for its own light.
    """
    sca, tab = int(exposure.detector[-2:]), templates()
    rows, cols, fraction = tab["rows"], tab["cols"], float(tab["fraction"][sca - 1])
    noise = float(np.median(err[good]))
    x, y = (v[:, 0] for v in positions(exposure, registration, cat["ra"], cat["dec"]))
    u, v = (x - 2044) / 2044, (y - 2044) / 2044
    offset = tab["offset"][sca - 1] @ np.array([np.ones(len(x)), u, v])
    y, x = y + offset[0], x + offset[1]
    with np.errstate(invalid="ignore"):
        on = np.flatnonzero((x > cols[0]) & (x < NPIX - 1 + cols[-1]) & (y > -rows[-1]) & (y < NPIX - 1 - rows[0]) & (cat["mag"] < 21))
    counts = np.zeros(len(x))
    counts[on] = fraction * first_order_counts({"flux": cat["flux"][on], "pivot": cat["pivot"]}, response)
    peak = float(tab["shape"][sca - 1].max())
    on = on[counts[on] * peak > FAINT * noise]
    out, hits = np.zeros(data.shape, np.float32), []
    for i in on[np.argsort(-counts[on])]:
        r50 = float(np.nan_to_num(cat["r50"][i])) / 0.11
        blur = 0.0 if cat["star"][i] else np.sqrt(max(r50**2 - PIXEL_PSF**2, 0)) / 1.18
        cy, cx = int(np.rint(y[i])), int(np.rint(x[i]))
        stamp = _stamp(sca, blur, y[i] - cy, x[i] - cx)
        r, c = cy + rows, cx + cols
        a, b = (r >= 0) & (r < NPIX), (c >= 0) & (c < NPIX)
        if not (a.any() and b.any()):
            continue
        box = np.s_[r[a][0]:r[a][-1] + 1, c[b][0]:c[b][-1] + 1]
        stamp = stamp[np.ix_(a, b)]
        w = np.where(good[box], 1 / (err[box] ** 2 + (WRONG * counts[i] * stamp) ** 2), 0)
        fit, e = _brightness(np.where(good[box], data[box] - out[box], 0), w, stamp)
        ratio = np.nan
        if counts[i] > FIT * e:
            ratio = float(np.clip(fit / counts[i], *BOUNDS))
        out[box] += (counts[i] * (ratio if np.isfinite(ratio) else 1.0) * stamp).astype(np.float32)
        hits.append((int(i), float(x[i]), float(y[i]), float(counts[i]), ratio))
    error = WRONG * out
    log.debug("%d zeroth orders, %d with a fitted brightness", len(hits), sum(np.isfinite(h[4]) for h in hits))
    return Zeroth(out, error, error > 3 * noise, Table(rows=hits, names=("index", "x", "y", "counts", "ratio"), dtype=(int, float, float, float, float)) if hits
                  else Table(names=("index", "x", "y", "counts", "ratio"), dtype=(int, float, float, float, float)))
