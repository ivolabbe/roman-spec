"""Line measurements of Roman spectra: the shared fits of :mod:`romanspec.linefit` with the Roman resolution and photometry.

``linefit.py`` is a copy of the original in the author's analysis library (tests compare the two), so that this package runs without it.
"""
from __future__ import annotations

import numpy as np

from . import resolution
from .linefit import (  # noqa: F401  used by callers and tests
    BROAD_MAX,
    BROAD_MIN,
    COLUMNS,
    HA,
    HB,
    MODELS,
    NII,
    OIII,
    OIII_MAX,
    C,
    Fit,
    Setup,
    describe,
    is_broad,
    limit,
    shape,
    to_table,
)
from .linefit import measure as _measure
from .lines import FIT_FLOOR, flatten
from .profiles import GRID, RADII, exponential
from .sources import flambda, without_lines

COLUMNS.update({
    "bl_ew": ("Angstrom", "rest-frame equivalent width of the whole Balmer line over the photometric continuum with the lines removed"),
    "e_bl_ew": ("Angstrom", "1 sigma error: line flux and 3% photometry"),
    "bl_ew_broad": ("Angstrom", "the same for the broad line or component"),
    "bl_good": ("", "broad > 0 with contam < 1, flux_ratio 0.5 to 2, star_any false and bl_focus at least 0.5: the sample to show first"),
    "bl_focus": ("", "part of the broad line's light on the source's own trace, from the 2D spectrum: star glow and ghosts 0.3, compact sources 0.6 to 0.9"),
    "star_any": ("", "star by its shape (flag_star) or by its colors (flag_phoenix: a stellar model fits the photometry better than the galaxy templates), "
                     "unless the spectrum has two or more credible lines and the star test of the prism does not call it a star (quasars)"),
    "contam": ("", "modeled contamination over the photometric flux, median"),
    "flux_ratio": ("", "flux of the spectrum over the photometry, median"),
})


#: Least ``bl_focus`` of a broad line to trust: of 159 candidates checked by eye it keeps 51 of 58 convincing ones and 9 of 65 false ones.
FOCUS = 0.5


def focus(image: np.ndarray, broad: np.ndarray, fitted: np.ndarray) -> float:
    """Part of the light of a broad line that lies on the trace of its source, from the 2D spectrum (rows x bins).

    The light per row is weighted with the ``broad`` curve of the fit, over a straight line beside the line. Light within 2 rows of
    the source counts as its own, that of 5 to 11 rows away as foreign. Star glow and ghosts fill the whole height (about 0.3);
    a line of a compact source has 0.6 to 0.9.
    """
    b = np.nan_to_num(np.asarray(broad, float))
    mid = image.shape[0] // 2
    if not b.max() > 0:
        return np.nan
    x, beside, light = np.arange(image.shape[1]), fitted & (b < 0.03 * b.max()), np.zeros(image.shape[0])
    for r, row in enumerate(np.asarray(image, float)):
        ok = beside & np.isfinite(row)
        base = np.polyval(np.polyfit(x[ok], row[ok], 1), x) if ok.sum() > 8 else 0.0
        on = np.isfinite(row - base) & (b > 0.1 * b.max())
        light[r] = np.sum((row - base)[on] * b[on]) / np.sum(b[on] ** 2) if on.any() else 0.0
    core = light[mid - 2:mid + 3].sum()
    away = np.abs(np.r_[light[mid - 11:mid - 4], light[mid + 5:mid + 12]]).sum()
    return float(core / (core + away)) if core > 0 else 0.0


def source_fwhm(kind: int) -> float:
    """FWHM (output bins) that the size of the source adds to a line at most: the full size of the catalog.

    The typical source adds half to three quarters of it (docs/resolution.md). That value made half of the large galaxies broad-line sources:
    390 false flags in COSMOS grism (2026-12-24), because the angle to the dispersion spreads the widths around it.
    """
    if RADII[kind] == 0:
        return 0.0
    p = exponential(float(RADII[kind]))
    return float(np.ptp(GRID[p > 0.5 * p.max()]))


def setup_for(element: str, kind: int, wave: np.ndarray, dwave: np.ndarray, field: str = "") -> Setup:
    """Resolution of the element in this field plus the size of the source (``kind``, index in :data:`RADII`), which counts in bins of ``dwave`` (A)."""
    size = source_fwhm(kind)

    def lsf(c: float) -> float:
        return float(np.hypot(resolution.fwhm(element, c, field), size * np.interp(c, wave, dwave)))
    # the prism has R = 65 to 170: a broad line must be wider than the resolution itself, as for the NIRSpec prism
    low = {"over_lsf": 1.0, "min_bins": 16, "integrate": True} if element == "prism" else {}
    return Setup(lsf, flatten=lambda w, f, e: flatten(w, f, e, element, FIT_FLOOR)[:2], **low)


def measure(wave: np.ndarray, dwave: np.ndarray, flux: np.ndarray, err: np.ndarray, z: float, kind: int, element: str,
            photometry: tuple[np.ndarray, np.ndarray] | None = None, field: str = "") -> tuple[dict, list[Fit]]:
    """All line measurements of one spectrum (see :func:`romanspec.linefit.measure`), with equivalent widths over the photometry.

    The lines are measured on the continuum-filtered spectrum (:func:`romanspec.lines.flatten`), so residual contamination,
    which is smooth, does not enter. ``photometry`` holds the pivot wavelengths (A) and f_nu (nJy) of the bands.
    """
    out, fits = _measure(wave, dwave, flux, err, z, setup_for(element, kind, wave, dwave, field))
    out |= equivalent_widths(out, z, photometry)
    if "bl_line" in out:
        x = out["bl_line"]
        blend = x == "ha" and out["ha_blend"]   # the equivalent width of the blend, like its flux
        w = "ha_nii" if blend else x
        out |= {"bl_ew": out[f"ew_{w}"], "e_bl_ew": out[f"e_ew_{w}"],
                "bl_ew_broad": out[f"ew_{w}"] * out[f"f_{x}_broad"] / out[f"f_{w}"] if out[f"f_{w}"] > 0 else np.nan}
    return out, fits


def equivalent_widths(m: dict, z: float, photometry: tuple[np.ndarray, np.ndarray] | None) -> dict[str, float]:
    """Rest-frame equivalent widths (A) of Halpha, Hbeta and [O III] 5008 over the broadband photometry.

    The flux of all lines above 3 sigma is removed from the bands, which are then interpolated to the line. The continuum
    includes every neighbor blended in the photometry.
    """
    out: dict[str, float] = {}
    # total flux of each group over the listed value: doublets measured by their stronger line
    share = {"ha": (6564.61, 1.0), "nii": (6581.6, 1 + 1 / 3.05), "hb": (4862.69, 1.0), "oiii": (4996.2, 1 + 1 / 2.98),
             "sii": (6725.0, 1.0), "oii": (3728.5, 1.0), "siii": (9533.2, 1.0), "hei": (10833.3, 1.0)}
    if m.get("ha_blend"):
        share = {"ha_nii": (6568.0, 1.0)} | {k: v for k, v in share.items() if k not in ("ha", "nii")}
    seen = [(w, a * m[f"f_{k}"], a * m[f"e_{k}"]) for k, (w, a) in share.items() if m.get(f"f_{k}", 0) > 3 * m.get(f"e_{k}", np.inf)]
    for name, w0 in (("ha", 6564.61), ("ha_nii", 6564.61), ("hb", 4862.69), ("oiii", 5008.24)):
        f, e = m.get(f"f_{name}", np.nan), m.get(f"e_{name}", np.nan)
        out |= {f"ew_{name}": np.nan, f"e_ew_{name}": np.nan}
        if not np.isfinite(f):
            continue
        if photometry is not None:
            c = np.full(2, np.nan)
            for j in (0, 1):   # with the lines, and with the lines 1 sigma brighter
                left = without_lines(photometry[1], photometry[0], [(w * (1 + z), (v + j * s) * 1e-18) for w, v, s in seen])
                near = np.argmin(np.where(np.isfinite(photometry[1]), abs(np.log(photometry[0] / (w0 * (1 + z)))), np.inf))
                if np.isfinite(left[near]):
                    c[j] = float(flambda(left, photometry[0], np.array([w0 * (1 + z)]))[0]) * 1e18
            if c[0] > 0:
                shift = c[0] - c[1] if np.isfinite(c[1]) else c[0]
                out[f"ew_{name}"] = f / c[0] / (1 + z)
                out[f"e_ew_{name}"] = float(np.sqrt((e / c[0]) ** 2 + (f / c[0]) ** 2 * (0.03**2 + (shift / c[0]) ** 2)) / (1 + z))
    return out
