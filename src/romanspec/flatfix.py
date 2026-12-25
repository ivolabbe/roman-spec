"""What a flat field would correct, and the L2 spectra do not have (romancal skips the step): a fine pattern and a smooth term.

The fine pattern (fern shapes, scratches, blobs) shows in the sky. The template is the inverse-variance mean of residual / sky over many reduced images with the source traces masked, smoothed by one
pixel. The pattern scales with the sky. An image is
corrected by subtracting template x sky level, after the cross orders of bright stars and before its sources are fitted.

The smooth term is the change of the star flux over a detector: 3 to 20% from side to side. The sky does not show it, because the sky model
takes everything smooth. It comes from stars seen at several places (:func:`romanspec.calibrate.fit_flat`); the response along a trace is
multiplied by it.
"""
from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path

import numpy as np
from astropy.table import Table
from scipy.ndimage import gaussian_filter, uniform_filter

from .config import Config
from .geometry import NPIX

log = logging.getLogger(__name__)
SMOOTH = 1.0      # px
CLIP = 4.0        # sigma, of single pixels
MASK = 0.3        # of the pixel noise: traces whose peak is brighter are left out, with 5 px on either side
BOW = 0.1         # of the pixel noise: predicted light of bright-star cross orders with structure finer than BOW_SCALE is left out
BOW_SCALE = 64    # px
LIMIT = 0.2       # largest template value (part of the sky); beyond it the pixel is a defect and not a flat-field error


def scale(meta: dict, law: str) -> float:
    """Level that the pattern follows: ``sky`` (flat field), ``rate`` (constant DN/s, dark current) or ``dose`` (constant DN)."""
    return {"sky": meta["sky"], "rate": 1.0, "dose": 1.0 / meta["exptime"]}[law]


def bows(path: str, noise: float, gaia: Table) -> np.ndarray:
    """Pixels where the cross orders of bright stars (grism) have structure that the sky model cannot follow, from the prediction alone."""
    from roman_wfi_grizli.cross_orders import model_cross_orders
    light = np.nan_to_num(np.asarray(model_cross_orders(path, catalogue=gaia, method="predict").model, np.float32))
    return np.abs(light - uniform_filter(light, BOW_SCALE)) > BOW * noise


def masked(folder: Path, gaia: Table | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    """Residual image and inverse variance of one product without the pixels of source traces and star bows, and its record."""
    meta = json.loads((folder / "meta.json").read_text())
    r, e = (np.load(folder / f"{n}.npy").astype(np.float32) for n in ("residual", "error"))
    rows = np.load(folder / "rows.npz")
    with np.errstate(divide="ignore", invalid="ignore"):
        iv = 1 / e**2
    bad = ~np.isfinite(r * iv)
    k = rows["own"] * 0.25 > MASK * meta["noise"]
    y, x = rows["y"][k], np.rint(rows["x"][k]).astype(int)
    for o in range(-5, 6):
        c = x + o
        on = (c >= 0) & (c < NPIX)
        bad[y[on], c[on]] = True
    if gaia is not None and meta["element"] == "grism":
        bad |= bows(meta["path"], meta["noise"], gaia)
    r[bad], iv[bad] = 0, 0
    return r, iv, meta


def accumulate(folders: list[Path], laws: tuple[str, ...] = ("sky",), gaia: Table | None = None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Weighted sum of the scaled residuals and the sum of the weights, per scaling law."""
    out = {law: (np.zeros((NPIX, NPIX), np.float32), np.zeros((NPIX, NPIX), np.float32)) for law in laws}
    for f in folders:
        r, iv, meta = masked(f, gaia)
        ok = np.abs(r) * np.sqrt(iv) < CLIP
        for law, (a, w) in out.items():
            s = scale(meta, law)
            a += np.where(ok, r * iv * s, 0)
            w += np.where(ok, iv * s * s, 0)
    return out


def template(a: np.ndarray, w: np.ndarray, smooth: float = SMOOTH, limit: float = LIMIT) -> np.ndarray:
    """Smoothed weighted mean; zero where few images had the pixel."""
    a, w = gaussian_filter(a, smooth), gaussian_filter(w, smooth)
    ok = w > 0.2 * np.median(w[w > 0]) if (w > 0).any() else np.zeros(w.shape, bool)
    t = np.where(ok, a / np.where(ok, w, 1), 0)
    return np.where(np.abs(t) < limit, t, 0).astype(np.float32)


def path(cfg: Config, element: str, sca: int) -> Path:
    """File of one template, beside the other calibration files of the run."""
    return cfg.calib / f"pattern_{element}_{sca:02d}.npy"


@lru_cache(maxsize=2)
def _load(file: str) -> np.ndarray:
    return np.load(file).astype(np.float32)


def pattern(cfg: Config, element: str, sca: int, sky: float) -> np.ndarray | float:
    """Pattern (DN/s) to subtract from an image with the sky level ``sky``; 0 without a template."""
    f = path(cfg, element, sca)
    if not f.exists():
        log.warning("no detector template %s: the image is not corrected", f)
        return 0.0
    return _load(str(f)) * np.float32(sky)


#: Order of the smooth term, a polynomial in the detector position. Second order leaves 1.2 times as much, fourth order gains nothing (2026-12-24).
ORDER = 3


def terms(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Terms of the smooth polynomial at detector positions (px), along the last axis; no constant: 1 at the center of the detector."""
    u, v = (np.asarray(x, float) - 2044) / 2044, (np.asarray(y, float) - 2044) / 2044
    return np.stack([u**a * v**b for a in range(ORDER + 1) for b in range(ORDER + 1 - a) if a + b > 0], axis=-1)


def flat_path(cfg: Config, element: str) -> Path:
    """File with the coefficients of the smooth term, ``[detector, term]``, of the logarithm of the flux."""
    return cfg.calib / f"flat_{element}.npz"


@lru_cache(maxsize=4)
def coefficients(file: str) -> np.ndarray:
    """Coefficients of one file, read once."""
    return np.load(file)["coefficients"]


def sensitivity(cfg: Config, element: str, sca: int, x: np.ndarray, y: np.ndarray) -> np.ndarray | float:
    """Sensitivity at detector positions (px) relative to the center of the detector, to multiply the response by; 1 without a file.

    Used along a trace, not on the image: it changes by at most 0.2% over the 20 px of a trace. It belongs to the response of the same
    calibration (:func:`romanspec.calibrate.calibrate`), which is made for the center.
    """
    f = flat_path(cfg, element)
    if not f.exists():
        log.warning("no smooth flat %s: star fluxes will depend on the place on the detector", f)
        return 1.0
    return np.exp(terms(x, y) @ coefficients(str(f))[sca - 1])
