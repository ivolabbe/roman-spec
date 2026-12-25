"""Cross-dispersion profiles: the measured point-source profile and its convolution with exponential disks."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve
from scipy.special import k1, ndtr

STEP = 0.1                       # px, sampling of the tables
HALF = 80.0                      # px, half width of the tables (bright stars still give light at 55 px, A3128)
GRID = np.arange(-int(HALF / STEP), int(HALF / STEP) + 1) * STEP
#: Half-light radii (px) of the profile library; 0 is a point source.
RADII = np.array([0.0, 0.5, 0.8, 1.2, 1.7, 2.3, 3.0, 4.0, 5.5, 7.5, 10.0, 14.0])
PIXEL = 0.11                     # arcsec
#: Half-light radius (px) that the release catalogs measure for a point source (0.14 arcsec).
R50_PSF = 1.25
#: Starting point-source profile, Gaussians (weight, sigma px); replaced by the measured one (calibrate.py).
DEFAULT = ((0.80, 0.75), (0.15, 2.2), (0.05, 7.0))


def gaussians(components: tuple[tuple[float, float], ...] = DEFAULT) -> np.ndarray:
    """Pixel-integrated sum of Gaussians on :data:`GRID`; the pixel values of a row sum to one."""
    p = sum(a * (ndtr((GRID + 0.5) / s) - ndtr((GRID - 0.5) / s)) for a, s in components)
    return p / (p.sum() * STEP)


def exponential(r50: float) -> np.ndarray:
    """Exponential disk projected on one axis (unit sum on :data:`GRID`)."""
    h = r50 / 1.678
    fine = (np.arange(-10, 10) + 0.5) / 20 * STEP
    u = np.maximum(abs(GRID[:, None] + fine) / h, 1e-9)
    p = (u * k1(u)).mean(axis=1)
    return p / p.sum()


def library(psf: np.ndarray) -> np.ndarray:
    """Profile tables ``[radius, GRID]`` for :data:`RADII`."""
    out = [psf if r == 0 else fftconvolve(psf, exponential(r), mode="same") for r in RADII]
    return np.array([p / (p.sum() * STEP) for p in out])


def index_for(r50_arcsec: np.ndarray, star: np.ndarray) -> np.ndarray:
    """Library entry for a catalog half-light radius, after removing the PSF size in quadrature."""
    r = np.nan_to_num(np.asarray(r50_arcsec) / PIXEL)
    r = np.sqrt(np.maximum(r**2 - R50_PSF**2, 0))
    return np.where(star, 0, np.argmin(abs(r[:, None] - RADII), axis=1)).astype(np.int32)


def load(path: Path) -> np.ndarray:
    """Library built on the measured point-source profile, or on the default one when none was measured yet."""
    return library(np.load(path)["psf"] if path.exists() else gaussians())


def used(rows: dict[str, np.ndarray]) -> np.ndarray:
    """Library a product was made with; its own models can only be added back with that one."""
    return np.asarray(rows["tables"], float) if "tables" in rows else library(gaussians())


def reach(mag: np.ndarray, kind: np.ndarray) -> np.ndarray:
    """Half width (px) of the model of each source: as far as its wings exceed about 2% of the pixel noise."""
    half = np.select([mag < 14, mag < 15.5, mag < 16.5, mag < 17.5, mag < 19, mag < 21], [79, 65, 45, 33, 24, 16], 10)
    return np.maximum(half, np.minimum(60, 2.5 * RADII[kind]).astype(int)).astype(np.int64)


def with_wings(core: np.ndarray, distance: np.ndarray, level: np.ndarray, join: tuple[float, float] = (5.0, 9.0)) -> np.ndarray:
    """Point-source table from the measured core and the measured wings, blended between the two ``join`` distances.

    Beyond the last points the wings follow the power law fitted to them (from 12 px on), so that no level is subtracted:
    taking the level at 27 to 30 px for sky once removed all light beyond 29 px.
    """
    r = np.maximum(abs(GRID), 0.5)
    far = (distance > 12) & (level > 0)
    slope, offset = np.polyfit(np.log(distance[far]), np.log(level[far]), 1)
    wing = np.exp(np.interp(np.log(r), np.log(distance), np.log(np.maximum(level, 1e-9))))
    wing = np.where(r > distance[far][-2], np.exp(offset + slope * np.log(r)), wing)
    f = np.clip((r - join[0]) / (join[1] - join[0]), 0, 1)
    p = core * (1 - f) + wing * f
    return p / (p.sum() * STEP)
