"""How far a spectrum can be trusted where light of other sources was removed: clean, corrected, suspect or bad (decision of 2026-12-24)."""
from __future__ import annotations

import numpy as np

CLEAN, CORRECTED, SUSPECT, BAD = 0, 1, 2, 3
NAMES = ("clean", "corrected", "suspect", "bad")
STEP = {"grism": 400.0, "prism": 800.0}   # Angstrom, length of the pieces that are judged
#: Light that was removed (models of neighbors, arcs and zeroth orders, plus 3 x the rms of the local background) over the light of the source.
#: 71,301 pieces of 4,500 grism spectra of A3128, flux against the photometry: below 0.3 the error beyond the noise is 13 to 14% and 8 to 9% of
#: the pieces are off by more than 30%, as without contamination; at 0.6 to 1, 16% and 12%; at 1.5 to 2.5, 23% and 22%; above 2.5, 29 to 40% and
#: 31 to 42%.
SOME, MUCH, MOST = 0.3, 1.0, 2.5
LOCAL = 3.0
AGREE = 0.3      # part by which a corrected piece may differ from the photometry
SHARE = 0.3      # share of the spectrum that must be bad for the source to be bad
DOUBT = 0.2      # share that does not fit, from which the source is suspect


def pieces(wave: np.ndarray, flux: np.ndarray, err: np.ndarray, contam: np.ndarray, crossing: np.ndarray | None, source: np.ndarray, element: str) -> np.ndarray:
    """Class of every bin (-1 without data), judged in pieces of the spectrum.

    ``source``: flux expected from the photometry. It gives the shape; the level comes from the least contaminated half of the spectrum, because an
    offset of the whole spectrum says nothing about contamination (an aperture, a catalog error). A piece with much removed light that still fits is
    corrected; one that does not fit is suspect, or bad where most of the light was not its own.
    """
    out = np.full(len(wave), -1)
    ok = np.isfinite(flux) & (err > 0) & np.isfinite(source) & (source > 0)
    if not ok.any():
        return out
    other, cross = np.nan_to_num(contam), np.zeros(len(wave)) if crossing is None else np.nan_to_num(crossing)
    number = ((wave - wave[0]) // STEP[element]).astype(int)
    where = [m for k in np.unique(number[ok]) if (m := ok & (number == k)).sum() >= 5]
    if not where:
        return out
    level = np.array([np.median(source[m]) for m in where])
    removed = np.array([np.median(np.abs(other[m])) + LOCAL * np.sqrt(np.mean(cross[m] ** 2)) for m in where]) / level
    ratio = np.array([np.median(flux[m] / source[m]) for m in where])
    noise = np.array([1.2533 * np.median(err[m] / source[m]) / np.sqrt(m.sum()) for m in where])
    calm = removed <= np.median(removed)
    own = np.full(len(where), float(np.clip(np.median(ratio[calm]), 0.5, 2)))
    if calm.sum() >= 5:   # a smooth trend is allowed: strong lines raise some bands of the photometry above the continuum
        x = np.array([np.median(wave[m]) for m in where])
        x = (x - x.mean()) / np.ptp(x)
        trend = np.polyval(np.polyfit(x[calm], np.clip(ratio[calm] / own[0], 0.4, 1.8), 1), x)
        own = own * np.clip(trend, 0.6, 1.6)
    fits = abs(ratio / own - 1) < np.maximum(AGREE, 3 * noise / own)
    kind = np.where(removed < SOME, CLEAN, np.where(fits, CORRECTED, np.where(removed >= MOST, BAD, SUSPECT)))
    for m, k in zip(where, kind, strict=True):
        out[m] = k
    return out


def overall(classes: np.ndarray) -> int:
    """Class of the whole spectrum: bad when a good part of it is, suspect when a good part does not fit, corrected when some light was removed."""
    got = classes[classes >= 0]
    if not len(got):
        return CLEAN
    share = [float(np.mean(got == k)) for k in range(4)]
    if share[BAD] >= SHARE:
        return BAD
    if share[SUSPECT] + share[BAD] >= DOUBT:
        return SUSPECT
    return CORRECTED if share[CLEAN] < 0.9 else CLEAN


def at_line(classes: np.ndarray, wave: np.ndarray, line: float) -> int:
    """Class of the piece that a line lies in."""
    k = int(np.argmin(abs(wave - line)))
    return max(int(classes[k]), 0)
