"""Compiled loops over the pixels of many traces."""
from __future__ import annotations

import math

import numba as nb
import numpy as np

STEP = 0.1


@nb.njit(cache=True, inline="always")
def _p(table: np.ndarray, dx: float) -> float:
    u = dx / STEP + (table.shape[0] - 1) // 2   # tables are symmetric around dx = 0
    i = int(math.floor(u))
    if i < 0 or i >= table.shape[0] - 1:
        return 0.0
    f = u - i
    return table[i] * (1 - f) + table[i + 1] * f


@nb.njit(cache=True)
def add(image: np.ndarray, start: np.ndarray, y: np.ndarray, x: np.ndarray, rate: np.ndarray, kind: np.ndarray,
        half: np.ndarray, tables: np.ndarray) -> None:
    """Add ``rate`` (DN/s per row) spread over the cross-dispersion profile of each source to ``image``."""
    nx = image.shape[1]
    for i in range(len(start) - 1):
        t = tables[kind[i]]
        for r in range(start[i], start[i + 1]):
            if rate[r] == 0:
                continue
            c = int(math.floor(x[r] + 0.5))
            for col in range(max(0, c - half[i]), min(nx, c + half[i] + 1)):
                image[y[r], col] += rate[r] * _p(t, col - x[r])


@nb.njit(cache=True)
def horne(image: np.ndarray, ivar: np.ndarray, start: np.ndarray, y: np.ndarray, x: np.ndarray, own: np.ndarray,
          kind: np.ndarray, half: np.ndarray, tables: np.ndarray, shift: float = 0.0, slope: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Profile-weighted rate per row and its inverse variance, after adding the source's own model back.

    Rows with less than half of the profile on good pixels get zero weight. ``slope``: variance per unit of signal relative to that of
    the sky (``noise_slope`` of the image). With it the weights leave out the noise of the source itself. Otherwise the weights of a
    bright source follow its wings and those of a faint one its core, and any error of the profile becomes an error that depends on
    brightness: stars of 16 mag came out 7% fainter than those of 21 mag (2026-12-25). The noise of neighbors stays in.
    """
    n = len(y)
    rate, weight = np.zeros(n), np.zeros(n)
    nx = image.shape[1]
    for i in range(len(start) - 1):
        t = tables[kind[i]]
        for r in range(start[i], start[i + 1]):
            c = int(math.floor(x[r] + 0.5))
            a = b = v = seen = 0.0
            for col in range(max(0, c - half[i]), min(nx, c + half[i] + 1)):
                iv = ivar[y[r], col]
                if iv <= 0:
                    continue
                p, mine = _p(t, col - x[r] - shift), own[r] * _p(t, col - x[r])
                w = iv * (1 + slope * max(mine, 0.0))
                a += p * w * (image[y[r], col] + mine)
                b += p * p * w
                v += p * p * w * w / iv
                seen += p
            if seen > 0.5 and b > 0:
                rate[r], weight[r] = a / b, b * b / v
    return rate, weight


@nb.njit(cache=True)
def match(image: np.ndarray, ivar: np.ndarray, y: np.ndarray, x: np.ndarray, own: np.ndarray, kind: int, half: int,
          tables: np.ndarray, trial: int, shift: float) -> float:
    """Chi-square removed by profile ``trial`` at offset ``shift`` with a free amplitude per row (one source)."""
    total = 0.0
    nx = image.shape[1]
    for r in range(len(y)):
        c = int(math.floor(x[r] + 0.5))
        a = b = 0.0
        for col in range(max(0, c - half), min(nx, c + half + 1)):
            w = ivar[y[r], col]
            if w > 0:
                p = _p(tables[trial], col - x[r] - shift)
                a += p * w * (image[y[r], col] + own[r] * _p(tables[kind], col - x[r]))
                b += p * p * w
        if b > 0:
            total += a * a / b if a > 0 else 0.0
    return total


@nb.njit(cache=True)
def smooth_amplitude(start: np.ndarray, rate: np.ndarray, weight: np.ndarray, template: np.ndarray, old: np.ndarray,
                     prior: float, snr: float, nmin: int, nmax: int, damping: float) -> np.ndarray:
    """Update each source's spectrum as template times an adaptively binned amplitude.

    A bin grows until its amplitude is measured to ``1/snr`` or it holds ``nmax`` rows (at least ``nmin``); a Gaussian
    prior of width ``1/sqrt(prior)`` around the template keeps undetected or fully blended sources at their photometry.
    """
    new = old.copy()
    for i in range(len(start) - 1):
        s, e = start[i], start[i + 1]
        if e <= s:
            continue
        pos, amp = np.empty(e - s), np.empty(e - s)
        n = 0
        num = den = 0.0
        first = s
        for r in range(s, e):
            num += rate[r] * template[r] * weight[r]
            den += template[r] ** 2 * weight[r]
            size = r - first + 1
            if (den > snr * snr and size >= nmin) or size >= nmax or r == e - 1:
                a = (num + prior) / (den + prior)
                pos[n], amp[n] = 0.5 * (first + r), max(a, 0.0)
                n += 1
                num = den = 0.0
                first = r + 1
        a = np.interp(np.arange(s, e).astype(np.float64), pos[:n], amp[:n])
        for r in range(s, e):
            new[r] = old[r] + damping * (a[r - s] * template[r] - old[r])
    return new
