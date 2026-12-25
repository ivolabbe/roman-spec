"""Redshift fit: line and continuum templates on a grid, by non-negative least squares on the combined spectrum."""
from __future__ import annotations

import numpy as np
from scipy.optimize import nnls

from .lines import flatten

C = 299792.458
CONTRAST = 0.10  # smallest peak of a line over the continuum that counts as a detection
#: Rest vacuum wavelengths (Angstrom). Fixed ratios inside a group, free amplitudes between groups.
GROUPS = {
    "Lya": [(1215.7, 1.0)], "CIV": [(1549.5, 1.0)], "CIII]": [(1908.7, 1.0)], "MgII": [(2799.1, 1.0)], "[OII]": [(3728.5, 1.0)],
    "[NeIII]": [(3869.9, 1.0)], "Hd": [(4102.9, 1.0)], "Hg": [(4341.7, 1.0)], "Hb": [(4862.7, 1.0)],
    "[OIII]": [(5008.24, 1.0), (4960.30, 0.336)], "Ha+[NII]": [(6564.6, 1.0), (6585.3, 0.25), (6549.9, 0.085)],
    "[SII]": [(6718.3, 1.0), (6732.7, 0.8)], "[SIII]": [(9533.2, 1.0), (9071.1, 0.41)], "HeI": [(10833.3, 1.0)],
    "Pag": [(10941.1, 1.0)], "Pab": [(12821.6, 1.0)], "Paa": [(18756.1, 1.0)],
}


#: Velocity sigma (km/s) of the forbidden and the permitted lines in each trial: galaxy, large galaxy (its size widens the lines), broad-line AGN.
WIDTHS = ((150.0, 150.0), (600.0, 600.0), (300.0, 2200.0))
PERMITTED = {"Lya", "CIV", "CIII]", "MgII", "Hd", "Hg", "Hb", "Ha+[NII]", "HeI", "Pag", "Pab", "Paa"}


def _lines(wave: np.ndarray, dwave: np.ndarray, z: float, fwhm_px: float, widths: tuple[float, float]) -> tuple[list[str], np.ndarray]:
    names, cols = [], []
    for name, group in GROUPS.items():
        col, any_line = np.zeros(len(wave)), False
        kms = widths[name in PERMITTED]
        for w0, a in group:
            w = w0 * (1 + z)
            if not wave[0] < w < wave[-1]:
                continue
            i = int(np.searchsorted(wave, w))
            s = np.hypot(fwhm_px / 2.355 * dwave[min(i, len(wave) - 1)], w * kms / C)
            lo, hi = np.searchsorted(wave, (w - 6 * s, w + 6 * s))
            col[lo:hi] += a * np.exp(-0.5 * ((wave[lo:hi] - w) / s) ** 2) / (s * np.sqrt(2 * np.pi))
            any_line = True
        if any_line:
            names.append(name)
            cols.append(col)
    return names, np.array(cols).reshape(len(names), len(wave))


#: Case B ratios to Halpha.
BALMER = {"Ha+[NII]": 1.0, "Hb": 1 / 2.86, "Hg": 1 / 6.1, "Hd": 1 / 11.0}


def _physical(names: list[str], cols: np.ndarray) -> np.ndarray:
    """Templates of the redshift search: Balmer lines never stronger than case B relative to the next lower one.

    The free amplitudes of the Balmer lines are replaced by partial series (Halpha; Halpha + Hbeta; ...), whose
    non-negative sums allow any reddening but no Hbeta without its Halpha when Halpha lies in the band.
    """
    have = [k for k in BALMER if k in names]
    rest = [c for n, c in zip(names, cols, strict=True) if n not in BALMER]
    series = np.cumsum([BALMER[k] * cols[names.index(k)] for k in have], axis=0) if have else np.zeros((0, cols.shape[1]))
    return np.concatenate((np.array(rest).reshape(len(rest), cols.shape[1]), series))


#: Largest strength of a line relative to its companion, template against template, where both lie in the band. Without these limits the
#: strongest line of a galaxy was called [S II] or He I when it was Halpha: 120 wrong against 8 right in COSMOS (2026-12-23).
LIMITS = {"[SII]": ("Ha+[NII]", 0.45), "[NeIII]": ("[OII]", 0.6), "HeI": ("[SIII]", 1.5), "Hb": ("[OIII]", 2.0)}


def _limited(names: list[str], cols: np.ndarray) -> np.ndarray:
    """As :func:`_physical`, and no line stronger than :data:`LIMITS` allows: a line with a companion comes only together with it."""
    col = dict(zip(names, cols, strict=True))
    free = dict(col)
    for k, (mate, most) in LIMITS.items():
        if k in col and mate in col and not (k == "Hb" and "Ha+[NII]" in col):   # with Halpha in the band, Halpha limits Hbeta
            free[k] = col[k] + col[mate] / most
    return _physical(names, np.array([free[k] for k in names]))


def fit(wave: np.ndarray, dwave: np.ndarray, flux: np.ndarray, err: np.ndarray, use: np.ndarray, zmax: float = 7.0,
        fwhm_px: float = 3.0, knot: int = 180, z_phot: float = np.nan) -> dict | None:
    """Best redshift from emission lines over a smooth continuum.

    The search runs on the continuum-filtered spectrum (:func:`romanspec.lines.flatten`): smooth residual contamination is
    gone and rough stretches have larger errors. ``dchi2`` is the improvement over no line, ``margin`` that over the best
    other solution (|dz| > 0.02 (1 + z)). With ``z_phot`` the key ``prior`` holds the solution of :func:`with_photometry`; the
    others do not change.
    """
    element = "grism" if np.median(dwave) < 15 and np.ptp(dwave) < 1 else "prism"
    flat, noise, level = flatten(wave, flux, err, element)
    ok = use & np.isfinite(flat) & (noise > 0)
    if ok.sum() < 60:
        return None
    w, d, scale = wave[ok], dwave[ok], np.median(noise[ok])
    f, e, level = flat[ok] / scale, noise[ok] / scale, level[ok]
    # what the filter leaves of the continuum: a straight line per 180 bins, projected out before the search
    n = max(3, ok.sum() // knot)
    knots = np.linspace(0, ok.sum() - 1, n)
    tents = np.array([np.interp(np.arange(ok.sum()), knots, np.eye(n)[i]) for i in range(n)]) / e
    base = np.concatenate((tents, -tents))
    y = f / e
    q, _ = np.linalg.qr(tents.T)
    rest = y - q @ (q.T @ y)
    chi0 = float(rest @ rest)
    step = 0.4 * np.median(d / w)
    grid = np.exp(np.arange(0, np.log(1 + zmax), step)) - 1

    def left(a: np.ndarray) -> float:
        """Chi-square that the templates ``a`` leave."""
        a = a / e
        a = a - (a @ q) @ q.T
        norm = np.sqrt((a**2).sum(1))
        keep = norm > 0
        return nnls((a[keep] / norm[keep, None]).T, rest)[1] ** 2

    chi = np.full((len(WIDTHS), len(grid)), chi0)
    for j, kms in enumerate(WIDTHS):
        for i, z in enumerate(grid):
            n_, a = _lines(w, d, z, fwhm_px, kms)
            if len(a):
                chi[j, i] = left(_physical(n_, a))
    # a single line is Halpha or [O III] far more often than anything else: a redshift that puts both outside the band
    # has to explain 10% more of the line signal
    common = np.zeros(len(grid), bool)
    for w0 in (6564.6, 5008.24):
        common |= (w0 * (1 + grid) > w[0]) & (w0 * (1 + grid) < w[-1])
    search = np.where(common, chi, chi + 0.1 * (chi0 - chi))

    def at(j: int, i: int, score: np.ndarray) -> dict:
        """Redshift and lines of the minimum at width ``j`` and grid point ``i`` of ``score``."""
        z = float(grid[i])
        if 0 < i < len(grid) - 1:
            a, b, c = score[j, i - 1:i + 2]
            if a - 2 * b + c > 0:
                z += float(0.5 * (a - c) / (a - 2 * b + c) * (grid[i + 1] - grid[i]))
        names, a = _lines(w, d, z, fwhm_px, WIDTHS[j])
        full = np.concatenate((base, a / e)) if len(a) else base
        coef, _ = nnls(full.T, y)
        design = np.concatenate((tents, a / e)) if len(a) else tents
        cov = np.linalg.pinv(design @ design.T)
        amp, sig = coef[2 * n:], np.sqrt(np.maximum(np.diag(cov)[n:], 0))
        lines = {k: (float(v * scale), float(s * scale)) for k, v, s in zip(names, amp, sig, strict=True)}
        # peak of each line over the continuum: broad features of stars and old galaxies reach a few percent, lines more
        peak = a.max(axis=1) * amp * scale if len(a) else np.zeros(0)
        under = np.array([np.interp(w[np.argmax(row)], w, level) for row in a]) if len(a) else np.zeros(0)
        good = [k for k, pk, c in zip(names, peak, under, strict=True) if lines[k][1] > 0 and lines[k][0] > 4 * lines[k][1] and pk > CONTRAST * c]
        near = abs(grid - z) < 0.02 * (1 + z)
        inside = grid[near & (score[j] < score[j, i] + 1)]
        return {"z": z, "z_err": float(max(np.ptp(inside) / 2, 0.25 * step * (1 + z))) if len(inside) else np.nan,
                "lines": lines, "n_lines": len(good), "best_lines": ",".join(good)}

    j, i = np.unravel_index(np.argmin(search), search.shape)
    out = at(j, i, search)
    far = abs(grid - out["z"]) > 0.02 * (1 + out["z"])
    out |= {"dchi2": chi0 - float(search[j, i]), "margin": float(search[:, far].min() - search[j, i]),
            "chi2_dof": float(search[j, i] / max(1, ok.sum() - n)), "broad": j == 1, "agn": j == 2}
    if np.isfinite(z_phot) and z_phot > 0:
        # the limits on the line ratios only take solutions away, so the first score is a lower bound: only its best minima are tried
        x, bound = np.log1p(grid), with_photometry(grid, search, chi0, z_phot).min(axis=0)
        tried: list[int] = []
        for k in np.argsort(bound):
            if len(tried) == TRIALS:
                break
            if all(abs(x[k] - x[t]) > 0.004 for t in tried):
                tried.append(int(k))
        tight = np.full(search.shape, np.inf)
        for t in tried:
            for m in range(max(t - 2, 0), min(t + 3, len(grid))):
                for j, kms in enumerate(WIDTHS):
                    n_, a = _lines(w, d, grid[m], fwhm_px, kms)
                    c = left(_limited(n_, a)) if len(a) else chi0
                    tight[j, m] = c if common[m] else c + 0.1 * (chi0 - c)
        score = with_photometry(grid, tight, chi0, z_phot)
        k, m = np.unravel_index(np.argmin(score), score.shape)
        b = at(k, m, search)
        out["prior"] = {"z_prior": b["z"], "z_prior_err": b["z_err"], "z_prior_p": probability(grid, score, m), "z_prior_lines": b["best_lines"],
                        "z_prior_differs": int(abs(b["z"] - out["z"]) > 0.01 * (1 + out["z"]))}
    return out


#: Columns of the redshift from lines and photometry, with unit and description, and what a source without one gets.
COLUMNS = {
    "z_prior": ("", "automatic redshift from the lines, limits on their ratios and the photometric redshift, which only says which line it is; z is from the lines alone"),
    "z_prior_err": ("", "1 sigma error of z_prior, if the line is named rightly"),
    "z_prior_p": ("", "probability of z_prior against other names of the lines, if the lines are real; above 0.97, 80% (COSMOS grism) to 96% (EDF-N prism) are right"),
    "z_prior_lines": ("", "lines above 4 sigma at z_prior"),
    "z_prior_differs": ("", "1 where z_prior and z differ by more than 0.01 (1 + z)"),
}
NO_PRIOR = {"z_prior": np.nan, "z_prior_err": np.nan, "z_prior_p": np.nan, "z_prior_lines": "", "z_prior_differs": 0}
#: Error of the photometric redshifts in ln(1 + z) and the share that is far off. Measured against spectroscopic redshifts: 68% within
#: 0.095 of 12,032 in COSMOS and 0.103 of 2,012 in EDF-N, with 7 to 16% beyond 0.3. The errors that the catalogs quote are 2 to 8 times
#: too small for the bright half and add nothing here.
PHOT_ERROR, PHOT_WRONG = 0.10, 0.15
#: Part of the line signal that wrong line profiles and noise may leave: chi-square leads of strong lines are not taken at face value.
MISFIT = 0.01
TRIALS = 40       # redshifts tried with the limits on the line ratios


def with_photometry(grid: np.ndarray, chi: np.ndarray, chi0: float, z_phot: float) -> np.ndarray:
    """-2 ln of the probability of each redshift from the lines and a photometric redshift.

    The photometry says which line it is, not where: its error is ten times that of a line. The flat part :data:`PHOT_WRONG` limits
    what it can cost to disagree to 2 ln(1 + 15) = 6, so that several lines overrule a wrong photometric redshift (AGN, little red dots).
    """
    x = np.log1p(grid)
    core = np.exp(-0.5 * ((x - np.log1p(z_phot)) / PHOT_ERROR) ** 2) / (PHOT_ERROR * np.sqrt(2 * np.pi))
    prior = -2 * np.log((1 - PHOT_WRONG) * core * np.ptp(x) + PHOT_WRONG)
    return (chi - chi.min()) / (1 + MISFIT * max(chi0 - chi.min(), 0)) + prior


def probability(grid: np.ndarray, score: np.ndarray, i: int) -> float:
    """Share of the probability within 0.02 of ln(1 + z) around grid point ``i``: which line it is, if the line is real."""
    best = score.min(axis=0)
    p, x = np.exp(-0.5 * (best - best.min())), np.log1p(grid)
    return float(p[abs(x - x[i]) < 0.02].sum() / p.sum())


STRONG = {"[OII]", "[OIII]", "Ha+[NII]"}


def quality(r: dict, contam: float = 0.0, flux_ratio: float = 1.0) -> int:
    """Redshift quality from the lines detected (above 4 sigma and :data:`CONTRAST`).

    3: two or more lines, one of them [O II], [O III] or Halpha, and a chi-square lead above 25 over any other redshift.
    2: a strong line and a lead above 9. 1: a possible line. 0: none.
    Broad solutions (1500 km/s) need three lines: residual contamination makes broad bumps, seldom three at one redshift.
    At most 1 when the modeled contamination exceeds the source or the continuum disagrees with the photometry by more
    than a factor 2; pass 1 for ``flux_ratio`` when the continuum is not detected.
    """
    found = {k for k in r["best_lines"].split(",") if k}
    if r.get("agn") and "Ha+[NII]" not in found and not found & {"Hb", "MgII", "[OIII]"}:
        found = set()   # a broad-line AGN shows Halpha, Hbeta with [O III], or Mg II first
    level = int(r["dchi2"] > 30)
    if r["dchi2"] > 60 and found & STRONG and (not r["broad"] or len(found) >= 3):
        if len(found) >= 2 and r["margin"] > 25:
            level = 3
        elif r["margin"] > 9:
            level = 2
    clean = not contam > 1 and not (flux_ratio < 0.5 or flux_ratio > 2)
    return level if clean else min(level, 1)
