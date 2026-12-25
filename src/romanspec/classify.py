"""Star flag of a prism spectrum: does a star fit it better than any galaxy or AGN?

Cool stars share the selections of high-redshift galaxies and little red dots, with very different spectra (decision of 2026-12-23). Template
families are fitted by non-negative least squares at the resolution of the prism:

- ``star``: one observed or model star with one amplitude and a tilt of at most :data:`TILT` over the band;
- ``galaxy`` and ``highz``: galaxy continua and narrow lines below and above :data:`ZBREAK`;
- ``agn``: power laws, blackbodies cut at the Balmer limit (little red dots) and broad permitted lines. It is here only to compete:
  without it 11 of 1,861 NIRSpec galaxies, AGN and little red dots pass for stars at S/N of 2 or more, with it none.

The families differ in freedom, so they are compared by chi2 + k ln(n), k the components in use plus one for the redshift or the
choice of a star. Only the statement "star" is made. No statement says nothing about the source, and the flag never removes a candidate.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import nnls
from scipy.special import erf

from .extract import wave_edges
from .lines import PRISM_R

C = 299792.458
ZBREAK = 5.3        # Lyman alpha at 0.766 um, the blue end of the useful prism range
ZMAX = 13.0
STEP = 0.004        # of ln(1 + z); the resolution of the prism is 0.006 to 0.015
TILT = 0.15         # largest linear change of a star's scale from the middle to either end of the band
SYS = 0.05          # fraction of the flux added to the errors: calibration and templates
LEAD = 10.0         # difference in chi2 + k ln(n) for a verdict
RANGE = (7570.0, 18060.0)   # Angstrom, the bins in use
MIN_SNR = 2.0       # median per bin; below it M and L dwarfs are not recognized (15% and 33% at 1, 79% and 98% at 2)
MAX_SIZE = 0.1      # arcsec, half-light radius of the extraction profile; 3% of resolved sources would get the flag
WORST = 5.0         # largest reduced chi2 of the best fit for a verdict (bright T dwarfs differ from every template: 3.1 to 3.6)
#: Rest vacuum wavelengths (Angstrom) and relative fluxes; narrow lines of galaxies and AGN, broad lines of AGN only.
NARROW = {"[OII]": [(3728.5, 1.0)], "[OIII]": [(5008.24, 1.0), (4960.30, 0.336)], "Ha": [(6564.6, 1.0)], "[SIII]": [(9533.2, 1.0), (9071.1, 0.41)]}
BROAD = {"Lya": [(1215.7, 1.0)], "CIV+CIII]": [(1549.5, 1.0), (1908.7, 0.5)], "MgII": [(2799.1, 1.0)], "Hb-Hd": [(4862.7, 1.0), (4341.7, 0.47), (4102.9, 0.26)],
         "Ha": [(6564.6, 1.0)], "HeI+Pag": [(10833.3, 1.0), (10941.1, 0.3)]}
KMS = {"narrow": 1000.0, "broad": 3500.0}   # FWHM; narrow: below the resolution of the prism (1,800 to 4,600 km/s) but above the 360 km/s of the grid


@dataclass
class Template:
    """A spectrum: wavelength (Angstrom, increasing) and f_lambda in any unit."""

    name: str
    wave: np.ndarray
    flux: np.ndarray


@dataclass
class Library:
    """Templates on the bins of the data: stars [star, bin] and redshifted components [z, component, bin]."""

    edges: np.ndarray
    names: list[str]
    stars: np.ndarray
    z: np.ndarray
    galaxy: np.ndarray
    agn: np.ndarray


def smoothing(edges: np.ndarray, fine: np.ndarray, resolution: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Matrix [bin, fine wavelength]: mean over a bin after convolution with a Gaussian of FWHM = wavelength / resolution."""
    s = fine / resolution(fine) / 2.3548 * np.sqrt(2)
    cdf = 0.5 * (1 + erf((edges[:, None] - fine) / s))
    m = np.diff(cdf, axis=0) * np.gradient(fine)
    return m / m.sum(1, keepdims=True)


def igm(rest: np.ndarray, z: float) -> np.ndarray:
    """Mean transmission of the intergalactic medium: Lyman-alpha forest of Madau (1995), nothing below the Lyman limit."""
    tau = np.where(rest < 1215.67, 0.0036 * (rest * (1 + z) / 1215.67) ** 3.46, 0.0)
    return np.where(rest < 911.8, 0.0, np.exp(-tau))


def lines(rest: np.ndarray, group: list[tuple[float, float]], kms: float) -> np.ndarray:
    """Gaussian lines of unit total flux on rest wavelengths."""
    out = np.zeros(len(rest))
    for w, a in group:
        s = w * kms / C / 2.3548
        out += a * np.exp(-0.5 * ((rest - w) / s) ** 2) / (s * np.sqrt(2 * np.pi))
    return out


def soften(t: Template, kms: float = KMS["narrow"]) -> Template:
    """A template convolved to ``kms`` FWHM, so that the grid of :func:`library` samples its lines without losing flux."""
    step = 1e-4
    grid = np.exp(np.arange(np.log(t.wave[t.wave > 0][0]), np.log(t.wave[-1]), step))
    return Template(t.name, grid, gaussian_filter1d(np.interp(grid, t.wave, t.flux), kms / C / 2.3548 / step))


def agn_continua(rest: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Power laws from the slope of a blue quasar to a reddened one, and blackbodies that fall by five below the Balmer limit."""
    out = [(f"power {b}", (rest / 4000.0) ** b) for b in (-2.3, -1.5, 0.0, 1.5)]
    for t in (3500.0, 5000.0):
        bb = rest ** -5.0 / np.expm1(1.4388e8 / (rest * t))
        out.append((f"blackbody {t:.0f} K", bb / np.interp(6000.0, rest, bb) * np.where(rest < 3645, 0.2, 1.0)))
    return out


def library(edges: np.ndarray, resolution: Callable[[np.ndarray], np.ndarray], stars: list[Template], galaxies: list[Template],
            zmax: float = ZMAX, step: float = STEP) -> Library:
    """All templates at the resolution and on the bins of the data."""
    fine = np.exp(np.arange(np.log(edges[0] * 0.95), np.log(edges[-1] * 1.05), 0.0012))
    m = smoothing(edges, fine, resolution)
    star = np.array([np.interp(fine, t.wave, t.flux, left=0, right=0) for t in stars]) @ m.T
    z = np.exp(np.arange(0, np.log(1 + zmax), step)) - 1
    galaxies = [soften(t) for t in galaxies]
    gal, agn = [], []
    for v in z:
        rest = fine / (1 + v)
        through = igm(rest, v)
        narrow = [lines(rest, g, KMS["narrow"]) * 1e3 for g in NARROW.values()]
        g = [np.interp(rest, t.wave, t.flux, left=0, right=0) for t in galaxies] + narrow
        a = [f for _, f in agn_continua(rest)] + narrow + [lines(rest, x, KMS["broad"]) * 1e3 for x in BROAD.values()]
        gal.append((np.array(g) * through) @ m.T)
        agn.append((np.array(a) * through) @ m.T)
    gal, agn = np.array(gal, np.float32), np.array(agn, np.float32)
    for x in (gal, agn):   # each component of unit scale for the solver; one without flux in any bin stays zero
        top = np.abs(x).max(axis=2, keepdims=True)
        x /= np.where(top > 1e-9 * top.max(), top, np.inf)
    return Library(edges, [t.name for t in stars], star / star.max(axis=1, keepdims=True), z, gal, agn)


@cache
def prism() -> Library:
    """The library on the output bins of the prism, made once per process (``data/star_templates.npz``, sources in ``data/README.md``)."""
    d = np.load(Path(__file__).parent / "data" / "star_templates.npz")
    stars = [Template(str(n), d["star_wave"].astype(float), f.astype(float)) for n, f in zip(d["star_name"], d["star_flux"], strict=True)]
    galaxies = [Template(f"galaxy {i}", d["galaxy_wave"].astype(float), f.astype(float)) for i, f in enumerate(d["galaxy_flux"])]
    e = wave_edges("prism")
    return library(e[(e > RANGE[0]) & (e < RANGE[1])], lambda w: np.interp(w, *PRISM_R), stars, galaxies)


def _solve(cols: np.ndarray, y: np.ndarray) -> tuple[float, int, np.ndarray]:
    size = np.abs(cols).max(axis=1)
    live = size > 1e-6 * size.max()
    a, r = nnls(cols[live].T, y, maxiter=50 * len(cols))
    out = np.zeros(len(cols))
    out[live] = a
    return r**2, int((a > 0).sum()), out


def fit(flux: np.ndarray, err: np.ndarray, lib: Library, *, exclude: np.ndarray | None = None, coarse: int = 3) -> dict:
    """Best star against the best of the other families: ``lead`` (chi2 + k ln n, positive: star), ``star`` and ``chi2nu`` of its fit.

    ``exclude`` marks stars left out (tests on their own templates). The redshift is searched on every ``coarse``-th step first.
    """
    e = np.sqrt(err**2 + (SYS * np.nan_to_num(flux)) ** 2)
    ok = np.isfinite(flux) & np.isfinite(e) & (err > 0)
    n = int(ok.sum())
    out: dict = {"star": "", "lead": np.nan, "chi2nu": np.nan}
    if n < 60:
        return out
    y, w = flux[ok] / e[ok], 1 / e[ok]
    x = np.linspace(-1, 1, len(flux))[ok]
    s = lib.stars[:, ok] * w
    # one amplitude first, for the order; the tilt for the best twenty
    num, den = s @ y, (s**2).sum(1)
    first = np.where((num > 0) & (den > 0) & ~(exclude if exclude is not None else np.zeros(len(s), bool)), y @ y - num**2 / np.maximum(den, 1e-30), np.inf)
    trial = [(_solve(np.array([s[k] * (1 + TILT * x), s[k] * (1 - TILT * x)]), y)[0], int(k)) for k in np.argsort(first)[:20] if np.isfinite(first[k])]
    if not trial:
        return out
    chi, k = min(trial)
    star, other, left = chi + 3 * np.log(n), np.inf, chi
    for comp, use in ((lib.galaxy, lib.z < ZBREAK), (lib.galaxy, lib.z >= ZBREAK), (lib.agn, lib.z >= 0)):
        grid = np.flatnonzero(use)
        if not len(grid):
            continue
        done = {int(i): _solve(comp[i][:, ok] * w, y) for i in grid[::coarse]}
        for i in sorted(done, key=lambda i: done[i][0])[:4]:
            for j in range(max(i - coarse + 1, grid[0]), min(i + coarse, grid[-1] + 1)):
                if j not in done:
                    done[j] = _solve(comp[j][:, ok] * w, y)
        c, used, _ = min(done.values(), key=lambda v: v[0] + v[1] * np.log(n))
        if c + (used + 1) * np.log(n) < other:
            other, left = c + (used + 1) * np.log(n), c
    dof = max(n - 5, 1)
    scale = max(1.0, min(chi, left) / dof)    # errors that are too small must not make a statement
    return {"star": lib.names[k], "lead": float((other - star) / scale), "chi2nu": chi / dof}


#: Columns of the flag with unit and description, for the tables of a delivery.
COLUMNS = {
    "star_spec": ("", "1: the prism spectrum is fitted better by a star than by any galaxy or AGN (compact, S/N of 2 or more per bin); 0: no statement"),
    "star_spec_type": ("", "best star: spectral type (SpeX dwarfs, Pickles) or temperature (BT-Settl); only with star_spec = 1"),
    "star_spec_lead": ("", "chi-square lead of the star over every other family, penalized for free parameters; the flag needs 10"),
}


def star_flag(wave_lo: np.ndarray, flux: np.ndarray, err: np.ndarray, snr: float, size: float, response: np.ndarray | None = None) -> dict:
    """Columns :data:`COLUMNS` of one delivered prism spectrum (SPEC1D) with ``snr`` and ``size`` of its row in the summary.

    ``response``: relative response on the bins of the spectrum that is still in the fluxes; they are divided by it.
    """
    none = {"star_spec": 0, "star_spec_type": "", "star_spec_lead": np.nan}
    if not (snr >= MIN_SNR and size <= MAX_SIZE):
        return none
    lib = prism()
    use = (wave_lo > lib.edges[0] - 1) & (wave_lo < lib.edges[-1] - 1)
    if use.sum() != len(lib.edges) - 1:
        raise ValueError("the spectrum is not on the output bins of the prism")
    r = 1.0 if response is None else response[use]
    f = fit(flux[use] / r * 1e18, err[use] / r * 1e18, lib)
    good = bool(f["lead"] > LEAD and f["chi2nu"] < WORST)
    return {"star_spec": int(good), "star_spec_type": f["star"] if good else "", "star_spec_lead": f["lead"]}
