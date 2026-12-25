"""Star flag of prism spectra: on made-up templates and on the library in the package."""
import numpy as np
import pytest

from romanspec import classify as c
from romanspec.extract import wave_edges

EDGES = np.arange(7600.0, 18000.0, 60.0)
WAVE = np.arange(900.0, 60000.0, 5.0)


def dwarf() -> c.Template:
    """Peaks between water bands, as in a T dwarf."""
    f = sum(a * np.exp(-0.5 * ((WAVE - w) / s) ** 2) for w, s, a in ((10700, 700, 0.8), (12700, 500, 1.0), (15900, 700, 0.7)))
    return c.Template("T", WAVE, f + 0.02)


@pytest.fixture(scope="module")
def lib() -> c.Library:
    young, old = c.Template("young", WAVE, (WAVE / 5000.0) ** -2.0), c.Template("old", WAVE, np.where(WAVE < 4000, 0.3, 1.0) * (WAVE / 5000.0) ** -0.5)
    return c.library(EDGES, lambda w: np.full(len(w), 90.0), [dwarf(), c.Template("G", WAVE, (WAVE / 5000.0) ** -3.0)], [young, old], step=0.008)


def noisy(flux: np.ndarray, snr: float, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    e = np.full(len(flux), np.median(flux[flux > 0]) / snr)
    return flux + np.random.default_rng(seed).normal(0, e), e


def at(lib: c.Library, z: float) -> int:
    return int(np.argmin(abs(lib.z - z)))


def test_a_dwarf_leads_and_a_galaxy_a_break_and_an_agn_do_not(lib: c.Library) -> None:
    star = c.fit(*noisy(lib.stars[0], 10), lib)
    assert star["star"] == "T" and star["lead"] > c.LEAD and star["chi2nu"] < 2
    agn = lib.agn[at(lib, 1.2)]   # a power law with a broad and a narrow line: Halpha at 3500 km/s and [O III]
    for flux in (lib.galaxy[at(lib, 1.0), 1], lib.galaxy[at(lib, 7.0), 0], agn[0] + 2 * agn[14] + 0.5 * agn[7]):
        assert not c.fit(*noisy(flux, 25), lib)["lead"] > c.LEAD


def test_noise_and_missing_data_make_no_star(lib: c.Library) -> None:
    n = len(EDGES) - 1
    for seed in range(6):
        assert not c.fit(np.random.default_rng(seed).normal(0.3, 1, n), np.ones(n), lib)["lead"] > c.LEAD
    f, e = noisy(lib.stars[0], 10)
    f[20:] = np.nan
    assert np.isnan(c.fit(f, e, lib)["lead"])


def test_a_tilt_beyond_the_limit_fits_worse(lib: c.Library) -> None:
    x = np.linspace(-1, 1, len(EDGES) - 1)
    small, large = (c.fit(*noisy(lib.stars[0] * (1 + t * x), 30), lib) for t in (0.1, 0.8))
    assert large["chi2nu"] > 2 * small["chi2nu"]


def test_smoothing_keeps_a_flat_spectrum_and_the_flux_of_a_line() -> None:
    fine = np.exp(np.arange(np.log(7000), np.log(19000), 0.0012))
    m = c.smoothing(EDGES, fine, lambda w: np.full(len(w), 90.0))
    assert np.allclose(m @ np.ones(len(fine)), 1)
    line = c.lines(fine, [(12000.0, 1.0)], 1000.0)
    assert abs((m @ line) @ np.diff(EDGES) - 1) < 0.02


def test_flag_of_a_delivered_spectrum() -> None:
    lib, lo = c.prism(), wave_edges("prism")[:-1]
    use = (lo > lib.edges[0] - 1) & (lo < lib.edges[-1] - 1)
    flux, err = np.full(len(lo), np.nan), np.full(len(lo), np.nan)
    k = next(i for i, n in enumerate(lib.names) if n.startswith("M8"))
    flux[use], err[use] = (v * 1e-18 for v in noisy(lib.stars[k], 8))
    got = c.star_flag(lo, flux, err, snr=8.0, size=0.0)
    assert got["star_spec"] == 1 and got["star_spec_type"].startswith("M") and set(got) == set(c.COLUMNS)
    wrong = 1 + 0.6 * np.sin(lo / 700)
    assert c.star_flag(lo, flux * wrong, err * wrong, 8.0, 0.0, response=wrong)["star_spec_lead"] == pytest.approx(got["star_spec_lead"], rel=1e-6)
    assert c.star_flag(lo, flux, err, snr=1.5, size=0.0)["star_spec"] == 0 == c.star_flag(lo, flux, err, snr=8.0, size=0.3)["star_spec"]
