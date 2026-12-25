"""The measured line widths, point sources and sizes (docs/resolution.md)."""
import numpy as np
import pytest

from romanspec import broad, extract, resolution

#: Lines of point sources in the stacks, FWHM in A at 1.1, 1.4 and 1.7 um (2026-12-24)
PRISM = {"cosmos": (129.5, 210.3, 249.3), "edfn": (133.0, 218.4, 261.1), "pfac": (138.2, 225.6, 268.7), "edfs": (190.7, 299.8, 345.2)}


@pytest.mark.parametrize("field", PRISM)
def test_the_prism_has_the_measured_width_in_every_field(field: str) -> None:
    """One table for all fields made 14 of the 22 broad-line flags of EDF-S: its lines are 1.4 times wider."""
    assert np.allclose(resolution.fwhm("prism", np.array([11000, 14000, 17000]), field), PRISM[field], rtol=0.06)


def test_the_grism_leaves_a_normal_velocity_for_the_galaxies() -> None:
    for field, measured in {"a3128": 29.3, "cosmos": 28.9, "edfn": 30.6, "pfac": 32.4}.items():
        left = np.sqrt(measured**2 - resolution.fwhm("grism", 14000.0, field) ** 2) / 14000 * 2.998e5
        assert 150 < left < 330, field


def test_a_large_galaxy_along_the_dispersion_is_no_broad_line_source() -> None:
    """Sizes as the typical galaxy adds them gave 390 false broad lines in COSMOS grism: one that lies along the dispersion adds all of its size."""
    e = extract.wave_edges("grism")
    w, d = 0.5 * (e[1:] + e[:-1]), np.diff(e)
    kind = 6                                                                        # r50 = 0.33 arcsec
    c = 6564.61 * 2.2
    sig = np.hypot(float(resolution.fwhm("grism", c, "cosmos")), 0.9 * broad.source_fwhm(kind) * 10.8) / 2.3548
    f = 500 * np.exp(-0.5 * ((w - c) / sig) ** 2) / (sig * np.sqrt(2 * np.pi)) + np.random.default_rng(1).normal(0, 0.2, len(w))
    assert broad.measure(w, d, f * 1e-18, np.full(len(w), 0.2e-18), 1.2, kind, "grism", None, "cosmos")[0]["broad"] == 0


def test_a_line_as_wide_as_the_resolution_of_the_field_is_not_broad() -> None:
    e = extract.wave_edges("prism")
    w, d = 0.5 * (e[1:] + e[:-1]), np.diff(e)
    c = 6564.61 * 2.2
    sig = float(resolution.fwhm("prism", c, "edfs")) / 2.3548
    f = 3000 * np.exp(-0.5 * ((w - c) / sig) ** 2) / (sig * np.sqrt(2 * np.pi)) + np.random.default_rng(1).normal(0, 0.2, len(w))
    err = np.full(len(w), 0.2e-18)
    model = {k: broad.measure(w, d, f * 1e-18, err, 1.2, 0, "prism", None, k)[0]["bl_model"] for k in ("edfs", "cosmos")}
    assert model == {"edfs": "narrow", "cosmos": "single"}
