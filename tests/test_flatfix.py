"""Detector templates and the response from stars, on synthetic products."""
import json
from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table

from romanspec import calibrate, flatfix, geometry, sources
from romanspec.geometry import NPIX


def _product(folder: Path, rng: np.random.Generator, pattern: np.ndarray, sky: float, noise: float = 0.05) -> Path:
    """A reduced image with a fixed pattern, noise, and one bright trace that the model has not removed."""
    folder.mkdir(parents=True)
    image = sky * pattern + rng.normal(0, noise, pattern.shape).astype(np.float32)
    image[:, 1000:1003] += 5
    np.save(folder / "residual.npy", image.astype(np.float16))
    np.save(folder / "error.npy", np.full(pattern.shape, noise, np.float16))
    y = np.arange(NPIX)
    np.savez(folder / "rows.npz", y=y, x=np.full(NPIX, 1001.0), own=np.full(NPIX, 5.0))
    (folder / "meta.json").write_text(json.dumps({"sky": sky, "noise": noise, "element": "grism", "exptime": 190.0, "path": ""}))
    return folder


def test_template_recovers_the_pattern_and_leaves_sources_out(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    pattern = np.zeros((NPIX, NPIX), np.float32)
    pattern[500:540, 200:240] = 0.02
    pattern[900:910, :] = -0.02
    folders = [_product(tmp_path / str(i), rng, pattern, sky) for i, sky in enumerate((0.6, 0.6, 1.1, 1.1, 0.8, 0.8))]
    t = flatfix.template(*flatfix.accumulate(folders)["sky"])
    assert t[510:530, 210:230].mean() == pytest.approx(0.02, abs=0.002)
    assert t[902:908, 2000:3000].mean() == pytest.approx(-0.02, abs=0.002)
    assert abs(t[2000:3000, 1000:1003]).max() == 0          # masked in every image: nothing is corrected there
    assert abs(t[2000:3000, 2000:3000].mean()) < 1e-3


def test_no_template_no_change(tmp_path: Path) -> None:
    from types import SimpleNamespace
    assert flatfix.pattern(SimpleNamespace(calib=tmp_path), "grism", 2, 0.6) == 0.0


def test_star_sed_meets_its_photometry_and_follows_the_star_between_the_bands() -> None:
    d = calibrate._models()
    cool = int(np.argmin(abs(d["teff"][:, 0] - 3300) + abs(d["teff"][:, 1])))
    bands = ("f087", "f106", "f129", "f158", "f184")
    pivot = np.array([sources.PIVOT[b] for b in bands], float)
    flux = 5000 * np.array([d[b][cool] for b in bands])
    wave = np.arange(8000.0, 18000.0, 50)
    truth = 5000 * np.interp(wave, d["wave"], d["flux"][cool]) * 1e-32 * 2.99792458e18 / 14000.0**2
    assert np.abs(calibrate.star_sed(flux, pivot, wave) / truth - 1).max() < 0.01
    assert np.abs(sources.flambda(flux, pivot, wave) / truth - 1).max() > 0.05      # a straight line between the bands does not


def test_response_has_one_curve_per_detector() -> None:
    rng = np.random.default_rng(2)
    n = calibrate.NBIN
    x = np.linspace(-1, 1, n)
    shape, tilt = 0.7 * (1 - 0.2 * x**2), np.linspace(-0.1, 0.1, 18)
    sca = np.repeat(np.arange(1, 19), 200)
    curves = shape * (1 + tilt[sca - 1][:, None] * x) * (1 + 0.05 * rng.normal(size=(len(sca), n)))
    curves[sca == 5] = np.nan                                                       # a detector without stars takes the common curve
    r = calibrate.fit_response(curves[sca != 5], sca[sca != 5], "prism")
    truth = shape * (1 + tilt[:, None] * x)
    assert np.abs(r["curve"] / truth - 1)[np.arange(18) != 4][:, 3:-3].max() < 0.02
    assert np.isfinite(r["curve"]).all()


def test_response_follows_a_band_edge_that_differs_between_detectors() -> None:
    rng = np.random.default_rng(3)
    grid = np.linspace(9600, 19500, calibrate.NBIN + 1)
    mid = 0.5 * (grid[1:] + grid[:-1])
    edge = 1 + 0.3 * np.linspace(-1, 1, 18)[:, None] * np.clip((mid - 18600) / 600, 0, 1)
    sca = np.repeat(np.arange(1, 19), 200)
    curves = 0.7 * edge[sca - 1] * (1 + 0.05 * rng.normal(size=(len(sca), len(mid))))
    red = (mid > 18600) & (mid < 19100)
    error = np.abs(calibrate.fit_response(curves, sca, "grism")["curve"] / (0.7 * edge) - 1)[:, red]
    assert error.max() < 0.02      # smoothed over three bins like the middle of the band: 0.05


def test_smooth_flat_comes_from_stars_at_several_places_and_not_from_the_catalog() -> None:
    rng = np.random.default_rng(4)
    truth = np.zeros((18, flatfix.terms(0.0, 0.0).shape[-1]))
    truth[7, 0], truth[7, 3] = 0.05, -0.08
    n, stars = 40, 300
    star, sca = np.repeat(np.arange(stars), n), np.full(stars * n, 8)
    x, y0 = rng.uniform(100, 3988, stars * n), rng.uniform(500, 3500, stars * n)
    column = np.repeat(x[:, None], calibrate.NBIN, 1)
    row = y0[:, None] + np.linspace(-400, 400, calibrate.NBIN)
    wrong = 1 + 0.1 * rng.normal(size=stars)[star]      # photometry of each star is off by 10%
    curves = wrong[:, None] * np.exp(flatfix.terms(column, row) @ truth[7]) * (1 + 0.03 * rng.normal(size=row.shape))
    got = calibrate.fit_flat(curves, row, column, sca, star, "grism")
    px, py = np.meshgrid(np.arange(200, 4000, 400), np.arange(200, 4000, 400))
    assert np.abs(flatfix.terms(px, py) @ (got[7] - truth[7])).max() < 0.01
    assert not got[0].any()        # a detector without stars is left alone


def test_sensitivity_is_the_fitted_term_and_nearly_constant_across_a_trace(tmp_path: Path) -> None:
    from types import SimpleNamespace
    cfg = SimpleNamespace(calib=tmp_path)
    y = np.arange(500.0, 1400.0)
    assert flatfix.sensitivity(cfg, "grism", 8, np.full(900, 700.0), y) == 1.0
    c = np.zeros((18, flatfix.terms(0.0, 0.0).shape[-1]))
    c[7] = np.linspace(-0.05, 0.05, c.shape[1])
    np.savez(flatfix.flat_path(cfg, "grism"), coefficients=c)
    assert flatfix.sensitivity(cfg, "grism", 8, np.array([2044.0]), np.array([2044.0]))[0] == pytest.approx(1)
    a, b = (flatfix.sensitivity(cfg, "grism", 8, np.full(900, x), y) for x in (698.0, 702.0))
    assert np.abs(a / b - 1).max() < 1e-3


class _Step:
    """Pre-flight curve of level 2 with sharp edges at 1.0 and 1.9 um."""

    def response(self, sca: int, wave: np.ndarray, dwave: np.ndarray) -> np.ndarray:
        return np.where((wave > 10000) & (wave < 19000), 2.0, 0.0)


def _response(edges: dict[str, float] | None) -> geometry.Response:
    r = geometry.Response.__new__(geometry.Response)
    r.curve, r.sca, r.correction, r.edges = _Step(), 1, None, edges
    return r


def test_band_edges_move_with_the_place_on_the_detector_and_nothing_else_does() -> None:
    """The red edge of the grism changes by up to 4 nm from the center to the side of a detector (2026-12-24)."""
    wave = np.arange(9500.0, 19500.0, 10.0)
    r = _response({"blue_0_nm": 0.0, "blue_x_nm": 0.0, "blue_y_nm": 0.0, "red_0_nm": 0.0, "red_x_nm": 4.0, "red_y_nm": 0.0})
    left, middle, right = (r.at(wave, np.full(len(wave), 10.0), x, 2044.0) for x in (0.0, 2044.0, 4088.0))
    last = [wave[v > 1][-1] for v in (left, middle, right)]
    assert np.allclose(np.diff(last), 40, atol=10)
    inside = (wave > 10600) & (wave < 18300)
    assert np.allclose(left[inside], r(wave, None)[inside]) and np.allclose(right[inside], 2)
    assert np.allclose(_response(None).at(wave, None, 0.0, 0.0), r(wave, None))


def test_wavelength_zero_point_per_detector(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from romanspec import extract
    cfg = SimpleNamespace(calib=tmp_path)
    Table({"detector": np.arange(1, 19), "offset_px": np.linspace(0.35, -0.59, 18)}).write(tmp_path / "wavelength_prism.ecsv")
    assert extract.wave_offset(cfg, "prism", 1) == pytest.approx(0.35) and extract.wave_offset(cfg, "prism", 18) == pytest.approx(-0.59)
    assert extract.wave_offset(cfg, "grism", 18) == 0
