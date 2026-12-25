"""Tests on synthetic traces: flux recovery, deblending, alignment, sky and the combination."""
from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table

from romanspec import calibrate, kernels, profiles, sources
from romanspec.detector import Noise, local_scatter, sky_model
from romanspec.extract import HALF2D, Single, _rebin, combine, drop_one_sided, wave_edges, write

TABLES = profiles.library(profiles.gaussians())


def _trace(x0: float, n: int = 400, slope: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    y = np.arange(20, 20 + n, dtype=np.int32)
    return y, x0 + slope * (y - 20)


@pytest.mark.parametrize("kind", [0, 4, 8])
def test_horne_recovers_the_input_rate(kind: int) -> None:
    y, x = _trace(60.3)
    image = np.zeros((450, 140), np.float32)
    start, k, h = np.array([0, len(y)]), np.array([kind], np.int32), np.array([29])
    truth = np.linspace(1, 3, len(y))
    kernels.add(image, start, y, x, truth, k, h, TABLES)
    rate, _ = kernels.horne(image, np.ones_like(image), start, y, x, np.zeros(len(y)), k, h, TABLES)
    np.testing.assert_allclose(rate, truth, rtol=1e-3)


def test_narrow_profile_loses_light_of_an_extended_source() -> None:
    """The reason for the low flux of the first extraction (sigma = 1 px for every source)."""
    y, x = _trace(60.3)
    image = np.zeros((450, 140), np.float32)
    start, h = np.array([0, len(y)]), np.array([29])
    kernels.add(image, start, y, x, np.ones(len(y)), np.array([7], np.int32), h, TABLES)
    rate, _ = kernels.horne(image, np.ones_like(image), start, y, x, np.zeros(len(y)), np.array([0], np.int32), h, TABLES)
    assert np.median(rate) < 0.5


def test_iterations_separate_two_blended_sources() -> None:
    rng = np.random.default_rng(1)
    y, x = _trace(60.0)
    n = len(y)
    start = np.array([0, n, 2 * n])
    yy, xx = np.tile(y, 2).astype(np.int32), np.concatenate((x, x + 4.0))
    truth = np.concatenate((np.full(n, 2.0), np.full(n, 0.5)))
    kind, half = np.zeros(2, np.int32), np.array([20, 20])
    image = np.zeros((450, 140), np.float32)
    kernels.add(image, start, yy, xx, truth, kind, half, TABLES)
    image += rng.normal(0, 0.05, image.shape).astype(np.float32)
    ivar = np.full(image.shape, 1 / 0.05**2, np.float32)
    template = np.ones(2 * n)
    own = template.copy()
    for _ in range(6):
        model = np.zeros_like(image)
        kernels.add(model, start, yy, xx, own, kind, half, TABLES)
        rate, w = kernels.horne(image - model, ivar, start, yy, xx, own, kind, half, TABLES)
        own = kernels.smooth_amplitude(start, rate, w, template, own, 4.0, 12.0, 3, 64, 0.8)
    assert abs(np.median(own[:n]) - 2.0) < 0.03
    assert abs(np.median(own[n:]) - 0.5) < 0.03


def test_match_finds_offset_and_size() -> None:
    y, x = _trace(60.0)
    image = np.zeros((450, 140), np.float32)
    kernels.add(image, np.array([0, len(y)]), y, x + 0.5, np.ones(len(y)), np.array([5], np.int32), np.array([29]), TABLES)
    iv, zero = np.ones_like(image), np.zeros(len(y))
    shifts = np.arange(-1, 1.01, 0.25)
    best = shifts[np.argmax([kernels.match(image, iv, y, x, zero, 5, 20, TABLES, 5, d) for d in shifts])]
    assert best == 0.5
    sizes = [kernels.match(image, iv, y, x + 0.5, zero, 5, 20, TABLES, k, 0.0) for k in range(len(profiles.RADII))]
    assert int(np.argmax(sizes)) == 5


def test_sky_ignores_masked_sources() -> None:
    yy, xx = np.mgrid[:4088, :4088]
    truth = (0.8 + 0.05 * xx / 4088 - 0.03 * yy / 4088).astype(np.float32)
    image, use = truth.copy(), np.ones(truth.shape, bool)
    image[1000:1400, 1000:1400] += 50
    use[1000:1400, 1000:1400] = False
    assert np.max(abs(sky_model(image, use) - truth)) < 0.004


@pytest.mark.parametrize("element", ["grism", "prism"])
def test_combination_keeps_flux_and_error(element: str) -> None:
    rng = np.random.default_rng(2)
    edges = wave_edges(element)
    dw = np.full(len(edges), np.median(np.diff(edges)))
    wave = edges[0] + np.cumsum(dw) - dw / 2
    singles = []
    for _ in range(8):
        f = 5e-18 + rng.normal(0, 1e-18, len(wave))
        n = 2 * HALF2D + 1
        singles.append(Single("a", wave, dw, f, np.full(len(wave), 1e-18), np.zeros(len(wave)), np.zeros((len(wave), n)),
                              np.ones((len(wave), n)), 0, 5.0))
    singles[0].flux[50] = 1e-15  # an outlier in one exposure is clipped
    s = combine(singles, element, 0.0, 0.0)
    ok = np.isfinite(s.flux)
    pull = (s.flux[ok] - 5e-18) / s.err[ok]
    assert abs(np.mean(s.flux[ok]) / 5e-18 - 1) < 0.02
    assert abs(pull).max() < 6
    assert 0.5 < np.std(pull) < 1.15
    assert s.info["error_scale"] < 1.15


def test_half_of_a_row_as_footprint_gives_narrower_lines_and_the_same_flux(monkeypatch) -> None:
    """2026-12-25: with the full width of a row a line was smoothed by the row and again by the output bin."""
    from romanspec import extract
    rng = np.random.default_rng(5)
    edges = wave_edges("grism")
    step = float(np.median(np.diff(edges)))
    center, sigma, n = edges[400] + 0.3 * step, 1.1 * step, 2 * HALF2D + 1

    def exposures() -> list:
        out = []
        for _ in range(12):                                   # each exposure samples the line at its own phase
            wave = edges[300] + (np.arange(200) + rng.uniform()) * step
            f = 1e-18 + 2e-17 * np.exp(-0.5 * ((wave - center) / sigma) ** 2)
            out.append(Single("a", wave, np.full(len(wave), step), f, np.full(len(wave), 1e-19), np.zeros(len(wave)), np.zeros((len(wave), n)),
                              np.ones((len(wave), n)), 0, 5.0))
        return out

    def measure(footprint: float) -> tuple[float, float, float]:
        monkeypatch.setattr(extract, "FOOTPRINT", footprint)
        s = combine(exposures(), "grism", 0.0, 0.0)
        k = np.isfinite(s.flux) & (abs(s.wave - center) < 12 * step)
        line = s.flux[k] - 1e-18
        return float(np.sqrt(np.sum(line * (s.wave[k] - center) ** 2) / np.sum(line))), float(np.sum(line) * step), float(np.median(s.err[k]))
    (wide, flux_full, err_full), (narrow, flux_half, err_half) = measure(1.0), measure(0.5)
    assert 0.94 < narrow / wide < 0.985 and abs(flux_half / flux_full - 1) < 0.005 and abs(err_half / err_full - 1) < 0.02
    assert abs(narrow / np.hypot(sigma, step * np.sqrt((1 + 0.25) / 12)) - 1) < 0.02   # the line, the bin and half a row, in quadrature


def test_rebin_covers_every_row_once() -> None:
    edges = np.arange(1000.0, 2000.0, 11.0)
    wave = np.arange(1100.0, 1900.0, 10.0)
    _, r, w = _rebin(wave, np.full(len(wave), 10.0), edges)
    np.testing.assert_allclose(np.bincount(r, w), 10.0)


def test_unmodeled_light_inflates_errors_locally() -> None:
    pull = np.random.default_rng(3).normal(0, 1, (4088, 4088)).astype(np.float32)
    pull[1000:1500, 2000:2100] += 6
    f = local_scatter(pull, np.ones(pull.shape, bool))
    assert f[1250, 2050] > 5
    assert (f[2000:, :] > 1).mean() < 1e-3


def test_profile_measurement_does_not_depend_on_the_library_of_the_product(tmp_path: Path) -> None:
    """Measuring twice on the same product returns the true profile both times (the wings once grew at every run)."""
    truth = profiles.library(profiles.gaussians(((0.7, 0.8), (0.3, 2.5))))
    n, k = 900, 6
    y = np.tile(np.arange(100, 100 + n, dtype=np.int32), k)
    x = np.concatenate([300.0 + 500 * i + 0.013 * np.arange(n) for i in range(k)])
    start, kind, half = np.arange(k + 1) * n, np.zeros(k, np.int32), np.full(k, 29)
    image = np.zeros((4088, 4088), np.float32)
    kernels.add(image, start, y, x, np.full(k * n, 10.0), kind, half, truth)
    for i, lib in enumerate((TABLES, truth)):
        folder = tmp_path / str(i)
        folder.mkdir()
        own, _ = kernels.horne(image, np.ones_like(image), start, y, x, np.zeros(k * n), kind, half, lib)
        model = np.zeros_like(image)
        kernels.add(model, start, y, x, own, kind, half, lib)
        np.save(folder / "residual.npy", image - model)
        np.savez(folder / "rows.npz", start=start, y=y, x=x, own=own, contam=np.zeros(k * n), half=half, tables=lib)
        Table({"star": np.ones(k, bool), "sat": np.zeros(k, bool), "snr": np.full(k, 999.0), "kind": kind}).write(folder / "sources.fits")
        (folder / "meta.json").write_text("{}")
        p = calibrate.measure_psf([folder], "grism", 1)
        assert abs(p - truth[0]).max() < 0.03 * truth[0].max()


def test_a_calibration_file_replaces_a_link_and_leaves_its_target(tmp_path: Path) -> None:
    """The folder of a new run starts as links to the last one; written through a link, the old calibration would be lost."""
    old, new = tmp_path / "old.npz", tmp_path / "new.npz"
    np.savez(old, curve=np.zeros(3))
    new.symlink_to(old)
    calibrate._write(new, curve=np.ones(3))
    assert np.load(old)["curve"].sum() == 0 and np.load(new)["curve"].sum() == 3 and not new.is_symlink()
    assert len(list(tmp_path.iterdir())) == 2


def test_missing_bright_star_is_added_from_gaia() -> None:
    rng = np.random.default_rng(4)
    n = 300
    ra, dec, g = 50 + rng.uniform(0, 0.2, n), rng.uniform(-0.1, 0.1, n), rng.uniform(16, 18.4, n)
    color = rng.uniform(0.6, 2.5, n)
    flux = 10 ** (0.4 * (31.4 - (g[:, None] + np.array([0.3, 0.1]) - np.array([0.5, 0.7]) * color[:, None])))
    g[0] = 9.0
    d = {"id": np.arange(n), "ra": ra, "dec": dec, "r50": np.full(n, 0.14), "star": np.ones(n, bool), "sat": np.zeros(n, bool),
         "mag": 31.4 - 2.5 * np.log10(flux[:, 1]), "z_phot": np.zeros(n), "z_spec": np.zeros(n), "flux": flux.astype(np.float32)}
    d = {k: v[1:] for k, v in d.items()} | {"pivot": np.array([10600.0, 15770.0])}
    zero = np.zeros(n)
    gaia = Table({"ra": ra, "dec": dec, "pmra": zero, "pmdec": zero, "phot_g_mean_mag": g, "phot_bp_mean_mag": color + 1,
                  "phot_rp_mean_mag": zero + 1})
    out = sources.add_gaia(d, gaia)
    assert len(out["id"]) == n
    assert out["id"][-1] < 0
    assert abs(out["mag"][-1] - (9.0 + 0.1 - 0.7 * color[0])) < 0.03


def test_weights_do_not_follow_the_noise_of_the_pixel() -> None:
    """With errors taken from each pixel's own counts an empty trace reads negative; with the modeled variance it reads zero."""
    rng = np.random.default_rng(6)
    sky, read, gain = 0.8, 0.004, 0.006
    expect = np.full((1000, 1000), sky)
    expect[:, 500:520] = np.geomspace(1, 60, 1000)[:, None]
    data = (expect + rng.normal(0, 1, expect.shape) * np.sqrt(read + gain * expect)).astype(np.float32)
    err = np.sqrt(np.maximum(read + gain * data, 1e-4)).astype(np.float32)
    good = np.ones(data.shape, bool)
    y = np.tile(np.arange(1000, dtype=np.int32), 40)
    x = np.repeat(20.3 + 11 * np.arange(40), 1000)
    start, kind, half, none = np.arange(41) * 1000, np.zeros(40, np.int32), np.full(40, 10), np.zeros(len(y))
    rates = {}
    for name, var in (("own", err**2), ("model", Noise(data, err, good).variance(expect.astype(np.float32)))):
        r, w = kernels.horne(data - np.float32(sky), (1 / var).astype(np.float32), start, y, x, none, kind, half, TABLES)
        rates[name] = np.sum(r * w) / np.sum(w) * np.sqrt(np.sum(w))
    assert rates["own"] < -8
    assert abs(rates["model"]) < 3.5


def test_flux_does_not_depend_on_brightness_when_the_profile_is_wrong() -> None:
    """Weights with the source's own noise gave stars of 16 mag 7% less flux than those of 21 mag, relative to the photometry."""
    rng = np.random.default_rng(3)
    n, sky, read, gain = 20000, 0.9, 0.0004, 0.0012
    y, x = np.arange(n, dtype=np.int32), 30.2 + (0.01 * np.arange(n)) % 1
    start, true, used, half = np.array([0, n]), np.array([1], np.int32), np.array([0], np.int32), np.array([10])
    a = read + gain * sky
    ratio = {}
    for slope in (0.0, gain / a):
        for rate in (0.5, 50.0):
            signal = np.zeros((n, 61), np.float32)
            kernels.add(signal, start, y, x, np.full(n, rate), true, np.array([20]), TABLES)
            var = (a + gain * signal).astype(np.float32)
            image = (signal + rng.normal(0, 1, signal.shape) * np.sqrt(var)).astype(np.float32)
            model = np.zeros_like(image)
            kernels.add(model, start, y, x, np.full(n, rate), used, half, TABLES)
            r, w = kernels.horne(image - model, 1 / var, start, y, x, np.full(n, rate), used, half, TABLES, 0.0, slope)
            ratio[slope > 0, rate] = np.sum(r * w) / np.sum(w) / rate
            assert np.std((r - np.mean(r)) * np.sqrt(w)) == pytest.approx(1, abs=0.06)   # the errors hold with either weights
    assert abs(ratio[False, 50.0] / ratio[False, 0.5] - 1) > 0.02
    assert abs(ratio[True, 50.0] / ratio[True, 0.5] - 1) < 0.015


def test_light_at_one_roll_only_is_dropped_and_real_lines_stay() -> None:
    rng = np.random.default_rng(8)
    group = np.repeat([0, 3], 6)
    F = 5 + rng.normal(0, 1, (12, 600))
    F[:, 100:104] += 6            # an emission line of the source: at both rolls
    F[:6, 300:340] += 4           # a neighbor's zeroth order: at one roll
    bad = drop_one_sided(F, np.ones(F.shape), group)
    assert bad[:6, 305:335].all()
    assert not bad[6:].any()
    assert bad[:, 90:115].mean() == 0
    assert bad[:, 400:].mean() < 0.01


def test_written_file_holds_each_exposure_in_2d(tmp_path: Path) -> None:
    from astropy.io import fits
    rng = np.random.default_rng(9)
    edges = wave_edges("grism")
    wave, dw, n = 0.5 * (edges[1:] + edges[:-1]) + 3.0, np.diff(edges), 2 * HALF2D + 1
    singles = []
    for i in range(5):
        im = rng.normal(0, 0.1, (len(wave), n))
        im[400:404, HALF2D] += 2.0 + i
        iv = np.full(im.shape, 100.0)
        iv[600:700] = 0
        singles.append(Single(f"e{i}", wave, dw, np.ones(len(wave)), np.ones(len(wave)), np.zeros(len(wave)), im, iv, 0, 5.0, 142.0, 298.2))
    write(combine(singles, "grism", 1.0, 2.0), tmp_path / "a.fits")
    with fits.open(tmp_path / "a.fits") as h:
        cube, one, err, tab = h["SINGLE2D"].data, h["SPEC2D"].data, h["ERR2D"].data, h["SINGLE"].data
        assert cube.shape == (5, n, len(wave))
        assert one.shape == err.shape == cube.shape[1:]
        np.testing.assert_allclose(np.nanmax(cube[:, HALF2D], axis=1), np.arange(5) + 2.0, atol=0.35)
        assert np.isnan(cube[:, :, 620:680]).all()
        assert abs(np.nanmedian(err) / (0.1 / np.sqrt(5)) - 1) < 0.15
        assert abs(np.nanstd(one[:, 100:300]) / np.nanmedian(err) - 1) < 0.35
        assert abs(np.nanmedian(tab["noise"]) / 0.1 - 1) < 0.15
        assert tab["pa"][0] == 142.0


def test_an_empty_product_file_is_waited_for(tmp_path: Path, monkeypatch) -> None:
    """PFAC grism, 2026-12-25: an extraction that started seconds after the reduction saw rows.npz with its name and without its content."""
    from romanspec import extract
    f, waits = tmp_path / "rows.npz", []
    f.write_bytes(b"")

    def sleep(seconds: float) -> None:
        waits.append(seconds)
        if len(waits) == 2:
            np.savez(f, a=np.arange(5))
    monkeypatch.setattr(extract.time, "sleep", sleep)
    assert extract.mapped(f)["a"].tolist() == [0, 1, 2, 3, 4] and waits == [20, 40]
    f.write_bytes(b"")
    monkeypatch.setattr(extract.time, "sleep", lambda s: None)
    with pytest.raises(OSError, match="rows.npz is empty"):
        extract.mapped(f)


def test_mapped_npz_equals_loaded_npz(tmp_path: Path) -> None:
    from romanspec.extract import mapped
    a = {"start": np.arange(5), "x": np.linspace(0, 1, 1000).astype(np.float32), "tables": np.random.default_rng(0).normal(size=(12, 601)), "none": np.zeros(0)}
    np.savez(tmp_path / "rows.npz", **a)
    m = mapped(tmp_path / "rows.npz")
    for k, v in a.items():
        np.testing.assert_array_equal(m[k], v)


def test_star_wings_are_kept_and_follow_a_power_law() -> None:
    core = profiles.gaussians(((0.85, 0.75), (0.15, 2.2)))
    r = np.array([3.5, 5, 7, 10, 14, 20, 28, 38, 50.0])
    p = profiles.with_wings(core, r, 1.4 * r**-2.4)
    at = lambda d: np.interp(d, profiles.GRID, p)  # noqa: E731
    assert abs(p.sum() * profiles.STEP - 1) < 1e-6
    assert abs(at(60) / at(30) / 2**-2.4 - 1) < 0.05
    assert at(75) > 0


def test_saturated_cores_are_masked_and_short_traces_skipped() -> None:
    """A trace of 31 rows once broke the running mean; a star whose core lacks light loses its core pixels only."""
    from types import SimpleNamespace

    from romanspec import detector
    n = np.array([400, 31])
    start = np.append(0, np.cumsum(n))
    y, x = np.concatenate((np.arange(100, 500), np.arange(0, 31))), np.concatenate((np.full(400, 1000.0), np.full(31, 3000.0)))
    rows = SimpleNamespace(start=start, y=y, x=x, slice=lambda i: slice(start[i], start[i + 1]))
    tables = profiles.library(profiles.gaussians(((0.8, 0.8), (0.2, 6.0))))
    own, kind, half = np.full(len(y), 100.0), np.zeros(2, np.int32), np.array([60, 60])
    res = np.zeros((4088, 4088), np.float32)
    res[100:500, 998:1003] = -100 * np.interp(np.arange(-2, 3), profiles.GRID, tables[0]) * 0.9   # the core holds 10% of its light
    bad = detector.saturated_cores(res, np.ones(res.shape, bool), rows, own, kind, half, tables, {"star": np.ones(2, bool), "mag": np.array([10.0, 10.0])})
    assert bad[150:450, 1000].all()
    assert not bad[:, 1010:].any()


def test_steep_glow_is_followed_and_faint_traces_survive() -> None:
    from romanspec import detector
    y, x = np.mgrid[:4088, :4088].astype(np.float32)
    glow = 0.15 * np.exp(-0.5 * ((x - 500) / 60) ** 2) * np.exp(-0.5 * ((y - 2900) / 500) ** 2)
    image = 0.7 + glow + np.random.default_rng(1).normal(0, 0.05, x.shape).astype(np.float32)
    image[2400:3400, 519:522] += 0.05   # a source that no mask covers
    use = np.ones(x.shape, bool)
    box = np.s_[2700:3100, 400:600]
    old, new = (f(image, use)[box] - 0.7 - glow[box] for f in (detector.sky_model, detector.glow_model))
    assert abs(old).max() > 0.03
    assert np.percentile(abs(new), 99) < 0.012
    assert abs(new[:, 119:122].mean()) < 0.006


def test_close_position_angles_are_one_roll() -> None:
    from romanspec.extract import roll_groups
    assert len(set(roll_groups([175.4, 175.6, 176.1]))) == 1
    assert roll_groups([176.0, 150.0, 175.0]).tolist() == [1, 0, 1]
    assert len(set(roll_groups([40, 50, 60]))) == 3
    assert len(set(roll_groups([359.5, 0.5, 90]))) == 2


def test_summaries_are_found_without_listing_the_directory(tmp_path: Path, monkeypatch) -> None:
    from romanspec import cli
    for n in ("summary_0.ecsv", "summary_12.ecsv", "a_grism.fits"):
        (tmp_path / n).write_text("")
    monkeypatch.setattr(Path, "glob", lambda *a: (_ for _ in ()).throw(AssertionError("listed")))
    assert [f.name for f in cli.summaries(tmp_path)] == ["summary_0.ecsv", "summary_12.ecsv"]


def test_line_limit_is_that_of_a_matched_filter(tmp_path: Path) -> None:
    from astropy.io import fits
    from astropy.table import Table

    from romanspec import resolution, summary
    e = wave_edges("grism")
    w, d, err = 0.5 * (e[1:] + e[:-1]), np.diff(e), 1e-18
    hdus = [fits.PrimaryHDU(), fits.BinTableHDU(Table({"wave": w, "wave_lo": e[:-1], "wave_hi": e[1:], "err": np.full(len(w), err)}), name="SPEC1D"),
            fits.BinTableHDU(Table({"exptime": [100.0, 200.0]}), name="SINGLE")]
    fits.HDUList(hdus).writeto(tmp_path / "a.fits")
    seconds, line, _ = summary.limits(tmp_path / "a.fits", "grism")
    s = float(resolution.fwhm("grism", 14000.0)) / 2.3548
    p = np.exp(-0.5 * ((w - 14000) / s) ** 2) / (s * np.sqrt(2 * np.pi))
    assert seconds == 300
    assert abs(line / (5e18 / np.sqrt(np.sum(p**2 / err**2))) - 1) < 0.03


def test_newest_frozen_release_is_used_and_a_new_catalog_is_noticed(tmp_path: Path) -> None:
    from astropy.table import Table

    from romanspec import config, sources
    for v, frozen, flux in (("v3.2", True, 100.0), ("v3.10", True, 100.0), ("v3.11", False, 100.0)):
        d = tmp_path / f"x_roman_{v}/catalog"
        d.mkdir(parents=True)
        Table({"id": [1, 2], "ra": [10.0, 10.01], "dec": [0.0, 0.0], "f_f158": [flux, 50.0], "e_f158": [1.0, 1.0], "f_f106": [flux, 50.0],
               "e_f106": [1.0, 1.0]}).write(d / f"selection_{v}.fits")
        if frozen:
            (d.parent / "FROZEN.json").write_text("{}")
    cfg = config.Config((), tmp_path / "work", tmp_path / "gaia", {}, {"x": str(tmp_path / "x_roman_v*/catalog/selection_v*.fits")})
    assert cfg.catalog("x").parents[1].name == "x_roman_v3.10"
    first = sources.fingerprint(cfg, "x")
    (tmp_path / "x_roman_v3.11/FROZEN.json").write_text("{}")
    assert sources.fingerprint(cfg, "x") == first   # the same sources and fluxes: nothing to redo
    t = Table.read(tmp_path / "x_roman_v3.11/catalog/selection_v3.11.fits")
    t["id"] = [2, 1]
    t.write(tmp_path / "x_roman_v3.11/catalog/selection_v3.11.fits", overwrite=True)
    sources._LOADED.clear()
    sources._HASHES.clear()
    sources.cache_file(cfg, "x").unlink()
    assert sources.fingerprint(cfg, "x") != first


def test_a_source_table_built_before_the_gaia_table_is_built_again(tmp_path: Path, monkeypatch, caplog) -> None:
    """``extract --pos`` before the first ``gaia`` left a table without the bright stars, for good."""
    from astropy.table import Table

    from romanspec import config, sources
    Table({"id": [1, 2], "ra": [10.0, 10.01], "dec": [0.0, 0.0], "f_f158": [100.0, 50.0], "e_f158": [1.0, 1.0]}).write(tmp_path / "catalog.fits")
    cfg = config.Config((), tmp_path / "work/v1", tmp_path / "gaia", {}, {"x": str(tmp_path / "catalog.fits")})
    added = []
    monkeypatch.setattr(sources, "add_gaia", lambda d, gaia: added.append(len(gaia)) or d)
    sources.load(cfg, "x")
    mark = sources.without_gaia(sources.cache_file(cfg, "x"))
    assert mark.exists() and mark.parent == cfg.work / "sources" and not added
    sources._LOADED.clear()
    sources.load(cfg, "x")                                   # still no Gaia table: the table on disk serves
    cfg.gaia.mkdir()
    Table({"ra": [10.0, 10.2, 10.3]}).write(cfg.gaia / "gaia_dr3.fits")
    assert sources.load(cfg, "x") is not None and not added  # this process read it before the Gaia table came
    sources._LOADED.clear()                                  # the next process
    with caplog.at_level("INFO"):
        sources.load(cfg, "x")
    assert added == [3] and not mark.exists() and any("built again" in m for m in caplog.messages)
    sources._LOADED.clear()
    sources.load(cfg, "x")
    assert added == [3]                                      # once


def test_a_chain_keeps_the_release_it_started_with(tmp_path: Path, monkeypatch) -> None:
    """EDF-N and PFAC, 2026-12-25: the v3.5 catalogs were to be frozen while the spectra on v3.3 ran, which would have stopped their extraction."""
    from romanspec import config
    for v in ("v3.3.2", "v3.5"):
        d = tmp_path / f"x_roman_{v}/catalog"
        d.mkdir(parents=True)
        (d / f"selection_{v}.fits").write_text("")
        (d.parent / "FROZEN.json").write_text("{}")
    cfg = config.Config((), tmp_path / "work", tmp_path / "gaia", {}, {k: str(tmp_path / "x_roman_v*/catalog/selection_v*.fits") for k in ("x", "y")})
    assert cfg.catalog("x").parents[1].name == "x_roman_v3.5"
    monkeypatch.setenv("ROMANSPEC_PIN", "x=x_roman_v3.3.2,z=z_roman_v1")
    assert cfg.catalog("x").parents[1].name == "x_roman_v3.3.2" and cfg.catalog("y").parents[1].name == "x_roman_v3.5"   # another field is not pinned
    monkeypatch.setenv("ROMANSPEC_PIN", "x=x_roman_v9")
    with pytest.raises(FileNotFoundError, match="pinned release x_roman_v9"):
        cfg.catalog("x")


def test_a_field_without_a_frozen_release_does_not_stop_the_others(tmp_path: Path, caplog) -> None:
    from astropy.table import Table

    from romanspec import config, sources
    d = tmp_path / "x_roman_v1/catalog"
    d.mkdir(parents=True)
    Table({"id": [1, 2], "ra": [10.0, 10.01], "dec": [0.0, 0.0], "f_f158": [100.0, 50.0], "e_f158": [1.0, 1.0]}).write(d / "selection_v1.fits")
    (d.parent / "FROZEN.json").write_text("{}")
    cfg = config.Config((), tmp_path / "work", tmp_path / "gaia", {}, {k: str(tmp_path / f"{k}_roman_v*/catalog/selection_v*.fits") for k in ("new", "x")})
    assert cfg.releases() == "x_roman_v1"
    with caplog.at_level("WARNING"):
        assert sources.field_at(cfg, 10.0, 0.0) == "x" and sources.field_at(cfg, 10.0, 0.0) == "x"
    assert sum("no frozen release catalog" in m for m in caplog.messages) == 1   # said once
    with pytest.raises(FileNotFoundError):
        cfg.catalog("new")


def test_changes_are_written_or_counted() -> None:
    from romanspec import summary
    old, new = {"programs": {"1": 4}, "n_spectra": 10, "n_with_line": 2}, {"programs": {"1": 4, "2": 6}, "n_spectra": 1200, "n_with_line": 5}
    assert summary.change_lines("x_grism_v1", new, None, {}) == ["first version"]
    assert summary.change_lines("x_grism_v2", new, old, {"x_grism_v2": ["why"]}) == ["why"]
    lines = summary.change_lines("x_grism_v2", new, old, {"next": ["method"]})
    assert lines[0] == "method" and "program 2: 0 to 6 exposures" in lines[1] and "10 to 1,200 spectra" in lines[2]


def test_lines_about_newer_code_are_not_used_for_an_older_delivery(tmp_path: Path) -> None:
    from romanspec import summary
    (tmp_path / "COMMIT").write_text("abc\n")
    written = {"next": ["new rule"], "x_grism_v2": ["why"]}
    assert summary.lines_for(written, "abc", tmp_path) == written
    assert summary.lines_for(written, "old", tmp_path) == {"x_grism_v2": ["why"]}


def test_images_of_a_field_by_area() -> None:
    """Every program that covers the field counts, and no program counts elsewhere."""
    from romanspec import index
    t = Table({"ra": [150.0, 150.1, 170.0, 170.0], "dec": [2.0, 2.0, 2.0, 2.0], "element": ["grism", "prism", "grism", "grism"],
               "program": ["00999", "00999", "01091", "00999"], "exposure": [f"r0099900000000000000_000{k}" for k in range(4)], "stem": list("abcd"),
               "start": ["2026-12-01T00:00:00"] * 4})
    got = index.of_field(t, {"area": [150.0, 2.0, 600]}, "grism")
    assert list(got["stem"]) == ["a"]


def test_basic_configuration(monkeypatch, checkout: Path) -> None:
    from romanspec import config
    basic = checkout / "config_basic.yaml"
    monkeypatch.delenv("ROMAN_SPEC_ROOT", raising=False)
    with pytest.raises(ValueError, match="ROMAN_SPEC_ROOT"):
        config.load(basic)
    monkeypatch.setenv("ROMAN_SPEC_ROOT", "/somewhere")
    cfg = config.load(basic)
    assert str(cfg.root) == "/somewhere" and not cfg.code and "{element}" in cfg.l2_glob[0]


def test_an_image_far_from_all_its_sources_is_skipped() -> None:
    from romanspec import extract

    rng = np.random.default_rng(1)
    t = {"ra": 150 + rng.uniform(0, 0.12, 2000), "dec": 2 + rng.uniform(0, 0.12, 2000)}
    assert not extract.off_image(t, 150.06, 2.06) and extract.off_image(t, 150.06, 2.14)
    assert not extract.off_image({k: v[:100] for k, v in t.items()}, 150.06, 2.14)   # too few sources to tell
