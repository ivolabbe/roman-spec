"""Line finder on synthetic spectra: a real line at two rolls, a contaminant at one, and noise only."""
import numpy as np
import pytest

from romanspec import lines
from romanspec.extract import HALF2D, Single, Spectrum, combine, wave_edges


def _singles(line: float, bump: float, seed: int, broad: float = 0.0, third: tuple[float, float] | None = None) -> list[Single]:
    """Two rolls of six exposures; ``third``: line strength and noise of a third roll of two."""
    rng = np.random.default_rng(seed)
    e = wave_edges("grism")
    w, dw = 0.5 * (e[1:] + e[:-1]), np.diff(e)
    g = lambda c, s: np.exp(-0.5 * ((w - c) / s) ** 2)
    x = np.arange(-HALF2D, HALF2D + 1)
    psf = np.exp(-0.5 * (x / 1.0) ** 2)
    out = []
    for i in range(14 if third else 12):
        group = 0 if i < 6 else 3 if i < 12 else 6
        line, noise = third if group == 6 else (line, 0.6)
        src = 1.0 + line * g(14000, 14) + broad * g(14000, 90)
        extra = bump * g(16500, 40) if group == 0 else 0 * w
        f = src + extra + rng.normal(0, noise, len(w))
        im = (src - 1.0)[:, None] * psf + extra[:, None] * np.exp(-0.5 * ((x - 3) / 1.5) ** 2) + rng.normal(0, 0.3, (len(w), len(x)))
        out.append(Single(str(i), w, dw, f * 1e-18, np.full(len(w), noise * 1e-18), np.zeros(len(w)), im, np.ones(im.shape), 0, 1.0, 30.0 * group))
    return out


def test_real_line_is_credible_and_one_roll_bump_is_not() -> None:
    found = lines.find(combine(_singles(4.0, 5.0, 1), "grism", 0, 0))
    good = [p for p in found if p.credible]
    assert len(good) == 1
    assert abs(good[0].wave - 14000) < 8
    assert abs(good[0].flux / (4e-18 * 14 * np.sqrt(2 * np.pi)) - 1) < 0.25


def test_a_shallow_roll_does_not_remove_a_line_and_a_deep_one_without_it_does() -> None:
    at = lambda third: [p for p in lines.find(combine(_singles(4.0, 0, 1, third=third), "grism", 0, 0)) if abs(p.wave - 14000) < 20]  # noqa: E731
    shallow, deep = at((4.0, 6.0)), at((0.0, 0.5))
    assert shallow[0].roll_snr < 3 and shallow[0].tier == "A"
    assert not any(p.credible for p in deep)
    # the rule itself, without the rejection of one-sided light in `combine`
    spec = combine(_singles(4.0, 0, 1), "grism", 0, 0)
    spec.rolls.append((np.full(len(spec.flux), 1e-18), np.full(len(spec.flux), 0.35e-18)))
    assert "rolls" in max((p for p in lines.find(spec) if abs(p.wave - 14000) < 20), key=lambda p: p.snr).failed


def test_a_line_beside_removed_light_is_suspect_and_stays() -> None:
    spec = combine(_singles(4.0, 0, 1), "grism", 0, 0)
    line = lambda: next(p for p in lines.find(spec) if abs(p.wave - 14000) < 20)  # noqa: E731
    assert line().suspect == 0
    light = np.exp(-0.5 * ((spec.wave - 14050) / 60) ** 2)
    spec.crossing = 1.1e-18 * light
    assert line().suspect == 1 and line().credible
    spec.crossing = 5e-18 * light
    assert "crossing light" in line().failed and not line().credible and spec.crossing_snr > 5
    spec.crossing = 5e-18 * np.exp(-0.5 * ((spec.wave - 16000) / 60) ** 2)
    assert line().suspect == 0


def test_low_signal_is_marked() -> None:
    line = lambda f: next(p for p in lines.find(combine(_singles(f, 0, 1), "grism", 0, 0)) if abs(p.wave - 14000) < 20)  # noqa: E731
    weak, strong = line(0.83), line(4.0)
    assert 6.5 < weak.snr < 8 and weak.credible and weak.suspect == 8 and strong.suspect == 0


def test_noise_gives_no_credible_line() -> None:
    assert not any(p.credible for s in range(20) for p in lines.find(combine(_singles(0, 0, 100 + s), "grism", 0, 0)))


def test_line_brighter_than_the_source_is_rejected() -> None:
    pivot = np.array([10600.0, 15770.0])
    faint, bright = 10 ** (0.4 * (31.4 - 23.5)) * np.ones(2), 10 ** (0.4 * (31.4 - 18.0)) * np.ones(2)
    assert lines.over_photometry(16600, 2e-14, 1e-16, pivot, faint)
    assert not lines.over_photometry(16600, 2e-14, 1e-16, pivot, bright)
    assert not lines.over_photometry(16600, 1.2e-16, 1e-17, pivot, faint)   # equivalent width about 1100 A: kept


def test_quick_filter_passes_a_line_at_two_rolls_and_drops_a_bump_at_one() -> None:
    e = wave_edges("grism")
    w = 0.5 * (e[1:] + e[:-1])
    ok = (w > 10200) & (w < 18800)
    rng = np.random.default_rng(12)
    g = lambda c, s: np.exp(-0.5 * ((w - c) / s) ** 2)  # noqa: E731
    noise = rng.normal(0, 0.2, (2, len(w)))
    weight = np.full((2, len(w)), 1 / 0.2**2)
    line, bump = 1.2 * g(14000, 14), 3 * g(16500, 40)
    assert lines.peak_snr((1 + line + noise) * weight, weight, ok, "grism") > lines.SNR_QUICK
    assert lines.peak_snr((1 + noise + np.array([bump, 0 * bump])) * weight, weight, ok, "grism") < lines.SNR_QUICK
    assert lines.peak_snr((1 + noise) * weight, weight, ok, "grism") < lines.SNR_QUICK


def test_a_weak_line_counts_in_a_galaxy_and_not_in_a_star() -> None:
    """Of 168 false grism lines at S/N 7 to 10 in sources with continuum, 161 were in stars, beside their absorption lines (2026-12-24)."""
    def line(snr: float) -> lines.Line:
        return lines.Line(15000.0, snr, 1e-17, 1e-18, 1.5, 1.0, 2, 4.0, 0.8, 0.0, 0.0, 1.0, 0.0, credible=True, tier="A")
    peaks = [line(7.0), line(9.9), line(12.0)]
    lines.reject_weak_in_star(peaks, "grism")
    assert [p.credible for p in peaks] == [False, False, True] and peaks[0].failed == "star"
    assert lines.SNR_MIN <= lines.SNR_TWO["grism"] < lines.SNR_SECURE["grism"] <= lines.SNR_STAR["grism"]


def test_the_focus_test_is_wider_for_weak_lines_at_two_angles_only(monkeypatch) -> None:
    """At 0.55 it failed 30% of the injected lines near the limit, and nine of ten lines between 0.45 and 0.55 are real (2026-12-24)."""
    def tier(level: float, focus: float, rolls: int = 2) -> str:
        monkeypatch.setattr(lines, "_across", lambda *_: (0.0, True, focus))
        spec = combine(_singles(level, 0, 1), "grism", 0, 0)
        spec.rolls = spec.rolls[:rolls]
        return next(p for p in lines.find(spec) if abs(p.wave - 14000) < 20).tier
    assert tier(1.2, 0.5) == "A" and tier(1.2, 0.4) == "" and tier(4.0, 0.5) == "" and tier(4.0, 0.6) == "A"
    assert tier(1.2, 0.5, rolls=1) == ""
    assert lines.SNR_SINGLE["prism"] < lines.SNR_SINGLE["grism"]


def test_a_line_near_the_end_of_the_band_is_found_beside_a_high_last_bin(monkeypatch) -> None:
    """The last bin must not set the continuum of the last half window (Halpha of cosmos_3039000595 at 10,113 A had S/N 0.8 instead of 14)."""
    edges = wave_edges("grism")
    wave, rng = 0.5 * (edges[1:] + edges[:-1]), np.random.default_rng(4)
    ok = lines.in_band("grism", wave)
    flux = 1 + rng.normal(0, 0.1, len(wave)) + 0.7 * np.exp(-0.5 * ((wave - wave[ok][12]) / 15) ** 2)
    flux[np.flatnonzero(ok)[0]] = 1.8

    def at_line(mode: str) -> float:
        monkeypatch.setattr(lines, "ENDS", mode)
        level = lines.continuum(np.where(ok, flux, 0), ok, np.zeros(len(wave), bool), lines.WINDOW["grism"])
        return float(level[np.flatnonzero(ok)[1]])

    assert abs(at_line("mirror") - 1) < 0.1 and at_line("nearest") > 1.2


def test_the_noisy_ends_do_not_lower_the_signal_to_noise() -> None:
    edges = wave_edges("prism")
    wave, n = 0.5 * (edges[1:] + edges[:-1]), len(edges) - 1
    err = np.where(wave < 8000, 100.0, 1.0)
    spec = Spectrum(0, 0, "prism", edges, np.full(n, 3.1), err, np.zeros(n), np.ones(n), np.zeros((n, 3)), [])
    core = (wave > 8000) & (wave < 17800)
    assert lines.in_band("prism", np.array([7800.0]))[0] and spec.snr == np.median((spec.flux / err)[core])


def test_the_fit_counts_one_percent_of_the_continuum_as_error_and_the_search_three() -> None:
    """Ivo, 2026-12-25: with 3% the line fits of bright sources had a chi2 per bin of 0.3 and the test for a broad line was ten times too weak."""
    from romanspec import broad
    wave = np.arange(10500.0, 18500.0, 10.8)
    flux, err = np.full(len(wave), 1e-17), np.full(len(wave), 1e-19)            # continuum S/N 100 per bin
    search = lines.flatten(wave, flux, err, "grism")[1]
    fit = lines.flatten(wave, flux, err, "grism", lines.FIT_FLOOR)[1]
    assert np.nanmedian(search) == pytest.approx(np.hypot(1e-19, 0.03e-17), rel=1e-6) and np.nanmedian(fit) == pytest.approx(np.hypot(1e-19, 0.01e-17), rel=1e-6)
    assert broad.FIT_FLOOR == 0.01 and lines.FLOOR == 0.03
    # a bright source with a broad line: the filtered flux does not depend on the term, only the error does
    bright = flux + 3e-18 * np.exp(-0.5 * ((wave - 14000) / 250) ** 2) + np.random.default_rng(3).normal(0, 1e-19, len(wave))
    a3, e3, _ = lines.flatten(wave, bright, err, "grism")
    a1, e1, _ = lines.flatten(wave, bright, err, "grism", lines.FIT_FLOOR)
    np.testing.assert_array_equal(a1, a3)
    assert np.nanmedian(e1 / e3) < 0.5 and np.nanmax(a1) > 2e-18
