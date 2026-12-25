"""Redshift fit on synthetic grism spectra."""
from pathlib import Path

import numpy as np

from romanspec import lines, redshift
from romanspec.extract import BAND, in_band, wave_edges


def _spectrum(z: float, lines: dict[float, float], seed: int = 0) -> tuple[np.ndarray, ...]:
    e = wave_edges("grism")
    w, d = 0.5 * (e[1:] + e[:-1]), np.diff(e)
    f = 1.0 + 0.3 * np.sin(w / 2500)
    for w0, a in lines.items():
        f = f + a * np.exp(-0.5 * ((w - w0 * (1 + z)) / 16) ** 2)
    return w, d, f + np.random.default_rng(seed).normal(0, 0.2, len(w)), np.full(len(w), 0.2)


def test_two_line_redshift() -> None:
    w, d, f, e = _spectrum(1.924, {5008.24: 5.0, 4960.3: 1.7, 4862.7: 1.0})
    r = redshift.fit(w, d, f, e, in_band("grism", w))
    assert abs(r["z"] - 1.924) < 0.001
    assert redshift.quality(r) == 3


def test_pure_continuum_gives_no_redshift() -> None:
    n = [redshift.quality(redshift.fit(*_spectrum(1.0, {}, s), in_band("grism", _spectrum(1.0, {})[0]))) for s in range(6)]
    assert max(n) <= 1


def test_ripples_in_a_bright_continuum_are_not_lines() -> None:
    w, d, f, _ = _spectrum(1.0, {})
    f = 60 * (f - np.random.default_rng(0).normal(0, 0.2, len(w))) * (1 + 0.012 * np.sin(w / 60)) + np.random.default_rng(5).normal(0, 0.2, len(w))
    assert redshift.quality(redshift.fit(w, d, f, np.full(len(w), 0.2), in_band("grism", w))) <= 1


def test_shallow_stellar_features_are_not_a_redshift() -> None:
    e = wave_edges("prism")
    w, d = 0.5 * (e[1:] + e[:-1]), np.diff(e)
    f = 100 * (w / 1e4) ** -1.5
    for c, depth, s in ((8200, 0.05, 150), (11400, -0.05, 200), (16500, 0.04, 400)):
        f = f * (1 + depth * np.exp(-0.5 * ((w - c) / s) ** 2))
    f = f + np.random.default_rng(7).normal(0, 1, len(w))
    assert redshift.quality(redshift.fit(w, d, f, np.ones(len(w)), in_band("prism", w))) <= 1


def test_quasar_with_one_very_broad_line_gets_halpha() -> None:
    e = wave_edges("grism")
    w, d = 0.5 * (e[1:] + e[:-1]), np.diff(e)
    g = lambda c, kms: np.exp(-0.5 * ((w - c) / (c * kms / 2.998e5)) ** 2)  # noqa: E731
    for z, hb in ((0.98, 0.0), (1.45, 6.0)):
        f = 10 * (w / 1.4e4) ** -1 + 25 * g(6564.6 * (1 + z), 2000) + hb * g(4862.7 * (1 + z), 2000)
        f = f + (5 * g(5008.24 * (1 + z), 350) + 1.7 * g(4960.3 * (1 + z), 350) if hb else 0)
        f = f + np.random.default_rng(11).normal(0, 0.3, len(w))
        r = redshift.fit(w, d, f, np.full(len(w), 0.3), in_band("grism", w))
        assert abs(r["z"] - z) < 0.01, r


def test_photometry_names_a_single_line_and_does_not_overrule_two() -> None:
    use = in_band("grism", _spectrum(1.0, {})[0])
    one = redshift.fit(*_spectrum(1.2, {6564.6: 2.0}), use, z_phot=1.0)       # Halpha at 1.44 um; the same peak is [O III] at z = 1.88
    other = redshift.fit(*_spectrum(1.2, {6564.6: 2.0}), use, z_phot=1.9)
    assert one["z"] == other["z"] == redshift.fit(*_spectrum(1.2, {6564.6: 2.0}), use)["z"]   # the redshift from the lines alone stays
    assert abs(one["prior"]["z_prior"] - 1.2) < 0.005 and abs(other["prior"]["z_prior"] - 1.884) < 0.005
    assert other["prior"]["z_prior_p"] < 0.9 < one["prior"]["z_prior_p"]   # [O III] without its second line: less sure
    lines = {5008.24: 5.0, 4960.3: 1.7, 4862.7: 1.0}
    two = redshift.fit(*_spectrum(1.924, lines), use, z_phot=0.3)["prior"]
    assert abs(two["z_prior"] - 1.924) < 0.002 and not two["z_prior_differs"] and two["z_prior_p"] > 0.9


def test_without_photometry_there_is_no_second_redshift() -> None:
    assert "prior" not in redshift.fit(*_spectrum(1.924, {5008.24: 5.0, 4960.3: 1.7}), in_band("grism", _spectrum(1.0, {})[0]))


def test_the_strongest_line_is_not_called_sulfur_or_a_lone_hgamma() -> None:
    e = wave_edges("grism")
    w, d = 0.5 * (e[1:] + e[:-1]), np.diff(e)
    cols = lambda z: redshift._lines(w, d, z, 3.0, (150.0, 150.0))  # noqa: E731
    for z, line in ((1.0, "[SII]"), (2.3, "Hg")):
        names, a = cols(z)
        alone = a[names.index(line)]
        tied = redshift._limited(names, a)
        assert not any(np.allclose(t / t.max(), alone / alone.max(), atol=0.01) for t in tied)


def test_a_strong_line_at_the_red_end_of_the_grism_counts(monkeypatch) -> None:
    """pfac_3263002876 (PFAC grism v9), a quasar at z = 1.854: broad Halpha at 18,740 A was cut by the old end of the band and taken for continuum by
    the median that repeated the last bin; Hbeta and [O III] were called Halpha and [S II]. Found by the release manager on its page, 2026-12-25."""
    d = np.load(Path(__file__).parent / "data/pfac_3263002876_grism.npz")
    w, dw, f, e = (d[k].astype(float) for k in ("wave", "dwave", "flux", "err"))
    r = redshift.fit(w, dw, f, e, in_band("grism", w), z_phot=0.93)
    assert abs(r["z"] - 1.854) < 0.005 and abs(r["prior"]["z_prior"] - 1.854) < 0.005 and r["margin"] > 500
    monkeypatch.setitem(BAND, "grism", (10200, 18800))
    assert abs(redshift.fit(w, dw, f, e, in_band("grism", w))["z"] - 1.854) < 0.01   # the median alone would have been enough
    monkeypatch.setattr(lines, "ENDS", "nearest")
    assert abs(redshift.fit(w, dw, f, e, in_band("grism", w))["z"] - 1.12) < 0.01
