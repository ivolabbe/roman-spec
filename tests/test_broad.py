"""Broad-line recipe on synthetic grism spectra."""
from pathlib import Path

import numpy as np
import pytest

from romanspec import broad
from romanspec.extract import wave_edges

E = wave_edges("grism")
W, D = 0.5 * (E[1:] + E[:-1]), np.diff(E)


def _spectrum(parts: list, z: float, noise: float, seed: int, kind: int = 0) -> tuple[np.ndarray, np.ndarray]:
    f = 1.0 + 0 * W
    for group, total, kms in parts:
        f = f + total * broad.shape(W, group, z, kms, broad.setup_for("grism", kind, W, D * 1.0))
    return (f + np.random.default_rng(seed).normal(0, noise, len(W))) * 1e-18, np.full(len(W), noise * 1e-18)


@pytest.mark.parametrize(("name", "parts", "flag"), [
    ("narrow", [(broad.HA, 600, 300), (broad.NII, 200, 300), (broad.OIII, 500, 300), (broad.HB, 200, 300)], 0),
    ("single", [(broad.HA, 1500, 3000), (broad.OIII, 400, 350), (broad.HB, 500, 3000)], 1),
    ("second", [(broad.HA, 500, 300), (broad.HA, 1500, 3500), (broad.OIII, 600, 300), (broad.HB, 170, 300)], 2)])
def test_each_regime_is_recognized(name: str, parts: list, flag: int) -> None:
    f, e = _spectrum(parts, 1.4, 0.3, 1)
    r, fits = broad.measure(W, D, f, e, 1.4, 0, "grism")
    assert r["ha_broad"] == flag, (name, r)
    total = sum(p[1] for p in parts if p[0] is broad.HA)
    assert abs(r["f_ha"] / total - 1) < 0.2
    if flag:
        assert abs(r["fwhm_ha_broad"] / (3000 if flag == 1 else 3500) - 1) < 0.15
    assert {x.model for x in fits if x.line == "ha"} == set(broad.MODELS)


def test_size_of_a_galaxy_is_not_a_broad_line() -> None:
    for s in range(6):
        f, e = _spectrum([(broad.HA, 900, 250), (broad.NII, 350, 250), (broad.OIII, 500, 250), (broad.HB, 300, 250)], 1.3, 0.3, 20 + s, kind=5)
        assert broad.measure(W, D, f, e, 1.3, 5, "grism")[0]["broad"] == 0


def test_without_oiii_the_limit_is_1000_km_s() -> None:
    f, e = _spectrum([(broad.HA, 1500, 2500)], 0.7, 0.3, 3)
    assert broad.measure(W, D, f, e, 0.7, 0, "grism")[0]["ha_broad"] == 1
    f, e = _spectrum([(broad.HA, 900, 450)], 0.7, 0.3, 4)
    assert broad.measure(W, D, f, e, 0.7, 0, "grism")[0]["ha_broad"] == 0


def test_tiny_redshift_offsets_do_not_break_the_fit() -> None:
    """The start at zero offset once gave a NaN Jacobian."""
    for s in range(12):
        f, e = _spectrum([(broad.OIII, 40 + 5 * s, 200), (broad.HB, 15, 200)], 1.8664, 0.3, 40 + s, kind=s % 4)
        r, fits = broad.measure(W, D, f, e, 1.8664, s % 4, "grism")
        assert np.isfinite(r["f_oiii"])
        assert all(np.isfinite(x.bic) for x in fits)


def test_unresolved_widths_do_not_break_the_fit() -> None:
    """A width that runs to zero once gave a NaN Jacobian (PFAC 3768004054)."""
    for s in range(10):
        f, e = _spectrum([(broad.OIII, 60, 1), (broad.HB, 10, 1)], 1.8615, 0.25, 70 + s)
        g = f * 0.8
        for y in (f, g):
            assert all(np.isfinite(x.bic) for x in broad.measure(W, D * 1.0, y, e, 1.8615, 0, "grism")[1])


def test_widths_at_a_limit_are_flagged_and_never_broad() -> None:
    """A continuum bump is no broad line, and an unresolved [O III] does not lower the threshold to zero."""
    rng = np.random.default_rng(5)
    e = np.full(len(W), 0.25e-18)
    bump = 6e-18 * np.exp(-0.5 * ((W - 6564.6 * 2.2) / 420) ** 2) + rng.normal(0, 1, len(W)) * e
    m, fits = broad.measure(W, D * 1.0, bump, e, 1.2, 0, "grism")
    assert m["broad"] == 0 or m["bl_fwhm_broad"] < 0.97 * broad.BROAD_MAX
    single = broad.Fit("ha", "single", 0, 0, 90, {"fwhm_narrow": 600.0, "f_total": 100.0}, {"fwhm_narrow": 50.0, "f_total": 5.0})
    assert not broad.is_broad(single, 1e-7)
    assert broad.is_broad(single, 200.0)
    single.params["fwhm_narrow"] = 9999.9
    assert not broad.is_broad(single, None)


def test_shown_columns_have_units_and_agree_with_the_line() -> None:
    f, e = _spectrum([(broad.OIII, 300, 300), (broad.HB, 60, 300), (broad.HA, 200, 300), (broad.HA, 500, 3500)], 1.2, 0.25, 3)
    m, _ = broad.measure(W, D * 1.0, f, e, 1.2, 0, "grism")
    assert m["broad"] == 2 and m["bl_line"] == "ha"
    assert m["bl_fwhm_broad"] == m["fwhm_ha_broad"] and m["bl_dbic"] > 10
    assert broad.describe("bl_fwhm_broad")[0] == "km / s" and broad.describe("e_ha")[0].startswith("1e-18")


def test_new_figure_leaves_a_linked_delivery_alone(tmp_path: Path) -> None:
    import os

    import matplotlib.pyplot as plt

    from romanspec import plot
    (tmp_path / "a.png").write_bytes(b"frozen")
    os.link(tmp_path / "a.png", tmp_path / "delivered.png")
    plot._save(plt.figure(), tmp_path / "a.png", 50)
    assert (tmp_path / "delivered.png").read_bytes() == b"frozen"
    assert (tmp_path / "a.png").stat().st_size > 100


def test_equivalent_width_from_both_continua() -> None:
    """A line of 200 A (rest) on a flat continuum, with its flux inside the bands: both estimates return 200 A."""
    from romanspec import sources
    z, level = 1.2, 3e-18
    total = 200 * level * (1 + z)
    f, e = _spectrum([(broad.HA, total * 1e18, 300)], z, 0.2, 9)
    f = f - 1e-18 + level
    pivot = np.array([sources.PIVOT[b] for b in ("f106", "f129", "f158", "f213")], float)
    clean = level * pivot**2 / (1e-32 * 2.99792458e18)
    t = sources._bands()
    line = np.array([total * np.interp(6564.61 * (1 + z), t["wave"], t[b] * t["wave"]) / np.trapezoid(t[b] * t["wave"], t["wave"]) * p**2
                     / (1e-32 * 2.99792458e18) for b, p in zip(("f106", "f129", "f158", "f213"), pivot, strict=True)])
    assert (line > 0.1 * clean).any()
    m, _ = broad.measure(W, D * 1.0, f, e, z, 0, "grism", (pivot, clean + line))
    assert abs(m["ew_ha"] / 200 - 1) < 0.1
    assert abs(m["ew_ha_spec"] / 200 - 1) < 0.1


def test_narrow_width_is_tied_to_oiii_when_that_is_measured() -> None:
    """A core wider than [O III] favors the free model; the recipe keeps the tie. Without [O III] the free model is allowed."""
    parts = [(broad.HA, 900, 480), (broad.HA, 1500, 4500)]
    f, e = _spectrum([*parts, (broad.OIII, 900, 60)], 1.4, 0.2, 2)
    m, fits = broad.measure(W, D * 1.0, f, e, 1.4, 0, "grism")
    ha = {x.model: x for x in fits if x.line == "ha"}
    assert ha["free"].bic < ha["fixed"].bic
    assert m["ha_model"] == "fixed" and m["ha_broad"] == 2
    f, e = _spectrum(parts, 0.7, 0.2, 2)
    assert broad.measure(W, D * 1.0, f, e, 0.7, 0, "grism")[0]["ha_model"] == "free"


def test_line_at_the_edge_of_the_data_does_not_break_the_fit() -> None:
    """At z = 1.862 [S II] lies beyond the last bin; its template underflowed to a tiny norm (PFAC 3768004054)."""
    for s in range(8):
        f, e = _spectrum([(broad.OIII, 60, 100)], 1.8614572, 0.2, 90 + s)
        m, fits = broad.measure(W[W < 18800], D[W < 18800] * 1.0, f[W < 18800], e[W < 18800], 1.8614572, 0, "grism")
        assert all(np.isfinite(x.bic) and np.isfinite(x.curves["total"]).all() for x in fits)


def test_stars_by_color_are_found_by_position_in_the_newest_table(tmp_path: Path) -> None:
    """The site removed the table of one fixed version and eight deliveries went without the flag; ids belong to one release only."""
    from types import SimpleNamespace

    from astropy.table import Table

    from romanspec import cli
    cfg = SimpleNamespace(stars=str(tmp_path / "{field}/stars_v*/catalog.ecsv"), work=tmp_path, release="", catalogs={"a3128": ""})
    names = np.array(["a3128_5", "a3128_77", "a3128_-5", "5"])   # the last is of a list of targets, without a field
    ra, dec = np.array([10.0, 10.1, 10.2, 10.0]), np.full(4, -50.0)   # source 5 is star 77 of the older release
    with pytest.raises(FileNotFoundError):
        cli.star_like(cfg, names, ra, dec)
    for version, flags in (("stars_v9", [0, 1]), ("stars_v10", [1, 0])):
        (tmp_path / "a3128" / version).mkdir(parents=True)
        Table({"id": [77, 6], "flag_phoenix": flags}, meta={"h5": "/x/a3128_roman_v3.3.3/catalog/eazy_all/a.h5"}).write(tmp_path / "a3128" / version / "catalog.ecsv")
    (tmp_path / "sources").mkdir()
    np.savez(tmp_path / "sources/a3128_roman_v3.3.3.npz", id=np.array([77, 6]), ra=np.array([10.0, 10.1]), dec=np.array([-50.0, -50.0]))
    assert cli.star_like(cfg, names, ra, dec).tolist() == [True, False, False, False]


def test_shared_engine_is_the_one_in_odyssey(checkout: Path) -> None:
    """odyssey holds the original; both are edited together or not at all."""
    import importlib.util
    here = Path(broad.__file__).with_name("linefit.py")
    spec = importlib.util.find_spec("odyssey")
    roots = [Path(p) for p in (spec.submodule_search_locations if spec else [])] + [
        Path.home() / "Astro/PROJECTS/ODYSSEY/odyssey/src/odyssey"]
    found = [r / "spectra/linefit.py" for r in roots if (r / "spectra/linefit.py").exists()]
    if not found:
        pytest.skip("odyssey is not on this machine")
    assert found[0].read_text() == here.read_text()


def test_prism_needs_a_line_wider_than_its_resolution() -> None:
    e = wave_edges("prism")
    w, d = 0.5 * (e[1:] + e[:-1]), np.diff(e)
    conf = broad.setup_for("prism", 0, w, d)
    lsf = conf.kms(14400)
    assert 3500 < lsf < 5000
    for kms, flag in ((300, 0), (7000, 1)):
        f = 1 + 2000 * broad.shape(w, broad.HA, 1.2, kms, conf) + np.random.default_rng(1).normal(0, 0.2, len(w))
        assert broad.measure(w, d, f * 1e-18, np.full(len(w), 0.2e-18), 1.2, 0, "prism")[0]["broad"] == flag


def test_prism_reports_the_blend_of_halpha_and_nii() -> None:
    """At R = 90 the two are one line: S/N 94 once gave f_ha = 585 +- 383."""
    e = wave_edges("prism")
    w, d = 0.5 * (e[1:] + e[:-1]), np.diff(e)
    conf = broad.setup_for("prism", 0, w, d)
    f = 1 + sum(v * broad.shape(w, g, 1.2, 300, conf) for g, v in ((broad.HA, 600), (broad.NII, 200))) + np.random.default_rng(2).normal(0, 0.1, len(w))
    m, _ = broad.measure(w, d, f * 1e-18, np.full(len(w), 0.1e-18), 1.2, 0, "prism")
    assert m["ha_blend"] == 1
    assert abs(m["f_ha_nii"] / (600 + 200 * (1 + 1 / 3.05)) - 1) < 0.1
    assert m["f_ha_nii"] > 15 * m["e_ha_nii"] and m["bl_f_total"] == m["f_ha_nii"]
    assert broad.measure(W, D * 1.0, *_spectrum([(broad.HA, 600, 300)], 1.2, 0.2, 1), 1.2, 0, "grism")[0]["ha_blend"] == 0


def test_focus_tells_a_trace_from_glow() -> None:
    x, y = np.arange(200), np.arange(25)[:, None]
    line = np.exp(-0.5 * ((x - 100) / 8) ** 2)
    noise = np.random.default_rng(4).normal(0, 0.02, (25, 200))
    where = np.ones(200, bool)
    assert broad.focus(np.exp(-0.5 * ((y - 12) / 1.2) ** 2) * line + 0.3 + noise, line, where) > 0.7
    assert broad.focus(np.ones((25, 1)) * line + noise, line, where) < 0.4


@pytest.mark.parametrize("ratio", [0.0, 0.5])
def test_helium_and_paschen_gamma_are_told_apart(ratio: float) -> None:
    from romanspec import linefit
    setup = linefit.Setup(lsf=lambda w: 26.0)
    z, wave = 0.4, np.arange(10000.0, 19500.0, 10.8)
    line = lambda name, f: f * linefit.shape(wave, linefit.OTHER[name], z, 300.0, setup)  # noqa: E731
    err = np.full(len(wave), 0.05)
    flux = 1 + line("hei", 100) + line("pag", 100 * ratio) + line("pab", 80) + np.random.default_rng(2).normal(0, 0.05, len(wave))
    out, _ = linefit.measure(wave, np.gradient(wave), flux * 1e-18, err * 1e-18, z, setup)
    assert abs(out["f_hei"] - 100) < 5 * out["e_hei"] and abs(out["f_pag"] - 100 * ratio) < 5 * out["e_pag"] and abs(out["f_pab"] - 80) < 5 * out["e_pab"]
    assert "f_paa" not in out and "f_mgii" not in out
