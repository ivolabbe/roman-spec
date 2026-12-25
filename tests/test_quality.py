"""Numbers behind the quality plots: right redshifts, completeness, purity."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.table import Table

from romanspec import extract, lines, quality

FINDER = Path(__file__).parents[1] / "tools/line_finder.py"   # a script of the authors' checkout
if FINDER.exists():
    spec = importlib.util.spec_from_file_location("line_finder", FINDER)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
needs_finder = pytest.mark.skipif(not FINDER.exists(), reason="needs tools/line_finder.py")


def delivery(z: list[float], known: list[float], **more: list) -> Table:
    n = len(z)
    return Table({"ra": np.linspace(10, 10.1, n), "dec": np.zeros(n), "z": z, "z_spec": known, "n_credible": np.ones(n, int), "size": np.full(n, 0.2)} | more)


def test_right_means_closer_in_the_grism_than_in_the_prism() -> None:
    # 0.0097: [O III] 4960 taken for 5008
    t = delivery([1.0, 1 + 2 * 0.0097], [1.0, 1.0])
    for element, right in (("grism", [True, False]), ("prism", [True, True])):
        dz, k = quality.redshift_errors(t, element, quality.truths(t)[quality.CATALOG])
        assert k.all() and (abs(dz) < quality.RIGHT[element]).tolist() == right


def test_only_sources_with_a_strong_line_in_the_band_count() -> None:
    known = [0.3, 0.8, 2.0, 3.2]   # grism: Halpha at 0.85 um; Halpha; [O III]; [O III] at 2.1 um
    t = delivery(known, known)
    assert quality.redshift_errors(t, "grism", quality.truths(t)[quality.CATALOG])[1].tolist() == [False, True, True, False]
    assert quality.redshift_errors(t, "prism", quality.truths(t)[quality.CATALOG])[1].tolist() == [True, True, True, False]


def test_known_redshifts_are_split_by_origin() -> None:
    t = delivery([1.0, 1.0, 1.0], [1.0, 1.1, np.nan])
    dja = Table({"ra": [t["ra"][1], t["ra"][2], t["ra"][0]], "dec": [0.1 / 3600, 0.0, 0.0], "grade": [3, 3, 2], "z_best": [1.2, 1.3, 9.0]})
    got = quality.truths(t, dja)
    assert np.allclose(got[quality.NIRSPEC], [np.nan, 1.2, 1.3], equal_nan=True) and np.allclose(got[quality.CATALOG], [1.0, np.nan, np.nan], equal_nan=True)
    assert list(quality.truths(t)) == [quality.CATALOG]


def test_real_share_of_lines_with_known_redshifts() -> None:
    rng = np.random.default_rng(8)
    z = rng.uniform(0.7, 1.8, 3000)
    wave = np.where(np.arange(3000) < 2100, rng.choice([6564.6, 6725.0], 3000) * (1 + z) * (1 + rng.normal(0, 0.001, 3000)), rng.uniform(10200, 18800, 3000))
    share, error = quality.real_share(wave, z, "grism")
    assert share == pytest.approx(0.7, abs=0.04) and 0 < error < 0.02


def test_delivery_plot_names_its_limits_and_counts_the_origins_apart(tmp_path: Path) -> None:
    n, rng = 120, np.random.default_rng(3)
    z = rng.uniform(0.7, 1.7, n)
    t = delivery(list(z), list(np.where(np.arange(n) < 40, z + 0.5, z)), flux_ratio=np.ones(n), mag=np.full(n, 21.0), star=np.zeros(n, bool), contam=np.zeros(n),
                 snr=np.full(n, 9.0), z_phot=z, line_wave=6564.6 * (1 + z), line_snr=np.full(n, 20.0), tier=["A"] * n)
    dja = Table({"ra": t["ra"][40:80], "dec": t["dec"][40:80], "grade": np.full(40, 3), "z_best": z[40:80]})
    d = tmp_path / "deliver/x_grism_v1"
    d.mkdir(parents=True)
    t.write(d / "summary.fits")
    (d / "SUMMARY.json").write_text(json.dumps({"limits": {"faintest_source_AB": 24.5}, "limits_text": {"faintest_source_AB": "faintest source searched (AB mag)"}}))
    got = json.loads(quality.delivery(SimpleNamespace(plots=""), d, dja).with_suffix(".json").read_text())
    assert "Limits of the search: faintest source searched (AB mag) 24.5." in got["text"]
    # the 40 wrong ones are all in the catalog, whose other 40 are right
    assert "NIRSpec, DJA grade 3: 100% of 40 automatic redshifts right" in got["sample"] and "release catalog: 50% of 80 automatic redshifts right" in got["sample"]
    assert "of 40 strongest lines real" in got["sample"]


def test_flux_where_half_of_the_lines_are_found() -> None:
    rng = np.random.default_rng(1)
    flux = 10 ** rng.uniform(-17, -15, 20000)
    share = 0.9 / (1 + (flux / 6e-17) ** -3)
    found = rng.uniform(size=len(flux)) < share
    assert quality.reached(flux, found, 0.5) == pytest.approx(6e-17 * (0.5 / 0.4) ** (1 / 3), rel=0.06)
    assert np.isnan(quality.reached(flux, found, 0.95))   # never that many


def population(n: int, noise: int, seed: int = 0) -> tuple[Table, Table]:
    """Peaks with ``n`` true lines above S/N 5 (counts as S/N^-1.5) and ``noise`` false ones around S/N 5 to 8, and added lines all found from S/N 7 on."""
    rng = np.random.default_rng(seed)
    real, false = 5 * rng.uniform(size=n) ** (-1 / 1.5), [5 + rng.exponential(0.7, noise) for _ in range(2)]
    snr = np.concatenate((real, *false))
    how = ["real"] * (n + noise) + ["flipped"] * noise
    peaks = Table({"name": [f"x_{i}" for i in range(len(snr))], "how": how, "snr": snr, "failed": [""] * len(snr), "tier": np.where(snr > 8, "A", "")})
    true = 10 ** rng.uniform(0.3, 2, 6000)
    added = Table({"name": [f"x_{i}" for i in range(6000)], "velocity": rng.choice([150.0, 1000, 3000], 6000), "star": np.zeros(6000, bool), "flux": true * 1e-17, "true_snr": true, "snr": true, "before": np.zeros(6000), "kind": rng.choice([0, 7], 6000), "exptime": rng.uniform(100, 5000, 6000),
                   "rolls": np.full(6000, 2), "failed": np.where(true > 7, "", "focus"), "tier": np.where(true > 8, "A", "")})
    return peaks, added


@needs_finder
def test_purity_and_completeness_follow_the_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(lines.SNR_TWO, "grism", 8.0)
    peaks, added = population(5000, 2000)
    c = quality.tradeoff(peaks, added, 2, np.array([5.0, 8.0, 12.0]))
    assert quality.slope(np.asarray(peaks["snr"])[:5000]) == pytest.approx(1.5, abs=0.15)
    assert c["purity"][0] == pytest.approx(5 / 7, abs=0.03) and c["purity"][2] > 0.99
    # share above S/N s of counts that fall as S/N^-1.5 from 5 on; below 7 the added lines fail a test
    assert np.allclose(c["complete"], [(7 / 5) ** -1.5, (8 / 5) ** -1.5, (12 / 5) ** -1.5], atol=0.04)
    lost = quality.losses(added, "grism", 0.8)
    assert lost["focus, alone"] == pytest.approx(lost["focus"]) and lost["S/N too low"] > 0 and lost["lost"] == pytest.approx(lost["focus"] + lost["S/N too low"])


def test_support_from_the_photo_z_or_a_second_line() -> None:
    ha, o3 = 6564.6 * 2, 5008.2 * 2   # z = 1
    none = np.array([])
    assert quality.supported(ha, 1.04, none) and quality.supported(o3, 1.04, none) and not quality.supported(ha, 1.2, none) and not quality.supported(ha, np.nan, none)
    assert quality.supported(ha, 1.2, np.array([o3 * 1.005])) and not quality.supported(ha, 1.2, np.array([o3 * 1.02]))
    sources = Table({"name": ["a", "b", "c", "star"], "star": [False, False, False, True], "z_phot": [1.0, 3.0, 3.0, 1.0]})
    peaks = Table({"name": ["a", "b", "b", "c", "c", "star", "a"], "how": ["real", "real", "flipped", "flipped", "real", "real", "stack"], "failed": [""] * 7,
                   "snr": [6.5, 6.5, 6.5, 6.5, 20.0, 6.5, 6.5], "wave": [ha, ha, ha, ha, o3, ha, ha]})
    got = quality.support(sources, peaks, 6, 7)   # the flipped line of c lies where a partner of its true line would
    assert (got["real"], got["real_supported"], got["flipped"], got["flipped_supported"]) == (2, 1, 2, 1)


@needs_finder
def test_finder_figure_and_its_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(lines.SNR_TWO, "grism", 8.0)
    peaks, added = population(3000, 500)
    sources = Table({"name": [*peaks["name"], "blank_1", "blank_2"], "star": np.zeros(len(peaks) + 2, bool), "z_phot": np.ones(len(peaks) + 2)})
    for v in ("v1", "v2"):
        out = quality.finder(None, f"x_grism_{v}", sources, peaks, added, folder=str(tmp_path))
    got = {f.stem[-2:]: json.loads(f.read_text()) for f in tmp_path.glob("*.json")}
    assert out.stat().st_size > 10_000 and got["v1"]["current"] is False and "empty positions with a trusted line: 0 of 2" in got["v2"]["sample"]
    assert set(got["v2"]) == {"title", "group", "date", "reduction", "text", "sample"}
    t = quality.limits(added, "grism")
    assert len(t) == 3 * 6 and np.allclose(t["flux_50"], 8, atol=0.8)   # the limit in use counts, not the one of the tables


@needs_finder
def test_added_line_holds_its_flux() -> None:
    edges = extract.wave_edges("prism")
    p = tool.profile(edges[:-1], np.diff(edges), 13000.0, tool.line_fwhm("prism", 13000.0, 1000.0, 5, 70.0))
    assert (p * np.diff(edges)).sum() == pytest.approx(1, abs=1e-6)


@needs_finder
def test_a_flipped_spectrum_has_its_noise_upside_down_and_no_hole_at_a_line() -> None:
    edges = extract.wave_edges("grism")
    wave, n = 0.5 * (edges[1:] + edges[:-1]), len(edges) - 1
    rng = np.random.default_rng(2)
    noise, x = rng.normal(0, 1, n), (wave - 14000) / 11
    flux = 20 + 60 * np.exp(-0.5 * x**2) + noise
    image = np.tile(noise[:, None], (1, 2 * extract.HALF2D + 1))
    one = extract.Single("a", wave, np.full(n, 10.8), flux, np.ones(n), np.zeros(n), image, np.ones_like(image), 0, 20.0)
    s = extract.Spectrum(0, 0, "grism", edges, flux, np.ones(n), np.zeros(n), np.ones(n), image, [one], rolls=[(flux, np.ones(n))])
    line = [p for p in lines.find(s) if abs(p.wave - 14000) < 30]
    assert line
    free = tool.outside(wave, s, line)
    got = tool.flipped(one, lines.WINDOW["grism"], free)
    assert np.isnan(got.flux[~free]).all() and not free[np.argmin(abs(wave - 14000))] and (got.ivar[~free] == 0).all()
    assert np.corrcoef(got.flux[free] - 20, noise[free])[0, 1] < -0.85 and np.corrcoef(got.image[free, 5], noise[free])[0, 1] < -0.85
    assert abs(np.nanmedian(got.flux) - 20) < 0.2


@needs_finder
def test_white_noise_has_as_many_peaks_when_flipped(monkeypatch: pytest.MonkeyPatch) -> None:
    # one exposure is the worst case: 2.1 times as many peaks (258 against 121 in 4,000 spectra), 6.8 times without the smoothing of the median; the limit of 4
    # tells the two apart in 1,000 spectra (2026-12-25; it was 3 while half of the peaks in the original spectra were false ones at the ends of the band)
    monkeypatch.setattr(lines, "SNR_MIN", 3.5)
    edges, rng, count = extract.wave_edges("prism"), np.random.default_rng(5), {"real": 0, "flipped": 0}
    wave, width, n = 0.5 * (edges[1:] + edges[:-1]), np.diff(edges), len(edges) - 1
    for _ in range(1000):
        flux = 5 + rng.normal(0, 1, n)
        image = np.zeros((n, 2 * extract.HALF2D + 1))
        one = extract.Single("a", wave, width, flux, np.ones(n), np.zeros(n), image, np.ones_like(image), 0, 5.0, pa=0.0)
        for how, s in (("real", one), ("flipped", tool.flipped(one, lines.WINDOW["prism"], np.ones(n, bool)))):
            count[how] += len(lines.find(extract.combine([s], "prism", 0, 0)))
    assert count["real"] > 10 and count["flipped"] < 4 * count["real"]


@needs_finder
def test_empty_positions_keep_their_distance() -> None:
    rng = np.random.default_rng(4)
    s = {"ra": 50 + rng.uniform(-0.02, 0.02, 400), "dec": rng.uniform(-0.02, 0.02, 400), "mag": np.r_[np.full(300, 22.0), np.full(99, 26.0), np.nan]}
    p = tool.empty_positions(s, [50.0, 0.0, 60.0], 50)
    d = np.hypot(p[:, 0, None] - s["ra"][:300], p[:, 1, None] - s["dec"][:300]).min(axis=1) * 3600
    assert len(p) == 50 and (d > 1.5).all() and (d < 15).all()
