"""``romanspec catalog``: one table for a field from the public source catalogs of the archive (one per skycell, band and visit)."""
import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table

from romanspec import catalog, cli, config, sources

ARCSEC = 1 / 3600


def _archive(path: Path, band: str | None, rows: list[tuple]) -> Path:
    """A catalog as MAST has them: ``rows`` of (ra, dec, flux, error, radius, extended); the band in the metadata, or only in the name."""
    pa, pq = pytest.importorskip("pyarrow"), pytest.importorskip("pyarrow.parquet")
    ra, dec, flux, err, radius, extended = zip(*rows, strict=True)
    t = pa.table({"label": pa.array(range(1, len(rows) + 1), pa.int32()), "ra": pa.array(ra, pa.float64()), "dec": pa.array(dec, pa.float64()),
                  "kron_flux": pa.array(flux, pa.float32()), "kron_flux_err": pa.array(err, pa.float32()),
                  "fluxfrac_radius_50": pa.array(radius, pa.float32()), "is_extended": pa.array(extended, pa.bool_()),
                  "kron_abmag": pa.array([0.0] * len(rows), pa.float32())})
    if band:
        t = t.replace_schema_metadata({"roman.meta.instrument.optical_element": band.upper(), "roman.meta.model_type": "MosaicSourceCatalogModel"})
    pq.write_table(t, path)
    return path


@pytest.fixture
def files(tmp_path: Path) -> list[Path]:
    """Two overlapping skycells in F158, two visits in F106 and one skycell in F213; a galaxy, a star, a faint compact source, a source of F106 alone."""
    galaxy, star, faint = (10.0, 2.0), (10.001, 2.0), (10.002, 2.0)
    return [
        _archive(tmp_path / "r01061_p_v01_054m53x61y61_f158_cat.parquet", "f158", [(*galaxy, 1000.0, 20.0, 0.6, True), (*star, 5000.0, 10.0, 0.14, False)]),
        # the next skycell: the star again, 0.05 arcsec away and with more noise, and the faint source
        _archive(tmp_path / "r01061_p_v01_054m53x62y61_f158_cat.parquet", "f158", [(star[0], star[1] + 0.05 * ARCSEC, 4800.0, 30.0, 0.15, False),
                                                                                   (*faint, 60.0, 10.0, 0.12, False)]),
        _archive(tmp_path / "r01061_p_v01_054m53x61y61_f106_cat.parquet", "f106", [(galaxy[0], galaxy[1] + 0.1 * ARCSEC, 700.0, 30.0, 0.7, True),
                                                                                   (star[0], star[1] + 0.4 * ARCSEC, 9999.0, 10.0, 0.2, True)]),
        _archive(tmp_path / "r01061_p_v02_054m53x61y61_f106_cat.parquet", "f106", [(*galaxy, 720.0, 15.0, 0.7, True), (10.01, 2.0, 50.0, 5.0, 0.3, True)]),
        _archive(tmp_path / "r01061_p_v01_054m53x61y61_f213_cat.parquet", None, [(*star, 3000.0, 30.0, 0.17, False)]),   # the band only in its name
    ]


def test_sources_of_the_band_nearest_f158_once_with_the_other_bands_by_position(files: list[Path]) -> None:
    t = catalog.join(files)
    assert t["id"].tolist() == [1, 2, 3] and t.meta["REFBAND"] == "f158" and t.meta["NFILES"] == 5
    assert [c for c in t.colnames if c.startswith(("f_", "e_"))] == ["f_f106", "e_f106", "f_f158", "e_f158", "f_f213", "e_f213"]
    np.testing.assert_allclose(t["ra"], [10.0, 10.001, 10.002])
    assert t["f_f158"].tolist() == [1000.0, 5000.0, 60.0] and t["e_f158"].tolist() == [20.0, 10.0, 10.0]      # the star from the file with the higher S/N
    # F106: the galaxy from the visit with the higher S/N, the star's entry at 0.4 arcsec is another source, the source of F106 alone is left out
    assert t["f_f106"][0] == 720.0 and np.isnan(t["f_f106"][1:]).all() and t["f_f213"][1] == 3000.0 and np.isnan(t["f_f213"][[0, 2]]).all()
    np.testing.assert_allclose(t["flux_radius_arcsec"], [0.6, 0.14, 0.12])
    assert t["flag_star"].tolist() == [0, 1, 0] and not t["flag_sat"].any()      # the faint compact source has S/N 6: its flag says nothing
    assert catalog.join(files[::-1])["f_f158"].tolist() == t["f_f158"].tolist()   # whatever the order of the files


def test_two_close_sources_of_one_file_stay_two(tmp_path: Path) -> None:
    f = _archive(tmp_path / "a_f158_cat.parquet", "f158", [(10.0, 2.0, 100.0, 5.0, 0.3, True), (10.0, 2.0 + 0.2 * ARCSEC, 90.0, 5.0, 0.3, True)])
    assert len(catalog.join([f])) == 2


def test_the_table_is_a_catalog_of_a_field(files: list[Path], tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("ROMANSPEC_CONFIG", raising=False)
    monkeypatch.chdir(tmp_path)                                            # no configuration here: the command needs none
    assert cli.main(["catalog", *map(str, files), "--out", str(tmp_path / "catalog.fits")]) == 0
    assert Table.read(tmp_path / "catalog.fits")["f_f158"].unit == "nJy"
    (tmp_path / "romanspec.yaml").write_text("fields:\n  demo: {catalog: catalog.fits, area: [10.0, 2.0, 60]}\n")
    d = sources.load(config.load(tmp_path / "romanspec.yaml"), "demo")
    assert d["id"].tolist() == [1, 2, 3] and d["star"].tolist() == [False, True, False] and not d["sat"].any()
    assert d["pivot"].tolist() == [10600.0, 15770.0, 21250.0] and d["flux"][0, :2].tolist() == [720.0, 1000.0] and np.isnan(d["flux"][0, 2])
    np.testing.assert_allclose(d["mag"], 31.4 - 2.5 * np.log10([1000.0, 5000.0, 60.0]), rtol=1e-6)
    np.testing.assert_allclose(d["r50"], [0.6, 0.14, 0.12], rtol=1e-6)


def test_a_file_without_a_band_and_a_missing_pyarrow_are_named(files: list[Path], tmp_path: Path, monkeypatch) -> None:
    odd = files[0].rename(tmp_path / "sources.parquet")
    pq = pytest.importorskip("pyarrow.parquet")
    pq.write_table(pq.read_table(odd).replace_schema_metadata({}), odd)
    with pytest.raises(ValueError, match="no Roman band"):
        catalog.join([odd])
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", None)
    with pytest.raises(SystemExit, match=r"roman-spec\[archive\]"):
        catalog.join(files[1:])
