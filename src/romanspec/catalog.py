"""A source catalog from the public source catalogs of the archive: ``romanspec catalog FILES --out catalog.fits``.

MAST holds one source catalog per skycell, filter and visit (``*_cat.parquet``, made by romancal from the L3 mosaics; fluxes in nJy,
sizes in arcsec). This module joins them into the one table per field that ``romanspec`` reads (:func:`romanspec.sources.build_cache`):
``id``, ``ra``, ``dec``, ``f_<band>`` and ``e_<band>`` (nJy), ``flux_radius_arcsec``, ``flag_star``, ``flag_sat``.

The sources are those of the band nearest F158 among the files given. A source that several of its files hold (skycells overlap, and
a field has several visits) is kept once, from the file where its signal to noise is highest. The other bands are matched by position.

Limits, to know before a science run with it:

- The fluxes are the Kron fluxes of each band, measured in apertures of its own. Colors are less exact than from matched apertures, so
  the model of the neighbors' light is too; a catalog with matched photometry gives cleaner spectra.
- A star is a source that romancal calls not extended, with a signal to noise of 20 or more: below that its flag is noise (4% of the
  sources at S/N 50 are not extended, 62% at S/N 5; Abell 3128, F213).
- There is no saturation flag. Saturated stars are in these catalogs as extended sources with a wrong flux: ``romanspec`` replaces them
  by Gaia stars where the field has 30 or more unsaturated stars to tie the Gaia magnitudes to (:func:`romanspec.sources.add_gaia`).
- No redshifts: ``z_phot`` and ``z_spec`` of the spectra are empty, and line redshifts are found without a photometric one.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
from astropy.table import Table
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .sources import PIVOT

log = logging.getLogger(__name__)
#: Largest distance (arcsec) between two entries of the same source: in two files of a band, and in two bands.
MATCH = 0.25
#: Signal to noise from which the flag ``is_extended`` of the archive tells stars from galaxies.
STAR_SNR = 20.0
COLUMNS = ("ra", "dec", "kron_flux", "kron_flux_err", "fluxfrac_radius_50", "is_extended")


def _parquet():  # noqa: ANN202
    try:
        import pyarrow.parquet as pq
    except ImportError as e:
        raise SystemExit("romanspec catalog reads parquet files with pyarrow, which is not installed: pip install 'roman-spec[archive]'") from e
    return pq


def read(path: str | Path) -> tuple[str, dict[str, np.ndarray]]:
    """Band (``f158``) and the columns :data:`COLUMNS` of one catalog of the archive."""
    t = _parquet().read_table(str(path), columns=list(COLUMNS))
    meta = {k.decode(): v.decode() for k, v in (t.schema.metadata or {}).items()}
    name = re.search(r"_(f\d{3})_cat", Path(path).name)
    band = (meta.get("roman.meta.instrument.optical_element") or (name.group(1) if name else "")).lower()
    if band not in PIVOT:
        raise ValueError(f"{path}: no Roman band in its metadata or its name (found {band!r})")
    d = {c: t[c].to_numpy(zero_copy_only=False) for c in COLUMNS}
    return band, {c: np.asarray(v, bool if c == "is_extended" else float) for c, v in d.items()}


def _plane(ra: np.ndarray, dec: np.ndarray, ra0: float, dec0: float) -> np.ndarray:
    """Positions in arcsec on a plane around ``ra0``, ``dec0`` (degrees): good for separations of arcseconds."""
    return np.column_stack((((ra - ra0 + 180) % 360 - 180) * np.cos(np.deg2rad(dec0)), dec - dec0)) * 3600


def once(d: dict[str, np.ndarray], file: np.ndarray, radius: float = MATCH) -> dict[str, np.ndarray]:
    """The entries of one band with every source once: of those within ``radius`` (arcsec) in different files, the one with the highest S/N."""
    n = len(d["ra"])
    if n < 2:
        return d
    pairs = cKDTree(_plane(d["ra"], d["dec"], float(d["ra"][0]), float(np.median(d["dec"])))).query_pairs(radius, output_type="ndarray")
    pairs = pairs[file[pairs[:, 0]] != file[pairs[:, 1]]]   # two entries of one file are two sources
    group = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)), directed=False)[1]
    with np.errstate(invalid="ignore", divide="ignore"):
        snr = np.nan_to_num(d["kron_flux"] / d["kron_flux_err"], nan=-np.inf, posinf=-np.inf)
    order = np.lexsort((-snr, group))
    best = order[np.r_[True, np.diff(group[order]) > 0]]
    keep = np.sort(best)
    return {k: v[keep] for k, v in d.items()}


def join(files: list[str | Path], radius: float = MATCH) -> Table:
    """One table from catalogs of the archive (any number of skycells, bands and visits), with the columns that ``romanspec`` reads."""
    bands: dict[str, list[tuple[int, dict[str, np.ndarray]]]] = {}
    for i, f in enumerate(sorted(str(f) for f in files)):   # by name: the result does not depend on the order of the arguments
        band, d = read(f)
        bands.setdefault(band, []).append((i, d))
    if not bands:
        raise SystemExit("no catalogs given")
    merged = {}
    for band, parts in bands.items():
        d = {c: np.concatenate([p[c] for _, p in parts]) for c in COLUMNS}
        merged[band] = once(d, np.concatenate([np.full(len(p["ra"]), i) for i, p in parts]), radius)
        log.info("%s: %d files, %d sources", band, len(parts), len(merged[band]["ra"]))
    first = min(merged, key=lambda b: abs(PIVOT[b] - PIVOT["f158"]))
    ref = merged[first]
    if not len(ref["ra"]):
        raise SystemExit(f"the {first} catalogs hold no sources")
    with np.errstate(invalid="ignore", divide="ignore"):
        snr = ref["kron_flux"] / ref["kron_flux_err"]
    t = Table({"id": np.arange(1, len(ref["ra"]) + 1, dtype=np.int64), "ra": ref["ra"], "dec": ref["dec"]})
    ra0, dec0 = float(ref["ra"][0]), float(np.median(ref["dec"]))
    tree = cKDTree(_plane(ref["ra"], ref["dec"], ra0, dec0))
    for band in sorted(merged, key=PIVOT.get):
        flux, err = np.full(len(t), np.nan, np.float32), np.full(len(t), np.nan, np.float32)
        d = merged[band]
        if band == first:
            flux[:], err[:] = d["kron_flux"], d["kron_flux_err"]
        elif len(d["ra"]):
            sep, near = tree.query(_plane(d["ra"], d["dec"], ra0, dec0), distance_upper_bound=radius)
            k = np.flatnonzero(np.isfinite(sep))
            k = k[np.argsort(-sep[k])]   # two entries of a band on one source: the nearer one, which is written last
            flux[near[k]], err[near[k]] = d["kron_flux"][k], d["kron_flux_err"][k]
        t[f"f_{band}"], t[f"e_{band}"] = flux, err
        t[f"f_{band}"].unit = t[f"e_{band}"].unit = "nJy"
        log.info("%s: %d of %d sources have a flux", band, int(np.isfinite(flux).sum()), len(t))
    t["flux_radius_arcsec"] = ref["fluxfrac_radius_50"].astype(np.float32)
    t["flux_radius_arcsec"].unit = "arcsec"
    t["flag_star"] = (~ref["is_extended"] & np.isfinite(snr) & (snr >= STAR_SNR)).astype(np.int16)
    t["flag_sat"] = np.zeros(len(t), np.int16)   # the archive has no such flag: see the limits above
    t.meta |= {"REFBAND": first, "NFILES": len(files), "FLUXCOL": "kron_flux"}   # band of the source list and the sizes; files joined; flux column
    return t


def write(files: list[str | Path], out: str | Path, radius: float = MATCH) -> Table:
    """Join catalogs of the archive and write the table (FITS, or what the extension of ``out`` says)."""
    t = join(files, radius)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    t.write(out, overwrite=True)
    log.info("%s: %d sources, %d stars, bands %s, sources and sizes from %s", out, len(t), int(t["flag_star"].sum()),
             " ".join(c[2:] for c in t.colnames if c.startswith("f_")), t.meta["REFBAND"])
    return t
