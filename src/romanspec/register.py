"""Stellar registration: one pointing shift per exposure, from Gaia stars on all its detectors."""
from __future__ import annotations

import logging
import time
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import yaml
from astropy.table import Table, unique, vstack

from .config import Config

log = logging.getLogger(__name__)
TAP = "https://gea.esac.esa.int/tap-server/tap/sync"


def fetch_gaia(cfg: Config, index: Table, radius: float = 0.75, gmax: float = 18.5) -> Path:
    """Query Gaia DR3 around every group of pointings (needs internet: login node) and write one star table."""
    out = cfg.gaia / "gaia_dr3.fits"
    parts = [Table.read(out)] if out.exists() else []
    centers = [tuple(map(float, c)) for c in (parts[0].meta.get("CENTERS", "").split(";") if parts else []) for c in [c.split(",")] if c[0]]
    for ra, dec in zip(index["ra"], index["dec"], strict=True):
        if any(np.hypot((ra - a) * np.cos(np.deg2rad(dec)), dec - d) < radius - 0.2 for a, d in centers):
            continue
        q = ("SELECT source_id,ra,dec,pmra,pmdec,ref_epoch,phot_g_mean_mag,ruwe,phot_bp_mean_mag,phot_rp_mean_mag FROM "
             f"gaiadr3.gaia_source WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra:.5f},{dec:.5f},{radius})) "
             f"AND phot_g_mean_mag < {gmax} AND pmra IS NOT NULL")
        with urlopen(f"{TAP}?{urlencode(dict(REQUEST='doQuery', LANG='ADQL', FORMAT='csv', QUERY=q))}", timeout=120) as r:
            t = Table.read(r.read().decode(), format="ascii.csv")
        log.info("Gaia: %d stars within %.2f deg of %.3f %.3f", len(t), radius, ra, dec)
        centers.append((float(ra), float(dec)))
        parts.append(t)
    t = unique(vstack(parts, metadata_conflicts="silent"), keys="source_id")
    t.meta["CENTERS"] = ";".join(f"{a:.4f},{d:.4f}" for a, d in centers)
    out.parent.mkdir(parents=True, exist_ok=True)
    t.write(out, overwrite=True)
    return out


def register(cfg: Config, index: Table, exposure: str, overwrite: bool = False) -> Path:
    """Fit and store the pointing shift of one exposure."""
    from roman_wfi_grizli.field import register_field

    out = cfg.registration(exposure)
    if out.exists() and not overwrite:
        return out
    t0 = time.time()
    rows = index[np.asarray(index["exposure"]).astype(str) == exposure]
    if not len(rows):
        raise ValueError(f"exposure {exposure} is not in the index")
    gaia = Table.read(cfg.gaia / "gaia_dr3.fits")
    absflux = cfg.absflux["prism"] if str(rows["element"][0]) == "prism" else None
    fit = register_field([str(p) for p in rows["path"]], catalogue=gaia, absflux=absflux)
    out.parent.mkdir(parents=True, exist_ok=True)
    fit.write(out, overwrite=True)
    if rows_off := repairs(cfg).get(exposure, {}).get("shift"):   # a repair outlives a new fit
        shift(out, rows_off)
    log.info("%s %s: shift %+.2f %+.2f px, %d stars on %d detectors, rms %.2f %.2f px, %.0f s", exposure, rows["element"][0],
             *fit.shift, fit.nstars, len(fit.detectors), *fit.loo_rms, time.time() - t0)
    if fit.nstars < 20 or np.any(fit.loo_rms > (1.0, 2.0)):
        log.warning("%s: weak registration (%d stars, rms %.2f %.2f px; expected > 20 stars, < 1.0 and 2.0 px)", exposure,
                    fit.nstars, *fit.loo_rms)
    return out


def shift(registration: Path, rows: float) -> None:
    """Move all traces of an exposure by ``rows`` along the dispersion: the stars fix the position across it well, along it only by their band edges."""
    t = Table.read(registration, format="ascii.ecsv")
    t["dy"] += rows
    t.meta["line_shift"] = float(t.meta.get("line_shift", 0.0)) + float(rows)
    t.write(registration, format="ascii.ecsv", overwrite=True)


def line_shift(registration: Path) -> float:
    """Rows by which :func:`shift` has moved an exposure."""
    return float(Table.read(registration, format="ascii.ecsv").meta.get("line_shift", 0.0))


def repairs(cfg: Config) -> dict[str, dict]:
    """Repairs in force per exposure (``work/repairs.yaml``, written by :mod:`romanspec.exposures`): ``shift`` in rows, ``profile`` (its own one)."""
    f = cfg.work / "repairs.yaml"
    return _repairs(str(f), f.stat().st_mtime_ns) if f.exists() else {}


def profile_file(cfg: Config, exposure: str) -> Path:
    """Trace profile of one exposure, for those that a common profile does not fit."""
    return cfg.work / "exposures" / f"psf_{exposure}.npz"


@lru_cache(maxsize=4)
def _repairs(file: str, _: int) -> dict[str, dict]:
    return yaml.safe_load(Path(file).read_text()) or {}


def mark(cfg: Config, exposure: str) -> str:
    """The repairs of an exposure as text, kept with its products: a product made before a repair is made again."""
    return ", ".join(f"{k} {v}" for k, v in sorted(repairs(cfg).get(exposure, {}).items()))
