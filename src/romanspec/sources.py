"""Catalog sources: positions, sizes and broadband SEDs, as a slim cache per field."""
from __future__ import annotations

import hashlib
import logging
import os
from functools import cache
from pathlib import Path

import numpy as np
from astropy.table import Table
from scipy.spatial import cKDTree

from .config import Config

log = logging.getLogger(__name__)
#: Pivot wavelengths (Angstrom) of the Roman bands.
PIVOT = {"f062": 6200, "f087": 8690, "f106": 10600, "f129": 12930, "f146": 14640, "f158": 15770, "f184": 18420, "f213": 21250}
COLUMNS = ("id", "ra", "dec", "r50", "star", "sat", "mag", "z_phot", "z_spec")


def add_gaia(d: dict[str, np.ndarray], gaia: Table, epoch: float = 2026.9) -> dict[str, np.ndarray]:
    """Add the bright stars that the release catalog misses or holds with far too little flux (saturated in the imaging).

    Band fluxes come from quadratic relations between (band - G) and (BP - RP), fitted to the field's own unsaturated
    stars, so they are on the catalog's AB scale. Added stars get id = -(row in the Gaia table) - 1.
    """
    cosd = np.cos(np.deg2rad(np.median(d["dec"])))
    g = {k: np.ma.filled(np.ma.asarray(gaia[k], float), np.nan) for k in
         ("ra", "dec", "pmra", "pmdec", "phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag")}
    ra = g["ra"] + np.nan_to_num(g["pmra"]) * (epoch - 2016) / 3.6e6 / np.cos(np.deg2rad(g["dec"]))
    dec = g["dec"] + np.nan_to_num(g["pmdec"]) * (epoch - 2016) / 3.6e6
    mag, color = g["phot_g_mean_mag"], g["phot_bp_mean_mag"] - g["phot_rp_mean_mag"]
    color = np.where(np.isfinite(color), color, np.nanmedian(color))
    sep, near = cKDTree(np.column_stack((d["ra"] * cosd, d["dec"]))).query(np.column_stack((ra * cosd, dec)), distance_upper_bound=0.05)
    sep, near = sep * 3600, np.minimum(near, len(d["ra"]) - 1)
    covered = np.isfinite(sep) & (sep < 60)  # inside the catalog footprint
    # the relations: unsaturated stars of the field
    ok = (sep < 0.4) & d["star"][near] & ~d["sat"][near] & (mag > 16) & (mag < 18.5)
    predicted = np.full((len(mag), len(d["pivot"])), np.nan)
    x = np.clip(color, *np.percentile(color[ok], [1, 99])) if ok.sum() > 30 else color
    for b in range(len(d["pivot"])):
        with np.errstate(invalid="ignore", divide="ignore"):
            y = 31.4 - 2.5 * np.log10(d["flux"][near, b]) - mag
        use = ok & np.isfinite(y)
        if use.sum() < 30:
            continue
        for _ in range(5):
            c = np.polyfit(x[use], y[use], 2)
            r = y - np.polyval(c, x)
            use = ok & (abs(r) < 3 * max(0.03, 1.4826 * np.median(abs(r[use]))))
        log.debug("Gaia relation at %.0f A: %s, %d stars", d["pivot"][b], np.round(c, 3), use.sum())
        predicted[:, b] = 10 ** (0.4 * (31.4 - mag - np.polyval(c, x)))
    ref = int(np.argmin(abs(d["pivot"] - 15770)))
    good = covered & np.isfinite(predicted[:, ref])
    weak = good & (sep < 0.7) & (mag < 16.5) & ~(d["flux"][near, ref] > 0.5 * predicted[:, ref])
    d["flux"][near[weak]] = predicted[weak]
    d["mag"][near[weak]] = 31.4 - 2.5 * np.log10(predicted[weak, ref])
    d["star"][near[weak]] = d["sat"][near[weak]] = True
    new = good & (sep >= 0.7) & (mag < 17.5)
    n = int(new.sum())
    add = {"id": -np.flatnonzero(new) - 1, "ra": ra[new], "dec": dec[new], "r50": np.full(n, 0.14), "star": np.ones(n, bool),
           "sat": np.ones(n, bool), "mag": 31.4 - 2.5 * np.log10(predicted[new, ref]), "z_phot": np.full(n, np.nan),
           "z_spec": np.full(n, np.nan), "flux": predicted[new].astype(np.float32)}
    log.info("Gaia: %d bright stars added, %d catalog stars given Gaia-based fluxes", n, weak.sum())
    return {k: (v if k == "pivot" else np.concatenate((v, add[k]))) for k, v in d.items()}


def cache_file(cfg: Config, field: str) -> Path:
    """Slim table of the release in use, named after it: ``sources/<release>.npz``."""
    return cfg.work / "sources" / f"{cfg.release_name(field)}.npz"


def positions(cfg: Config, release: str) -> dict[str, np.ndarray]:
    """``id``, ``ra`` and ``dec`` of the sources of any release, from its slim table or from the release itself."""
    slim = cfg.work / "sources" / f"{release}.npz"
    if slim.exists():
        with np.load(slim) as d:
            return {k: d[k] for k in ("id", "ra", "dec")}
    t = Table.read(next(Path(cfg.release).glob(f"{release}/catalog/selection_v*.fits")))
    return {"id": np.asarray(t["id"], np.int64), "ra": _plain(t, "ra"), "dec": _plain(t, "dec")}


_HASHES: dict[str, str] = {}


def fingerprint(cfg: Config, field: str) -> str:
    """Short hash of ids, positions and fluxes (3 digits): it changes when the spectra of a field have to be made again."""
    f = str(cache_file(cfg, field))
    if f in _HASHES:
        return _HASHES[f]
    d = load(cfg, field)
    keep = d["id"] >= 0   # without the added Gaia stars
    flux = np.nan_to_num(d["flux"][keep].astype(float))
    with np.errstate(divide="ignore"):
        digits = np.where(flux > 0, np.rint(np.log10(np.where(flux > 0, flux, 1)) * 200), 0).astype(np.int32)
    h = hashlib.sha256()
    for a in (d["id"][keep].astype(np.int64), np.rint(d["ra"][keep] * 3.6e4).astype(np.int64), np.rint(d["dec"][keep] * 3.6e4).astype(np.int64), digits):
        h.update(a.tobytes())
    _HASHES[f] = h.hexdigest()[:12]
    return _HASHES[f]


def _plain(t: Table, name: str) -> np.ndarray:
    if name not in t.colnames:
        return np.full(len(t), np.nan)
    return np.ma.filled(np.ma.asarray(t[name], float), np.nan)


def build_cache(cfg: Config, field: str) -> dict[str, np.ndarray]:
    """Read a release catalog (fluxes in nJy) and write the slim table ``sources/<field>.npz``."""
    path = cfg.catalog(field)
    t = Table.read(path)
    bands = [b for b in PIVOT if f"f_{b}" in t.colnames]
    flux = np.array([_plain(t, f"f_{b}") for b in bands]).T
    err = np.array([_plain(t, f"e_{b}") for b in bands]).T
    good = np.isfinite(flux) & (err > 0) & (flux > 2 * err)
    if {"f106", "f158"} <= set(bands):  # the wide band adds nothing to the interpolation between narrower ones
        both = good[:, bands.index("f106")] & good[:, bands.index("f158")]
        if "f146" in bands:
            good[both, bands.index("f146")] = False
    flux = np.where(good, flux, np.nan)
    ref = np.full(len(t), np.nan)
    for b in ("f158", "f146", "f129", "f184", "f106", "f087", "f213"):
        if b in bands:
            ref = np.where(np.isfinite(ref), ref, flux[:, bands.index(b)])
    with np.errstate(invalid="ignore"):
        mag = 31.4 - 2.5 * np.log10(ref)
    keep = np.isfinite(mag)
    d = {"id": np.asarray(t["id"], np.int64), "ra": _plain(t, "ra"), "dec": _plain(t, "dec"),
         "r50": _plain(t, "flux_radius_arcsec"), "star": np.nan_to_num(_plain(t, "flag_star")) > 0,
         "sat": np.nan_to_num(_plain(t, "flag_sat")) > 0, "mag": mag, "z_phot": _plain(t, "z_all"),
         "z_spec": _plain(t, "z_spec"), "flux": flux.astype(np.float32)}
    d = {k: v[keep] for k, v in d.items()}
    d["pivot"] = np.array([PIVOT[b] for b in bands], float)
    if (cfg.gaia / "gaia_dr3.fits").exists():
        d = add_gaia(d, Table.read(cfg.gaia / "gaia_dr3.fits"))
    else:
        log.warning("%s: no Gaia table, the bright stars missing from the catalog are not modeled", field)
    out = cache_file(cfg, field)
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(f"{out.stem}.{os.getpid()}.npz")
    np.savez(part, **d)
    part.rename(out)
    if (cfg.gaia / "gaia_dr3.fits").exists():
        without_gaia(out).unlink(missing_ok=True)
    else:
        without_gaia(out).write_text("built before the Gaia table existed\n")
    log.info("sources: %s, %d of %d rows, bands %s", field, keep.sum(), len(t), bands)
    return d


_LOADED: dict[str, dict[str, np.ndarray]] = {}
_MISSING: set[str] = set()
_CENTER: dict[str, float] = {}


def without_gaia(cache: Path) -> Path:
    """Mark beside a slim table that was built before the Gaia table existed: it has none of the bright stars that the catalog misses."""
    return cache.with_name(f"{cache.stem}.nogaia")


def load(cfg: Config, field: str) -> dict[str, np.ndarray]:
    """Slim source table of a field, read once per process. One built without the Gaia table is built again once that table exists."""
    f = cache_file(cfg, field)
    if str(f) not in _LOADED:
        again = f.exists() and without_gaia(f).exists() and (cfg.gaia / "gaia_dr3.fits").exists()
        if again:
            log.info("%s: the Gaia table exists now: the source table is built again with its bright stars", field)
            _HASHES.pop(str(f), None)
        _LOADED[str(f)] = dict(np.load(f)) if f.exists() and not again else build_cache(cfg, field)
    return _LOADED[str(f)]


def field_at(cfg: Config, ra: float, dec: float, radius: float = 0.12) -> str | None:
    """Field whose catalog has most sources within ``radius`` degrees of a position, or None."""
    best, count = None, 0
    for field in cfg.catalogs:
        try:
            s = load(cfg, field)
        except FileNotFoundError as e:   # a field without a frozen release has no sources: said once, and the other fields go on
            if field not in _MISSING:
                log.warning("%s: %s", field, e)
                _MISSING.add(field)
            continue
        if field not in _CENTER:
            _CENTER[field] = float(np.median(s["dec"]))
        if abs(dec - _CENTER[field]) > 3:   # degrees: the counts below take long over a million sources
            continue
        n = int((np.hypot((s["ra"] - ra) * np.cos(np.deg2rad(dec)), s["dec"] - dec) < radius).sum())
        if n > count:
            best, count = field, n
    return best


def flambda(flux: np.ndarray, pivot: np.ndarray, wave: np.ndarray) -> np.ndarray:
    """f_lambda (erg/s/cm2/A) of one source: broadband f_nu (nJy) interpolated in log-log, flat f_nu beyond the bands."""
    ok = np.isfinite(flux) & (flux > 0)
    fnu = np.exp(np.interp(np.log(wave), np.log(pivot[ok]), np.log(flux[ok].astype(float))))
    return fnu * 1e-32 * 2.99792458e18 / wave**2


@cache
def _bands() -> dict[str, np.ndarray]:
    return dict(np.load(Path(__file__).parent / "data" / "roman_bands.npz"))


def without_lines(flux: np.ndarray, pivot: np.ndarray, lines: list[tuple[float, float]]) -> np.ndarray:
    """Broadband f_nu (nJy) after removal of emission lines given as (observed wavelength in A, flux in erg/s/cm2).

    A photon-counting band sees a line as f_lambda = F T(w) w / integral(T w dw). Bands with less than 20% of their flux left
    become NaN: their continuum is not measured.
    """
    t, out = _bands(), np.array(flux, float)
    names = {v: k for k, v in PIVOT.items()}
    for j, p in enumerate(pivot):
        curve = t[names[int(p)]].astype(float) * t["wave"]
        norm = np.trapezoid(curve, t["wave"])
        part = sum(f * np.interp(w, t["wave"], curve) / norm for w, f in lines)
        out[j] -= part * p**2 / (1e-32 * 2.99792458e18)
    return np.where(out > 0.2 * np.asarray(flux, float), out, np.nan)
