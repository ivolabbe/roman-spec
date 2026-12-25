"""Index of the L2 spectroscopic detector images and the search for those that hold a source's trace."""
from __future__ import annotations

import glob
import json
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
import yaml
from astropy.table import Table

from .config import ELEMENTS, Config

log = logging.getLogger(__name__)
#: Radius (deg) around the detector center that can put part of a first order on the detector: half diagonal + trace.
REACH = 0.125


def _row(path: str) -> dict:
    import asdf
    import roman_datamodels  # noqa: F401  registers the ASDF tags

    with asdf.open(path, lazy_load=True) as af:
        m = af["roman"]["meta"]
        ra, dec = m["wcs"](2043.5, 2043.5, with_bounding_box=False)
        element = str(m["instrument"]["optical_element"]).lower()
        name = Path(path).name.removesuffix("_cal.asdf")
        return {"stem": name, "exposure": name.split("_wfi")[0], "element": element, "program": name[1:6],
                "sca": int(name.split("_wfi")[1][:2]), "ra": float(ra), "dec": float(dec),
                "pa": float(m["pointing"]["pa_aperture"]), "exptime": float(m["exposure"]["exposure_time"]),
                "start": m["exposure"]["start_time"].isot, "path": path}


def left_out(name: str, start: str = "") -> str:
    """Why an exposure or image is not used (``data/exclude.yaml``), or an empty string. ``start``: its date and time."""
    rules = _exclude()
    program = int(name[1:6])
    if program in rules["programs"]:
        return rules["programs"][program]
    days = [r["reason"] for r in rules["days"] if r["program"] == program and str(r["day"]) == start[:10]]
    return rules["exposures"].get("_".join(name.split("_")[:2]), days[0] if days else "")


@cache
def _exclude() -> dict:
    return yaml.safe_load((Path(__file__).parent / "data" / "exclude.yaml").read_text())


def used(t: Table) -> Table:
    """The index without the images that are left out."""
    return t[np.array([not left_out(str(e), str(s)) for e, s in zip(t["exposure"], t["start"], strict=True)], bool)] if len(t) else t


def in_area(t: Table, ra: float, dec: float, radius: float) -> np.ndarray:
    """Whether an image can hold spectra of sources within ``radius`` (arcsec) of a position: its center lies at most 0.15 deg outside."""
    return np.hypot((np.asarray(t["ra"], float) - ra) * np.cos(np.deg2rad(dec)), np.asarray(t["dec"], float) - dec) < radius / 3600 + 0.15


def load(cfg: Config) -> Table:
    """Index of the images that may be used."""
    return used(Table.read(cfg.index))


def build(cfg: Config, nproc: int = 3) -> Table:
    """Read the pointing of every L2 grism and prism image and write the index; known files are not read again."""
    paths = sorted(p for e in ELEMENTS for g in cfg.l2_glob for p in glob.glob(g.format(element=e), recursive=True))
    if not paths:
        raise SystemExit(f"no L2 images match {' or '.join(cfg.l2_glob)} ({{element}}: grism, prism)")
    old = Table.read(cfg.index) if cfg.index.exists() else None
    known = set() if old is None else {str(p) for p in old["path"]}
    new = [p for p in paths if p not in known]
    log.info("index: %d images on disk, %d new", len(paths), len(new))
    rows = [] if old is None else [dict(zip(old.colnames, r, strict=True)) for r in old if str(r["path"]) in set(paths)]
    with ProcessPoolExecutor(nproc) as ex:
        rows += list(ex.map(_row, new, chunksize=8))
    t = Table(rows=rows)
    cfg.index.parent.mkdir(parents=True, exist_ok=True)
    part = cfg.index.with_name(f".{cfg.index.stem}.{os.getpid()}.fits")   # the chains of grism and prism read and write it at the same time
    t.write(part, overwrite=True)
    part.rename(cfg.index)
    return t


def near(index: Table, ra: float, dec: float, element: str | None = None, reach: float = REACH) -> Table:
    """Images whose detector center lies within ``reach`` degrees of a position (a superset of the useful ones)."""
    d0, d = np.deg2rad(dec), np.deg2rad(np.asarray(index["dec"]))
    dra = np.deg2rad(np.asarray(index["ra"]) - ra)
    sep = np.arccos(np.clip(np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(dra), -1, 1))
    ok = np.rad2deg(sep) < reach
    if element:
        ok &= np.asarray(index["element"]).astype(str) == element
    return index[ok]


def write_pointing(cfg: Config, path: str) -> None:
    """Store the pointing keywords of one image, so that traces can be predicted without opening it."""
    import asdf
    import roman_datamodels  # noqa: F401

    out = cfg.work / "pointing" / Path(path).name.replace("_cal.asdf", ".json")
    if out.exists():
        return
    with asdf.open(path, lazy_load=True) as af:
        m = af["roman"]["meta"]
        d = {k: (v if isinstance(v, str) else float(v)) for k, v in m["pointing"].items() if isinstance(v, (str, int, float))}
        d |= {"va_scale": float(m["velocity_aberration"]["scale_factor"]), "cal_version": str(m["calibration_software_version"])}
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(f".{os.getpid()}")
    part.write_text(json.dumps(d))
    part.rename(out)   # readers never see a half-written file


def of_field(whole: Table, f: dict, element: str) -> Table:
    """The images of one element that a field uses: those within its area, whatever their program.

    Other programs count because other roll angles are what tells a line from a neighbor's: without them the rate of false lines rose from 0.8%
    to 2.7% in PFAC (2026-12-23).
    """
    t = used(whole)
    return t[(np.asarray(t["element"]).astype(str) == element) & in_area(t, *f["area"])]