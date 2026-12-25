"""Freeze an extraction as a delivery, check it, and make it the newest: ``romanspec freeze``, ``romanspec summary``."""
from __future__ import annotations

import glob
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from astropy.table import Table, vstack

from . import __version__, quality, redshift, sources, summary
from .config import ELEMENTS, Config

log = logging.getLogger(__name__)
CODE = Path(__file__).parents[2]
#: The comparison with the delivery before stops a freeze only for a critical loss (2026-12-25: a flag never stops a release): the share of known
#: redshifts found right falls by more than this, or less than this part of the spectra is left. Good versions moved the share by 1 to 3 points.
WORSE_REDSHIFTS, FEWEST_SPECTRA = 0.15, 0.5
COMPACT = 0.25   # arcsec, half-light radius: line-spread function with source size below about 900 km/s in the grism
NEEDED = ("broad", "bl_line", "bl_model", "bl_fwhm_narrow", "bl_fwhm_narrow_lim", "bl_fwhm_broad", "e_bl_fwhm_broad", "bl_dbic", "bl_good", "bl_ew", "star_any")


def commit() -> str:
    """Commit of the deployed checkout (``COMMIT``, written at deployment), else the version of the installed package."""
    f = CODE / "COMMIT"
    return f.read_text().strip() if f.exists() else f"v{__version__}"


def _tables(folder: Path, kind: str) -> list[Table]:
    return [Table.read(f) for f in sorted(folder.glob(f"{kind}_*.ecsv"))]


def _strings(t: Table, column: str) -> np.ndarray:
    return np.asarray(np.ma.filled(np.ma.asarray(t[column]), "")).astype(str)


def classes(q: Table) -> None:
    """Redshift classes (decision of 2026-12-23): 1 a credible line, 2 a solution with two or more lines, 3 vetted by a human only."""
    q.rename_column("zq", "zconf")   # the automatic confidence: lead over other solutions, contamination, flux level
    n = np.array([len([x for x in v.split(",") if x.strip() and x != "--"]) for v in _strings(q, "lines")])
    z = np.ma.filled(np.ma.asarray(q["z"], float), np.nan)
    q["zq"] = np.where(np.asarray(q["n_credible"]) < 1, 0, np.where((n >= 2) & np.isfinite(z), 2, 1))


def _link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        os.link(src, dst)


def _measured(tables: list[Table], t: Table, src: Path, element: str) -> Table | None:
    """The line measurements of a delivery, checked for missing columns, missing sources and sources measured twice."""
    lines = np.asarray(t["n_credible"]) > 0
    if lines.any():   # every delivery with lines carries the measurements; one old table is enough to stop
        if lack := [c for c in NEEDED if not tables or not all(c in m.colnames for m in tables)]:
            raise SystemExit(f"measured.fits would lack {', '.join(lack)}: run `romanspec measure {src}` first")
        if todo := set(_strings(t[lines], "name")) - {str(n) for m in tables for n in m["name"]}:
            raise SystemExit(f"{len(todo)} spectra with a credible line are not measured, first {min(todo)}")
    if not tables:
        return None
    m = vstack(tables, metadata_conflicts="silent")
    if twice := len(m) - len(set(_strings(m, "name"))):
        raise SystemExit(f"{twice} sources are measured twice: tables of two extractions in {src}")
    if element == "grism" and "bl_good" in m.colnames:
        # a galaxy smears its own lines in a slitless spectrum: only compact sources give a broad line that can be trusted
        m["bl_good"] = np.asarray(m["bl_good"], bool) & (np.asarray(m["size"], float) <= COMPACT)
        m["bl_good"].info.description = f"broad > 0, contam < 1, flux_ratio 0.5 to 2, star_any false, bl_focus at least 0.5 and size (r50) at most {COMPACT} arcsec"
    return m


def remeasured(src: Path) -> bool:
    """Whether every table of lines was made with the running commit: the spectra themselves may then be older."""
    tables, codes = list(src.glob("measured*.ecsv")), [f.read_text().strip() for f in src.glob("measure_code*.txt")]
    return bool(tables) and codes == [commit()] * len(tables)


def make(src: Path, dst: Path, field: str, element: str, version: str) -> tuple[int, str]:
    """Write a delivery from an extraction (hard links, no copy); returns the number of spectra and the release that they were made with."""
    if (dst / "DELIVERY.json").exists():
        raise SystemExit(f"{dst} is frozen; make a new version")
    codes = {f.read_text().strip() for f in src.glob("code_*.txt")}
    if codes and {c.split()[0] for c in codes} != {commit()} and not (len(codes) == 1 and remeasured(src)):
        raise SystemExit(f"{src} was extracted with {sorted(codes)}, not with commit {commit()}")
    t = vstack(_tables(src, "summary"), metadata_conflicts="silent")
    t = t[np.asarray(t["written"], bool)]
    _, first = np.unique(_strings(t, "name"), return_index=True)
    t = t[np.sort(first)]
    t.remove_column("written")
    names = _strings(t, "name")
    if missing := [n for n in names if not (src / f"{n}_{element}.fits").exists()]:
        raise SystemExit(f"{len(missing)} spectra of the table do not exist, first {missing[0]}")
    for n in names:
        _link(src / f"{n}_{element}.fits", dst / f"{n}_{element}.fits")
    if peaks := _tables(src, "lines"):
        p = vstack(peaks, metadata_conflicts="silent")
        p[np.isin(_strings(p, "name"), names)].write(dst / "lines.fits", overwrite=True)
    m = _measured(_tables(src, "measured"), t, src, element)
    if m is not None:
        # one redshift per source: the summary takes the one that the lines were measured at
        row = {n: i for i, n in enumerate(_strings(m, "name"))}
        pairs = [(i, row[n]) for i, n in enumerate(names) if n in row]
        for c in ("z", "z_err", "zq", "dchi2", "margin", "lines"):
            new = list(t[c])
            for i, j in pairs:
                new[i] = m[c][j]
            t[c] = np.ma.filled(np.ma.asarray(new), "") if c == "lines" else new
        for c, v in redshift.NO_PRIOR.items():
            new = [v] * len(t)
            for i, j in pairs:
                new[i] = m[c][j]
            t[c] = np.ma.filled(np.ma.asarray(new), "") if isinstance(v, str) else new
        classes(m)
        m.write(dst / "measured.fits", overwrite=True)
    classes(t)
    t.write(dst / "summary.fits", overwrite=True)
    for f in (src / "rolls").glob("[!.]*"):   # .part files: figures that are being written
        _link(f, dst / "rolls" / f.name)
    return len(t), next((c.split()[2] for c in sorted(codes) if len(c.split()) > 2), "")


def describe(cfg: Config, dst: Path) -> dict:
    """Write ``SUMMARY.json``, the only file that may change after freezing: it describes the delivery and is not part of its data."""
    field, element, version = dst.name.split("_")
    made = json.loads((dst / "DELIVERY.json").read_text())["commit"] if (dst / "DELIVERY.json").exists() else commit()
    notes = CODE / "slurm/changes.yaml"   # what changed in each delivery of the production tree; a tree of its own has none
    written = summary.lines_for(yaml.safe_load(notes.read_text()), made, CODE) if notes.exists() else {}
    entry, old = cfg.fields[field], dst / "SUMMARY.json"
    # the limits of the running code are those of the delivery only when it was made with this commit; else what was recorded then
    searched = summary.search_limits(entry, element) if made == commit() else json.loads(old.read_text()).get("limits") if old.exists() else None
    s = summary.summarize(cfg, dst, field, element, version, entry["area"], written, searched=searched)
    if old.exists() and (before := json.loads(old.read_text()).get("comparison")):   # found at the freeze: kept when the summary is written again
        s["comparison"] = before
        s["known"] += before.get("worse", [])
    part = dst / "SUMMARY.part"
    part.write_text(json.dumps(s, indent=1))
    part.rename(dst / "SUMMARY.json")
    return s


def compared(cfg: Config, dst: Path, previous: Path | None) -> list[str]:
    """Compare a delivery with the one before (:func:`quality.numbers`), note what was found in its ``SUMMARY.json``, and return what is critical.

    Every number that moved by more than twice its error is a line of ``comparison``; those that got worse are also lines of ``known``. Before,
    a person read this comparison and froze by hand, and a delivery waited for that.
    """
    if previous is None or not (previous / "summary.fits").exists():
        return []
    try:
        dja = Table.read(cfg.dja) if cfg.dja else None
        old, new = quality.numbers(previous, dja), quality.numbers(dst, dja)
    except (KeyError, ValueError, OSError) as e:   # an older delivery without a column: said, and not a reason to hold a release
        log.warning("%s: not compared with %s: %s: %s", dst.name, previous.name, type(e).__name__, e)
        return []
    show = lambda v: f"{v:,.0f}" if v > 20 else f"{v:.3f}"  # noqa: E731
    found, worse, critical = [], [], []
    for k in (k for k in old if k in new):
        (a, ea, sign), (b, eb, _) = old[k], new[k]
        e = float(np.hypot(ea, eb))
        if e > 0 and abs(b - a) > 2 * e:
            line = f"{k.strip()}: {show(a)} to {show(b)}"
            found.append(f"{line}, {'better' if (b - a) * sign > 0 else 'worse'}")
            if (b - a) * sign < 0:
                worse.append(f"against {previous.name}: {line}")
        if k.startswith("right redshifts") and a - b > max(WORSE_REDSHIFTS, 3 * e):
            critical.append(f"{k}: {show(a)} in {previous.name}, {show(b)} now")
    if new["spectra"][0] < FEWEST_SPECTRA * old["spectra"][0]:
        critical.append(f"{new['spectra'][0]:,.0f} spectra, {old['spectra'][0]:,.0f} in {previous.name}")
    f = dst / "SUMMARY.json"
    s = json.loads(f.read_text())
    s["comparison"] = {"with": previous.name, "found": found, "worse": worse, "critical": critical}
    s["known"] = [k for k in s.get("known", []) if not k.startswith("against ")] + worse
    part = dst / "SUMMARY.part"
    part.write_text(json.dumps(s, indent=1))
    part.rename(f)
    log.info("%s against %s: %d numbers moved, %d worse, %d critical", dst.name, previous.name, len(found), len(worse), len(critical))
    return critical


def contract(cfg: Config, dst: Path, field: str, release: str, previous: str) -> None:
    """Run the web site's check script (``check_spectra_delivery.py``); a delivery that fails does not become the newest.

    Without the code of the site (``code`` empty in the configuration) nothing is checked, and the log says so.
    """
    if not cfg.code:
        log.warning("%s: not checked, no wildfire code in the configuration", dst.name)
        return
    ra, dec, radius = cfg.fields[field]["area"]
    census = sorted(glob.glob(cfg.census))[-1]
    catalog = sorted(Path(cfg.release).glob(f"{release}/catalog/selection_v*.fits"))[-1]
    done = subprocess.run([sys.executable, "-W", "ignore", f"{cfg.code}/check_spectra_delivery.py", str(dst), *(["--previous", previous] if previous else []),
                           "--catalog", str(catalog), "--census", census, "--center", str(ra), str(dec), str(radius / 3600 + 0.15)])
    if done.returncode:
        raise SystemExit(f"{dst} failed the check of the site: it does not become the newest")


def freeze(cfg: Config, field: str, element: str, version: str, images: int) -> Path:
    """Delivery ``deliver/<field>_<element>_<version>`` from ``out/`` of the same name: freeze, describe, check, make it the newest."""
    if element not in ELEMENTS:
        raise SystemExit(f"unknown element {element}")
    name = f"{field}_{element}_{version}"
    src, dst = cfg.root / "out" / name, cfg.root / "deliver" / name
    extracted = sorted({f.read_text().split()[0] for f in src.glob("code_*.txt")})
    n, release = make(src, dst, field, element, version)
    describe(cfg, dst)
    (dst / "DELIVERY.json").write_text(json.dumps({
        "field": field, "element": element, "version": version, "commit": commit(), "extracted_with": extracted, "run": cfg.run, "n": n, "catalog": release,
        "date": time.strftime("%Y-%m-%dT%H:%M:%S"), "redshifts": "automatic, not validated"}, indent=1))
    latest = cfg.root / "deliver" / f"LATEST_{field}_{element}"
    previous = latest.read_text().strip() if latest.exists() else ""
    contract(cfg, dst, field, release, previous)
    if critical := compared(cfg, dst, Path(previous) if previous else None):
        raise SystemExit(f"{dst} is critically worse than the delivery before ({'; '.join(critical)}): it does not become the newest")
    latest.write_text(f"{dst}\n")
    # a release that was frozen while the chain ran makes the field again at the next scan
    same = cfg.release_name(field) == release
    cfg.done(field, element).write_text(f"{sources.fingerprint(cfg, field) if same else 'older'} {release} {images}\n")
    log.info("%s: %d spectra, checked; it is the newest", name, n)
    try:   # a figure never holds up a delivery
        quality.delivery(cfg, dst)
    except (ValueError, KeyError, OSError) as e:
        log.warning("%s: no quality plot (%s: %s)", name, type(e).__name__, e)
    return dst
