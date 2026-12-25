"""Numbers that describe a delivery for the web site: ``SUMMARY.json`` (standing rule of 2026-12-23)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

from . import index, lines, resolution, sources
from .config import Config

#: Wavelength (A) of the limits, and the useful range (um).
AT = {"grism": 14000.0, "prism": 14000.0}
RANGE = {"grism": [1.0, 1.9], "prism": [0.76, 1.8]}
KNOWN = {
    "grism": ["redshifts are automatic: 52 to 60% agree with photo-z even for lines seen at two roll angles",
              "lines seen at one roll angle (tier B) are false in about a third of cases",
              "broad lines are automatic candidates, not vetted"],
    "prism": ["redshifts are automatic and not vetted", "Halpha and [N II] are one line at this resolution",
              "widths below about 4500 km/s are not resolved"]}


def flux_offset(s: Table) -> tuple[float, float, int]:
    """Median and scatter of spectrum over photometry for galaxies with S/N above 5 per bin and little contamination, and their number."""
    k = (s["snr"] > 5) & (s["contam"] < 0.3) & ~np.asarray(s["star"], bool) & np.isfinite(s["flux_ratio"])
    r = np.asarray(s["flux_ratio"][k], float)
    return (float(np.median(r)), float(1.4826 * np.median(abs(r - np.median(r)))), len(r)) if len(r) else (np.nan, np.nan, 0)


def change_lines(name: str, new: dict, old: dict | None, written: dict[str, list[str]]) -> list[str]:
    """What is different from the ``old`` summary: the written lines of this delivery (else those for the ``next`` one) and the numbers."""
    lines_ = list(written.get(name) or [])
    if old is None:
        return lines_ or ["first version"]
    if lines_:
        return lines_
    lines_ = list(written.get("next") or []) + limit_lines(new.get("limits", {}), old.get("limits", {}))
    before, now = old.get("programs", {}), new["programs"]
    if before != now:
        more = [f"program {p}: {before.get(p, 0)} to {n} exposures" for p, n in now.items() if n != before.get(p, 0)]
        lines_.append("Exposures: " + "; ".join(more + [f"program {p} is no longer used" for p in before if p not in now]) + ".")
    if new["n_spectra"] != old.get("n_spectra") or new["n_with_line"] != old.get("n_with_line"):
        lines_.append(f"{old.get('n_spectra', 0):,} to {new['n_spectra']:,} spectra, {old.get('n_with_line', 0):,} to {new['n_with_line']:,} with a credible line.")
    return lines_ or ["The same spectra and measurements; made again."]


#: The limits of a reduction, in words; the keys of :func:`search_limits`.
LIMITS = {"faintest_source_AB": "faintest source searched (AB mag)", "continuum_snr_per_bin": "continuum S/N per bin of a spectrum without a line",
          "line_snr_two_angles": "line S/N, seen at two or more roll angles", "line_snr_secure": "line S/N above which it counts as secure",
          "line_snr_one_angle": "line S/N, only one roll angle covers it", "line_snr_star": "line S/N in a star of the catalog",
          "line_focus": "least share of a line's light on the source", "line_focus_weak": "the same for a line at two angles with S/N below 14", "line_crossing_light": "crossing light over the peak above which a line is rejected"}


def search_limits(entry: dict, element: str) -> dict[str, float]:
    """The limits that a field is searched with: its ``entry`` in slurm/fields.yaml and the constants of the line search.

    decision of 2026-12-24, on limits that change: "record them in the reduction report by default".
    """
    snr = re.search(r"--snr-min ([\d.]+)", entry[element])
    return {"faintest_source_AB": float(entry["maglim"]), "continuum_snr_per_bin": float(snr[1]) if snr else 0.0,
            "line_snr_two_angles": lines.SNR_TWO[element], "line_snr_secure": lines.SNR_SECURE[element], "line_snr_one_angle": lines.SNR_SINGLE[element], "line_focus": lines.FOCUS, "line_focus_weak": lines.FOCUS_WEAK, "line_snr_star": lines.SNR_STAR[element],
            "line_crossing_light": lines.CROSSED}


def limit_lines(new: dict[str, float], old: dict[str, float]) -> list[str]:
    """One change line for the limits that differ from the version before; limits that it did not record are left out."""
    diff = [f"{LIMITS[k]} {old[k]:g} to {v:g}" for k, v in new.items() if k in old and old[k] != v]
    return ["Limits: " + "; ".join(diff) + "."] if diff else []


def lines_for(written: dict[str, list[str]], commit: str, code: Path) -> dict[str, list[str]]:
    """The written change lines that may be used for a delivery extracted with ``commit``; ``code`` is the running checkout.

    The ``next`` lines describe the running code. EDF-S prism v3, older spectra measured again, once got a line about a selection that
    was never applied to it (2026-12-23).
    """
    mark = code / "COMMIT"
    same = mark.exists() and mark.read_text().strip() == commit
    return written if same else {k: v for k, v in written.items() if k != "next"}


def percentiles(v: list[float], digits: int) -> dict[str, float]:
    p = np.nanpercentile(np.asarray(v, float), [10, 50, 90])
    return {k: round(float(x), digits) for k, x in zip(("p10", "p50", "p90"), p, strict=True)}


def limits(path: Path, element: str) -> tuple[float, float, float] | None:
    """Exposure time (s), 5 sigma flux limit of an unresolved line (1e-18 erg/s/cm2) and continuum limit per bin (AB) of a spectrum."""
    with fits.open(path) as h:
        d, single, field = h["SPEC1D"].data, h["SINGLE"].data, str(h[0].header.get("FIELD", ""))
        w, e = np.asarray(d["wave"], float), np.asarray(d["err"], float)
        step, seconds = np.asarray(d["wave_hi"] - d["wave_lo"], float), float(np.nansum(single["exptime"]))
    near = (abs(w - AT[element]) < 400) & np.isfinite(e) & (e > 0)
    if near.sum() < 5:
        return None
    err, dw = float(np.median(e[near])), float(np.median(step[near]))
    fwhm = float(resolution.fwhm(element, AT[element], field))
    # matched filter of a Gaussian: variance err^2 dw 2 sqrt(pi) sigma
    line = 5 * err * np.sqrt(dw * 2 * np.sqrt(np.pi) * fwhm / 2.3548)
    return seconds, line * 1e18, float(-2.5 * np.log10(5 * err * AT[element] ** 2 / 2.99792458e18) - 48.6)


def lost_images(cfg: Config, t: Table, field: str) -> dict[str, dict]:
    """Images on disk that a release catalog covers but that have no product, per exposure, with the reason."""
    out: dict[str, dict] = {}
    for r in t:
        folder = cfg.product(str(r["stem"]))
        if (folder / "meta.json").exists() or (folder / "skip.json").exists() or sources.field_at(cfg, float(r["ra"]), float(r["dec"])) != field:
            continue
        e = str(r["exposure"])
        why = "reduction failed" if cfg.registration(e).exists() else "not aligned: too few stars"
        out.setdefault(e, {"images": 0, "why": why, "exptime_s": round(float(r["exptime"]))})["images"] += 1
    return out


def summarize(cfg: Config, folder: Path, field: str, element: str, version: str, area: tuple[float, float, float], written: dict | None = None, sample: int = 600,
              searched: dict[str, float] | None = None) -> dict:
    """Summary of a delivery directory; the percentiles are over ``sample`` random spectra; ``searched``: :func:`search_limits`."""
    s, m = Table.read(folder / "summary.fits"), None
    if (folder / "measured.fits").exists():
        m = Table.read(folder / "measured.fits")
    pick = np.random.default_rng(0).permutation(len(s))[:sample]
    got = [x for x in (limits(folder / f"{s['name'][i]}_{element}.fits", element) for i in pick) if x]
    seconds, line, depth = zip(*got, strict=True)
    whole = Table.read(cfg.index)
    t = index.used(whole)
    near = np.hypot((t["ra"] - area[0]) * np.cos(np.deg2rad(area[1])), t["dec"] - area[1]) < area[2] / 3600 + 0.15
    used: dict[str, set] = {}
    for r in t[near & (t["element"] == element)]:
        if (cfg.product(str(r["stem"])) / "meta.json").exists():
            used.setdefault(str(int(r["program"])), set()).add(str(r["exposure"]))
    lost = lost_images(cfg, t[near & (t["element"] == element)], field)
    at = AT[element] / 1e4
    offset, scatter, n = flux_offset(s)
    known = [*KNOWN[element]]
    if n >= 100 and abs(offset - 1) > 0.03:
        known.append(f"fluxes are {abs(100 * (1 - offset)):.0f}% {'below' if offset < 1 else 'above'} the photometry (median of {n:,} galaxies, scatter {100 * scatter:.0f}%)")
    out_of_use = {str(r["exposure"]): index.left_out(str(r["exposure"]), str(r["start"])) for r in whole
                  if r["element"] == element and np.hypot((r["ra"] - area[0]) * np.cos(np.deg2rad(area[1])), r["dec"] - area[1]) < area[2] / 3600 + 0.15}
    out_of_use = {k: v for k, v in out_of_use.items() if v}
    if out_of_use:
        known.append(f"{len(out_of_use)} exposures are left out because of drift, blur or wrong positions (left_out)")
    n_lost = sum(v["images"] for v in lost.values())
    if lost:
        known.append(f"{n_lost} detector images of {len(lost)} exposures are not used ({', '.join(sorted({v['why'] for v in lost.values()}))})")
    out = {"kind": "spectra", "field": field, "element": element, "version": version, "n_spectra": len(s), "n_with_line": int((s["n_credible"] > 0).sum()),
            "n_broad": int((np.asarray(m["bl_good"], bool) & (m["broad"] > 0)).sum()) if m is not None and "bl_good" in m.colnames else 0,
            "exptime_s": percentiles(seconds, 0), "line_limit_5sig": {"wave_um": at, **percentiles(line, 1)},
            "cont_depth_5sig_AB": {"wave_um": at, **percentiles(depth, 2)}, "wave_um": RANGE[element],
            "lsf_fwhm_A": [[w / 1e4, round(float(resolution.fwhm(element, w, field)), 1)] for w in (range(10000, 19001, 1500) if element == "grism" else range(7600, 18200, 800))],
            "programs": {p: len(x) for p, x in sorted(used.items())}, "percentiles_over": len(got), "flux_over_photometry": round(offset, 3) if n else None, "left_out": out_of_use, "lost": {"images": n_lost, "exposures": lost}, "known": known}
    if searched:
        out["limits"] = searched
        out["limits_text"] = {k: LIMITS[k] for k in searched}
    versions = sorted((p for p in folder.parent.glob(f"{field}_{element}_v*/SUMMARY.json") if p.parent != folder), key=lambda p: int(p.parent.name.split("_v")[-1]))
    versions = [p for p in versions if int(p.parent.name.split("_v")[-1]) < int(version.lstrip("v"))]
    out["changes"] = change_lines(f"{field}_{element}_{version}", out, json.loads(versions[-1].read_text()) if versions else None, written or {})
    return out
