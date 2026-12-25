"""Plots that show how good a delivery is, for the library on the Data quality page."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import matplotlib
import numpy as np
from astropy.table import Table
from scipy.optimize import isotonic_regression
from scipy.spatial import cKDTree

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import lines  # noqa: E402
from .config import Config  # noqa: E402
from .extract import in_band  # noqa: E402
from .profiles import PIXEL, RADII  # noqa: E402

log = logging.getLogger(__name__)
GROUP = "Spectra of each field"
REST = (6564.6, 5008.2)   # Halpha, [O III]
#: |dz| / (1 + z) of a right redshift. Right ones scatter by 0.0005 to 0.0011 in the grism and 0.002 to 0.004 in the prism, most for the largest
#: sources (COSMOS and EDF-N, 2026-12-24). In the grism 0.01 would also take [O III] 4960 for 5008 (0.0097) as right.
RIGHT = {"grism": 0.005, "prism": 0.01}
DETECTED = 6.5    # S/N of an earlier peak at the place of an added line from which on the added line is left out
REFERENCE = 5.0   # true S/N above which the lines count that a perfect finder would find
NIRSPEC, CATALOG = "NIRSpec, DJA grade 3", "release catalog"   # origins of known redshifts
SIZES = (0.0, 0.1, 0.3, 0.5, 9.0)   # arcsec, half-light radius of the profile (0: point source)


def column(t: Table, name: str) -> np.ndarray:
    return np.ma.filled(np.ma.asarray(t[name], float), np.nan) if name in t.colnames else np.full(len(t), np.nan)


def explained(wave: np.ndarray, z: np.ndarray, width: float = 0.05) -> np.ndarray:
    """Whether Halpha or [O III] at the photometric redshift lies at the line."""
    return np.min([abs(wave / r - 1 - z) / (1 + z) for r in REST], axis=0) < width


def flux_panel(ax: plt.Axes, t: Table) -> str:
    """Spectrum over photometry against magnitude: median and 16 to 84% range of galaxies and stars with little contamination."""
    ratio, mag, star = column(t, "flux_ratio"), column(t, "mag"), np.asarray(t["star"], bool)
    ok = np.isfinite(ratio) & (column(t, "contam") < 0.3) & (column(t, "snr") > 3)
    for k, color, name in ((ok & ~star, "tab:blue", "galaxies"), (ok & star, "tab:orange", "stars")):
        edges = np.arange(16, 25.1, 0.5)
        bins = [(0.5 * (a + b), np.percentile(ratio[m], [16, 50, 84])) for a, b in zip(edges[:-1], edges[1:], strict=True)
                if (m := k & (mag >= a) & (mag < b)).sum() >= 10]
        if bins:
            x, y = np.array([b[0] for b in bins]), np.array([b[1] for b in bins])
            ax.fill_between(x, y[:, 0], y[:, 2], color=color, alpha=0.2, lw=0)
            ax.plot(x, y[:, 1], "o-", color=color, ms=4, label=f"{name} ({k.sum():,})")
    ax.axhline(1, c="k", lw=0.8)
    ax.set(xlabel="magnitude (AB)", ylabel="spectrum / photometry", ylim=(0.4, 1.6), title="Flux scale")
    ax.legend(fontsize=8)
    k = ok & ~star
    return f"median flux of galaxies {np.median(ratio[k]):.2f} of the photometry" if k.any() else ""


def strong_line_in_range(z: np.ndarray, element: str) -> np.ndarray:
    """Whether Halpha or [O III] falls into the band: without one of them, no redshift can be expected."""
    return np.any([in_band(element, r * (1 + z)) for r in REST], axis=0)


def truths(t: Table, dja: Table | None = None) -> dict[str, np.ndarray]:
    """Known redshifts by origin (NaN: none): NIRSpec spectra that DJA graded 3, the reference in every field, and the ``z_spec`` of the release
    catalog for the other sources (ground-based in COSMOS), which is counted apart.

    ``dja``: table with ra, dec (deg), grade and z_best or z, matched within 0.3 arcsec. A column ``z_dja`` of the delivery serves as well.
    """
    known, nirspec = column(t, "z_spec"), column(t, "z_dja")
    if dja is not None:
        good = dja[column(dja, "grade") == 3]
        cosd = np.cos(np.deg2rad(np.median(t["dec"])))
        sep, i = cKDTree(np.column_stack((column(good, "ra") * cosd, column(good, "dec")))).query(np.column_stack((column(t, "ra") * cosd, column(t, "dec"))))
        nirspec = np.where(sep * 3600 < 0.3, column(good, "z_best" if "z_best" in good.colnames else "z")[i], np.nan)
    known, nirspec = (np.where(z > 0.01, z, np.nan) for z in (known, nirspec))   # stars and failed fits
    if not np.isfinite(nirspec).any():
        return {CATALOG: known}
    return {NIRSPEC: nirspec, CATALOG: np.where(np.isfinite(nirspec), np.nan, known)}


#: Vacuum wavelengths (A) at which a real line of a source with a known redshift may lie: [O II], Hbeta, [O III] twice, He I, [O I], Halpha, [S II],
#: [Ar III], [S III] twice, He I, Paschen gamma and beta. And how close (part of the wavelength) it has to be.
KNOWN = np.array([3728.8, 4862.7, 4960.3, 5008.2, 5877.2, 6302.0, 6564.6, 6725.0, 7137.8, 9071.0, 9533.2, 10833.0, 10941.0, 12821.6])
CLOSE = {"grism": 0.005, "prism": 0.012}


def real_share(wave: np.ndarray, known: np.ndarray, element: str) -> tuple[float, float]:
    """Part of the lines (and its error) that are real, by the known redshifts of their sources: those at a line of :data:`KNOWN`, less what shuffled
    redshifts give. Unlike the photo-z, this needs no comparison with brighter lines."""
    def at(z: np.ndarray) -> float:
        return float((abs(wave[:, None] / KNOWN / (1 + z[:, None]) - 1) < CLOSE[element]).any(axis=1).mean())
    rng, share = np.random.default_rng(0), at(known)
    chance = np.mean([at(rng.permutation(known)) for _ in range(40)])
    return (share - chance) / (1 - chance), float(np.sqrt(max(share * (1 - share), 0.01) / len(wave)) / (1 - chance))


def redshift_errors(t: Table, element: str, known: np.ndarray, name: str = "") -> tuple[np.ndarray, np.ndarray]:
    """dz / (1 + z) of the automatic redshifts, and the sources to count: a trusted line, a known redshift and a strong line in range."""
    z = column(t, name or ("z_prior" if np.isfinite(column(t, "z_prior")).any() else "z"))
    k = (np.asarray(t["n_credible"]) > 0) & np.isfinite(z) & np.isfinite(known)
    k[k] = strong_line_in_range(known[k], element)
    return (z - known) / (1 + known), k


def redshift_sizes(t: Table, element: str, known: np.ndarray) -> list[dict]:
    """Bias and scatter (half of the 16 to 84% range) of the right redshifts by size of the source."""
    dz, k = redshift_errors(t, element, known)
    size, rows = column(t, "size"), []
    for a, b in zip(SIZES[:-1], SIZES[1:], strict=True):
        m = k & (size >= a) & (size < b)
        r = m & (abs(dz) < RIGHT[element])
        if r.sum() >= 8:
            lo, mid, hi = np.percentile(dz[r], [16, 50, 84])
            rows.append({"from": a, "to": b, "known": int(m.sum()), "right": float(r.sum() / m.sum()), "bias": float(mid), "scatter": float((hi - lo) / 2)})
    return rows


def redshift_panel(ax: plt.Axes, t: Table, element: str, origin: str, known: np.ndarray) -> str:
    """Automatic redshift against known ones of one origin."""
    z = column(t, "z_prior" if np.isfinite(column(t, "z_prior")).any() else "z")
    dz, k = redshift_errors(t, element, known)
    right = k & (abs(dz) < RIGHT[element])
    top = max(3.0, float(np.percentile(known[k], 99)) + 0.5) if k.any() else 3.0
    ax.plot([0, top], [0, top], c="0.7", lw=0.8)
    ax.plot(known[k & ~right], z[k & ~right], ".", c="tab:red", ms=4, label=f"wrong ({(k & ~right).sum():,})")
    ax.plot(known[right], z[right], ".", c="tab:blue", ms=4, label=f"right ({right.sum():,})")
    ax.set(xlabel=f"known redshift ({origin})", ylabel="automatic redshift", xlim=(0, top), ylim=(0, top), title="Redshifts")
    if not k.any():
        ax.text(0.5, 0.5, "no known redshifts here", ha="center", transform=ax.transAxes)
        return ""
    ax.legend(fontsize=8)
    spread = ", ".join(f"{r['scatter']:.4f} ({r['from']:g} to {r['to']:g} arcsec)" for r in redshift_sizes(t, element, known))
    return (f"{origin}: {100 * right.sum() / k.sum():.0f}% of {k.sum():,} automatic redshifts right"
            + (f", scatter of dz / (1 + z) of the right ones by half-light radius {spread}" if spread else ""))


def checked_lines(t: Table, element: str, origin: str, known: np.ndarray) -> str:
    """How many of the strongest lines are real, in sources with a known redshift and Halpha or [O III] in the band."""
    wave = column(t, "line_wave")
    k = (np.asarray(t["n_credible"]) > 0) & np.isfinite(known) & np.isfinite(wave) & ~np.asarray(t["star"], bool)
    k[k] = strong_line_in_range(known[k], element)
    if k.sum() < 30:
        return ""
    share, error = real_share(wave[k], known[k], element)
    return f"{origin}: {100 * share:.0f} +- {100 * error:.0f}% of {k.sum():,} strongest lines real"


def numbers(folder: Path, dja: Table | None = None) -> dict[str, tuple[float, float, int]]:
    """The numbers that say whether one delivery is better than another: value, error, and whether more (+1) or less (-1) is better.

    Lines: ``real`` is the number of sources whose strongest line Halpha or [O III] at the photo-z explains more often than chance, an index
    for comparison. Redshifts: only sources with Halpha or [O III] in the band count; right means within :data:`RIGHT`. With the table
    ``dja`` (ra, dec, grade, z_best) those known from NIRSpec spectra of grade 3 are counted apart from those of the release catalog.
    :func:`romanspec.deliver.compared` compares them for two deliveries at a freeze.
    """
    t = Table.read(folder / "summary.fits")
    out: dict[str, tuple[float, float, int]] = {"spectra": (len(t), 0, 1)}
    lines, star, tier = np.asarray(t["n_credible"]) > 0, np.asarray(t["star"], bool), np.asarray(t["tier"]).astype(str)
    z, wave, rng = column(t, "z_phot"), column(t, "line_wave"), np.random.default_rng(0)
    for name, k in (("two angles", tier == "A"), ("one angle", tier == "B"), ("not suspect", column(t, "suspect").astype(int) & 3 == 0 if "suspect" in t.colnames else lines)):
        k = k & lines & (z > 0) & np.isfinite(wave) & ~star
        if k.sum() < 50:
            continue
        got = explained(wave[k], z[k]).mean()
        above = got - np.mean([explained(wave[k], rng.permutation(z[k])).mean() for _ in range(30)])
        err = np.sqrt(got * (1 - got) / k.sum())
        out |= {f"lines, {name}": (int(k.sum()), 0, 1), f"  photo-z above chance, {name}": (above, err, 1), f"  real, {name}": (above * k.sum(), err * k.sum(), 1)}
    ok = (column(t, "snr") > 5) & (column(t, "contam") < 0.3) & np.isfinite(column(t, "flux_ratio"))
    for name, k in (("galaxies", ok & ~star), ("stars", ok & star)):
        if k.sum() > 50:
            r = column(t, "flux_ratio")[k]
            scatter = 1.4826 * np.median(abs(r - np.median(r)))
            out |= {f"flux over photometry, {name}: distance from 1": (abs(np.median(r) - 1), 1.25 * scatter / np.sqrt(k.sum()), -1),
                    f"  scatter, {name}": (scatter, scatter / np.sqrt(k.sum()), -1)}
    element = folder.name.split("_")[1]
    for origin, known in truths(t, dja).items():
        for name, q in (("two angles", "A"), ("one angle", "B")):
            k = lines & (tier == q) & np.isfinite(known) & np.isfinite(wave) & ~star
            k[k] = strong_line_in_range(known[k], element)
            if k.sum() >= 30:
                out[f"strongest line is real, {name}, {origin}"] = (*real_share(wave[k], known[k], element), 1)
        for c in ("z", "z_prior"):
            dz, k = redshift_errors(t, element, known, c)
            if k.sum() > 30:
                good = k & (abs(dz) < RIGHT[element])
                right = good.sum() / k.sum()
                out[f"right redshifts, {c}, {origin}"] = (right, np.sqrt(right * (1 - right) / k.sum()), 1)
                if good.sum() > 30:
                    scatter = float(np.ptp(np.percentile(dz[good], [16, 84]))) / 2
                    out[f"  scatter, {c}, {origin}"] = (scatter, scatter / np.sqrt(good.sum()), -1)
    return out


def searched(dst: Path) -> str:
    """The limits that the delivery was searched with, as recorded in its ``SUMMARY.json``."""
    path = dst / "SUMMARY.json"
    s = json.loads(path.read_text()) if path.exists() else {}
    words = s.get("limits_text", {})
    return "; ".join(f"{words.get(k, k)} {v:g}" for k, v in (s.get("limits") or {}).items())


def line_panel(ax: plt.Axes, t: Table) -> str:
    """How often Halpha or [O III] at the photo-z explains the strongest line, against shuffled photo-z, by S/N of the line."""
    wave, z, snr, tier = column(t, "line_wave"), column(t, "z_phot"), column(t, "line_snr"), np.asarray(t["tier"]).astype(str)
    base = (np.asarray(t["n_credible"]) > 0) & (z > 0) & np.isfinite(wave) & ~np.asarray(t["star"], bool)
    rng, edges = np.random.default_rng(0), np.array([8, 10, 13, 18, 30, 60, 1000.0])
    for q, color, name in (("A", "tab:blue", "two or more roll angles"), ("B", "tab:orange", "one roll angle")):
        points = []
        for a, b in zip(edges[:-1], edges[1:], strict=True):
            k = base & (tier == q) & (snr >= a) & (snr < b)
            if k.sum() >= 40:
                got = explained(wave[k], z[k]).mean()
                chance = np.mean([explained(wave[k], rng.permutation(z[k])).mean() for _ in range(20)])
                points.append((np.sqrt(a * min(b, 100)), got - chance, np.sqrt(got * (1 - got) / k.sum())))
        if points:
            x, y, e = np.array(points).T
            ax.errorbar(x, y, e, fmt="o-", color=color, ms=4, label=f"{name} ({(base & (tier == q)).sum():,})")
    ax.axhline(0, c="k", lw=0.8)
    ax.set(xscale="log", xlabel="S/N of the strongest line", ylabel="agreement with photo-z above chance", ylim=(-0.05, 0.5), title="Lines explained by the photo-z")
    ax.legend(fontsize=8)
    return f"{int(base.sum()):,} galaxies with a trusted line"


def publish(fig: plt.Figure, folder: Path, kind: str, name: str, title: str, text: str, sample: str) -> Path:
    """Write a figure and its explanation into the library; those of older versions of the field are marked as such."""
    field, element, _ = name.split("_")
    fig.tight_layout()
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"{kind}_{name}.png"
    fig.savefig(out, dpi=90)
    plt.close(fig)
    for old in folder.glob(f"{kind}_{field}_{element}_v*.json"):
        entry = json.loads(old.read_text())
        old.write_text(json.dumps(entry | {"current": False}, indent=1))
    out.with_suffix(".json").write_text(json.dumps({"title": f"{field.upper()} {element}: {title}", "group": GROUP, "date": time.strftime("%Y-%m-%d"),
                                                    "reduction": name, "text": text, "sample": sample}, indent=1))
    log.info("%s: %s", out, sample)
    return out


def delivery(cfg: Config, dst: Path, dja: Table | None = None) -> Path:
    """The figure of one delivery. ``dja``: see :func:`truths`; by default the table that the configuration names as ``dja``, if it does."""
    _, element, _ = dst.name.split("_")
    t, limits_ = Table.read(dst / "summary.fits"), searched(dst)
    if dja is None and getattr(cfg, "dja", ""):
        dja = Table.read(cfg.dja)
    known = truths(t, dja)
    fig, ax = plt.subplots(1, 2 + len(known), figsize=(10 + 5 * len(known), 4.4))
    facts = [flux_panel(ax[0], t), *(redshift_panel(a, t, element, *x) for a, x in zip(ax[1:], known.items(), strict=False)), line_panel(ax[-1], t)]
    facts += [checked_lines(t, element, *x) for x in known.items()]
    return publish(fig, Path(cfg.plots) if cfg.plots else dst.parent / "plots", "spectra", dst.name, "flux scale, redshifts and lines",
                   "Left: flux of the spectra over the photometry (line: median, band: 16 to 84%); 1 is perfect. Middle: automatic against known redshifts, "
                   f"for sources with a trusted line and H-alpha or [O III] in the band; right means within {RIGHT[element]} (1 + z). The reference are NIRSpec spectra that the "
                   "DAWN JWST Archive graded 3; redshifts of the release catalog, ground-based in COSMOS, have a panel and a number of their own because more of them are wrong. "
                   "Right: how much more often than by chance H-alpha or [O III] at the photometric redshift explains the strongest line. Compare versions with it, "
                   "not levels of S/N: a faint line is more often another real line than these two, so the number falls towards low S/N even when all lines are "
                   "real. The part that is real is counted in sources with a known redshift: a line within 0.5% (grism) or 1.2% (prism) of one of 14 known "
                   "lines, less what chance gives."
                   + (f" Limits of the search: {limits_}." if limits_ else ""),
                   f"{len(t):,} spectra; " + "; ".join(x for x in facts if x) + ".")


def text(t: Table, name: str) -> np.ndarray:
    return np.ma.filled(np.ma.asarray(t[name]).astype(str), "")


def passed(t: Table, angles: int) -> np.ndarray:
    """Peaks (or added lines) that pass every test, whatever their S/N: seen at two or more roll angles, or (1) covered by one only."""
    return text(t, "failed") == ("one roll" if angles == 1 else "")


def trusted(t: Table, element: str) -> np.ndarray:
    """Peaks (or added lines) that pass the tests above the S/N limits now in use, which may be newer than the tables."""
    snr = column(t, "snr")
    return passed(t, 2) & (snr > lines.SNR_TWO[element]) | passed(t, 1) & (snr > lines.SNR_SINGLE[element])


def reached(flux: np.ndarray, found: np.ndarray, level: float) -> float:
    """Flux from which on the share of lines found is at least ``level`` (NaN: nowhere): rising curve through bins of 0.1 dex."""
    x = np.log10(flux)
    b = np.floor(x / 0.1).astype(int)
    bins = [k for k in np.unique(b) if (b == k).sum() >= 10]
    if len(bins) < 2:
        return np.nan
    n = np.array([(b == k).sum() for k in bins])
    share = isotonic_regression([found[b == k].mean() for k in bins], weights=n).x
    if share[-1] < level or share[0] > level:
        return np.nan
    share, mid = share + 1e-9 * np.arange(len(share)), np.array([x[b == k].mean() for k in bins])
    return float(10 ** np.interp(level, share, mid))


def slope(snr: np.ndarray, start: float = 12.0) -> float:
    """Slope a of the counts of lines, dN / dlog(S/N) = (S/N)^-a, from those above ``start``, where nearly all are found and real."""
    s = snr[snr > start]
    return float(len(s) / np.log(s / start).sum()) if len(s) >= 10 else 1.5


def tradeoff(peaks: Table, added: Table, angles: int, cuts: np.ndarray) -> dict[str, np.ndarray]:
    """What each S/N limit gives. ``real`` and ``flipped``: peaks above it that pass all tests; ``purity``: 1 - flipped / real; ``complete``: share found
    of all lines above :data:`REFERENCE`, the added ones weighted so that bright and faint ones are as frequent as in the data."""
    how, ok, snr = text(peaks, "how"), passed(peaks, angles), column(peaks, "snr")
    real, false = snr[(how == "real") & ok], snr[(how == "flipped") & ok]
    k = (column(added, "rolls") == 1 if angles == 1 else column(added, "rolls") > 1) & (column(added, "true_snr") > REFERENCE)
    w = np.where(k, column(added, "true_snr") ** -slope(snr[(how == "real") & passed(peaks, 2)]), 0)
    good = passed(added, angles)
    n, m = (np.array([(x > c).sum() for c in cuts]) for x in (real, false))
    return {"cut": cuts, "real": n, "flipped": m, "purity": np.where(n > 0, 1 - m / np.maximum(n, 1), np.nan),
            "complete": np.array([(w * (good & (column(added, "snr") > c))).sum() for c in cuts]) / max(w.sum(), 1e-99)}


#: Lines whose pairs count as a second line: Halpha, [O III], Hbeta, [O II], [S III].
PAIRS = (6564.6, 5008.2, 4862.7, 3728.8, 9533.2)


def supported(wave: float, z_phot: float, trusted: np.ndarray, width: float = 0.05, tolerance: float = 0.01) -> bool:
    """Whether something else speaks for a faint line: Halpha or [O III] at the photo-z lies within ``width`` (1 + z) of it, or the ratio of its
    wavelength to that of a ``trusted`` line of the same spectrum is that of two strong lines, within ``tolerance``."""
    if np.isfinite(z_phot) and z_phot > 0 and explained(np.array([wave]), np.array([z_phot]), width)[0]:
        return True
    return any(abs(wave / w * b / a - 1) < tolerance for w in trusted for a in PAIRS for b in PAIRS if a != b)


def support(found_in: Table, peaks: Table, low: float, high: float) -> dict[str, float]:
    """What :func:`supported` does to lines of galaxies at two or more roll angles that pass all tests with S/N between ``low`` and ``high``.

    A flipped line may have its support from the real trusted lines of the source too, as a false line in a real spectrum may. ``chance``: part of
    the real lines that have support when the photo-z are shuffled, thus what a false line of any kind has.
    """
    names, star = text(found_in, "name"), np.asarray(found_in["star"], bool)
    z = {n: v for n, v, s in zip(names, column(found_in, "z_phot"), star, strict=True) if not s and not n.startswith("blank")}
    name, how, snr, wave = text(peaks, "name"), text(peaks, "how"), column(peaks, "snr"), column(peaks, "wave")
    good = passed(peaks, 2) & np.isin(name, list(z)) & (how != "stack")
    here = np.flatnonzero(good & (snr > low) & (snr <= high))
    others: dict[str, list[int]] = {}
    for i in np.flatnonzero(good & (snr > low)):
        others.setdefault(name[i], []).append(i)

    def count(which: str, redshift: dict[str, float]) -> int:
        return sum(supported(wave[i], redshift[name[i]], np.array([wave[j] for j in others[name[i]] if j != i and (how[j] == "real" and snr[j] > high or how[j] == which)]))
                   for i in here if how[i] == which)
    rng, values = np.random.default_rng(0), np.array([z[name[i]] for i in here])
    shuffled = [count("real", z | dict(zip(name[here], rng.permutation(values), strict=True))) for _ in range(10)]
    n = {w: int((how[here] == w).sum()) for w in ("real", "flipped")}
    return {"real": n["real"], "flipped": n["flipped"], "real_supported": count("real", z), "flipped_supported": count("flipped", z),
            "chance": float(np.mean(shuffled) / max(n["real"], 1))}


def in_galaxies(added: Table) -> Table:
    """Added lines of galaxies, at places without a line before: neither stars nor empty positions."""
    return added[(column(added, "before") < DETECTED) & ~np.asarray(added["star"], bool) & ~np.char.startswith(text(added, "name").astype(str), "blank")]


def limits(added: Table, element: str) -> Table:
    """Flux (1e-17 erg/s/cm2) from which on half and 80% of the lines at two or more roll angles are found in galaxies: by width of the line, for all, by
    half-light radius (arcsec) and by thirds of the exposure time."""
    added = in_galaxies(added)
    size, t = RADII[np.asarray(added["kind"])] * PIXEL, column(added, "exptime")
    good = column(added, "rolls") > 1
    groups = [("all", good)] + [(f"radius {a:g} to {b:g}", good & (size >= a) & (size < b)) for a, b in zip(SIZES[:-1], SIZES[1:], strict=True)]
    cut = np.unique(np.percentile(t[good], [0, 33.3, 66.7, 100]))
    groups += [(f"exposure {a / 1000:.1f} to {b / 1000:.1f} ks", good & (t >= a) & (t <= b)) for a, b in zip(cut[:-1], cut[1:], strict=True)]
    rows = []
    for name, g in groups:
        for v in np.unique(added["velocity"]):
            k = g & (column(added, "velocity") == v)
            if k.sum() >= 100:
                half, most = (reached(column(added, "flux")[k], trusted(added, element)[k], q) * 1e17 for q in (0.5, 0.8))
                rows.append({"sample": name, "width_km_s": v, "lines": int(k.sum()), "flux_50": round(half, 1), "flux_80": round(most, 1)})
    return Table(rows=rows)


def losses(added: Table, element: str, low: float = 1.5, high: float = np.inf) -> dict[str, float]:
    """Why lines at two angles are not found although their true S/N is ``low`` to ``high`` times the limit: part of those lines lost by each test (one
    line may fail several), and in ``alone`` by this test only."""
    true = column(added, "true_snr") / lines.SNR_TWO[element]
    k = (column(added, "rolls") > 1) & (true > low) & (true <= high)
    failed, lost = text(added, "failed")[k], ~trusted(added, element)[k]
    out = {"lines": float(k.sum()), "lost": float(lost.mean()) if k.any() else np.nan}
    for name in sorted({x for f in failed[lost] for x in f.split(",") if x}):
        out[name] = float(np.mean([name in f.split(",") for f in failed] & lost))
        out[f"{name}, alone"] = float(np.mean((failed == name) & lost))
    return out | {"S/N too low": float((lost & (failed == "")).mean()) if k.any() else np.nan}


def finder(cfg: Config | None, name: str, found_in: Table, peaks: Table, added: Table, folder: str | None = None) -> Path:
    """Figure for the library from the tables of the authors' line-finder test: completeness against flux, purity against S/N, one against the other.

    ``name``: FIELD_ELEMENT_VERSION. Stars and empty positions are left out of the purity: absorption bands of cool stars turned over look like lines.
    """
    element = name.split("_")[1]
    blank = np.char.startswith(text(peaks, "name").astype(str), "blank")
    star = np.isin(text(peaks, "name"), text(found_in, "name")[np.asarray(found_in["star"], bool)])
    sky, galaxies = peaks[blank], peaks[~blank & ~star]
    new = in_galaxies(added)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    reaches, colors = [], ("tab:blue", "tab:green", "tab:orange")
    for v, color in zip(np.unique(new["velocity"]), colors, strict=False):
        k = (new["velocity"] == v) & (column(new, "rolls") > 1)
        x, got = np.log10(column(new, "flux")[k]), trusted(new, element)[k]
        edges = np.arange(np.floor(x.min() * 5) / 5, x.max() + 0.2, 0.2)
        points = [(10 ** (x[m].mean() + 17), got[m].mean(), np.sqrt(max(got[m].mean() * (1 - got[m].mean()), 0.01) / m.sum()))
                  for a, b in zip(edges[:-1], edges[1:], strict=True) if (m := (x >= a) & (x < b)).sum() >= 10]
        if len(points) < 2:
            continue
        label = "narrow" if v < 500 else f"{v:,.0f} km/s"
        ax[0].errorbar(*np.array(points).T, fmt="o-", ms=4, color=color, label=f"{label} ({k.sum():,})")
        reach = [(q, reached(column(new, "flux")[k], got, q)) for q in (0.5, 0.8)]
        reaches.append(f"{label} " + " and ".join(f"{f * 1e17:.0f} ({100 * q:.0f}%)" if np.isfinite(f) else f"not reached ({100 * q:.0f}%)" for q, f in reach))
    for q in (0.5, 0.8):
        ax[0].axhline(q, c="0.7", lw=0.8, ls=":")
    ax[0].set(xscale="log", xlabel="flux of the added line ($10^{-17}$ erg/s/cm$^2$)", ylabel="share found", ylim=(0, 1.02), title="Added lines, two or more roll angles")
    ax[0].set_xticks([1, 2, 5, 10, 20, 50, 100], ["1", "2", "5", "10", "20", "50", "100"])
    ax[0].minorticks_off()
    ax[0].legend(fontsize=8, title="line width (lines added)", title_fontsize=8)
    edges, facts = np.array([5, 6, 7, 8, 10, 12, 16, 25, 60.0]), []
    names = text(found_in, "name").astype(str)
    empty = int(np.char.startswith(names, "blank").sum())
    sources = len(names) - empty - int((np.asarray(found_in["star"], bool) & ~np.char.startswith(names, "blank")).sum())
    for angles, color, label, limit in ((2, "tab:blue", "two or more roll angles", lines.SNR_TWO[element]), (1, "tab:orange", "one roll angle", lines.SNR_SINGLE[element])):
        ok, how, snr = passed(galaxies, angles), text(galaxies, "how"), column(galaxies, "snr")
        points = []
        for a, b in zip(edges[:-1], edges[1:], strict=True):
            n, m = ((ok & (how == h) & (snr >= a) & (snr < b)).sum() for h in ("real", "flipped"))
            if n >= 15:
                points.append((np.sqrt(a * b), 1 - m / n, np.sqrt(max(m, 1) * (1 + m / n)) / n))
        if len(points) < 2:
            continue
        ax[1].errorbar(*np.array(points).T, fmt="o-", ms=4, color=color, label=f"{label}: part of the lines that is not noise")
        k = (column(new, "rolls") > 1) if angles == 2 else (column(new, "rolls") == 1)
        x, got = column(new, "true_snr")[k], passed(new, angles)[k]
        share = [(np.sqrt(a * b), got[m].mean()) for a, b in zip(edges[:-1], edges[1:], strict=True) if (m := (x >= a) & (x < b)).sum() >= 15]
        if share:
            ax[1].plot(*np.array(share).T, "--", color=color, lw=1, label=f"{label}: added lines that pass the tests")
        ax[1].axvline(limit, color=color, lw=0.8, ls=":")
        cuts = np.unique(np.r_[np.arange(5, 13, 0.25), np.arange(13, 26, 1.0), limit])
        c = tradeoff(galaxies, new, angles, cuts)
        use = c["real"] >= 30
        ax[2].plot(c["complete"][use], c["purity"][use], "-", color=color, label=label)
        for q in (6, 7, 8, 10, 12, 16):
            if q in cuts[use]:
                i = int(np.flatnonzero(cuts == q)[0])
                ax[2].plot(c["complete"][i], c["purity"][i], "o", ms=4, color=color)
                ax[2].annotate(f"{q}", (c["complete"][i], c["purity"][i]), xytext=(4, 4), textcoords="offset points", fontsize=8, color=color)
        i = int(np.flatnonzero(cuts == limit)[0])
        ax[2].plot(c["complete"][i], c["purity"][i], "s", ms=10, mfc="none", color=color)
        facts.append(f"{label}, S/N above {limit:g}: {c['real'][i]:,} lines, {100 * c['purity'][i]:.0f}% not noise, {100 * c['complete'][i]:.0f}% of the lines above true S/N {REFERENCE:g} found")
    ax[1].set(xscale="log", xlabel="S/N of the line", ylabel="share", ylim=(0, 1.05), title="Lines that are not noise, and lines found")
    ax[1].set_xticks([5, 6, 8, 10, 15, 25, 50], ["5", "6", "8", "10", "15", "25", "50"])
    ax[1].minorticks_off()
    ax[1].legend(fontsize=7, loc="best")
    ax[2].set(xlabel=f"share found of the lines above true S/N {REFERENCE:g}", ylabel="part of the lines that is not noise", title="Which S/N limit (number: limit, square: in use)")
    ax[2].set_ylim(0.7, 1.02)
    ax[2].legend(fontsize=8, loc="lower left")
    if empty:
        facts.append(f"empty positions with a trusted line: {len(np.unique(text(sky, 'name')[(text(sky, 'how') == 'real') & trusted(sky, element)]))} of {empty:,}")
    target = Path(folder) if folder else Path(cfg.plots)
    return publish(fig, target, "finder", name, "how many lines are found, and how many are noise",
                   "Left: emission lines of known flux and width were added to the detector images at the place of catalog sources, with their size; the curves "
                   "give the share that the line search then finds with all its tests. Middle: the same search on spectra turned upside down "
                   "gives the number of noise peaks that pass; solid: part of the lines in the true spectra that this leaves, by S/N; dashed: added lines that pass the "
                   "tests; dotted: the limits in use. Right: both together for each S/N limit. Up is cleaner, right is more complete; the best limit is where the "
                   "curve turns down. The upside-down spectra hold the noise, but not the light of neighbors, which only adds: the number of empty positions "
                   "of the sky with a trusted line tells about that. How many lines are real can be tested only in sources with a known redshift.",
                   f"{sources:,} galaxies to the magnitude limit of the search, {len(new):,} added lines. Flux limits in 1e-17 erg/s/cm2: {'; '.join(reaches)}. " + "; ".join(facts) + ".")
