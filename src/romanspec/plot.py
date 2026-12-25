"""Quicklook of a combined spectrum: 2D on top, 1D below with errors, contamination and catalog photometry."""
from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib
import numpy as np
from astropy.io import fits

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .extract import HALF2D, Spectrum, in_band, roll_groups

LINES = {"[O II]": 3728.5, "[Ne III]": 3869.9, "Hδ": 4102.9, "Hγ": 4341.7, "Hβ": 4862.7, "[O III]": 5008.2, "Hα": 6564.6,
         "[S II]": 6725.5, "[S III]": 9533.2, "He I": 10833.3, "Paβ": 12821.6, "Mg II": 2799.1}


def _save(fig: plt.Figure, path: Path, dpi: int) -> None:
    """Write a new file and rename it: a delivery holds a hard link to the old one, which must keep its content."""
    part = path.with_name(f".part_{path.name}")
    fig.savefig(part, dpi=dpi)
    part.rename(path)


def quicklook(spec: Spectrum, path: Path, title: str = "", photometry: tuple[np.ndarray, np.ndarray] | None = None,
              z: float | None = None) -> None:
    """Save the figure. ``photometry``: pivot wavelength (A) and f_lambda (erg/s/cm2/A)."""
    fig, (a, b) = plt.subplots(2, 1, figsize=(12, 5.6), height_ratios=[1, 2.6], sharex=True, layout="constrained")
    e = spec.edges / 1e4
    im = spec.image.T
    v = np.nanpercentile(im[:, in_band(spec.element, spec.wave)], 99) if np.isfinite(im).any() else 1
    a.pcolormesh(e, np.arange(-HALF2D - 0.5, HALF2D + 1), np.ma.masked_invalid(im), cmap="gray_r", vmin=-0.25 * v, vmax=v,
                 rasterized=True)
    a.set_ylabel("Offset (px)")
    f = spec.flux * 1e18
    ok = np.isfinite(f) & in_band(spec.element, spec.wave)
    b.stairs(np.where(np.isfinite(spec.contam), spec.contam * 1e18, 0), e, color="tab:orange", lw=0.8, alpha=0.8,
             label="contamination model (subtracted)")
    b.fill_between(spec.wave / 1e4, f - spec.err * 1e18, f + spec.err * 1e18, step="mid", color="tab:blue", alpha=0.25, lw=0)
    b.stairs(f, e, color="tab:blue", lw=0.9, label=f"{spec.element}, {spec.info['n_exposures']} exposures")
    top = np.nanpercentile(f[ok], 99.7) * 1.35 if ok.any() else 1
    if photometry is not None:
        w, p = photometry
        k = (w > spec.edges[0] - 600) & (w < spec.edges[-1] + 600) & np.isfinite(p)
        b.plot(w[k] / 1e4, p[k] * 1e18, "s", ms=8, mfc="none", mec="crimson", mew=1.6, label="Roman photometry")
        top = max(top, 1.25 * np.nanmax(p[k] * 1e18)) if k.any() else top
    if z is not None:
        for name, w in LINES.items():
            if spec.edges[0] < w * (1 + z) < spec.edges[-1]:
                b.axvline(w * (1 + z) / 1e4, color="0.6", lw=0.7, ls=":")
                b.text(w * (1 + z) / 1e4, 0.98, name, transform=b.get_xaxis_transform(), rotation=90, va="top", ha="right", fontsize=8)
    b.axhline(0, color="0.5", lw=0.6)
    b.set(xlim=(e[0], e[-1]), ylim=(-0.12 * top, top), xlabel="Observed wavelength (µm)",
          ylabel=r"$f_\lambda$ ($10^{-18}$ erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$)")
    b.legend(fontsize=8, loc="upper right", ncols=3)
    a.set_title(f"{title}   RA {spec.ra:.5f}  Dec {spec.dec:.5f}   median S/N per bin {spec.snr:.1f}", fontsize=10)
    path.parent.mkdir(parents=True, exist_ok=True)
    _save(fig, path, 110)
    plt.close(fig)


def _on_grid(wave: np.ndarray, row: np.ndarray, native: np.ndarray, step: float) -> np.ndarray:
    """One exposure's column on the output bins; NaN where it has no data within ``step`` Angstrom."""
    ok = np.isfinite(native) & np.isfinite(row)
    if ok.sum() < 2:
        return np.full(len(wave), np.nan)
    o = np.argsort(native[ok])
    w, v = native[ok][o], row[ok][o]
    near = w[np.clip(np.rint(np.interp(wave, w, np.arange(len(w)))).astype(int), 0, len(w) - 1)]
    return np.where(abs(near - wave) < step, np.interp(wave, w, v), np.nan)


def rolls(spectrum: Path, path: Path, average: int = 8, dpi: int = 80) -> None:
    """Diagnostic figure of one extracted file: 2D and 1D per position angle, then every exposure as a strip.

    Contamination that the model missed shows up as light at one position angle only, or in some of the exposures.
    """
    with fits.open(spectrum) as h:
        one, s, cube, head = h["SPEC1D"].data, h["SINGLE"].data, np.asarray(h["SINGLE2D"].data, float), h[0].header
        element = head["ELEMENT"]
        n = average if element == "grism" else 2
        width = np.asarray(one["wave_hi"] - one["wave_lo"], float)
        wave = 0.5 * np.asarray(one["wave_lo"] + one["wave_hi"], float)
        pa, noise = np.asarray(s["pa"], float), np.asarray(s["noise"], float)
        single = np.array([[_on_grid(wave, np.asarray(s[c][k], float), np.asarray(s["wave"][k], float), 2 * width.max())
                            for c in ("flux", "err", "contam")] for k in range(len(s))])
        names = [f"{str(e).split('_wfi')[1][:2]} {p:.0f}°" for e, p in zip(s["exposure"], pa, strict=True)]
    band = in_band(element, wave)
    group = roll_groups(pa)
    groups = sorted(set(group))
    edge = np.append(wave - width / 2, wave[-1] + width[-1] / 2) / 1e4
    strip = 0.27 * len(pa)
    fig, ax = plt.subplots(2 * len(groups) + 1, 1, figsize=(14, 3.4 * len(groups) + 1.2 * strip + 1), layout="constrained", sharex=True,
                           height_ratios=[1, 2.3] * len(groups) + [strip])
    m = len(wave) // n * n
    x = wave[:m].reshape(-1, n).mean(1) / 1e4
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for i, g in enumerate(groups):
            k = np.flatnonzero(group == g)
            w2 = np.nan_to_num(np.where(np.isfinite(cube[k]), 1 / noise[k][:, None, :] ** 2, 0), posinf=0)
            im = (np.nan_to_num(cube[k]) * w2).sum(0) / w2.sum(0)
            f, e, c = single[k].transpose(1, 0, 2)
            iv = np.where(np.isfinite(f) & (e > 0), 1 / e**2, 0)
            contam = (np.nan_to_num(c) * iv).sum(0) / iv.sum(0)
            a, b = (np.where(iv > 0, v, 0)[:, :m].reshape(len(k), -1, n).sum((0, 2)) for v in (np.nan_to_num(f) * iv, iv))
            y, u = a / b * 1e18, b**-0.5 * 1e18
            v = np.nanpercentile(im[:, band], [5, 99]) if np.isfinite(im[:, band]).any() else (0, 1)
            top, low = ax[2 * i], ax[2 * i + 1]
            top.pcolormesh(edge, np.arange(-HALF2D - 0.5, HALF2D + 1), np.ma.masked_invalid(im), cmap="gray_r", vmin=v[0], vmax=v[1], rasterized=True)
            top.set_ylabel("px")
            top.set_title(f"PA {np.median(pa[k]):.1f}°, {len(k)} exposures", fontsize=10)
            low.fill_between(x, y - u, y + u, step="mid", alpha=0.25, lw=0)
            low.step(x, y, where="mid", lw=1, label=f"flux, {n} bins averaged")
            low.plot(wave / 1e4, contam * 1e18, "C1", lw=0.8, label="contamination model (subtracted)")
            q = np.isfinite(y) & in_band(element, x * 1e4)
            if q.any():
                low.set_ylim(min(-0.5, 1.2 * np.percentile(y[q], 2)), max(1.4 * np.percentile(y[q], 98), 1))
            low.axhline(0, color="0.5", lw=0.6)
            low.set_ylabel(r"$10^{-18}$ cgs/Å")
            low.legend(fontsize=8, ncols=2, loc="upper right")
        order = np.argsort(pa, kind="stable")
        gap = np.full((2, len(wave)), np.nan)
        strips = np.concatenate([np.concatenate([cube[k][HALF2D - 6:HALF2D + 7], gap]) for k in order])
        v = np.nanpercentile(strips[:, band], [5, 99]) if np.isfinite(strips[:, band]).any() else (0, 1)
    last = ax[-1]
    last.pcolormesh(edge, np.arange(len(strips) + 1), np.ma.masked_invalid(strips), cmap="gray_r", vmin=v[0], vmax=v[1], rasterized=True)
    last.set_ylim(len(strips), 0)
    last.set_yticks(np.arange(len(order)) * 15 + 6.5, [names[k] for k in order], fontsize=7)
    last.set_title("each exposure (detector, PA), contamination subtracted, 13 px high", fontsize=10)
    last.set(xlabel="Observed wavelength (µm)", xlim=(1.0, 1.92) if element == "grism" else (0.76, 1.8))
    fig.suptitle(f"{head['TARGET']}   {element}   RA {head['RA']:.5f}  Dec {head['DEC']:.5f}", fontsize=11)
    path.parent.mkdir(parents=True, exist_ok=True)
    _save(fig, path, dpi)
    plt.close(fig)


def line_fits(spectrum: Path, path: Path, dpi: int = 80) -> bool:
    """Decomposition of Halpha and Hbeta + [O III] from the LINEFIT extension; False when the file has none."""
    from .lines import flatten
    with fits.open(spectrum) as h:
        if "LINEFIT" not in h:
            return False
        t, one, head = h["LINEFIT"].data, h["SPEC1D"].data, h[0].header
        wave = 0.5 * np.asarray(one["wave_lo"] + one["wave_hi"], float)
        flux, err, _ = flatten(wave, np.asarray(one["flux"], float), np.asarray(one["err"], float), head["ELEMENT"])
        rows = [r for r in t if r["best"]]
        fig, ax = plt.subplots(2, len(rows), figsize=(7.5 * len(rows), 5.6), layout="constrained", squeeze=False, height_ratios=[3, 1], sharex="col")
        for j, r in enumerate(rows):
            m = np.isfinite(r["total"])
            x, y, e = wave[m] / 1e4, flux[m] * 1e18, err[m] * 1e18
            a, b = ax[0, j], ax[1, j]
            a.fill_between(x, y - e, y + e, step="mid", color="0.85", lw=0)
            a.step(x, y, where="mid", c="k", lw=0.9)
            a.plot(x, r["narrow"][m] + r["continuum"][m], c="tab:blue", lw=1.2, label=f"narrow, FWHM {r['fwhm_narrow']:.0f} km/s" if np.nanmax(r["narrow"]) > 0 else None)
            if np.nanmax(r["broad"]) > 0:
                wide = r["fwhm_broad"] if np.isfinite(r["fwhm_broad"]) else r["fwhm_narrow"]
                a.plot(x, r["broad"][m] + r["continuum"][m], c="tab:orange", lw=1.5, label=f"broad, FWHM {wide:.0f} km/s")
            a.plot(x, r["total"][m], c="tab:red", lw=1.3, label="total")
            others = ", ".join(f"{o['model']} {o['bic'] - r['bic']:+.0f}" for o in t if o["line"] == r["line"] and o["model"] != r["model"])
            a.set_title(f"{'Hα + [N II]' if r['line'] == 'ha' else 'Hβ + [O III]'}: {r['model']}   ΔBIC of the others: {others}", fontsize=9)
            a.legend(fontsize=8)
            b.step(x, (y - r["total"][m]) / e, where="mid", c="0.3", lw=0.8)
            b.axhline(0, c="tab:red", lw=0.8)
            b.set(ylim=(-5, 5), ylabel="residual / σ", xlabel="Observed wavelength (µm)")
        ax[0, 0].set_ylabel(r"continuum-filtered $f_\lambda$ ($10^{-18}$ cgs/Å)")
        fig.suptitle(f"{head['TARGET']}   z = {rows[0]['z']:.4f}", fontsize=11)
        path.parent.mkdir(parents=True, exist_ok=True)
        _save(fig, path, dpi)
        plt.close(fig)
    return True
