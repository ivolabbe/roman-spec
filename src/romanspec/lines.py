"""Blind search for emission lines in a combined spectrum, with tests that residual contamination usually fails."""
from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass

import numpy as np
from scipy.ndimage import maximum_filter1d, median_filter

from .extract import HALF2D, Spectrum, in_band
from .profiles import RADII

# Cuts set on 1751 blank positions and 12377 sources of A3128 (2026-12-23): 0.17% of blank positions keep a line against 6.2% of
# the sources, so about 3% of the lines are expected to be false; 47 of the 57 Halpha lines found in an independent list of H-alpha emitters in EDF-N stay.
#: Part of the continuum that is added in quadrature to the error of every bin of the filtered spectrum: the search for lines and redshifts.
FLOOR = 0.03
#: The same for the fits of line fluxes and widths. With 3% the fits of bright sources had a chi2 per bin of 0.3, and every difference in BIC
#: was divided by 1 + (0.03 S/N)^2: by 10 at a continuum S/N of 100. A continuum error that is smooth over a line complex is taken up by the
#: continuum term of the fit; counted as noise of every bin it only weakened the test for broad lines where they can be seen (Ivo, 2026-12-25).
FIT_FLOOR = 0.01
SNR_MIN = 6.5       # detection
#: Resolving power (wavelength over FWHM) of the stacked prism spectra against wavelength (A), measured on [O III] of 200 compact
#: emitters in PFAC and EDF-S (2026-12-23), good to about 10%: 2.2 bins at 0.9 um, 2.8 at 1.5 um; the ends keep the width in bins.
#: PFAC is about 15% sharper than EDF-S, single exposures 15 to 25% sharper than the stack.
PRISM_R = ([7600, 8000, 9000, 10500, 11700, 13200, 15000, 16300, 18000], [171, 154, 124, 97, 88, 69, 65, 69, 74])
SNR_QUICK = 6.0     # quick 1D search that decides whether a source gets a full extraction (--lines-only)
SNR_QUICK_SINGLE = 9.0   # the same where only one roll covers the line
SNR_ROLL = 2.5
#: Credible, seen at two rolls. Real by known redshifts (NIRSpec, EDF-N grism, 2026-12-24): 0.94 of the lines above 8, 0.89 +- 0.04 at S/N 6.5 to 8;
#: the limit was 8 until then (changed by decision; test grism-line-limit). The agreement with the photo-z cannot compare levels of
#: S/N: it knows only Halpha and [O III], half of the faint lines.
SNR_TWO = {"grism": 6.5, "prism": 7.0}
SNR_SECURE = {"grism": 8.0, "prism": 8.0}   # below: marked as less secure (`suspect` 8)
#: The same for a star of the catalog. Next to its absorption lines (1.14 and 1.50 um in the grism) the continuum looks like a line: 161 of the 168
#: false lines at S/N 7 to 10 in sources with continuum were in stars.
SNR_STAR = {"grism": 10.0, "prism": 7.0}
#: Credible, only one roll covers the line. COSMOS, known redshifts (2026-12-24): prism 0.92 +- 0.05 of 53 real at S/N 8 to 14; grism 0.45 +- 0.13 at 7 to 8.
SNR_SINGLE = {"grism": 12.0, "prism": 8.0}
#: A line at two or more rolls: at least two show it (S/N), and no roll that is deep enough to show it (expected S/N) misses it (part of
#: the mean flux). Until 2026-12-23 every roll had to show it at S/N 3: one more shallow roll then removed good lines, and EDF-N prism
#: lost 38% of its line sources when its exposure time doubled. Empty positions: 0 of 1156 (prism) and 0 of 637 (grism) pass, as before.
ROLL_SHOWS, ROLL_DEEP, ROLL_MISS = 3.0, 5.0, 0.4
#: Bins of the running median under the lines. Narrower than the 93 and 25 of before: what that removes agrees with photo-z a third as
#: often as the other lines do, and the broad-line candidates stay; 35 and 13 bins would remove those too (2026-12-23).
WINDOW = {"grism": 55, "prism": 17}
#: The running median at the ends of the band: the spectrum mirrored. Until 2026-12-25 the last bin was repeated ("nearest"), so that one noisy bin set
#: the level of the last half window. 5,702 grism and 7,463 prism sources with known redshifts: 16% and 8% more real lines at the ends, fewer false ones,
#: the same lines in between; in white noise 2 of 56 false peaks lie at the ends, before 110 of 164 (docs/resolution.md, "The ends of the band").
ENDS = "mirror"
#: Least focus of a line (light within the source's width over the light within 8 px), and that of a line at two rolls below FOCUS_SNR: the test at 0.55
#: failed 30% of the injected lines near the limit; between 0.45 and 0.55 0.91 +- 0.04 of 51 are real (EDF-N grism, NIRSpec), as of the others.
FOCUS, FOCUS_WEAK, FOCUS_SNR = 0.55, 0.45, 14.0
#: A line is suspected of contamination (`suspect`) when the light removed across the trace, or the change of the contamination model,
#: within two line widths is this part of its peak. It stays in the tables: the flag asks for a look at the 2D spectrum (decision of 2026-12-23).
#: 12,506 spectra of A3128: Halpha or [O III] at the photo-z explain a line 0.34 more often than chance where the removed light is below 0.1
#: of the peak, 0.22 up to 0.2, 0.14 up to 0.35 and 0.03 +- 0.05 above; there the line is rejected.
CROSSING, STEP, CROSSED = 0.2, 0.3, 0.35
OFFSET = 1.3        # px
CONTRAST = 0.10
WIDTHS = {"grism": (1.3, 2.5, 5.0, 9.0), "prism": (1.1, 1.8, 3.0)}   # Gaussian sigma of the filters, output bins
#: Half-response limits (Angstrom) of the Roman bands, by pivot wavelength.
BANDS = {8690: (7600, 9770), 10600: (9270, 11920), 12930: (11310, 14540), 14640: (9270, 20000), 15770: (13800, 17740), 18420: (16830, 20000)}


@dataclass
class Line:
    """One detected peak; ``credible`` when it passes every test."""

    wave: float          # Angstrom
    snr: float
    flux: float          # erg/s/cm2
    flux_err: float
    sigma: float         # width of the best filter, bins
    contrast: float      # peak over continuum
    rolls: int           # roll angles that cover the line
    roll_snr: float      # lowest S/N among the rolls
    roll_ratio: float    # lowest over highest flux among the rolls
    offset: float        # px, centroid across the dispersion
    shift: float         # bins, difference of the line centroid between the rolls
    focus: float         # light within the source's width over the light within 8 px, across the dispersion
    contam_step: float   # change of the contamination model across the line over the line peak
    crossing: float = 0.0   # light removed across the trace near the line, over the line peak
    suspect: int = 0     # sum of: 1 light that crosses the trace, 2 the model of a neighbor or an arc changes there, 4 no second roll to confirm, 8 low S/N: more often false
    credible: bool = False
    tier: str = ""       # A: seen at two rolls; B: only one roll covers it, all other tests passed
    failed: str = ""


def continuum(flux: np.ndarray, ok: np.ndarray, mask: np.ndarray, size: int) -> np.ndarray:
    """Running median over the unmasked bins, interpolated under the masked ones."""
    use = ok & ~mask
    x = np.flatnonzero(use)
    if len(x) < 10:
        return np.zeros(len(flux))
    return np.interp(np.arange(len(flux)), x, median_filter(flux[x], size, mode=ENDS))


def flatten(wave: np.ndarray, flux: np.ndarray, err: np.ndarray, element: str, floor: float = FLOOR) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Continuum-filtered spectrum: flux minus a running median with the lines masked, errors, and that median.

    ``floor``: part of the continuum in the error that is returned. The mask of the lines always counts :data:`FLOOR`, so the filtered
    flux is the same for every ``floor``: with 1% in the mask, more than half of the bins of a bright source counted as line, the mask gave
    up, and the filter took a part of the broad lines for continuum (14 of 20 broad lines that the grism confirms were lost, 2026-12-25).

    The median spans about 1000 A, so everything smoother than a line goes: the source's continuum and the residual
    contamination. Where the filtered spectrum still scatters more than its errors (steps and ripples of neighbors' traces),
    the errors are scaled to the local scatter, so that these parts cannot pass for lines.
    """
    ok = np.isfinite(flux) & (err > 0) & in_band(element, wave)
    size = 93 if element == "grism" else 25
    f, mask = np.where(ok, flux, 0), np.zeros(len(flux), bool)
    cont = continuum(f, ok, mask, size)
    for _ in range(4):
        iv = np.where(ok, 1 / (np.where(ok, err, 1) ** 2 + (FLOOR * cont) ** 2), 0)   # not `floor`: see the docstring
        mask = np.zeros(len(flux), bool)
        for s in WIDTHS[element]:
            a, e = _filter(f - cont, iv, s)
            hit = np.flatnonzero(a > 6 * e)
            for i in hit:
                mask[max(0, i - int(3 * s) - 1):i + int(3 * s) + 2] = True
        if mask[ok].mean() > 0.5:
            mask[:] = False
        cont = continuum(f, ok, mask, size)
    left = np.where(ok, flux - cont, np.nan)
    total = np.hypot(err, floor * cont)
    pull = np.where(ok & ~mask, abs(left / total), np.nan)
    half = size // 3
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        rough = np.array([1.4826 * np.nanmedian(pull[max(0, i - half):i + half + 1]) for i in range(len(pull))])
    rough = np.where(np.isfinite(rough), rough, 1)
    return left, np.where(ok, total * np.maximum(rough, 1), np.nan), cont


def _filter(r: np.ndarray, iv: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Matched-filter amplitude (unit-sum kernel, so summed over bins) and its error at every bin."""
    n = int(np.ceil(4 * sigma))
    k = np.exp(-0.5 * (np.arange(-n, n + 1) / sigma) ** 2)
    k /= k.sum()
    num, den = np.convolve(r * iv, k, "same"), np.convolve(iv, k**2, "same")
    full = np.convolve(np.ones(len(iv)), k**2, "same")
    seen = np.convolve((iv > 0).astype(float), k**2, "same") > 0.7 * full
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(seen, num / den, 0.0), np.where(seen, den**-0.5, np.inf)


def _across(spec: Spectrum, i: int, half: int) -> tuple[float, bool, float]:
    """Line in the 2D spectrum: centroid (px), whether it peaks on the source, and its concentration."""
    im = spec.image
    on = np.nanmean(im[max(0, i - half):i + half + 1], axis=0)
    side = np.concatenate((im[max(0, i - 6 * half - 6):max(0, i - 3 * half - 2)], im[i + 3 * half + 3:i + 6 * half + 7]))
    p = np.nan_to_num(on - (np.nanmedian(side, axis=0) if len(side) else 0))
    x = np.arange(-HALF2D, HALF2D + 1)
    p = p - np.median(p[abs(x) > 8])
    smooth = np.convolve(p, np.ones(3) / 3, "same")
    near = abs(x) <= 4
    w = np.maximum(p[near], 0)
    cen = float((w * x[near]).sum() / w.sum()) if w.sum() > 0 else np.nan
    core = abs(x) <= 2.5 + 1.2 * RADII[spec.info.get("kind", 0)]
    wide = abs(x) <= max(8.0, 1.5 * x[core].max())
    focus = float(p[core].sum() / max(np.abs(p[wide]).sum(), 1e-30))
    return cen, abs(x[int(np.argmax(smooth))]) <= 2, focus


def peak_snr(num: np.ndarray, weight: np.ndarray, ok: np.ndarray, element: str) -> float:
    """Highest S/N of a line that every roll angle supports, from weighted sums and weights ``[roll, bin]``.

    A peak is dropped where a roll deep enough to show it (expected above twice :data:`SNR_ROLL`) does not; where only one
    roll covers it, its S/N is scaled so that the threshold for tier B lines applies. Contamination seldom repeats at two rolls.
    """
    n, w = num.sum(0), weight.sum(0)
    good = ok & (w > 0)
    if good.sum() < 60:
        return 0.0
    f = np.where(good, n / np.where(good, w, 1), 0)
    x = np.flatnonzero(good)
    size = 93 if element == "grism" else 25
    cont = np.interp(np.arange(len(f)), x, median_filter(f[x], size, mode=ENDS))
    iv = np.where(good, 1 / (1 / np.where(good, w, 1) + (FLOOR * cont) ** 2), 0)
    each = []
    for a, b in zip(num, weight, strict=True):
        use = ok & (b > 0)
        g = np.where(use, a / np.where(use, b, 1), 0)
        xg = np.flatnonzero(use)
        base = np.interp(np.arange(len(g)), xg, median_filter(g[xg], size, mode=ENDS)) if len(xg) > size else 0 * g
        each.append((g - base, np.where(use, b, 0)))
    best = 0.0
    for s in WIDTHS[element]:
        amp, err = _filter(f - cont, iv, s)
        sn = amp / err
        count, weak = np.zeros(len(f), int), np.zeros(len(f), bool)
        for g, v in each:
            if not v.any():
                continue
            a, e = _filter(g, v, s)
            seen = np.isfinite(e)
            top = maximum_filter1d(np.where(seen, a / e, 0), 5)   # the line may sit two bins off in one roll
            expected = np.where(seen, amp / e, 0)
            count += seen
            weak |= seen & (expected > 2 * SNR_ROLL) & (top < SNR_ROLL) & (top < 0.3 * expected)
        weak = maximum_filter1d(weak, 2 * int(np.ceil(2.5 * s)) + 1)   # the flanks of a one-roll bump go with its peak
        sn = np.where(count > 1, np.where(weak, 0, sn), sn * SNR_QUICK / SNR_QUICK_SINGLE)
        best = max(best, float(sn.max()))
    return best


def _centroid(r: np.ndarray, i: int, half: int) -> float:
    lo, hi = max(0, i - half), min(len(r), i + half + 1)
    w = np.maximum(np.nan_to_num(r[lo:hi]), 0)
    return float((w * np.arange(lo, hi)).sum() / w.sum()) if w.sum() > 0 else np.nan


def find(spec: Spectrum, nmax: int = 10) -> list[Line]:
    """Peaks above :data:`SNR_MIN`, strongest first, each tested for credibility."""
    ok = np.isfinite(spec.flux) & (spec.err > 0) & in_band(spec.element, spec.wave)
    if ok.sum() < 60:
        return []
    size = WINDOW[spec.element]
    flux = np.where(ok, spec.flux, 0)
    mask = np.zeros(len(flux), bool)
    dw = np.diff(spec.edges)
    out: list[Line] = []
    cont = continuum(flux, ok, mask, size)
    for _ in range(3):   # the continuum under strong lines settles once they are masked
        iv = np.where(ok, 1 / (spec.err**2 + (FLOOR * cont) ** 2), 0)
        best = np.max([a / e for a, e in (_filter(flux - cont, iv, s) for s in WIDTHS[spec.element])], axis=0)
        core = best > 5
        mask = np.convolve(core, np.ones(9), "same") > 0
        if mask[ok].mean() > 0.5:
            mask[:] = False
        cont = continuum(flux, ok, mask, size)
    iv = np.where(ok, 1 / (spec.err**2 + (FLOOR * cont) ** 2), 0)
    left = flux - cont
    contam = np.nan_to_num(spec.contam)
    for _ in range(nmax):
        trial = [_filter(left, iv, s) for s in WIDTHS[spec.element]]
        sn = np.array([a / e for a, e in trial])
        j, i = np.unravel_index(int(np.argmax(sn)), sn.shape)
        if sn[j, i] < SNR_MIN:
            break
        s = WIDTHS[spec.element][j]
        amp, err = trial[j][0][i], trial[j][1][i]
        half = int(np.ceil(2 * s))
        win = np.s_[max(0, i - half):i + half + 1]
        peak = amp / (np.sqrt(2 * np.pi) * s)
        rolls, cents = [], []
        for f, e in spec.rolls:
            good = np.isfinite(f) & (e > 0)
            a, u = _filter(np.where(good, f - cont, 0), np.where(good, 1 / np.where(good, e, 1) ** 2, 0), s)
            if np.isfinite(u[i]):
                # the level of a roll next to the line: a wide excess is not a line
                near = good & (abs(np.arange(len(f)) - i) > 3 * s + 2) & (abs(np.arange(len(f)) - i) < 3 * s + 22)
                floor = np.median((f - cont)[near]) if near.sum() > 8 else 0.0
                rolls.append((a[i] - floor, u[i]))
                cents.append(_centroid(np.where(good, f - cont - floor, 0), i, half))
        shift = float(np.ptp(cents)) if len(cents) > 1 else 0.0
        cen, on_source, focus = _across(spec, i, half)
        wide = contam[max(0, i - 2 * half - 2):i + 2 * half + 3]
        line = Line(float(np.interp(i, np.arange(len(spec.wave)), spec.wave)), float(sn[j, i]), float(amp * dw[i]), float(err * dw[i]), s,
                    float(peak / max(cont[i], 1e-30)) if cont[i] > 0 else np.inf, len(rolls),
                    float(min((a / u for a, u in rolls), default=0.0)),
                    float(min(a for a, _ in rolls) / max(max(a for a, _ in rolls), 1e-30)) if rolls else 0.0, cen, shift, focus,
                    float(np.ptp(wide) / max(peak, 1e-30)))
        if spec.crossing is not None:
            line.crossing = float(np.nanmax(np.append(abs(spec.crossing[max(0, i - 2 * half - 2):i + 2 * half + 3]), 0)) / max(peak, 1e-30))
        w = np.arange(len(flux))[win]
        x = np.average(spec.wave[win], weights=np.maximum(left[win], 0) + 1e-30)
        line.wave = float(x) if len(w) else line.wave
        val, unc = np.array([a for a, _ in rolls] or [0.0]), np.array([u for _, u in rolls] or [1.0])
        mean = np.average(val, weights=unc**-2)
        shown = val > ROLL_SHOWS * unc
        missed = ~shown & (mean > ROLL_DEEP * unc) & (val < ROLL_MISS * mean)
        fail = {"contrast": line.contrast < CONTRAST, "one roll": line.rolls < 2,
                "rolls": line.rolls > 1 and (shown.sum() < 2 or bool(missed.any())),
                "shift": line.rolls > 1 and not shift < max(2.0, 0.3 * s, 4 * s / max(line.roll_snr, 1)),
                "offset": not on_source or not abs(cen) < OFFSET, "focus": not focus > (FOCUS_WEAK if line.rolls > 1 and line.snr < FOCUS_SNR else FOCUS),
                "contamination edge": line.contam_step > 0.7, "crossing light": line.crossing > CROSSED}
        line.suspect = int(line.crossing > CROSSING) + 2 * int(line.contam_step > STEP) + 4 * int(line.rolls < 2) + 8 * int(line.snr < SNR_SECURE[spec.element])
        line.failed = ",".join(k for k, v in fail.items() if v)
        line.tier = "A" if not line.failed and line.snr > SNR_TWO[spec.element] else "B" if line.failed == "one roll" and line.snr > SNR_SINGLE[spec.element] else ""
        line.credible = bool(line.tier)
        out.append(line)
        lo, hi = max(0, i - int(3.5 * s) - 1), i + int(3.5 * s) + 2
        left[lo:hi] = 0
    return out


def over_photometry(wave: float, flux: float, flux_err: float, pivot: np.ndarray, fnu: np.ndarray) -> bool:
    """Whether a line outshines the source's own photometry (nJy), as zeroth orders of bright stars do.

    The mean flux density that the line adds to the broad bands containing it must not exceed twice the measured one.
    """
    test = []
    for p, f in zip(pivot, fnu, strict=True):
        lo, hi = BANDS.get(int(p), (0, 0))
        if lo < wave < hi and np.isfinite(f):
            test.append(max(flux - 3 * flux_err, 0) / (hi - lo) > 2 * f * 1e-32 * 2.99792458e18 / p**2)
    return bool(test) and all(test)


def reject(line: Line, name: str) -> None:
    """Mark a line as failing one more test."""
    line.failed = ",".join(x for x in (line.failed, name) if x)
    line.tier, line.credible = "", False


def reject_weak_in_star(peaks: list[Line], element: str) -> None:
    """Lines of a catalog star count from :data:`SNR_STAR` on."""
    for line in peaks:
        if line.tier and line.snr < SNR_STAR[element]:
            reject(line, "star")


def as_rows(name: str, element: str, lines: list[Line]) -> list[dict]:
    """Table rows of the detected lines."""
    return [{"name": name, "element": element, **asdict(ln)} for ln in lines]
