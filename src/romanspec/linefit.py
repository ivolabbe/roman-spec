"""Automatic fits of rest-optical emission lines with a broad-line test, for any spectrograph.

One recipe (decision of 2026-12-22 and 23) for Roman grism and prism spectra (romanspec) and JWST NIRSpec: Halpha + [N II] + [S II] and
Hbeta + [O III] are each fitted with four models, and the best BIC wins:

- ``narrow``: one width; that of [O III] when it is measured, else at most 500 km/s
- ``single``: one free Gaussian; broad when wider than 1000 km/s, or than twice a resolved [O III]
- ``fixed``: narrow width tied to [O III] plus a broad component above 1000 km/s
- ``free``: narrow (below 500 km/s) and broad (above 1000 km/s) both free; only without a measured [O III]

A broad line needs a BIC gain above 10 over ``narrow``, a broad flux above 5 sigma and a width clear of the fit limits.
The instrument enters through :class:`Setup`. Needs numpy and scipy only. For one important source use the sampled fit,
``odyssey.spectra.fit.compare_broad``; this module is for thousands.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares, nnls
from scipy.special import ndtr

C = 299792.458
OIII, HB, HA = ((5008.24, 1.0), (4960.30, 1 / 2.98)), ((4862.69, 1.0),), ((6564.61, 1.0),)
NII = ((6585.27, 1.0), (6549.85, 1 / 3.05))
SII = ((6718.29, 1.0), (6732.67, 1.0))
#: Other lines, single Gaussians: rest vacuum wavelength (Angstrom) and ratio.
OTHER = {"oii": ((3728.5, 1.0),), "neiii": ((3869.9, 1.0),), "hg": ((4341.7, 1.0),), "sii": SII, "siii": ((9533.2, 1.0),), "hei": ((10833.3, 1.0),),
         "hd": ((4102.9, 1.0),), "mgii": ((2796.35, 1.0), (2803.53, 0.75)), "pag": ((10941.1, 1.0),), "pab": ((12821.6, 1.0),), "paa": ((18756.1, 1.0),)}
#: Lines within a few thousand km/s of each other are fitted together, with one width: each alone would take the other's light.
BESIDE = {"hei": "pag", "pag": "hei"}
MODELS = ("narrow", "single", "fixed", "free")
NARROW_MAX, BROAD_MIN, BROAD_MAX, OIII_MAX = 500.0, 1000.0, 10000.0, 2500.0
#: Halpha and [N II] 6585 are 943 km/s apart: with a wider line-spread function only their sum is measured.
BLEND = 900.0
#: Widths below this fraction of the line-spread function are unresolved.
UNRESOLVED = 0.1


#: Unit and meaning of the columns of ``measured``; X is ha or hb. See :func:`describe`.
COLUMNS = {
    "broad": ("", "0 no broad Balmer line, 1 the line is a single broad Gaussian, 2 narrow line plus broad component; largest of ha_broad and hb_broad"),
    "bl_line": ("", "Balmer line that the bl_ columns describe: the one that sets broad, else ha, else hb"),
    "bl_model": ("", "chosen model: narrow, single (one free Gaussian), fixed (narrow width = [O III], plus broad), free (both widths free)"),
    "bl_fwhm_narrow": ("km / s", "FWHM of the narrow component; empty for broad = 1 and at a fit limit"),
    "e_bl_fwhm_narrow": ("km / s", "1 sigma error; empty where the width was fixed to [O III]"),
    "bl_fwhm_narrow_lim": ("", "0 measured, -1 unresolved (below a tenth of the line-spread function), 1 at the upper fit limit"),
    "bl_fwhm_broad": ("km / s", "FWHM of the broad line (broad = 1) or broad component (broad = 2); empty for broad = 0"),
    "e_bl_fwhm_broad": ("km / s", "1 sigma error"),
    "bl_f_broad": ("1e-18 erg / (s cm2)", "flux of the broad line or component"),
    "e_bl_f_broad": ("1e-18 erg / (s cm2)", "1 sigma error"),
    "bl_f_total": ("1e-18 erg / (s cm2)", "total flux of the Balmer line, narrow and broad; without [N II], except where ha_blend = 1 (prism)"),
    "ha_blend": ("", "1 where the resolution cannot separate Halpha from [N II]: use f_ha_nii, f_ha alone is not constrained"),
    "f_ha_nii": ("1e-18 erg / (s cm2)", "flux of Halpha (narrow and broad) plus [N II] 6549, 6585"),
    "e_bl_f_total": ("1e-18 erg / (s cm2)", "1 sigma error"),
    "bl_dbic": ("", "BIC(narrow only) - BIC(chosen model); above 10 is required for broad > 0"),
}


def describe(name: str) -> tuple[str, str]:
    """Unit and description of a column of the measurement table (empty when it needs none)."""
    if name in COLUMNS:
        return COLUMNS[name]
    if name.endswith("_lim"):
        return "", "limit code of the width: 0 measured, -1 unresolved (below a tenth of the line-spread function), 1 at the upper fit limit"
    if name.startswith(("fwhm_", "e_fwhm_")):
        return "km / s", "FWHM, instrument and source size removed; empty below 5 sigma in flux or at a fit limit"
    if name.startswith(("ew_", "e_ew_")):
        over = "the continuum of the spectrum beside the line" if name.endswith("_spec") else "the photometric continuum with the lines removed"
        return "Angstrom", ("1 sigma error of the " if name[0] == "e" and name[1] == "_" else "") + f"rest-frame equivalent width over {over}"
    if name.startswith(("f_", "e_")):
        return "1e-18 erg / (s cm2)", "line flux" if name[0] == "f" else "1 sigma error of the line flux"
    if name.endswith("_dbic"):
        return "", COLUMNS["bl_dbic"][1]
    return "", ""


@dataclass(frozen=True)
class Setup:
    """What the fits need to know about the instrument.

    Args:
        lsf: FWHM (Angstrom) that instrument and source size give an infinitely narrow line at an observed wavelength (Angstrom).
        integrate: average the profile over each bin instead of taking it at the center (undersampled spectra).
        flatten: optional continuum filter ``(wave, flux, err) -> (flux, err)``, for spectra with residual contamination.
        over_lsf: a broad line must also be this many times wider than the line-spread function (low resolution).
        min_bins: fewest bins of a line complex that are fitted.
    """

    lsf: Callable[[float], float]
    integrate: bool = False
    flatten: Callable | None = None
    over_lsf: float = 0.0
    min_bins: int = 25

    def kms(self, wave: float) -> float:
        """Line-spread function (km/s FWHM) at an observed wavelength."""
        return C * self.lsf(wave) / wave


@dataclass
class Fit:
    """One model of one line complex."""

    line: str
    model: str
    bic: float
    chi2: float
    n: int
    params: dict[str, float]
    errors: dict[str, float]
    curves: dict[str, np.ndarray] = field(default_factory=dict)   # total, narrow, broad, continuum on the fitted bins
    where: np.ndarray | None = None
    chosen: bool = False


def limit(v: float, top: float, unresolved: float = 50.0) -> int:
    """-1 for an unresolved width, 1 for one at the upper limit ``top`` of the fit, 0 for a measured one."""
    return -1 if v < unresolved else 1 if v > 0.97 * top else 0


def shape(x: np.ndarray, group: tuple, z: float, kms: float, setup: Setup) -> np.ndarray:
    """Unit-flux profile (1/Angstrom) of a line group with intrinsic FWHM ``kms``, seen through the instrument."""
    out = np.zeros(len(x))
    half = 0.5 * np.gradient(x) if setup.integrate else None
    for w0, a in group:
        c = w0 * (1 + z)
        s = float(np.sqrt((c * kms / C) ** 2 + setup.lsf(c) ** 2) / 2.3548)
        if half is None:
            out += a * np.exp(-0.5 * ((x - c) / s) ** 2) / (s * np.sqrt(2 * np.pi))
        else:
            out += a * (ndtr((x + half - c) / s) - ndtr((x - half - c) / s)) / (2 * half)
    return out


def _solve(x: np.ndarray, y: np.ndarray, e: np.ndarray, start: list[list[float]], low: list[float], high: list[float], build: object) -> tuple:
    """Separable least squares: non-negative amplitudes and a free linear continuum inside, widths and redshift outside."""
    u = (x - x.mean()) / np.ptp(x)
    base = np.array([np.ones(len(x)), u]) / e
    peak = 1e-6 / float(np.ptp(x))

    def inside(p: np.ndarray) -> np.ndarray:
        """Unit-flux templates; one that lies outside the data is zero (its norm underflows and gave infinite amplitudes)."""
        b = np.array(build(p))
        return np.where(b.max(axis=1, keepdims=True) > peak, b, 0)

    def linear(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        a = np.concatenate((inside(p) / e, base, -base))
        norm = np.sqrt((a**2).sum(1))
        norm[norm == 0] = 1
        co, _ = nnls((a / norm[:, None]).T, y / e)
        co = co / norm
        return co, y / e - co @ a

    # The redshift offset sits near zero, where a relative derivative step vanishes (NaN Jacobian, A3128 6058001072): it is
    # fitted as 10 + offset / span, so that its step is 1% of the span.
    span = high[0]
    real = lambda q: np.concatenate(([(q[0] - 10) * span], q[1:]))
    # widths stop at 10 km/s for the same reason, far below the resolution
    lo, hi = np.array([9.0, *np.maximum(low[1:], 10.0)], float), np.array([11.0, *high[1:]], float)
    best = None
    for s in start:
        q = np.clip([10 + s[0] / span, *s[1:]], lo + 1e-6, hi - 1e-6)
        r = least_squares(lambda v: linear(real(v))[1], q, bounds=(lo, hi), x_scale=np.array([0.1, *np.maximum(0.05 * np.abs(s[1:]), 10.0)]),
                          diff_step=1e-3, max_nfev=40)
        if best is None or r.cost < best.cost:
            best = r
            found = real(r.x)
    best.x = found
    co, res = linear(best.x)
    n = len(build(best.x))
    amp, cont = co[:n], co[n:n + 2] - co[n + 2:]
    # covariance of all parameters together, amplitudes included
    full = list(inside(best.x) / e) + list(base)
    for i in range(len(best.x)):
        step = np.zeros(len(best.x))
        step[i] = max(1e-3 * abs(best.x[i]), 2e-5)
        full.append((amp @ inside(best.x + step) - amp @ inside(best.x - step)) / (2 * step[i]) / e)
    full = np.array(full)
    norm = np.sqrt((full**2).sum(1))
    norm[norm == 0] = 1
    cov = np.linalg.pinv((full / norm[:, None]) @ (full / norm[:, None]).T, rcond=1e-10) / np.outer(norm, norm)
    err = np.sqrt(np.maximum(np.diag(cov), 0))
    return best.x, err[n + 2:], amp, err[:n], cont @ np.array([np.ones(len(x)), u]), float(res @ res), cov[:n, :n]


def _fit(line: str, model: str, wave: np.ndarray, flux: np.ndarray, err: np.ndarray, z: float, setup: Setup, dwave: float,
         oiii: float | None) -> Fit | None:
    """Fit one complex: ``ha`` (Halpha, [N II], [S II]) or ``hb`` (Hbeta, [O III])."""
    lo, hi = ((6130, 7000) if line == "ha" else (4640, 5200))
    m = (wave > lo * (1 + z)) & (wave < hi * (1 + z)) & np.isfinite(flux) & (err > 0)
    center = (6564.61 if line == "ha" else 4862.69) * (1 + z)
    if m.sum() < setup.min_bins or not (m & (abs(wave - center) < 3 * dwave)).any():
        return None
    x, y, e = wave[m], flux[m] * 1e18, err[m] * 1e18
    line_shape = lambda g, zz, v: shape(x, g, zz, v, setup)
    # parameters: dz, narrow width, broad width; which ones are free depends on the model
    dz = 0.004 * (1 + z)
    tied = oiii if oiii is not None else NARROW_MAX
    if line == "ha":
        def narrow(zz: float, v: float) -> list[np.ndarray]:
            h, low_v = line_shape(HA, zz, v), min(v, max(tied, NARROW_MAX))
            # forbidden lines stay narrow whatever Halpha does; [N II] 6585 between zero and Halpha: two non-negative templates
            return [h, h + line_shape(NII, zz, low_v), line_shape(SII, zz, low_v)]
        balmer = HA
    else:
        def narrow(zz: float, v: float) -> list[np.ndarray]:
            return [line_shape(HB, zz, v)]
        balmer = HB
    forb = (lambda zz, v: [line_shape(OIII, zz, v)]) if line == "hb" else (lambda zz, v: [])
    if model == "narrow":
        if line == "hb":       # the width of [O III], shared by Hbeta
            low, high, start = [-dz, 0], [dz, OIII_MAX], [[0, 300], [0, 900]]
            build = lambda p: narrow(z + p[0], p[1]) + forb(z + p[0], p[1])
        elif oiii is not None:
            low, high, start = [-dz], [dz], [[0], [0.4 * dz]]
            build = lambda p: narrow(z + p[0], tied)
        else:
            low, high, start = [-dz, 0], [dz, NARROW_MAX], [[0, 250]]
            build = lambda p: narrow(z + p[0], p[1])
    elif model == "single":
        if line == "hb":
            low, high, start = [-dz, 0, 0], [dz, BROAD_MAX, OIII_MAX], [[0, 600, 300], [0, 3000, 400]]
            build = lambda p: narrow(z + p[0], p[1]) + forb(z + p[0], p[2])
        else:
            low, high, start = [-dz, 0], [dz, BROAD_MAX], [[0, 500], [0, 3000]]
            build = lambda p: narrow(z + p[0], p[1])
    elif model == "fixed":
        if oiii is None:
            return None
        low, high, start = [-dz, BROAD_MIN], [dz, BROAD_MAX], [[0, 2000], [0, 5000]]
        build = lambda p: narrow(z + p[0], tied) + [line_shape(balmer, z + p[0], p[1])] + forb(z + p[0], tied)
    else:
        if line == "hb":
            low, high, start = [-dz, 0, BROAD_MIN, 0], [dz, NARROW_MAX, BROAD_MAX, OIII_MAX], [[0, 250, 2000, 300], [0, 250, 5000, 400]]
            build = lambda p: narrow(z + p[0], p[1]) + [line_shape(balmer, z + p[0], p[2])] + forb(z + p[0], p[3])
        else:
            low, high, start = [-dz, 0, BROAD_MIN], [dz, NARROW_MAX, BROAD_MAX], [[0, 250, 2000], [0, 250, 5000]]
            build = lambda p: narrow(z + p[0], p[1]) + [line_shape(balmer, z + p[0], p[2])]
    p, pe, a, ae, cont, chi2, cov = _solve(x, y, e, start, low, high, build)
    parts = np.array(build(p))
    k = len(p) + len(a) + 2
    n_nar = 3 if line == "ha" else 1
    two = model in ("fixed", "free")
    par, er = {"z": z + p[0]}, {"z": pe[0]}
    sm = lambda idx: float(np.sqrt(max(cov[np.ix_(idx, idx)].sum(), 0)))
    main = [0, 1] if line == "ha" else [0]
    par["f_narrow"], er["f_narrow"] = float(a[main].sum()), sm(main)
    if line == "ha":
        par["f_nii"], er["f_nii"], par["f_sii"], er["f_sii"] = float(a[1]), float(ae[1]), float(2 * a[2]), float(2 * ae[2])
    if two:
        par["f_broad"], er["f_broad"] = float(a[n_nar]), float(ae[n_nar])
    both = main + ([n_nar] if two else [])
    par["f_total"], er["f_total"] = float(a[both].sum()), sm(both)
    if line == "ha":   # the blend: a[1] holds Halpha plus equal [N II] 6585, which brings 1 / 3.05 of 6549 along
        c = np.zeros(len(a))
        c[both], c[1] = 1, 2 + 1 / 3.05
        par["f_ha_nii"], er["f_ha_nii"] = float(c @ a), float(np.sqrt(max(c @ cov @ c, 0)))
    width = {("hb", "narrow"): (1, None, 1), ("ha", "narrow"): (None if oiii is not None else 1, None, None), ("hb", "single"): (1, None, 2),
             ("ha", "single"): (1, None, None), ("hb", "fixed"): (None, 1, None), ("ha", "fixed"): (None, 1, None), ("hb", "free"): (1, 2, 3),
             ("ha", "free"): (1, 2, None)}[line, model]
    for name, i in zip(("fwhm_narrow", "fwhm_broad", "fwhm_oiii"), width, strict=True):
        if i is not None:
            par[name], er[name] = float(p[i]), float(pe[i])
    par.setdefault("fwhm_narrow", tied)
    er.setdefault("fwhm_narrow", np.nan)
    if line == "hb":
        par["f_oiii"], er["f_oiii"] = float(a[-1]), float(ae[-1])
    level = float(np.interp(center, x, cont))
    par["cont"], er["cont"] = level, float(np.median(e) / np.sqrt(max(m.sum() - 20, 1)))
    broad = a[n_nar] * parts[n_nar] if two else (a[main] @ np.array([parts[0]] * len(main)) if model == "single" else 0 * x)
    total = a @ parts + cont
    return Fit(line, model, chi2 + k * np.log(m.sum()), chi2, int(m.sum()), par, er,
               {"total": total, "broad": broad, "narrow": total - cont - broad, "continuum": cont}, m)


def flux_of(f: Fit, blended: bool) -> tuple[float, float]:
    """Total Balmer flux of a fit and its error; with [N II] when the instrument cannot separate the two."""
    k = "f_ha_nii" if blended and f.line == "ha" else "f_total"
    return f.params[k], f.errors[k]


def is_broad(f: Fit, oiii: float | None, lsf_kms: float = 0.0, unresolved: float = 50.0, blended: bool = False) -> bool:
    """The criterion of the recipe for the chosen model: width, and a broad flux above 5 sigma.

    Twice the [O III] width counts only when [O III] is resolved; otherwise the limit is 1000 km/s. A width at the upper limit
    of the fit is continuum left in the spectrum, not a line (a third of the first Roman broad sample, 2026-12-23).
    ``lsf_kms``: least width that the resolution allows.
    """
    p, e = f.params, f.errors
    threshold = 2 * oiii if oiii is not None and oiii > unresolved else BROAD_MIN
    threshold = max(threshold, lsf_kms)
    if f.model == "single":
        v = p["fwhm_narrow"]
        return limit(v, BROAD_MAX, unresolved) == 0 and v > threshold and v - threshold > e["fwhm_narrow"] and flux_of(f, blended)[0] > 5 * flux_of(f, blended)[1]
    if f.model in ("fixed", "free"):
        v = p["fwhm_broad"]
        return limit(v, BROAD_MAX, unresolved) == 0 and v > max(threshold, 1.01 * BROAD_MIN) and p["f_broad"] > 5 * e["f_broad"]
    return False


def measure(wave: np.ndarray, dwave: np.ndarray, flux: np.ndarray, err: np.ndarray, z: float, setup: Setup) -> tuple[dict, list[Fit]]:
    """All line measurements of one spectrum at redshift ``z``, and every fitted model.

    Args:
        wave, dwave: bin centers and widths, Angstrom, observed.
        flux, err: f_lambda, erg/s/cm2/A.
        z: redshift; it is refined within 0.004 (1 + z).
        setup: the instrument.

    Returns:
        Measurements (fluxes in 1e-18 erg/s/cm2, FWHM in km/s, rest-frame equivalent widths in A; the ``bl_`` entries summarize the
        broad-line test) and the fits, see :func:`to_table`.
    """
    out: dict[str, float | int | str] = {}
    fits: list[Fit] = []
    raw, raw_err = flux, err
    if setup.flatten is not None:
        flux, err = setup.flatten(wave, flux, err)
    oiii = None
    step = lambda w0: float(np.interp(w0 * (1 + z), wave, dwave))
    first = _fit("hb", "narrow", wave, flux, err, z, setup, step(4900), None)
    if first is not None:
        p, e = first.params, first.errors
        if p["f_oiii"] > 5 * e["f_oiii"] and p["fwhm_oiii"] < 0.97 * OIII_MAX:   # at the limit the fit has failed (Fe II in quasars)
            oiii = p["fwhm_oiii"]
        seen = p["f_oiii"] > 5 * e["f_oiii"]
        code = limit(p["fwhm_oiii"], OIII_MAX, UNRESOLVED * setup.kms(5008.24 * (1 + z))) if seen else 0
        ok = seen and code == 0
        out |= {"f_oiii": p["f_oiii"], "e_oiii": e["f_oiii"], "fwhm_oiii": p["fwhm_oiii"] if ok else np.nan,
                "e_fwhm_oiii": e["fwhm_oiii"] if ok else np.nan, "fwhm_oiii_lim": code}
    flag = 0
    for line in ("ha", "hb"):
        got = {m: _fit(line, m, wave, flux, err, z, setup, step(6564 if line == "ha" else 4862), oiii) for m in MODELS}
        got = {m: f for m, f in got.items() if f is not None}
        if not got:
            continue
        fits += got.values()
        ref = got["narrow"].bic
        lsf = setup.kms((6564.61 if line == "ha" else 4862.69) * (1 + z))
        low, blended = UNRESOLVED * lsf, line == "ha" and lsf > BLEND
        # a model whose width ran to the upper limit describes the continuum: kept in the list, never chosen
        sane = [f for f in got.values() if f.model == "narrow" or limit(f.params["fwhm_narrow" if f.model == "single" else "fwhm_broad"], BROAD_MAX) < 1]
        if oiii is not None:   # the narrow width is that of [O III] whenever it is measured (decision of 2026-12-23); free is for the rest
            sane = [f for f in sane if f.model != "free"]
        best = min(sane, key=lambda f: f.bic)
        broad = ref - best.bic > 10 and is_broad(best, oiii, setup.over_lsf * lsf, low, blended)
        if best.model != "narrow" and not broad and best.model != "single":
            best = min((f for f in sane if f.model in ("narrow", "single")), key=lambda f: f.bic)   # a second component that fails the test is dropped
        kind_of = 0 if not broad else 1 if best.model == "single" else 2
        for f in got.values():
            f.chosen = f is best
        p, e = best.params, best.errors
        top = {"single": BROAD_MAX, "free": NARROW_MAX}.get(best.model, OIII_MAX if line == "hb" or oiii is not None else NARROW_MAX)
        total, e_total = flux_of(best, blended)
        seen = total > 5 * e_total
        code = limit(p["fwhm_narrow"], top, low) if seen else 0
        width, e_width = (p["fwhm_narrow"], e["fwhm_narrow"]) if seen and code == 0 else (np.nan, np.nan)
        out |= {f"f_{line}": p["f_total"], f"e_{line}": e["f_total"], f"fwhm_{line}": width, f"e_fwhm_{line}": e_width, f"fwhm_{line}_lim": code,
                f"{line}_model": best.model, f"{line}_dbic": ref - best.bic, f"{line}_broad": kind_of,
                f"f_{line}_broad": p.get("f_broad", p["f_total"] if kind_of == 1 else np.nan),
                f"e_{line}_broad": e.get("f_broad", e["f_total"] if kind_of == 1 else np.nan),
                f"fwhm_{line}_broad": p.get("fwhm_broad", p["fwhm_narrow"] if kind_of == 1 else np.nan),
                f"e_fwhm_{line}_broad": e.get("fwhm_broad", e["fwhm_narrow"] if kind_of == 1 else np.nan)}
        if line == "ha":
            out |= {"f_ha_nii": p["f_ha_nii"], "e_ha_nii": e["f_ha_nii"], "ha_blend": int(blended)}
            out |= {"f_nii": p["f_nii"], "e_nii": e["f_nii"]}
        flag = max(flag, kind_of)
    out["broad"] = flag
    for name, group in OTHER.items():
        r = _other(wave, dwave, flux, err, z, group, setup, OTHER.get(BESIDE.get(name, "")))
        if r is not None:
            code = limit(r[2], 5000, UNRESOLVED * setup.kms(group[0][0] * (1 + z))) if np.isfinite(r[2]) else 0
            r = r if code == 0 else (*r[:2], np.nan, np.nan)
            out |= dict(zip((f"f_{name}", f"e_{name}", f"fwhm_{name}", f"e_fwhm_{name}"), r, strict=True)) | {f"fwhm_{name}_lim": code}
    out |= spectral_ew(out, wave, raw, raw_err, z)
    shown = [x for x in ("ha", "hb") if f"{x}_model" in out]
    if shown:
        x = max(shown, key=lambda v: out[f"{v}_broad"] > 0)   # the first of equals: Halpha
        one = out[f"{x}_broad"] == 1
        out |= {"bl_line": x, "bl_model": out[f"{x}_model"], "bl_fwhm_narrow": np.nan if one else out[f"fwhm_{x}"],
                "e_bl_fwhm_narrow": np.nan if one else out[f"e_fwhm_{x}"], "bl_fwhm_narrow_lim": 0 if one else out[f"fwhm_{x}_lim"],
                "bl_fwhm_broad": out[f"fwhm_{x}_broad"], "e_bl_fwhm_broad": out[f"e_fwhm_{x}_broad"],
                "bl_f_broad": out[f"f_{x}_broad"], "e_bl_f_broad": out[f"e_{x}_broad"], "bl_dbic": out[f"{x}_dbic"], "bl_f_total": out["f_ha_nii" if x == "ha" and out["ha_blend"] else f"f_{x}"],
                "e_bl_f_total": out["e_ha_nii" if x == "ha" and out["ha_blend"] else f"e_{x}"]}
    return out, fits


def spectral_ew(m: dict, wave: np.ndarray, flux: np.ndarray, err: np.ndarray, z: float) -> dict[str, float]:
    """``ew_X_spec``: rest-frame equivalent width (A) over the median of the spectrum 100 to 400 A beside the line; empty below 3 sigma."""
    out: dict[str, float] = {}
    for name, sides in (("ha", ((6160, 6460), (6770, 6970))), ("hb", ((4560, 4800), (5060, 5260))), ("oiii", ((4560, 4800), (5060, 5260)))):
        f, e = m.get(f"f_{name}", np.nan), m.get(f"e_{name}", np.nan)
        out |= {f"ew_{name}_spec": np.nan, f"e_ew_{name}_spec": np.nan}
        beside = np.any([(wave > a * (1 + z)) & (wave < b * (1 + z)) for a, b in sides], axis=0) & np.isfinite(flux) & (err > 0)
        if not np.isfinite(f) or beside.sum() < 5:
            continue
        v = flux[beside] * 1e18
        c, s = float(np.median(v)), 1.2533 * float(max(np.std(v), np.median(err[beside]) * 1e18)) / np.sqrt(beside.sum())
        if c > 3 * s:
            out[f"ew_{name}_spec"], out[f"e_ew_{name}_spec"] = f / c / (1 + z), float(np.hypot(e / c, f * s / c**2) / (1 + z))
    return out


def _other(wave: np.ndarray, dwave: np.ndarray, flux: np.ndarray, err: np.ndarray, z: float, group: tuple,
           setup: Setup, beside: tuple | None = None) -> tuple[float, float, float, float] | None:
    """Flux and width of a line: one Gaussian over a local continuum, with that of a close neighbor; the width only above 5 sigma."""
    c = group[0][0] * (1 + z)
    m = (abs(wave - c) < 0.03 * c) & np.isfinite(flux) & (err > 0)
    step = float(np.interp(c, wave, dwave))
    if m.sum() < min(20, setup.min_bins) or not (m & (abs(wave - c) < 3 * step)).any():
        return None
    x, y, e = wave[m], flux[m] * 1e18, err[m] * 1e18
    p, pe, a, ae, *_ = _solve(x, y, e, [[0, 400]], [-0.003 * (1 + z), 0], [0.003 * (1 + z), 5000],
                              lambda q: [shape(x, g, z + q[0], q[1], setup) for g in (group, beside) if g])
    total = sum(r for _, r in group)
    good = a[0] > 5 * ae[0]
    return float(a[0] * total), float(ae[0] * total), float(p[1]) if good else np.nan, float(pe[1]) if good else np.nan


def to_table(fits: list[Fit], n: int) -> dict[str, list]:
    """Every fitted model as table columns; the curves (1e-18 erg/s/cm2/A, continuum-filtered) lie on the SPEC1D bins."""
    keys = ("z", "f_total", "f_narrow", "f_broad", "f_nii", "f_sii", "f_oiii", "fwhm_narrow", "fwhm_broad", "fwhm_oiii")
    cols: dict[str, list] = {k: [] for k in ("line", "model", "best", "bic", "chi2", "nbin")}
    for k in keys:
        cols[k], cols[f"e_{k}"] = [], []
    curves = ("total", "narrow", "broad", "continuum")
    for c in curves:
        cols[c] = []
    for f in fits:
        for k, v in (("line", f.line), ("model", f.model), ("best", f.chosen), ("bic", f.bic), ("chi2", f.chi2), ("nbin", f.n)):
            cols[k].append(v)
        for k in keys:
            cols[k].append(f.params.get(k, np.nan))
            cols[f"e_{k}"].append(f.errors.get(k, np.nan))
        for c in curves:
            full = np.full(n, np.nan, np.float32)
            full[f.where] = f.curves[c]
            cols[c].append(full)
    return cols
