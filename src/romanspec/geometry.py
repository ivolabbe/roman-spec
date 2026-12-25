"""Traces on the detector, one entry per detector row.

The optical models come from ``roman_wfi_grizli`` (GDPS in-flight model of 2026-12-14 for the grism, commissioning model
plus detector maps for the prism). For the grism they agree with ``roman_disperser`` (branch feat/chip-distortion)
to 0.0005 px (A3128, 8 exposures, 2026-12-22).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from astropy.table import Table
from roman_wfi_grizli import gdps
from roman_wfi_grizli.field import _bind
from roman_wfi_grizli.roman_trace import AbsoluteFlux, _model_xy, _select_model

from .config import WAVE_RANGE, Config

NPIX = 4088


@dataclass
class Rows:
    """First-order traces of many sources, flattened over detector rows; source ``i`` owns ``start[i]:start[i+1]``."""

    start: np.ndarray
    y: np.ndarray       # detector row
    x: np.ndarray       # trace center (px, zero-based)
    wave: np.ndarray    # wavelength at the row center (Angstrom)
    dwave: np.ndarray   # wavelength width of the row (Angstrom)

    def slice(self, i: int) -> slice:
        return slice(int(self.start[i]), int(self.start[i + 1]))


class Geometry:
    """Trace prediction for one open L2 exposure, with the exposure's stellar registration."""

    def __init__(self, exposure: object, registration: Path | None) -> None:
        self.exposure = exposure
        self.element = {"G150": "grism", "P127": "prism"}[exposure.element]
        self.model = _select_model(exposure.element, None)
        self.map = _bind(exposure, self.model, registration) if registration else None

    def pixels(self, ra: np.ndarray, dec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Undispersed detector position from the L2 WCS."""
        x, y = self.exposure.wcs.invert(np.atleast_1d(ra), np.atleast_1d(dec), with_bounding_box=False)
        return np.asarray(x, float), np.asarray(y, float)

    def sample(self, ra: np.ndarray, dec: np.ndarray, order: int = 1, n: int = 96) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Trace samples ``wave [n]``, ``x, y [source, n]``; NaN where the model is not defined."""
        ra, dec = np.atleast_1d(np.asarray(ra, float)), np.atleast_1d(np.asarray(dec, float))
        x, y = self.pixels(ra, dec)
        wave = np.linspace(*WAVE_RANGE[self.element], n)
        tx, ty = np.full((2, len(ra), n), np.nan)
        near = np.isfinite(x) & (abs(x - 2044) < 3000) & (abs(y - 2044) < 3600)
        px, py = np.array(_model_xy(self.exposure, self.model, (x[near], y[near]), (ra[near], dec[near])), float)
        ok = np.isfinite(px) & np.isfinite(py)
        idx = np.flatnonzero(near)[ok]
        if self.model.distortion is not None and len(idx):  # the inverse distortion can still leave its domain
            ux, uy = self.model.distortion.transform(self.exposure_sca, px[ok], py[ok], inverse=True)
            good = np.isfinite(ux) & np.isfinite(uy)
            idx, px, py = idx[good], px[ok][good], py[ok][good]
        else:
            px, py = px[ok], py[ok]
        if len(idx):
            t = self.model.trace(self.exposure.detector, px, py, order=order, wavelength=wave)
            shift = self.map.offsets(np.column_stack((x[idx], y[idx]))) if self.map is not None else np.zeros((len(idx), 2))
            tx[idx], ty[idx] = t.x + shift[:, :1], t.y + shift[:, 1:]
        return wave, tx, ty

    @property
    def exposure_sca(self) -> int:
        return int(self.exposure.detector[-2:])

    def rows(self, ra: np.ndarray, dec: np.ndarray, correction: np.ndarray | None = None) -> Rows:
        """First-order traces sampled on the detector rows they cross.

        ``correction``: coefficients of the x residual (:func:`residual_basis`), added to the predicted center.
        """
        wave, tx, ty = self.sample(ra, dec)
        return rows_from_samples(wave, tx, ty, correction)


def residual_basis(x: np.ndarray, y: np.ndarray, wave: np.ndarray) -> np.ndarray:
    """Terms of the residual trace offset in x: constant, plane over the detector, tilt with wavelength."""
    one = np.ones(np.broadcast(x, y, wave).shape)
    return np.stack([one, one * (x - 2044) / 2000, one * (y - 2044) / 2000, one * (wave - 14000) / 5000], axis=-1)


def rows_from_samples(wave: np.ndarray, tx: np.ndarray, ty: np.ndarray, correction: np.ndarray | None = None) -> Rows:
    """Interpolate trace samples to integer rows on the detector; sources without a trace on it get no rows."""
    start, ys, xs, ws, dws = [0], [], [], [], []
    for x, y in zip(tx, ty, strict=True):
        ok = np.isfinite(x) & np.isfinite(y)
        n = 0
        if ok.sum() > 3 and x[ok].max() > -40 and x[ok].min() < NPIX + 40:
            o = np.argsort(y[ok])
            yy, xx, ww = y[ok][o], x[ok][o], wave[ok][o]
            r = np.arange(max(4, int(np.ceil(yy[0]))), min(NPIX - 5, int(np.floor(yy[-1]))) + 1)
            n = len(r) if len(r) > 5 else 0
            if n:
                w = np.interp(r, yy, ww)
                edge = np.interp(np.append(r - 0.5, r[-1] + 0.5), yy, ww)
                xc = np.interp(r, yy, xx)
                if correction is not None:
                    xc = xc + residual_basis(xc, r, w) @ correction
                ys.append(r)
                xs.append(xc)
                ws.append(w)
                dws.append(np.maximum(abs(np.diff(edge)), 1e-3))
        start.append(start[-1] + n)
    cat = lambda v, t: np.concatenate(v).astype(t) if v else np.zeros(0, t)
    return Rows(np.array(start), cat(ys, np.int32), cat(xs, float), cat(ws, float), cat(dws, float))


def pointing_trace(pointing: dict, sca: int, ra: float, dec: float, n: int = 96) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """First-order G150 trace (samples ``wave``, ``x [1, n]``, ``y [1, n]``) from the pointing keywords alone, before registration."""
    model = _select_model("G150", None)
    wave = np.linspace(*WAVE_RANGE["grism"], n)
    none = wave, np.full((1, n), np.nan), np.full((1, n), np.nan)
    exp = SimpleNamespace(pointing=pointing, va_scale=pointing["va_scale"], cal_version=pointing["cal_version"])
    px, py = model.field_to_sca(sca, *gdps.field_angles(exp, ra, dec))
    if not model.distortion.valid(px, py):
        return none
    if not np.isfinite(model.distortion.transform(sca, px, py, inverse=True)).all():
        return none
    t = model.trace(f"WFI{sca:02d}", px, py, wavelength=wave)
    return wave, np.atleast_2d(t.x), np.atleast_2d(t.y)


#: Where the response of the grism goes over from the curve of the detector to the pre-flight curve with moved edges (A).
BAND_SIDES = {"blue": (10600.0, 10300.0), "red": (18300.0, 18700.0)}


class Response:
    """Count rate per flux density: the CRDS ABSFLUX curve times the in-flight correction measured on stars."""

    def __init__(self, cfg: Config, element: str, sca: int, corrected: bool = True) -> None:
        name = cfg.absflux[element]
        if name == "package":
            import roman_wfi_grizli
            name = Path(roman_wfi_grizli.__file__).with_name("references") / "roman_wfi_grism_absflux_0001.asdf"
        self.curve, self.sca = AbsoluteFlux(name), sca
        self.correction = None
        if corrected and cfg.response(element).exists():
            d = np.load(cfg.response(element))
            self.correction = d["wave"], d["curve"][sca - 1] if "curve" in d else d["shape"] * d["scale"][sca - 1]

        self.edges = None
        f = cfg.calib / f"edges_{element}.ecsv"
        if corrected and f.exists():
            self.edges = Table.read(f)[sca - 1]

    def at(self, wave: np.ndarray, dwave: np.ndarray, x: float, y: float) -> np.ndarray:
        """The response for a trace with its mean position at pixel ``x``, ``y``: the band edges move over a detector, by up to 4 nm.

        Next to an edge the curve of the detector, an average over its stars, gives way to the pre-flight curve, moved to the place of the trace
        and scaled to the level of the detector's curve beside the edge. Between :data:`BAND_SIDES` nothing changes.
        """
        r = self(wave, dwave)
        if self.edges is None:
            return r
        u, v = (x - 2044) / 2044, (y - 2044) / 2044
        for side, (lo, hi) in BAND_SIDES.items():   # from lo on, over hi - lo, to the moved curve
            shift = 10 * (self.edges[f"{side}_0_nm"] + u * self.edges[f"{side}_x_nm"] + v * self.edges[f"{side}_y_nm"])
            moved = np.nan_to_num(self.curve.response(self.sca, wave - shift, dwave))
            beside = (wave > min(lo, hi)) & (wave < max(lo, hi))
            if not moved[beside].sum() > 0:
                continue
            share = np.clip((wave - lo) / (hi - lo), 0, 1)
            r = (1 - share) * r + share * moved * r[beside].sum() / moved[beside].sum()
        return r

    def __call__(self, wave: np.ndarray, dwave: np.ndarray) -> np.ndarray:
        """DN/s per row for 1 erg/s/cm2/A."""
        r = np.nan_to_num(self.curve.response(self.sca, wave, dwave))
        return r if self.correction is None else r * np.interp(wave, *self.correction)
