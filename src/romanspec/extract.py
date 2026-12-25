"""Extraction of one source from all detector products that hold its trace, and the combination over exposures."""
from __future__ import annotations

import json
import logging
import resource
import struct
import time
import warnings
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy.ndimage import gaussian_filter1d, median_filter

from . import index as ix
from . import flatfix, kernels, profiles, resolution
from .config import Config
from .geometry import NPIX, Geometry, Response, Rows, pointing_trace, rows_from_samples

log = logging.getLogger(__name__)
HALF2D = 12           # px, half width of the rectified 2D spectrum
#: Part of the width of a detector row that its flux is given to when the exposures are put on the output bins (as the pixfrac of drizzle).
#: With the full width a line was smoothed by the row and once more by the bin. With half of it lines are 2.9 +- 0.2% narrower in the prism
#: (329 lines) and 2.7 +- 0.3% in the grism (135), at the same continuum level and errors, with 0.6 to 0.9% more line S/N (2026-12-25).
FOOTPRINT = 0.5
#: An exposure counts for an output bin when its rows cover more than this part of what they can cover of it (bins beside masked rows).
COVER = 0.1
EMPTY_WAIT = (20, 40, 60)   # s, waits for the content of a product file that is still empty
MATCH = 0.3           # arcsec, radius that links a position to a catalog source; the same in the check of the site and in the joint fit


def wave_edges(element: str) -> np.ndarray:
    """Output bin edges (Angstrom), about one detector row per bin: 10.8 A (grism), 18 to 90 A (prism)."""
    if element == "grism":
        return np.arange(9600.0, 19500.1, 10.8)
    edges = [7500.0]
    while edges[-1] < 18400:  # row width of the prism: 2 nm at 0.75 um, 9 nm at 1.75 um
        edges.append(edges[-1] + np.interp(edges[-1], *resolution.PRISM_ROW))
    return np.array(edges)


@dataclass
class Single:
    """One exposure's spectrum on the native rows."""

    stem: str
    wave: np.ndarray
    dwave: np.ndarray
    flux: np.ndarray     # erg/s/cm2/A
    err: np.ndarray
    contam: np.ndarray   # modeled contamination already subtracted, same unit
    image: np.ndarray    # rectified rows x (2 HALF2D + 1), DN/s
    ivar: np.ndarray
    kind: int
    snr: float
    pa: float = np.nan        # deg, position angle of the aperture
    exptime: float = np.nan   # s
    crossing: np.ndarray | None = None   # light across the trace that `local_background` removed, same unit as flux


@dataclass
class Spectrum:
    """Combined spectrum of one source in one element."""

    ra: float
    dec: float
    element: str
    edges: np.ndarray
    flux: np.ndarray
    err: np.ndarray
    contam: np.ndarray
    n: np.ndarray
    image: np.ndarray
    singles: list[Single]
    info: dict = field(default_factory=dict)
    rolls: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)   # flux and error per roll angle
    image_err: np.ndarray | None = None   # error of ``image``
    cube: np.ndarray | None = None        # [exposure, bin, offset], each exposure's 2D spectrum on the output bins
    noise: np.ndarray | None = None       # [exposure, bin], its median pixel error
    crossing: np.ndarray | None = None    # light across the trace that was removed, erg/s/cm2/A
    trust: np.ndarray | None = None       # contamination class of each bin, see contamination.py

    @property
    def wave(self) -> np.ndarray:
        return 0.5 * (self.edges[1:] + self.edges[:-1])

    @property
    def crossing_snr(self) -> float:
        """Strongest light removed across the trace, over the error of a bin (mean of 5 bins)."""
        ok = np.isfinite(self.flux) & (self.err > 0) & in_core(self.element, self.wave)
        if self.crossing is None or ok.sum() < 20:
            return 0.0
        return float(np.max(np.convolve(np.where(ok, abs(np.nan_to_num(self.crossing)) / np.where(ok, self.err, 1), 0), np.ones(5) / 5, "same")))

    @property
    def snr(self) -> float:
        """Median signal-to-noise ratio per output bin over the covered part of the core band."""
        ok = np.isfinite(self.flux) & (self.err > 0) & in_core(self.element, self.wave)
        return float(np.median(self.flux[ok] / self.err[ok])) if ok.sum() > 20 else 0.0


#: Wavelengths (A) where lines are searched and redshifts fitted. Beyond them negative peaks are as common as positive ones. Until 2026-12-25 the
#: grism ended at 18,800 and the prism began at 8,000: broad Halpha of pfac_3263002876 (z = 1.855) at 18,740 was cut in half, and the source got z = 1.12.
BAND = {"grism": (10050, 19000), "prism": (7650, 17800)}

#: Wavelengths (A) of the medians over a spectrum: S/N, flux over photometry, contamination. The noisy ends stay out: with the prism from 7,650,
#: the median S/N of 2,146 faint COSMOS spectra fell from 3.1 to below the limit of 3 and they were not written (2026-12-25).
CORE = {"grism": (10200, 18800), "prism": (8000, 17800)}


def in_band(element: str, wave: np.ndarray) -> np.ndarray:
    lo, hi = BAND[element]
    return (wave > lo) & (wave < hi)


def in_core(element: str, wave: np.ndarray) -> np.ndarray:
    lo, hi = CORE[element]
    return (wave > lo) & (wave < hi)


def mapped(path: Path) -> dict[str, np.ndarray]:
    """Arrays of an uncompressed ``.npz`` as views of one memory map: a source reads only its own rows."""
    out = {}
    for wait in (*EMPTY_WAIT, None):   # written a moment ago on another node: the name can be there before the content
        if path.stat().st_size:
            break
        if wait is None:
            raise OSError(f"{path} is empty")
        log.warning("%s is empty; looking again in %d s", path, wait)
        time.sleep(wait)
    whole = np.memmap(path, np.uint8, "r")
    with zipfile.ZipFile(path) as z, path.open("rb") as f:
        for i in z.infolist():
            if i.compress_type != zipfile.ZIP_STORED:
                raise ValueError(f"{path} is compressed")
            f.seek(i.header_offset + 26)
            name, extra = struct.unpack("<HH", f.read(4))
            f.seek(i.header_offset + 30 + name + extra)
            version = np.lib.format.read_magic(f)
            shape, fortran, dtype = (np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0)(f)
            # a view even where the data are not aligned: a copy of each image's rows in each process took 40 GB (2026-12-23). Whoever
            # computes with a part of it copies that part
            out[i.filename.removesuffix(".npy")] = np.ndarray(shape, dtype, whole, f.tell(), order="F" if fortran else "C")
    return out


def preload(folders: list[Path], threads: int = 8) -> float:
    """Read the images of a sky patch into memory once (GB returned); worker processes forked afterwards share them.

    Neighboring sources need the same images: in a deep field each source lies near 100 to 200 of them, and each image
    holds thousands of sources. Reading per source would read every image thousands of times.
    """
    before = [_mark(f) for f in folders]
    resource.setrlimit(resource.RLIMIT_NOFILE, (resource.getrlimit(resource.RLIMIT_NOFILE)[1],) * 2)
    with ThreadPoolExecutor(threads) as ex:
        for f, r, e in ex.map(lambda f: (f, np.load(f / "residual.npy"), np.load(f / "error.npy")), folders):
            _IMAGES[str(f)] = r, e
    for f in folders:
        _tables(str(f))
    if changed := [f.name for f, m in zip(folders, before, strict=True) if _mark(f) != m]:
        raise RuntimeError(f"{len(changed)} images were made again while they were read, first {changed[0]}: run this task again")
    return sum(r.nbytes + e.nbytes for r, e in _IMAGES.values()) / 1e9


_IMAGES: dict[str, tuple[np.ndarray, np.ndarray]] = {}


def _mark(folder: Path) -> str:
    """Content of ``meta.json``, which goes while a product is made again and comes back with another time."""
    f = folder / "meta.json"
    return f.read_text() if f.exists() else ""


@lru_cache(maxsize=1024)
def _product(folder: str) -> tuple[dict, dict[str, np.ndarray], dict, np.ndarray, np.ndarray]:
    p = Path(folder)
    mark = _mark(p)
    t = fits.getdata(p / "sources.fits")
    src = {k: np.array(t[k]) for k in ("ra", "dec", "kind")}
    images = _IMAGES.get(folder) or (np.load(p / "residual.npy", mmap_mode="r"), np.load(p / "error.npy", mmap_mode="r"))
    rows = mapped(p / "rows.npz")
    if not mark or _mark(p) != mark:
        raise RuntimeError(f"{p.name} was made again while it was read: run this task again")
    return json.loads(mark), src, rows, *images


@lru_cache(maxsize=1024)
def _tables(folder: str) -> np.ndarray:
    return profiles.used(_product(folder)[2])


@lru_cache(maxsize=4096)
def _shift(path: str) -> tuple[float, float]:
    from roman_wfi_grizli.field import FieldRegistration
    r = FieldRegistration.read(path)
    if r.angle:
        raise ValueError(f"{path}: rotation is not supported here")
    return float(r.shift[0]), float(r.shift[1])


def _predicted(cfg: Config, meta: dict, ra: float, dec: float) -> Rows | None:
    """Trace of a position that has no model in the product (fainter than its limit, or not catalogued).

    The grism needs only the pointing keywords (``pointing/<stem>.json``, written by ``romanspec pointing``); without
    that file, and for the prism, the L2 image is opened, which takes about a second per image.
    """
    stem = meta["stem"]
    reg = cfg.registration(stem.split("_wfi")[0])
    f = cfg.work / "pointing" / f"{stem}.json"
    if meta["element"] == "grism" and f.exists():
        wave, x, y = pointing_trace(json.loads(f.read_text()), meta["sca"], ra, dec)
        dx, dy = _shift(str(reg))
        r = rows_from_samples(wave, x + dx, y + dy, np.array(meta["correction"]))
    else:
        from roman_wfi_grizli.products import open_exposure
        with open_exposure(meta["path"], lazy=True) as exp:
            r = Geometry(exp, reg).rows(ra, dec, np.array(meta["correction"]))
    return r if len(r.y) else None


_RESPONSES: dict[tuple[str, str, int], Response] = {}


@lru_cache(maxsize=4)
def _offsets(file: str) -> np.ndarray:
    return np.asarray(Table.read(file)["offset_px"], float) if Path(file).exists() else np.zeros(18)


def wave_offset(cfg: Config, element: str, sca: int) -> float:
    """Rows by which the lines of a detector appear too red, 0 without a table. Prism: +0.35 to -0.59, from galaxies with a grism redshift.

    The mean of -0.28 rows made prism redshifts 0.0016 (1 + z) too low against DESI; the grism is right to 0.1 nm (2026-12-24).
    """
    return float(_offsets(str(cfg.calib / f"wavelength_{element}.ecsv"))[sca - 1])


def _response(cfg: Config, element: str, sca: int) -> Response:
    key = str(cfg.work), element, sca
    if key not in _RESPONSES:
        _RESPONSES[key] = Response(cfg, element, sca)
    return _RESPONSES[key]


#: Arcsec. A product lists all catalog sources that have a trace on its image, about 40 within this distance of each other in a deep catalog:
#: a position without any so near lies off the image. In the prism a predicted trace takes 0.05 s, a deep position has 270 images within
#: :data:`romanspec.index.REACH`, and two thirds of them do not hold it: 10 s for every source (2026-12-24).
FAR = 30.0
CROWD = 500   # sources of a product that the shortcut needs


def off_image(t: dict[str, np.ndarray], ra: float, dec: float) -> bool:
    """Whether a position is far from every source with a trace on this image."""
    if len(t["ra"]) < CROWD:
        return False
    return float(np.hypot((t["ra"] - ra) * np.cos(np.deg2rad(dec)), t["dec"] - dec).min()) * 3600 > FAR


def _match(t: dict[str, np.ndarray], ra: float, dec: float) -> int | None:
    d = np.hypot((t["ra"] - ra) * np.cos(np.deg2rad(dec)), t["dec"] - dec) * 3600
    i = int(np.argmin(d)) if len(d) else -1
    return i if i >= 0 and d[i] < MATCH else None


def _rectify(res: np.ndarray, iv: np.ndarray, start: np.ndarray, yy: np.ndarray, xx: np.ndarray, own: np.ndarray, k: np.ndarray,
             h: np.ndarray, tables: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """2D spectrum centered on the trace, with the target's own model added back, and its inverse variance."""
    full = np.zeros_like(res)
    kernels.add(full, start, yy, xx, own, k, h, tables)
    full += res
    off = np.arange(-HALF2D, HALF2D + 1)
    c = xx[:, None] + off
    i0 = np.floor(c).astype(int)
    f = c - i0
    ok = (i0 >= 0) & (i0 + 1 < full.shape[1])
    i0 = np.clip(i0, 0, full.shape[1] - 2)
    r = yy[:, None]
    va, vb = iv[r, i0], iv[r, i0 + 1]
    ok &= (va > 0) & (vb > 0)
    image = np.where(ok, full[r, i0] * (1 - f) + full[r, i0 + 1] * f, 0)
    ivar2 = np.where(ok, 2 * va * vb / np.maximum(va + vb, 1e-30), 0)
    return image, ivar2


def local_background(res: np.ndarray, iv: np.ndarray, yy: np.ndarray, xx: np.ndarray, own: np.ndarray, table: np.ndarray, reach: int,
                     sigma: float = 4.0, wide: int = 201, degree: int = 1, core: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Light that crosses the trace: a level and a slope across the dispersion at each row, fitted together with the source.

    Spikes and zeroth orders of bright stars cross the trace as bands a few to some tens of rows high. No model has them, and the level of
    100 rows beside the trace does not follow them; they passed for broad lines (167 sources flagged by eye on 2026-12-23: of 136
    credible lines in their grism spectra 38% stayed, of 71 in spectra without the flag 97%). A straight line across the dispersion shared by
    rows within 4 px keeps more good lines than a curve or 2 px at nearly the same gain (11 variants on these labels). The rate of the source is free at every
    row; the background is shared by rows within ``sigma``. Only what changes within ``wide`` rows is returned, so that light of the
    source beyond its profile, which is smooth along the trace, is not taken for background.

    ``degree`` of the polynomial across the dispersion. ``core``: columns within this distance (px) of the trace are left out of the
    background instead of being shared with the source (0: fitted together).

    Returns the background at the columns -reach ... reach around the trace, the variance that it adds to the rate, and per row the
    factor (1 or more) by which the residuals beside the trace still exceed their errors.
    """
    offset = np.arange(-reach, reach + 1)
    col = np.rint(xx).astype(int)[:, None] + offset
    ok = (col >= 0) & (col < res.shape[1])
    col = np.clip(col, 0, res.shape[1] - 1)
    d = col - xx[:, None]
    shape = np.interp(d, profiles.GRID, table)
    data, w = res[yy[:, None], col] + own[:, None] * shape, iv[yy[:, None], col] * ok
    base = np.stack([(d / reach) ** k for k in range(degree + 1)])
    pp, pb, pd = (w * shape**2).sum(1), (w * shape * base).sum(2), (w * shape * data).sum(1)
    v = w * (abs(d) >= core)
    bb, bd = np.einsum("rc,irc,jrc->rij", v, base, base), (v * data * base).sum(2)
    safe = np.where(pp > 0, pp, 1)
    # the source's rate eliminated at each row, then the sums of neighboring rows added
    joint = float(core == 0)
    left = gaussian_filter1d(bb - joint * np.einsum("ir,jr->rij", pb, pb) / safe[:, None, None], sigma, axis=0, mode="constant")
    right = gaussian_filter1d((bd - joint * pb * pd / safe).T, sigma, axis=0, mode="constant")
    size = np.trace(left, axis1=1, axis2=2)
    known = size > 0.05 * np.median(size) if (size > 0).any() else np.zeros(len(yy), bool)
    left[~known], right[~known] = np.eye(degree + 1), 0
    unit = np.where(known, size, 1)[:, None, None]   # scaled, so that a faint ridge keeps every system solvable
    left, right = left / unit + 1e-3 * np.eye(degree + 1), right / unit[:, 0]
    level = np.linalg.solve(left, right[..., None])[..., 0]
    level -= median_filter(level, (min(wide, len(yy) // 2 * 2 - 1), 1), mode="nearest")
    band = np.einsum("ri,irc->rc", level, base)
    share = pb / safe                                                  # what a level of one adds to the rate
    smooth = 1 / (2 * np.sqrt(np.pi) * sigma)                          # sum of the squared weights of the rows
    spread = np.where(known, np.einsum("ir,rij,jr->r", share, np.linalg.inv(left) / unit, share) * smooth, 0)
    rate = (pd - (w * shape * band).sum(1)) / safe
    left_over = (data - band - rate[:, None] * shape) ** 2 * w * (abs(d) > 3)
    chi = gaussian_filter1d(left_over.sum(1), sigma) / np.maximum(gaussian_filter1d(((w > 0) & (abs(d) > 3)).sum(1).astype(float), sigma), 1)
    return band * ok, spread, np.where(chi > 1.5, np.sqrt(chi), 1.0)


def single(cfg: Config, folder: Path, ra: float, dec: float, flat: bool = False) -> Single | None:
    """Extract a position from one detector product; None when its trace misses the detector.

    ``flat``: only the 1D spectrum (no rectified image), for the quick search.
    """
    meta, src, rows, residual, error = _product(str(folder))
    i = _match(src, ra, dec)
    if i is not None:
        s = slice(int(rows["start"][i]), int(rows["start"][i + 1]))
        y, x, wave, dwave, own, contam = (np.array(rows[k][s]) for k in ("y", "x", "wave", "dwave", "own", "contam"))
        kind = int(src["kind"][i])
    elif off_image(src, ra, dec):
        return None
    else:  # not in the catalog: a point source on the residual image, trace predicted from the exposure
        r = _predicted(cfg, meta, ra, dec)
        if r is None:
            return None
        y, x, wave, dwave = r.y, r.x, r.wave, r.dwave
        own, contam, kind = np.zeros(len(y)), np.full(len(y), np.nan), 0
    if len(y) < 20:
        return None
    lo, hi = max(0, int(x.min()) - 40), min(NPIX, int(x.max()) + 41)
    if hi - lo < 10:
        return None
    y0 = int(y.min())
    res = np.array(residual[y0:int(y.max()) + 1, lo:hi], np.float32)
    err = np.array(error[y0:int(y.max()) + 1, lo:hi], np.float32)
    iv = np.where(np.isfinite(res) & (err > 0), 1 / np.maximum(err, 1e-6) ** 2, 0).astype(np.float32)
    res = np.nan_to_num(res)
    yy, xx = (y - y0).astype(np.int32), np.asarray(x, float) - lo
    tables = _tables(str(folder))
    half = int(max(10, min(24, 2.5 * profiles.RADII[kind])))
    # local sky residual: side columns, median over 100 rows
    col = np.arange(res.shape[1])[None, :] - xx[:, None]
    side = np.where((abs(col) > half + 1) & (abs(col) < half + 14) & (iv[yy] > 0), res[yy], np.nan)
    level = np.array([np.nanmedian(side[a:a + 100]) if np.isfinite(side[a:a + 100]).sum() > 100 else 0.0
                      for a in range(0, len(yy), 100)])
    back = np.interp(np.arange(len(yy)), np.arange(len(level)) * 100 + 50, level)
    res[yy] -= back[:, None].astype(np.float32)
    bands, spread, excess = local_background(res, iv, yy, xx, own.astype(float), tables[kind], half + 14)
    start = np.array([0, len(yy)])
    k, h = np.array([kind], np.int32), np.array([half], np.int64)
    col = np.rint(xx).astype(int)[:, None] + np.arange(-half - 14, half + 15)
    ok = (col >= 0) & (col < res.shape[1])
    res[np.repeat(yy, col.shape[1])[ok.ravel()], col[ok]] -= bands[ok]
    iv[yy] /= excess[:, None] ** 2
    rate, weight = kernels.horne(res, iv, start, yy, xx, own.astype(float), k, h, tables, 0.0, meta["noise_slope"])
    weight = weight / (1 + weight * spread)   # the background under the trace is known only so well
    shape = np.interp(np.arange(-half - 14, half + 15) + np.rint(xx)[:, None] - xx[:, None], profiles.GRID, tables[kind])
    crossed = (bands * shape).sum(1) / (shape**2 * ok).sum(1).clip(1e-9)
    image = ivar2 = np.zeros((0, 0))
    if not flat:
        image, ivar2 = _rectify(res, iv, start, yy, xx, own.astype(float), k, h, tables)
    wave, dwave = wave.astype(float), dwave.astype(float)
    resp = _response(cfg, meta["element"], meta["sca"]).at(wave, dwave, float(x.mean()), float(y.mean()))
    resp = resp * flatfix.sensitivity(cfg, meta["element"], meta["sca"], x, y)
    use = (weight > 0) & (resp > 0.03 * resp.max())
    with np.errstate(divide="ignore", invalid="ignore"):
        flux = np.where(use, rate / resp, np.nan)
        e = np.where(use, 1 / np.sqrt(weight) / resp, np.nan)
        cf = np.where(use, contam / resp, np.nan)
        crossed = np.where(use, crossed / resp, np.nan)
    wave = wave - wave_offset(cfg, meta["element"], meta["sca"]) * dwave   # after the response, which was measured on the uncorrected scale
    b = use & in_core(meta["element"], wave)
    if b.sum() < 20:
        return None
    return Single(meta["stem"], wave, dwave, flux, e, cf, image, ivar2, kind, float(np.median((flux / e)[b])), crossing=crossed)


def _rebin(wave: np.ndarray, dwave: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Overlap (Angstrom) of native rows with output bins: triplets (bin, row, length)."""
    lo, hi = wave - dwave / 2, wave + dwave / 2
    first = np.clip(np.searchsorted(edges, lo, side="right") - 1, 0, len(edges) - 2)
    b, r, w = [], [], []
    for step in range(6):
        k = np.minimum(first + step, len(edges) - 2)
        ov = np.minimum(hi, edges[k + 1]) - np.maximum(lo, edges[k])
        ok = (ov > 0) & (first + step < len(edges) - 1)
        b.append(k[ok])
        r.append(np.flatnonzero(ok))
        w.append(ov[ok])
    return np.concatenate(b), np.concatenate(r), np.concatenate(w)


def roll_groups(pa: np.ndarray, gap: float = 4.0) -> np.ndarray:
    """Group index per exposure: position angles (deg) belong together until a gap above ``gap``.

    A line of a neighbor r arcsec away along the dispersion moves by r sin(difference) between two angles: 1 degree does not
    separate it from the source's own. Rounding to 3 degrees once made 175 and 176 two independent rolls.
    """
    order = np.argsort(np.asarray(pa, float) % 360)
    a = np.asarray(pa, float)[order] % 360
    label = np.concatenate(([0], np.cumsum(np.diff(a) > gap)))
    if len(a) > 1 and label[-1] > 0 and a[0] + 360 - a[-1] <= gap:
        label[label == label[-1]] = 0
    out = np.empty(len(a), int)
    out[order] = label
    return out


def drop_one_sided(F: np.ndarray, V: np.ndarray, group: np.ndarray, width: int = 9, nsigma: float = 5.0,
                   fraction: float = 0.25) -> np.ndarray:
    """Values to reject where roll angles disagree: the brighter side, because unmodeled light only adds flux.

    Emission of the source shows at every roll; a neighbor's zeroth order or trace edge moves with the roll. The means
    per roll group are compared over ``width`` bins; a difference above ``nsigma`` and ``fraction`` of the fainter mean
    marks the brighter group in those bins.
    """
    bad = np.zeros(F.shape, bool)
    groups = [g for g in np.unique(group) if np.isfinite(F[group == g]).any()]
    if len(groups) < 2:
        return bad
    mean, var = np.full((2, len(groups), F.shape[1]), np.nan)
    kernel = np.ones(width)
    for i, g in enumerate(groups):
        w = np.where(np.isfinite(F[group == g]) & (V[group == g] > 0), 1 / V[group == g], 0)
        a = np.convolve((w * np.nan_to_num(F[group == g])).sum(0), kernel, "same")
        b = np.convolve(w.sum(0), kernel, "same")
        with np.errstate(divide="ignore", invalid="ignore"):
            mean[i], var[i] = np.where(b > 0, a / b, np.nan), np.where(b > 0, 1 / b, np.nan)
    low = np.where(np.isfinite(mean), mean, np.inf).argmin(axis=0)
    k = np.arange(F.shape[1])
    for i, g in enumerate(groups):
        with np.errstate(invalid="ignore"):
            excess = mean[i] - mean[low, k]
            high = (excess > nsigma * np.sqrt(var[i] + var[low, k])) & (excess > fraction * abs(mean[low, k]))
        bad[group == g] = high
    return bad


def combine(singles: list[Single], element: str, ra: float, dec: float, clip: float = 4.5) -> Spectrum:
    """Inverse-variance mean over exposures on the common grid; outliers against the median are clipped (3+ exposures)."""
    edges = wave_edges(element)
    nb, width = len(edges) - 1, np.diff(edges)
    F, V, C, X = (np.full((len(singles), nb), np.nan) for _ in range(4))
    shape = nb, 2 * HALF2D + 1
    I2, W2, N2 = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    cube, noise = np.full((len(singles), *shape), np.nan, np.float32), np.full((len(singles), nb), np.nan, np.float32)
    for j, s in enumerate(singles):
        b, r, w = _rebin(s.wave, FOOTPRINT * s.dwave, edges)
        ok = np.isfinite(s.flux[r])
        cover = np.bincount(b[ok], w[ok], nb)
        good = cover > COVER * FOOTPRINT * width
        with np.errstate(divide="ignore", invalid="ignore"):
            F[j] = np.where(good, np.bincount(b[ok], (w * s.flux[r])[ok], nb) / cover, np.nan)
            # a row shared by two bins enters both; counting its variance per length keeps the summed information right
            V[j] = np.where(good, np.bincount(b[ok], (w * s.err[r] ** 2 * FOOTPRINT * s.dwave[r])[ok], nb) / cover**2, np.nan)
            C[j] = np.where(good, np.bincount(b[ok], (w * np.nan_to_num(s.contam[r]))[ok], nb) / cover, np.nan)
            if getattr(s, "crossing", None) is not None:
                X[j] = np.where(good, np.bincount(b[ok], (w * np.nan_to_num(s.crossing[r]))[ok], nb) / cover, np.nan)
        pixel = np.full(shape, np.nan)
        for c in range(2 * HALF2D + 1):
            iv = s.ivar[r, c] * w
            i2, w2, n2 = (np.bincount(b, v, nb) for v in (iv * s.image[r, c], iv, iv * FOOTPRINT * s.dwave[r]))
            I2[:, c], W2[:, c], N2[:, c] = I2[:, c] + i2, W2[:, c] + w2, N2[:, c] + n2
            with np.errstate(divide="ignore", invalid="ignore"):
                cube[j, :, c] = np.where(w2 > 0, i2 / w2, np.nan)
                pixel[:, c] = np.where(w2 > 0, np.sqrt(n2) / w2, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # bins without data
            noise[j] = np.nanmedian(pixel, axis=1)
    if len(singles) >= 3:
        with np.errstate(invalid="ignore"):
            med = np.nanmedian(F, axis=0)
            scatter = 1.4826 * np.nanmedian(abs(F - med), axis=0)
            bad = abs(F - med) > clip * np.sqrt(V + (0.5 * scatter) ** 2 + (0.05 * med) ** 2)
        F[bad] = np.nan
    group, rolls = roll_groups([s.pa for s in singles]), []
    for g in np.unique(group):
        iw = np.where(np.isfinite(F[group == g]) & (V[group == g] > 0), 1 / V[group == g], 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            rolls.append(((iw * np.nan_to_num(F[group == g])).sum(0) / iw.sum(0), iw.sum(0) ** -0.5))
    one_sided = drop_one_sided(F, V, group)
    F[one_sided] = np.nan
    w = np.where(np.isfinite(F) & (V > 0), 1 / V, 0)
    tot = w.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        flux = np.where(tot > 0, np.nansum(np.nan_to_num(F) * w, 0) / tot, np.nan)
        err = np.where(tot > 0, tot**-0.5, np.nan)
        contam = np.where(tot > 0, np.nansum(np.nan_to_num(C) * w, 0) / tot, np.nan)
        crossing = np.where(tot > 0, np.nansum(np.nan_to_num(X) * w, 0) / tot, np.nan)
        chi = (F - flux) * np.sqrt(w)
        image = np.where(W2 > 0, I2 / W2, np.nan)
        image_err = np.where(W2 > 0, np.sqrt(N2) / W2, np.nan)
    n = (w > 0).sum(0)
    # agreement between exposures beyond the formal errors
    many = n >= 3
    ratio = 1.0
    if len(singles) >= 3 and many.sum() > 50:
        c = chi[:, many] * np.sqrt(n[many] / (n[many] - 1))
        ratio = float(1.4826 * np.nanmedian(abs(c[w[:, many] > 0])))
    spec = Spectrum(ra, dec, element, edges, flux, err * max(1.0, ratio), contam, n, image, singles, rolls=[(f, e * max(1.0, ratio)) for f, e in rolls],
                    image_err=image_err, cube=cube, noise=noise, crossing=crossing)
    spec.info = {"one_sided": round(float(one_sided.any(axis=0).mean()), 3), "n_exposures": len(singles), "error_scale": round(max(1.0, ratio), 3), "kind": int(np.median([s.kind for s in singles]))}
    return spec


def products_for(cfg: Config, index: Table, ra: float, dec: float, element: str) -> tuple[list[Path], list[str]]:
    """Detector images whose first order can hold this position: finished product folders and missing L2 paths."""
    rows = ix.near(index, ra, dec, element)
    done, missing = [], []
    for r in rows:
        p = cfg.product(str(r["stem"]))
        (done if (p / "meta.json").exists() else missing).append(p if (p / "meta.json").exists() else str(r["path"]))
    return done, missing


def quick_peak(cfg: Config, index: Table, ra: float, dec: float, element: str) -> tuple[float, int]:
    """Highest line S/N of a fast 1D stack (no 2D, no clipping), and the number of exposures: the filter before a full extraction.

    See :func:`romanspec.lines.peak_snr` for the use of the roll angles.
    """
    from .lines import peak_snr
    done, _ = products_for(cfg, index, ra, dec, element)
    singles = [s for s in (single(cfg, p, ra, dec, flat=True) for p in done) if s is not None]
    if not singles:
        return 0.0, 0
    edges = wave_edges(element)
    nb = len(edges) - 1
    pa = _angles(index)
    num, den = {}, {}
    for s, g in zip(singles, roll_groups([pa[s.stem] for s in singles]), strict=True):
        b, r, w = _rebin(s.wave, FOOTPRINT * s.dwave, edges)
        ok = np.isfinite(s.flux[r]) & (s.err[r] > 0)
        b, r, w = b[ok], r[ok], w[ok]
        iv = w / (s.err[r] ** 2 * FOOTPRINT * s.dwave[r])
        num[g] = num.get(g, 0) + np.bincount(b, iv * s.flux[r], nb)
        den[g] = den.get(g, 0) + np.bincount(b, iv, nb)
    wave = 0.5 * (edges[1:] + edges[:-1])
    ok = in_band(element, wave)
    return peak_snr(np.array(list(num.values())), np.array(list(den.values())), ok, element), len(singles)


_ANGLES: dict[int, dict[str, float]] = {}


def _angles(index: Table) -> dict[str, float]:
    if id(index) not in _ANGLES:
        _ANGLES[id(index)] = dict(zip(np.asarray(index["stem"]).astype(str), np.asarray(index["pa"], float), strict=True))
    return _ANGLES[id(index)]


def extract(cfg: Config, index: Table, ra: float, dec: float, element: str) -> Spectrum | None:
    """Extract and combine one position in one element from the finished products."""
    done, missing = products_for(cfg, index, ra, dec, element)
    if missing:
        log.debug("%.5f %.5f %s: %d nearby images without a product", ra, dec, element, len(missing))
    singles = [s for s in (single(cfg, p, ra, dec) for p in done) if s is not None]
    row = {str(n): i for i, n in enumerate(index["stem"])}
    for s in singles:
        s.pa, s.exptime = float(index["pa"][row[s.stem]]), float(index["exptime"][row[s.stem]])
    if not singles:
        return None
    return combine(singles, element, ra, dec)


def write(spec: Spectrum, path: Path, header: dict | None = None) -> None:
    """Write SPEC1D (combined), SPEC2D and ERR2D (rectified, DN/s), SINGLE and SINGLE2D (per exposure) to one FITS file."""
    pri = fits.PrimaryHDU()
    h = pri.header
    h["RA"], h["DEC"], h["ELEMENT"] = spec.ra, spec.dec, spec.element
    h["NEXP"], h["MEDSNR"] = spec.info["n_exposures"], (round(spec.snr, 3), "median S/N per bin")
    h["ERRSCALE"] = (spec.info["error_scale"], "applied to err: scatter between exposures")
    h["ONESIDED"] = (spec.info["one_sided"], "fraction of bins where the brighter roll was rejected")
    h["PROFR50"] = (float(profiles.RADII[spec.info["kind"]] * profiles.PIXEL), "arcsec, exponential profile, 0 = point source")
    for k, v in (header or {}).items():
        if v is not None and not (isinstance(v, float) and not np.isfinite(v)):
            h[k] = v
    unit = "erg s-1 cm-2 Angstrom-1"
    one = fits.BinTableHDU(Table({"wave": spec.wave, "wave_lo": spec.edges[:-1], "wave_hi": spec.edges[1:], "flux": spec.flux,
                                  "err": spec.err, "contam": spec.contam, "n": spec.n,
                                  "crossing": np.full(len(spec.flux), np.nan) if spec.crossing is None else spec.crossing,
                                  "trust": np.full(len(spec.flux), -1, np.int16) if spec.trust is None else spec.trust.astype(np.int16)}), name="SPEC1D")
    for i, u in ((1, "Angstrom"), (2, "Angstrom"), (3, "Angstrom"), (4, unit), (5, unit), (6, unit), (8, unit)):
        one.header[f"TUNIT{i}"] = u
    two = fits.ImageHDU(spec.image.T.astype(np.float32), name="SPEC2D")
    two.header["BUNIT"] = "DN/s"
    err = fits.ImageHDU(spec.image_err.T.astype(np.float32), name="ERR2D")
    err.header["BUNIT"] = "DN/s"
    # lossy to 1/16 of the pixel noise (Rice), about four times smaller than the plain cube
    cube = fits.CompImageHDU(np.transpose(spec.cube, (0, 2, 1)), name="SINGLE2D", compression_type="RICE_1", quantize_level=16)
    cube.header["BUNIT"] = "DN/s"
    n = max(len(s.wave) for s in spec.singles)
    pad = lambda a: np.pad(np.asarray(a, np.float32), (0, n - len(a)), constant_values=np.nan)
    each = fits.BinTableHDU(Table({"exposure": [s.stem for s in spec.singles], "snr": [s.snr for s in spec.singles],
                                   "pa": [s.pa for s in spec.singles], "exptime": [s.exptime for s in spec.singles],
                                   "noise": spec.noise,
                                   **{k: np.array([pad(getattr(s, k)) for s in spec.singles]) for k in ("wave", "flux", "err", "contam")}}),
                            name="SINGLE")
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.HDUList([pri, one, two, each, err, cube]).writeto(path, overwrite=True)
