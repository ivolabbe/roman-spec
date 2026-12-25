"""Time and memory of an extraction, predicted from its work and learned from every task that has run.

decision of 2026-12-24, after limits taken from one field had failed in the next ones: "you should be able to predict duration as a function of
depth / # exposures, so learn actively from that as a basic skill". The work of a patch of sky is the number of its sources with data, their
exposures summed, and its detector images. Each finished task writes these with its time and memory (:func:`record`); :func:`learn` fits them;
:func:`plan` cuts the field into patches of equal work and says what to ask SLURM for. Over 354 tasks of seven deliveries the exposures
predict the time of the grism within a factor of 2.6, the number of spectra alone within 8.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.table import Table
from scipy.optimize import nnls
from scipy.spatial import cKDTree

from .config import Config
from .index import REACH

SIDE = 0.0705          # deg, radius of a circle with the area of a detector: images that hold a spectrum of a source
IMAGE_GB = 0.0668      # one detector image in shared memory
RECENT = 600           # tasks that the fit uses: the code changes
REFERENCE = 0.3        # weight of a reference task: it decides only what the measured tasks leave open
FEWEST = 30            # below, the first fit (:data:`FIRST`) is used
EMPTY = 0.036          # core seconds of a source with images in reach and none on it; without images in reach it is skipped (58 prism tasks, 2026-12-24)
TERMS = ("spectra", "source_exposures", "images")
#: Core seconds per task, spectrum, exposure of a source and image; measured over predicted time that 98% stay below; GB per process.
#: Fitted on 2026-12-24. Prism: from 165 tasks of EDF-N and EDF-S after :data:`romanspec.extract.FAR`; before, the fit gave 15 s per image, which
#: is how the search for that waste began.
FIRST = {"grism": ((106.0, 0.099, 0.024, 0.0), 2.3, 0.6), "prism": ((51.0, 0.12, 0.019, 1.5), 3.0, 0.5)}


@dataclass
class Model:
    """Core seconds of a task as ``start + sum(rate * work)``."""

    rates: np.ndarray   # start, then TERMS
    spread: float       # factor above the prediction that 98% of the tasks stay below
    process_gb: float   # memory of one process
    n: int              # tasks behind it

    def core_seconds(self, spectra: np.ndarray, source_exposures: np.ndarray, images: np.ndarray) -> np.ndarray:
        """Predicted core seconds of tasks."""
        return self.rates[0] + self.rates[1] * spectra + self.rates[2] * source_exposures + self.rates[3] * images


@dataclass
class Plan:
    """Patches of a field and what one task of them needs."""

    task: np.ndarray    # task of each source
    tasks: int
    cores: int
    seconds: float      # predicted, of the longest task
    limit: int          # minutes to ask for
    memory: int         # GB to ask for


def record(cfg: Config, element: str, spectra: int, source_exposures: int, images: int, nproc: int, seconds: float) -> None:
    """Write down what a finished task took."""
    job, task = os.environ.get("SLURM_ARRAY_JOB_ID", ""), os.environ.get("SLURM_ARRAY_TASK_ID", "")
    if not job:
        return
    peak = Path("/sys/fs/cgroup/memory.peak")
    out = cfg.work / "cost" / f"extract_{element}_{job}_{task}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"spectra": int(spectra), "source_exposures": int(source_exposures), "images": int(images), "nproc": nproc,
                               "seconds": round(float(seconds), 1), "gb": int(peak.read_text()) / 1e9 if peak.exists() else None}))


def reference(element: str) -> list[dict]:
    """Tasks of all depths and sizes as :data:`FIRST` has them.

    They stay in every fit: from the tasks of one deep field alone, exposures and images could not be told from a constant, and a shallow field
    got 4 tasks where it needs 10 (2026-12-24).
    """
    model = Model(np.array(FIRST[element][0]), 1.0, 0.0, 0)
    work = [(n, n * depth, images) for n in (300, 1500, 6000) for depth in (3, 10, 40) for images in (20, 100, 400)]
    return [{"spectra": n, "source_exposures": e, "images": i, "nproc": 1, "seconds": float(model.core_seconds(n, e, i)), "gb": None} for n, e, i in work]


def fit(rows: list[dict], element: str) -> Model:
    """Fit of the recorded tasks and of :func:`reference`; relative errors count, so that short and long tasks weigh the same."""
    if len(rows) < FEWEST:
        rates, spread, gb = FIRST[element]
        return Model(np.array(rates), spread, gb, 0)
    held = rows + reference(element)
    w = np.r_[np.ones(len(rows)), np.full(len(held) - len(rows), REFERENCE)]
    y = np.array([r["seconds"] * r["nproc"] for r in held], float)
    m = np.stack([np.ones(len(held)), *(np.array([r[k] for r in held], float) for k in TERMS)], axis=1)
    rates, _ = nnls(m / y[:, None] * w[:, None], w)
    y, m = y[:len(rows)], m[:len(rows)]
    model = Model(rates, 1.0, FIRST[element][2], len(rows))
    model.spread = float(max(np.percentile(y / model.core_seconds(*m[:, 1:].T), 98), 1.2))
    gb = np.array([(r["gb"] - IMAGE_GB * r["images"]) / r["nproc"] for r in rows if r.get("gb")])
    if len(gb) >= FEWEST:
        model.process_gb = float(np.percentile(gb, 98))
    return model


def learn(cfg: Config, element: str) -> Model:
    """The model from the latest finished tasks of this work directory."""
    files = sorted((cfg.work / "cost").glob(f"extract_{element}_*.json"), key=lambda p: p.stat().st_mtime)[-RECENT:]
    return fit([json.loads(f.read_text()) for f in files], element)


def _flat(ra: np.ndarray, dec: np.ndarray, dec0: float) -> np.ndarray:
    return np.c_[np.asarray(ra, float) * np.cos(np.deg2rad(dec0)), np.asarray(dec, float)]


def plan(index: Table, ra: np.ndarray, dec: np.ndarray, model: Model, cores: int = 8, seconds: float = 300, most: int = 600) -> Plan:
    """Contiguous patches with the same predicted time, about ``seconds`` each, for sources at ``ra``, ``dec`` and the images of ``index``."""
    dec0 = float(np.median(dec))
    images, sources = cKDTree(_flat(index["ra"], index["dec"], dec0)), _flat(ra, dec, dec0)
    exposures = np.asarray(images.query_ball_point(sources, SIDE, return_length=True))
    empty = (exposures == 0) & np.isfinite(images.query(sources, distance_upper_bound=REACH)[0])
    each = np.where(exposures > 0, model.rates[1] + model.rates[2] * exposures, np.where(empty, EMPTY, 1e-6))
    order = np.lexsort((np.asarray(ra, float), np.floor(np.asarray(dec, float) / 0.05)))
    near = images.query_ball_point(sources[order[::max(1, len(order) // 2000)]], REACH, return_length=True)
    room = seconds * cores - model.rates[0] - model.rates[3] * 1.5 * np.median(near)
    n = int(np.clip(np.ceil(each.sum() / max(room, 0.4 * seconds * cores)), 1, min(most, len(order))))
    task = np.empty(len(order), int)
    done = np.cumsum(each[order])
    task[order] = np.minimum((done - each[order] / 2) / done[-1] * n, n - 1).astype(int)
    count = lambda v: np.bincount(task, v, n)  # noqa: E731
    held = np.array([len(set().union(*images.query_ball_point(sources[task == k][::5], REACH))) if (task == k).any() else 0 for k in range(n)])
    longest = float(((model.core_seconds(count(exposures > 0), count(exposures.astype(float)), held) + EMPTY * count(empty)) / cores).max())
    return Plan(task, n, cores, longest, int(np.ceil(max(longest * model.spread * 1.1 / 60 + 2, 6))),
                int(np.ceil(1.1 * IMAGE_GB * held.max() + 1.2 * model.process_gb * cores + 2)))
