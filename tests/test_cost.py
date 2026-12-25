"""Prediction of time and memory from the work of a patch."""
import json

import numpy as np
from astropy.table import Table

from romanspec import cost


def rows(rng: np.random.Generator, n: int = 200) -> list[dict]:
    out = []
    for _ in range(n):
        spectra, depth, images = rng.integers(200, 3000), rng.uniform(3, 60), rng.integers(20, 800)
        work = 100 + 0.1 * spectra + 0.03 * spectra * depth + 2 * images
        out.append({"spectra": int(spectra), "source_exposures": int(spectra * depth), "images": int(images), "nproc": 8,
                    "seconds": work / 8 * np.exp(rng.normal(0, 0.15)), "gb": 0.0668 * images + 8 * 0.5})
    return out


def test_the_time_follows_the_exposures_and_is_learned_from_finished_tasks() -> None:
    model = cost.fit(rows(np.random.default_rng(1)), "grism")
    shallow, deep = (model.core_seconds(2000, 2000 * n, 100) for n in (5, 50))
    assert abs(shallow / (100 + 200 + 300 + 200) - 1) < 0.15 and abs(deep / (100 + 200 + 3000 + 200) - 1) < 0.1
    assert 1.2 <= model.spread < 1.6 and abs(model.process_gb - 0.5) < 0.01
    assert cost.fit([], "prism").n == 0


def test_patches_have_equal_work_where_the_depth_changes() -> None:
    """Patches with equal numbers of sources took 11 to 685 s in one field: 60% of the sources of some lay outside all images."""
    rng = np.random.default_rng(2)
    ra, dec = rng.uniform(149.5, 150.5, 20000), rng.uniform(1.5, 2.5, 20000)
    shallow = Table({"ra": rng.uniform(149.5, 150.0, 60), "dec": rng.uniform(1.5, 2.5, 60)})
    deep = Table({"ra": rng.uniform(150.0, 150.5, 900), "dec": rng.uniform(1.5, 2.5, 900)})
    index = Table({c: np.concatenate((shallow[c], deep[c])) for c in ("ra", "dec")})
    model = cost.Model(np.array([0.0, 0.1, 0.03, 0.0]), 2.0, 0.5, 100)
    p = cost.plan(index, ra, dec, model, cores=8, seconds=60)
    depth = np.array([(np.hypot(index["ra"] - a, index["dec"] - d) < cost.SIDE).sum() for a, d in zip(ra, dec, strict=True)])
    work = np.bincount(p.task, 0.1 * (depth > 0) + 0.03 * depth, p.tasks) / 8
    assert p.tasks > 5 and work.max() / np.median(work) < 1.3 and abs(np.median(work) / 60 - 1) < 0.4
    assert p.limit * 60 > work.max() * 2 and set(p.task) == set(range(p.tasks))


def test_sources_beside_the_images_count_and_those_far_away_do_not() -> None:
    """One task of PFAC got 105,449 sources without data, counted as free, and ran into its limit (2026-12-24)."""
    rng = np.random.default_rng(4)
    index = Table({"ra": rng.uniform(149.9, 150.1, 60), "dec": rng.uniform(1.9, 2.1, 60)})
    ra, dec = rng.uniform(149.9, 150.1, 5000), rng.uniform(1.9, 2.1, 5000)
    beside, far = rng.uniform(1.81, 1.82, 100000), rng.uniform(0.0, 1.0, 100000)
    model = cost.Model(np.array([0.0, 0.1, 0.03, 0.0]), 2.0, 0.5, 100)
    plan = lambda d: cost.plan(index, np.r_[ra, rng.uniform(149.9, 150.1, len(d))], np.r_[dec, d], model, cores=8, seconds=60)  # noqa: E731
    alone = plan(np.empty(0))
    assert plan(far).tasks == alone.tasks and abs(plan(far).seconds / alone.seconds - 1) < 0.05
    assert plan(beside).tasks > alone.tasks + 3 and np.bincount(plan(beside).task).max() * cost.EMPTY / 8 < 120


def test_a_finished_task_is_written_down(tmp_path, monkeypatch) -> None:
    from types import SimpleNamespace
    cfg = SimpleNamespace(work=tmp_path)
    cost.record(cfg, "grism", 10, 100, 5, 8, 12.0)
    assert not (tmp_path / "cost").exists()   # not a SLURM task
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "7")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "3")
    cost.record(cfg, "grism", 10, 100, 5, 8, 12.0)
    assert json.loads((tmp_path / "cost/extract_grism_7_3.json").read_text())["source_exposures"] == 100
    assert cost.learn(cfg, "grism").n == 0   # too few to fit


def test_tasks_of_one_deep_field_do_not_spoil_the_prediction_for_a_shallow_one() -> None:
    """160 tasks of EDF-N prism, all alike, gave PFAC 4 tasks: the fit called their time a constant."""
    rng, rate = np.random.default_rng(3), cost.FIRST["prism"][0]
    deep = []
    for _ in range(160):
        n = int(rng.integers(400, 600))
        y = rate[0] + rate[1] * n + rate[2] * n * 30 + rate[3] * 300
        deep.append({"spectra": n, "source_exposures": 30 * n, "images": 300, "nproc": 8, "seconds": y / 8 * np.exp(rng.normal(0, 0.3)), "gb": None})
    truth = rate[0] + rate[1] * 6000 + rate[2] * 6000 * 5 + rate[3] * 60
    assert 0.6 < cost.fit(deep, "prism").core_seconds(6000, 30000, 60) / truth < 1.6
