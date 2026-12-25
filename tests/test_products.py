"""Detector products that are made again, images without a product, and the freeze of a delivery."""
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from romanspec import config, deliver, detector, extract, redshift, summary


@pytest.fixture
def cfg(tmp_path: Path) -> config.Config:
    """A field with two sources and one frozen release, below ``root/work/v1``."""
    d = tmp_path / "release/x_roman_v1/catalog"
    d.mkdir(parents=True)
    Table({"id": [1, 2], "ra": [10.0, 10.01], "dec": [0.0, 0.0], "f_f158": [100.0, 50.0], "e_f158": [1.0, 1.0]}).write(d / "selection_v1.fits")
    (d.parent / "FROZEN.json").write_text("{}")
    day = tmp_path / "census_2026-01-01"
    day.mkdir()
    (day / "detector.tsv").write_text("")
    (tmp_path / "code").mkdir()
    return config.Config((), tmp_path / "root/work/v1", tmp_path / "gaia", {}, {"x": str(tmp_path / "release/x_roman_v*/catalog/selection_v*.fits")},
                         code=str(tmp_path / "code"), release=str(tmp_path / "release"), census=str(tmp_path / "census_*/detector.tsv"), run="_t")


def product(cfg: config.Config, stem: str, **meta: object) -> Path:
    out = cfg.product(stem)
    out.mkdir(parents=True)
    np.save(out / "residual.npy", np.zeros((4, 4), np.float16))
    np.save(out / "error.npy", np.ones((4, 4), np.float16))
    np.savez(out / "rows.npz", start=np.array([0, 1]), tables=np.zeros((2, 3)))
    Table({"ra": [10.0], "dec": [0.0], "kind": [0]}).write(out / "sources.fits")
    (out / "meta.json").write_text(json.dumps({"field": "x"} | meta))
    return out


def test_a_product_of_another_catalog_is_not_current(cfg: config.Config) -> None:
    from romanspec import sources
    product(cfg, "a_wfi01", catalog=sources.fingerprint(cfg, "x"), noise_slope=0.1)
    product(cfg, "b_wfi01", catalog="older", noise_slope=0.1)
    product(cfg, "c_wfi01")
    product(cfg, "e_wfi01", catalog=sources.fingerprint(cfg, "x"))   # from before the weights without the noise of the source itself
    assert [detector.current(cfg, s) for s in ("a_wfi01", "b_wfi01", "c_wfi01", "d_wfi01", "e_wfi01")] == [True, False, False, False, False]


def test_an_image_outside_the_catalog_is_skipped_until_the_releases_change(cfg: config.Config) -> None:
    out = product(cfg, "a_wfi01", catalog="older")
    assert isinstance(detector._skip(cfg, "a_wfi01", "no release catalog covers 1 2"), detector.Outside)
    assert not (out / "meta.json").exists() and detector.current(cfg, "a_wfi01")
    (out / "skip.json").write_text(json.dumps({"why": "", "releases": "x_roman_v0"}))
    assert not detector.current(cfg, "a_wfi01")


def test_a_reader_notices_that_the_product_is_made_again(cfg: config.Config, monkeypatch) -> None:
    out = product(cfg, "a_wfi01", made=1.0)
    assert extract._product.__wrapped__(str(out))[0]["made"] == 1.0
    original = extract.mapped

    def meanwhile(path: Path) -> dict:
        (out / "meta.json").write_text(json.dumps({"field": "x", "made": 2.0}))
        return original(path)
    monkeypatch.setattr(extract, "mapped", meanwhile)
    with pytest.raises(RuntimeError, match="made again"):
        extract._product.__wrapped__(str(out))


def test_replaced_file_leaves_open_readers_alone(tmp_path: Path) -> None:
    f = tmp_path / "a.npy"
    np.save(f, np.zeros(5))
    old = np.load(f, mmap_mode="r")
    detector.replace(f, lambda h: np.save(h, np.ones(5)))
    t = Table({"a": [1]})
    detector.replace(tmp_path / "t.fits", lambda h: t.write(h, format="fits"))
    assert old.sum() == 0 and np.load(f).sum() == 5 and len(Table.read(tmp_path / "t.fits")) == 1
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.npy", "t.fits"]


def test_lost_images_are_named_and_images_outside_are_not(cfg: config.Config) -> None:
    product(cfg, "a_0001_wfi01")
    detector._skip(cfg, "a_0001_wfi02", "no source traces on the detector")
    cfg.registration("b_0001").parent.mkdir(parents=True)
    cfg.registration("b_0001").write_text("")
    stems = ["a_0001_wfi01", "a_0001_wfi02", "b_0001_wfi01", "c_0001_wfi01", "c_0001_wfi02", "d_0001_wfi01"]
    t = Table({"stem": stems, "exposure": [s.split("_wfi")[0] for s in stems], "ra": [10.0] * 5 + [50.0], "dec": [0.0] * 6, "exptime": [98.0] * 6})
    got = summary.lost_images(cfg, t, "x")
    assert {k: (v["images"], v["why"].split(":")[0]) for k, v in got.items()} == {"b_0001": (1, "reduction failed"), "c_0001": (2, "not aligned")}


def test_older_spectra_may_be_delivered_when_all_their_lines_were_measured_again(tmp_path: Path) -> None:
    (tmp_path / "code_0.txt").write_text("1234567 _t x_roman_v1\n")
    Table({"name": ["x_1"], "written": [False]}).write(tmp_path / "summary_0.ecsv")
    for i in range(2):
        (tmp_path / f"measured_{i}.ecsv").touch()
    (tmp_path / "measure_code_0.txt").write_text(deliver.commit() + "\n")
    assert not deliver.remeasured(tmp_path)   # one of two tables is old
    with pytest.raises(SystemExit, match="was extracted with"):
        deliver.make(tmp_path, tmp_path / "out", "x", "grism", "v2")
    (tmp_path / "measure_code_1.txt").write_text(deliver.commit() + "\n")
    assert deliver.remeasured(tmp_path)


@pytest.mark.parametrize("passes", [True, False])
def test_only_a_delivery_that_passes_the_check_becomes_the_newest(cfg: config.Config, monkeypatch, passes: bool) -> None:
    src = cfg.root / "out/x_grism_v2"
    src.mkdir(parents=True)
    cfg.done("x", "grism").parent.mkdir(parents=True)
    (src / "code_0.txt").write_text(f"{deliver.commit()} _t x_roman_v1\n")
    n = 3
    base = {"name": [f"x_{i}" for i in range(n)], "z": [1.0] * n, "z_err": [0.1] * n, "zq": [2] * n, "dchi2": [9.0] * n, "margin": [9.0] * n, "lines": ["ha,oiii"] * n}
    Table(base | {"n_credible": [1, 0, 0], "written": [True, True, False]}).write(src / "summary_0.ecsv")
    Table({k: v[:1] for k, v in base.items()} | {"z": [2.0], "size": [0.9], "n_credible": [1]} | {k: [v] for k, v in (redshift.NO_PRIOR | {"z_prior": 1.5}).items()} | {c: [1] for c in deliver.NEEDED}).write(src / "measured_0.ecsv")
    for i in range(2):
        fits.PrimaryHDU().writeto(src / f"x_{i}_grism.fits")
    cfg = replace(cfg, fields={"x": {"area": [10.0, 0.0, 3600]}})
    monkeypatch.setattr(deliver, "describe", lambda *_: {})
    (Path(cfg.code) / "check_spectra_delivery.py").write_text(f"import sys\nassert '--catalog' in sys.argv\nsys.exit({int(not passes)})\n")
    latest = cfg.root / "deliver/LATEST_x_grism"
    if passes:
        dst = deliver.freeze(cfg, "x", "grism", "v2", 7)
        t, m = Table.read(dst / "summary.fits"), Table.read(dst / "measured.fits")
        assert len(t) == 2 and t["z"].tolist() == [2.0, 1.0] and t["z_prior"][0] == 1.5 and t["zq"].tolist() == [2, 0] and not m["bl_good"][0]
        assert latest.read_text().strip() == str(dst) and cfg.done("x", "grism").read_text().split()[1:] == ["x_roman_v1", "7"]
        with pytest.raises(SystemExit, match="frozen"):
            deliver.freeze(cfg, "x", "grism", "v2", 7)
    else:
        with pytest.raises(SystemExit, match="failed the check"):
            deliver.freeze(cfg, "x", "grism", "v2", 7)
        assert not latest.exists() and not cfg.done("x", "grism").exists()


def test_quality_plot_marks_the_older_one(cfg: config.Config, tmp_path: Path) -> None:
    from romanspec import quality
    n, rng = 300, np.random.default_rng(0)
    z = rng.uniform(0.6, 1.8, n)
    t = Table({"name": [f"x_{i}" for i in range(n)], "flux_ratio": rng.normal(1, 0.1, n), "mag": rng.uniform(19, 23, n), "star": np.zeros(n, bool),
               "contam": np.zeros(n), "snr": np.full(n, 9.0), "n_credible": np.ones(n, int), "z": z, "z_spec": np.where(np.arange(n) % 3, np.nan, z),
               "z_phot": z * rng.normal(1, 0.01, n), "line_wave": 6564.6 * (1 + z), "line_snr": rng.uniform(8, 60, n), "tier": ["A"] * n})
    for v in ("v1", "v2"):
        d = tmp_path / "deliver" / f"x_grism_{v}"
        d.mkdir(parents=True)
        t.write(d / "summary.fits")
        out = quality.delivery(cfg, d)
    got = {f.stem[-2:]: json.loads(f.read_text()) for f in out.parent.glob("*.json")}
    assert got["v1"]["current"] is False and "current" not in got["v2"] and "100% of 100 automatic redshifts right" in got["v2"]["sample"]
    assert out.stat().st_size > 10_000


def test_the_comparison_with_the_delivery_before_is_noted_and_stops_only_a_critical_loss(cfg: config.Config, monkeypatch) -> None:
    """Until 2026-12-25 a person read this comparison and froze by hand; a flag never stops a release."""
    old, new = cfg.root / "deliver/x_grism_v1", cfg.root / "deliver/x_grism_v2"
    for d in (old, new):
        d.mkdir(parents=True)
        (d / "summary.fits").write_text("")
        (d / "SUMMARY.json").write_text(json.dumps({"known": ["as before", "against x_grism_v0: old line"]}))
    was = {"spectra": (1000, 0, 1), "right redshifts, z, NIRSpec": (0.70, 0.02, 1), "  scatter, z, NIRSpec": (0.0020, 0.0001, -1), "flux over photometry, galaxies: distance from 1": (0.05, 0.01, -1)}
    now = was | {"right redshifts, z, NIRSpec": (0.62, 0.02, 1), "  scatter, z, NIRSpec": (0.0015, 0.0001, -1), "spectra": (900, 0, 1), "only now": (1, 1, 1)}
    monkeypatch.setattr(deliver.quality, "numbers", lambda d, _: was if d == old else now)
    assert deliver.compared(cfg, new, old) == [] and deliver.compared(cfg, new, None) == []    # 8 points fewer right redshifts: noted, not critical
    s = json.loads((new / "SUMMARY.json").read_text())
    assert s["comparison"]["found"] == ["right redshifts, z, NIRSpec: 0.700 to 0.620, worse", "scatter, z, NIRSpec: 0.002 to 0.002, better"]
    assert s["known"] == ["as before", "against x_grism_v1: right redshifts, z, NIRSpec: 0.700 to 0.620"]
    now["right redshifts, z, NIRSpec"], now["spectra"] = (0.50, 0.02, 1), (400, 0, 1)
    assert deliver.compared(cfg, new, old) == ["right redshifts, z, NIRSpec: 0.700 in x_grism_v1, 0.500 now", "400 spectra, 1,000 in x_grism_v1"]
    monkeypatch.setattr(deliver.quality, "numbers", lambda *_: (_ for _ in ()).throw(KeyError("z_prior")))
    assert deliver.compared(cfg, new, old) == []                                                # an older delivery without a column does not hold a release


def test_exposures_with_a_reason_are_left_out(monkeypatch) -> None:
    from romanspec import index

    rules = {"exposures": {"r0103301003001002001_0001": "drift"}, "days": [{"program": 1028, "day": "2026-11-05", "reason": "blurred"}], "programs": {1036: "defocus"}}
    monkeypatch.setattr(index, "_exclude", lambda: rules)
    names = ["r0103301003001002001_0001", "r0103301003001002001_0002", "r0102801001001001001_0001", "r0102801001001001001_0001", "r0103601001001001001_0003"]
    t = Table({"exposure": names, "start": ["2026-10-14T01:00", "2026-10-14T01:02", "2026-11-05T03:00", "2026-11-29T03:00", "2026-10-16T00:00"]})
    assert index.used(t)["start"].tolist() == ["2026-10-14T01:02", "2026-11-29T03:00"]
    assert index.left_out(names[0] + "_wfi07_grism") == "drift" and index.left_out(names[1]) == ""


def test_every_left_out_exposure_has_a_measured_reason() -> None:
    from romanspec import index

    rules = index._exclude()
    assert rules["exposures"] and all(v.startswith(("measured: ", "usable once ")) for v in rules["exposures"].values())


def test_every_submission_gets_a_script_of_its_own(cfg: config.Config, monkeypatch) -> None:
    """Chains of several fields started in the same second overwrote each other's batch scripts: EDF-N ran the command of COSMOS (2026-12-24)."""
    from romanspec import cli

    monkeypatch.setattr(cli.time, "strftime", lambda *_: "20261224T101500")
    for field in ("cosmos", "edfn"):
        cli.cmd_submit(cfg, cli.parser().parse_args(["submit", "--tasks", "2", "extract", "--field", field]))
    texts = [f.read_text() for f in (cfg.work / "logs").glob("extract_*.sbatch")]
    assert sorted(w for t in texts for w in ("cosmos", "edfn") if f"--field {w}" in t) == ["cosmos", "edfn"] and "ROMANSPEC_PIN" not in texts[0]
    monkeypatch.setenv("ROMANSPEC_PIN", "x=x_roman_v1")   # the tasks of a chain keep its release
    cli.cmd_submit(cfg, cli.parser().parse_args(["submit", "--tasks", "2", "measure", "there"]))
    text = next((cfg.work / "logs").glob("measure_*.sbatch")).read_text()
    assert f"\nexport ROMANSPEC_PIN=x=x_roman_v1\n{sys.executable} -W ignore -m romanspec.cli measure there" in text and "--account" not in text


@pytest.mark.parametrize("pin", ["", "edfn=edfn_roman_v3.3.2"])
def test_the_production_configuration_writes_the_batch_script_of_the_chains(checkout: Path, tmp_path: Path, monkeypatch, pin: str) -> None:
    """With config_ozstar.yaml the script is, character for character, the one that the code of the running chains writes (main, 442e7ee)."""
    from romanspec import cli
    cfg = replace(config.load(checkout / "config_ozstar.yaml"), work=tmp_path / "work/v1")
    monkeypatch.setenv("ROMANSPEC_PIN", pin) if pin else monkeypatch.delenv("ROMANSPEC_PIN", raising=False)
    cli.cmd_submit(cfg, cli.parser().parse_args(["submit", "--tasks", "49", "--cpus", "8", "--mem", "8G", "--time", "00:14:00", "--note", "one table per task",
                                                 "--comment", "spectra_pfac_grism", "measure", "/out/pfac_grism_v11"]))
    logdir, root = tmp_path / "work/v1/logs", checkout.resolve()
    assert next(logdir.glob("measure_*.sbatch")).read_text() == f"""#!/bin/bash
#SBATCH --job-name=rspec_measure
#SBATCH --account={cfg.slurm['account']}
#SBATCH --comment=spectra_pfac_grism
#SBATCH --array=0-48
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=00:14:00
#SBATCH --output={logdir}/measure_%A_%a.out
# one table per task
source {root}/setup_ozstar.sh
{f"export ROMANSPEC_PIN={pin}" if pin else ""}
romanspec measure /out/pfac_grism_v11 --array 49 --nproc 8
"""


def test_a_field_takes_only_its_own_exposures(cfg: config.Config) -> None:
    """Program 1028 also observed EDF-N and the LMC. No Gaia stars are loaded in the LMC: a hundred tasks failed in every run and hid real failures (2026-12-24)."""
    from romanspec import cli

    t = Table({"stem": ["a", "b", "c", "d"], "exposure": ["e1", "e1", "e2", "e3"], "element": ["prism"] * 4, "program": ["01028"] * 4,
               "ra": [264.0, 266.0, 80.385, 264.0], "dec": [73.1, 73.5, -69.552, 74.1]})
    got = cli._select(t, cli.parser().parse_args(["reduce", "--element", "prism", "--near", "264.067", "73.133", "3600"]))
    assert list(got["stem"]) == ["a", "b", "d"]   # b: the detector lies outside, its exposure does not


def test_tasks_are_shared_between_groups_of_partitions(cfg: config.Config, monkeypatch, caplog) -> None:
    """A list with milan and skylake ran on milan alone: two arrays, each with its own partitions and every second task."""
    from romanspec import cli

    seen = []
    monkeypatch.setattr(cli.subprocess, "run", lambda c, **_: seen.append(c[1:-1]) or type("R", (), {"stdout": f"Submitted batch job {len(seen)}"})())
    submit = ["submit", "--tasks", "5", "--go", "--partition", "milan,milan-c/skylake", "--dependency", "afterok:7:8", "extract"]
    with caplog.at_level("INFO"):
        cli.cmd_submit(cfg, cli.parser().parse_args(submit))
    dep = ["--dependency=afterok:7:8", "--kill-on-invalid-dep=yes"]
    assert seen == [["--partition=milan,milan-c", *dep, "--array=0-4:2"], ["--partition=skylake", *dep, "--array=1-4:2"]]
    assert caplog.messages[-1] == "Submitted batch job 1:2"
    seen.clear()
    cli.cmd_submit(cfg, cli.parser().parse_args(["submit", "--tasks", "1", "--go", "--partition", "milan/skylake", "extract"]))
    assert len(seen) == 1
    seen.clear()   # the slower group asks for more time: a task on skylake ended 3 s after the limit of milan (2026-12-25)
    cli.cmd_submit(cfg, cli.parser().parse_args(["submit", "--tasks", "4", "--time", "13", "--go", "--partition", "milan/skylake*1.6", "extract"]))
    assert seen == [["--partition=milan", "--array=0-3:2"], ["--partition=skylake", "--time=21", "--array=1-3:2"]]
    assert [cli._minutes(t) for t in ("13", "00:14:00", "01:00:00", "90:30")] == [13, 14, 60, 90.5]


def test_unfinished_tasks_run_once_more_and_a_second_failure_stops(tmp_path: Path, checkout: Path) -> None:
    """EDF-N and PFAC grism, 2026-12-25: one task of 144 and one of 49 did not finish, and both chains ended."""
    import subprocess
    again = checkout / "slurm/again.sh"
    (tmp_path / "done_1.txt").write_text("")
    stub = 'echo $SLURM_ARRAY_TASK_ID >> "$0/ran"; [ "$SLURM_ARRAY_TASK_ID" != "$1" ] && touch "$0/done_$SLURM_ARRAY_TASK_ID.txt"'
    done = subprocess.run(["bash", str(again), str(tmp_path), "4", "bash", "-c", stub, str(tmp_path), "none"], capture_output=True, text=True)
    assert done.returncode == 0 and (tmp_path / "ran").read_text().split() == ["0", "2", "3"] and "3 of 4 tasks run again" in done.stdout
    for k in (0, 2):
        (tmp_path / f"done_{k}.txt").unlink()
    done = subprocess.run(["bash", str(again), str(tmp_path), "4", "bash", "-c", stub, str(tmp_path), "2"], capture_output=True, text=True)
    assert done.returncode == 1 and "task 2 failed again" in done.stdout and (tmp_path / "ran").read_text().split()[3:] == ["0", "2"]


def test_a_delivery_records_its_limits_and_what_changed_in_them(checkout: Path) -> None:
    """decision of 2026-12-24, on the fainter limits: "record them in the reduction report by default"."""
    entry = config.load(checkout / "config_ozstar.yaml").fields["edfn"]
    now = summary.search_limits(entry, "prism")
    assert now["faintest_source_AB"] == entry["maglim"] and now["continuum_snr_per_bin"] == 3 and set(now) == set(summary.LIMITS)
    new = {"n_spectra": 2, "n_with_line": 1, "programs": {}, "limits": now}
    old = new | {"limits": now | {"faintest_source_AB": 24.0}}
    assert summary.change_lines("x", new, old, {}) == [f"Limits: faintest source searched (AB mag) 24 to {entry['maglim']:g}."]
    assert summary.change_lines("x", new, new | {"limits": {}}, {}) == ["The same spectra and measurements; made again."]


def test_a_table_without_any_broad_line_fit_has_its_columns() -> None:
    from romanspec import cli

    t = Table({"name": ["x_1"], "broad": [0], "z": [1.0]})
    cli.complete(t)
    assert set(deliver.NEEDED) - {"bl_good", "star_any"} <= set(t.colnames) and np.isnan(t["bl_fwhm_broad"][0]) and t["bl_line"][0] == ""
