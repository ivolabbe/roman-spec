"""``romanspec run``: steps in their order, a failed step, and a run that starts again from a step."""
from dataclasses import replace
from pathlib import Path

import pytest
from astropy.table import Table

from romanspec import cli, config, pipeline


@pytest.fixture
def cfg(tmp_path: Path) -> config.Config:
    """The shortest configuration: one field, everything else by default below the folder of the file."""
    (tmp_path / "romanspec.yaml").write_text("fields:\n  demo: {catalog: catalog.fits, area: [10.0, 0.0, 60], maglim: 21, grism: '--snr-min 3'}\n")
    cfg = config.load(tmp_path / "romanspec.yaml")
    (tmp_path / "catalog.fits").touch()
    cfg.index.parent.mkdir(parents=True)
    Table({"stem": ["r0099900000000000000_0001_wfi01_grism"], "exposure": ["r0099900000000000000_0001"], "element": ["grism"], "ra": [10.0], "dec": [0.0],
           "start": ["2026-12-01T00:00:00"]}).write(cfg.index)
    return cfg


def test_the_shortest_configuration_has_defaults_below_its_folder(cfg: config.Config, tmp_path: Path) -> None:
    here = tmp_path.resolve()
    assert cfg.root == here and cfg.work == here / "work/v1" and cfg.gaia == here / "work/v1/gaia" and cfg.catalogs == {"demo": str(here / "catalog.fits")}
    assert cfg.l2_glob == (str(here / "l2/**/*_{element}_cal.asdf"),) and cfg.absflux["grism"] == "package"
    assert cfg.calib == config.PACKAGED and (cfg.calib / "response_grism.npz").exists()   # the calibration of the package, until one is measured here
    cfg.calib_own.mkdir()
    assert cfg.calib == cfg.calib_own


@pytest.mark.parametrize(("text", "error"), [
    ("feilds: {}\n", "unknown key feilds"),
    ("fields:\n  demo: {catalogue: c.fits, area: [1, 2, 3]}\n", "unknown key catalogue"),
    ("fields:\n  demo: {catalog: c.fits, area: [1, 2]}\n", "needs area"),
])
def test_a_misspelled_key_is_an_error(tmp_path: Path, text: str, error: str) -> None:
    (tmp_path / "c.yaml").write_text(text)
    with pytest.raises(ValueError, match=error):
        config.load(tmp_path / "c.yaml")


def test_no_configuration_is_an_error_and_never_the_file_of_a_checkout(tmp_path: Path, monkeypatch) -> None:
    """A checkout once fell back to the production file of our cluster without a word."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ROMANSPEC_CONFIG", raising=False)
    with pytest.raises(FileNotFoundError, match="no configuration"):
        config.find()
    (tmp_path / "romanspec.yaml").write_text("fields: {}\n")
    assert config.find() == Path("romanspec.yaml") and config.load().path == (tmp_path / "romanspec.yaml").resolve()
    monkeypatch.setenv("ROMANSPEC_CONFIG", "/elsewhere/c.yaml")
    assert config.find() == Path("/elsewhere/c.yaml") and config.find("mine.yaml") == Path("mine.yaml")


def test_spectra_stay_in_the_project_whatever_the_work_folder_is_called(tmp_path: Path) -> None:
    """``work: mywork`` put out/ and deliver/ two levels up, outside the project."""
    here, f = tmp_path.resolve(), tmp_path / "c.yaml"
    for text, root, work in (("work: mywork\n", here, here / "mywork"), ("root: data\nwork: w/v2\n", here / "data", here / "data/w/v2"),
                             (f"root: {here}/data\nwork: {here}/scratch/w\n", here / "data", here / "scratch/w"),
                             (f"work: {here}/tree/work/v1\n", here / "tree", here / "tree/work/v1")):   # as production: out/ beside work/
        f.write_text(text)
        cfg = config.load(f)
        assert (cfg.root, cfg.work) == (root, work), text
    assert pipeline.targets(replace(cfg, fields={"demo": {"area": [1, 2, 3]}}, catalogs={"demo": "c.fits"}), "demo", "grism", None, 2, False)[0].out == here / "tree/out/demo_grism"


def test_the_response_of_the_prism_is_not_in_the_package(tmp_path: Path) -> None:
    (tmp_path / "c.yaml").write_text("absflux: {prism: package}\n")
    with pytest.raises(ValueError, match="romanspec refs"):
        config.load(tmp_path / "c.yaml")
    (tmp_path / "c.yaml").write_text("absflux: {grism: package}\n")
    assert config.load(tmp_path / "c.yaml").absflux["prism"].endswith("ref/roman_wfi_prism_absflux_0001.asdf")


def test_the_package_names_no_path_or_account_of_our_cluster(checkout: Path) -> None:
    """What is installed is for any machine; the production files of our cluster stay in the checkout (config_ozstar.yaml, slurm/)."""
    import importlib.util

    import romanspec
    spec = importlib.util.spec_from_file_location("public_snapshot", checkout / "tools/public_snapshot.py")
    snapshot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(snapshot)
    top, words = Path(romanspec.__file__).parent, snapshot.HARD   # the private patterns are listed there, outside the public tree
    assert not [f"{f.relative_to(top)}: {w}" for f in sorted(top.rglob("*")) if f.suffix in (".py", ".md", ".yaml") for w in words if w in f.read_text()]


def test_help_is_plain_text() -> None:
    import argparse
    p = cli.parser()
    texts = [p.format_help()] + [s.format_help() for a in p._actions if isinstance(a, argparse._SubParsersAction) for s in a.choices.values()]
    assert len(texts) > 10 and not [t.splitlines()[0] for t in texts if "``" in t or ":mod:" in t or ":func:" in t]


def test_steps_run_in_their_order_with_the_options_of_the_field(cfg: config.Config) -> None:
    t, seen = pipeline.targets(cfg, "demo", None, None, 3, False)[0], []
    assert t.element == "grism" and t.out == cfg.root / "out/demo_grism"      # the element that the field names
    assert pipeline.run(cfg, t, None, len(pipeline.STEPS) - 1, lambda c: seen.append(c) or 0) == 0
    assert [c[0] for c in seen] == ["index", "gaia", "pointing", "register", "reduce", "extract", "measure"]
    assert seen[5] == ["extract", "--element", "grism", "--area", "10.0", "0.0", "60", "--field", "demo", "--maglim", "21", "--snr-min", "3",
                       "--no-reduce", "--out", str(t.out), "--nproc", "3"]
    assert all(cli.parser().parse_args(c) for c in seen)                        # each is a command of romanspec
    assert [pipeline.state(t.out)[n]["status"] for n in pipeline.NAMES] == ["ok"] * 6
    assert pipeline.run(cfg, t, None, 5, lambda c: seen.append(c) or 0) == 0 and len(seen) == 7   # nothing left to do


def test_a_failed_step_is_where_the_next_run_starts(cfg: config.Config) -> None:
    t, seen, failed = pipeline.targets(cfg, "demo", "grism", None, 2, False)[0], [], []

    def call(c: list[str]) -> int:
        seen.append(c[0])
        if c[0] == "reduce" and not failed:
            failed.append(c)
            raise SystemExit("3 images failed")
        return 0
    assert pipeline.run(cfg, t, None, 5, call) == 1
    got = pipeline.state(t.out)
    assert got["reduce"]["status"] == "failed" and "3 images failed" in got["reduce"]["error"] and "extract" not in got
    seen.clear()
    assert pipeline.run(cfg, t, None, 5, call) == 0 and seen == ["reduce", "extract", "measure"]


def test_a_run_from_a_step_does_it_again_and_what_follows(cfg: config.Config) -> None:
    t, seen = pipeline.targets(cfg, "demo", "grism", None, 2, True)[0], []
    call = lambda c: seen.append(c) or 0  # noqa: E731
    pipeline.run(cfg, t, None, 5, call)
    seen.clear()
    assert pipeline.run(cfg, t, pipeline.number("3"), pipeline.number("register"), call) == 0   # --only register
    assert [c[0] for c in seen] == ["pointing", "register"] and "--overwrite" in seen[1]        # --force
    assert set(pipeline.state(t.out)) == {"index", "fetch", "register"}                         # the later steps rest on the old alignment
    seen.clear()
    pipeline.run(cfg, t, None, 5, call)
    assert [c[0] for c in seen] == ["reduce", "extract", "measure"]
    with pytest.raises(SystemExit, match="unknown step 9"):
        pipeline.number("9")


def test_the_plan_names_every_command_and_runs_nothing(cfg: config.Config, capsys) -> None:
    assert cli.main(["--config", str(cfg.path), "run", "demo", "--plan", "--from", "reduce"]) == 0
    text = capsys.readouterr().out
    assert "1 images, 1 exposures, 1 to reduce" in text and "-> 4 reduce" in text and "   3 register" in text
    assert f"romanspec --config {cfg.path} reduce --element grism --near 10.0 0.0 60" in text and not (cfg.root / "out").exists()
    with pytest.raises(SystemExit, match="no field other"):
        cli.main(["--config", str(cfg.path), "run", "other", "--plan"])


def test_a_run_without_its_catalog_stops_before_the_first_step(cfg: config.Config, capsys) -> None:
    """Found with the examples: without `romanspec catalog` the run failed at step 4, once per image, with the reason only in the log."""
    Path(cfg.catalogs["demo"]).unlink()
    t, seen = pipeline.targets(cfg, "demo", "grism", None, 2, False)[0], []
    with pytest.raises(SystemExit, match="catalog of field demo is missing.*romanspec catalog"):
        pipeline.run(cfg, t, None, 5, lambda c: seen.append(c) or 0)
    assert not seen and not t.out.exists()
    assert pipeline.run(cfg, t, None, 5, lambda c: seen.append(c) or 0, show=True) == 0 and "1 index" in capsys.readouterr().out   # the plan needs none


def test_a_prism_run_fetches_its_response_file(cfg: config.Config) -> None:
    t = pipeline.targets(cfg, "demo", "prism", None, 2, False)[0]
    assert [c[0] for c in pipeline.STEPS[1].commands(cfg, t)] == ["gaia", "refs"]
