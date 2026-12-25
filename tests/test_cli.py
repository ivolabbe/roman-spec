"""The command line: every command is listed once, a first configuration can be written, and `check` says what is missing."""
from pathlib import Path

import pytest
from astropy.table import Table

from romanspec import __version__, cli, config, pipeline


def test_every_command_is_listed_once_in_its_group_and_has_its_help(capsys) -> None:
    text = cli.about()
    names = [c.name for c in cli.COMMANDS]
    assert len(set(names)) == len(names) and all(text.count(f"\n  {n} ") == 1 for n in names)
    assert text.index("Start here") < text.index("  init") < text.index("  run") < text.index("The steps") < text.index("  index") < text.index("  measure") < text.index("More")
    assert [c.name for c in cli.COMMANDS if c.group == cli.STEPS][0] == "index" and set(cli.ARRAYS) <= set(names)
    for n in names:                                   # each has its own --help, in plain text
        with pytest.raises(SystemExit) as stop:
            cli.main([n, "--help"])
        assert stop.value.code == 0
    out = capsys.readouterr().out
    assert "``" not in out and ":func:" not in out and "SUPPRESS" not in out and "--array" not in out
    with pytest.raises(SystemExit):
        cli.main(["--version"])
    assert capsys.readouterr().out.strip() == f"romanspec {__version__}"


def test_a_first_configuration_is_written_once_and_loads(tmp_path: Path, capsys) -> None:
    assert cli.main(["init", str(tmp_path / "project"), "--field", "mine"]) == 0
    f = tmp_path / "project/romanspec.yaml"
    cfg = config.load(f)
    assert list(cfg.fields) == ["mine"] and cfg.fields["mine"]["area"] == [150.0, 2.0, 60] and cfg.catalogs["mine"].endswith("project/catalog.fits")
    with pytest.raises(SystemExit, match="not replaced"):
        cli.main(["init", str(tmp_path / "project")])


def test_check_names_what_is_missing_and_then_says_ready(tmp_path: Path, capsys) -> None:
    cli.main(["init", str(tmp_path)])
    f = str(tmp_path / "romanspec.yaml")
    assert cli.main(["-c", f, "check"]) == 1
    text = capsys.readouterr().out
    assert "MISSING: no level-2 image" in text and "catalog.fits is not there" in text and "not ready" in text and not (tmp_path / "work").exists()
    (tmp_path / "l2").mkdir()
    (tmp_path / "l2/r0000101001001001001_0001_wfi01_grism_cal.asdf").write_text("")
    Table({"id": [1], "ra": [150.0], "dec": [2.0], "f_f158": [100.0], "e_f158": [1.0]}).write(tmp_path / "catalog.fits")
    assert cli.main(["-c", f, "check"]) == 0
    text = capsys.readouterr().out
    assert "images: 1 grism, 0 prism" in text and "1 sources, bands f158" in text and "no column flag_star" in text and "ready: `romanspec run" in text
    assert "response of the prism" not in text and pipeline.check(config.load(f))[1]     # no prism images: its response is not asked for
    assert cli.main(["-c", f, "run", "demo", "--plan"]) == 0 and not (tmp_path / "work").exists()   # a plan writes nothing either
