"""docs/improvements.toml: no change is adopted without a test and numbers, and a rejected idea keeps the reason."""
import re
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).parents[1]
if not (REPO / "docs/improvements.toml").exists():
    pytest.skip("needs docs/improvements.toml of the authors' checkout", allow_module_level=True)
IDEAS = tomllib.loads((REPO / "docs/improvements.toml").read_text())["idea"]


@pytest.mark.parametrize("x", IDEAS, ids=lambda x: x["id"])
def test_an_idea_says_what_would_prove_it_wrong_and_what_was_measured(x: dict) -> None:
    assert x["state"] in ("adopted", "rejected", "testing", "open") and x["what"] and x["falsified_by"] and x["date"]
    if x["state"] in ("adopted", "rejected"):
        assert re.search(r"\d", x["result"]), "a decision needs numbers"
    if x["state"] == "adopted":
        path, _, test = x["test"].partition("::")
        assert (REPO / path).exists() and (not test or f"def {test}(" in (REPO / path).read_text())


def test_ideas_are_listed_once() -> None:
    assert len({x["id"] for x in IDEAS}) == len(IDEAS)
