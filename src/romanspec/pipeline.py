"""The steps from images to spectra, and ``romanspec run``: all of them, some of them, or again from one of them.

A step is one or more commands of ``romanspec``, with the options that the field has in the configuration. ``romanspec run FIELD --plan``
prints them, so that each can also be run by hand, on another machine or as a SLURM array (``romanspec submit``). What has finished is kept
in ``run.json`` beside the spectra: a second ``romanspec run FIELD`` goes on after the last step that finished.
"""
from __future__ import annotations

import json
import logging
import shlex
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from astropy.table import Table

from . import detector, index
from .config import ELEMENTS, Config

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Target:
    """One field and element of a run, and the folder of its spectra."""

    field: str
    element: str
    out: Path
    nproc: int = 2
    force: bool = False

    def area(self, cfg: Config) -> list[str]:
        return [str(v) for v in cfg.fields[self.field]["area"]]


@dataclass(frozen=True)
class Step:
    """A step: its name, what it does, and its commands (the arguments of ``romanspec``) for a target."""

    name: str
    doc: str
    commands: Callable[[Config, Target], list[list[str]]]


def _near(cfg: Config, t: Target, command: str, *more: str) -> list[str]:
    return [command, "--element", t.element, "--near", *t.area(cfg), "--nproc", str(t.nproc), *more]


def _fetch(cfg: Config, t: Target) -> list[list[str]]:
    return [_near(cfg, t, "gaia"), *([["refs"]] if t.element == "prism" else [])]


def _register(cfg: Config, t: Target) -> list[list[str]]:
    again = ["--overwrite"] if t.force else []
    return [_near(cfg, t, "pointing"), _near(cfg, t, "register", *again)]


def _extract(cfg: Config, t: Target) -> list[list[str]]:
    f = cfg.fields[t.field]
    return [["extract", "--element", t.element, "--area", *t.area(cfg), "--field", t.field, "--maglim", str(f.get("maglim", 22.0)),
             *shlex.split(str(f.get(t.element) or "")), "--no-reduce", "--out", str(t.out), "--nproc", str(t.nproc)]]


#: The steps in their order. ``fetch`` is the only one that needs the internet.
STEPS = (
    Step("index", "find the L2 images on disk and read their pointings", lambda cfg, t: [["index", "--nproc", str(t.nproc)]]),
    Step("fetch", "Gaia stars around the pointings, and the response file of the prism from CRDS (internet)", _fetch),
    Step("register", "pointing keywords of the images, and one pointing shift per exposure from the Gaia stars", _register),
    Step("reduce", "per detector image: sky, alignment of the traces and the model of all sources",
         lambda cfg, t: [_near(cfg, t, "reduce", *(["--overwrite"] if t.force else []))]),
    Step("extract", "spectra of the catalog sources in the area, combined over the exposures, with redshifts and figures", _extract),
    Step("measure", "line fluxes, widths and the broad-line test of the spectra with a credible line",
         lambda cfg, t: [["measure", str(t.out), "--nproc", str(t.nproc)]]),
)
NAMES = tuple(s.name for s in STEPS)


def number(step: str) -> int:
    """Position of a step in :data:`STEPS`, from its name or its number (1 is the first)."""
    if step in NAMES:
        return NAMES.index(step)
    if step.isdigit() and 1 <= int(step) <= len(STEPS):
        return int(step) - 1
    raise SystemExit(f"unknown step {step}: the steps are {', '.join(f'{i + 1} {n}' for i, n in enumerate(NAMES))}")


def state(out: Path) -> dict[str, dict]:
    """What is known of each step of a run: ``status`` (ok or failed), ``ended``, ``seconds``, ``error``."""
    f = out / "run.json"
    return json.loads(f.read_text())["steps"] if f.exists() else {}


def _note(t: Target, steps: dict[str, dict]) -> None:
    t.out.mkdir(parents=True, exist_ok=True)
    part = t.out / "run.part"
    part.write_text(json.dumps({"field": t.field, "element": t.element, "steps": steps}, indent=1))
    part.replace(t.out / "run.json")


def counts(cfg: Config, field: str, element: str) -> dict[str, int]:
    """Images of a field and what is left to do for them: ``images``, ``exposures``, ``to_reduce``, ``new`` (no pointing or alignment yet)."""
    mine = index.of_field(Table.read(cfg.index), cfg.fields[field], element)
    known = (cfg.work / "pointing" / f"{s}.json" for s in mine["stem"]), (cfg.registration(str(e)) for e in set(mine["exposure"]))
    return {"images": len(mine), "exposures": len(set(mine["exposure"])), "to_reduce": sum(not detector.current(cfg, str(s)) for s in mine["stem"]),
            "new": sum(not p.exists() for group in known for p in group)}


def plan(cfg: Config, t: Target, first: int, last: int) -> str:
    """The steps of a target as text: number, name, state, what it does and its commands."""
    done = state(t.out)
    lines = [f"{t.field} {t.element}: spectra in {t.out}"]
    if cfg.index.exists():
        lines.append("  " + ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in counts(cfg, t.field, t.element).items()))
    for i, s in enumerate(STEPS):
        d = done.get(s.name, {})
        was = f"{d['status']} {d['ended']}" + (f": {d['error']}" if d.get("error") else "") if d else "not run"
        lines.append(f"{'->' if first <= i <= last else '  '} {i + 1} {s.name:9s} {was:28s} {s.doc}")
        lines += [f"       romanspec --config {cfg.path} {shlex.join(c)}" for c in s.commands(cfg, t)]
    return "\n".join(lines)


def run(cfg: Config, t: Target, first: int | None, last: int, call: Callable[[list[str]], int], show: bool = False) -> int:
    """Run the steps ``first`` to ``last`` of a target (``first`` None: after the last one that finished); returns 1 when a step failed.

    ``call`` runs one command of ``romanspec`` and returns its exit code.
    """
    steps = state(t.out)
    if first is None:
        first = next((i for i, n in enumerate(NAMES) if steps.get(n, {}).get("status") != "ok"), len(STEPS))
    if show:
        print(plan(cfg, t, first, last))
        return 0
    catalog = Path(cfg.catalogs[t.field])
    if "*" not in catalog.name and not catalog.exists():   # else the reduction fails on every image, three steps later
        raise SystemExit(f"the catalog of field {t.field} is missing: {catalog}. `romanspec catalog` makes one from the source catalogs of MAST")
    if first > last:
        log.info("%s %s: all steps have finished; --from STEP runs them again from there", t.field, t.element)
        return 0
    for i in range(first, last + 1):
        s, t0, error = STEPS[i], time.time(), ""
        log.info("%s %s: step %d of %d, %s: %s", t.field, t.element, i + 1, len(STEPS), s.name, s.doc)
        try:
            for c in s.commands(cfg, t):
                if call(c):
                    error = f"`romanspec {shlex.join(c)}` failed for some items: see the log"
                    break
        except (Exception, SystemExit) as e:   # noqa: BLE001  a step that stops is noted, and the next run starts there
            error = f"{type(e).__name__}: {e}"
        steps[s.name] = {"status": "failed" if error else "ok", "ended": time.strftime("%Y-%m-%dT%H:%M:%S"), "seconds": round(time.time() - t0, 1)}
        if error:
            steps[s.name]["error"] = error
        for later in NAMES[i + 1:]:   # what was made after this step rests on its old result
            steps.pop(later, None)
        _note(t, steps)
        if error:
            log.error("%s %s: step %d %s failed: %s. Run it again with: romanspec run %s --element %s", t.field, t.element, i + 1, s.name, error,
                      t.field, t.element)
            return 1
        if s.name == "index" and not counts(cfg, t.field, t.element)["images"]:
            log.warning("%s: no %s images in the area of the field: nothing to do", t.field, t.element)
            return 0
    log.info("%s %s: steps %s done; spectra and tables in %s", t.field, t.element, ", ".join(NAMES[first:last + 1]), t.out)
    return 0


def targets(cfg: Config, field: str, element: str | None, out: str | None, nproc: int, force: bool) -> list[Target]:
    """The targets of ``romanspec run FIELD``: the element asked for, else those that the field names, else both."""
    if field not in cfg.fields:
        raise SystemExit(f"no field {field} in {cfg.path}: its fields are {', '.join(cfg.fields) or 'none'}")
    if field not in cfg.catalogs:
        raise SystemExit(f"field {field} has no catalog in {cfg.path}")
    named = [e for e in ELEMENTS if e in cfg.fields[field]]
    elements = [element] if element else named or list(ELEMENTS)
    if out and len(elements) > 1:
        raise SystemExit("--out names the folder of one element: give --element too")
    return [Target(field, e, Path(out) if out else cfg.root / "out" / f"{field}_{e}", nproc, force) for e in elements]
