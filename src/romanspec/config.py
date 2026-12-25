"""Configuration: one YAML file with the images, the catalogs, the fields and the work directory.

The shortest file names one field: its catalog, and the area to extract. Everything else has a default below the folder of the file::

    fields:
      demo: {catalog: catalog.fits, area: [52.4608, -52.5799, 90], maglim: 22}

``docs/configuration.md`` lists every key.
"""
from __future__ import annotations

import glob
import hashlib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ELEMENTS = ("grism", "prism")
#: Wavelength range (Angstrom) used for traces and for the output grid, and the output bin.
WAVE_RANGE = {"grism": (9600.0, 19500.0), "prism": (7500.0, 18400.0)}
#: Calibration that comes with the package: trace profiles, response, smooth flat, band edges and wavelength offsets (``data/calib/README.md``).
PACKAGED = Path(__file__).parent / "data" / "calib"
#: Keys of the file. Paths may be relative to ``root``, which is the folder of the file unless given.
KEYS = ("root", "l2", "l2_glob", "work", "gaia", "absflux", "catalogs", "fields", "stars", "code", "release", "plots", "census", "run",
        "calibration", "dja", "slurm")
#: Keys of a field: its catalog, the area to extract (RA, Dec in degrees, radius in arcsec), the faintest source (AB), and the options of
#: ``romanspec extract`` per element.
FIELD_KEYS = ("catalog", "area", "maglim", *ELEMENTS)


@dataclass(frozen=True)
class Config:
    """Paths and fields of one installation; :func:`load` reads it from a file."""

    l2_glob: tuple[str, ...]
    work: Path
    gaia: Path
    absflux: dict[str, str]
    catalogs: dict[str, str]
    stars: str = ""   # table with id and flag_phoenix per field, `{field}` in the path; empty: shape only
    code: str = ""   # deployed code of the web site, for the check of a delivery
    release: str = ""   # directory of the frozen imaging releases
    plots: str = ""   # library of quality plots of the web site; empty: beside the deliveries
    census: str = ""   # tables of all images in MAST, one per day
    run: str = ""   # name of the reduction run: its products and calibration get their own directories
    calibration: str = ""   # name of the calibration, when it is newer than the run
    dja: str = ""   # table of NIRSpec redshifts with grades (ra, dec, grade, z_best), the truth of the quality plots; empty: catalog redshifts only
    fields: dict = field(default_factory=dict)   # what is extracted per field: area, maglim, options of `extract` per element
    slurm: dict = field(default_factory=dict)   # account, setup (shell lines), command, for `romanspec submit`
    path: Path | None = None   # the file that was read
    project: Path | None = None   # `root:` of the file, else its folder; None: the directory above work/v1 (an absolute `work` without `root:`)

    @property
    def root(self) -> Path:
        """Folder with the extractions in ``out`` and the deliveries in ``deliver``: the project, else the directory above ``work/v1``."""
        return self.project or self.work.parents[1]

    @property
    def index(self) -> Path:
        return self.work / "index.fits"

    def registration(self, exposure: str) -> Path:
        return self.work / "registration" / f"{exposure}.ecsv"

    def product(self, stem: str) -> Path:
        return self.work / f"detectors{self.run}" / stem.split("_")[0] / stem

    def done(self, field: str, element: str) -> Path:
        """Mark of the last delivery that passed: catalog hash, release and number of images."""
        return self.work / f"detectors{self.run}" / f"DONE_{field}_{element}"

    def response(self, element: str) -> Path:
        return self.calib / f"response_{element}.npz"

    def catalog(self, field: str) -> Path:
        """Release catalog of a field: the newest frozen release when the entry has a ``*``, or the one that a chain has pinned.

        A fixed path once kept the spectra on COSMOS v3.2 while v3.3.1, with other ids and 130,000 more rows, was live (2026-12-23).
        A chain names its release once, at its start (``ROMANSPEC_PIN``: ``field=release``, more with commas). Without that a catalog
        that was frozen while a chain ran stopped its extraction, so that spectra and catalogs could only take turns (2026-12-25).
        """
        entry = str(self.catalogs[field])
        if "*" not in entry:
            return Path(entry)
        found = [Path(p) for p in glob.glob(entry) if (Path(p).parents[1] / "FROZEN.json").exists()]
        pin = dict(p.split("=", 1) for p in os.environ.get("ROMANSPEC_PIN", "").split(",") if "=" in p).get(field)
        if pin:
            found = [p for p in found if p.parents[1].name == pin]
        if not found:
            raise FileNotFoundError(f"no frozen release catalog matches {entry}" + (f" for the pinned release {pin}" if pin else ""))
        version = lambda p: ([int(x) for x in re.findall(r"\d+", p.parents[1].name.split("_v")[-1])], p.name)  # noqa: E731
        return max(found, key=version)

    def release_name(self, field: str) -> str:
        """Name of the catalog in use: that of its frozen release, else the field, the file and a hash of its size and date.

        A file that is not part of a release may change in place; the name then changes with it, and so does the table that is kept of it.
        """
        f = self.catalog(field)
        if (f.parents[1] / "FROZEN.json").exists():
            return f.parents[1].name
        state = f"{f.resolve()} {f.stat().st_size} {f.stat().st_mtime_ns}" if f.exists() else str(f)
        return f"{field}_{f.stem}_{hashlib.sha256(state.encode()).hexdigest()[:8]}"

    def releases(self) -> str:
        """Names of the catalogs in use. A field without a frozen release has none: it does not stop the others."""
        names = []
        for f in self.catalogs:
            try:
                names.append(self.release_name(f))
            except FileNotFoundError:
                continue
        return " ".join(sorted(names))

    @property
    def calib_own(self) -> Path:
        """Folder of the calibration that is measured here (``romanspec calibrate`` writes it)."""
        return self.work / f"calib{self.calibration or self.run}"

    @property
    def calib(self) -> Path:
        """Folder of the calibration in use: the one measured here, else, without a named run, the one of the package."""
        own = self.calib_own
        return own if self.calibration or self.run or own.exists() else PACKAGED

    def psf(self, element: str) -> Path:
        return self.calib / f"psf_{element}.npz"


def _path(base: Path, value: object) -> str:
    """A path of the file as an absolute one; ``package`` and empty values stay."""
    v = str(value or "")
    return v if not v or v == "package" or os.path.isabs(v) else str(base / v)


def find(path: str | Path | None = None) -> Path:
    """The configuration file: ``path``, else ``$ROMANSPEC_CONFIG``, else ``romanspec.yaml`` in the working folder.

    Nothing else is tried: a checkout once fell back to the file of our own cluster without saying so.
    """
    given = path or os.environ.get("ROMANSPEC_CONFIG")
    if given:
        return Path(given)
    here = Path("romanspec.yaml")
    if not here.exists():
        raise FileNotFoundError("no configuration: give --config FILE, set ROMANSPEC_CONFIG, or work in a folder with romanspec.yaml")
    return here


def load(path: str | Path | None = None) -> Config:
    """Read a configuration (:func:`find` says which file). Unknown keys are errors: a misspelled key would be a silent default."""
    path = find(path).resolve()
    text = os.path.expandvars(path.read_text())
    if left := re.search(r"\$\{?\w+\}?", re.sub(r"#.*", "", text)):
        raise ValueError(f"{path}: {left.group()} is not set in the environment")
    d = yaml.safe_load(text) or {}
    if unknown := sorted(set(d) - set(KEYS)):
        raise ValueError(f"{path}: unknown key {', '.join(unknown)}; the keys are {', '.join(KEYS)}")
    base = Path(_path(path.parent, d.get("root") or "."))
    fields = d.get("fields") or {}
    if isinstance(fields, str):   # a file of its own, as the production tree has
        fields = yaml.safe_load(Path(_path(base, fields)).read_text()) or {}
    for name, f in fields.items():
        if unknown := sorted(set(f) - set(FIELD_KEYS)):
            raise ValueError(f"{path}: field {name} has the unknown key {', '.join(unknown)}; the keys are {', '.join(FIELD_KEYS)}")
        if len(f.get("area", ())) != 3:
            raise ValueError(f"{path}: field {name} needs area: [RA, Dec, radius in arcsec]")
    catalogs = {k: _path(base, v) for k, v in (d.get("catalogs") or {}).items()}
    catalogs |= {k: _path(base, f["catalog"]) for k, f in fields.items() if f.get("catalog")}
    l2 = d.get("l2_glob") or d.get("l2") or "l2/**/*_{element}_cal.asdf"
    work = Path(_path(base, d.get("work") or "work/v1"))
    # out/ and deliver/ lie in the project. Only a file that names an absolute `work` and no `root:` keeps them beside work/, two levels up:
    # with `work: mywork` that rule put them outside the project.
    project = None if os.path.isabs(str(d.get("work") or "")) and not d.get("root") else base
    absflux = {"grism": "package", "prism": "ref/roman_wfi_prism_absflux_0001.asdf"} | (d.get("absflux") or {})
    if absflux["prism"] == "package":   # it would open the grism file
        raise ValueError(f"{path}: absflux prism: package: only the response of the grism comes with the package. Leave the key out and "
                         "run `romanspec refs`, which fetches the CRDS file to ref/roman_wfi_prism_absflux_0001.asdf, or name your copy of it")
    text_of = lambda k: _path(base, d.get(k))  # noqa: E731
    return Config(tuple(_path(base, g) for g in ([l2] if isinstance(l2, str) else l2)), work, Path(_path(base, d.get("gaia") or work / "gaia")),
                  {k: _path(base, v) for k, v in absflux.items()}, catalogs, text_of("stars"), text_of("code"), text_of("release"),
                  text_of("plots"), text_of("census"), str(d.get("run") or ""), str(d.get("calibration") or ""), text_of("dja"),
                  fields, dict(d.get("slurm") or {}), path, project)
