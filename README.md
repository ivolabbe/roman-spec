# roman-spec

Spectra from the slitless spectroscopy of the Roman Space Telescope: the grism (G150, 1.0 to 1.9 um) and the prism (P127, 0.76 to 1.8 um) of the
Wide Field Instrument (WFI). The Python package is `romanspec`.

You give it the calibrated detector images of the archive (level 2, `*_cal.asdf`) and a catalog of the sources in the field. For every
source it returns a spectrum that is combined over all exposures, with the light of its neighbors removed, and with emission lines,
a redshift and diagnostic figures.

- It works by sky position. A source finds the images that hold its spectrum, whatever their program or roll angle.
- Every detector image is modeled as a whole: sky, all catalog sources, bright stars from Gaia. What a neighbor adds to a spectrum is
  known and removed.
- A line counts only when it passes tests that left-over contamination usually fails: seen at every roll angle that is deep enough
  to show it, centered on the source, and not brighter than the photometry of the source allows.
- One command runs all steps for a field. Each step is also a command of its own, so a run can stop, go on, or start again from any step.
- A calibration measured in flight comes with the package: trace profiles and the response of each detector.

Status: an early release (version 0.2). The redshifts are automatic and are not validated source by source.

## Install

Python 3.11 or newer; the tests run with 3.12.

```bash
git clone https://github.com/ivolabbe/roman-spec.git && cd roman-spec
uv venv --python 3.12 .venv && uv pip install --python .venv -e ".[dev,archive]"
.venv/bin/python -m pytest -q
```

With pip: `python -m venv .venv && .venv/bin/pip install -e ".[dev,archive]"`. Activate the environment (`source .venv/bin/activate`) to
have the command `romanspec`.

The extra `archive` adds pyarrow, which `romanspec catalog` needs. One dependency does not come from PyPI:
[roman-wfi-grizli](https://github.com/ivolabbe/roman-wfi-grizli), a public fork with the trace models, the stellar registration and the
model of bright-star cross orders. It is pinned to commit `b51f1af` and installs grizli 1.14.3 and roman-datamodels 1.2.0.

## Quick start

You need three things in one folder:

1. The L2 images of the archive (MAST), grism or prism, in `l2/` or in folders below it.
2. A catalog of the field with positions, sizes and broadband fluxes: [docs/catalog.md](docs/catalog.md). `romanspec catalog` makes one
   from the source catalogs of the archive.
3. A file `romanspec.yaml` that names the field: its catalog, the area to extract (RA and Dec in degrees, radius in arcsec) and the
   faintest source to extract (AB magnitude).

```yaml
fields:
  demo: {catalog: catalog.fits, area: [52.4608, -52.5799, 90], maglim: 22}
```

Everything else has a default below that folder: [docs/configuration.md](docs/configuration.md).

```bash
romanspec init                       # writes a first romanspec.yaml here; set the catalog and the area in it
romanspec check                      # what the configuration finds: images, catalog and its columns, stars; names what is missing
romanspec run demo --plan            # the steps, what has finished, and the command of each step; runs nothing
romanspec run demo                   # all steps; a second call goes on after the last step that finished
romanspec run demo --from 3          # again from step 3 on (the same: --from register)
romanspec run demo --only extract    # one step
romanspec run demo --to reduce       # stop after step 4
```

The spectra, tables and figures are then in `out/demo_grism/` and `out/demo_prism/`. `--element grism` runs one of the two.

`romanspec --help` lists every command by group: where to start, the steps, more tools. `romanspec COMMAND --help` gives its options.

## Two examples

Both use public data of the archive and need no other input. Each downloads four detector images and the source catalogs of the
archive around them (0.9 GB).

- [examples/grism_one_source](examples/grism_one_source): one emission-line galaxy in Abell 3128, in four grism images at two roll angles.
- [examples/prism_small_area](examples/prism_small_area): every source brighter than 22 mag within 60 arcsec of a position in COSMOS, in four prism images.

```bash
cd examples/grism_one_source
python ../fetch_mast.py files.txt                              # the images (l2/) and the catalogs of the archive (catalogs/)
romanspec catalog catalogs/*_cat.parquet --out catalog.fits    # one catalog of the field from them
romanspec run demo --plan                                      # what will run
romanspec run demo                                             # the spectra: out/demo_grism/
```

## The steps

| | Step | What it does | Its commands |
|---|---|---|---|
| 1 | `index` | finds the L2 images on disk and reads their pointings | `romanspec index` |
| 2 | `fetch` | Gaia DR3 stars around the pointings; for the prism also its response file from the calibration server (CRDS). The only step that needs the internet | `romanspec gaia`, `romanspec refs` |
| 3 | `register` | one pointing shift per exposure, from the Gaia stars on all its detectors | `romanspec pointing`, `romanspec register` |
| 4 | `reduce` | per detector image: sky, alignment of the traces, and a model of all catalog sources | `romanspec reduce` |
| 5 | `extract` | the spectrum of every catalog source in the area, combined over the exposures; lines, redshift, figures | `romanspec extract` |
| 6 | `measure` | line fluxes, widths and a test for broad lines, for the spectra with a credible line | `romanspec measure` |

`romanspec run FIELD --plan` prints each command with the options of the field, so that a step can also be run by hand, on another
machine, or as a SLURM array (`romanspec submit`). What has finished is kept in `out/<field>_<element>/run.json`.
More: [docs/steps.md](docs/steps.md).

## A single source by position

After steps 1 and 2 (`romanspec run FIELD --to fetch`), a position is enough. Images that are not reduced yet are registered and
reduced on the way (at most 60; `--max-reduce`). The position has to lie in a field with a catalog: the model of each image needs the
sources around it. The position itself need not be a catalog source.

```bash
romanspec extract --pos 52.554670 -52.525703 --out out/mine                        # a position; repeat --pos for more
romanspec extract --id demo 6262000706 --out out/mine                               # catalog ids of a field
romanspec extract --list targets.csv --out out/mine                                 # a table with ra, dec and optional name
romanspec extract --area 52.7 -52.6 120 --maglim 21 --snr-min 3 --out out/mine      # a circle, radius in arcsec
```

## What comes out

One folder per field and element, `out/<field>_<element>/`. Formats and columns: [docs/products.md](docs/products.md).

| File | Content |
|---|---|
| `<name>_<element>.fits` | one source: the combined spectrum (flux, error, removed contamination), the 2D spectrum, and each exposure in 1D and 2D |
| `<name>_<element>.png` | the spectrum with the photometry and, for a secure redshift, the lines |
| `rolls/<name>_<element>.png` | 2D and 1D per roll angle and every exposure as a strip. Light at one angle or in some exposures only is contamination |
| `rolls/<name>_<element>_lines.png` | the fit of Halpha and of Hbeta with [O III], narrow and broad components |
| `summary.ecsv` | one row per extracted spectrum: S/N, flux over photometry, contamination, redshift and its quality; `written` says whether its file was kept |
| `lines.ecsv` | one row per detected peak, with the result of every test |
| `measured.ecsv` | one row per source with a credible line: line fluxes, widths, equivalent widths, broad-line test |
| `run.json` | the state of the steps |

`name` is `<field>_<catalog id>`, or the position for `--pos`. S/N is the median signal-to-noise ratio per output bin (10.8 A in the
grism, 18 to 90 A in the prism).

## Method

1. **index**: the pointing of every L2 spectroscopic image. A position finds its images by the distance to the detector center.
2. **register**: one pointing shift per exposure from Gaia stars on all its detectors (`roman_wfi_grizli.register_field`).
3. **reduce**, per detector image: a sky mesh; first-order traces of all catalog sources, plus the bright Gaia stars that the catalog
   misses; model = broadband SED x response x cross-dispersion profile. Five iterations rescale the spectrum of each source in adaptive
   bins, refit the sizes of dominant sources and align the traces (constant, plane, tilt). In the grism the zeroth orders of bright
   sources and the bows and halos of bright stars are modeled and subtracted first. The product keeps the residual image and the model of
   each source. Errors are inflated where residuals exceed the noise.
4. **extract**: the residual plus the own model of the target, summed with the profile as weight (the weights leave out the noise of the
   source itself). The exposures are combined as an inverse-variance mean with clipping, and the errors are scaled by the scatter between
   exposures. Where the roll angles disagree, the brighter one is dropped. The redshift comes from emission lines over a free continuum.
5. **calibrate** (optional, see below): the point-source profile, a smooth flat and the response correction, from unsaturated catalog stars.

Trace model: for the grism the in-flight optical model of IPAC/SSC (GDPS optical model, 2026-12-14); for the prism the commissioning
model plus detector maps. Both come through `roman-wfi-grizli`. The grism traces agree with those of
[roman_disperser](https://github.com/roman-grs-pit/roman_disperser) (commit b98d7dc) to 0.0005 px. Pixels are zero-based.

### Credible lines

`lines.ecsv` lists every peak above S/N 6.5 over a running-median continuum. A peak is `credible` when it passes all tests; `failed`
names the tests that it fails:

- its peak is more than 10% of the continuum;
- two or more roll angles show it at the same wavelength, and no angle that is deep enough misses it;
- it is centered on the source and concentrated within the width of the source in the 2D spectrum;
- it does not lie on an edge of the contamination model, and the light that was removed across the trace there is less than 35% of its peak;
- it is not brighter than the photometry of the source allows (zeroth orders of bright stars are).

`tier` A: seen at two roll angles, S/N above 6.5 (grism) or 7 (prism). `tier` B: only one roll angle covers the line, all other tests
passed, S/N above 12 (grism) or 8 (prism). For a catalog star the limit is S/N 10 in the grism. About 3% of the credible lines are
expected to be false, from positions without a source (the limits were set on the same positions). With `--lines-only`, only sources
with a credible line are written.

## Calibration

The package holds a calibration that was measured in flight with this code on public data (`src/romanspec/data/calib/`, December 2026):

- the cross-dispersion profile of a point source per element, and one per program and day (stars were broader before a focus change in October 2026);
- the response of each detector, as a correction of the pre-flight curve (CRDS), from stars with broadband photometry;
- a smooth flat per detector, the shift of the band edges of the grism, and a wavelength offset per detector for the prism.

It is used as long as the work directory has no calibration of its own. To measure one on your reduced images:

```bash
romanspec calibrate --element grism                    # profiles, flat and response
romanspec calibrate --element grism --response-only    # the response alone: after a change of the star fluxes in the catalog
```

This writes `work/v1/calib/`, which starts as a copy of the calibration of the package. A new response takes effect at the next
extraction (`romanspec run FIELD --from extract`). New profiles take effect when the images are reduced again
(`romanspec run FIELD --from reduce --force`). The log of the response prints the flux level of the stars by magnitude; it should be
flat within 1 to 2%.

The response puts the spectra on the flux scale of the stars in your catalog.

## Limits

- Second orders are not modeled. Zeroth orders and the bows of bright stars are modeled in the grism only.
- The detector templates (a fixed pattern that scales with the sky, 50 MB per detector) are not in the package. Without them an image
  is reduced without that correction, and the log says so.
- An image without catalog sources is skipped. A catalog that covers only part of a detector leaves the rest unmodeled.
- The automatic redshifts are not validated. `zq` and `z_prior_p` say how far to trust one: [docs/products.md](docs/products.md).
- Exposures that are out of focus or drifted are left out by a list that comes with the package
  (`src/romanspec/data/exclude.yaml`, each with the measured reason).

## More

- [docs/configuration.md](docs/configuration.md): every key of the configuration file.
- [docs/steps.md](docs/steps.md): what each step reads and writes, how to run one alone or again, SLURM arrays.
- [docs/catalog.md](docs/catalog.md): the catalog that `romanspec` reads.
- [docs/products.md](docs/products.md): file formats and table columns.
- [docs/resolution.md](docs/resolution.md): the measured resolution of grism and prism.

## License and citation

The code is under the MIT license: [LICENSE](LICENSE). There is no paper yet. Cite this repository with its version
(`romanspec.__version__`) or commit. [CITATION.cff](CITATION.cff) holds the reference.

## Credits

The package rests on work of others:

- [roman-wfi-grizli](https://github.com/tHarvey303/roman-wfi-grizli) (used through the fork named above) and
  [grizli](https://github.com/gbrammer/grizli): trace models, stellar registration, cross orders of bright stars.
- The [GDPS optical model](https://github.com/RomanSpaceTelescope/GDPS_optical_model) of the grism (IPAC/SSC), and the reference files of
  the Roman calibration system (CRDS, Space Telescope Science Institute).
- Gaia DR3 (European Space Agency), for the registration and for the bright stars.
- The idea of an empirical zeroth-order template: [roman-grism-analysis](https://github.com/brantr/roman-grism-analysis).
- Star and galaxy templates in `src/romanspec/data/`: the SpeX Prism Library, Pickles (1998), BT-Settl models and FSPS templates of
  grizli. Their sources and citations are in `src/romanspec/data/README.md`.
