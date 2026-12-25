# The steps

`romanspec run FIELD` does six steps for a field of the configuration. Each step is one or two commands of `romanspec`. You can run all
of them, some of them, one of them by hand, or start again from any of them.

```bash
romanspec run demo --plan            # print the steps, what has finished, and the command of each; run nothing
romanspec run demo                   # all steps, or what is left of them
romanspec run demo --from reduce     # again from this step on, also when it finished before (the same: --from 4)
romanspec run demo --to register     # stop after this step
romanspec run demo --only extract    # this step alone
romanspec run demo --element prism   # one element; default: the elements that the field names, else both
romanspec run demo --from register --force    # align and reduce again what exists
```

Other options: `--out DIR` (folder of the spectra, with `--element`; default `out/<field>_<element>`), `--nproc N` (processes, default 2).

## What a step reads and writes

All paths are below the work directory (`work/v1`) unless stated. An image is one detector of one exposure; its name is that of the
archive file without `_cal.asdf`, for example `r0106101001001002001_0002_wfi11_grism`. Keep the file names of the archive: program,
exposure and detector are read from them.

| | Step | Reads | Writes |
|---|---|---|---|
| 1 | `index` | the L2 images that match `l2` of the configuration, both elements | `index.fits`: one row per image with its pointing, roll angle, exposure time and date |
| 2 | `fetch` | the Gaia archive of ESA (internet); for the prism the calibration server CRDS | `gaia/gaia_dr3.fits`: stars brighter than G = 18.5 within 0.75 deg of the pointings; `ref/roman_wfi_prism_absflux_0001.asdf` beside `work/` |
| 3 | `register` | the images of every exposure near the area, the Gaia stars | `pointing/<image>.json` (pointing keywords), `registration/<exposure>.ecsv` (one shift per exposure) |
| 4 | `reduce` | the same images, the registration, the catalog, the calibration | `detectors/<exposure>/<image>/`: the reduced image |
| 5 | `extract` | the reduced images, the catalog | `out/<field>_<element>/`: spectra, figures, `summary.ecsv`, `lines.ecsv` |
| 6 | `measure` | the spectra with a credible line, the catalog | `out/<field>_<element>/measured.ecsv`; the fits of the lines are added to the spectrum files |

Every command also writes a log, `logs/<command>_<date>_<process>.log`, with more detail than the screen shows.

### 1 index

`romanspec index` reads the pointing of every image once. Files that it knows are not opened again; files that are gone leave the
index. It stops when no file matches the patterns.

### 2 fetch

The only step that needs the internet. On a cluster where compute nodes have none, run it where there is:
`romanspec run FIELD --only fetch`.

`romanspec gaia --element E --near RA DEC RADIUS` asks the Gaia archive for the stars around the pointings and adds them to one table.
Pointings that the table covers are not asked again. `romanspec refs` (prism only) gets the response file of the prism from CRDS when it
is not there.

### 3 register

`romanspec pointing` stores a few header keywords per image. `romanspec register` fits one pointing shift per exposure from the spectra
of the Gaia stars on all detectors of the exposure that are on disk. An exposure with fewer than 20 stars, or a scatter above 1 px across
and 2 px along the dispersion, gets a warning. An exposure that has a registration is skipped (`--overwrite`, or `run --force`, fits it again).

Steps 3 and 4 take whole exposures: every detector image on disk of an exposure that has a detector near the area. For a small area,
keep only the detector images that you need in `l2/`.

### 4 reduce

`romanspec reduce` models one detector image as a whole: the sky, the traces of all catalog sources down to 23.5 mag (grism) or
24.5 mag (prism), bright Gaia stars that the catalog misses, and in the grism the zeroth orders and the bows of bright stars. It writes one folder
per image:

| File | Content |
|---|---|
| `meta.json` | marks a finished image; holds the sky level, noise, alignment, the catalog it was made with |
| `residual.npy`, `error.npy` | the image minus sky and all models, and its error (33 MB each) |
| `rows.npz` | the trace of every source, its model along the trace, the contamination along the trace, the profile tables |
| `sources.fits` | the catalog sources with a trace on the image |
| `skip.json` | instead of the above, for an image without catalog sources: the reason |

An image is reduced again only when the catalog changed (ids, positions or fluxes), when its exposure got a repair, or with
`--overwrite` (`run --force`). The authors measured for tasks of 8 images with 4 processes: 45 s, 140 s at most,
and 11 GB of memory.

### 5 extract

`romanspec extract` takes every catalog source in the area that is brighter than `maglim`. For each it finds the reduced images that
can hold its first order, extracts every exposure (the residual plus the source's own model, weighted with its profile), combines the
exposures, searches for emission lines and fits a redshift. `romanspec run` passes `--no-reduce`: an image that is not reduced is left
out, with a warning. Files and columns: [products.md](products.md).

### 6 measure

`romanspec measure DIR` takes the spectra that were written and have a credible line. It fits the redshift again with the photometric
redshift of the catalog as a guide to which line it is (`z_prior`), measures line fluxes, widths and equivalent widths there, and tests
for a broad Balmer line. It writes `measured.ecsv` and adds the extensions `LINEFIT` and `LINESPEC` to each spectrum file. When the fit
of some sources fails, the table of the others is written first and the command then ends with an error that names them.

## The state of a run: `run.json`

`out/<field>_<element>/run.json` keeps, for every step that ran, `status` (`ok` or `failed`), `ended` (date and time), `seconds`, and
for a failed step `error`.

- `romanspec run FIELD` starts after the last step that finished. When all have finished it does nothing and says so.
- A step that fails stops the run. The next `romanspec run FIELD` starts at that step.
- `register` and `reduce` count as failed when some exposures or images failed; the log names them. To go on without those images:
  `romanspec run FIELD --from extract`.
- `--from STEP` runs that step again, and all after it. When a step runs, the state of the later steps is dropped, because their
  results rest on the old one.
- `--only STEP` and `--to STEP` stop early. The next plain `romanspec run FIELD` goes on from there.

The state is a record of what `romanspec run` did. It does not look at the files: a step that you ran by hand is not in it. Use
`--from` to say where to go on.

## A step by hand

`romanspec run FIELD --plan` prints the commands with the options of the field, for example:

```
-> 4 reduce    not run                      per detector image: sky, alignment of the traces and the model of all sources
       romanspec --config /data/demo/romanspec.yaml reduce --element grism --near 52.4608 -52.5799 90 --nproc 2
```

Run that line as it is. The commands that select images (`pointing`, `gaia`, `register`, `reduce`) also take `--program ID ...`,
`--match REGEX` (on the image name) and `--overwrite`.

## SLURM arrays

`romanspec submit` writes a batch script that runs one command as an array, and submits it with `--go`. The command and its options
follow the options of `submit`:

```bash
romanspec submit --tasks 20 --cpus 4 --mem 16G --time 00:20:00 --go reduce --element grism --near 52.70 -52.60 3000
romanspec submit --tasks 50 --cpus 4 --mem 8G --time 00:30:00 --go \
    extract --element grism --area 52.70 -52.60 3000 --field a3128 --maglim 24.5 --snr-min 3 --no-reduce --no-plots --out /data/a3128/out/a3128_grism
```

- Commands that can run as an array: `pointing`, `register`, `reduce`, `extract`, `measure`, `rolls`, `redshift`.
- `submit` adds `--array N --nproc CPUS` to the command. Task `k` of `N` takes every `N`-th exposure, image, table or spectrum. For `extract --area`
  it takes one patch of sky, so that neighbors share the images in memory.
- An array of `extract` writes one table per task: `summary_<k>.ecsv`, `lines_<k>.ecsv`. `measure` then writes `measured_<k>.ecsv`.
- More options: `--partition`, `--dependency` (for example `afterok:JOBID`), `--comment`, `--note` (a comment line in the script).
  Without `--go` the script is only written, to `work/v1/logs/`.
- Account, environment and the command itself come from the key `slurm` of the configuration: [configuration.md](configuration.md).

After steps that ran as arrays, go on with `romanspec run FIELD --from STEP`.
