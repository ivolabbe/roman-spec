# Configuration

One YAML file tells `romanspec` where the images and catalogs are, and what to extract. The shortest file names one field:

```yaml
fields:
  demo: {catalog: catalog.fits, area: [52.4608, -52.5799, 90], maglim: 22}
```

With this file in a folder, `romanspec` expects the L2 images in `l2/` below that folder and writes everything it makes below it:

```
romanspec.yaml
catalog.fits
l2/                 L2 images of the archive, in any folders below
ref/                the response file of the prism (step fetch gets it)
work/v1/            index, Gaia stars, registrations, one folder per reduced detector image, logs
out/<field>_<element>/    spectra, tables and figures
```

## Which file is read

In this order:

1. `romanspec --config FILE ...`
2. the environment variable `ROMANSPEC_CONFIG`
3. `romanspec.yaml` in the current folder

Without any of these the command stops with an error. An unknown key is an error too, in the file and in a field: a misspelled key would
otherwise be a silent default.

## Paths

A relative path is taken from `root`. `root` is the folder of the configuration file unless the file sets it. Absolute paths stay as they
are. `$NAME` and `${NAME}` are replaced by the environment variable `NAME`; a variable that is not set is an error.

## Keys

| Key | Meaning | Default |
|---|---|---|
| `root` | folder that relative paths start from | the folder of the file |
| `l2` | pattern of the L2 images. `{element}` stands for `grism` or `prism`; `**` matches folders at any depth. One pattern or a list. `l2_glob` is the same key under its older name | `l2/**/*_{element}_cal.asdf` |
| `work` | work directory. Keep two levels, as in `work/v1`: the spectra go to `out/` two levels above it | `work/v1` |
| `gaia` | folder of the Gaia star table `gaia_dr3.fits` | `<work>/gaia` |
| `absflux` | response files (CRDS reference type ABSFLUX) per element. `package` is the grism file that comes with `roman-wfi-grizli`; it is valid for the grism only | `{grism: package, prism: ref/roman_wfi_prism_absflux_0001.asdf}` |
| `fields` | the fields: a mapping (below), or the path of a YAML file that holds it | none |
| `catalogs` | catalog per field, `{field: path}`. Only needed for a catalog without an entry in `fields`; a `catalog` in `fields` adds to it | none |
| `run` | name of a reduction run, for example `_r2`. The reduced images go to `work/v1/detectors<run>`, and the calibration is read from `work/v1/calib<run>` | empty |
| `calibration` | name of the calibration folder `work/v1/calib<name>`, when it differs from `run` | empty |
| `slurm` | settings of `romanspec submit` (below) | none |

`stars`, `code`, `release`, `plots`, `census` and `dja` belong to the production tree of the authors, where deliveries go to a web site.
Leave them out.

### The calibration that is used

Without `run` and `calibration`, `romanspec` uses the calibration in `work/v1/calib` when that folder exists (`romanspec calibrate`
makes it), and else the one that comes with the package. With `run` or `calibration` set, the named folder is used and has to exist:
the calibration of the package is then not used. Copy its files there first (`python -c "import romanspec.config as c; print(c.PACKAGED)"`
prints where they are).

### A field

```yaml
fields:
  demo:
    catalog: catalog.fits            # the source catalog of the field: docs/catalog.md
    area: [52.4608, -52.5799, 90]    # RA, Dec (degrees), radius (arcsec): sources in this circle are extracted
    maglim: 22                       # faintest source to extract (AB magnitude); default 22
    grism: "--snr-min 3"             # options of `romanspec extract` for the grism
    prism: "--snr-min 3"             # the same for the prism
```

| Key | Meaning |
|---|---|
| `catalog` | path of the catalog. Needed for `romanspec run` |
| `area` | center and radius of the area to extract. Every exposure with a detector that touches the area is used, whatever its program. Needed |
| `maglim` | faintest catalog source that gets a spectrum. Fainter sources still take part in the model of each image, down to 23.5 (grism) and 24.5 (prism) |
| `grism`, `prism` | options that `romanspec run` adds to `romanspec extract` for that element. A field that names one element is run for that element only; a field that names none is run for both |

Useful options of `extract` for these two keys:

| Option | Effect |
|---|---|
| `--snr-min 3` | write only spectra with a median S/N of 3 per bin or more, or with a credible line |
| `--lines-only` | write only spectra with a credible emission line; sources without a peak in a quick search are skipped |
| `--no-plots` | no figures (faster for thousands of sources; `romanspec rolls DIR` makes them later) |
| `--no-redshift` | no redshift fit |

The magnitude of a source is that of its reference band: the first of F158, F146, F129, F184, F106, F087 and F213 with a flux above
twice its error.

### `slurm`

`romanspec submit --tasks N [--go] COMMAND ...` writes a batch script for a SLURM array that runs one command of `romanspec` in `N` tasks,
and submits it with `--go`. Three settings of the file go into that script:

```yaml
slurm:
  account: myproject                      # the line #SBATCH --account; left out when empty
  setup: "source {here}/env.sh"           # shell lines before the command: modules, environment
  command: "{python} -W ignore -m romanspec.cli --config {config}"    # the default
```

`{here}` is the folder of the configuration file, `{python}` the Python that runs `romanspec submit`, and `{config}` the configuration
file. More in [steps.md](steps.md).

## An example with more keys

```yaml
root: /data/roman/myfield
l2:
  - /archive/roman/p01061/**/*_{element}_cal.asdf
  - l2/*_{element}_cal.asdf
work: work/v1
absflux:
  prism: /data/roman/ref/roman_wfi_prism_absflux_0001.asdf
fields:
  a3128: {catalog: catalog/a3128.fits, area: [52.70, -52.60, 3000], maglim: 24.5, grism: "--snr-min 3"}
slurm: {account: myproject}
```

`config_basic.yaml` in the repository is a configuration of this kind for five fields, with the tree named by the environment variable
`ROMAN_SPEC_ROOT`.

## Check it

`romanspec run FIELD --plan` reads the file, prints where the spectra will go, and prints every command with its options. It runs none
of them. It does write a log file in `work/v1/logs/`, as every command of `romanspec` does.
