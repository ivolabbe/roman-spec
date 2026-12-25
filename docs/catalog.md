# The source catalog

`romanspec` does not detect sources. It reads a catalog of the field, from imaging, and uses it for four things:

1. **Which sources get a spectrum**: those in the `area` of the field that are brighter than `maglim`.
2. **The model of every detector image**: the trace of every catalog source down to 23.5 mag (grism) or 24.5 mag (prism), with the
   brightness and color of its photometry and the width of its size. This is what removes the light of neighbors.
3. **The flux scale**: the response is measured on the stars of the catalog, and every spectrum is compared with its own photometry.
4. **Names**: a spectrum is called `<field>_<id>`.

So the catalog should cover the detectors that are used, not only the area to extract, and it should be deeper than `maglim`.
Sources that the catalog does not have are not modeled; their light stays in the spectra of their neighbors.

## Format

One table per field, in any format that `astropy.table.Table.read` reads; FITS is the usual one. Name it in the configuration
(`catalog` of the field). Masked or missing values count as not measured.

| Column | Unit | Needed | Meaning |
|---|---|---|---|
| `id` | | yes | integer, unique in the field |
| `ra`, `dec` | degrees | yes | position (ICRS), at the epoch of the images |
| `f_<band>` | nJy | one band or more | total flux in a Roman band: `f_f062`, `f_f087`, `f_f106`, `f_f129`, `f_f146`, `f_f158`, `f_f184`, `f_f213` |
| `e_<band>` | nJy | with each flux | its 1 sigma error. A flux below twice its error counts as not measured |
| `flux_radius_arcsec` | arcsec | no | half-light radius. Without it every source gets the profile of a point source |
| `flag_star` | | no | above 0: a star. It gets the point-source profile, and its lines must be stronger to count |
| `flag_sat` | | no | above 0: saturated in the imaging. Such a star is not used for the calibration |
| `z_all` | | no | photometric redshift. It helps to say which line a single line is (`z_prior`), and appears as `z_phot` in the tables |
| `z_spec` | | no | spectroscopic redshift, where known. It is only copied to the tables |

AB magnitude = 31.4 - 2.5 log10(flux in nJy).

A source needs a flux above twice its error in at least one of F158, F146, F129, F184, F106, F087 and F213; the first of these that has
one gives its magnitude. Sources without any are dropped. F146 is not used where both F106 and F158 are measured: the wide band adds
nothing between two narrower ones.

The spectrum that the model expects of a source is its broadband photometry, interpolated between the pivot wavelengths of the bands and
flat (in f_nu) beyond them. More bands across 0.8 to 2.1 um give a better model.

## Bright stars from Gaia

Imaging catalogs often miss bright stars, or hold them with too little flux because they are saturated. Their spectra are the
strongest contamination. Inside the area that the catalog covers, `romanspec` therefore adds the Gaia stars brighter than G = 17.5 that
the catalog does not have, and replaces
the fluxes of catalog stars brighter than G = 16.5 that have less than half the flux that Gaia predicts. The band fluxes come from
relations between the Roman bands and the Gaia colors. These are fitted on the unsaturated stars of the catalog itself (G of 16 to 18.5,
`flag_star` set, `flag_sat` not set), so they are on the flux scale of the catalog. A band needs 30 such stars; without them no stars
are added. Added stars have negative ids, and a spectrum of one is called `<field>_-<number>`.

This happens once, when the catalog is first read, so run step `fetch` before the first `reduce` or `extract`. The log says how many
stars were added. If the catalog was read before the Gaia table existed, remove its slim copy `work/v1/sources/<name>.npz`; it is then
made again, with the stars.

## A changed catalog

`romanspec` keeps a slim copy of the catalog in `work/v1/sources/`. A catalog file that changes (size or date) is read again. Detector
images are reduced again when ids, positions or fluxes changed; `romanspec run FIELD --from reduce` does that.

## A catalog from the archive

The Roman archive (MAST) makes a source catalog for each of its mosaics: one file per sky cell, band and visit (`*_cat.parquet`).
`romanspec catalog` joins any number of them into one table in the format above:

```bash
romanspec catalog catalogs/*_cat.parquet --out catalog.fits
```

It needs the package pyarrow (`pip install "roman-spec[archive]"`) and no configuration. The sources are those of the band nearest
F158 among the files; a source that several files hold is kept once; the other bands are matched by position (`--radius`, default
0.25 arcsec). Know its limits before a science run:

- The fluxes are the Kron fluxes of each band, in apertures of its own. Colors are less exact than from matched apertures, and so is
  the model of the neighbors' light.
- A star is a source that the archive calls not extended, with a S/N of 20 or more.
- There is no saturation flag. Saturated stars are replaced by Gaia stars where the field has 30 or more unsaturated stars (above).
- There are no redshifts: `z_phot` and `z_spec` of the spectra are empty, and a line redshift is found without a photometric one.

A catalog from your own photometry works the same way and is usually better: deeper, with more bands, and with total fluxes that are
consistent between the bands.
