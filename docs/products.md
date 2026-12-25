# What comes out: files and columns

`romanspec run FIELD` and `romanspec extract` write one folder of spectra, `out/<field>_<element>/` or the folder given with `--out`.
`element` is `grism` or `prism`. `name` is `<field>_<catalog id>`; for `--pos` it is the position. A negative id is a bright Gaia star
that the catalog lacks.

| File | Content |
|---|---|
| `<name>_<element>.fits` | the spectrum of one source |
| `<name>_<element>.png` | the 2D and 1D spectrum with the photometry; the lines are marked when the redshift quality is 2 or 3 |
| `rolls/<name>_<element>.png` | 2D and 1D per roll angle, and every exposure as a strip (`romanspec rolls DIR` writes `.jpg`) |
| `rolls/<name>_<element>_lines.png` | the fitted components of Halpha and of Hbeta with [O III] |
| `summary.ecsv` | one row per extracted spectrum |
| `lines.ecsv` | one row per detected peak |
| `measured.ecsv` | one row per source with a credible line (`romanspec measure`) |
| `searched.ecsv` | with `--lines-only`: the sources that were searched and had no peak |
| `run.json`, `code_*.txt`, `measure_code*.txt` | the state of the steps, and the version of the code that made the files |

A run as a SLURM array writes one table per task: `summary_<k>.ecsv`, `lines_<k>.ecsv`, `measured_<k>.ecsv`.

Wavelengths are in Angstrom, observed, in vacuum. Flux densities are in erg/s/cm2/A. Line fluxes in `measured.ecsv` are in
1e-18 erg/s/cm2. S/N is the signal-to-noise ratio.

## `<name>_<element>.fits`

| Extension | Content |
|---|---|
| 0, header | `RA`, `DEC`, `ELEMENT`, `NEXP` (exposures), `MEDSNR` (median S/N per bin), `ERRSCALE`, `ONESIDED`, `PROFR50` (half-light radius of the profile used, arcsec; 0 is a point source); from the catalog `FIELD`, `CATID`, `MAG`, `STAR`, `Z_PHOT`, `Z_SPEC`; `TARGET`; with a redshift `Z_LINE`, `Z_QUAL` |
| `SPEC1D` | the combined spectrum: `wave`, `wave_lo`, `wave_hi`, `flux`, `err`, `contam`, `n` (exposures per bin), `crossing`, `trust`. NaN means no data |
| `SPEC2D` | the 2D spectrum with the contamination subtracted, in DN/s: 25 rows of 0.11 arcsec, the source on row 12 (zero-based), by the bins of `SPEC1D` |
| `SINGLE` | one row per exposure: `exposure`, `snr`, `pa` (position angle of the aperture, degrees), `exptime` (s), `noise` (median pixel error per `SPEC1D` bin, DN/s), and on the rows of that exposure `wave`, `flux`, `err`, `contam` |
| `ERR2D` | the error of `SPEC2D`, DN/s |
| `SINGLE2D` | exposures x 25 rows x `SPEC1D` bins, DN/s, contamination subtracted, in the order of `SINGLE`. Compressed (Rice): read it with astropy |
| `LINEFIT` | after `measure`: one row per fitted model of `ha` (Halpha + [N II] + [S II]) and `hb` (Hbeta + [O III]): `line`, `model`, `best`, `bic`, parameters and errors, and the curves `total`, `narrow`, `broad`, `continuum` on the `SPEC1D` bins (1e-18 erg/s/cm2/A, NaN outside the fit) |
| `LINESPEC` | after `measure`: `flux`, `err` on the `SPEC1D` bins, 1e-18 erg/s/cm2/A, with the continuum filtered out: the data under the `LINEFIT` curves |

- `contam` is the modeled light of other sources. It is already subtracted from `flux`.
- `crossing` is light across the trace that was removed beside the model (a neighbor that the catalog does not have, a spike).
- `trust` is the contamination class of each bin (below).
- The sensitivity is close to zero outside 1.00 to 1.90 um (grism) and 0.76 to 1.80 um (prism).
- For a view of the emission lines in 2D, subtract a running median along the wavelength axis from each row.
- To draw the line fit: the row with `best` true over `LINESPEC`. `narrow` and `broad` are without `continuum`; `total` includes it.

## Contamination classes

The spectrum is judged in pieces of 400 A (grism) or 800 A (prism). `R` is the light that was removed there (models of neighbors, plus
3 times the rms of the light across the trace) over the flux that the photometry of the source expects.

| Class | Name | Rule |
|---|---|---|
| 0 | clean | `R` below 0.3 |
| 1 | corrected | `R` of 0.3 or more, and the piece still follows the shape of the photometry within 30% (or 3 sigma) |
| 2 | suspect | it does not, and `R` is below 2.5 |
| 3 | bad | it does not, and `R` is 2.5 or more |

`trust` holds the class per bin (-1: no data). `contam_class` of a spectrum is 3 when 30% of it is bad, 2 when 20% is suspect or bad,
1 when less than 90% is clean, else 0. `line_contam_class` is the class at the strongest credible line (-1 without one).

## `summary.ecsv`

| Column | Meaning |
|---|---|
| `name`, `ra`, `dec`, `element` | the source and the element |
| `nexp` | exposures in the combined spectrum |
| `snr` | median S/N per bin, over 1.02 to 1.88 um (grism) or 0.80 to 1.78 um (prism) |
| `error_scale` | factor on the errors, from the scatter between the exposures |
| `one_sided` | fraction of bins where the roll angles disagreed and the brighter one was dropped |
| `flux_ratio` | spectrum over the photometry (interpolated between the bands), median. Far from 1: wrong photometry, a fragment of a larger source, or bad contamination |
| `contam` | modeled contamination over the flux of the photometry, median |
| `mag`, `star`, `z_phot`, `z_spec` | from the catalog: magnitude, `flag_star`, `z_all`, `z_spec` |
| `z`, `z_err` | automatic redshift from the lines alone, and its error if the lines are named rightly |
| `zq` | its quality. 3: two or more lines, one of them [O II], [O III] or Halpha, and a clear lead over every other redshift. 2: one strong line with a lead. 1: possible. 0: none. At most 1 when the contamination exceeds the source or the spectrum is off the photometry by more than a factor 2 |
| `dchi2`, `margin` | chi-square gain of the lines over a spectrum without lines; lead of the best redshift over the next one |
| `lines` | the lines above 4 sigma at `z` |
| `broad` | the fit with broad lines was the best one |
| `n_credible`, `tier` | number of credible lines; `A` when one is seen at two roll angles, `B` when only one roll angle covers them |
| `line_wave`, `line_snr`, `line_flux` | the strongest credible line: wavelength, S/N, flux (erg/s/cm2) |
| `contam_class`, `line_contam_class` | contamination classes (above) |
| `suspect` | flags of the strongest credible line, as a sum: 1 light that crosses the trace, 2 the model of a neighbor changes there, 4 no second roll angle to confirm it, 8 low S/N |
| `n_suspect` | credible lines with flag 1 or 2 |
| `crossing_snr` | strongest light removed across the trace, over the error of a bin |
| `size` | half-light radius of the profile used (arcsec); 0 is a point source |
| `written` | the spectrum file was kept |
| `star_spec`, `star_spec_type`, `star_spec_lead` | prism only: 1 when a star fits the spectrum better than any galaxy or quasar; its type; the chi-square lead of the star (the flag needs 10) |

A spectrum is kept (`written`) when it has a credible line, or when its S/N reaches `--snr-min`, it has 60 or more good bins, and it
agrees with the photometry within a factor 3.

**The automatic redshifts are not validated.** Use them as "automatic line fit, unverified", not as catalog redshifts.

## `lines.ecsv`

One row per peak above S/N 6.5: `name`, `element`, `wave`, `snr`, `flux` and `flux_err` (erg/s/cm2), `sigma` (width of the best filter,
bins), `contrast` (peak over continuum), `rolls` (roll angles that cover it), `roll_snr`, `roll_ratio`, `offset` (px across the
dispersion), `shift` (bins between the roll angles), `focus` (light within the width of the source over the light within 8 px),
`contam_step`, `crossing`, `suspect`, `credible`, `tier` and `failed` (the tests that it did not pass). Use the `credible` rows.
The tests are listed in the README.

## `measured.ecsv`

One row per source with a credible line. Units and descriptions are also in the file. Fluxes are in 1e-18 erg/s/cm2. A FWHM is in km/s,
with the instrument and the size of the source removed.

- `z`, `z_err`, `zq`, `lines`: as in `summary.ecsv`, fitted again.
- `z_prior`, `z_prior_err`, `z_prior_p`, `z_prior_lines`, `z_prior_differs`: the redshift when the photometric redshift helps to say which
  line it is; its error; its probability against other names of the lines; the lines above 4 sigma there; 1 where it differs from `z` by
  more than 0.01 (1 + z).
- `z_measured`: the redshift at which the lines were measured: `z_prior` where it exists, else `z`.
- `f_X`, `e_X`, `fwhm_X`, `e_fwhm_X`, `fwhm_X_lim` for X = `ha`, `hb`, `oiii`, and `oii`, `neiii`, `hg`, `sii`, `siii`, `hei`; `f_nii`.
  A width is given only for a line above 5 sigma.
- `ew_X`, `e_ew_X` for `ha`, `hb`, `oiii` (5008 A only): rest-frame equivalent width in A over the photometry, after removal of the
  lines from the bands. `ew_X_spec`: over the continuum of the spectrum beside the line (empty below 3 sigma; left-over contamination adds
  to that continuum).
- `f_ha_broad`, `fwhm_ha_broad` and errors, `ha_model` (narrow, single, fixed, free), `ha_dbic`, `ha_broad`; the same for `hb`.
- From the summary: `ra`, `dec`, `mag`, `star`, `tier`, `n_credible`, `line_wave`, `line_snr`, `z_phot`, `size`, `contam`, `flux_ratio`.

### The broad-line columns

Halpha is described when it carries the broad line, else Hbeta when it does, else Halpha, else Hbeta.

| Column | Unit | Meaning |
|---|---|---|
| `broad` | | 0 no broad Balmer line; 1 the whole line is one broad Gaussian; 2 a narrow line plus a broad component |
| `bl_good` | | `broad` > 0, contamination below the source (`contam` < 1), spectrum within a factor 2 of the photometry, not a star (`star_any`), and `bl_focus` of 0.5 or more |
| `bl_focus` | | part of the light of the broad line that lies on the trace of the source in 2D. Star glow and ghosts have about 0.3, compact sources 0.6 to 0.9 |
| `star_any` | | a star by its shape (`flag_star`) or, where the configuration names a table of stellar fits (`stars`), by its colors. Not set when the spectrum has two or more credible lines, unless the star test of the prism calls it a star |
| `bl_line` | | `ha` or `hb`: the line that the other columns describe |
| `bl_model` | | narrow; single (one free Gaussian); fixed (narrow width = [O III], plus broad); free (both widths free, only where [O III] is not measured) |
| `bl_fwhm_narrow`, `e_bl_fwhm_narrow` | km/s | FWHM of the narrow component. Empty when `broad` = 1. The error is empty when the width is fixed to [O III] |
| `bl_fwhm_narrow_lim` | | 0 measured, -1 unresolved (below 50 km/s), 1 at the upper fit limit. The width is empty for -1 and 1 |
| `bl_fwhm_broad`, `e_bl_fwhm_broad` | km/s | FWHM of the broad line (`broad` = 1) or component (`broad` = 2); empty when `broad` = 0 |
| `bl_f_broad`, `e_bl_f_broad` | 1e-18 erg/s/cm2 | its flux |
| `bl_f_total`, `e_bl_f_total` | 1e-18 erg/s/cm2 | flux of the whole Balmer line, narrow and broad, without [N II] |
| `ha_blend` | | 1 in prism spectra: Halpha and [N II] are one line. `bl_f_total` and `bl_ew` then include [N II]; `f_ha_nii` is their sum in every spectrum, `f_ha` alone is not constrained |
| `bl_ew`, `e_bl_ew` | rest-frame A | equivalent width of the whole line over the broadband photometry, after removal of the emission lines from the bands. A neighbor blended into the catalog source makes it too low |
| `bl_ew_broad` | rest-frame A | the same for the broad line or component |
| `bl_dbic` | | BIC(narrow only) - BIC(chosen model). `broad` > 0 needs more than 10, a broad flux above 5 sigma, and the width test |

- **Width test**: above 1000 km/s, or above twice a resolved [O III] width. A width at the fit limit (10,000 km/s) is left-over
  continuum and is never broad.
- **Resolution**: all widths have the instrument and the source size removed. Grism: 26 A (560 km/s at 1.4 um), good to 3 A. Prism,
  measured on [O III] of compact emitters and good to about 10%: R = 124, 97, 69, 65, 69 at 0.90, 1.05, 1.32, 1.50, 1.63 um
  (4600 km/s at 1.5 um). The errors do not include the uncertainty of the resolution. A prism width below the resolution is not a
  measurement. More: [resolution.md](resolution.md).
- **Every `fwhm_X` has a code `fwhm_X_lim`** with the meaning of `bl_fwhm_narrow_lim`.
- **Delta BIC** says that a second component is needed, not that it is a broad-line region: 1.7% of 360 clean galaxies pass the same
  test (Delta BIC > 10, width, 5 sigma) in [O III], 3.4% at [O III] S/N above 19 (outflows included).
- **The broad width depends on the model**: for one source 2640 km/s with the narrow width tied to [O III], 4140 km/s with it free.
- **A broad flag is an automatic result.** Cool dwarfs and left-over contamination can imitate one.
