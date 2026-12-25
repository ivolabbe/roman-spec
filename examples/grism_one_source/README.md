# One source in four grism images (Abell 3128)

A galaxy of 20.0 mag at RA 52.63346, Dec -52.57238 with H-alpha at 1.235 um (z = 0.88). The example goes from public data at MAST
to its spectrum, redshift and line fluxes: four grism images of program 1061, two exposures at each of two position angles
(105 and 115 deg), and the source catalogs of the archive around it.

## Run it

```bash
cd examples/grism_one_source
python ../fetch_mast.py files.txt                               # 901 MB: 4 images of 212 MB, 24 catalogs (51 MB)
romanspec catalog catalogs/*_cat.parquet --out catalog.fits     # 43,608 sources, 1,371 stars, bands F106 F158 F213
romanspec run demo --nproc 4                                    # about 2 min on 4 cores, 7.2 GB
```

`romanspec.yaml` here is the whole configuration: one field, `demo`, with its catalog, the area to extract (3 arcsec around the
position) and the faintest source. `romanspec run demo --plan` prints the six steps with the command of each.

## What you get

In `out/demo_grism/`:

| file | content |
|---|---|
| `demo_16327_grism.fits` | the spectrum: combined (`SPEC1D`), rectified 2D (`SPEC2D`), per exposure (`SINGLE`, `SINGLE2D`), line fits (`LINEFIT`) |
| `demo_16327_grism.png` | spectrum, contamination model and photometry |
| `rolls/demo_16327_grism.png` | 2D and 1D per position angle, and every exposure as a strip: light at one angle only is contamination |
| `summary.ecsv`, `lines.ecsv`, `measured.ecsv` | one row per spectrum, per peak, and per source with a credible line (fluxes, widths) |
| `run.json` | the state of the steps |

`16327` is the source's number in `catalog.fits`.

## Numbers to expect

Measured on this example (2026-12-25). "Ours" is our reduction of the same galaxy with all 18 exposures and our own catalog.

| quantity | example | tolerance | ours |
|---|---|---|---|
| redshift `z` | 0.8802 | 0.001 | 0.8796 |
| credible line | H-alpha + [N II] at 12,349 A, S/N 19 | 3 in S/N | S/N 34, and [S III] 9071 and 9533 |
| median S/N per bin `snr` | 4.4 | 0.5 | 9.7 |
| spectrum over photometry `flux_ratio` | 0.91 | 0.05 | 0.86 |
| flux of H-alpha + [N II] `f_ha_nii` | 668 +- 43 x 10^-18 erg/s/cm2 | its error | 569 +- 20 |
| flux level against ours, 1.05 to 1.85 um | 0.985 (median over the bins) | 0.03 | 1 |
| exposures `nexp` | 4 | | 18 |

With four of the 18 exposures the two [S III] lines stay below the limit of the search, so the redshift rests on one line and its
automatic confidence `zq` is 1 (possible). A second peak, at 13,610 A, is seen at one angle only and is rejected (`failed: rolls`).

## One step again

Widen the area to 20 arcsec (`area: [52.63346, -52.57238, 20]` in `romanspec.yaml`) and extract again. Alignment and reduction are kept:

```bash
romanspec run demo --only extract        # 19 s: 6 sources, 2 with a credible line (the second one at z = 0.767)
romanspec run demo                       # goes on with the step that now is behind: measure
```

`--from STEP` runs a step and all that follow, `--to STEP` stops after one, `--force` aligns and reduces again what exists.
Spectra of sources that a new selection leaves out stay in the folder; `summary.ecsv` lists those of the last run.

## Limits of a small example

- **Alignment.** Each exposure has one detector here, so its pointing shift rests on 11 or 12 Gaia stars, not on about 190 as with
  all 18 detectors. Along the dispersion the four shifts differ from the full ones by 0.03 to 0.58 px (1 px is 10.8 A). This moves
  the redshift by 0.0004; with the full shifts the example gives z = 0.8797.
- **Catalog.** The catalogs of the archive hold Kron fluxes per band; for sources brighter than 22 mag they are 0.09 to 0.14 mag fainter in
  F158 than our total fluxes in this field. The model of the neighbors' light rests on them. Eight skycells are covered, not the whole detector.
- **Detector templates.** The fixed pattern of each detector (50 MB per detector) is not part of the package: the log says
  `no detector template` and the images are reduced without that correction.
