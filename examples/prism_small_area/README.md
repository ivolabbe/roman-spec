# A small area in four prism images (COSMOS)

Every source brighter than 22 mag within 60 arcsec of RA 150.29468, Dec +2.34699. At the center lies a galaxy of 21.4 mag with five
emission lines and a known spectroscopic redshift of 0.248. The example goes from public data at MAST to spectra, redshifts and line fluxes:
four prism images of program 1091, two exposures at each of two position angles (50 and 60 deg), and the source catalogs of the
archive around the area.

## Run it

```bash
cd examples/prism_small_area
python ../fetch_mast.py files.txt                               # 895 MB: 4 images of 215 MB, 40 catalogs (36 MB)
romanspec catalog catalogs/*_cat.parquet --out catalog.fits     # 16,234 sources, 496 stars, bands F087 F106 F129 F158 F184
romanspec run demo --nproc 4                                    # about 1 min on 4 cores
```

`romanspec.yaml` here is the whole configuration: one field, `demo`, with its catalog, the area, the faintest source and the options
of the extraction (`--snr-min 3`: a spectrum is written when its median S/N per bin is 3 or more, or when it has a credible line).
Step 2 (`fetch`) also gets the response file of the prism from CRDS (128 kB, to `ref/`).

## What you get

In `out/demo_prism/`: one `demo_<id>_prism.fits` and `.png` per written spectrum, `rolls/` with the figure per position angle,
`summary.ecsv` (one row per source), `lines.ecsv` (one per peak), `measured.ecsv` (sources with a credible line: fluxes and widths)
and `run.json` (the state of the steps). `<id>` is the source's number in `catalog.fits`; the galaxy at the center is `demo_5418`.

## Numbers to expect

Measured on this example (2026-12-25). "Ours" is our reduction of the same galaxy from the same four exposures, with our own catalog
and the alignment from all 18 detectors.

| quantity | example | tolerance | ours |
|---|---|---|---|
| sources in the area, spectra written, with a credible line | 35, 32, 5 | 2 | |
| redshift `z` of `demo_5418` | 0.2484 | 0.002 | 0.2477 |
| its lines | H-alpha + [N II], [S III], He I, Pa-gamma, Pa-beta | | the same |
| median S/N per bin `snr` | 20.0 | 1.5 | 19.4 |
| spectrum over photometry `flux_ratio` | 1.03 | 0.05 | 0.87 |
| flux level against ours, 0.85 to 1.75 um | 1.005 (median over the bins) | 0.02 | 1 |
| S/N of H-alpha + [N II] at 0.82 um | 44 | 10 | 73 |

## One step again

Go one magnitude fainter (`maglim: 23` in `romanspec.yaml`) and run again from the extraction. Alignment and reduction are kept:

```bash
romanspec run demo --from extract        # 30 s: 63 sources, 51 spectra written, 5 with a credible line
```

`--only STEP` runs one step, `--to STEP` stops after one, `--force` aligns and reduces again what exists; `romanspec run demo --plan`
shows the state of every step and its command. Spectra of sources that a new selection leaves out stay in the folder;
`summary.ecsv` lists those of the last run.

## Limits of a small example

- **Alignment.** Each exposure has one detector here, so its pointing shift rests on 7 or 8 Gaia stars, not on about 150 as with
  all 18 detectors. Along the dispersion the four shifts differ from the full ones by -0.66 to +0.46 px; a bin of the spectrum
  is about one px. The strongest line shows it: the exposures disagree at H-alpha, three bins there are left empty, the line has S/N 44
  and its width is not reliable. With the full shifts the same run gives S/N 73, a complete line and a flux 3% above ours.
  Continuum, the other lines and the redshift are not affected beyond the tolerances above. For science, download all detectors
  of each exposure: the alignment uses whatever `l2/` holds of an exposure.
- **Catalog.** The catalogs of the archive hold Kron fluxes per band, here from single visits of about 150 s; they are 0.15 to
  0.3 mag fainter than our total fluxes in this field, which is why `flux_ratio` is 1.03 here and 0.87 with our catalog.
  The spectrum itself changes by less than 1%.
- **Detector templates.** The fixed pattern of each detector (50 MB per detector) is not part of the package: the log says
  `no detector template` and the images are reduced without that correction.
