Calibration that comes with the package. `romanspec` uses it when the work directory has none of its own (`work/v1/calib`);
`romanspec calibrate` measures a new one from the reduced images and starts from a copy of these files.

Measured on Roman WFI commissioning and early science data that are public at MAST, with this package (run r4, 2026-12-25):

| file | content |
|---|---|
| `psf_<element>.npz` | cross-dispersion profile of a point source (`psf`, on `profiles.GRID`), from the days after the focus change of 2026-10-18 |
| `psf_<element>_<program>_<day>.npz` | the same for one program and day, where 18 or more detector images exist; stars were 25 to 30% broader before the focus change |
| `response_<element>.npz` | in-flight correction of the CRDS ABSFLUX curve per detector (`wave`, `curve`), from unsaturated stars with broadband photometry; grism from stars in COSMOS, prism from stars in EDF-S |
| `flat_<element>.npz` | smooth change of the sensitivity over each detector, third-order polynomial (`coefficients[detector, term]`) |
| `edges_grism.ecsv` | shift of the band edges of the grism over each detector |
| `wavelength_prism.ecsv` | wavelength offset of the prism per detector, in rows |

Not included: the detector templates `pattern_<element>_<detector>.npy` (fixed pattern in units of the sky level, 50 MB each).
Without them an image is reduced without that correction, and the log says so.
