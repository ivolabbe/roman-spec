# Resolution of the spectra: point sources and sizes

Measured on 2026-12-24 with [O III] and [S III] lines (S/N > 12) in the eight delivered sets. Code: `src/romanspec/resolution.py`. The measurement
recovers simulated widths within 2%.

Model: `width^2 = stars(field, wavelength)^2 + 1.6^2` detector rows (EDF-S prism 2.65), and the full size of the catalog in
quadrature. Before, one value (grism 26 A) or table (prism) served all fields.

- **Why it matters**: in EDF-S prism 14 of 22 broad-line flags came from the resolution alone.
- **New field**: the usual focus is used until its stars are measured; then add a line to `STARS`.
- **Size**: the typical source adds half to three quarters of its catalog size (0.14 arcsec at r50 = 0.13, 0.19 at 0.19, 0.24 at 0.25, 0.31 at 0.44).
  Not used in the broad-line test: the spread around it gave 390 false flags in COSMOS grism.
- **Not used yet**: the angle between the dispersion and the long axis. Elongated galaxies (axis ratio < 0.6) add 0.22 arcsec along it and 0.09 across in
  the prism.
- **Not explained**: the extra width in EDF-S (program 1062). It is not in the stars across the dispersion.

## The ends of the band (2026-12-25)

Until this date two things hid lines near the ends of the spectra. The release manager found the case: `pfac_3263002876`, a quasar at z = 1.854 that got z = 1.12.

1. **The running median under the lines** repeated the last bin outside the band. One noisy bin then set the continuum of the last half window (290 A in the
   grism, 350 to 700 A in the prism). Now the spectrum is mirrored there (`lines.ENDS`). This alone gives the quasar its right redshift.
2. **The band** ended at 18,800 A in the grism and began at 8,000 A in the prism. Now lines are searched from 10,050 to 19,000 A and from 7,650 to 17,800 A
   (`extract.BAND`). The medians over a spectrum (S/N, flux over photometry, contamination) keep the old limits (`extract.CORE`): the noisy ends lowered the S/N.

Test: the 1D line search on 5,702 grism and 7,463 prism spectra of sources with known redshifts (COSMOS, EDF-N, EDF-S, A3128), peaks above S/N 6.5. `Real` is
the number that a line at the known redshift explains, less the number that redshifts of other sources explain. `Down` are negative peaks, the control.

| region | up, before | up, now | down, before | down, now | real, before | real, now |
|---|---|---|---|---|---|---|
| grism 10,050-10,200 A | 38 | 50 | 37 | 47 | 10 | 23 |
| grism 10,200-10,500 A | 179 | 177 | 36 | 34 | 60 | 68 |
| grism 10,500-18,500 A | 6,328 | 6,308 | 1,050 | 1,048 | 3,304 | 3,304 |
| grism 18,500-18,800 A | 158 | 142 | 47 | 45 | 53 | 56 |
| grism 18,800-19,000 A | 64 | 54 | 32 | 31 | 21 | 20 |
| prism 7,650-8,000 A | 37 | 32 | 2 | 10 | 30 | 31 |
| prism 8,000-8,600 A | 92 | 92 | 1 | 1 | 79 | 80 |
| prism 8,600-16,900 A | 1,720 | 1,718 | 10 | 10 | 1,499 | 1,500 |
| prism 16,900-17,500 A | 96 | 91 | 1 | 0 | 76 | 76 |
| prism 17,500-17,800 A | 11 | 24 | 0 | 26 | 11 | 24 |

`Before` is the old median with the new band.
