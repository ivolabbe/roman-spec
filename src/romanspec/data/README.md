`roman_bands.npz`: effective area (m2) of the Roman WFI imaging bands against `wave` (Angstrom), mean of the 18 detectors.
Source: `Roman_effarea_v8_SCA01..18_20240301.ecsv` (Goddard effective area tables v8, 2024-03-01).

`star_templates.npz`: templates of `classify.py`. Stars from 0.71 to 1.91 um in steps of 360 km/s, peak 1 (f_lambda); galaxies from 500 to
19,200 Angstrom at rest. No license text lies beside the star libraries; all are published for use with citation.

- 225 M, L and T dwarfs, SpeX prism, R about 75 to 120: SpeX Prism Library (A. Burgasser), files of the EAZY template tree. Each file asks
  for the citation of its own paper; most are from Burgasser et al. 2010 ApJ 710, 1142 (79), 2004 AJ 127, 2856 (34), 2008 ApJ 681, 579 (30)
  and Kirkpatrick et al. 2010 ApJS 190, 100 (14). The gap below 0.8 um is filled with the BT-Settl model that fits best.
- Pickles stars (Pickles 1998, PASP 110, 863; citation not checked), from the same tree.
- BT-Settl models, 400 to 7000 K, log g 4.5 (Allard et al. 2012; citation not checked), from the EAZY set of the Roman pipeline.
- 12 FSPS galaxies `fsps_QSF_12_v3` from grizli (MIT license).
