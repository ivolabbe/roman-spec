"""Width of an unresolved line in the stacked spectra of a field. Measured on 2026-12-24 (docs/resolution.md).

A star has the width of the point source across the dispersion, which follows the focus of its date. The stack of a source is wider: the exposures
are offset by 0.25 to 0.35 row against each other, and their rows are rebinned. One term in quadrature describes that in every field but EDF-S:
1.55, 1.64 and 1.68 rows in the prism of COSMOS, EDF-N and PFAC. In the grism it leaves 150 to 320 km/s for the emission-line galaxies.
"""
from __future__ import annotations

import numpy as np

GRISM_ROW = 10.8                                                                 # Angstrom per detector row
PRISM_ROW = ([7500, 9000, 11000, 14000, 17500], [18, 32, 53, 80, 90])            # at these wavelengths (A)
AT = (10000, 14000, 18000)
#: FWHM of stars across the dispersion (rows) at :data:`AT`, median over the exposures of a field. PFAC grism is mostly program 1088, EDF-S 1062:
#: both before the focus of late October 2026.
STARS = {("a3128", "grism"): (1.88, 2.00, 2.11), ("cosmos", "grism"): (1.83, 1.94, 2.06), ("edfn", "grism"): (1.93, 2.05, 2.16), ("pfac", "grism"): (2.23, 2.32, 2.45),
         ("cosmos", "prism"): (1.88, 2.12, 2.27), ("edfn", "prism"): (1.96, 2.19, 2.32), ("pfac", "prism"): (1.94, 2.26, 2.44), ("edfs", "prism"): (2.43, 2.59, 2.77)}
USUAL = {"grism": (1.9, 2.0, 2.1), "prism": (1.95, 2.2, 2.3)}                    # a field without a measurement: the focus since late October
EXTRA = 1.6                                                                      # rows, in quadrature
EXTRA_OF = {("edfs", "prism"): 2.65}                                             # 2.5 to 2.8 from 39 lines; the cause is not known


def row(element: str, wave: np.ndarray | float) -> np.ndarray:
    """Angstrom per detector row."""
    return np.interp(wave, *PRISM_ROW) if element == "prism" else np.full(np.shape(wave), GRISM_ROW)


def fwhm(element: str, wave: np.ndarray | float, field: str = "") -> np.ndarray:
    """FWHM (Angstrom) of an unresolved line of a point source in the stack of a field."""
    stars = np.interp(wave, AT, STARS.get((field, element), USUAL[element]))
    return np.hypot(stars, EXTRA_OF.get((field, element), EXTRA)) * row(element, wave)
