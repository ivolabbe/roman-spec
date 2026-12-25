"""Clean, corrected, suspect and bad pieces of a spectrum."""
import numpy as np

from romanspec import contamination as c

WAVE = np.arange(10000.0, 19000.0, 10.8)


def judge(removed: float, off: float, part: slice = slice(None)) -> np.ndarray:
    own = np.full(len(WAVE), 1.0)
    contam, flux = np.zeros(len(WAVE)), own + np.random.default_rng(0).normal(0, 0.05, len(WAVE))
    contam[part] = removed
    flux[part] += off
    return c.pieces(WAVE, flux, np.full(len(WAVE), 0.05), contam, None, own, "grism")


def test_the_class_follows_the_removed_light_and_the_agreement() -> None:
    part = slice(300, 600)
    got = [c.overall(judge(*x, part)) for x in ((0.1, 0), (0.8, 0), (2, 0), (0.8, 0.6), (4, 0), (4, 0.9))]
    assert got == [c.CLEAN, c.CORRECTED, c.CORRECTED, c.SUSPECT, c.CORRECTED, c.BAD]


def test_an_offset_or_a_slope_of_the_whole_spectrum_is_not_contamination() -> None:
    own = np.full(len(WAVE), 1.0)
    for shape in (0.7, np.linspace(0.8, 1.2, len(WAVE))):
        got = c.pieces(WAVE, own * shape, np.full(len(WAVE), 0.05), np.full(len(WAVE), 0.5), None, own, "grism")
        assert c.overall(got) == c.CORRECTED


def test_one_bad_piece_makes_a_spectrum_suspect_and_the_line_elsewhere_stays_clean() -> None:
    got = judge(5, 1.0, slice(0, 200))
    assert c.overall(got) == c.SUSPECT and c.at_line(got, WAVE, 10500) == c.BAD and c.at_line(got, WAVE, 17000) == c.CLEAN


def test_local_light_counts_and_bins_without_data_have_no_class() -> None:
    own, flux = np.ones(len(WAVE)), np.ones(len(WAVE))
    flux[:50] = np.nan
    got = c.pieces(WAVE, flux, np.full(len(WAVE), 0.05), np.zeros(len(WAVE)), np.full(len(WAVE), 0.2), own, "grism")
    assert (got[:50] == -1).all() and got[200] == c.CORRECTED
