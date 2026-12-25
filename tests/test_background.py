"""Light that crosses the trace is removed; lines, continuum and extended sources stay."""
import numpy as np
import pytest

from romanspec import profiles
from romanspec.extract import local_background

ROWS, COLS, REACH = 600, 81, 24


def scene(line: float, band: float, kind: int, noise: float = 1.0, seed: int = 0, height: float = 12.0) -> tuple[np.ndarray, ...]:
    """Residual image with a source (continuum 5, a line at row 200) and a tilted band across the trace at row 400."""
    rng = np.random.default_rng(seed)
    y, x = np.arange(ROWS), 40.0 + 0.01 * np.arange(ROWS)
    table = profiles.library(profiles.gaussians())[kind]
    d = np.arange(COLS)[None, :] - x[:, None]
    flux = 5 + line * np.exp(-0.5 * ((y - 200) / 1.3) ** 2)
    light = band * np.exp(-0.5 * ((y[:, None] - 400 - 0.15 * d) / height) ** 2)
    image = flux[:, None] * np.interp(d, profiles.GRID, table) + light + rng.normal(0, noise, (ROWS, COLS))
    return image.astype(np.float32), np.full((ROWS, COLS), noise**-2, np.float32), y.astype(np.int32), x, table, flux


def rate(image: np.ndarray, iv: np.ndarray, x: np.ndarray, table: np.ndarray, bands: np.ndarray | None) -> np.ndarray:
    col = np.rint(x).astype(int)[:, None] + np.arange(-REACH, REACH + 1)
    p = np.interp(col - x[:, None], profiles.GRID, table)
    data = image[np.arange(ROWS)[:, None], col] - (0 if bands is None else bands)
    return (data * p).sum(1) / (p**2).sum(1)


@pytest.mark.parametrize("kind", [0, 4])
def test_a_band_goes_and_the_line_stays(kind: int) -> None:
    image, iv, y, x, table, flux = scene(60.0, 8.0, kind)
    bands, spread, excess = local_background(image, iv, y, x, np.zeros(ROWS), table, REACH)
    before, after = (rate(image, iv, x, table, b) - flux for b in (None, bands))
    err = (np.interp(np.arange(-REACH, REACH + 1), profiles.GRID, table) ** 2).sum() ** -0.5
    assert before[395:405].mean() > 10 * err and abs(after[395:405].mean()) < 0.1 * before[395:405].mean()   # 6% stay: the price of sharing the background over 4 rows
    assert abs(after[196:205].sum()) < 0.05 * (flux[196:205] - 5).sum()
    assert abs(after[250:350].mean()) < 0.3 * err          # the continuum keeps its level
    assert np.median(excess) == 1 and excess.max() < 1.6


def test_the_added_noise_is_the_one_that_is_claimed() -> None:
    more, base = [], []
    for seed in range(30):
        image, iv, y, x, table, flux = scene(0.0, 0.0, 0, seed=seed)
        bands, spread, _ = local_background(image, iv, y, x, np.zeros(ROWS), table, REACH)
        base.append(np.var((rate(image, iv, x, table, None) - flux)[60:-60]))
        more.append(np.var((rate(image, iv, x, table, bands) - flux)[60:-60]))
    added = np.mean(more) - np.mean(base)
    assert 0 < added < 0.15 * np.mean(base)
    assert 0.6 < added / np.median(spread) < 1.6


def test_structure_beside_the_trace_that_no_level_describes_raises_the_errors() -> None:
    image, iv, y, x, table, _ = scene(0.0, 0.0, 0)
    image[300:320, 50:58] += 25
    excess = local_background(image, iv, y, x, np.zeros(ROWS), table, REACH)[2]
    assert excess[305:315].min() > 3 and excess[:280].max() < 1.5
