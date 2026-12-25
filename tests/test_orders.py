"""Zeroth orders: shape, brightness fit under a first order, and the image that is subtracted."""
import numpy as np
import pytest
from astropy.table import Table

from romanspec import orders


def test_templates_are_normalized_and_about_half_a_percent() -> None:
    t = orders.templates()
    assert t["shape"].shape == (18, len(t["rows"]), len(t["cols"])) and np.allclose(t["shape"].sum((1, 2)), 1, atol=1e-4) and t["shape"].min() >= 0
    assert (t["fraction"] > 0.003).all() and (t["fraction"] < 0.006).all()
    knot = t["shape"][:, (t["rows"] > -36) & (t["rows"] < -20)].sum((1, 2))
    assert (knot > 0.03).all() and (knot < 0.15).all()


class FakeExposure:
    detector = "WFI07"


@pytest.fixture
def scene(monkeypatch) -> dict:
    """Two parents of one brightness, the second an extended source; a first order runs along the columns of the first spot."""
    t, rng, n = orders.templates(), np.random.default_rng(3), 4088
    x, y = np.array([1000.3, 2000.0, 3000.0]), np.array([1500.6, 1500.0, 1500.0])
    monkeypatch.setattr(orders, "positions", lambda *_: (x[:, None], y[:, None]))
    u, v = (x - 2044) / 2044, (y - 2044) / 2044
    off = t["offset"][6] @ np.array([np.ones(3), u, v])
    image = rng.normal(0, 0.05, (n, n)).astype(np.float32)
    counts = np.array([30.0, 30.0, 0.001])
    monkeypatch.setattr(orders, "first_order_counts", lambda *_: counts / t["fraction"][6])
    for k, blur in ((0, 0.0), (1, np.sqrt((0.4 / 0.11) ** 2 - 1.25**2) / 1.18)):
        cy, cx = int(np.rint(y[k] + off[0, k])), int(np.rint(x[k] + off[1, k]))
        s = orders._stamp(7, blur, y[k] + off[0, k] - cy, x[k] + off[1, k] - cx)
        image[cy + t["rows"][0]:cy + t["rows"][-1] + 1, cx + t["cols"][0]:cx + t["cols"][-1] + 1] += 1.3 * counts[k] * s
    trace = 0.8 * np.exp(-0.5 * ((np.arange(n) - 1001) / 1.3) ** 2)
    image += trace.astype(np.float32)
    cat = {"ra": np.zeros(3), "dec": np.zeros(3), "mag": np.array([16.0, 16.0, 18.0]), "star": np.array([True, False, True]), "r50": np.array([0.14, 0.4, 0.14]),
           "flux": np.ones((3, 1)), "pivot": np.array([15770.0])}
    return {"image": image, "cat": cat, "err": np.full((n, n), 0.05, np.float32), "trace": trace}


def test_brightness_is_fitted_and_the_crossing_first_order_stays(scene: dict) -> None:
    got = orders.model(FakeExposure(), None, scene["cat"], None, scene["image"], scene["err"], np.ones(scene["image"].shape, bool))
    assert len(got.hits) == 2 and np.allclose(got.hits["ratio"], 1.3, atol=0.08)
    left = scene["image"] - got.model - scene["trace"].astype(np.float32)
    for x0 in (1000, 2000):
        box = np.s_[1460:1530, x0 - 6:x0 + 13]
        assert abs(left[box].sum()) < 4 * 0.05 * np.sqrt(left[box].size)
    assert got.error.max() > 0 and got.model[:1000].sum() == 0


def test_flagged_pixels_do_not_pull_the_fit(scene: dict) -> None:
    good = np.ones(scene["image"].shape, bool)
    bright = scene["image"] > 0.8 * scene["image"][1400:1600, 990:1015].max()
    good[bright] = False
    image = np.where(bright, 0, scene["image"])
    got = orders.model(FakeExposure(), None, scene["cat"], None, image, scene["err"], good)
    assert abs(got.hits["ratio"][list(got.hits["index"]).index(0)] - 1.3) < 0.12


def test_stars_outside_the_catalog_get_fluxes_from_their_color() -> None:
    rng = np.random.default_rng(0)
    n = 400
    ra, dec, g, color = 50 + rng.uniform(-0.2, 0.2, n), rng.uniform(-0.2, 0.2, n), rng.uniform(16.2, 18.3, n), rng.uniform(0.6, 2.4, n)
    mags = g - 0.4 * color
    cat = {"ra": ra, "dec": dec, "star": np.ones(n, bool), "sat": np.zeros(n, bool), "mag": mags, "pivot": np.array([15770.0]), "flux": 10 ** (0.4 * (31.4 - mags))[:, None]}
    gaia = Table({"ra": np.append(ra, 50.3), "dec": np.append(dec, 0.0), "pmra": np.zeros(n + 1), "pmdec": np.zeros(n + 1), "phot_g_mean_mag": np.append(g, 14.0),
                  "phot_bp_mean_mag": np.append(color, 1.5), "phot_rp_mean_mag": np.zeros(n + 1)})
    got = orders.beyond(cat, gaia)
    assert len(got["id"]) == 1 and got["id"][0] == -n - 1 and abs(got["mag"][0] - 13.4) < 0.05
