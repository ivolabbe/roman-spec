"""Verdict of an exposure from measured numbers, and the measurements on synthetic stars and lines."""
import numpy as np
import pytest

from romanspec import exposures as ex

GOOD = {"registered": True, "n_star": 200, "width": 1.01, "star_recovered": 1.0, "star_found": 1.0, "star_flux": 1.0, "star_dx_left": 0.1, "noise": 1.04, "jump": 0.7, "n_pair": 90, "line_own": 1.0,
        "line_err": 0.02, "line_width_y": 1.02, "line_dy": 0.1, "line_dy_err": np.nan}


@pytest.mark.parametrize(("change", "want", "repair"), [
    ({}, "use", ""),
    ({"width": 1.45, "star_recovered": 0.72, "star_found": 0.84}, "repair", "profile"),
    ({"star_found": 1.12}, "use", ""),                                                                  # an own profile fitted the bright traces worse
    ({"width": 1.23, "star_recovered": 0.85, "star_found": 0.96}, "use", ""),                           # 1088: that of the day fits
                                       # 1033, 2026-10-14: sharp again with its own profile
    ({"line_dy": -0.81, "line_dy_err": 0.04}, "repair", "shift"),                                                            # 1034, 2026-10-22
    ({"width": 1.8, "star_recovered": 0.64, "line_width_y": 1.34}, "reject", ""),                       # 1028, 2026-11-05: blurred along the dispersion too
    ({"width": 2.6, "star_recovered": 0.52, "star_flux": 0.46}, "reject", ""),                          # 1088, first after a move
    ({"line_own": 0.11}, "reject", ""),                                                                 # 1034, 2026-10-18: the light is spread out
    ({"line_own": 0.86, "line_err": 0.03}, "use", ""),                                                  # within the error of the measurement
    ({"jump": 0.1, "line_width_y": 1.5}, "use", ""),                                                    # stars did not move: the lines of this pointing are odd
    ({"star_flux": np.nan, "n_pair": 0, "line_own": np.nan, "width": 1.6, "star_recovered": 0.8}, "reject", ""),   # nothing to check the flux with
    ({"n_star": 3}, "reject", ""),
    ({"jump": np.nan, "line_width_y": 1.5}, "reject", ""),                                              # an unknown jump share does not skip the line test
    ({"line_dy": -0.81, "line_dy_err": 0.3}, "reject", ""),                                             # a shift that is not known well enough
    ({"noise": 1.4}, "reject", "")])
def test_verdict_follows_the_limits(change: dict, want: str, repair: str) -> None:
    got = ex.verdict(GOOD | change)
    assert got[:2] == (want, repair) and (want == "use") == (got[2] == "")


def test_a_rejected_exposure_returns_only_when_it_passes_clearly(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    """r0108801001001011001_0016, 2026-12-25: 15% of the line flux missing is within the allowance for a new exposure, not for a rejected one."""
    from astropy.table import Table
    listed = tmp_path / "listed.yaml"
    listed.write_text("exposures:\n  edge: 'measured: line flux 0.84'\n  fine: 'measured: line flux 0.80'\n")
    monkeypatch.setattr(ex, "EXCLUDE", listed)
    edge = {"line_own": 0.849, "line_err": 0.026, "line_width_y": 1.21}
    rows = [GOOD | {"exposure": n, "element": "grism", "line_shift": 0.0} | c for n, c in (("edge", edge), ("new", edge), ("fine", {"line_own": 0.95}))]
    t = Table(rows=rows)
    ex.decide(_cfg(tmp_path), t)
    assert t["verdict"].tolist() == ["reject", "use", "use"] and t["why"][0] == "line flux 0.85"


def test_profile_of_a_drifted_star_is_measured() -> None:
    rng = np.random.default_rng(0)
    dx = np.arange(-60, 61)[None, :] + rng.uniform(-0.5, 0.5, 900)[:, None]
    wave = np.linspace(10000, 19000, 900)
    size = {}
    for core in (0.55, 1.6):
        v = 50 * ex.pixel_profile(dx, core, 0.7, 0.85, 0.15, 5.0) + rng.normal(0, 1, dx.shape)
        fit = ex._star(v, dx, wave, ex.BINS["grism"], 0.0)
        assert abs(np.median([f[4] for f in fit]) - 0.7) < 0.05
        size[core] = np.median([ex._r80(ex._light(f)) for f in fit])
        assert abs(np.median([f[0] for f in fit]) - core) < 0.1
    assert size[1.6] > 1.3 * size[0.55]


def test_line_stack_finds_shift_width_and_lost_light() -> None:
    y, x = np.mgrid[-ex.KY:ex.KY + 1, -ex.KX:ex.KX + 1]
    line = lambda dy, sy, light: light * np.exp(-0.5 * (((y - dy) / sy) ** 2 + (x / 1.0) ** 2)) / (2 * np.pi * sy)  # noqa: E731
    rng = np.random.default_rng(1)
    many = lambda *p: np.array([line(*p) + rng.normal(0, 0.004, y.shape) for _ in range(60)], np.float32)  # noqa: E731
    total = {}
    for k in range(60):
        total[k] = [sum(line(0, 1.3, 1.0) + rng.normal(0, 0.004, y.shape) for _ in range(5)), np.full(y.shape, 5.0), 5]
    ref, shape = ex._clean(total)
    assert len(ref) == 60
    c = {"stamp": many(-0.8, 1.6, 0.7), "valid": np.ones((60, *y.shape), bool), "weight": np.ones(60), "line": np.arange(60), "sca": np.repeat([1, 2, 3, 4], 15)}
    got = ex._paired(c, ref, shape)
    assert abs(got["line_dy"] + 0.8) < 0.1 and abs(got["line_own"] - 0.7) < 0.05 and abs(got["line_width_y"] - 1.6 / 1.3) < 0.08


def test_cutout_is_moved_to_the_center() -> None:
    y, x = np.mgrid[0:21, 0:15].astype(float)
    u = np.exp(-0.5 * (((y - 10.3) / 2) ** 2 + ((x - 6.6) / 2) ** 2))
    v = ex._move(u, 0.3, -0.4)
    j, i = np.mgrid[0:19, 0:13]
    assert abs((v * j).sum() / v.sum() - 9) < 0.02 and abs((v * i).sum() / v.sum() - 6) < 0.03


def _cfg(tmp_path):  # noqa: ANN001, ANN202
    from types import SimpleNamespace
    (tmp_path / "exposures").mkdir()
    return SimpleNamespace(work=tmp_path, psf=lambda _: tmp_path / "none.npz", registration=lambda n: tmp_path / f"{n}.ecsv")


def _registration(path, dy: float) -> None:  # noqa: ANN001
    """A stellar registration of nine stars with one shift, as ``roman_wfi_grizli`` writes it."""
    from astropy.table import Table
    from roman_wfi_grizli import gdps
    v2, v3 = (q.ravel().astype(float) for q in np.mgrid[0:3, 0:3] * 100.0)
    t = Table({"detector": ["WFI07"] * 9, "v2": v2, "v3": v3, "dx": np.full(9, 1.5), "dy": np.full(9, dy), "map_dx": np.zeros(9), "map_dy": np.zeros(9)},
              meta={"observation_id": "x", "element": "G150", "rotation": False, "map_sha256": gdps.OPTMODEL_SHA256})
    t.write(path, format="ascii.ecsv", overwrite=True)


def _blurred(core: float, n: int = 40) -> list[dict]:
    """Stars of an exposure whose traces are Gaussians of width ``core`` with a little noise in the fits."""
    rng = np.random.default_rng(4)
    return [{"sca": 7, "fit": [[core * rng.normal(1, 0.03), 0.9, 0.1, 5.0, 0.0] for _ in range(4)]} for _ in range(n)]


def test_repairs_are_made_by_the_limits_and_only_once(tmp_path) -> None:  # noqa: ANN001
    import json

    import yaml
    from astropy.table import Table
    from roman_wfi_grizli.field import FieldRegistration

    from romanspec import register
    cfg = _cfg(tmp_path)
    case = {"good": {}, "bad": {"star_flux": 0.4}, "blurred": {"width": 1.6, "star_found": 0.80}, "moved": {"line_dy": -0.8, "line_dy_err": 0.05},
            "unsure": {"line_dy": -0.8, "line_dy_err": 0.4}}
    rows = [GOOD | {"exposure": n, "element": "grism", "line_dy_err": np.nan, "line_shift": 0.0} | c for n, c in case.items()]
    (tmp_path / "exposures/blurred.json").write_text(json.dumps({"stars": _blurred(1.6)}))
    _registration(cfg.registration("moved"), 2.0)
    for _ in range(2):   # a second run on the same measurements changes nothing
        t = Table(rows=rows)
        again = ex.decide(cfg, t)
        assert t["verdict"].tolist() == ["use", "reject", "repair", "repair", "reject"] and again == ["moved"]
        assert FieldRegistration.read(cfg.registration("moved")).shift == pytest.approx([1.5, 1.2])
        got = register.repairs(cfg)
        assert set(got) == {"blurred", "moved"} and abs(got["blurred"]["profile"] - 1) < 0.02 and got["moved"] == {"shift": -0.8}
        assert set(yaml.safe_load((tmp_path / "exposures/exclude.yaml").read_text())["exposures"]) == {"bad", "unsure"}
    (tmp_path / "repairs.yaml").unlink()                 # a run that stopped after the move and before the note
    ex.decide(cfg, Table(rows=rows))
    assert register.repairs(cfg)["moved"] == {"shift": -0.8} and FieldRegistration.read(cfg.registration("moved")).shift[1] == pytest.approx(1.2)
    ex.decide(cfg, Table(rows=[q | ({"star_found": 1.0} if q["exposure"] == "blurred" else {}) for q in rows]))
    assert set(register.repairs(cfg)) == {"moved"}        # the profile of the day was made again and fits: no own one any more
    assert register.mark(cfg, "moved") == "shift -0.8" and register.mark(cfg, "good") == ""


def test_a_profile_that_does_not_find_the_light_is_no_repair(tmp_path) -> None:  # noqa: ANN001
    import json

    from astropy.table import Table

    from romanspec import register
    cfg = _cfg(tmp_path)
    stars = [{"sca": 7, "fit": [[3.0 if i % 2 else 0.5, 0.9, 0.1, 5.0, 0.0]] * 4} for i in range(40)]   # no common shape
    (tmp_path / "exposures/mixed.json").write_text(json.dumps({"stars": stars}))
    t = Table(rows=[GOOD | {"exposure": "mixed", "element": "grism", "star_found": 0.6, "line_shift": 0.0, "line_dy_err": np.nan}])
    ex.decide(cfg, t)
    assert t["verdict"][0] == "reject" and "own profile" in t["why"][0] and not register.repairs(cfg)


def test_a_repair_outlives_a_new_registration(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    from types import SimpleNamespace

    from astropy.table import Table
    from roman_wfi_grizli import field

    from romanspec import register
    cfg = SimpleNamespace(work=tmp_path, gaia=tmp_path, absflux={}, registration=lambda n: tmp_path / f"{n}.ecsv")
    Table({"a": [1]}).write(tmp_path / "gaia_dr3.fits")
    (tmp_path / "repairs.yaml").write_text("moved: {shift: -0.8}\n")
    _registration(tmp_path / "fit.ecsv", 2.0)
    monkeypatch.setattr(field, "register_field", lambda *_, **__: field.FieldRegistration.read(tmp_path / "fit.ecsv"))
    f = register.register(cfg, Table({"exposure": ["moved"], "element": ["grism"], "path": ["x"]}), "moved")
    assert field.FieldRegistration.read(f).shift[1] == pytest.approx(1.2) and register.line_shift(f) == pytest.approx(-0.8)


def test_only_exposures_in_a_field_are_judged() -> None:
    area = {"pfac": [264.067, 73.133, 3600]}
    assert ex._inside(area, 264.3, 73.1) and not ex._inside(area, 80.385, -69.552)   # program 1028 pointed at the LMC on 2026-10-04


@pytest.fixture
def drifting(tmp_path, monkeypatch, request):  # noqa: ANN001, ANN201
    """A prism image of 20 stars and 60 faint sources during a drift: star traces are flagged as jumps, with the larger errors of short ramps."""
    from contextlib import contextmanager
    from types import SimpleNamespace

    from romanspec import detector, kernels, profiles
    from romanspec.geometry import NPIX
    rng = np.random.default_rng(3)
    n, wave = 80, np.linspace(7500, 18500, 96)
    x0 = np.linspace(60, NPIX - 60, n) + rng.uniform(-0.5, 0.5, n)
    star = np.arange(n) % 4 == 0
    flux = np.where(star, rng.uniform(5, 60, n), 0.15)
    psf = profiles.gaussians(getattr(request, "param", profiles.DEFAULT))
    tables, kind = profiles.library(psf), np.zeros(n, np.int32)
    y = np.arange(50, 4031)
    light = np.zeros((NPIX, NPIX), np.float32)
    kernels.add(light, np.arange(n + 1) * len(y), np.tile(y, n).astype(np.int32), np.repeat(x0, len(y)), np.repeat(flux, len(y)), kind, np.full(n, 40), tables)
    a, b = 3e-4, 2e-3
    data = 0.5 + light + rng.normal(0, 1, light.shape).astype(np.float32) * np.sqrt(a + b * (0.5 + light))
    ray = (rng.random(light.shape) < 0.003) & (light < 0.01)
    jump = ray | (light > 0.3)
    data[ray] += 2.0
    err = np.sqrt(np.maximum(a + b * data, 1e-5) * np.where(jump, 3.0, 1.0)).astype(np.float32)
    exposure = SimpleNamespace(science=data, error=err, dq=np.where(jump, 4, 0).astype(np.uint32), obstime=SimpleNamespace(isot="2026-10-17T00:00:00"),
                               wcs=lambda *_, **__: (0.0, 0.0))

    @contextmanager
    def opened(path, lazy=False):  # noqa: ANN001, ANN202
        yield exposure
    geometry = SimpleNamespace(element="prism", exposure_sca=7, sample=lambda ra, dec: (wave, np.repeat(x0[:, None], 96, 1), np.repeat(np.linspace(50, 4030, 96)[None], n, 0)))
    source = {"id": np.arange(n), "ra": np.zeros(n), "dec": np.zeros(n), "mag": np.where(star, 16.0, 23.0), "star": star, "sat": np.zeros(n, bool), "r50": np.full(n, 0.1), "flux": flux}
    for name, new in (("open_exposure", opened), ("Geometry", lambda *_: geometry), ("Response", lambda *_: None), ("_exptime", lambda _: 100.0),
                      ("_template", lambda src, rows, _: np.repeat(src["flux"], np.diff(rows.start)).astype(float))):
        monkeypatch.setattr(detector, name, new)
    for name, new in (("field_at", lambda *_: "x"), ("load", lambda *_: source), ("fingerprint", lambda *_: "0")):
        monkeypatch.setattr(detector.sources, name, new)
    monkeypatch.setattr(detector.flatfix, "pattern", lambda *_: 0.0)
    (tmp_path / "reg").write_text("")
    (tmp_path / "exposures").mkdir()
    cfg = SimpleNamespace(work=tmp_path, registration=lambda _: tmp_path / "reg", product=lambda s: tmp_path / s, calib=tmp_path, psf=lambda _: tmp_path / "none.npz")
    return SimpleNamespace(cfg=cfg, flux=flux, star=star, ray=ray, jump=jump, light=light, psf=psf)


def test_a_drifting_star_keeps_its_light_and_the_faint_sources_theirs(drifting) -> None:  # noqa: ANN001
    from romanspec import detector, kernels
    out = detector.reduce(drifting.cfg, "r0100001001001001001_0001_wfi07_prism_cal.asdf", iterations=3)
    res, err, z = np.load(out / "residual.npy").astype(np.float32), np.load(out / "error.npy").astype(np.float32), np.load(out / "rows.npz")
    kept = np.isfinite(res)
    assert not kept[drifting.ray].any()                              # cosmic rays on the sky stay out
    assert kept[drifting.jump & ~drifting.ray].mean() > 0.99         # the traces of the stars do not
    rate, weight = kernels.horne(np.where(kept, res, 0), np.where(kept, 1 / err**2, 0).astype(np.float32), z["start"], z["y"], z["x"].astype(float), z["own"],
                                 np.zeros(len(drifting.flux), np.int64), z["half"], z["tables"])
    ratio = np.array([np.average(rate[a:b], weights=weight[a:b]) for a, b in zip(z["start"], z["start"][1:], strict=False)]) / drifting.flux
    print("stars", np.median(ratio[drifting.star]), "faint", ratio[~drifting.star].mean(), "+-", ratio[~drifting.star].std() / 60**0.5)
    assert abs(np.median(ratio[drifting.star]) - 1) < 0.02
    assert abs(ratio[~drifting.star].mean() - 1) < 0.01


@pytest.mark.parametrize("drifting", [((0.80, 1.5), (0.15, 3.0), (0.05, 7.0))], indirect=True)
def test_an_exposure_with_its_own_profile_is_reduced_again_with_it(drifting) -> None:  # noqa: ANN001
    import json

    from romanspec import detector, register
    cfg, name = drifting.cfg, "r0100001001001001001_0001"
    found = []
    for repaired in (False, True):
        if repaired:
            np.savez(register.profile_file(cfg, name), psf=drifting.psf)
            (cfg.work / "repairs.yaml").write_text(f"{name}: {{profile: 1.0}}\n")
            assert not detector.current(cfg, f"{name}_wfi07_prism")            # made before the repair
        out = detector.reduce(cfg, f"{name}_wfi07_prism_cal.asdf", iterations=3)
        assert detector.current(cfg, f"{name}_wfi07_prism")
        z = np.load(out / "rows.npz")
        found.append(np.median([np.median(z["own"][a:b]) for a, b in zip(z["start"], z["start"][1:], strict=False)] / drifting.flux))
    print("light found: common profile", found[0], "own profile", found[1])
    assert found[0] < 0.9 and abs(found[1] - 1) < 0.02 and json.loads((out / "meta.json").read_text())["repair"] == "profile 1.0"


def test_a_flag_on_nearly_all_pixels_does_not_count() -> None:
    from romanspec import detector

    some, all_ = np.zeros((2, 100, 100), np.uint32)
    some[:20], all_[1:] = detector.JUMP, detector.JUMP
    assert detector.jumps(some).mean() == 0.2 and not detector.jumps(all_).any()


def test_the_alignment_finds_traces_that_are_four_pixels_off() -> None:
    """The first exposures after a move lay up to 3.9 px off, beyond the search of 2 px (EDF-S, 2026-09-29)."""
    from types import SimpleNamespace

    from romanspec import detector, kernels, profiles

    tables = profiles.library(profiles.gaussians())
    rng, n, length = np.random.default_rng(5), 40, 400
    start, y = np.arange(n + 1) * length, np.tile(np.arange(300, 300 + length), n)
    x = np.repeat(rng.uniform(200, 3800, n), length).astype(float)
    own, kind, half = np.full(n * length, 5.0), np.zeros(n, np.int32), np.full(n, 10, np.int64)
    image = np.zeros((4088, 4088), np.float32)
    kernels.add(image, start, y.astype(np.int32), x + 3.9, own, kind, half, tables)
    kernels.add(image, start, y.astype(np.int32), x, -own, kind, half, tables)   # the residual: the model at the expected place is subtracted
    rows = SimpleNamespace(slice=lambda i: slice(start[i], start[i + 1]), y=y.astype(np.int32), x=x, wave=np.tile(np.linspace(8000, 18000, length), n))
    coef, info = detector._align(image, np.ones_like(image), rows, own, kind, half, tables, np.full(n, 100.0))
    assert abs(coef[0] - 3.9) < 0.1 and info["align_n"] > 100
