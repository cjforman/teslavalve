import numpy as np
import pytest

from sweep.space import NAMES, baseline_design, design_to_params, latin_hypercube, unit_to_design
from sweep.objective import evaluate
from teslavalve.geometry import GeometryError, build


def test_baseline_round_trip():
    p = design_to_params(baseline_design())
    assert p.n_stages == 4 and p.channel_w_mm == 3.0 and p.loop_angle_deg == 45.0
    assert p.arc_radius_mm == pytest.approx(4.5) and p.stage_pitch_mm == pytest.approx(24.0)
    assert p.throat_w_mm == 0.0 and p.offset_mm == 0.0 and p.alternate


def test_unit_cube_corners_map_inside_bounds():
    for u in (np.zeros(len(NAMES)), np.ones(len(NAMES)), np.full(len(NAMES), 0.5)):
        d = unit_to_design(u)
        assert 2.0 <= d["channel_w_mm"] <= 4.0 and 30.0 <= d["loop_angle_deg"] <= 60.0
        assert isinstance(d["alternate"], bool)


def test_most_samples_are_printable():
    ok = 0
    n = 40
    for u in latin_hypercube(n, seed=3):
        try:
            geo = build(design_to_params(unit_to_design(u)))
            W, H, _ = geo.size_mm
            assert W <= 150.0 + 1e-6
            ok += 1
        except GeometryError:
            pass
    assert ok >= 0.8 * n


def test_throat_respects_print_minimum():
    d = baseline_design()
    d["channel_w_mm"], d["throat_ratio"] = 2.4, 0.5      # 1.2 mm asked, 2.0 mm is the floor
    assert design_to_params(d).throat_w_mm == 2.0
    d["channel_w_mm"] = 2.0                              # floor equals the width: no throat
    assert design_to_params(d).throat_w_mm == 0.0


def test_evaluate_rejects_cleanly():
    d = baseline_design()
    d.update(channel_w_mm=4.0, loop_angle_deg=60.0, arc_ratio=1.0, throat_ratio=0.5)  # steep, tight loop: no room for a throat
    r = evaluate(d, w_lat=10)
    assert r["status"] == "rejected" and "throat" in r["reason"]


def test_evaluate_runs_tiny_case():
    d = baseline_design()
    d["n_frac"] = 0.0
    r = evaluate(d, w_lat=8, res=(50.0,), max_steps=30000, tol=1.0)
    assert r["status"] == "ok" and np.isfinite(r["Di"]) and r["results"][0]["Re"] == 50.0


def test_evaluate_time_averaged_scores_first_re():
    d = baseline_design()
    d["n_frac"] = 0.0
    r = evaluate(d, w_lat=8, res=(50.0, 25.0), max_steps=8000, avg_steps=4000)
    assert r["status"] == "ok" and r["time_averaged"] and r["score_re"] == 50.0
    assert np.isfinite(r["score"]) and np.isfinite(r["noise"])
    assert all(x["forward"]["steps"] == 8000 for x in r["results"])
