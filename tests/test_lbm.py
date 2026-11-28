import numpy as np
import pytest

from teslavalve.lbm import build_lattice, run_flow, tau_from
from teslavalve.diodicity import poiseuille_dp


def straight(W, L):
    mask = np.zeros((L, W + 2), dtype=bool)
    mask[:, 1:W + 1] = True
    return mask


@pytest.mark.parametrize("W", [10, 20])
def test_poiseuille_pressure_drop(W):
    L = 12 * W
    lat = build_lattice(straight(W, L))
    U, tau = 0.005, 0.6          # slow and thin: density variation well under 1%
    nu = (tau - 0.5) / 3.0
    p_in, p_out = 2 * W, L - 1 - 2 * W
    r = run_flow(lat, 0, L - 1, p_in, p_out, U, tau, max_steps=300_000, tol=1e-5)
    assert r.converged
    expected = poiseuille_dp(U, nu, p_out - p_in, W)
    assert abs(r.dp - expected) / expected < 0.01
    assert abs(r.q_out / r.q_in - 1) < 1e-3
    # profile at mid-length is parabolic with the right mean
    col = lat.column_nodes(L // 2)
    ux = r.ux[col]
    assert abs(ux.mean() - U) / U < 0.01
    assert ux.max() / ux.mean() == pytest.approx(1.5, rel=0.02)


def test_symmetric_obstacle_has_unit_diodicity():
    W, L = 20, 300
    mask = straight(W, L)
    X, Y = np.meshgrid(np.arange(L), np.arange(W + 2), indexing="ij")
    mask &= ~((X - L / 2) ** 2 + (Y - (W + 2) / 2) ** 2 < 6 ** 2)
    lat = build_lattice(mask)
    U = 0.03
    tau = tau_from(U, W, 60)
    pin, pout = 2 * W, L - 1 - 2 * W
    f = run_flow(lat, 0, L - 1, pin, pout, U, tau, max_steps=300_000, tol=1e-5)
    r = run_flow(lat, L - 1, 0, pout, pin, U, tau, max_steps=300_000, tol=1e-5)
    assert f.converged and r.converged
    assert r.dp / f.dp == pytest.approx(1.0, abs=2e-3)


def test_baseline_lattice_builds():
    from teslavalve.geometry import ValveParams, build
    from teslavalve.diodicity import simulation_lattice
    geo = build(ValveParams())
    lat, info = simulation_lattice(geo, w_lat=10, ext_w=4.0)
    assert info["fluid_cells"] > 0
    assert lat.mask[info["inlet_x"]].sum() == 10 and lat.mask[info["outlet_x"]].sum() == 10
    assert info["valve_x"][0] > info["plane_in"] and info["valve_x"][1] < info["plane_out"]


def test_low_tau_is_stable_and_accurate():
    # tau 0.508 with a peak speed near 0.06 diverged with the fixed magic parameter 3/16
    # (odd relaxation time 25); the cap on tau_minus keeps it stable and within 2%.
    W, L = 20, 240
    lat = build_lattice(straight(W, L))
    U, tau = 0.0385, 0.5077
    nu = (tau - 0.5) / 3.0
    p_in, p_out = 2 * W, L - 1 - 2 * W
    r = run_flow(lat, 0, L - 1, p_in, p_out, U, tau, max_steps=300_000, tol=1e-5)
    assert r.converged
    expected = poiseuille_dp(U, nu, p_out - p_in, W)
    assert abs(r.dp - expected) / expected < 0.02


def test_time_average_mode_matches_steady_poiseuille():
    """avg_steps > 0: no convergence test, the run goes to max_steps and dp is the
    window mean; on a steady Poiseuille flow it must equal the converged value."""
    import numpy as np
    from teslavalve.lbm import build_lattice, run_flow
    W, L = 10, 120
    mask = np.zeros((L, W + 2), dtype=bool)
    mask[:, 1:W + 1] = True
    lat = build_lattice(mask)
    U, tau = 0.01, 0.8
    a = run_flow(lat, 0, L - 1, 2 * W, L - 1 - 2 * W, U, tau, max_steps=80_000, tol=1e-5, ramp_steps=1000)
    b = run_flow(lat, 0, L - 1, 2 * W, L - 1 - 2 * W, U, tau, max_steps=30_000, ramp_steps=1000, avg_steps=10_000)
    assert a.converged and not b.converged and b.steps == 30_000
    assert b.dp == pytest.approx(a.dp, rel=1e-3)
    assert b.block_scatter < 1e-3 and b.unsteady_amplitude < 1e-3
