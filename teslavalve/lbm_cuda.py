"""CUDA twin of the D2Q9 TRT kernel in lbm.py, for the Phase 3 sweep.

Same sparse layout (one row per fluid node, nbr table), same collision,
half-way bounce-back and regularised inlet/outlet as the CPU solver. Two
differences made for speed: populations are float32, and one kernel launch
runs many steps (collide, grid sync, stream, grid sync, boundaries, grid
sync) using cooperative groups, so the per-launch overhead that made the
first version as slow as the CPU is paid once per few thousand steps. If the
device cannot do cooperative launches the class falls back to one launch per
phase.

``python -m teslavalve.lbm_cuda`` runs a Poiseuille check against the
analytic drop, times the baseline valve lattices, and compares Di_valve for
the baseline at Re 200 against the CPU solver. Needs numba's CUDA target with
the CUDA 12 libraries (see docs/PHASE2_REPORT.md).
"""
from __future__ import annotations

import math
import sys
import time

import numpy as np
from numba import cuda

from .lbm import CX, CY, OPP, WT, Lattice, build_lattice, magic_for, parabolic_profile, tau_from

TPB = 128


@cuda.jit(device=True, inline=True)
def _feq_d(rho, ux, uy, out):
    usq = 1.5 * (ux * ux + uy * uy)
    out[0] = 4.0 / 9.0 * rho * (1.0 - usq)
    cu = 3.0 * ux
    out[1] = rho / 9.0 * (1.0 + cu + 0.5 * cu * cu - usq)
    out[3] = rho / 9.0 * (1.0 - cu + 0.5 * cu * cu - usq)
    cu = 3.0 * uy
    out[2] = rho / 9.0 * (1.0 + cu + 0.5 * cu * cu - usq)
    out[4] = rho / 9.0 * (1.0 - cu + 0.5 * cu * cu - usq)
    cu = 3.0 * (ux + uy)
    out[5] = rho / 36.0 * (1.0 + cu + 0.5 * cu * cu - usq)
    out[7] = rho / 36.0 * (1.0 - cu + 0.5 * cu * cu - usq)
    cu = 3.0 * (-ux + uy)
    out[6] = rho / 36.0 * (1.0 + cu + 0.5 * cu * cu - usq)
    out[8] = rho / 36.0 * (1.0 - cu + 0.5 * cu * cu - usq)


@cuda.jit(device=True, inline=True)
def _collide_node(f, n, omega_p, omega_m, cx, cy, opp):
    loc = cuda.local.array(9, dtype=np.float32)
    feq = cuda.local.array(9, dtype=np.float32)
    rho = np.float32(0.0)
    ux = np.float32(0.0)
    uy = np.float32(0.0)
    for k in range(9):
        v = f[n, k]
        loc[k] = v
        rho += v
        ux += v * cx[k]
        uy += v * cy[k]
    ux /= rho
    uy /= rho
    _feq_d(rho, ux, uy, feq)
    f[n, 0] = loc[0] - omega_p * (loc[0] - feq[0])
    for i in range(1, 9):
        j = opp[i]
        fp = 0.5 * (loc[i] + loc[j])
        fm = 0.5 * (loc[i] - loc[j])
        ep = 0.5 * (feq[i] + feq[j])
        em = 0.5 * (feq[i] - feq[j])
        f[n, i] = loc[i] - omega_p * (fp - ep) - omega_m * (fm - em)


@cuda.jit(device=True, inline=True)
def _stream_node(f, fn, nbr, n, opp):
    for i in range(9):
        m = nbr[n, opp[i]]
        if m >= 0:
            fn[n, i] = f[m, i]
        else:
            fn[n, i] = f[n, opp[i]]


@cuda.jit(device=True, inline=True)
def _boundary_node(fn, n, m, ux_t, uy_t, rho_fixed, cx, cy, wt):
    """Regularised inlet (rho_fixed < 0: velocity given) or outlet (density given)."""
    feq_m = cuda.local.array(9, dtype=np.float32)
    feq_n = cuda.local.array(9, dtype=np.float32)
    rho = np.float32(0.0)
    ux = np.float32(0.0)
    uy = np.float32(0.0)
    for i in range(9):
        v = fn[m, i]
        rho += v
        ux += v * cx[i]
        uy += v * cy[i]
    ux /= rho
    uy /= rho
    _feq_d(rho, ux, uy, feq_m)
    if rho_fixed < 0.0:
        _feq_d(rho, ux_t, uy_t, feq_n)
    else:
        _feq_d(rho_fixed, ux, uy, feq_n)
    pxx = np.float32(0.0)
    pyy = np.float32(0.0)
    pxy = np.float32(0.0)
    for i in range(9):
        d = fn[m, i] - feq_m[i]
        pxx += d * cx[i] * cx[i]
        pyy += d * cy[i] * cy[i]
        pxy += d * cx[i] * cy[i]
    for i in range(9):
        fn[n, i] = feq_n[i] + 4.5 * wt[i] * ((cx[i] * cx[i] - 1.0 / 3.0) * pxx
                                             + (cy[i] * cy[i] - 1.0 / 3.0) * pyy + 2.0 * cx[i] * cy[i] * pxy)


@cuda.jit
def _k_collide(f, nf, omega_p, omega_m, cx, cy, opp):
    n = cuda.grid(1)
    if n < nf:
        _collide_node(f, n, omega_p, omega_m, cx, cy, opp)


@cuda.jit
def _k_stream(f, fn, nbr, nf, opp):
    n = cuda.grid(1)
    if n < nf:
        _stream_node(f, fn, nbr, n, opp)


@cuda.jit
def _k_boundary(fn, in_nodes, in_nbrs, in_ux, in_uy, ramp, out_nodes, out_nbrs, cx, cy, wt):
    k = cuda.grid(1)
    if k < in_nodes.shape[0]:
        _boundary_node(fn, in_nodes[k], in_nbrs[k], ramp * in_ux[k], ramp * in_uy[k], np.float32(-1.0), cx, cy, wt)
    k2 = k - in_nodes.shape[0]
    if 0 <= k2 < out_nodes.shape[0]:
        _boundary_node(fn, out_nodes[k2], out_nbrs[k2], np.float32(0.0), np.float32(0.0), np.float32(1.0), cx, cy, wt)


@cuda.jit
def _k_run(fa, fb, nbr, nf, omega_p, omega_m, in_nodes, in_nbrs, in_ux, in_uy, out_nodes, out_nbrs,
           t0, ramp_steps, nsteps, cx, cy, opp, wt):
    """nsteps (even) steps in one cooperative launch; the state ends up back in fa."""
    g = cuda.cg.this_grid()
    tid = cuda.grid(1)
    stride = cuda.gridsize(1)
    n_in = in_nodes.shape[0]
    n_out = out_nodes.shape[0]
    for s in range(nsteps):
        if s % 2 == 0:
            src = fa
            dst = fb
        else:
            src = fb
            dst = fa
        for n in range(tid, nf, stride):
            _collide_node(src, n, omega_p, omega_m, cx, cy, opp)
        g.sync()
        for n in range(tid, nf, stride):
            _stream_node(src, dst, nbr, n, opp)
        g.sync()
        t = t0 + s + 1
        ramp = np.float32(1.0) if t >= ramp_steps else np.float32(t / ramp_steps)
        for k in range(tid, n_in, stride):
            _boundary_node(dst, in_nodes[k], in_nbrs[k], ramp * in_ux[k], ramp * in_uy[k], np.float32(-1.0), cx, cy, wt)
        for k in range(tid, n_out, stride):
            _boundary_node(dst, out_nodes[k], out_nbrs[k], np.float32(0.0), np.float32(0.0), np.float32(1.0), cx, cy, wt)
        g.sync()


class CudaFlow:
    """One lattice on the device, stepped in float32."""

    def __init__(self, lat: Lattice, inlet_x: int, outlet_x: int, u_mean: float, tau: float,
                 magic=None, cooperative: bool = True):
        nf = lat.nf
        sign = 1.0 if outlet_x > inlet_x else -1.0
        inward = 1 if sign > 0 else 3
        in_nodes = lat.column_nodes(inlet_x)
        out_nodes = lat.column_nodes(outlet_x)
        f32 = np.float32
        self.in_nodes = cuda.to_device(in_nodes.astype(np.int32))
        self.out_nodes = cuda.to_device(out_nodes.astype(np.int32))
        self.in_nbrs = cuda.to_device(lat.nbr[in_nodes, inward].astype(np.int32))
        self.out_nbrs = cuda.to_device(lat.nbr[out_nodes, OPP[inward]].astype(np.int32))
        in_ux = sign * parabolic_profile(lat.ys[in_nodes], u_mean)
        self.in_ux = cuda.to_device(in_ux.astype(f32))
        self.in_uy = cuda.to_device(np.zeros_like(in_ux, dtype=f32))
        magic = magic_for(tau) if magic is None else magic
        self.omega_p = f32(1.0 / tau)
        self.omega_m = f32(1.0 / (0.5 + magic / (tau - 0.5)))
        f0 = np.empty((nf, 9), dtype=f32)
        f0[:] = WT
        self.fa = cuda.to_device(f0)
        self.fb = cuda.to_device(f0)
        self.nbr = cuda.to_device(lat.nbr.astype(np.int32))
        self.cx = cuda.to_device(CX.astype(f32))
        self.cy = cuda.to_device(CY.astype(f32))
        self.opp = cuda.to_device(OPP.astype(np.int32))
        self.wt = cuda.to_device(WT.astype(f32))
        self.nf = nf
        self.t = 0
        self.blocks = (nf + TPB - 1) // TPB
        self.bblocks = (len(in_nodes) + len(out_nodes) + TPB - 1) // TPB
        self.cooperative = cooperative
        self.coop_blocks = None
        if cooperative:
            try:
                spec = _k_run.specialize(self.fa, self.fb, self.nbr, np.int64(nf), self.omega_p, self.omega_m,
                                         self.in_nodes, self.in_nbrs, self.in_ux, self.in_uy, self.out_nodes,
                                         self.out_nbrs, np.int64(0), np.int64(1), np.int64(2),
                                         self.cx, self.cy, self.opp, self.wt)
                kern = next(iter(spec.overloads.values()))
                self.coop_blocks = max(1, kern.max_cooperative_grid_blocks(TPB))
                self._run = spec
            except Exception as e:  # pragma: no cover - depends on the device
                print("cooperative launch unavailable, falling back to per-phase launches:", e)
                self.cooperative = False

    def steps(self, n: int, ramp_steps: int = 10_000, per_launch: int = 2000):
        """Advance n steps (rounded up to even)."""
        n += n % 2
        if self.cooperative:
            done = 0
            while done < n:
                k = min(per_launch, n - done)
                k += k % 2
                self._run[self.coop_blocks, TPB](self.fa, self.fb, self.nbr, np.int64(self.nf), self.omega_p,
                                                 self.omega_m, self.in_nodes, self.in_nbrs, self.in_ux, self.in_uy,
                                                 self.out_nodes, self.out_nbrs, np.int64(self.t), np.int64(ramp_steps),
                                                 np.int64(k), self.cx, self.cy, self.opp, self.wt)
                self.t += k
                done += k
            return
        for _ in range(n):
            _k_collide[self.blocks, TPB](self.fa, self.nf, self.omega_p, self.omega_m, self.cx, self.cy, self.opp)
            _k_stream[self.blocks, TPB](self.fa, self.fb, self.nbr, self.nf, self.opp)
            self.t += 1
            ramp = np.float32(1.0 if self.t >= ramp_steps else self.t / ramp_steps)
            _k_boundary[self.bblocks, TPB](self.fb, self.in_nodes, self.in_nbrs, self.in_ux, self.in_uy, ramp,
                                           self.out_nodes, self.out_nbrs, self.cx, self.cy, self.wt)
            self.fa, self.fb = self.fb, self.fa

    def macros(self):
        f = self.fa.copy_to_host().astype(np.float64)
        rho = f.sum(axis=1)
        ux = (f * CX).sum(axis=1) / rho
        uy = (f * CY).sum(axis=1) / rho
        return rho, ux, uy


def run_flow_cuda(lat: Lattice, inlet_x: int, outlet_x: int, plane_in_x: int, plane_out_x: int, u_mean: float,
                  tau: float, max_steps: int = 400_000, check_every: int = 2000, window: int = 10, tol: float = 2e-4,
                  ramp_steps: int = 10_000, log=None, magic=None, avg_steps: int = 0, bc_mode=None):
    """Same contract as lbm.run_flow (block-mean convergence, or time-averaging
    over the last ``avg_steps`` when that is set), on the GPU. Returns a dict
    with FlowResult's fields. The kernel implements the regularised inlet and
    outlet only, so ``bc_mode`` is accepted for signature parity and ignored.
    """
    from .lbm import window_stats
    cf = CudaFlow(lat, inlet_x, outlet_x, u_mean, tau, magic=magic)
    p_in = lat.column_nodes(plane_in_x)
    p_out = lat.column_nodes(plane_out_x)
    sign = 1.0 if outlet_x > inlet_x else -1.0
    hist = []
    converged = False
    t0 = time.perf_counter()
    steps = 0
    while steps < max_steps:
        cf.steps(check_every, ramp_steps=ramp_steps, per_launch=check_every)
        steps += check_every
        rho, ux, uy = cf.macros()
        dp = (rho[p_in].mean() - rho[p_out].mean()) / 3.0
        hist.append(dp)
        if not np.isfinite(dp) or np.abs(ux).max() > 0.5:
            raise FloatingPointError(f"solver diverged at step {steps}")
        if len(hist) % window == 0 and len(hist) >= 2 * window:
            cur = float(np.mean(hist[-window:]))
            prev = float(np.mean(hist[-2 * window:-window]))
            if log:
                log(f"  step {steps}: dp {cur:.4e} (spread in block {(max(hist[-window:]) - min(hist[-window:])) / abs(cur):.1e})")
            if avg_steps == 0 and steps > ramp_steps + window * check_every and abs(cur - prev) / abs(cur) < tol:
                converged = True
                break
    dp, amplitude, scatter = window_stats(hist, window if avg_steps == 0 else max(4, avg_steps // check_every))
    q_in = float((rho[p_in] * ux[p_in]).sum() * sign)
    q_out = float((rho[p_out] * ux[p_out]).sum() * sign)
    return dict(converged=converged, steps=steps, seconds=time.perf_counter() - t0, dp=dp,
                dp_history=[float(h) for h in hist], unsteady_amplitude=float(amplitude),
                block_scatter=float(scatter), q_in=q_in, q_out=q_out,
                u_max=float(np.hypot(ux, uy).max()), rho=rho, ux=ux, uy=uy)


def smoke() -> int:
    from .diodicity import poiseuille_dp, simulation_lattice, choose_speed
    from .geometry import ValveParams, build
    dev = cuda.get_current_device()
    print("device:", dev.name.decode(), "cooperative launch:", bool(getattr(dev, "COOPERATIVE_LAUNCH", 1)))
    ok = True
    # 1. Poiseuille, W = 20, tau 0.6
    W, L = 20, 240
    mask = np.zeros((L, W + 2), dtype=bool)
    mask[:, 1:W + 1] = True
    lat = build_lattice(mask)
    U, tau = 0.005, 0.6
    cf = CudaFlow(lat, 0, L - 1, U, tau)
    print("mode:", "cooperative, %d blocks" % cf.coop_blocks if cf.cooperative else "per-phase launches")
    cf.steps(2)
    cuda.synchronize()
    t0 = time.perf_counter()
    cf.steps(60_000, ramp_steps=2000)
    cuda.synchronize()
    dt = time.perf_counter() - t0
    rho, ux, uy = cf.macros()
    pin, pout = lat.column_nodes(2 * W), lat.column_nodes(L - 1 - 2 * W)
    dp = (rho[pin].mean() - rho[pout].mean()) / 3.0
    exp = poiseuille_dp(U, (tau - 0.5) / 3.0, L - 1 - 4 * W, W)
    col = lat.column_nodes(L // 2)
    print(f"Poiseuille W=20: dp/expected {dp / exp:.4f}, mean u/U {ux[col].mean() / U:.4f}, "
          f"peak/mean {ux[col].max() / ux[col].mean():.4f}, {dt / 60000 * 1e6:.0f} us/step on {lat.nf} nodes")
    ok &= abs(dp / exp - 1) < 0.02
    # 2. step time on the valve lattices
    geo = build(ValveParams())
    for w in (20, 30, 40):
        vlat, info = simulation_lattice(geo, w, 5.0)
        Uv = choose_speed(200, w, info["nx"])
        tv = tau_from(Uv, w, 200)
        vf = CudaFlow(vlat, info["inlet_x"], info["outlet_x"], Uv, tv)
        vf.steps(2)
        cuda.synchronize()
        t0 = time.perf_counter()
        vf.steps(4000)
        cuda.synchronize()
        dt = (time.perf_counter() - t0) / 4000
        rho, ux, uy = vf.macros()
        print(f"valve w={w}: {vlat.nf} nodes, {dt * 1e6:.0f} us/step = {vlat.nf / dt / 1e6:.0f} M node-updates/s, "
              f"finite {np.isfinite(rho).all()}, u_max {np.hypot(ux, uy).max():.4f}")
    # 3. Di_valve of the baseline at Re 200, w = 20, against the CPU numbers (runs/p3_base)
    vlat, info = simulation_lattice(geo, 20, 5.0)
    Uv = choose_speed(200, 20, info["nx"])
    tv = tau_from(Uv, 20, 200)
    t0 = time.perf_counter()
    fwd = run_flow_cuda(vlat, info["inlet_x"], info["outlet_x"], info["plane_in"], info["plane_out"], Uv, tv)
    rev = run_flow_cuda(vlat, info["outlet_x"], info["inlet_x"], info["plane_out"], info["plane_in"], Uv, tv)
    nu = (tv - 0.5) / 3.0
    straight = (info["valve_x"][0] - info["plane_in"]) + (info["plane_out"] - info["valve_x"][1])
    dps = poiseuille_dp(Uv, nu, straight, 20)
    di = rev["dp"] / fwd["dp"]
    div = (rev["dp"] - dps) / (fwd["dp"] - dps)
    print(f"baseline Re 200 w=20 on GPU: Di {di:.4f} Di_valve {div:.4f}, steps {fwd['steps']}/{rev['steps']}, "
          f"converged {fwd['converged']}/{rev['converged']}, {time.perf_counter() - t0:.0f} s for both directions")
    print("SMOKE", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(smoke())
