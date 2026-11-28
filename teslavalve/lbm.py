"""D2Q9 lattice Boltzmann solver, two-relaxation-time collision, sparse fluid-node storage.

Walls are half-way bounce-back on any solid cell of the mask. The inlet is a
velocity profile and the outlet a fixed density, both imposed with Guo's
non-equilibrium extrapolation from the neighbouring fluid node. Everything is
in lattice units: cell = 1, step = 1, reference density 1, c_s^2 = 1/3, so
pressure p = rho / 3.

The stream-collide loop is numba-compiled and parallel over fluid nodes.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from numba import njit, prange

# Lattice directions: 0 rest; 1 east, 2 north, 3 west, 4 south; 5 NE, 6 NW, 7 SW, 8 SE.
CX = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], dtype=np.int64)
CY = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], dtype=np.int64)
WT = np.array([4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36])
OPP = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6], dtype=np.int64)
MAGIC = 3.0 / 16.0  # TRT magic parameter: wall position independent of viscosity


@njit(cache=True, inline="always")
def _feq(rho, ux, uy, out):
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


@njit(cache=True, inline="always")
def _macro(f, n):
    rho = 0.0
    ux = 0.0
    uy = 0.0
    for i in range(9):
        v = f[n, i]
        rho += v
        ux += v * CX[i]
        uy += v * CY[i]
    return rho, ux / rho, uy / rho


@njit(parallel=True, cache=True)
def _collide(f, nf, omega_p, omega_m):
    for n in prange(nf):
        rho, ux, uy = _macro(f, n)
        feq = np.empty(9)
        _feq(rho, ux, uy, feq)
        f[n, 0] -= omega_p * (f[n, 0] - feq[0])
        for i in (1, 2, 5, 6):          # each opposite pair once: (1,3) (2,4) (5,7) (6,8)
            j = OPP[i]
            fp = 0.5 * (f[n, i] + f[n, j])
            fm = 0.5 * (f[n, i] - f[n, j])
            ep = 0.5 * (feq[i] + feq[j])
            em = 0.5 * (feq[i] - feq[j])
            dp = omega_p * (fp - ep)
            dm = omega_m * (fm - em)
            f[n, i] -= dp + dm
            f[n, j] -= dp - dm


@njit(parallel=True, cache=True)
def _stream(f, fn, nbr, nf):
    for n in prange(nf):
        for i in range(9):
            m = nbr[n, OPP[i]]
            if m >= 0:
                fn[n, i] = f[m, i]
            else:
                fn[n, i] = f[n, OPP[i]]  # half-way bounce-back off the solid neighbour


BC_GUO, BC_REGULARISED, BC_EQUILIBRIUM = 0, 1, 2


@njit(cache=True, inline="always")
def _neq_part(fn, m, feq_m, mode, out):
    """Non-equilibrium part to add at a boundary node, taken from its fluid neighbour m.

    mode 0 (Guo): copy f - feq of the neighbour.
    mode 1 (regularised): keep only the stress part of it, the ghost modes are
      dropped, which is what keeps this stable as tau -> 0.5.
    mode 2 (equilibrium): nothing.
    """
    if mode == 0:
        for i in range(9):
            out[i] = fn[m, i] - feq_m[i]
    elif mode == 1:
        pxx = 0.0
        pyy = 0.0
        pxy = 0.0
        for i in range(9):
            d = fn[m, i] - feq_m[i]
            pxx += d * CX[i] * CX[i]
            pyy += d * CY[i] * CY[i]
            pxy += d * CX[i] * CY[i]
        for i in range(9):
            out[i] = 4.5 * WT[i] * ((CX[i] * CX[i] - 1.0 / 3.0) * pxx
                                    + (CY[i] * CY[i] - 1.0 / 3.0) * pyy + 2.0 * CX[i] * CY[i] * pxy)
    else:
        for i in range(9):
            out[i] = 0.0


@njit(cache=True)
def _inlet(fn, nodes, nbrs, ux_t, uy_t, ramp, mode):
    feq_m = np.empty(9)
    feq_n = np.empty(9)
    neq = np.empty(9)
    for k in range(nodes.shape[0]):
        n = nodes[k]
        m = nbrs[k]
        rho, ux, uy = _macro(fn, m)
        _feq(rho, ux, uy, feq_m)
        _feq(rho, ramp * ux_t[k], ramp * uy_t[k], feq_n)
        _neq_part(fn, m, feq_m, mode, neq)
        for i in range(9):
            fn[n, i] = feq_n[i] + neq[i]


@njit(cache=True)
def _outlet(fn, nodes, nbrs, rho_t, mode):
    feq_m = np.empty(9)
    feq_n = np.empty(9)
    neq = np.empty(9)
    for k in range(nodes.shape[0]):
        n = nodes[k]
        m = nbrs[k]
        rho, ux, uy = _macro(fn, m)
        _feq(rho, ux, uy, feq_m)
        _feq(rho_t, ux, uy, feq_n)
        _neq_part(fn, m, feq_m, mode, neq)
        for i in range(9):
            fn[n, i] = feq_n[i] + neq[i]


@njit(cache=True)
def _steps(f, fn, nbr, nf, omega_p, omega_m, in_nodes, in_nbrs, in_ux, in_uy,
           out_nodes, out_nbrs, nsteps, t0, ramp_steps, bc_mode):
    """nsteps (even) stream-collide steps; the state ends up back in f."""
    for s in range(nsteps):
        _collide(f, nf, omega_p, omega_m)
        _stream(f, fn, nbr, nf)
        t = t0 + s + 1
        ramp = 1.0 if t >= ramp_steps else t / ramp_steps
        _inlet(fn, in_nodes, in_nbrs, in_ux, in_uy, ramp, bc_mode)
        _outlet(fn, out_nodes, out_nbrs, 1.0, bc_mode)
        tmp = f
        f = fn
        fn = tmp


@njit(parallel=True, cache=True)
def _macros(f, nf, rho, ux, uy):
    for n in prange(nf):
        r, x, y = _macro(f, n)
        rho[n] = r
        ux[n] = x
        uy[n] = y


# ---- lattice -----------------------------------------------------------------------

@dataclass
class Lattice:
    mask: np.ndarray            # (nx, ny) bool, True = fluid
    index: np.ndarray           # (nx, ny) int, node number or -1
    xs: np.ndarray              # (nf,) cell x of each node
    ys: np.ndarray
    nbr: np.ndarray             # (nf, 9) neighbour node or -1 (solid / outside)

    @property
    def nf(self) -> int:
        return len(self.xs)

    def column_nodes(self, x: int) -> np.ndarray:
        return np.nonzero(self.xs == x)[0]

    def field(self, values: np.ndarray, fill=np.nan) -> np.ndarray:
        out = np.full(self.mask.shape, fill, dtype=float)
        out[self.xs, self.ys] = values
        return out


def build_lattice(mask: np.ndarray) -> Lattice:
    mask = np.ascontiguousarray(mask, dtype=bool)
    nx, ny = mask.shape
    index = -np.ones((nx, ny), dtype=np.int64)
    xs, ys = np.nonzero(mask)
    index[xs, ys] = np.arange(len(xs))
    nbr = -np.ones((len(xs), 9), dtype=np.int64)
    for i in range(9):
        x2, y2 = xs + CX[i], ys + CY[i]
        ok = (x2 >= 0) & (x2 < nx) & (y2 >= 0) & (y2 < ny)
        nbr[ok, i] = index[x2[ok], y2[ok]]
    return Lattice(mask, index, xs.astype(np.int64), ys.astype(np.int64), nbr)


def parabolic_profile(ys: np.ndarray, u_mean: float) -> np.ndarray:
    """Poiseuille profile over a contiguous run of fluid cells whose walls sit half a cell outside."""
    y0 = ys.min()
    n = ys.max() - y0 + 1
    s = (ys - y0 + 0.5) / n
    return 6.0 * u_mean * s * (1.0 - s)


# ---- solver ------------------------------------------------------------------------

@dataclass
class FlowResult:
    converged: bool
    steps: int
    seconds: float
    dp: float                   # pressure drop inlet plane -> outlet plane, lattice units
    dp_history: list
    q_in: float                 # flow rate through the inlet measurement plane (cells^2/step)
    q_out: float
    u_max: float
    rho: np.ndarray = field(repr=False)
    ux: np.ndarray = field(repr=False)
    uy: np.ndarray = field(repr=False)
    unsteady_amplitude: float = 0.0
    block_scatter: float = 0.0      # spread of the four quarter-window means / |dp|: the noise on dp

    def fields(self, lat: Lattice):
        return lat.field(self.rho), lat.field(self.ux), lat.field(self.uy)


def tau_from(U: float, W: float, Re: float) -> float:
    nu = U * W / Re
    return 3.0 * nu + 0.5


TAU_MINUS_MAX = 2.0


def magic_for(tau: float) -> float:
    """TRT magic parameter: 3/16 (wall exactly half-way) unless that would push the
    odd relaxation time tau_minus = 1/2 + Lambda/(tau - 1/2) above TAU_MINUS_MAX.

    Measured on a straight channel at tau 0.508, U 0.0385: tau_minus 1.8 is
    stable and within 0.3% of Poiseuille, 3.1 diverges late, 7 and up diverge
    at once. The cap only bites for tau below 0.625.
    """
    return min(MAGIC, (TAU_MINUS_MAX - 0.5) * (tau - 0.5))


def window_stats(hist, n: int):
    """Mean of the last ``n`` samples, their relative spread, and the relative
    spread of the four quarter means (the noise on the mean)."""
    block = np.asarray(hist[-n:], dtype=float)
    dp = float(block.mean())
    amplitude = float((block.max() - block.min()) / abs(dp)) if dp else float('inf')
    if len(block) >= 4:
        q = np.array([b.mean() for b in np.array_split(block, 4)])
        scatter = float((q.max() - q.min()) / abs(dp)) if dp else float('inf')
    else:
        scatter = amplitude
    return dp, amplitude, scatter


def run_flow(lat: Lattice, inlet_x: int, outlet_x: int, plane_in_x: int, plane_out_x: int,
             u_mean: float, tau: float, max_steps: int = 400_000, check_every: int = 200,
             window: int = 100, tol: float = 2e-4, ramp_steps: int = 10_000, log=None,
             bc_mode: int = BC_REGULARISED, magic: float | None = None, avg_steps: int = 0) -> FlowResult:
    """Drive flow from the inlet column to the outlet column; measure dp between two plane columns.

    dp is sampled every ``check_every`` steps. Convergence: the means of the
    last two blocks of ``window`` samples agree to within ``tol`` (relative).
    The reported dp is the last block mean, so a weakly damped acoustic
    standing wave between the inlet and the outlet (period = domain length /
    c_s, seen at low tau) averages out instead of blocking convergence; its
    size is reported as ``unsteady_amplitude`` (relative spread within the
    last block, under 1e-3 for a steady flow). A flow that never settles ends
    at ``max_steps`` with ``converged`` False and the same block statistics.
    ``bc_mode`` picks how the inlet and outlet nodes get their non-equilibrium
    part: BC_GUO (plain extrapolation, unstable for tau below about 0.52),
    BC_REGULARISED (default) or BC_EQUILIBRIUM.
    ``avg_steps`` > 0 switches to time-averaging for an unsteady flow: the
    convergence test is off, the run goes to ``max_steps``, and dp is the
    mean over the last ``avg_steps`` steps; ``block_scatter`` (spread of the
    four quarter-window means over |dp|) says how noisy that mean is.
    """
    nf = lat.nf
    sign = 1.0 if outlet_x > inlet_x else -1.0
    in_nodes = lat.column_nodes(inlet_x)
    out_nodes = lat.column_nodes(outlet_x)
    inward = 1 if sign > 0 else 3
    in_nbrs = lat.nbr[in_nodes, inward]
    out_nbrs = lat.nbr[out_nodes, OPP[inward]]
    if (in_nbrs < 0).any() or (out_nbrs < 0).any():
        raise ValueError("inlet/outlet columns need a fluid neighbour column")
    in_ux = sign * parabolic_profile(lat.ys[in_nodes], u_mean)
    in_uy = np.zeros_like(in_ux)
    omega_p = 1.0 / tau
    magic = magic_for(tau) if magic is None else magic
    tau_m = 0.5 + magic / (tau - 0.5)
    omega_m = 1.0 / tau_m

    f = np.empty((nf, 9))
    feq0 = np.empty(9)
    _feq(1.0, 0.0, 0.0, feq0)
    f[:] = feq0
    fn = np.empty_like(f)
    rho = np.empty(nf)
    ux = np.empty(nf)
    uy = np.empty(nf)
    p_in_nodes = lat.column_nodes(plane_in_x)
    p_out_nodes = lat.column_nodes(plane_out_x)

    t0 = time.perf_counter()
    hist = []
    converged = False
    steps = 0
    chunk = check_every if check_every % 2 == 0 else check_every + 1
    amplitude = 0.0
    while steps < max_steps:
        _steps(f, fn, lat.nbr, nf, omega_p, omega_m, in_nodes, in_nbrs, in_ux, in_uy,
               out_nodes, out_nbrs, chunk, steps, ramp_steps, bc_mode)
        steps += chunk
        _macros(f, nf, rho, ux, uy)
        dp = (rho[p_in_nodes].mean() - rho[p_out_nodes].mean()) / 3.0
        hist.append(dp)
        if not np.isfinite(dp) or np.abs(ux).max() > 0.5:
            raise FloatingPointError(f"solver diverged at step {steps}")
        if len(hist) % window == 0:
            block = np.array(hist[-window:])
            dp = float(block.mean())
            amplitude = float((block.max() - block.min()) / abs(dp))
            if log:
                log(f"  step {steps}: dp {dp:.4e} (spread in block {amplitude:.1e})")
            if avg_steps == 0 and steps > ramp_steps + window * chunk and len(hist) >= 2 * window:
                prev = float(np.mean(hist[-2 * window:-window]))
                if abs(dp - prev) / abs(dp) < tol:
                    converged = True
                    break
    seconds = time.perf_counter() - t0
    dp, amplitude, scatter = window_stats(hist, window if avg_steps == 0 else max(4, avg_steps // chunk))
    q_in = float((rho[p_in_nodes] * ux[p_in_nodes]).sum() * sign)     # mass flux through the plane
    q_out = float((rho[p_out_nodes] * ux[p_out_nodes]).sum() * sign)
    return FlowResult(converged, steps, seconds, float(dp), [float(h) for h in hist], q_in, q_out,
                      float(np.hypot(ux, uy).max()), rho.copy(), ux.copy(), uy.copy(),
                      unsteady_amplitude=float(amplitude), block_scatter=float(scatter))
