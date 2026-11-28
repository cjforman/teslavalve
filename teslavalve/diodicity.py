"""Diodicity of a ValveGeometry: forward and reverse flow on the same lattice at a given Re.

Simulation domain: the valve's channel with the port wells removed and the
main channel extended straight by ``ext_w`` channel widths at each end. The
inlet profile is imposed on the first column, the outlet density on the last;
the pressure drop is measured between planes one channel width inside the
ends. Two numbers come out of each Re:

    Di        = dp_reverse / dp_forward over the whole domain
    Di_valve  = the same after subtracting the analytic Poiseuille drop of the
                straight runs between the planes and the first/last junction

Re = U w / nu with w the channel width (``w_lat`` cells) and U the mean speed.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np
from shapely.geometry import box
from shapely.ops import unary_union
from shapely import contains_xy

from .geometry import ValveGeometry
from .lbm import Lattice, build_lattice, magic_for, run_flow, tau_from


def simulation_polygon(geo: ValveGeometry, ext_w: float = 10.0):
    p = geo.params
    w, w2 = p.channel_w_mm, p.channel_w_mm / 2.0
    axis_y = geo.ports[0].y
    x_in = geo.ports[0].x - ext_w * w
    x_out = geo.ports[1].x + ext_w * w
    wells = unary_union([q.buffer(p.port_well_d_mm / 2.0 + p.wall_mm) for q in geo.ports])
    strip = box(x_in, axis_y - w2, x_out, axis_y + w2)
    poly = geo.channel.difference(wells).union(strip)
    return poly, (x_in, x_out, axis_y)


def simulation_lattice(geo: ValveGeometry, w_lat: int = 30, ext_w: float = 10.0):
    """Lattice plus the column indices the solver needs and the valve section limits."""
    p = geo.params
    poly, (x_in, x_out, axis_y) = simulation_polygon(geo, ext_w)
    h = p.channel_w_mm / w_lat
    minx, miny, maxx, maxy = poly.bounds
    nx = int(round((x_out - x_in) / h))
    # y origin on the channel axis so the strip is exactly w_lat cells tall
    n_below = int(math.ceil((axis_y - miny) / h)) + 1
    n_above = int(math.ceil((maxy - axis_y) / h)) + 1
    y0 = axis_y - n_below * h
    ny = n_below + n_above
    xs = x_in + (np.arange(nx) + 0.5) * h
    ys = y0 + (np.arange(ny) + 0.5) * h
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    mask = contains_xy(poly, X.ravel(), Y.ravel()).reshape(nx, ny)
    lat = build_lattice(mask)
    inlet_x, outlet_x = 0, nx - 1
    plane_in, plane_out = w_lat, nx - 1 - w_lat
    if geo.junctions:
        xa = min(a for a, _, _ in geo.junctions) - p.channel_w_mm
        xb = max(b for _, b, _ in geo.junctions) + p.channel_w_mm
    else:
        xa = xb = 0.5 * (x_in + x_out)
    valve_x = (int((xa - x_in) / h), int((xb - x_in) / h))
    strip_cells = int(mask[inlet_x].sum())
    if strip_cells != w_lat:
        raise RuntimeError(f"inlet column has {strip_cells} fluid cells, expected {w_lat}")
    return lat, dict(h_mm=h, inlet_x=inlet_x, outlet_x=outlet_x, plane_in=plane_in, plane_out=plane_out,
                     valve_x=valve_x, nx=nx, ny=ny, origin=(x_in, y0), fluid_cells=int(lat.nf))


def poiseuille_dp(u_mean: float, nu: float, length: float, width: float) -> float:
    """2D plane Poiseuille pressure drop over ``length`` (lattice units, rho = 1)."""
    return 12.0 * nu * u_mean * length / width ** 2


def choose_speed(Re: float, w_lat: int, nx: int, max_drho: float = 0.02, u_cap: float = 0.05) -> float:
    """Mean speed that keeps the lattice density variation under ``max_drho``.

    The straight-channel drop is 12 nu U L / w^2 with nu = U w / Re, so
    rho varies by 3 dp = 36 U^2 L / (w Re); the valve roughly doubles it.
    """
    return float(min(u_cap, math.sqrt(max_drho * w_lat * Re / (72.0 * nx))))


def diodicity_at(geo: ValveGeometry, Re: float, w_lat: int = 30, u_mean: float | None = None, ext_w: float = 10.0,
                 lat=None, info=None, log=print, backend: str = "cpu", **solver_kw) -> dict:
    """Forward and reverse runs at one Re. ``backend`` is "cpu" (numba, lbm.run_flow)
    or "cuda" (lbm_cuda.run_flow_cuda, same contract); the rest goes to the solver."""
    if lat is None:
        lat, info = simulation_lattice(geo, w_lat, ext_w)
    if u_mean is None:
        u_mean = choose_speed(Re, w_lat, info["nx"])
    tau = tau_from(u_mean, w_lat, Re)
    nu = (tau - 0.5) / 3.0
    out = dict(Re=Re, w_lat=w_lat, u_mean=u_mean, tau=tau, nu=nu, grid_re=Re / w_lat,
               magic=solver_kw.get("magic") or magic_for(tau), fluid_cells=lat.nf, backend=backend,
               avg_steps=solver_kw.get("avg_steps", 0))
    if backend == "cuda":
        from .lbm_cuda import run_flow_cuda
        from .lbm import FlowResult
        solve = lambda *a, **k: FlowResult(**run_flow_cuda(*a, **k))
    elif backend == "cpu":
        solve = run_flow
    else:
        raise ValueError(f"unknown backend {backend!r}")
    runs = {}
    for name, (a, b) in (("forward", (info["inlet_x"], info["outlet_x"])),
                         ("reverse", (info["outlet_x"], info["inlet_x"]))):
        p_in, p_out = (info["plane_in"], info["plane_out"]) if name == "forward" else (info["plane_out"], info["plane_in"])
        if log:
            log(f"Re {Re} {name}: U {u_mean:.4f}, tau {tau:.4f}, {lat.nf} fluid cells")
        r = solve(lat, a, b, p_in, p_out, u_mean, tau, log=log, **solver_kw)
        if log:
            state = "converged" if r.converged else "NOT converged"
            log(f"  {name}: dp {r.dp:.4e} after {r.steps} steps in {r.seconds:.0f} s, {state} "
                f"(spread {r.unsteady_amplitude:.1e}, scatter {r.block_scatter:.1e}), "
                f"mass balance {r.q_out / r.q_in:.4f}, u_max {r.u_max:.3f}")
        runs[name] = r
        out[name] = dict(dp=r.dp, steps=r.steps, seconds=round(r.seconds, 1), converged=r.converged,
                         unsteady_amplitude=r.unsteady_amplitude, block_scatter=r.block_scatter, q_in=r.q_in, q_out=r.q_out,
                         mass_balance=r.q_out / r.q_in, u_max=r.u_max, mach=r.u_max * math.sqrt(3.0),
                         dp_history=r.dp_history[-100:])
    fwd, rev = runs["forward"], runs["reverse"]
    straight = (info["valve_x"][0] - info["plane_in"]) + (info["plane_out"] - info["valve_x"][1])
    dp_s = poiseuille_dp(u_mean, nu, straight, w_lat)
    out["Di"] = rev.dp / fwd.dp
    out["Di_valve"] = (rev.dp - dp_s) / (fwd.dp - dp_s) if fwd.dp > dp_s else float("nan")
    out["dp_straight_runs"] = dp_s
    out["dp_star_forward"] = fwd.dp / (0.5 * u_mean ** 2)   # Euler-number style, for literature comparison
    out["dp_star_reverse"] = rev.dp / (0.5 * u_mean ** 2)
    out["_runs"] = runs
    return out


def sweep(geo: ValveGeometry, res: list, w_lat: int = 30, u_mean: float | None = None, ext_w: float = 10.0,
          out_dir: str | None = None, log=print, figures: bool = True, **solver_kw) -> dict:
    lat, info = simulation_lattice(geo, w_lat, ext_w)
    if log:
        log(f"lattice {info['nx']} x {info['ny']} cells, {info['fluid_cells']} fluid, h {info['h_mm']:.4f} mm")
    results = []
    t0 = time.perf_counter()
    summary = dict(params=geo.params.to_dict(), w_lat=w_lat, u_mean=u_mean, ext_w=ext_w, lattice=info,
                   results=results, seconds=0.0)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    for Re in res:
        r = diodicity_at(geo, Re, w_lat, u_mean, ext_w, lat=lat, info=info, log=log, **solver_kw)
        runs = r.pop("_runs")
        results.append(r)
        summary["seconds"] = round(time.perf_counter() - t0, 1)
        if log:
            log(f"Re {Re}: Di {r['Di']:.4f}  Di_valve {r['Di_valve']:.4f}")
        if out_dir:
            # written after every Re so a crash later in the sweep loses nothing finished
            with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=1, default=_jsonable)
            if figures:
                from .figures import flow_figure
                flow_figure(lat, runs["forward"], runs["reverse"], info, r,
                            os.path.join(out_dir, f"fields_Re{int(Re)}.png"))
    if out_dir and figures:
        from .figures import di_figure
        di_figure(results, os.path.join(out_dir, "di_vs_re.png"))
    return summary


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(type(o))
