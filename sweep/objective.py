"""Score one design: build it, reject it if it cannot be printed, else run the flow.

The objective is Di_valve (the valve section's own diodicity, with the
straight runs' Poiseuille drop taken out) at ``score_re`` (default: the
first entry of ``res``), on a lattice of ``w_lat`` cells across the channel
with 5 w straight extensions. Other Reynolds numbers in ``res`` are recorded
but do not enter the score. ``avg_steps`` > 0 time-averages an unsteady flow
(see lbm.run_flow); ``backend`` is "cpu" or "cuda".
"""
from __future__ import annotations

import math
import time
import traceback

from teslavalve.geometry import GeometryError, build
from teslavalve.mesh import MeshError, build_mesh
from .space import PLATE_MAX_MM, design_to_params


def evaluate(design: dict, w_lat: int = 20, res=(200.0,), ext_w: float = 5.0, check_mesh: bool = False,
             max_steps: int = 400_000, tol: float = 2e-4, log=None, backend: str = "cpu",
             avg_steps: int = 0, score_re: float | None = None) -> dict:
    t0 = time.perf_counter()
    out = dict(design=design, status="ok", score=float("nan"), results=[], seconds=0.0)
    try:
        params = design_to_params(design)
        out["params"] = params.to_dict()
        geo = build(params)
    except GeometryError as e:
        out.update(status="rejected", reason=str(e))
        return out
    W, H, _ = geo.size_mm
    if W > PLATE_MAX_MM[0] or H > PLATE_MAX_MM[1]:
        out.update(status="rejected", reason=f"plate {W:.1f} x {H:.1f} mm over the sweep limit {PLATE_MAX_MM}")
        return out
    out["plate_mm"] = [round(W, 1), round(H, 1)]
    out["min_wall_mm"] = geo.notes.get("min_wall_mm")
    if check_mesh:
        try:
            build_mesh(geo)
        except MeshError as e:
            out.update(status="rejected", reason="mesh: " + str(e))
            return out
    try:
        from teslavalve.diodicity import simulation_lattice, diodicity_at
        lat, info = simulation_lattice(geo, w_lat, ext_w)
        out["fluid_cells"] = info["fluid_cells"]
        for Re in res:
            r = diodicity_at(geo, float(Re), w_lat, None, ext_w, lat=lat, info=info, log=log,
                             max_steps=max_steps, tol=tol, backend=backend, avg_steps=avg_steps)
            r.pop("_runs", None)
            for k in ("forward", "reverse"):
                r[k].pop("dp_history", None)
            out["results"].append(r)
        target = float(res[0]) if score_re is None else float(score_re)
        rs = next((r for r in out["results"] if abs(r["Re"] - target) < 1e-9), out["results"][0])
        out["score"] = float(rs["Di_valve"])
        out["Di"] = float(rs["Di"])
        out["score_re"] = rs["Re"]
        out["converged"] = all(r["forward"]["converged"] and r["reverse"]["converged"] for r in out["results"])
        out["time_averaged"] = avg_steps > 0
        # noise on the score: the two runs' quarter-window scatter, added in quadrature
        out["noise"] = math.hypot(rs["forward"]["block_scatter"], rs["reverse"]["block_scatter"])
    except FloatingPointError as e:
        out.update(status="diverged", reason=str(e))
    except Exception as e:  # keep the sweep going; the record says what happened
        out.update(status="error", reason=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-2000:])
    out["seconds"] = round(time.perf_counter() - t0, 1)
    return out
