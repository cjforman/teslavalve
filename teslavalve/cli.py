"""Command line: `python -m teslavalve geometry --out DIR [--name tesla_valve] [--set key=value ...]`."""
from __future__ import annotations

import argparse
import json
import os
import sys

from .geometry import GeometryError, ValveParams, build, load_params
from .mesh import MeshError, build_lid, build_mesh, check_mesh, scad_twin, write_stl

PARTS_DIR = os.environ.get("EDWIN_PARTS_DIR", "D:/OneDrive/work/Org/Forman/3DParts")


def _parse_set(items):
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"--set wants key=value, got {it!r}")
        k, v = it.split("=", 1)
        if v.lower() in ("true", "false"):
            out[k] = v.lower() == "true"
        else:
            try:
                out[k] = int(v) if v.lstrip("-").isdigit() else float(v)
            except ValueError:
                raise SystemExit(f"--set {k}: {v!r} is not a number")
    return out


def cmd_geometry(a) -> int:
    params = load_params(a.params) if a.params else ValveParams()
    d = params.to_dict()
    d.update(_parse_set(a.set))
    params = ValveParams.from_dict(d)
    try:
        geo = build(params)
        mesh = build_mesh(geo)
        info = check_mesh(mesh, geo)
    except (GeometryError, MeshError) as e:
        print("ERROR:", e, file=sys.stderr)
        return 2
    out = a.out or os.path.join(PARTS_DIR, a.name)
    os.makedirs(out, exist_ok=True)
    stl = os.path.join(out, a.name + ".stl")
    write_stl(mesh, stl)
    with open(os.path.join(out, a.name + "_twin.scad"), "w", encoding="utf-8") as f:
        f.write(scad_twin(geo, a.name + ".stl"))
    with open(os.path.join(out, a.name + "_params.json"), "w", encoding="utf-8") as f:
        json.dump(params.to_dict(), f, indent=1)
    if a.lid:
        write_stl(build_lid(geo, a.lid), os.path.join(out, a.name + "_lid.stl"))
    if not a.no_figure:
        from .figures import plan_figure
        plan_figure(geo, os.path.join(out, a.name + "_plan.png"))
    summary = geo.summary()
    summary.update({"stl": stl, "facets": info["facets"], "mesh_volume_cm3": round(info["volume_mm3"] / 1000, 2),
                    "watertight": info["watertight"]})
    print(json.dumps(summary, indent=1))
    return 0


def cmd_diodicity(a) -> int:
    import time
    from .diodicity import sweep
    params = load_params(a.params) if a.params else ValveParams()
    d = params.to_dict()
    d.update(_parse_set(a.set))
    params = ValveParams.from_dict(d)
    try:
        geo = build(params)
    except GeometryError as e:
        print("ERROR:", e, file=sys.stderr)
        return 2
    out = a.out or os.path.join("runs", time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)
    log_path = os.path.join(out, "log.txt")

    def log(msg):
        print(msg, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    log(f"params: {json.dumps(params.to_dict())}")
    summary = sweep(geo, a.re, a.w_lat, a.u, a.ext, out_dir=out, log=log, figures=not a.no_figures,
                    max_steps=a.max_steps, tol=a.tol, avg_steps=a.avg_steps, backend=a.backend)
    log("Re      Di      Di_valve  fwd_conv rev_conv  steps(f/r)   s(f/r)")
    for r in summary["results"]:
        log(f"{r['Re']:<6g} {r['Di']:<7.4f} {r['Di_valve']:<9.4f} {str(r['forward']['converged']):<8} "
            f"{str(r['reverse']['converged']):<8} {r['forward']['steps']}/{r['reverse']['steps']}  "
            f"{r['forward']['seconds']:.0f}/{r['reverse']['seconds']:.0f}")
    log(f"total {summary['seconds']} s; results in {out}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="teslavalve", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("geometry", help="write the STL, scad twin, params and plan drawing")
    g.add_argument("--out", help="output folder (default <parts>/<name>/)")
    g.add_argument("--name", default="tesla_valve")
    g.add_argument("--params", help="JSON file of ValveParams to start from")
    g.add_argument("--set", action="append", metavar="key=value", help="override a parameter")
    g.add_argument("--lid", type=float, nargs="?", const=3.0, default=None, metavar="MM",
                   help="also write a printable lid of this thickness")
    g.add_argument("--no-figure", action="store_true")
    g.set_defaults(fn=cmd_geometry)
    d = sub.add_parser("diodicity", help="run forward and reverse flow at each Re and report Di")
    d.add_argument("--params", help="JSON file of ValveParams (default: the baseline)")
    d.add_argument("--set", action="append", metavar="key=value")
    d.add_argument("--re", type=float, nargs="+", default=[25, 50, 100, 200, 300])
    d.add_argument("--w-lat", type=int, default=30, help="channel width in lattice cells")
    d.add_argument("--u", type=float, default=None,
                   help="mean inlet speed, lattice units (default: chosen per Re to keep the density variation under 2%%)")
    d.add_argument("--ext", type=float, default=10.0, help="straight extension at each end, channel widths")
    d.add_argument("--max-steps", type=int, default=400000)
    d.add_argument("--tol", type=float, default=2e-4)
    d.add_argument("--avg-steps", type=int, default=0,
                   help="time-average dp over the last N of --max-steps instead of testing for a steady state")
    d.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
    d.add_argument("--out", help="results folder (default runs/<stamp>)")
    d.add_argument("--no-figures", action="store_true")
    d.set_defaults(fn=cmd_diodicity)
    a = ap.parse_args(argv)
    return a.fn(a)
