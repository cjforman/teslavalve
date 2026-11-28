#!/usr/bin/env python
"""3D OpenFOAM cross-check of a valve design (Phase 3b).

The domain is the one the 2D solver uses (``diodicity.simulation_polygon``:
the channel with the port wells removed and ``ext_w`` channel widths of
straight channel at each end), extruded to HALF the channel depth with a
symmetry plane at mid-depth. gmsh meshes it with triangles in the plane,
extruded into prisms graded towards the floor. OpenFOAM-14 (MultiScale
``ms-cfd:0.1.0`` image, run through Docker in the ``ms-dev`` WSL2 distro)
solves steady laminar incompressible flow (foamRun incompressibleFluid,
SIMPLE). The inlet gets the fully developed rectangular-duct profile, the
outlet a fixed pressure. The pressure drop is measured between the same two
planes as in 2D (one channel width inside each end) as a cell-volume weighted
slab average, and Di_valve subtracts the analytic duct Poiseuille drop of the
straight runs between those planes and the valve section.

Subcommands (run from the project root with the teslavalve env):

  mesh     --params P --out DIR [--ext-w 5 --w-cells 24 --layers 10 --growth 1.25]
  convert  --out DIR                 gmshToFoam, patch types, checkMesh, cell centres and volumes
  case     --out DIR --re RE --direction fwd|rev   case dir with 0/U profile, 0/p, system, constant
  solve    --case CASE [--np 10]     decomposePar, foamRun -parallel, reconstructPar
  post     --case CASE               dp between the planes -> CASE/result.json
  summary  --out DIR                 Di and Di_valve per Re from the case results -> DIR/summary.json
  all      --params P --out DIR --re 400 200 [...]   everything

Every container command is logged to DIR/container.log with its wall time.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from teslavalve.geometry import build, load_params          # noqa: E402
from teslavalve.diodicity import simulation_polygon          # noqa: E402

IMAGE = "ghcr.io/cjforman/ms-cfd:0.1.0"
DISTRO = "ms-dev"
NU = 1.0e-6          # water, m^2/s
MM = 1.0e-3

ENV_LINES = """set -e
# OpenFOAM-14 (openfoam.org, /opt/openfoam14) is already on PATH in the ms-cfd image
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 OMPI_MCA_btl_vader_single_copy_mechanism=none
"""


# ---------------------------------------------------------------------------- helpers
def log(out_dir: str, msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(os.path.join(out_dir, "container.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def wsl_path(win_path: str) -> str:
    p = os.path.abspath(win_path).replace("\\", "/")
    drive, rest = p[0].lower(), p[2:]
    return f"/mnt/{drive}{rest}"


def container(out_dir: str, workdir_rel: str, script: str, name: str, timeout: float = 6 * 3600) -> int:
    """Run ``script`` (bash) inside the image, with DIR mounted at /work. Returns the exit code."""
    step = os.path.join(out_dir, workdir_rel, f"step_{name}.sh")
    with open(step, "w", encoding="utf-8", newline="\n") as f:
        f.write("#!/bin/bash\n" + ENV_LINES + script + "\n")
    cmd = ["wsl", "-d", DISTRO, "--", "docker", "run", "--rm",
           "-v", f"{wsl_path(out_dir)}:/work", "-w", f"/work/{workdir_rel}".rstrip("/"),
           IMAGE, "bash", f"/work/{workdir_rel}/step_{name}.sh".replace("//", "/")]
    log(out_dir, f"container {name}: {' '.join(cmd[4:])}")
    t0 = time.time()
    logfile = os.path.join(out_dir, workdir_rel, f"log.{name}")
    with open(logfile, "w", encoding="utf-8") as lf:
        rc = subprocess.call(cmd, stdout=lf, stderr=subprocess.STDOUT, timeout=timeout)
    log(out_dir, f"container {name}: rc {rc} in {time.time() - t0:.0f} s (log {logfile})")
    return rc


def read_field(path: str, vector: bool = False, boundary_patch: str | None = None) -> np.ndarray:
    """Read an ascii OpenFOAM field: the internalField, or one patch's value list."""
    txt = open(path, encoding="utf-8", errors="replace").read()
    if boundary_patch is None:
        m = re.search(r"internalField\s+nonuniform\s+List<(scalar|vector)>\s*\n?(\d+)\s*\n?\(", txt)
        if not m:
            m2 = re.search(r"internalField\s+uniform\s+([^;]+);", txt)
            raise ValueError(f"{path}: no nonuniform internalField ({m2.group(0) if m2 else 'none'})")
    else:
        b = txt.index("boundaryField")
        pm = re.search(r"\n\s*" + re.escape(boundary_patch) + r"\s*\{", txt[b:])
        if not pm:
            raise ValueError(f"{path}: patch {boundary_patch} not found")
        seg = txt[b + pm.start():]
        m = re.search(r"value\s+nonuniform\s+List<(scalar|vector)>\s*\n?(\d+)\s*\n?\(", seg)
        if not m:
            raise ValueError(f"{path}: patch {boundary_patch} has no nonuniform value")
        txt = seg
    n = int(m.group(2))
    start = m.end()
    body = txt[start:]
    if vector or m.group(1) == "vector":
        vals = np.fromstring(body.replace("(", " ").replace(")", " "), sep=" ", count=3 * n)
        return vals.reshape(n, 3)
    return np.fromstring(body, sep=" ", count=n)


def fmt_vec_list(arr: np.ndarray) -> str:
    return "\n".join(f"({a:.8g} {b:.8g} {c:.8g})" for a, b, c in arr)


# ---------------------------------------------------------------------------- duct flow
def duct_profile(y: np.ndarray, z: np.ndarray, a: float, b: float, n_terms: int = 60) -> np.ndarray:
    """Fully developed laminar flow in the rectangle |y|<=a, |z|<=b (Shah & London), unnormalised."""
    u = np.zeros_like(y, dtype=float)
    for k in range(n_terms):
        n = 2 * k + 1
        sgn = -1.0 if (k % 2) else 1.0
        u += sgn / n ** 3 * (1.0 - np.cosh(n * math.pi * z / (2 * a)) / math.cosh(n * math.pi * b / (2 * a))) \
            * np.cos(n * math.pi * y / (2 * a))
    return u


def duct_mean_factor(a: float, b: float, n_terms: int = 60) -> float:
    """U_mean = G a^2 / (3 nu) * factor, G = -dp/dx (kinematic)."""
    s = sum(math.tanh((2 * k + 1) * math.pi * b / (2 * a)) / (2 * k + 1) ** 5 for k in range(n_terms))
    return 1.0 - 192.0 * a / (math.pi ** 5 * b) * s


def duct_gradient(u_mean: float, nu: float, a: float, b: float) -> float:
    """Kinematic pressure gradient -dp/dx of developed flow at mean speed u_mean."""
    return 3.0 * nu * u_mean / (a ** 2 * duct_mean_factor(a, b))


def normalised_profile(y: np.ndarray, z: np.ndarray, a: float, b: float, u_mean: float) -> np.ndarray:
    """Profile values at (y, z) scaled so the duct mean is u_mean (mean from a fine quadrature)."""
    yy, zz = np.meshgrid(np.linspace(-a, a, 201), np.linspace(-b, b, 201), indexing="ij")
    mean = duct_profile(yy, zz, a, b).mean()
    return duct_profile(y, z, a, b) / mean * u_mean


def straight_gradient(info: dict, u_mean: float) -> float:
    """Developed-flow kinematic pressure gradient of the straight channel: duct in 3D, plane Poiseuille in 2D."""
    a = 0.5 * info["channel_w_mm"] * MM
    if info.get("two_d"):
        return 3.0 * NU * u_mean / a ** 2
    return duct_gradient(u_mean, NU, a, 0.5 * info["channel_depth_mm"] * MM)


# ---------------------------------------------------------------------------- mesh
def cmd_mesh(a) -> None:
    import gmsh
    os.makedirs(a.out, exist_ok=True)
    params = load_params(a.params)
    geo = build(params)
    p = geo.params
    poly, (x_in, x_out, axis_y) = simulation_polygon(geo, a.ext_w)
    w = p.channel_w_mm
    h = w / a.w_cells
    depth = p.channel_depth_mm
    half = 0.5 * depth
    two_d = bool(getattr(a, "two_d", False))
    if two_d:                      # one layer, thickness h; floor and lid become empty patches
        a.layers, half = 1, h

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 1)
    gmsh.model.add("valve3d")
    occ = gmsh.model.occ

    def ring_loop(coords):
        pts = []
        last = None
        for x, y in coords[:-1]:
            if last is not None and abs(x - last[0]) < 1e-6 and abs(y - last[1]) < 1e-6:
                continue
            pts.append(occ.addPoint(x * MM, y * MM, 0.0))
            last = (x, y)
        if abs(coords[0][0] - last[0]) < 1e-6 and abs(coords[0][1] - last[1]) < 1e-6:
            pts.pop()
        lines = [occ.addLine(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]
        return occ.addCurveLoop(lines)

    outer = ring_loop(list(poly.exterior.coords))
    holes = [ring_loop(list(r.coords)) for r in poly.interiors]
    surf = occ.addPlaneSurface([outer] + holes)
    occ.synchronize()

    # graded layers: thinnest at the floor (z = 0), growing towards the symmetry plane
    r = a.growth
    thick = np.array([r ** i for i in range(a.layers)])
    cum = np.cumsum(thick) / thick.sum()
    occ.extrude([(2, surf)], 0, 0, half * MM, numElements=[1] * a.layers, heights=list(cum), recombine=True)
    occ.synchronize()

    # physical groups by bounding box
    tol = 1e-6   # metres; OCC bounding boxes are padded by ~1e-7, cells are ~1e-4
    groups = {"end_a": [], "end_b": [], "floor": [], "symmetry": [], "walls": []}
    for dim, tag in gmsh.model.getEntities(2):
        xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(dim, tag)
        cx, cy, cz = occ.getCenterOfMass(dim, tag)
        if abs(zmax - zmin) < tol and abs(cz) < tol:
            groups["floor"].append(tag)
        elif abs(zmax - zmin) < tol and abs(cz - half * MM) < tol:
            groups["symmetry"].append(tag)
        elif abs(xmax - xmin) < tol and abs(cx - x_in * MM) < tol:
            groups["end_a"].append(tag)
        elif abs(xmax - xmin) < tol and abs(cx - x_out * MM) < tol:
            groups["end_b"].append(tag)
        else:
            groups["walls"].append(tag)
    print({k: len(v) for k, v in groups.items()})
    for name, tags in groups.items():
        if not tags:
            raise RuntimeError(f"no surfaces classified as {name}")
        g = gmsh.model.addPhysicalGroup(2, tags)
        gmsh.model.setPhysicalName(2, g, name)
    vols = [t for _, t in gmsh.model.getEntities(3)]
    gv = gmsh.model.addPhysicalGroup(3, vols)
    gmsh.model.setPhysicalName(3, gv, "fluid")

    # uniform in-plane size h from a background field only
    f = gmsh.model.mesh.field.add("MathEval")
    gmsh.model.mesh.field.setString(f, "F", f"{h * MM:.9g}")
    gmsh.model.mesh.field.setAsBackgroundMesh(f)
    for opt, val in (("Mesh.MeshSizeExtendFromBoundary", 0), ("Mesh.MeshSizeFromPoints", 0),
                     ("Mesh.MeshSizeFromCurvature", 0), ("Mesh.Algorithm", 6),
                     ("Mesh.MshFileVersion", 2.2), ("Mesh.SaveAll", 0), ("Mesh.Binary", 0)):
        gmsh.option.setNumber(opt, val)
    t0 = time.time()
    gmsh.model.mesh.generate(3)
    types, tags_, _ = gmsh.model.mesh.getElements(3)
    n_cells = int(sum(len(t) for t in tags_))
    msh = os.path.join(a.out, "mesh.msh")
    gmsh.write(msh)
    gmsh.finalize()

    if geo.junctions:
        xa = min(j[0] for j in geo.junctions) - w
        xb = max(j[1] for j in geo.junctions) + w
    else:
        xa = xb = 0.5 * (x_in + x_out)
    plane_in, plane_out = x_in + w, x_out - w
    info = dict(params=p.to_dict(), ext_w=a.ext_w, w_cells=a.w_cells, layers=a.layers, growth=a.growth,
                two_d=two_d, h_mm=h, channel_w_mm=w, channel_depth_mm=depth, half_depth_mm=half,
                x_in_mm=x_in, x_out_mm=x_out, axis_y_mm=axis_y, plane_in_mm=plane_in, plane_out_mm=plane_out,
                valve_xa_mm=xa, valve_xb_mm=xb, straight_mm=(xa - plane_in) + (plane_out - xb),
                polygon_area_mm2=poly.area, cells=n_cells, mesh_seconds=round(time.time() - t0, 1),
                mesh_file=msh, nu=NU)
    json.dump(info, open(os.path.join(a.out, "mesh_info.json"), "w"), indent=1)
    print(f"mesh: {n_cells} cells, h {h:.4f} mm, {a.layers} layers over {half} mm{' (2D)' if two_d else ''}, "
          f"area {poly.area:.1f} mm2, {time.time() - t0:.0f} s -> {msh}")


# ---------------------------------------------------------------------------- case files
CONTROL = """FoamFile {{ version 2.0; format ascii; class dictionary; object controlDict; }}
application     foamRun;
solver          incompressibleFluid;
startFrom       latestTime;
startTime       0;
stopAt          endTime;
endTime         {end_time};
deltaT          1;
writeControl    timeStep;
writeInterval   {write_interval};
purgeWrite      3;
writeFormat     ascii;
writePrecision  8;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable yes;
"""

SCHEMES = """FoamFile { version 2.0; format ascii; class dictionary; object fvSchemes; }
ddtSchemes      { default steadyState; }
gradSchemes     { default Gauss linear; limited cellLimited Gauss linear 1; }
divSchemes
{
    default         none;
    div(phi,U)      bounded Gauss linearUpwind limited;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
    div((nu*dev2(T(grad(U)))))    Gauss linear;
}
laplacianSchemes { default Gauss linear limited corrected 0.5; }
interpolationSchemes { default linear; }
snGradSchemes   { default limited corrected 0.5; }
"""

SOLUTION = """FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }
solvers
{
    p    { solver GAMG; smoother GaussSeidel; tolerance 1e-8; relTol 0.01; }
    U    { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-9; relTol 0.1; }
}
SIMPLE
{
    nNonOrthogonalCorrectors 0;
    consistent      yes;
    residualControl { p 1e-5; U 1e-6; }
}
relaxationFactors
{
    fields    { p 0.5; }
    equations { U 0.9; }
}
"""

DECOMPOSE = """FoamFile {{ version 2.0; format ascii; class dictionary; object decomposeParDict; }}
numberOfSubdomains {np};
method          scotch;
"""

PHYSICAL = f"""FoamFile {{ version 2.0; format ascii; class dictionary; object physicalProperties; }}
viscosityModel  constant;
nu              {NU};
"""
TRANSPORT = f"""FoamFile {{ version 2.0; format ascii; class dictionary; object transportProperties; }}
transportModel  Newtonian;
nu              [0 2 -1 0 0 0 0] {NU};
"""
MOMENTUM = """FoamFile { version 2.0; format ascii; class dictionary; object momentumTransport; }
simulationType  laminar;
"""
TURBULENCE = """FoamFile { version 2.0; format ascii; class dictionary; object turbulenceProperties; }
simulationType  laminar;
"""

U_FILE = """FoamFile {{ version 2.0; format ascii; class volVectorField; object U; }}
dimensions      [0 1 -1 0 0 0 0];
internalField   uniform ({ux0} 0 0);
boundaryField
{{
    {inlet}
    {{
        type            fixedValue;
        value           nonuniform List<vector>
{n}
(
{values}
)
;
    }}
    {outlet}   {{ type inletOutlet; inletValue uniform (0 0 0); value uniform ({ux0} 0 0); }}
    walls      {{ type noSlip; }}
    floor      {{ type {floor_u}; }}
    symmetry   {{ type {sym_bc}; }}
}}
"""

P_FILE = """FoamFile {{ version 2.0; format ascii; class volScalarField; object p; }}
dimensions      [0 2 -2 0 0 0 0];
internalField   uniform 0;
boundaryField
{{
    {inlet}    {{ type zeroGradient; }}
    {outlet}   {{ type fixedValue; value uniform 0; }}
    walls      {{ type zeroGradient; }}
    floor      {{ type {floor_p}; }}
    symmetry   {{ type {sym_bc}; }}
}}
"""


def write(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def mesh_case_dir(out: str) -> str:
    return os.path.join(out, "mesh_case")


def cmd_convert(a) -> None:
    """gmshToFoam into mesh_case, fix patch types, checkMesh, write cell centres and volumes at time 0."""
    mc = mesh_case_dir(a.out)
    write(os.path.join(mc, "system", "controlDict"), CONTROL.format(end_time=1, write_interval=1))
    write(os.path.join(mc, "system", "fvSchemes"), SCHEMES)
    write(os.path.join(mc, "system", "fvSolution"), SOLUTION)
    write(os.path.join(mc, "constant", "physicalProperties"), PHYSICAL)
    write(os.path.join(mc, "constant", "transportProperties"), TRANSPORT)
    write(os.path.join(mc, "constant", "momentumTransport"), MOMENTUM)
    write(os.path.join(mc, "constant", "turbulenceProperties"), TURBULENCE)
    info = json.load(open(os.path.join(a.out, "mesh_info.json")))
    if info.get("two_d"):
        patch_fix = """for p in floor symmetry; do
  foamDictionary constant/polyMesh/boundary -entry entry0/$p/type -set empty
  foamDictionary constant/polyMesh/boundary -entry entry0/$p/inGroups -set '1(empty)'
done
foamDictionary constant/polyMesh/boundary -entry entry0/walls/type -set wall
foamDictionary constant/polyMesh/boundary -entry entry0/walls/inGroups -set '1(wall)'
"""
    else:
        patch_fix = """foamDictionary constant/polyMesh/boundary -entry entry0/symmetry/type -set symmetryPlane
foamDictionary constant/polyMesh/boundary -entry entry0/symmetry/inGroups -set '1(symmetryPlane)'
for p in floor walls; do
  foamDictionary constant/polyMesh/boundary -entry entry0/$p/type -set wall
  foamDictionary constant/polyMesh/boundary -entry entry0/$p/inGroups -set '1(wall)'
done
"""
    script = """
echo "OpenFOAM: $WM_PROJECT_VERSION"
gmshToFoam ../mesh.msh > log.gmshToFoam 2>&1
""" + patch_fix + """
checkMesh -allGeometry -allTopology > log.checkMesh 2>&1 || true
grep -E "cells:|faces:|points:|Max non-orthogonality|Max skewness|Max aspect ratio|Mesh OK|Failed|\\*\\*\\*" log.checkMesh
postProcess -func writeCellCentres -time 0 > log.writeCellCentres 2>&1
postProcess -func writeCellVolumes -time 0 > log.writeCellVolumes 2>&1
ls constant
"""
    rc = container(a.out, "mesh_case", script, "convert", timeout=3600)
    if rc != 0:
        raise SystemExit(f"convert failed with rc {rc}; see {mc}/log.convert")
    print(open(os.path.join(mc, "log.convert"), encoding="utf-8", errors="replace").read()[-3000:])


def case_name(re_: float, direction: str) -> str:
    return f"Re{int(round(re_))}_{direction}"


def cmd_case(a) -> None:
    info = json.load(open(os.path.join(a.out, "mesh_info.json")))
    mc = mesh_case_dir(a.out)
    case = os.path.join(a.out, case_name(a.re, a.direction))
    if os.path.isdir(case):
        shutil.rmtree(case)
    os.makedirs(case)
    shutil.copytree(os.path.join(mc, "constant"), os.path.join(case, "constant"))
    shutil.copytree(os.path.join(mc, "system"), os.path.join(case, "system"))
    os.makedirs(os.path.join(case, "0"))   # constant/ (copied above) carries C and Vc from the convert step
    w = info["channel_w_mm"] * MM
    d = info["channel_depth_mm"] * MM
    u_mean = a.re * NU / w
    inlet, outlet, sign = ("end_a", "end_b", 1.0) if a.direction == "fwd" else ("end_b", "end_a", -1.0)
    # developed duct profile on the inlet faces: y about the channel axis, z about mid-depth
    C = read_field(os.path.join(case, "constant", "C"), vector=True, boundary_patch=inlet)
    y = C[:, 1] - info["axis_y_mm"] * MM
    z = C[:, 2] - 0.5 * d
    two_d = bool(info.get("two_d"))
    if two_d:
        ux = sign * 1.5 * u_mean * (1.0 - (y / (0.5 * w)) ** 2)
    else:
        ux = sign * normalised_profile(y, z, 0.5 * w, 0.5 * d, u_mean)
    floor_u, floor_p, sym_bc = ("empty", "empty", "empty") if two_d else ("noSlip", "zeroGradient", "symmetryPlane")
    vals = np.zeros((len(ux), 3))
    vals[:, 0] = ux
    write(os.path.join(case, "system", "controlDict"), CONTROL.format(end_time=a.iterations, write_interval=a.write_interval))
    write(os.path.join(case, "system", "decomposeParDict"), DECOMPOSE.format(np=a.np))
    write(os.path.join(case, "0", "U"), U_FILE.format(inlet=inlet, outlet=outlet, ux0=sign * u_mean, n=len(ux),
                                                      values=fmt_vec_list(vals), floor_u=floor_u, sym_bc=sym_bc))
    write(os.path.join(case, "0", "p"), P_FILE.format(inlet=inlet, outlet=outlet, floor_p=floor_p, sym_bc=sym_bc))
    setup = dict(Re=a.re, direction=a.direction, inlet=inlet, outlet=outlet, u_mean=u_mean, nu=NU,
                 inlet_faces=int(len(ux)), profile_mean_check=float(np.mean(np.abs(ux))),
                 duct_gradient=straight_gradient(info, u_mean), iterations=a.iterations, np=a.np, two_d=two_d)
    json.dump(setup, open(os.path.join(case, "setup.json"), "w"), indent=1)
    print(f"case {case}: U {u_mean:.4f} m/s on {len(ux)} {inlet} faces, developed-duct gradient "
          f"{setup['duct_gradient']:.4g} m/s^2")


def cmd_solve(a) -> None:
    case = os.path.abspath(a.case)
    out = os.path.dirname(case)
    rel = os.path.basename(case)
    script = f"""
rm -rf processor* 2>/dev/null || true
decomposePar -force > log.decomposePar 2>&1
mpirun --use-hwthread-cpus -np {a.np} foamRun -parallel > log.foamRun 2>&1 || mpirun --use-hwthread-cpus -np {a.np} simpleFoam -parallel > log.simpleFoam 2>&1
reconstructPar -newTimes > log.reconstructPar 2>&1
rm -rf processor*
tail -n 30 log.foamRun 2>/dev/null || tail -n 30 log.simpleFoam
ls
"""
    rc = container(out, rel, script, "solve", timeout=12 * 3600)
    print(open(os.path.join(case, "log.solve"), encoding="utf-8", errors="replace").read()[-2500:])
    if rc != 0:
        raise SystemExit(f"solve failed with rc {rc}")


def latest_time_dir(case: str) -> str:
    times = []
    for d in os.listdir(case):
        try:
            t = float(d)
        except ValueError:
            continue
        if t > 0 and os.path.isfile(os.path.join(case, d, "p")):
            times.append((t, d))
    if not times:
        raise SystemExit(f"{case}: no written time with p")
    return max(times)[1]


def slab_mean(x: np.ndarray, V: np.ndarray, p: np.ndarray, x0: float, half_width: float) -> tuple:
    m = np.abs(x - x0) < half_width
    return float((p[m] * V[m]).sum() / V[m].sum()), int(m.sum())


def cmd_post(a) -> None:
    case = os.path.abspath(a.case)
    out = os.path.dirname(case)
    info = json.load(open(os.path.join(out, "mesh_info.json")))
    setup = json.load(open(os.path.join(case, "setup.json")))
    tdir = latest_time_dir(case)
    C = read_field(os.path.join(case, "constant", "C"), vector=True)
    V = read_field(os.path.join(case, "constant", "Vc"))
    p = read_field(os.path.join(case, tdir, "p"))
    h = info["h_mm"] * MM
    x = C[:, 0]
    pin, nin = slab_mean(x, V, p, info["plane_in_mm"] * MM, 0.5 * h)
    pout, nout = slab_mean(x, V, p, info["plane_out_mm"] * MM, 0.5 * h)
    sign = 1.0 if setup["direction"] == "fwd" else -1.0
    dp = sign * (pin - pout)
    # measured gradient in the straight lead-in on the inlet side, 2 w to 4 w from the end
    w = info["channel_w_mm"]
    if setup["direction"] == "fwd":
        xa, xb = info["x_in_mm"] + 2 * w, info["x_in_mm"] + 4 * w
    else:
        xa, xb = info["x_out_mm"] - 4 * w, info["x_out_mm"] - 2 * w
    pa, _ = slab_mean(x, V, p, xa * MM, 0.5 * h)
    pb, _ = slab_mean(x, V, p, xb * MM, 0.5 * h)
    grad_measured = sign * (pa - pb) / ((xb - xa) * MM)
    # convergence: dp at the earlier written times
    history = {}
    for d in sorted(os.listdir(case), key=lambda s: float(s) if re.fullmatch(r"[0-9.]+", s) else -1):
        if re.fullmatch(r"[0-9.]+", d) and float(d) > 0 and os.path.isfile(os.path.join(case, d, "p")):
            pp = read_field(os.path.join(case, d, "p"))
            history[d] = sign * (slab_mean(x, V, pp, info["plane_in_mm"] * MM, 0.5 * h)[0]
                                 - slab_mean(x, V, pp, info["plane_out_mm"] * MM, 0.5 * h)[0])
    logf = os.path.join(case, "log.foamRun")
    final_res = None
    if os.path.isfile(logf):
        txt = open(logf, encoding="utf-8", errors="replace").read()
        times = re.findall(r"^Time = (\S+)", txt, re.M)
        res = re.findall(r"Solving for Ux.*?Initial residual = ([0-9.e+-]+)", txt)
        pres = re.findall(r"Solving for p,.*?Initial residual = ([0-9.e+-]+)", txt)
        final_res = dict(last_time=times[-1] if times else None,
                         Ux=float(res[-1]) if res else None, p=float(pres[-1]) if pres else None,
                         converged_message=("SIMPLE solution converged" in txt) or ("converged in" in txt))
    result = dict(Re=setup["Re"], direction=setup["direction"], time_dir=tdir, dp=dp,
                  p_plane_in=pin, p_plane_out=pout, cells_plane_in=nin, cells_plane_out=nout,
                  dp_history=history, grad_measured_leadin=grad_measured, grad_duct_analytic=setup["duct_gradient"],
                  residuals=final_res, u_mean=setup["u_mean"])
    json.dump(result, open(os.path.join(case, "result.json"), "w"), indent=1)
    print(f"{os.path.basename(case)}: dp {dp:.6g} m2/s2 at t={tdir} (history {', '.join(f'{k}:{v:.5g}' for k, v in history.items())}); "
          f"lead-in gradient {grad_measured:.5g} vs duct {setup['duct_gradient']:.5g}; residuals {final_res}")


def cmd_summary(a) -> None:
    info = json.load(open(os.path.join(a.out, "mesh_info.json")))
    w = info["channel_w_mm"] * MM
    d = info["channel_depth_mm"] * MM
    rows = {}
    for name in sorted(os.listdir(a.out)):
        rf = os.path.join(a.out, name, "result.json")
        if os.path.isfile(rf):
            r = json.load(open(rf))
            rows.setdefault(r["Re"], {})[r["direction"]] = r
    summary = dict(mesh=dict(cells=info["cells"], h_mm=info["h_mm"], layers=info["layers"], w_cells=info["w_cells"],
                             two_d=bool(info.get("two_d"))),
                   straight_mm=info["straight_mm"], results=[])
    for re_, runs in sorted(rows.items()):
        if "fwd" not in runs or "rev" not in runs:
            continue
        u = runs["fwd"]["u_mean"]
        g = straight_gradient(info, u)
        dp_s = g * info["straight_mm"] * MM
        fwd, rev = runs["fwd"]["dp"], runs["rev"]["dp"]
        row = dict(Re=re_, u_mean=u, dp_forward=fwd, dp_reverse=rev, dp_straight_runs=dp_s,
                   Di=rev / fwd, Di_valve=(rev - dp_s) / (fwd - dp_s) if fwd > dp_s else float("nan"),
                   dp_star_forward=fwd / (0.5 * u * u), dp_star_reverse=rev / (0.5 * u * u),
                   leadin_gradient_ratio_fwd=runs["fwd"]["grad_measured_leadin"] / g,
                   leadin_gradient_ratio_rev=runs["rev"]["grad_measured_leadin"] / g,
                   history_fwd=runs["fwd"]["dp_history"], history_rev=runs["rev"]["dp_history"],
                   residuals_fwd=runs["fwd"]["residuals"], residuals_rev=runs["rev"]["residuals"])
        summary["results"].append(row)
        print(f"Re {re_:.0f}: dp fwd {fwd:.5g} rev {rev:.5g} straight {dp_s:.5g}  Di {row['Di']:.4f}  "
              f"Di_valve {row['Di_valve']:.4f}  (lead-in gradient / duct: {row['leadin_gradient_ratio_fwd']:.3f} / "
              f"{row['leadin_gradient_ratio_rev']:.3f})")
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)


def cmd_all(a) -> None:
    cmd_mesh(a)
    cmd_convert(a)
    for re_ in a.re:
        for direction in ("fwd", "rev"):
            a.re_single = re_
            ns = argparse.Namespace(out=a.out, re=re_, direction=direction, iterations=a.iterations,
                                    write_interval=a.write_interval, np=a.np)
            cmd_case(ns)
            case = os.path.join(a.out, case_name(re_, direction))
            cmd_solve(argparse.Namespace(case=case, np=a.np))
            cmd_post(argparse.Namespace(case=case))
    cmd_summary(a)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def mesh_args(s):
        s.add_argument("--params", required=True)
        s.add_argument("--out", required=True)
        s.add_argument("--ext-w", type=float, default=5.0)
        s.add_argument("--w-cells", type=int, default=24)
        s.add_argument("--layers", type=int, default=10)
        s.add_argument("--growth", type=float, default=1.25)
        s.add_argument("--two-d", action="store_true", help="one layer with empty floor/lid: a true 2D case")

    def run_args(s):
        s.add_argument("--iterations", type=int, default=4000)
        s.add_argument("--write-interval", type=int, default=500)
        s.add_argument("--np", type=int, default=10)

    s = sub.add_parser("mesh"); mesh_args(s); s.set_defaults(fn=cmd_mesh)
    s = sub.add_parser("convert"); s.add_argument("--out", required=True); s.set_defaults(fn=cmd_convert)
    s = sub.add_parser("case"); s.add_argument("--out", required=True); s.add_argument("--re", type=float, required=True)
    s.add_argument("--direction", choices=("fwd", "rev"), required=True); run_args(s); s.set_defaults(fn=cmd_case)
    s = sub.add_parser("solve"); s.add_argument("--case", required=True); s.add_argument("--np", type=int, default=10)
    s.set_defaults(fn=cmd_solve)
    s = sub.add_parser("post"); s.add_argument("--case", required=True); s.set_defaults(fn=cmd_post)
    s = sub.add_parser("summary"); s.add_argument("--out", required=True); s.set_defaults(fn=cmd_summary)
    s = sub.add_parser("all"); mesh_args(s); run_args(s); s.add_argument("--re", type=float, nargs="+", default=[400.0, 200.0])
    s.set_defaults(fn=cmd_all)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
