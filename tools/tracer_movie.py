"""Tracer movie of the baseline Tesla valve: steady 2D LBM fields, massless tracers, Blender render.

    python tools/tracer_movie.py fields   # forward + reverse flow at Re 200, w = 20 cells  -> runs/movie/field_*.npz
    python tools/tracer_movie.py tracers  # RK4 advection, per-frame positions              -> runs/movie/frames_*.npz
    python tools/tracer_movie.py render   # blender -b -P tools/tracer_blender.py           -> <parts>/tesla_valve/tesla_valve_flow.mp4
    python tools/tracer_movie.py all

Runs from the repo root with the ``teslavalve`` env. Everything here is in
plate millimetres (the geometry's frame, plate corner at the origin, the
same frame as the printed STL). Lattice velocities are rescaled so the mean
inlet speed crosses the plate in ``--cross-s`` movie seconds.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from shapely import contains_xy  # noqa: E402

from teslavalve.diodicity import choose_speed, simulation_lattice, simulation_polygon  # noqa: E402
from teslavalve.geometry import ValveParams, build, load_params  # noqa: E402
from teslavalve.lbm import run_flow, tau_from  # noqa: E402

PARTS_DIR = os.environ.get("EDWIN_PARTS_DIR", "D:/OneDrive/work/Org/Forman/3DParts")
BLENDER = os.environ.get("BLENDER_EXE", r"C:\Program Files\Blender Foundation\Blender 4.3\blender.exe")
DIRECTIONS = ("forward", "reverse")


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def geometry(a):
    return build(load_params(a.params) if a.params else ValveParams())


# ---- 1. steady fields ------------------------------------------------------------------

def cmd_fields(a) -> int:
    geo = geometry(a)
    lat, info = simulation_lattice(geo, a.w_lat, a.ext)
    u_mean = choose_speed(a.re, a.w_lat, info["nx"])
    tau = tau_from(u_mean, a.w_lat, a.re)
    log(f"lattice {info['nx']} x {info['ny']}, {info['fluid_cells']} fluid cells, h {info['h_mm']} mm; "
        f"Re {a.re}: U {u_mean:.4f}, tau {tau:.4f}")
    # plate channel on the same grid: where tracers are drawn (the straight extension is outside the part)
    x0, y0 = info["origin"]
    h = info["h_mm"]
    xs = x0 + (np.arange(info["nx"]) + 0.5) * h
    ys = y0 + (np.arange(info["ny"]) + 0.5) * h
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    in_channel = contains_xy(geo.channel, X.ravel(), Y.ravel()).reshape(info["nx"], info["ny"])
    os.makedirs(a.out, exist_ok=True)
    meta = dict(Re=a.re, w_lat=a.w_lat, ext_w=a.ext, u_mean=u_mean, tau=tau, params=geo.params.to_dict(),
                lattice={k: v for k, v in info.items()}, runs={})
    for name in DIRECTIONS:
        if name == "forward":
            src, dst, p_in, p_out = info["inlet_x"], info["outlet_x"], info["plane_in"], info["plane_out"]
        else:
            src, dst, p_in, p_out = info["outlet_x"], info["inlet_x"], info["plane_out"], info["plane_in"]
        log(f"{name}: running")
        r = run_flow(lat, src, dst, p_in, p_out, u_mean, tau, log=lambda m: log("  " + m), max_steps=a.max_steps)
        rho, ux, uy = r.fields(lat)
        path = os.path.join(a.out, f"field_{name}.npz")
        np.savez_compressed(path, rho=rho, ux=ux, uy=uy, mask=lat.mask, in_channel=in_channel,
                            h_mm=h, origin=np.array(info["origin"]), u_mean=u_mean, tau=tau, Re=a.re,
                            inlet_x=src, outlet_x=dst, direction=1 if name == "forward" else -1)
        meta["runs"][name] = dict(dp=r.dp, steps=r.steps, seconds=round(r.seconds, 1), converged=r.converged,
                                  mass_balance=r.q_out / r.q_in, u_max=r.u_max, file=path)
        log(f"{name}: dp {r.dp:.4e}, {r.steps} steps in {r.seconds:.0f} s, "
            f"{'converged' if r.converged else 'NOT converged'}, u_max {r.u_max:.3f} -> {path}")
    if "forward" in meta["runs"] and "reverse" in meta["runs"]:
        meta["Di"] = meta["runs"]["reverse"]["dp"] / meta["runs"]["forward"]["dp"]
    with open(os.path.join(a.out, "fields.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1, default=_jsonable)
    return 0


# ---- 2. tracers ----------------------------------------------------------------------

class Field:
    """Bilinear velocity interpolation on the lattice grid, solid cells carry zero velocity."""

    def __init__(self, npz):
        self.h = float(npz["h_mm"])
        self.x0, self.y0 = (float(v) for v in npz["origin"])
        self.mask = npz["mask"]
        self.in_channel = npz["in_channel"]
        self.ux = np.nan_to_num(npz["ux"])
        self.uy = np.nan_to_num(npz["uy"])
        self.nx, self.ny = self.mask.shape
        self.u_mean = float(npz["u_mean"])
        self.direction = int(npz["direction"])
        self.inlet_x = int(npz["inlet_x"])

    def grid(self, x, y):
        return (x - self.x0) / self.h - 0.5, (y - self.y0) / self.h - 0.5

    def velocity(self, x, y):
        gx, gy = self.grid(x, y)
        gx = np.clip(gx, 0, self.nx - 1 - 1e-9)
        gy = np.clip(gy, 0, self.ny - 1 - 1e-9)
        i = np.floor(gx).astype(int)
        j = np.floor(gy).astype(int)
        fx, fy = gx - i, gy - j
        i1 = np.minimum(i + 1, self.nx - 1)
        j1 = np.minimum(j + 1, self.ny - 1)
        w00, w10, w01, w11 = (1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy
        u = w00 * self.ux[i, j] + w10 * self.ux[i1, j] + w01 * self.ux[i, j1] + w11 * self.ux[i1, j1]
        v = w00 * self.uy[i, j] + w10 * self.uy[i1, j] + w01 * self.uy[i, j1] + w11 * self.uy[i1, j1]
        return u, v

    def cell_flag(self, grid_flag, x, y):
        gx, gy = self.grid(x, y)
        i = np.clip(np.rint(gx).astype(int), 0, self.nx - 1)
        j = np.clip(np.rint(gy).astype(int), 0, self.ny - 1)
        return grid_flag[i, j]


class Walls:
    """Signed distance to the eroded fluid polygon on a fine grid, and its inward unit normal.

    Used to slide a tracer along a wall instead of refusing its step: the
    into-wall part of the displacement is removed, and if the result is still
    outside the tracer is pushed back along the normal. The exact polygon test
    (``contains_xy``) still decides whether a position is accepted.
    """

    def __init__(self, fluid, h: float):
        from scipy.ndimage import distance_transform_edt
        self.h = h
        minx, miny, maxx, maxy = fluid.bounds
        self.x0, self.y0 = minx - 4 * h, miny - 4 * h
        self.nx = int(math.ceil((maxx - minx + 8 * h) / h))
        self.ny = int(math.ceil((maxy - miny + 8 * h) / h))
        xs = self.x0 + (np.arange(self.nx) + 0.5) * h
        ys = self.y0 + (np.arange(self.ny) + 0.5) * h
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        inside = contains_xy(fluid, X.ravel(), Y.ravel()).reshape(self.nx, self.ny)
        self.sdf = np.where(inside, distance_transform_edt(inside), -distance_transform_edt(~inside)) * h
        gx, gy = np.gradient(self.sdf, h)
        norm = np.hypot(gx, gy) + 1e-12
        self.nx_f, self.ny_f = gx / norm, gy / norm

    def _ij(self, x, y):
        i = np.clip(np.rint((x - self.x0) / self.h - 0.5).astype(int), 0, self.nx - 1)
        j = np.clip(np.rint((y - self.y0) / self.h - 0.5).astype(int), 0, self.ny - 1)
        return i, j

    def normal(self, x, y):
        i, j = self._ij(x, y)
        return self.nx_f[i, j], self.ny_f[i, j]

    def depth(self, x, y):
        i, j = self._ij(x, y)
        return self.sdf[i, j]

    def slide(self, p, d, inside):
        """Positions after removing the into-wall part of d (and a push-back if needed), plus an ok mask."""
        nx, ny = self.normal(p[:, 0], p[:, 1])
        dn = d[:, 0] * nx + d[:, 1] * ny
        into = np.minimum(dn, 0.0)
        q = p + d - into[:, None] * np.stack([nx, ny], 1)
        ok = inside(q)
        if not ok.all():
            bad = ~ok
            qb = q[bad]
            dep = self.depth(qb[:, 0], qb[:, 1])
            nxb, nyb = self.normal(qb[:, 0], qb[:, 1])
            push = np.maximum(-dep, 0.0) + 0.75 * self.h
            qb = qb + push[:, None] * np.stack([nxb, nyb], 1)
            ok2 = inside(qb)
            q[bad] = np.where(ok2[:, None], qb, q[bad])
            ok[bad] = ok2
        return q, ok


def advect(field: Field, fluid, frames: int, fps: int, n_pool: int, rate: float, cross_s: float,
           plate_len: float, radius: float, substeps: int, seed: int, stuck_frames: int, logf=log):
    """Massless tracers, RK4, continuous flux-weighted seeding at the inlet column.

    ``fluid`` is the simulation polygon eroded by the tracer radius: a step that
    would leave it is slid along the wall (``Walls.slide``), else refused. A
    tracer refused for ``stuck_frames`` frames is removed (counted). Returns
    positions (F, N, 2) with NaN when dead, speed |u|/U (F, N), visible (F, N)
    (inside the plate channel, i.e. drawn), and a stats dict.
    """
    rng = np.random.default_rng(seed)
    mm_per_step = plate_len / cross_s / (field.u_mean * field.h)      # movie mm/s per lattice (cells/step)
    scale = field.h * mm_per_step                                      # lattice u -> mm per movie second
    dt = 1.0 / fps / substeps
    # inlet column: fluid cells and their parabolic profile for flux-weighted seeding
    col = field.inlet_x
    ys_cells = np.nonzero(field.mask[col])[0]
    y_lo = field.y0 + ys_cells.min() * field.h + radius
    y_hi = field.y0 + (ys_cells.max() + 1) * field.h - radius
    # seed just inside the eroded fluid region at the inlet end; exit a cell inside it at the other end
    x_lo, x_hi = field.x0 + radius, field.x0 + field.nx * field.h - radius
    if field.direction > 0:
        x_seed, x_exit = x_lo + 1.5 * field.h, x_hi - field.h
    else:
        x_seed, x_exit = x_hi - 1.5 * field.h, x_lo + field.h

    def seed_y(k):
        # rejection sampling on the parabola over the open interval
        out = []
        while len(out) < k:
            y = rng.uniform(y_lo, y_hi, size=4 * k)
            s = (y - y_lo) / (y_hi - y_lo)
            keep = rng.uniform(0, 1, size=y.size) < 4 * s * (1 - s)
            out.extend(y[keep].tolist())
        return np.array(out[:k])

    pos = np.full((n_pool, 2), np.nan)
    alive = np.zeros(n_pool, bool)
    stuck = np.zeros(n_pool, int)
    positions = np.full((frames, n_pool, 2), np.nan, np.float32)
    speed = np.zeros((frames, n_pool), np.float32)
    visible = np.zeros((frames, n_pool), bool)
    stats = dict(seeded=0, exited=0, removed_stuck=0, refused_steps=0, slid_steps=0, pool_full_skips=0,
                 max_alive=0, scale_mm_per_s_per_lattice_u=scale, mean_speed_mm_s=field.u_mean * scale)
    seed_acc = 0.0

    def rk4(p):
        x, y = p[:, 0], p[:, 1]
        k1 = np.stack(field.velocity(x, y), 1)
        k2 = np.stack(field.velocity(x + 0.5 * dt * scale * k1[:, 0], y + 0.5 * dt * scale * k1[:, 1]), 1)
        k3 = np.stack(field.velocity(x + 0.5 * dt * scale * k2[:, 0], y + 0.5 * dt * scale * k2[:, 1]), 1)
        k4 = np.stack(field.velocity(x + dt * scale * k3[:, 0], y + dt * scale * k3[:, 1]), 1)
        return dt * scale * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0

    def inside(p):
        return contains_xy(fluid, p[:, 0], p[:, 1])

    walls = Walls(fluid, 0.5 * field.h)

    for f in range(frames):
        for s in range(substeps):
            # seed
            seed_acc += rate / substeps
            k = int(seed_acc)
            if k:
                seed_acc -= k
                free = np.nonzero(~alive)[0]
                if len(free) < k:
                    stats["pool_full_skips"] += k - len(free)
                    k = len(free)
                idx = free[:k]
                pos[idx, 0] = x_seed
                pos[idx, 1] = seed_y(k)
                alive[idx] = True
                stuck[idx] = 0
                stats["seeded"] += k
            ia = np.nonzero(alive)[0]
            if len(ia) == 0:
                continue
            p = pos[ia]
            d = rk4(p)
            q = p + d
            ok = inside(q)
            if not ok.all():
                bad = ~ok
                qs, oks = walls.slide(p[bad], d[bad], inside)
                q[bad] = np.where(oks[:, None], qs, p[bad])
                stats["slid_steps"] += int(oks.sum())
                refused = bad.copy()
                refused[bad] = ~oks
                stats["refused_steps"] += int(refused.sum())
                stuck[ia[refused]] += 1
                stuck[ia[~refused]] = 0
            else:
                stuck[ia] = 0
            pos[ia] = q
            # exits and stuck removals
            gone = (q[:, 0] >= x_exit) if field.direction > 0 else (q[:, 0] <= x_exit)
            dead = stuck[ia] > stuck_frames * substeps
            stats["exited"] += int(gone.sum())
            stats["removed_stuck"] += int((dead & ~gone).sum())
            kill = ia[gone | dead]
            alive[kill] = False
            pos[kill] = np.nan
        ia = np.nonzero(alive)[0]
        stats["max_alive"] = max(stats["max_alive"], len(ia))
        positions[f, ia] = pos[ia]
        u, v = field.velocity(pos[ia, 0], pos[ia, 1])
        speed[f, ia] = np.hypot(u, v) / field.u_mean
        visible[f, ia] = field.cell_flag(field.in_channel, pos[ia, 0], pos[ia, 1])
        if f % 60 == 0 or f == frames - 1:
            logf(f"  frame {f}: {len(ia)} alive, {int(visible[f].sum())} visible, seeded {stats['seeded']}, "
                 f"exited {stats['exited']}, stuck-removed {stats['removed_stuck']}")
    return positions, speed, visible, stats


def cmd_tracers(a) -> int:
    geo = geometry(a)
    poly, _ = simulation_polygon(geo, a.ext)
    fluid = poly.buffer(-a.radius, quad_segs=8)
    plate_len = geo.size_mm[0]
    meta = dict(fps=a.fps, frames=a.frames, n_pool=a.n, rate_per_frame=a.rate, cross_s=a.cross_s,
                radius_mm=a.radius, substeps=a.substeps, plate_mm=list(geo.size_mm), directions={})
    rng = np.random.default_rng(a.seed + 1)
    p = geo.params
    z = rng.uniform(p.floor_mm + a.radius + 0.1, p.height_mm - a.radius - 0.1, size=a.n)
    for name in DIRECTIONS:
        path = os.path.join(a.out, f"field_{name}.npz")
        if not os.path.exists(path):
            log(f"missing {path}: run `fields` first")
            return 2
        field = Field(np.load(path))
        log(f"{name}: advecting {a.n} tracers for {a.frames} frames at {a.fps} fps "
            f"(mean speed {plate_len / a.cross_s:.1f} mm/s)")
        t0 = time.perf_counter()
        positions, speed, visible, stats = advect(field, fluid, a.frames, a.fps, a.n, a.rate, a.cross_s,
                                                  plate_len, a.radius, a.substeps, a.seed, a.stuck_frames)
        stats["seconds"] = round(time.perf_counter() - t0, 1)
        # leak check against the exact polygon: every recorded position must be inside the fluid region
        flat = positions.reshape(-1, 2)
        have = ~np.isnan(flat[:, 0])
        leaks = int((~contains_xy(poly, flat[have, 0], flat[have, 1])).sum())
        stats["positions_recorded"] = int(have.sum())
        stats["outside_channel_polygon"] = leaks
        out = os.path.join(a.out, f"frames_{name}.npz")
        np.savez_compressed(out, positions=positions, speed=speed, visible=visible, z=z.astype(np.float32),
                            fps=a.fps, direction=field.direction)
        meta["directions"][name] = dict(file=out, **stats)
        log(f"{name}: {stats['seconds']} s, max alive {stats['max_alive']}, seeded {stats['seeded']}, "
            f"exited {stats['exited']}, stuck removed {stats['removed_stuck']}, refused steps "
            f"{stats['refused_steps']}, slides {stats['slid_steps']}, pool-full skips {stats['pool_full_skips']}, "
            f"LEAKS {leaks} -> {out}")
    with open(os.path.join(a.out, "frames.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1, default=_jsonable)
    return 0


# ---- 3. render -----------------------------------------------------------------------

def cmd_render(a) -> int:
    blender = a.blender or BLENDER
    if not os.path.exists(blender):
        log(f"blender not found at {blender} (set BLENDER_EXE)")
        return 2
    job = os.path.join(PARTS_DIR, a.name)
    out = a.movie or os.path.join(job, f"{a.name}_flow.mp4")
    cmd = [blender, "-b", "--factory-startup", "-P", os.path.join(ROOT, "tools", "tracer_blender.py"), "--",
           "--stl", os.path.join(job, f"{a.name}.stl"), "--lid", os.path.join(job, f"{a.name}_lid.stl"),
           "--forward", os.path.join(a.out, "frames_forward.npz"), "--reverse", os.path.join(a.out, "frames_reverse.npz"),
           "--fields", os.path.join(a.out, "fields.json"), "--out", out, "--png-dir", a.out,
           "--title-frames", str(a.title_frames),
           "--samples", str(a.samples), "--resolution", a.resolution]
    if a.test_frame:
        cmd += ["--test-frame", a.test_frame]
    if a.max_frames:
        cmd += ["--max-frames", str(a.max_frames)]
    log("running: " + " ".join(f'"{c}"' if " " in c else c for c in cmd))
    t0 = time.perf_counter()
    rc = subprocess.call(cmd)
    log(f"blender exit {rc} after {time.perf_counter() - t0:.0f} s")
    if rc == 0 and not a.test_frame:
        with open(os.path.join(a.out, "render.json"), "w", encoding="utf-8") as f:
            json.dump(dict(movie=out, render_seconds=round(time.perf_counter() - t0, 1), command=cmd), f, indent=1)
    return rc


def cmd_all(a) -> int:
    for fn in (cmd_fields, cmd_tracers, cmd_render):
        rc = fn(a)
        if rc:
            return rc
    return 0


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(type(o))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("fields", "tracers", "render", "all"))
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "movie"))
    ap.add_argument("--params", help="ValveParams JSON (default: baseline)")
    ap.add_argument("--name", default="tesla_valve", help="job folder under the parts dir")
    # fields
    ap.add_argument("--re", type=float, default=200.0)
    ap.add_argument("--w-lat", type=int, default=20)
    ap.add_argument("--ext", type=float, default=5.0)
    ap.add_argument("--max-steps", type=int, default=400000)
    # tracers
    ap.add_argument("--frames", type=int, default=360, help="frames per direction")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--n", type=int, default=5000, help="tracer pool size")
    ap.add_argument("--rate", type=float, default=12.0, help="tracers seeded per frame")
    ap.add_argument("--cross-s", type=float, default=8.0, help="movie seconds for the mean speed to cross the plate")
    ap.add_argument("--radius", type=float, default=0.3, help="tracer sphere radius, mm (also the wall clearance)")
    ap.add_argument("--substeps", type=int, default=6)
    ap.add_argument("--stuck-frames", type=int, default=45, help="remove a tracer refused for this many frames")
    ap.add_argument("--seed", type=int, default=7)
    # render
    ap.add_argument("--blender", help="blender.exe (default BLENDER_EXE or Blender 4.3)")
    ap.add_argument("--movie", help="output mp4 (default <parts>/<name>/<name>_flow.mp4)")
    ap.add_argument("--title-frames", type=int, default=45)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--resolution", default="1920x1080")
    ap.add_argument("--test-frame", default=None, metavar="N[,N...]",
                    help="render these frames to PNGs in --out instead of the movie")
    ap.add_argument("--max-frames", type=int, default=0, help="debug: render only the first N frames")
    a = ap.parse_args(argv)
    return dict(fields=cmd_fields, tracers=cmd_tracers, render=cmd_render, all=cmd_all)[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
