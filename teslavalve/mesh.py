"""Extrude a ValveGeometry into one closed triangle mesh and write STL and an OpenSCAD twin.

No CSG: the solid's faces are assembled by hand from the 2D rings, so every
ring is shared verbatim between the faces that meet on it and the result is
watertight by construction. The faces are

    bottom      plate minus bolt holes minus port bores           z = 0
    floor       channel minus port bores                          z = floor
    top         plate minus bolt holes minus channel, plus islands z = floor + depth
    outer side  plate boundary                                    0 .. H
    bolt bores  bolt circles                                      0 .. H
    channel     channel exterior and island rings                 floor .. H
    port bores  port circles                                      0 .. floor

The mesh is checked (watertight, consistent winding, positive volume, volume
against the analytic value) before anything is written.
"""
from __future__ import annotations

import math

import numpy as np
import trimesh
from shapely.geometry import Polygon

from .geometry import ValveGeometry, GeometryError, polygon_rings


class MeshError(RuntimeError):
    pass


def _circle(pt, d, n):
    t = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
    return np.column_stack([pt.x + d / 2 * np.cos(t), pt.y + d / 2 * np.sin(t)])


def _cap(poly_rings: list, z: float, up: bool):
    """Triangulate a polygon given as open rings (exterior first) at height z."""
    shell = poly_rings[0]
    holes = poly_rings[1:]
    poly = Polygon(shell, holes)
    if not poly.is_valid:
        raise MeshError("cap polygon invalid: " + poly.is_valid_reason if hasattr(poly, "is_valid_reason") else "cap polygon invalid")
    v2, f = _triangulate(poly)
    v = np.column_stack([v2, np.full(len(v2), z)])
    if not up:
        f = f[:, ::-1]
    return v, f


def _triangulate(poly: Polygon):
    """CCW triangles of a polygon with holes, using only its own vertices.

    GEOS's constrained Delaunay triangulation (shapely >= 2.1) is robust for
    polygons with holes; earcut (the fallback) emits overlapping slivers on
    some of the offset geometries.
    """
    import shapely
    if hasattr(shapely, "constrained_delaunay_triangles"):
        tris = shapely.constrained_delaunay_triangles(poly)
        coords = np.vstack([np.asarray(t.exterior.coords)[:3, :2] for t in tris.geoms])
        # map every triangle corner back onto the polygon's own vertices, bit for bit,
        # so the caps share vertices exactly with the side walls built from the same rings
        v2 = np.vstack([np.asarray(poly.exterior.coords)[:-1, :2]]
                       + [np.asarray(r.coords)[:-1, :2] for r in poly.interiors])
        index = {tuple(np.round(xy, 9)): i for i, xy in enumerate(v2)}
        extra = []
        f = np.empty(len(coords), dtype=np.int64)
        for k, xy in enumerate(coords):
            key = tuple(np.round(xy, 9))
            if key not in index:
                index[key] = len(v2) + len(extra)
                extra.append(xy)
            f[k] = index[key]
        if extra:
            v2 = np.vstack([v2, np.array(extra)])
        f = f.reshape(-1, 3)
    else:
        v2, f = trimesh.creation.triangulate_polygon(poly, engine="earcut")
        f = _fix_degenerate(v2, np.asarray(f))
    a, b, c = v2[f[:, 0]], v2[f[:, 1]], v2[f[:, 2]]
    cross = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    f = f.copy()
    f[cross < 0] = f[cross < 0][:, ::-1]
    return v2, f


def _fix_degenerate(v2: np.ndarray, f: np.ndarray, sin_tol: float = 1e-7) -> np.ndarray:
    """Repair zero-area ears from earcut (three collinear ring vertices).

    Dropping such a face leaves its three edges unshared, so the mesh is no
    longer topologically closed. Instead the face is removed and the face on
    the other side of its long edge is split at the middle vertex, which puts
    the two short edges back in use.
    """
    f = f.copy()
    for _ in range(1000):
        a, b, c = v2[f[:, 0]], v2[f[:, 1]], v2[f[:, 2]]
        area2 = np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
        scale = np.maximum(np.linalg.norm(b - a, axis=1) * np.linalg.norm(c - a, axis=1), 1e-300)
        bad = np.nonzero(area2 / scale < sin_tol)[0]
        if len(bad) == 0:
            return f
        tri = f[bad[0]]
        pts = v2[tri]
        axis = int(np.argmax(pts.max(axis=0) - pts.min(axis=0)))
        e1, m, e2 = tri[np.argsort(pts[:, axis])]
        f = np.delete(f, bad[0], axis=0)
        js = np.nonzero(np.any(f == e1, axis=1) & np.any(f == e2, axis=1))[0]
        if len(js) == 0:
            continue
        face = f[js[0]]
        f1 = face.copy()
        f1[f1 == e2] = m
        f2 = face.copy()
        f2[f2 == e1] = m
        f = np.vstack([np.delete(f, js[0], axis=0), f1[None, :], f2[None, :]])
    raise MeshError("could not repair degenerate triangles in a cap")


def _side(ring: np.ndarray, z0: float, z1: float, outward: bool):
    """Quads along an open ring between two heights, split into triangles."""
    n = len(ring)
    lo = np.column_stack([ring, np.full(n, z0)])
    hi = np.column_stack([ring, np.full(n, z1)])
    v = np.vstack([lo, hi])
    i = np.arange(n)
    j = (i + 1) % n
    # ring is CCW when seen from +z; (i, j, j+n) then faces outward
    f1 = np.column_stack([i, j, j + n])
    f2 = np.column_stack([i, j + n, i + n])
    f = np.vstack([f1, f2])
    if not outward:
        f = f[:, ::-1]
    return v, f


def _ccw(ring: np.ndarray) -> np.ndarray:
    x, y = ring[:, 0], ring[:, 1]
    area2 = np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))
    return ring if area2 > 0 else ring[::-1]


def build_mesh(geo: ValveGeometry, circle_segments: int = 48) -> trimesh.Trimesh:
    p = geo.params
    H, F = p.height_mm, p.floor_mm
    plate = _ccw(polygon_rings(geo.plate)[0])
    ch = polygon_rings(geo.channel)
    ch_ext = _ccw(ch[0])
    islands = [_ccw(r) for r in ch[1:]]
    bolts = [_ccw(_circle(b, p.bolt_hole_d_mm, circle_segments)) for b in geo.bolts]
    ports = [_ccw(_circle(pt, p.port_d_mm, circle_segments)) for pt in geo.ports]

    parts = []
    parts.append(_cap([plate] + bolts + ports, 0.0, up=False))          # bottom
    parts.append(_cap([ch_ext] + islands + ports, F, up=True))          # channel floor
    parts.append(_cap([plate] + bolts + [ch_ext], H, up=True))          # top of the walls
    for isl in islands:
        parts.append(_cap([isl], H, up=True))                           # island tops
    parts.append(_side(plate, 0.0, H, outward=True))                    # outer side
    for b in bolts:
        parts.append(_side(b, 0.0, H, outward=False))                   # bolt bores
    parts.append(_side(ch_ext, F, H, outward=False))                    # channel outer wall (faces into the channel)
    for isl in islands:
        parts.append(_side(isl, F, H, outward=True))                    # island sides (face into the channel)
    for q in ports:
        parts.append(_side(q, 0.0, F, outward=False))                   # port bores

    vs, fs, off = [], [], 0
    for v, f in parts:
        vs.append(v)
        fs.append(np.asarray(f) + off)
        off += len(v)
    mesh = trimesh.Trimesh(np.vstack(vs), np.vstack(fs), process=True)
    mesh.merge_vertices(digits_vertex=6)
    mesh.remove_unreferenced_vertices()
    mesh.update_faces(mesh.nondegenerate_faces())
    check_mesh(mesh, geo)
    return mesh


def check_mesh(mesh: trimesh.Trimesh, geo: ValveGeometry, tol: float = 1e-3) -> dict:
    problems = []
    if not mesh.is_watertight:
        problems.append("not watertight")
    if not mesh.is_winding_consistent:
        problems.append("winding inconsistent")
    if mesh.is_watertight and mesh.is_winding_consistent and mesh.volume <= 0:
        problems.append("negative volume (inside out)")
    expected = geo.solid_volume_mm3()
    rel = abs(mesh.volume - expected) / expected if expected else 1.0
    if rel > tol:
        problems.append(f"volume {mesh.volume:.1f} differs from analytic {expected:.1f} mm3 by {100 * rel:.2f}%")
    if problems:
        raise MeshError("; ".join(problems))
    return {"watertight": True, "volume_mm3": float(mesh.volume), "expected_mm3": float(expected),
            "facets": int(len(mesh.faces)), "euler_number": int(mesh.euler_number)}


def build_lid(geo: ValveGeometry, thickness_mm: float = 3.0, circle_segments: int = 48) -> trimesh.Trimesh:
    """A flat lid with the same bolt pattern, for printing when acrylic is not to hand."""
    p = geo.params
    plate = _ccw(polygon_rings(geo.plate)[0])
    bolts = [_ccw(_circle(b, p.bolt_hole_d_mm, circle_segments)) for b in geo.bolts]
    parts = [_cap([plate] + bolts, 0.0, up=False), _cap([plate] + bolts, thickness_mm, up=True),
             _side(plate, 0.0, thickness_mm, outward=True)]
    parts += [_side(b, 0.0, thickness_mm, outward=False) for b in bolts]
    vs, fs, off = [], [], 0
    for v, f in parts:
        vs.append(v)
        fs.append(np.asarray(f) + off)
        off += len(v)
    mesh = trimesh.Trimesh(np.vstack(vs), np.vstack(fs), process=True)
    mesh.merge_vertices(digits_vertex=6)
    mesh.remove_unreferenced_vertices()
    if not (mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0):
        raise MeshError("lid mesh is not a closed solid")
    return mesh


def write_stl(mesh: trimesh.Trimesh, path: str) -> None:
    mesh.export(path, file_type="stl")


def scad_twin(geo: ValveGeometry, stl_name: str) -> str:
    """OpenSCAD text with the same polygons, for Edwin's `preview`. Not the file Edwin slices."""
    p = geo.params
    rings = polygon_rings(geo.channel)
    pts, paths, k = [], [], 0
    for r in rings:
        paths.append(list(range(k, k + len(r))))
        pts += [[round(float(x), 4), round(float(y), 4)] for x, y in r]
        k += len(r)
    W, Hp, _ = geo.size_mm
    fmt = lambda xy: f"[{xy[0]:.4f}, {xy[1]:.4f}]"
    lines = [
        "// tesla_valve twin: the same 2D geometry as tesla_valve.stl, for preview only.",
        "// Generated by D:/Source/TeslaValve (teslavalve.mesh.scad_twin); do not edit by hand.",
        f"// Edwin slices {stl_name}, which Python writes directly. Bottom face on the bed.",
        "include <../StandardSizes.scad>",
        f"plate_mm = [{W:.4f}, {Hp:.4f}];",
        f"floor_mm = {p.floor_mm};",
        f"depth_mm = {p.channel_depth_mm};",
        f"port_d_mm = {p.port_d_mm};",
        f"bolt_d_mm = {p.bolt_hole_d_mm}; // M3HoleDiameter",
        "ports = [" + ", ".join(fmt((q.x, q.y)) for q in geo.ports) + "];",
        "bolts = [" + ", ".join(fmt((b.x, b.y)) for b in geo.bolts) + "];",
        "channel_points = [" + ", ".join(f"[{x}, {y}]" for x, y in pts) + "];",
        "channel_paths = [" + ", ".join("[" + ", ".join(map(str, pa)) + "]" for pa in paths) + "];",
        "",
        "module channel() polygon(points=channel_points, paths=channel_paths);",
        "",
        "difference() {",
        "  cube([plate_mm[0], plate_mm[1], floor_mm + depth_mm]);",
        "  translate([0, 0, floor_mm]) linear_extrude(depth_mm + 2) channel();",
        "  for (q = ports) translate([q[0], q[1], -1]) cylinder(d=port_d_mm, h=floor_mm + 2, $fn=64);",
        "  for (b = bolts) translate([b[0], b[1], -1]) cylinder(d=bolt_d_mm, h=floor_mm + depth_mm + 2, $fn=64);",
        "}",
        "",
    ]
    return "\n".join(lines)
