"""Parameterised 2D Tesla valve (T45-R loop style) with print constraints baked in.

The valve is a straight main channel along +x (forward flow is +x) with
``n_stages`` return loops. Each loop leaves the main channel at junction ``a``
heading back-and-up at ``loop_angle_deg`` from the channel axis, turns through
180 degrees on an arc of centreline radius ``arc_radius_mm``, and comes back
down to rejoin the main channel at junction ``b = a + 2 R / sin(angle)``.
Forward flow (+x) sees both loop mouths leaning away from it and runs on
straight; reverse flow (-x) enters the loop at ``b`` and is turned around to
meet itself head on at ``a``.

Everything here is 2D (shapely). ``mesh.py`` extrudes it; the solver rasterises
it; both use the same ``ValveGeometry`` so the simulated part is the printed
part. Units are millimetres.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields

import numpy as np
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.ops import unary_union

# Hard print limits for PLA on the ToolChanger's 0.4 mm nozzle (0.45 mm lines,
# three perimeters). ``ValveParams.wall_mm`` may ask for more, never less.
MIN_WALL_MM = 1.2
MIN_CHANNEL_MM = 2.0
BED_MM = (300.0, 200.0, 300.0)


class GeometryError(ValueError):
    """A parameter set that cannot be printed or does not form a valve."""


@dataclass
class ValveParams:
    n_stages: int = 4
    channel_w_mm: float = 3.0
    loop_angle_deg: float = 45.0
    arc_radius_mm: float = 4.5      # centreline radius of the 180 degree return arc
    leg_mm: float = 6.0             # straight leg from the main channel to the arc
    stage_pitch_mm: float = 24.0    # junction a to junction a of the next stage
    alternate: bool = True          # loops on alternating sides of the main channel
    wall_mm: float = 1.6            # thinnest wall allowed anywhere (>= MIN_WALL_MM)
    channel_depth_mm: float = 4.0
    floor_mm: float = 2.0
    rim_mm: float = 7.0             # plate margin around the channel's bounding box
    lead_mm: float = 12.0           # straight channel before the first and after the last junction
    port_d_mm: float = 4.2          # vertical port bore through the floor (4 mm OD tube + 2 x looseTol)
    port_well_d_mm: float = 6.0     # round well in the channel floor at each end, around the bore
    bolt_hole_d_mm: float = 3.1     # M3HoleDiameter from StandardSizes.scad
    bolt_pitch_max_mm: float = 45.0  # lid bolts at most this far apart along an edge
    quad_segs: int = 12             # shapely buffer segments per quarter circle
    throat_w_mm: float = 0.0        # 0 = none; else the direct path between a stage's junctions
                                    # is narrowed to this width from the island side, 45 deg tapers
    offset_mm: float = 0.0          # 0 = straight main; else after each junction b the main channel
                                    # jogs this far to the side away from the loop and comes back
                                    # before the next junction, so reverse flow reaches b with its
                                    # momentum pointing into the loop mouth

    @classmethod
    def from_dict(cls, d: dict) -> "ValveParams":
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise GeometryError(f"unknown parameters: {sorted(unknown)}")
        p = cls(**d)
        p.n_stages = int(p.n_stages)
        p.alternate = bool(p.alternate)
        p.quad_segs = int(p.quad_segs)
        return p

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def height_mm(self) -> float:
        return self.floor_mm + self.channel_depth_mm


@dataclass
class ValveGeometry:
    """The 2D layout, plate corner at the origin, main channel along +x."""

    params: ValveParams
    plate: Polygon                 # outer plate rectangle
    channel: Polygon               # the fluid region: one polygon, one hole per stage (the islands)
    ports: list                    # [Point, Point] bore centres (inlet, outlet)
    bolts: list                    # [Point, ...] lid bolt centres
    junctions: list                # [(a_x, b_x, side), ...] per stage
    centrelines: list              # LineStrings: main channel then one per loop (for figures)
    notes: dict = field(default_factory=dict)

    @property
    def size_mm(self) -> tuple:
        minx, miny, maxx, maxy = self.plate.bounds
        return (maxx - minx, maxy - miny, self.params.height_mm)

    def solid_volume_mm3(self) -> float:
        """Analytic volume of the printed part, for checking the mesh."""
        p = self.params
        bolt_area = sum(math.pi * (p.bolt_hole_d_mm / 2) ** 2 for _ in self.bolts)
        port_area = sum(math.pi * (p.port_d_mm / 2) ** 2 for _ in self.ports)
        return ((self.plate.area - bolt_area) * p.height_mm
                - self.channel.area * p.channel_depth_mm
                - port_area * p.floor_mm)

    def summary(self) -> dict:
        p = self.params
        w, h, z = self.size_mm
        return {
            "plate_mm": [round(w, 2), round(h, 2), round(z, 2)],
            "channel_length_mm": round(sum(c.length for c in self.centrelines), 1),
            "main_channel_mm": round(self.centrelines[0].length, 1),
            "channel_area_mm2": round(self.channel.area, 1),
            "islands": len(self.channel.interiors),
            "stages": p.n_stages,
            "junctions_x_mm": [[round(a, 2), round(b, 2), s] for a, b, s in self.junctions],
            "bolts": len(self.bolts),
            "min_wall_mm": self.notes.get("min_wall_mm"),
            "throat_w_mm": p.throat_w_mm,
            "offset_mm": p.offset_mm,
            "solid_volume_cm3": round(self.solid_volume_mm3() / 1000, 2),
        }


# ---- construction ----------------------------------------------------------------

def _loop_centreline(a: float, side: int, p: ValveParams, n_arc: int = 24) -> LineString:
    """Centreline of one return loop starting at (a, 0) on the main channel."""
    al = math.radians(p.loop_angle_deg)
    R, l = p.arc_radius_mm, p.leg_mm
    s = side
    start = np.array([a, 0.0])
    leg_dir = np.array([-math.cos(al), s * math.sin(al)])
    E = start + l * leg_dir                               # end of the first leg
    perp = np.array([math.sin(al), s * math.cos(al)])      # towards the arc centre
    C = E + R * perp
    phi0 = math.atan2(-s * math.cos(al), -math.sin(al))    # angle of E about C
    pts = [start, E]
    for t in np.linspace(0.0, math.pi, n_arc + 1)[1:]:
        phi = phi0 - s * t                                 # clockwise for side +1
        pts.append(C + R * np.array([math.cos(phi), math.sin(phi)]))
    b = a + 2.0 * R / math.sin(al)
    pts.append(np.array([b, 0.0]))
    return LineString(pts)


def _leg_clearance(p: ValveParams, o: float) -> float:
    """How far before the next junction a jog on that junction's loop side must be back on axis.

    The next loop's first leg leaves its junction backwards at loop_angle; at
    distance t before the junction its near edge is t tan(al) - (w/2)/cos(al)
    off the axis. The jog channel edge is |y| + w/2 and must stay wall_mm away,
    checked at the end (y = 0) and the start (|y| = o) of the 45 degree ramp up.
    """
    al = math.radians(p.loop_angle_deg)
    w2 = p.channel_w_mm / 2.0
    base = p.wall_mm + w2 + w2 / math.cos(al)
    t_end = base / math.tan(al)
    t_start = (base + o) / math.tan(al)
    return max(t_end, t_start - o) + 0.1


def _main_centreline(junctions: list, p: ValveParams, L: float) -> LineString:
    """Main channel centreline from the inlet port to the outlet port, with the offset jogs."""
    pts = [(0.0, 0.0)]
    o = p.offset_mm
    m = 0.5 * p.channel_w_mm                      # straight run kept on each side of a junction
    for k, (a, b, s) in enumerate(junctions):
        pts += [(a, 0.0), (b, 0.0)]
        if o <= 0.0:
            continue
        if k + 1 < len(junctions):
            a_next, _, s_next = junctions[k + 1]
            x_end = a_next - (_leg_clearance(p, o) if s_next == -s else m)
        else:
            x_end = L - p.port_well_d_mm / 2.0 - p.wall_mm
        x0 = b + m
        x1 = x0 + o
        x2 = x_end - o
        if x2 < x1:
            raise GeometryError(f"offset_mm {o} does not fit after junction {k} (needs {x1 - x2:.1f} mm more "
                                f"between stages; raise stage_pitch_mm or lead_mm, or lower offset_mm)")
        pts += [(x0, 0.0), (x1, -s * o), (x2, -s * o), (x_end, 0.0)]
    pts.append((L, 0.0))
    return LineString(pts)


def _throat_polygon(a: float, b: float, s: int, p: ValveParams) -> Polygon:
    """Wall material added to the island side of the direct path a..b, leaving throat_w_mm of channel."""
    w = p.channel_w_mm
    d = w - p.throat_w_mm
    al = math.radians(p.loop_angle_deg)
    c = (w / 2.0) * math.tan(al / 2.0) + p.wall_mm   # past the mouth corner and its rounding
    x1, x2 = a + c, b - c
    if x2 - x1 - 2.0 * d <= p.wall_mm:
        raise GeometryError(f"throat_w_mm {p.throat_w_mm}: no room between the junctions {b - a:.1f} mm apart "
                            f"(raise arc_radius_mm or throat_w_mm)")
    y_edge = s * w / 2.0
    y_in = s * (w / 2.0 - d)
    y_out = s * (w / 2.0 + p.wall_mm)             # overlap into the island so the pieces fuse
    return Polygon([(x1, y_out), (x2, y_out), (x2, y_edge), (x2 - d, y_in), (x1 + d, y_in), (x1, y_edge)])


def _bolt_points(plate: Polygon, p: ValveParams) -> list:
    minx, miny, maxx, maxy = plate.bounds
    inset = p.rim_mm / 2.0
    x0, x1, y0, y1 = minx + inset, maxx - inset, miny + inset, maxy - inset

    def spread(lo, hi):
        n = max(1, math.ceil((hi - lo) / p.bolt_pitch_max_mm))
        return list(np.linspace(lo, hi, n + 1))

    pts = set()
    for x in spread(x0, x1):
        pts.add((round(x, 6), round(y0, 6)))
        pts.add((round(x, 6), round(y1, 6)))
    for y in spread(y0, y1):
        pts.add((round(x0, 6), round(y, 6)))
        pts.add((round(x1, 6), round(y, 6)))
    return [Point(xy) for xy in sorted(pts)]


def build(params: ValveParams | dict | None = None) -> ValveGeometry:
    """Parameters to a validated 2D layout. Raises GeometryError when unprintable."""
    p = params if isinstance(params, ValveParams) else ValveParams.from_dict(params or {})
    _check_params(p)

    al = math.radians(p.loop_angle_deg)
    span = 2.0 * p.arc_radius_mm / math.sin(al)            # junction a to junction b
    junctions = []
    for k in range(p.n_stages):
        a = p.lead_mm + k * p.stage_pitch_mm
        side = -1 if (p.alternate and k % 2) else 1
        junctions.append((a, a + span, side))
    L = (junctions[-1][1] if junctions else 0.0) + p.lead_mm   # outlet port centre

    main = _main_centreline(junctions, p, L)
    loops = [_loop_centreline(a, s, p) for a, _, s in junctions]
    w2 = p.channel_w_mm / 2.0
    parts = [main.buffer(w2, quad_segs=p.quad_segs)]
    parts += [c.buffer(w2, quad_segs=p.quad_segs) for c in loops]
    # Loops must stay clear of each other (outside the main channel) by a wall.
    strip = LineString([(0.0, 0.0), (L, 0.0)]).buffer(w2 + 1e-6, cap_style="flat")
    arms = [lp.difference(strip) for lp in parts[1:]]
    for i in range(len(arms)):
        for j in range(i + 1, len(arms)):
            gap = arms[i].distance(arms[j])
            if gap < p.wall_mm:
                raise GeometryError(f"loops {i} and {j} are {gap:.2f} mm apart, under wall {p.wall_mm} mm "
                                    f"(stage_pitch_mm {p.stage_pitch_mm} too small for arc radius {p.arc_radius_mm})")
    ports = [Point(0.0, 0.0), Point(L, 0.0)]
    parts += [pt.buffer(p.port_well_d_mm / 2.0, quad_segs=p.quad_segs * 2) for pt in ports]
    raw = unary_union(parts)
    if p.throat_w_mm > 0.0 and junctions:
        raw = raw.difference(unary_union([_throat_polygon(a, b, s, p) for a, b, s in junctions]))
    if not isinstance(raw, Polygon):
        raise GeometryError("channel pieces do not join into one region")

    # Printability filter: drop any wall feature thinner than wall_mm (the acute
    # wedges at the junctions) by a morphological opening of the wall region,
    # then take the channel as what is left. The solver and the mesh both use
    # this filtered channel.
    r = max(p.wall_mm, MIN_WALL_MM) / 2.0
    big = box(*_expand(raw.bounds, 10.0 * p.rim_mm))
    walls = big.difference(raw)
    walls_open = walls.buffer(-r, quad_segs=p.quad_segs).buffer(r, quad_segs=p.quad_segs)
    seed = raw.representative_point()
    channel = _as_single_polygon([x for x in _pieces(big.difference(walls_open)) if x.contains(seed)])
    channel = _simplify_keep_topology(channel, 0.005)

    # Plate around the filtered channel, corner at the origin.
    minx, miny, maxx, maxy = channel.bounds
    dx, dy = -(minx - p.rim_mm), -(miny - p.rim_mm)
    channel = _translate(channel, dx, dy)
    ports = [Point(pt.x + dx, pt.y + dy) for pt in ports]
    loops = [_translate(c, dx, dy) for c in loops]
    main = _translate(main, dx, dy)
    junctions = [(a + dx, b + dx, s) for a, b, s in junctions]
    W, H = (maxx - minx) + 2 * p.rim_mm, (maxy - miny) + 2 * p.rim_mm
    plate = box(0.0, 0.0, W, H)
    bolts = _bolt_points(plate, p)

    geo = ValveGeometry(p, plate, channel, ports, bolts, junctions, [main] + loops)
    _validate(geo)
    return geo


# ---- checks ------------------------------------------------------------------------

def _check_params(p: ValveParams) -> None:
    if p.n_stages < 0:
        raise GeometryError("n_stages must be >= 0")
    if p.channel_w_mm < MIN_CHANNEL_MM:
        raise GeometryError(f"channel {p.channel_w_mm} mm is under the {MIN_CHANNEL_MM} mm print minimum")
    if p.wall_mm < MIN_WALL_MM:
        raise GeometryError(f"wall {p.wall_mm} mm is under the {MIN_WALL_MM} mm print minimum")
    if not 10.0 <= p.loop_angle_deg <= 80.0:
        raise GeometryError("loop_angle_deg must be between 10 and 80")
    if 2 * p.arc_radius_mm - p.channel_w_mm < p.wall_mm:
        raise GeometryError(
            f"arc radius {p.arc_radius_mm} mm leaves {2 * p.arc_radius_mm - p.channel_w_mm:.2f} mm "
            f"between the loop legs, under wall {p.wall_mm} mm")
    if p.leg_mm < 0:
        raise GeometryError("leg_mm must be >= 0")
    if p.floor_mm < 1.0:
        raise GeometryError("floor under 1 mm")
    if p.channel_depth_mm < 1.0:
        raise GeometryError("channel depth under 1 mm")
    if p.port_well_d_mm < p.port_d_mm + 0.2:
        raise GeometryError("port well must be wider than the port bore")
    if p.rim_mm < p.bolt_hole_d_mm + 2 * p.wall_mm:
        raise GeometryError(f"rim {p.rim_mm} mm too narrow for a {p.bolt_hole_d_mm} mm bolt hole with {p.wall_mm} mm walls")
    if p.throat_w_mm < 0 or (p.throat_w_mm > 0 and not MIN_CHANNEL_MM <= p.throat_w_mm <= p.channel_w_mm):
        raise GeometryError(f"throat_w_mm {p.throat_w_mm} must be 0 (none) or between {MIN_CHANNEL_MM} mm "
                            f"(print minimum) and the channel width {p.channel_w_mm} mm")
    if p.offset_mm < 0:
        raise GeometryError("offset_mm must be >= 0")


def _validate(geo: ValveGeometry) -> None:
    p = geo.params
    W, H, Z = geo.size_mm
    if W > BED_MM[0] or H > BED_MM[1] or Z > BED_MM[2]:
        raise GeometryError(f"plate {W:.1f} x {H:.1f} x {Z:.1f} mm exceeds the {BED_MM} mm bed")
    n_islands = len(geo.channel.interiors)
    if n_islands != p.n_stages:
        raise GeometryError(f"{n_islands} islands for {p.n_stages} stages: loops merged or vanished "
                            f"(pitch {p.stage_pitch_mm} mm too small, or offset_mm {p.offset_mm} into the next loop?)")
    # Every wall at least wall_mm thick: eroding the wall region by wall_mm/2
    # must neither split nor delete any piece (outer wall + one per island).
    walls = geo.plate.difference(geo.channel)
    pieces = _pieces(walls)
    eroded = _pieces(walls.buffer(-p.wall_mm / 2.0 * 0.999))
    if len(pieces) != n_islands + 1 or len(eroded) != len(pieces):
        raise GeometryError(f"a wall is thinner than {p.wall_mm} mm (pieces {len(pieces)} -> {len(eroded)} after erosion)")
    # Bolts clear of the channel and inside the plate.
    for b in geo.bolts:
        hole = b.buffer(p.bolt_hole_d_mm / 2.0)
        if geo.channel.distance(hole) < p.wall_mm - 1e-6:
            raise GeometryError(f"bolt at ({b.x:.1f}, {b.y:.1f}) within {p.wall_mm} mm of the channel")
        if not geo.plate.buffer(-p.wall_mm + 1e-6).contains(hole):
            raise GeometryError(f"bolt at ({b.x:.1f}, {b.y:.1f}) too close to the plate edge")
    # Port bores open into the channel, through the floor only.
    for pt in geo.ports:
        bore = pt.buffer(p.port_d_mm / 2.0)
        if not geo.channel.contains(bore):
            raise GeometryError("a port bore is not inside the channel")
    geo.notes["min_wall_mm"] = round(_min_wall(walls, p), 2)


def _min_wall(walls, p: ValveParams) -> float:
    """Largest erosion radius that keeps every wall piece, times two (bisection)."""
    n = len(_pieces(walls))
    lo, hi = 0.0, 0.5 * max(p.rim_mm, 2 * p.arc_radius_mm, p.stage_pitch_mm)
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        if len(_pieces(walls.buffer(-mid))) == n:
            lo = mid
        else:
            hi = mid
    return 2.0 * lo


# ---- helpers -----------------------------------------------------------------------

def _expand(bounds, m):
    minx, miny, maxx, maxy = bounds
    return (minx - m, miny - m, maxx + m, maxy + m)


def _pieces(g) -> list:
    if g.is_empty:
        return []
    if isinstance(g, Polygon):
        return [g]
    if isinstance(g, MultiPolygon):
        return list(g.geoms)
    return [x for x in getattr(g, "geoms", []) if isinstance(x, Polygon)]


def _as_single_polygon(g) -> Polygon:
    pieces = [x for x in (g if isinstance(g, list) else _pieces(g)) if x.area > 1e-6]
    if len(pieces) != 1:
        raise GeometryError(f"channel is {len(pieces)} regions, expected one")
    return pieces[0]


def _simplify_keep_topology(poly: Polygon, tol: float) -> Polygon:
    s = poly.simplify(tol, preserve_topology=True)
    if not isinstance(s, Polygon) or len(s.interiors) != len(poly.interiors):
        return poly
    return s


def _translate(g, dx, dy):
    from shapely import affinity
    return affinity.translate(g, dx, dy)


def polygon_rings(poly: Polygon) -> list:
    """Open rings (no closing point) as float arrays: exterior first, then holes."""
    rings = [np.asarray(poly.exterior.coords)[:-1, :2]]
    rings += [np.asarray(r.coords)[:-1, :2] for r in poly.interiors]
    return rings


def rasterise(geo: ValveGeometry, cells_per_mm: float, pad_mm: float = 0.0):
    """Boolean fluid mask of the channel on a square grid (True = fluid), with the grid origin.

    Cell centres are sampled; ``pad_mm`` adds empty rows and columns around the
    plate. Used by the solver and by the figures.
    """
    from shapely import contains_xy
    minx, miny, maxx, maxy = geo.plate.bounds
    x0, y0 = minx - pad_mm, miny - pad_mm
    nx = int(round((maxx - minx + 2 * pad_mm) * cells_per_mm))
    ny = int(round((maxy - miny + 2 * pad_mm) * cells_per_mm))
    h = 1.0 / cells_per_mm
    xs = x0 + (np.arange(nx) + 0.5) * h
    ys = y0 + (np.arange(ny) + 0.5) * h
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    mask = contains_xy(geo.channel, X.ravel(), Y.ravel()).reshape(nx, ny)
    return mask, (x0, y0, h)


def save_params(p: ValveParams, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(p.to_dict(), f, indent=1)


def load_params(path: str) -> ValveParams:
    with open(path, encoding="utf-8") as f:
        return ValveParams.from_dict(json.load(f))
