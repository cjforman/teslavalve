import itertools
import math

import numpy as np
import pytest

from teslavalve.geometry import BED_MM, MIN_WALL_MM, GeometryError, ValveParams, build, rasterise
from teslavalve.mesh import MeshError, build_lid, build_mesh, check_mesh, scad_twin


def test_baseline_builds_and_is_printable():
    geo = build(ValveParams())
    p = geo.params
    assert len(geo.channel.interiors) == p.n_stages
    assert geo.notes["min_wall_mm"] >= p.wall_mm - 0.02
    W, H, Z = geo.size_mm
    assert W <= BED_MM[0] and H <= BED_MM[1] and Z <= BED_MM[2]
    assert Z == p.floor_mm + p.channel_depth_mm
    assert geo.plate.bounds[:2] == (0.0, 0.0)


def test_junction_spacing():
    p = ValveParams(n_stages=2, loop_angle_deg=45.0, arc_radius_mm=4.5)
    geo = build(p)
    for a, b, _ in geo.junctions:
        assert math.isclose(b - a, 2 * 4.5 / math.sin(math.radians(45)), rel_tol=1e-9)
    assert geo.junctions[0][2] == 1 and geo.junctions[1][2] == -1


@pytest.mark.parametrize("kw,msg", [
    (dict(channel_w_mm=1.5), "print minimum"),
    (dict(wall_mm=0.8), "print minimum"),
    (dict(arc_radius_mm=2.0, channel_w_mm=3.0), "between the loop legs"),
    (dict(n_stages=12, stage_pitch_mm=30.0), "exceeds"),
    (dict(stage_pitch_mm=8.0, alternate=False), "loops"),
    (dict(stage_pitch_mm=13.0, alternate=False), "loops"),
    (dict(rim_mm=4.0), "rim"),
    (dict(throat_w_mm=1.5), "throat_w_mm"),
    (dict(offset_mm=3.0), "offset_mm"),
    (dict(throat_w_mm=2.0, arc_radius_mm=2.5), "no room"),
])
def test_rejections(kw, msg):
    with pytest.raises(GeometryError, match=msg):
        build(ValveParams(**kw))


@pytest.mark.parametrize("n,angle,w", list(itertools.product([0, 1, 3], [30.0, 45.0, 60.0], [2.0, 3.0, 4.0])))
def test_mesh_watertight_grid(n, angle, w):
    R = max(4.5, w + 1.0)
    pitch = 2 * R / math.sin(math.radians(angle)) + 3 * w + 6
    geo = build(ValveParams(n_stages=n, loop_angle_deg=angle, channel_w_mm=w, arc_radius_mm=R, stage_pitch_mm=pitch))
    mesh = build_mesh(geo)
    info = check_mesh(mesh, geo)
    assert info["watertight"]
    assert mesh.euler_number == 2 - 2 * (len(geo.bolts) + len(geo.ports))  # genus = through holes
    assert abs(info["volume_mm3"] - info["expected_mm3"]) / info["expected_mm3"] < 1e-3


def test_lid_and_twin():
    geo = build(ValveParams())
    lid = build_lid(geo)
    assert lid.is_watertight and lid.volume > 0
    s = scad_twin(geo, "tesla_valve.stl")
    assert "polygon(points=channel_points" in s and "include <../StandardSizes.scad>" in s


def test_rasterise_area():
    geo = build(ValveParams())
    mask, (x0, y0, h) = rasterise(geo, cells_per_mm=10)
    assert abs(mask.sum() * h * h - geo.channel.area) / geo.channel.area < 0.01


@pytest.mark.parametrize("angle,w,kind", list(itertools.product([30.0, 45.0, 60.0], [2.0, 3.0, 4.0], ["throat", "offset", "both"])))
def test_throat_and_offset_build_and_mesh(angle, w, kind):
    R = max(4.5, w + 1.0)
    pitch = 2 * R / math.sin(math.radians(angle)) + 3 * w + 10
    kw = dict(n_stages=3, loop_angle_deg=angle, channel_w_mm=w, arc_radius_mm=R, stage_pitch_mm=pitch, lead_mm=14.0)
    if kind in ("offset", "both"):
        kw["offset_mm"] = 0.5 * w
    base = build(ValveParams(**kw))                   # same jogs, no throat
    if kind in ("throat", "both"):
        kw["throat_w_mm"] = 2.0
    geo = build(ValveParams(**kw))
    straight = build(ValveParams(**{k: v for k, v in kw.items() if k != "offset_mm"}))
    assert len(geo.channel.interiors) == 3
    if "throat_w_mm" in kw:
        assert geo.channel.area < base.channel.area - 0.5          # the islands grew into the direct path
    if "offset_mm" in kw:
        assert geo.centrelines[0].length > straight.centrelines[0].length + 1.0   # the main channel jogs
    mesh = build_mesh(geo)
    info = check_mesh(mesh, geo)
    assert info["watertight"]
    assert abs(info["volume_mm3"] - info["expected_mm3"]) / info["expected_mm3"] < 1e-3
