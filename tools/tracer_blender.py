"""Blender background script: render the tracer movie of the Tesla valve.

    blender -b --factory-startup -P tools/tracer_blender.py -- --stl PLATE.stl --lid LID.stl
        --forward runs/movie/frames_forward.npz --reverse runs/movie/frames_reverse.npz
        --fields runs/movie/fields.json --out MOVIE.mp4 [--title-frames 45] [--samples 16]
        [--resolution 1920x1080] [--test-frame N] [--max-frames N]

Scene units are millimetres (the STL's frame). Tracers are one mesh of points
driven by a geometry-nodes instancer (one icosphere per point, scale 0 when
the tracer is dead or outside the plate channel), coloured by |u| / U through a
named attribute, so there is one object however many tracers there are. A
frame-change handler writes each frame's positions into the point mesh. Both
directions are rendered in one timeline, each preceded by a title card, and
Blender's own FFmpeg writer encodes the H.264 mp4.
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Vector

SPEED_MAX = 2.0   # |u| / U at the top of the colour ramp


def parse():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--stl", required=True)
    ap.add_argument("--lid")
    ap.add_argument("--forward", required=True)
    ap.add_argument("--reverse", required=True)
    ap.add_argument("--fields")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title-frames", type=int, default=45)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--resolution", default="1920x1080")
    ap.add_argument("--test-frame", default=None, help="comma-separated frame numbers to render as PNG")
    ap.add_argument("--png-dir", default=None, help="where test PNGs go (default: next to the movie)")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--engine", default="BLENDER_EEVEE_NEXT")
    return ap.parse_args(argv)


# ---- scene helpers -------------------------------------------------------------------

def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def material(name, base=(0.8, 0.8, 0.8, 1), rough=0.5, alpha=1.0, emission=None, strength=0.0, metallic=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = base
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Alpha"].default_value = alpha
    if emission is not None:
        bsdf.inputs["Emission Color"].default_value = emission
        bsdf.inputs["Emission Strength"].default_value = strength
    if alpha < 1.0:
        m.surface_render_method = "BLENDED"
        if hasattr(m, "use_transparent_shadow"):
            m.use_transparent_shadow = True
        if hasattr(m, "use_transparency_overlap"):
            m.use_transparency_overlap = True
    return m


def speed_ramp(nodes, links, fac_socket):
    """ColorRamp over |u| / U in [0, SPEED_MAX]; returns the colour output socket."""
    mul = nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = 1.0 / SPEED_MAX
    links.new(fac_socket, mul.inputs[0])
    ramp = nodes.new("ShaderNodeValToRGB")
    el = ramp.color_ramp.elements
    el[0].position, el[0].color = 0.0, (0.03, 0.08, 0.85, 1)
    el[1].position, el[1].color = 1.0, (0.95, 0.12, 0.04, 1)
    for pos, col in ((0.3, (0.0, 0.7, 0.9, 1)), (0.55, (0.15, 0.8, 0.15, 1)), (0.78, (0.95, 0.8, 0.05, 1))):
        e = el.new(pos)
        e.color = col
    links.new(mul.outputs[0], ramp.inputs["Fac"])
    return ramp.outputs["Color"]


def tracer_material():
    m = bpy.data.materials.new("tracer")
    m.use_nodes = True
    nodes, links = m.node_tree.nodes, m.node_tree.links
    bsdf = nodes["Principled BSDF"]
    attr = nodes.new("ShaderNodeAttribute")
    attr.attribute_type = "GEOMETRY"
    attr.attribute_name = "speed"
    col = speed_ramp(nodes, links, attr.outputs["Fac"])
    links.new(col, bsdf.inputs["Base Color"])
    links.new(col, bsdf.inputs["Emission Color"])
    bsdf.inputs["Emission Strength"].default_value = 0.35
    bsdf.inputs["Roughness"].default_value = 0.35
    return m


def legend_material():
    m = bpy.data.materials.new("legend")
    m.use_nodes = True
    nodes, links = m.node_tree.nodes, m.node_tree.links
    bsdf = nodes["Principled BSDF"]
    tc = nodes.new("ShaderNodeTexCoord")
    sep = nodes.new("ShaderNodeSeparateXYZ")
    links.new(tc.outputs["Generated"], sep.inputs[0])
    mul = nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = SPEED_MAX
    links.new(sep.outputs["X"], mul.inputs[0])
    col = speed_ramp(nodes, links, mul.outputs[0])
    links.new(col, bsdf.inputs["Base Color"])
    links.new(col, bsdf.inputs["Emission Color"])
    bsdf.inputs["Emission Strength"].default_value = 0.8
    return m


def import_stl(path, name, mat, z=0.0):
    bpy.ops.wm.stl_import(filepath=path)
    ob = bpy.context.selected_objects[0]
    ob.name = name
    ob.location.z = z
    ob.data.materials.clear()
    ob.data.materials.append(mat)
    return ob


def text(name, body, loc, size, mat, align="CENTER", rot=(0, 0, 0), extrude=0.0):
    cu = bpy.data.curves.new(name, "FONT")
    cu.body = body
    cu.size = size
    cu.align_x = align
    cu.align_y = "CENTER"
    cu.extrude = extrude
    ob = bpy.data.objects.new(name, cu)
    ob.location = loc
    ob.rotation_euler = rot
    cu.materials.append(mat)
    bpy.context.collection.objects.link(ob)
    return ob


def arrow(name, loc, length, sign, mat, width=3.0, head=5.0):
    """Flat arrow in the xy plane pointing along sign * x, centred at loc."""
    L, w, hh = length / 2.0, width / 2.0, head
    pts = [(-L, -w), (L - hh, -w), (L - hh, -2.2 * w), (L, 0), (L - hh, 2.2 * w), (L - hh, w), (-L, w)]
    verts = [(sign * x, y, 0.0) for x, y in pts]
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], [list(range(len(verts)))])
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    ob.location = loc
    bpy.context.collection.objects.link(ob)
    return ob


def plane(name, loc, size, mat):
    sx, sy = size[0] / 2.0, size[1] / 2.0
    me = bpy.data.meshes.new(name)
    me.from_pydata([(-sx, -sy, 0), (sx, -sy, 0), (sx, sy, 0), (-sx, sy, 0)], [], [[0, 1, 2, 3]])
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    ob.location = loc
    bpy.context.collection.objects.link(ob)
    return ob


def tracer_object(n, radius, mat):
    """Point mesh with 'speed' and 'scale' attributes, instanced as icospheres by geometry nodes."""
    me = bpy.data.meshes.new("tracers")
    me.from_pydata([(0.0, 0.0, -50.0)] * n, [], [])
    me.attributes.new("speed", "FLOAT", "POINT")
    me.attributes.new("scale", "FLOAT", "POINT")
    ob = bpy.data.objects.new("tracers", me)
    bpy.context.collection.objects.link(ob)

    ng = bpy.data.node_groups.new("TracerGN", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    nd, lk = ng.nodes, ng.links
    gi, go = nd.new("NodeGroupInput"), nd.new("NodeGroupOutput")
    ico = nd.new("GeometryNodeMeshIcoSphere")
    ico.inputs["Radius"].default_value = radius
    ico.inputs["Subdivisions"].default_value = 2
    setm = nd.new("GeometryNodeSetMaterial")
    setm.inputs["Material"].default_value = mat
    lk.new(ico.outputs["Mesh"], setm.inputs["Geometry"])
    scale = nd.new("GeometryNodeInputNamedAttribute")
    scale.data_type = "FLOAT"
    scale.inputs["Name"].default_value = "scale"
    iop = nd.new("GeometryNodeInstanceOnPoints")
    lk.new(gi.outputs["Geometry"], iop.inputs["Points"])
    lk.new(setm.outputs["Geometry"], iop.inputs["Instance"])
    lk.new(scale.outputs["Attribute"], iop.inputs["Scale"])
    real = nd.new("GeometryNodeRealizeInstances")
    lk.new(iop.outputs["Instances"], real.inputs["Geometry"])
    lk.new(real.outputs["Geometry"], go.inputs["Geometry"])
    mod = ob.modifiers.new("TracerGN", "NODES")
    mod.node_group = ng
    return ob


def look_at(ob, target):
    d = Vector(target) - ob.location
    ob.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()


# ---- main ----------------------------------------------------------------------------

def main():
    a = parse()
    t_start = time.time()
    fwd, rev = np.load(a.forward), np.load(a.reverse)
    fps = int(fwd["fps"])
    n = fwd["positions"].shape[1]
    frames_each = fwd["positions"].shape[0]
    segs = [("FORWARD", +1, fwd), ("REVERSE", -1, rev)]
    seg_len = a.title_frames + frames_each
    total = 2 * seg_len
    info = {}
    if a.fields and os.path.exists(a.fields):
        with open(a.fields, encoding="utf-8") as f:
            info = json.load(f)
    Re = info.get("Re", 200)
    Di = info.get("Di")
    radius = 0.3

    clear_scene()
    scene = bpy.context.scene
    scene.render.engine = a.engine
    scene.render.fps = fps
    w, h = (int(v) for v in a.resolution.lower().split("x"))
    scene.render.resolution_x, scene.render.resolution_y = w, h
    scene.render.resolution_percentage = 100
    if hasattr(scene, "eevee"):
        scene.eevee.taa_render_samples = a.samples
        if hasattr(scene.eevee, "use_shadows"):
            scene.eevee.use_shadows = True
    scene.view_settings.view_transform = "Filmic" if "Filmic" in [
        i.identifier for i in scene.view_settings.bl_rna.properties["view_transform"].enum_items] else "Standard"

    # world: dark neutral backdrop with a little ambient light
    world = bpy.data.worlds.new("world")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.012, 0.014, 0.02, 1)
    bg.inputs["Strength"].default_value = 1.0
    scene.world = world
    amb = bpy.data.lights.new("fill", "AREA")
    amb.energy = 2.5e5
    amb.size = 400
    amb.color = (0.9, 0.95, 1.0)
    fill = bpy.data.objects.new("fill", amb)
    fill.location = (64, 20, 300)
    bpy.context.collection.objects.link(fill)
    sun_data = bpy.data.lights.new("sun", "SUN")
    sun_data.energy = 3.0
    sun_data.angle = math.radians(6)
    sun = bpy.data.objects.new("sun", sun_data)
    sun.location = (0, -100, 200)
    bpy.context.collection.objects.link(sun)
    look_at(sun, (64, 20, 0))

    # the part and its lid
    plate_mat = material("pla", base=(0.42, 0.44, 0.47, 1), rough=0.55)
    plate = import_stl(a.stl, "plate", plate_mat)
    bx = [plate.matrix_world @ Vector(c) for c in plate.bound_box]
    xmin, xmax = min(v.x for v in bx), max(v.x for v in bx)
    ymin, ymax = min(v.y for v in bx), max(v.y for v in bx)
    zmax = max(v.z for v in bx)
    W, H = xmax - xmin, ymax - ymin
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    if a.lid and os.path.exists(a.lid):
        glass = material("acrylic", base=(0.85, 0.92, 1.0, 1), rough=0.08, alpha=0.07)
        lid = import_stl(a.lid, "lid", glass, z=zmax + 0.05)
        lid.visible_shadow = False
    # a ground plane far below for a soft horizon
    ground = plane("ground", (cx, cy, -0.5), (W + 60, H + 60), material("ground", base=(0.03, 0.035, 0.045, 1), rough=0.9))

    # tracers
    tracers = tracer_object(n, radius, tracer_material())
    me = tracers.data
    z_each = np.asarray(fwd["z"], np.float32)

    # labels: a persistent direction label + arrow above the plate, a title card for the first frames
    white = material("white", base=(1, 1, 1, 1), rough=0.6, emission=(1, 1, 1, 1), strength=1.5)
    grey = material("grey", base=(0.8, 0.8, 0.8, 1), rough=0.6, emission=(0.8, 0.8, 0.8, 1), strength=1.0)
    label_y = ymax + 7.0
    label = text("label", "FORWARD", (xmin + 2, label_y, 0), 6.0, white, align="LEFT")
    arr = arrow("arrow", (xmin + 44, label_y, 0), 18.0, +1, white)
    caption = f"Tesla valve, {info.get('params', {}).get('n_stages', 4)} stages   |   Re {Re:g}" + (
        f"   |   diodicity {Di:.3f}" if Di else "")
    # legend: colour bar for |u| / U on the left, the caption on the right, below the plate
    leg_y = ymin - 6.0
    text("caption", caption, (xmax, leg_y, 0), 2.8, grey, align="RIGHT")
    text("caption2", "2D lattice Boltzmann, massless tracers coloured by speed", (xmax, leg_y - 4.2, 0), 2.8, grey,
         align="RIGHT")
    plane("legend", (xmin + 24, leg_y, 0), (30, 2.4), legend_material())
    text("leg0", "0", (xmin + 7, leg_y, 0), 3.0, grey, align="RIGHT")
    text("leg1", f"{SPEED_MAX:g} x mean", (xmin + 41, leg_y, 0), 3.0, grey, align="LEFT")
    text("legt", "tracer speed", (xmin + 24, leg_y - 4.2, 0), 2.6, grey)
    title = text("title", "FORWARD", (cx, cy + 1, zmax + 20), 13.0, white, extrude=0.3)
    subtitle = text("subtitle", "", (cx, cy - 10, zmax + 20), 4.5, grey)
    backdrop = plane("backdrop", (cx, cy, zmax + 19), (W + 30, H + 10),
                     material("backdrop", base=(0.0, 0.0, 0.0, 1), rough=1.0, alpha=0.75))
    for ob in (title, subtitle, backdrop, label, arr):
        ob.visible_shadow = False

    # camera: looking down the plate at a slight tilt, framing plate + labels
    span_x, span_y = W + 14.0, (label_y + 6) - (leg_y - 8)
    cam_data = bpy.data.cameras.new("cam")
    cam_data.lens = 60.0
    cam_data.sensor_width = 36.0
    cam_data.clip_end = 5000.0
    cam = bpy.data.objects.new("cam", cam_data)
    bpy.context.collection.objects.link(cam)
    tilt = math.radians(18.0)
    hfov = 2 * math.atan(cam_data.sensor_width / 2 / cam_data.lens)
    dist = (span_x / 2) / math.tan(hfov / 2) * 1.04
    target = Vector((cx, 0.5 * (label_y + leg_y) - 1.0, zmax))
    cam.location = target + dist * Vector((0, -math.sin(tilt), math.cos(tilt)))
    look_at(cam, target)
    scene.camera = cam

    # ---- per-frame update --------------------------------------------------------------
    state = {"frame": None}

    def set_frame(scene, *_):
        f = scene.frame_current
        if state["frame"] == f:
            return
        state["frame"] = f
        s = min((f - 1) // seg_len, 1)
        local = (f - 1) - s * seg_len
        name, sign, data = segs[s]
        label.data.body = name
        arr.scale.x = sign
        in_title = local < a.title_frames
        title.hide_render = not in_title
        subtitle.hide_render = not in_title
        backdrop.hide_render = not in_title
        if in_title:
            title.data.body = f"{name} FLOW"
            subtitle.data.body = ("inlet on the left, flow to the right" if sign > 0
                                  else "inlet on the right, flow to the left")
            pos = np.full((n, 2), np.nan, np.float32)
            spd = np.zeros(n, np.float32)
            vis = np.zeros(n, bool)
        else:
            i = min(local - a.title_frames, frames_each - 1)
            pos = data["positions"][i]
            spd = data["speed"][i]
            vis = data["visible"][i]
        show = vis & ~np.isnan(pos[:, 0])
        co = np.empty((n, 3), np.float32)
        co[:, 0] = np.where(show, pos[:, 0], cx)
        co[:, 1] = np.where(show, pos[:, 1], cy)
        co[:, 2] = np.where(show, z_each, -50.0)
        me.vertices.foreach_set("co", co.ravel())
        me.attributes["speed"].data.foreach_set("value", np.ascontiguousarray(spd, np.float32))
        me.attributes["scale"].data.foreach_set("value", show.astype(np.float32))
        me.update()

    bpy.app.handlers.frame_change_pre.append(set_frame)

    # ---- output --------------------------------------------------------------------------
    out_dir = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(out_dir, exist_ok=True)
    scene.frame_start = 1
    scene.frame_end = total if not a.max_frames else min(total, a.max_frames)
    print(f"[tracer_blender] {n} tracers, {frames_each} frames per direction, {total} frames total "
          f"({total / fps:.1f} s at {fps} fps), plate {W:.1f} x {H:.1f} mm, camera {dist:.0f} mm", flush=True)

    if a.test_frame:
        scene.render.image_settings.file_format = "PNG"
        png_dir = a.png_dir or out_dir
        os.makedirs(png_dir, exist_ok=True)
        for fr in (int(v) for v in a.test_frame.split(",")):
            t1 = time.time()
            scene.frame_set(fr)
            set_frame(scene)
            png = os.path.join(png_dir, f"{os.path.splitext(os.path.basename(a.out))[0]}_frame{fr:04d}.png")
            scene.render.filepath = png
            bpy.ops.render.render(write_still=True)
            print(f"[tracer_blender] frame {fr} -> {png} in {time.time() - t1:.1f} s", flush=True)
        print(f"[tracer_blender] test frames done in {time.time() - t_start:.1f} s", flush=True)
        return

    scene.render.image_settings.file_format = "FFMPEG"
    scene.render.ffmpeg.format = "MPEG4"
    scene.render.ffmpeg.codec = "H264"
    scene.render.ffmpeg.constant_rate_factor = "HIGH"
    scene.render.ffmpeg.ffmpeg_preset = "GOOD"
    scene.render.ffmpeg.gopsize = fps
    scene.render.use_file_extension = True
    stem = os.path.splitext(os.path.basename(a.out))[0]
    scene.render.filepath = os.path.join(out_dir, stem)
    t0 = time.time()
    bpy.ops.render.render(animation=True)
    # Blender appends the frame range to a movie's name; move it to the asked-for path
    made = sorted(glob.glob(os.path.join(out_dir, stem + "*.mp4")), key=os.path.getmtime)
    if made and os.path.abspath(made[-1]) != os.path.abspath(a.out):
        if os.path.exists(a.out):
            os.remove(a.out)
        os.replace(made[-1], a.out)
    print(f"[tracer_blender] rendered {scene.frame_end} frames in {time.time() - t0:.0f} s "
          f"({(time.time() - t0) / scene.frame_end:.2f} s/frame) -> {a.out}", flush=True)


main()
