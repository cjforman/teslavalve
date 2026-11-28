# Phase 1 report: geometry to a watertight STL (2026-10-29)

## What was built

- `teslavalve/geometry.py`: `ValveParams` (17 parameters, all in mm) to a
  `ValveGeometry` (shapely plate, channel polygon with one island per stage,
  port and bolt centres, junction positions). The channel is the union of the
  main channel strip, the loop strips and the port wells, then passed through
  a morphological opening of the wall region at radius `wall_mm / 2`, which
  rounds off the acute wedges at the junctions so no wall is thinner than
  `wall_mm`. Validation rejects: channel under 2 mm, wall under 1.2 mm, loop
  legs closer than `wall_mm`, loops overlapping, islands merged, plate beyond
  300 x 200 x 300 mm, bolts within `wall_mm` of the channel or the edge, port
  bores outside the channel. `rasterise()` gives the solver its fluid mask
  from the same polygon.
- `teslavalve/mesh.py`: the solid assembled face by face from the shared rings
  (no CSG), checked watertight, winding-consistent, positive volume, volume
  equal to the analytic value; binary STL; printable lid; OpenSCAD twin with
  the polygon embedded for Edwin's preview.
- `teslavalve/figures.py`: dimensioned plan drawing.
- `teslavalve/cli.py`: `python -m teslavalve geometry [--out DIR] [--name N]
  [--params file.json] [--set key=value ...] [--lid MM]`.
- `tests/test_geometry.py`: 38 tests, all passing (16.8 s): baseline
  validity, junction spacing, six rejection cases, watertightness and volume
  to 0.1% over a 27-point grid (0, 1, 3 stages x 30, 45, 60 degrees x 2, 3,
  4 mm), Euler number equal to 2 minus twice the number of through holes, lid,
  twin, raster area within 1%.

## The baseline

| Parameter | Value |
|---|---|
| stages | 4, alternating sides |
| channel width x depth | 3.0 x 4.0 mm, floor 2.0 mm |
| loop angle, arc radius, leg | 45 deg, R 4.5 mm, 6 mm |
| stage pitch, lead | 24 mm, 12 mm |
| wall target / thinnest neck found | 1.6 mm / 6.0 mm |
| rim, bolts | 7 mm, 8 x M3 (3.1 mm) |
| ports | 2 x 4.2 mm bores through the floor, in 6 mm wells |
| plate | 128.7 x 40.8 x 6.0 mm, 28.16 cm3 solid |
| mesh | 5052 facets, watertight, volume matches analytic to 0.1% |

Files in `D:\OneDrive\work\Org\Forman\3DParts\tesla_valve\`:
`tesla_valve.stl`, `tesla_valve_lid.stl` (3 mm), `tesla_valve_params.json`,
`tesla_valve_plan.png`, `tesla_valve_twin.scad` (+ `_twin.png`,
`_twin_below.png` from Edwin's preview), and from Edwin: `tesla_valve.T2.gcode`,
`tesla_valve.T2.printer.ini`, `tesla_valve.blender.png`,
`tesla_valve.blender_layer1.png`, `tesla_valve.estimate.json`.

## Edwin's checks (from `D:\Source\Edwin`, `printagent` env)

| Command | Result |
|---|---|
| `part.py fit tesla_valve` | 128.7 x 40.8 x 6.0 mm, 28.16 cm3, 5052 facets, no problems, no warnings |
| `part.py slice tesla_valve` | `tesla_valve.T2.gcode`, no problems |
| `part.py render-blender tesla_valve` | build and first-layer pictures, 52 s |
| `part.py estimate tesla_valve` | **2:51, 20.6 g, 29 layers, 151 x 63 x 6 mm on the bed with skirt and brim, at X 74..226 Y 68..132** |
| `part.py preview tesla_valve_twin.scad --job-dir ...` | OpenSCAD pictures from above and below |

Nothing was sent to the printer.

## Notes and things to decide at Gate 1

- The slicer's E3D preset has supports on; the part has nothing to support
  (flat bottom, vertical walls, open top), and the G-code check raised no
  problems.
- The thinnest wall anywhere is the 6 mm neck between the loop legs; the
  rounded island tips are 1.6 mm across at the tip. The 1.6 mm target is
  comfortably above the 1.2 mm print floor and could be relaxed to 1.2 mm in
  the sweep to allow tighter loops.
- The opening also rounds the outer-wall wedge at junction `a` on each stage,
  giving a small widened pocket there (visible in the plan drawing). It is the
  same in the simulation and the print. If you would rather keep sharp
  corners and accept a sub-1.2 mm wedge tip that the slicer blunts, that is a
  one-line change, but then the simulated and printed shapes differ.
- Sealing: a 3 mm acrylic lid bolted at eight M3 points on a flat PLA face
  will weep at the ports under pressure unless there is a gasket (a sheet of
  0.5 mm silicone with the channel cut out, or a bead of silicone grease). For
  a dry demo it does not matter.
