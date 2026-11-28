# Phase 3b: 3D OpenFOAM cross-check of r2-0004

Status: DRAFT, 2026-10-31 morning. Re 400 results are final; the Re 200 pair,
the 2D mesh-refinement check and the 2D Re 200 check are still running and
the marked rows will be filled when they land.

## 1. Question

The sweep of Phase 3 optimised the valve in 2D (D2Q9 lattice Boltzmann,
infinite depth). The printed channel is 2.1 mm wide and 4.0 mm deep. Does the
rectification survive the floor and lid? r2-0004 was chosen at Gate 3b as the
design to check (2D LBM: Di_valve 1.142 +- 0.05 at Re 400, 1.056 at Re 300,
1.044 at Re 200).

## 2. Method (`tools/of3d.py`)

- Domain: the 2D simulation polygon (`diodicity.simulation_polygon`, port
  wells removed, 5 w of straight channel at each end), extruded to half the
  depth (2.0 mm) with a symmetry plane at mid-depth.
- Mesh: gmsh 4.15, triangles of w/24 = 88.6 um in the plane (Frontal-Delaunay),
  extruded into 10 prism layers graded 1.25 towards the floor: 846 200 cells,
  checkMesh OK (max non-orthogonality 30.7 deg, max skewness 0.66).
- Solver: OpenFOAM-14 (openfoam.org, `ghcr.io/cjforman/ms-cfd:0.1.0` via
  Docker in the `ms-dev` WSL2 distro), `foamRun -solver incompressibleFluid`,
  steady laminar SIMPLEC, bounded linearUpwind for momentum, 2500 iterations
  on 10 threads (about 4 s per iteration).
- Boundary conditions: fully developed rectangular-duct profile at the inlet
  (Shah and London series, written face by face), fixed pressure at the
  outlet, no slip on floor and walls, symmetry at mid-depth. Water,
  nu = 1e-6 m2/s; U = Re nu / w on the channel width, so Re 400 is
  U = 0.188 m/s (Re on the hydraulic diameter, 2.78 mm, is 523).
- Measurement, as in 2D: cell-volume-weighted slab average of p one channel
  width inside each end; Di = dp_rev / dp_fwd; Di_valve subtracts the
  analytic developed-duct drop of the 36.75 mm of straight channel between
  the measurement planes and the valve section (first junction minus w to
  last junction plus w). Check on every run: the pressure gradient measured
  in the lead-in (2 w to 4 w from the inlet) against the analytic duct
  gradient.
- Control: the same script with `--two-d` builds a one-layer mesh with
  `empty` floor and lid, a parabolic inlet and the plane-Poiseuille
  subtraction, so 2D and 3D go through identical code, mesh and schemes.
  `tools/of3d_profile.py` plots the excess loss over a straight channel
  accumulated along the flow; its end value per direction is the valve-only
  drop, and the reverse/forward ratio reproduces Di_valve.

## 3. Results

| case | Re | dp fwd (m2/s2) | dp rev | dp*_fwd | dp*_rev | Di | Di_valve | lead-in gradient / analytic | converged |
|---|---|---|---|---|---|---|---|---|---|
| 3D, w/24, 10 layers | 400 | 0.04709 | 0.04668 | 2.659 | 2.636 | 0.991 | **0.979** | 1.007 / 1.007 | yes, residuals flat from iteration 500 |
| 2D OpenFOAM, w/24 | 400 | 0.03126 | 0.03207 | 1.765 | 1.811 | 1.026 | **1.062** | 0.998 / 0.998 | yes, dp constant to 6 digits over the last 500 iterations |
| 2D LBM, w = 60 (Phase 3, final.jsonl) | 400 | | | 1.788 | 1.895 | 1.060 | 1.142 | | forward yes; **reverse not converged, mass balance 0.973** |
| 3D, w/24, 10 layers | 200 | 0.02296 | 0.02289 | 5.185 | 5.171 | 0.997 | **0.993** | 1.007 / 1.007 | yes, forward converged at 612; reverse dp constant to 9 digits over the last 500 |
| 2D OpenFOAM, w/48 (mesh check, 333k cells) | 400 | 0.03126 | 0.03208 | 1.765 | 1.811 | 1.026 | **1.064** | 1.005 / 1.005 | yes, SIMPLE converged at 1611 / 1864 iterations |
| 2D OpenFOAM, w/24 | 200 | 0.01503 | 0.01529 | 3.395 | 3.454 | 1.017 | **1.044** | 0.999 / 0.998 | yes, SIMPLE converged at 656 / 664 iterations |
| 2D LBM, w = 60 | 200 | | | 3.442 | 3.502 | 1.018 | 1.044 | | both clean |

dp* = dp / (0.5 U^2). Runs and logs: `runs/of3d/r2-0004/`,
`runs/of3d/r2-0004_2d/`, `runs/of3d/r2-0004_2d_w48/`.

### 3.1 At Re 400 the 3D valve does not rectify

Forward and reverse drops agree within 1 percent; Di_valve 0.98. The runs
are clean: the initial residuals of p and U fell to 1e-7 and 1e-8 by
iteration 500 and stayed there, the flow is steady, and the lead-in gradient
matches the duct value within 0.7 percent in both directions.

### 3.2 The two 2D solvers agree on the forward drop and not on the reverse

OpenFOAM 2D gives dp* 1.765 forward against the LBM's 1.788 (1.3 percent),
but 1.811 reverse against 1.895 (4.6 percent). The LBM's reverse run at
Re 400 is flagged in `runs/sweep/final.jsonl` as not converged
(unsteady amplitude 4.5, mass balance 0.973) while its forward run and both
runs at Re 300 and 200 are clean. A compressible lattice solver that loses
2.7 percent of its mass flow does not give a trustworthy density drop, so the
LBM's 1.142 is inflated and the better 2D estimate for r2-0004 at Re 400 is
about 1.06. The sweep's wider conclusion is not touched by this: it ranked
designs by the same metric, and the r2 family's steadiness and its 8 to 9
percent at Re 200 and 300 come from clean runs.

Two checks close this. At Re 200, where both LBM runs are clean, OpenFOAM 2D
gives Di_valve 1.044 against the LBM's 1.044, with dp* 3.395 / 3.454 against
3.442 / 3.502 (within 1.4 percent in both directions). And doubling the
in-plane resolution of the OpenFOAM 2D case (w/48, 333k cells) moves
Di_valve at Re 400 from 1.062 to 1.064, so the OpenFOAM numbers, and the 3D
value built on the same spacing, are mesh-converged to about 0.2 percent.

### 3.3 Where the pressure goes (figure `docs/of3d_profiles_re400.png`)

In 2D the two directions track each other through the first stage and part
at the exit of the second, where the reverse flow pays an extra 0.05 dynamic
pressures. In 3D the floor and lid add about 0.35 dynamic pressures of
friction inside the valve section to both directions, and the second-stage
exit no longer favours the forward flow: the 3D forward curve shows the
larger loss there. So the depth does two things: it dilutes any inertial
asymmetry with a symmetric viscous loss, and at this depth-to-width ratio
(1.9) it suppresses the asymmetry itself.

## 4. What this means for the project

- The honest headline for the demo: the 2D optimum does not transfer to a
  4 mm deep channel at Re 400; a 3D check caught it before anyone flow-tested
  the part. That is what the cross-check was for.
- The route to a design that rectifies in 3D is a depth-aware objective: a
  Hele-Shaw drag term (-12 nu u / d^2) in the 2D LBM would include the floor
  and lid at no cost in the sweep, or the channel can be made much deeper
  than wide (depth 3 to 5 w) so the flow is closer to 2D, or the sweep can
  run at a higher Re where inertia wins back. Any of these is a new phase and
  a new gate.
- At Re 200 the 3D result also collapses: Di_valve 0.993 against 1.044 in
  2D (both solvers). So at the printed depth r2-0004 is a symmetric
  resistor across the whole range the sweep optimised over.

## 5. Machine incident on the way (ms-dev WSL2)

The `ms-dev` distro that carries the OpenFOAM image failed four times on
2026-10-30 with NTFS event 141 "Delayed Write Failed" on its 194 GB
`ext4.vhdx`, each time leaving the ext4 read-only and finally refusing to
start. Cause: `D:\WSL` carried the NTFS Compressed attribute, so the image was
stored in 64 kB compression units and had 1 772 256 fragments, beyond what
NTFS can address in the file's extent table under load. Fix: compressed flag
cleared on `D:\WSL` and its subfolders (directory flag only), the image copied
uncompressed with robocopy `/J /A-:C` (49 min, 71 MB/s, 470 164 extents) and
swapped in; the original was kept as `D:\WSL\ms-dev\ext4.compressed-orig.vhdx`
until the user had it deleted on 2026-11-28. The swapped-in image then carried all of Phase 3b
(about 11 h of solver time, 0 ext4 errors in dmesg).

Offline check, 2026-10-31 11:57, after the last run: a throwaway WSL2 distro
(ubuntu:24.04 rootfs exported from the Docker store, e2fsck 1.47.0) with the
image attached bare after a full `wsl --shutdown`. The superblock still carried
the "clean with errors" flag from the 2026-10-30 incidents (last checked
2026-10-09, 126 mounts, 401 GB lifetime writes); `e2fsck -f -y` ran all five
passes in 29 s, made no corrections (2 988 081 files, 51 942 389 blocks,
0.1 percent non-contiguous), cleared the flag, and a second read-only pass is
clean. ms-dev then booted read-write, Docker ran a container, dmesg shows no
ext4 complaint on the image. Advice: defragment the image at some point
(470 k extents is still a lot) and never compress `D:\WSL`. The 194 GB
`ext4.compressed-orig.vhdx` backup was deleted on 2026-11-28 at the user's word.
