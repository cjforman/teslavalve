# TeslaValve: a generatively designed fluid rectifier, printed on the ToolChanger

Status: Phase 3 sweep done 2026-10-30 (`docs/PHASE3_REPORT.md` section 7):
301 designs on an RTX 4090 pod, $8.49, pod stopped. No design beats the
baseline's time-mean Di_valve 1.25 at Re 400; a steady 2-stage family holds
1.09 to 1.14 across Re 200 to 400. Waiting at Gate 3b (which optimised design,
second sweep or not; the pod is terminated). Nothing printed, nothing committed.
Phases 0 to 2: `docs/PHASE1_REPORT.md`, `docs/PHASE2_REPORT.md`. Gate answers
and the open questions are at the end.

## What this is

A Tesla valve is a channel with no moving parts that resists flow more in one
direction than the other. The figure of merit is the **diodicity**,
Di = Δp_reverse / Δp_forward at the same flow rate (equivalently at the same
Reynolds number). This project lets a simulation design the valve: a
parameterised 2D geometry, a 2D flow solver that scores it, an optimisation
sweep on rented GPUs, and the baseline (later the winner) printed in PLA on the
E3D ToolChanger through Edwin as a desk demo. The part will not be
flow-tested, so the simulation is the evidence; the plan therefore spends its
effort on validating the solver before trusting it to optimise.

Owner: Chris Forman. Code: `D:\Source\TeslaValve` (local git; no GitHub repo
unless asked). Parts: `D:\OneDrive\work\Org\Forman\3DParts\tesla_valve\`
(never in git). Edwin (`D:\Source\Edwin`) is used, not changed.

## Phase 0 findings (done)

**Existing tools surveyed.** `gh` is not installed on this machine, so the
survey used the local clones under `D:\Source`, all of which are
`github.com/cjforman` remotes (Edwin, BlenderReality, MultiScale,
MultiScale_Windows, TuringMill, SymbolicTM, SymbolicTMPrivate,
DissipativeTMPrivate, CivicMill, CivicMillPrivate, DeliberationGateway), plus
the git-less working trees CFDEM_Windows, YADE_Windows, CADET_Windows. A grep
of all of them for lattice Boltzmann, Navier-Stokes, fluidic or Tesla-valve
code found nothing: there is no 2D fluid solver to reuse.

What is reusable:

- **MultiScale** (`D:\Source\MultiScale`): private GHCR images
  `ghcr.io/cjforman/ms-cfd:0.1.0` (OpenFOAM-14) and `ms-cfdem:0.1.0`
  (OpenFOAM-6), already run on RunPod CPU and GPU pods, with a tested RunPod
  recipe in `docs/setup/RUNPOD.md` (registry credential, SSH key, `ms-start`,
  volume at `/workspace`, prices as of 2026-10-12) and the `ms` CLI. This is
  the obvious tool for a **3D OpenFOAM cross-check** of the 2D result, which
  matters because the literature says 2D overestimates diodicity.
- **Edwin**: `part.py render/fit/slice/render-blender/estimate` and
  `agent.py print`, presets for a 0.4 mm nozzle, 0.45 mm extrusion width,
  3 perimeters, 0.2 mm layers, 20% infill, supports on, 300 x 200 x 300 mm bed.
- **StandardSizes.scad**: `M3HoleDiameter` 3.1 mm, `M3NutDiameter` 6.5 mm,
  `looseTol` 0.1 mm, for the lid bolts.
- Conda is Anaconda at `C:\ProgramData\anaconda3` (conda 24.9.2, conda-forge
  first in channels). No existing env has numba, shapely or trimesh; a new
  env `teslavalve` from conda-forge only is needed. `manifold3d` is not on
  conda-forge, so the STL is assembled directly as one closed mesh rather
  than by CSG booleans (see Phase 1).
- Local hardware: 12 logical cores, GTX 1050 Ti (4 GB), enough for the 2D CPU
  runs and a small CUDA smoke test; not for the sweep.

**Benchmark numbers from the literature** (for Phase 2's check):

| Source | Geometry | Method | Diodicity |
|---|---|---|---|
| Nguyen, Abouezzi, Ristroph, Nat. Commun. 12:2884 (2021) | Tesla's 1920 patent planform, D_h = 8 mm, L/D = 38 | experiment, steady flow | Di ≈ 1 up to Re ≈ 100, turns on abruptly near Re ≈ 200, Di ≈ 2 for Re 300–1500; cites earlier work at Di = 1.0–1.3 for Re = 500 |
| Thompson, Paudel, Jamal, Walters, J. Fluids Eng. 136 (2014) | T45-R (Reed) valve, 1 to 20 stages | 3D laminar CFD, Re ≤ 200 | single stage modest; up to 1.9 at Re = 200 with 10 stages; T45-R about 1.2 at Re = 300 (as cited by later reviews); 2D overestimates Di, more so at high Re |
| Mohammadzadeh et al. | T45-R style, 1 to 10 stages | 2D CFD, Re 25–300 | about 2.2 at Re = 300 for 10 stages |
| Bohm et al. (3D OpenFOAM, micro, 2025) | 2 to 10 stages, square 100 µm channel | 3D | 1.01 at Re = 50 rising to 1.43 at Re = 450 for 2 stages; 3D is about 14% above the 2D value at 10 stages, Re = 300 |

So the acceptance band for a single-stage or few-stage T45-R-style valve in a
2D laminar solver is: Di within 1.0–1.3 for Re 25–300, monotonically rising
with Re, close to 1 at Re ≤ 50, and a clear gain from adding stages. A 2D
solver that reports Di = 2 at Re = 100 for one stage is wrong.

Reynolds number throughout: Re = U w / ν with U the mean speed in the main
channel and w the channel width (hydraulic diameter is used in the lab
papers; the 2D-to-3D conversion is recorded in the results).

## Decisions proposed (please confirm or change at the Phase 0 gate)

1. **Baseline design: the T45-R loop valve**, not Tesla's 1920 patent
   drawing. It is the design the simulation literature parameterises (channel
   width w, loop angle α = 45°, arc radius R, stage spacing L, stage count N),
   so there is something to check against. The 1920 planform can be added as
   a second preset later.
2. **Printed form: open channel in a plate, clamped under a clear acrylic
   lid.** Channel 3 mm wide, 4 mm deep, floor 2 mm, walls 1.6 mm minimum
   (above the 1.2 mm floor of three 0.45 mm perimeters), outer rim 5 mm with
   M3 clearance holes for the lid, two vertical port holes from below for
   push-fit tubing (default 4 mm OD silicone; tell me the tube you have).
   Everything prints flat with no bridges and no overhangs; there is no
   enclosed void. A closed-channel variant printed on its side (channels
   vertical) is possible later but is a worse first print.
3. **Solver: D2Q9 lattice Boltzmann, two-relaxation-time (TRT) collision,
   half-way bounce-back walls, numba-compiled, CPU first.** LBM takes a
   rasterised polygon directly (no meshing), the kernel ports to CUDA with
   little change for Phase 3, and TRT with the magic parameter 3/16 makes the
   wall position independent of viscosity, which matters when Re is varied by
   changing viscosity. A finite-volume Navier-Stokes solver would need a
   mesher and is not better for this.
4. **One geometry source for everything.** `geometry.py` turns the parameters
   into a shapely polygon (the channel) and its complement (the walls). The
   LBM rasterises it; the mesher extrudes it; the `.scad` twin embeds the same
   point list so Edwin's `preview` works. The optimiser only ever touches the
   parameters, so every candidate is printable by construction.
5. **Environment**: conda env `teslavalve`, conda-forge only (`-c conda-forge
   --override-channels`, matching the MultiScale convention): python 3.12,
   numpy, scipy, numba, shapely, trimesh, mapbox_earcut, matplotlib, pytest.
   No pip unless a package is missing, and then only after asking.

## Phases and gates

Each phase ends with a short report (what changed, what was verified, the
numbers) and stops until you say "proceed". Commits only when you ask.

### Phase 1: parameterised geometry to a watertight STL

Deliverables, in `D:\Source\TeslaValve\teslavalve\`:

- `geometry.py`: `ValveParams` (dataclass: `n_stages`, `channel_w_mm`,
  `loop_angle_deg`, `arc_radius_mm`, `stage_pitch_mm`, `wall_mm`,
  `channel_depth_mm`, `floor_mm`, `rim_mm`, `port_d_mm`, `lid_bolt`) →
  centreline segments → channel polygon (shapely buffer of the centreline with
  round joins) → plate outline, bolt holes, port circles. A `validate()` that
  enforces the print constraints: wall ≥ 1.2 mm everywhere (checked by
  eroding the wall region by 0.6 mm and confirming no island disappears),
  channel ≥ 2 mm, plate within 300 x 200 x 300 mm, minimum bolt and port
  spacing.
- `mesh.py`: builds one closed triangle mesh by hand (plate bottom with port
  holes, channel floor with port holes, wall tops, outer walls, inner channel
  walls, port bores), checks `is_watertight`, `is_winding_consistent`, volume
  > 0, Euler characteristic, and writes a binary STL. Also writes the `.scad`
  twin (`linear_extrude` of the embedded polygons, `include
  <../StandardSizes.scad>`). Optional lid: a flat plate with the same bolt
  pattern, for printing if acrylic is not to hand.
- `cli.py`: `python -m teslavalve geometry --out <dir> [--param value ...]`
  writes `tesla_valve.stl`, `tesla_valve.scad`, `tesla_valve_params.json`,
  `tesla_valve_plan.png` (the 2D layout, dimensioned).
- Tests: watertightness for a grid of parameter sets, constraint violations
  caught, STL volume equals polygon area times depth within 0.1%.

Baseline parameters: N = 4 stages, w = 3 mm, α = 45°, R = 4.5 mm,
pitch 24 mm, wall 1.6 mm, depth 4 mm, floor 2 mm, rim 5 mm, ports 4 mm.
Expected plate about 130 x 45 x 6 mm (to be confirmed by the code).

Then the Edwin checks from `D:\Source\Edwin` with the `printagent` env:
`part.py fit`, `slice`, `render-blender`, `estimate` on
`3DParts/tesla_valve/tesla_valve.stl`, and `part.py preview` on the `.scad`
twin. The report shows the plan drawing, the OpenSCAD previews, the Blender
build pictures and the estimate line.

Gate 1: you confirm the shape, the dimensions, the port and lid choice.

### Phase 2: 2D lattice Boltzmann harness and the diodicity of the baseline

Deliverables:

- `lbm.py`: D2Q9 TRT, numba `@njit(parallel=True)` stream-collide kernel,
  half-way bounce-back on the rasterised wall mask, velocity inlet
  (regularised or Zou-He, parabolic profile) and fixed-pressure outlet, with
  straight inlet and outlet extension channels of 10 w to let the profile
  develop. Convergence by the change in total pressure drop over 1000 steps
  falling below 1e-5 relative, with a step cap. Lattice resolution a
  parameter (channel width in lattice units, default 30).
- `diodicity.py`: for each Re in {25, 50, 100, 200, 300} run forward and
  reverse (the same mask, flow direction swapped), compute Δp between planes
  one w inside each extension, report Di, the pressure drops, the wall time
  and the Mach number (kept below 0.1). Writes `runs/<stamp>/results.json`,
  velocity-magnitude and streamline figures for both directions, and a Di
  versus Re plot. Multiprocess over Re.
- Validation, in `tests/` and reported:
  1. Poiseuille flow: Δp within 1% of the analytic value at three resolutions
     (second-order convergence shown).
  2. Symmetry: a straight channel and a fore-aft symmetric obstacle give
     Di = 1.000 ± 0.002 (catches boundary-condition bias).
  3. Resolution: the baseline at w = 20, 30, 40 lattice units; Di changes by
     less than 3% between the last two.
  4. Literature: single-stage and four-stage T45-R-style valves at
     Re 25–300 fall in the band in Phase 0 (Di 1.0–1.3 for one stage, rising
     with Re and with stage count). Any disagreement is reported, not tuned
     away.
- Cost estimate for the sweep from measured wall time per case, written into
  the Phase 2 report, with a 60-second CUDA smoke test of the same kernel on
  the 1050 Ti if numba.cuda works there (a bonus, not a gate).

Rough budget: a 1500 x 300 lattice is 0.45 M cells; at roughly 100 M lattice
updates per second on 12 cores a case converges in minutes, so the baseline
set (5 Re x 2 directions) runs in well under an hour locally.

Gate 2: you accept the solver as evidence (or ask for the OpenFOAM 3D
cross-check first; see Phase 3b).

### Phase 3: the RunPod optimisation sweep (planned here, provisioned only on your yes)

Deliverables of the planning step (no money spent):

- `sweep/`: the objective (maximise Di at Re = 200, or the mean of Di over
  Re 100–300, your call), the design space (N 2–8, w 2–4 mm, α 30–60°,
  R 1–2.5 w, pitch, within a 150 x 60 mm plate), the printability constraints
  as hard rejections, and the method: a Latin-hypercube screen of about 200
  designs, then Bayesian optimisation (scikit-optimize or optuna) for about
  100 more, each design scored at two or three Re in both directions.
- A CUDA version of the kernel (numba.cuda), tested on the 1050 Ti, with the
  CPU version as the reference; a container or a plain `pip`/`conda` bootstrap
  script for the pod; result files pulled back to `runs/` and plotted.
- A costed plan with live prices read from the RunPod catalogue at the time
  (GPU per-hour price, CPU pod alternative, network volume), the estimated
  wall time from Phase 2's measured throughput, and a spend cap. The
  MultiScale RunPod recipe is reused as written.
- Phase 3b (optional, same gate): the top three designs re-run in 3D with
  OpenFOAM-14 from the MultiScale `ms-cfd` image on a CPU pod, to put a 3D
  number on the winner before printing it.

Gate 3: you say yes to a specific GPU type, hourly price and spend cap. Only
then is a pod created, and it is stopped when the sweep is done.

### Phase 4: printing the baseline through Edwin

- Final `tesla_valve.stl` (and `tesla_valve_lid.stl` if printing the lid) in
  the job folder, with the Edwin pipeline rerun: `fit`, `slice`,
  `render-blender`, `estimate`; pictures and the estimate line shown.
- Printing needs your explicit yes in the conversation, the printer on, idle
  and homed, the Jetson up, and `--timelapse`; you run it through `/part`.
  Every command sent to the printer is reported.
- Afterwards: the acrylic lid cut or printed, the bolts, the tube, a photo
  into the job folder, and an artefact sweep into `assets/` here.

### Phase 5 (after the sweep): print the optimised design

Same as Phase 4 for the winner, with a side-by-side card: baseline Di versus
optimised Di at Re = 200, the two layouts, the 3D cross-check if done.

## Repository layout

```
D:\Source\TeslaValve\
  PLAN.md  README.md  CLAUDE.md  environment.yml  .gitignore
  teslavalve\   geometry.py  mesh.py  lbm.py  diodicity.py  cli.py  __main__.py
  sweep\        objective.py  runpod_plan.md  (Phase 3)
  tests\
  runs\         results and small figures (committed); large fields ignored
  assets\       end-of-phase artefacts
  docs\         phase reports, decisions
```

Parts folder, written by `cli.py geometry --out` and by Edwin:
`3DParts\tesla_valve\tesla_valve.{stl,scad,params.json,plan.png}` plus Edwin's
previews, G-code, Blender pictures, estimate and log.

## Phase 0 gate: answers (2026-10-29)

1. T45-R baseline and open-channel-plus-lid form: agreed.
2. Tubing: none to hand; the port bore stays 4.2 mm for 4 mm OD (2 mm ID)
   silicone tube, a common size; `port_d_mm` is one parameter if another
   tube turns up.
3. Sweep objective (Claude's pick): maximise Di at Re = 200, recording Di at
   Re = 100 and 300 for each candidate. Re = 200 is where the lab measurements
   say the asymmetry switches on, and for the printed channel (hydraulic
   diameter 3.4 mm) it is water at 0.06 m/s, about 0.7 mL/s, a syringe or a
   small head of water.
4. OpenFOAM 3D cross-check only for the optimised design (Phase 3b after the
   sweep), not before the first print.
5. `teslavalve` conda env created (conda-forge only).


## Phase 2 gate: findings and the question (2026-10-29)

The solver passes its checks (Poiseuille within 0.3%, symmetric obstacle
Di = 1.000, mass balance 1e-4, Di stable to 0.2% from 0.15 mm to 0.075 mm
cells). Two solver faults were found and fixed on the way, and a weakly
damped acoustic mode at Re 300 is averaged out by block-mean convergence; all
three are written up in the report.

The baseline T45-R valve is a weak diode: Di = 0.999 at Re 25 and 50, 1.003 at
Re 100, 1.007 at Re 200, about 1.01 at Re 300; one stage gives 1.000 to
1.002. The trends with Re and stage count are right, the level is at the
bottom of the published band. The flow fields show why: the straight main
channel is a bypass, and only 10 to 18% of the flow goes round a loop in
either direction, less as Re rises. A sweep over angle, radius, pitch and
stage count alone would be polishing a flat objective.

Gate 2 asks two things:

1. Accept the 2D solver as the evidence for the sweep (or ask for the
   OpenFOAM 3D cross-check of the baseline first).
2. Allow the parameterisation to grow by one or two parameters before the
   sweep, so the optimiser can break the bypass: a throat (the direct path
   between a stage's two junctions narrowed to `throat_w_mm`) and/or an
   offset (the main channel jogs by `offset_mm` at each stage, Tesla's own
   planform in the limit). Both keep the printing rules and the mesh and
   solver paths unchanged.

Two settings for Phase 3 that fall out of the report: the objective is
Di_valve (the whole-domain Di is diluted by however much straight channel
the domain has), and the extensions are 5 w (cheaper, and free of the
acoustic standing wave seen at 10 w).

## Phase 2 gate: answer (2026-10-29)

Proceed to Phase 3; add the throat and offset parameters first; objective
Di_valve; 5 w extensions.

## Phase 3 gate: findings and the questions (2026-10-29)

Delivered: `throat_w_mm` and `offset_mm` in the geometry (68 geometry tests,
all watertight), the `sweep/` package (space, objective, screen / refine /
rescore / report, 6 tests), the cooperative float32 CUDA kernel (matches the
CPU solver to four figures, env `tv-cuda`), `sweep/bootstrap.sh`, and the
costed plan `sweep/runpod_plan.md` from the catalogue read of 2026-10-29.

Findings: at Re 200 the throat and the offset both make the valve *worse*
(Di_valve 0.97 to 0.99 against the baseline's 1.015); the loop is a parallel
resistor there. At Re 400 (w = 40) the baseline's flow becomes unsteady and
its time-mean Di_valve is about 1.18 (soft: ±140% swing, 6% flux mismatch,
needs a w = 60 check), while the throat+offset design stays nearly steady at
1.02: the ramps suppress the separation that does the rectifying.

Gate 3 asks two things, in this order:

1. Objective Re: A, Re 200 as planned (≈ $4, 4 h, flat landscape, CPU
   fallback exists); B, Re 300 (≈ $6, nearly as flat); C, Re 400
   time-averaged (≈ $8 to $19, 6 to 18 h plus rescore, the regime where the
   valve works, no CPU fallback, two small code changes first). Recommended:
   C, with the w = 60 baseline check on the pod first and a fall-back to A
   if it does not reproduce the rectification.
2. The pod: GPU type, cloud, hourly price and spend cap, one row of the table
   in the report (recommended: RTX 4090 secure EU-RO-1 at $0.89/h, cap $20
   for A or $30 for C).

## Phase 3 gate: answer and the sweep result (2026-10-30)

Gate 3 answer from the user: option C (Di_valve time-averaged at Re 400,
w 40, w 60 baseline check first, fall back to A if it did not reproduce),
RTX 4090 secure cloud EU-RO-1 at $0.89/h, spend cap $30.

Done: pod `ewxiqskrh3o67x` created 03:34 UTC, w 60 check passed (Di_valve
1.235 vs 1.177 at w 40), sweep of 301 designs plus 10 rescores ran 04:24 to
14:02 UTC, results pulled and checksummed, pod stopped 14:04 UTC and
confirmed EXITED by a read; billed $8.49 (`sweep/runpod_plan.md`).

Result (`docs/PHASE3_REPORT.md` section 7): no design beats the baseline's
time-mean Di_valve 1.25 at Re 400 with confidence; the noisy w 40 leaders fell
back at w 60. The refine found a steady 2-stage family (channel 2.0 mm,
throat 0.6 w, offset about 1 w) at Di_valve 1.09 to 1.14 that holds across
Re 200 to 400 where the baseline drops to 1.01; best confirmed candidate
r2-0004 (1.142 +- 0.05 at Re 400, plate 73 x 28 mm). Caveats: the objective
did not penalise noise, the refine's placeholder tell made it collapse onto
one family, and three bounds were hit.

Gate 3b answers (2026-10-30, the user): (1) r2-0004 is the optimised design for
the 3D cross-check and Phase 5 [done]; (2) no second sweep for now [done]; (3) [done 14:20 UTC: the pod was
terminated on the user's word, confirmed by get-pod 404 and an empty list-pods].
Phase 4 (print the baseline through Edwin) still needs an explicit yes.
Nothing printed, nothing committed.

## Flow movies at Re 400 (2026-10-30, laptop CPU)

The sweep kept no flow fields, so the movies were made from fresh runs with
`tools/tracer_movie.py` (Re 400, w 40, steady run_flow, 5000 tracers, 27 s
each, Blender 4.3). Data in `runs/movie_r2_0004/` and `runs/movie_base_re400/`.

- r2-0004: `3DParts/tesla_valve_r2_0004/tesla_valve_r2_0004_flow.mp4`. Both
  directions converged (forward 240k steps, reverse 120k). Part files built
  by `python -m teslavalve geometry --params runs/sweep/report/r2-0004_params.json
  --name tesla_valve_r2_0004 --lid` (73.4 x 28.0 x 6.0 mm, watertight).
- baseline: `3DParts/tesla_valve/tesla_valve_flow_re400.mp4`. Forward
  converged (120k); reverse did NOT converge in 400k steps (dp 3.09e-3 to
  3.78e-3 cycling, mass balance 0.94): the flow is unsteady there, so the
  movie shows tracers in one frozen instant of that flicker, not the flicker
  itself. A faithful baseline movie needs a time-resolved field sequence
  (follow-up, not done).
- The movie tool's single-snapshot Di (whole domain, straight runs included)
  is 1.03 for r2-0004 and 1.12 for the baseline; the sweep's time-mean
  Di_valve (1.14 and 1.25) is the number to quote.

## After Gate 3b (2026-10-30): print prep done, 3D check planned

- Phase 5 prep: Edwin `fit`, `slice`, `render-blender`, `estimate` run on
  `tesla_valve_r2_0004` (nothing sent to the printer): 1 h 17 min, 9.0 g,
  29 layers, 96 x 50 x 6 mm on the bed with skirt and brim, no problems.
  Baseline (Phase 4) was prepared 2026-10-29: 2 h 51 min, 20.7 g, 29 layers.
  Both prints wait for the user's explicit yes through `/part`, with
  `--timelapse`.
- Phase 3b plan (3D OpenFOAM cross-check of r2-0004): extrude the shapely
  channel polygon (`ValveGeometry.channel`, one polygon with island holes) to
  the 4 mm depth, mesh it (snappyHexMesh or gmsh, whichever the image has),
  laminar incompressible run at Re 400 in both directions with the same
  5 w straight extensions as the 2D case, and compare Di and Di_valve with
  the 2D time-mean values (1.142 at Re 400). Two places to run it:
  - locally: `ms-dev` WSL2 already holds `ghcr.io/cjforman/ms-cfd:0.1.0`
    (OpenFOAM-14), 10 cores, 12 GB. BUT on 2026-10-30 11:58 the Windows
    System log recorded NTFS event 141 "Delayed Write Failed" on
    `D:\WSL\ms-dev\ext4.vhdx` (194.5 GB image, D: has 337 GB free and reports
    Healthy) while a `docker run` test wrote to it; the distro's root went
    read-only and it then failed to start (Wsl/Service/CreateInstance/E_FAIL).
    Not repaired here: the user decides (wsl --shutdown and retry, then fsck
    of the ext4 image if needed).
  - on a CPU pod: from today's catalogue read, Compute-Optimized `cpu3c`
    secure cloud is $0.03 per vCPU-hour (32 vCPU = 16 cores = $0.96/h, HIGH
    availability in EU-RO-1 and 13 other data centres); the MultiScale
    RunPod recipe (`D:\Source\MultiScale\docs\setup\RUNPOD.md`) covers the
    GHCR credential and SSH. Needs the user's yes on type, price and cap.

## Phase 4: baseline print started (2026-10-30 13:47 local)

On the user's yes: `python agent.py <printer-ip> print tesla_valve --tool 2
--yes --timelapse` from `D:\Source\Edwin`. Printer was unhomed: G28 sent,
homed 13:47:23; SafeZ park check passed (5.95 mm part, SafeZ 65 mm); no
empty-bed reference image exists, so the bed check only took
`bed_before.jpg` (camera sees the frame, little bed) and continued; USB
upload on COM7, 1.95 MB in 10.7 s, size-verified, CRC b8e45f5b; M32 at
13:47:51, file selected 13:47:53; timelapse running to
`3DParts/tesla_valve/timelapse/`. Estimate 2 h 51 min. Log
`3DParts/tesla_valve/agent_20261030_134654.log`.
Finished 2026-10-30 16:41 local (2 h 53 min against the 2 h 51 min estimate):
job completed, printer idle, link 9770 requests with 0 retries and 0
reconnects, timelapse 34 frames -> `3DParts/tesla_valve/timelapse/timelapse.mp4`,
final frame shows a clean plate. Part still on the bed; lid, bolts and the
photo into the job folder remain (Phase 4 close-out). Phase 5 (print
r2-0004, 1 h 17 min) and Phase 3b (3D check) wait for the user.

## Phase 5: r2-0004 print started (2026-10-30 16:54 local)

On the user's yes, bed cleared by the user: `python agent.py <printer-ip>
print tesla_valve_r2_0004 --tool 2 --yes --timelapse`. G28 (unhomed after
the previous job), homed 16:54:24; SafeZ check passed; bed picture only
(no reference); USB upload 1.45 MB in 9.8 s, CRC 2eeb0d8a; M32 16:54:50,
file selected 16:54:52; timelapse to `3DParts/tesla_valve_r2_0004/timelapse/`.
Estimate 1 h 17 min.
Finished 2026-10-30 18:14 local (1 h 19 min against 1 h 17 min): job
completed, printer idle, link 4542 requests with 0 retries, timelapse 36
frames -> `3DParts/tesla_valve_r2_0004/timelapse/timelapse.mp4`, final frame
clean. Both parts now printed. Remaining: lids, bolts and photos into the
job folders; the Phase 5 side-by-side card (baseline vs r2-0004: Di across
Re, the two layouts); Phase 3b 3D cross-check (ms-dev WSL disk fault to be
looked at by the user, or a cpu3c pod at $0.96/h on the user's yes).
Nothing committed.

## Phase 3b (2026-10-30 23:30 on): 3D OpenFOAM cross-check of r2-0004, started

- WSL fault diagnosed: `D:\WSL` (and the `ms-dev` distro folder) carried the
  NTFS *Compressed* attribute, so the 194 GB `ext4.vhdx` had 1 772 256
  fragments; NTFS event 141 "Delayed Write Failed" fired on it at 11:58, 14:02,
  14:03 and 23:28 whenever the distro wrote hard, the ext4 inside went
  read-only and the distro stopped starting. Fix in progress: compressed flag
  cleared on the three folders (directory flag only), the image copied
  uncompressed to `D:\WSL\ms-dev-new\ext4.vhdx`, to be swapped in; the
  original is kept until the copy proves itself.
- `tools/of3d.py`: gmsh prism mesh of the 2D simulation polygon (ext 5 w)
  extruded to half depth with a symmetry plane, OpenFOAM-14 steady laminar
  (foamRun incompressibleFluid) in the `ms-cfd:0.1.0` image via Docker in
  `ms-dev`, developed rectangular-duct inlet profile, dp between the 2D planes
  by slab averages, Di_valve with the analytic duct Poiseuille drop of the
  straight runs. Runs: Re 400 and 200, forward and reverse, in `runs/of3d/r2-0004/`.

## Phase 3b result (2026-10-31 11:50): r2-0004 does not rectify at the printed depth

Full account in `docs/PHASE3B_REPORT.md`; figure `docs/of3d_profiles.png`;
runs in `runs/of3d/r2-0004/` (3D), `runs/of3d/r2-0004_2d/` (2D control, w/24)
and `runs/of3d/r2-0004_2d_w48/` (mesh check).

| r2-0004, Di_valve | Re 200 | Re 400 |
|---|---|---|
| 2D LBM (Phase 3 sweep) | 1.044 | 1.142 (reverse run unconverged, mass balance 0.973) |
| 2D OpenFOAM, same mesh and code as 3D | 1.044 | 1.062 (1.064 at w/48) |
| 3D OpenFOAM, 4 mm deep, symmetry at half depth | **0.993** | **0.979** |

- The pipeline is sound: OpenFOAM in true-2D mode reproduces the LBM to three
  figures at Re 200 and matches its forward drop within 1.3 percent at Re 400.
  The LBM's 1.14 at Re 400 came from its one unconverged, mass-leaking reverse
  run; the better 2D value is 1.06. Doubling the in-plane resolution moves the
  OpenFOAM number by 0.2 percent.
- Within one solver, adding the floor and lid at depth/width 1.9 removes the
  rectification entirely: about 0.35 dynamic pressures of symmetric friction are
  added inside the valve section and the second-stage-exit asymmetry that
  carried the 2D effect disappears. The printed r2-0004 is a symmetric resistor
  across the whole Re range the sweep optimised over.
- Demo headline: the 2D optimum does not transfer to the printed depth and the
  3D check caught it. Phase 5 card (`docs/phase5_card.png`) now carries the 3D
  values for r2-0004 and marks the baseline as not run in 3D.
- Next, if the project continues (new phase, new gate): a depth-aware objective
  in the sweep (Hele-Shaw drag -12 nu u / d^2 in the 2D LBM), or channels 3 to 5
  times deeper than wide, or a higher Re; then re-run the 3D check on the new
  pick. Not started.
- WSL: the uncompressed `ext4.vhdx` swapped in at 00:34 on 2026-10-31 carried all
  of Phase 3b (about 11 h of solver time, 0 ext4 errors in dmesg). Offline e2fsck
  of the image: see the report, section 5.
