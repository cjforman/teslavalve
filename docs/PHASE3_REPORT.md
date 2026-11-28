# Phase 3 report: throat and offset, the sweep machinery, and the costed Runpod plan (2026-10-29)

Nothing has been provisioned and nothing printed. Gate 3 is at the end.

## 1. The two new geometry parameters

`teslavalve/geometry.py` grew two parameters, both zero (off) by default so
the Phase 1 baseline and its STL are unchanged:

- **`throat_w_mm`**: the direct path between a stage's two junctions is
  narrowed to this width from the island side, with 45° tapers, starting
  one wall past each mouth's fillet. Added from the island side so the
  wall-thickness filter (a morphological opening at half the wall) cannot
  erase it, which it would do to a bump under 0.8 mm on the outer wall.
  Allowed values: 0, or between the 2 mm print minimum and the channel width.
- **`offset_mm`**: after each junction b the main channel jogs this far to
  the side *away from* that stage's loop, with 45° ramps, and returns to the
  axis before the next junction (or before the outlet port). Reverse flow
  then climbs the ramp into b with its momentum pointing up the loop mouth.
  For alternating designs the jog sits on the next stage's loop side, so it
  must be back on axis a computed distance before that junction
  (`_leg_clearance`, from the next leg's edge line and the wall), and the
  pitch has to leave room: the geometry rejects an offset that does not fit
  with a message saying how much pitch is missing.

The mesh needed one change on the way: earcut (the cap triangulator) emits
overlapping sliver triangles on some of the offset polygons, so the caps are
now triangulated by GEOS's constrained Delaunay routine in shapely 2.2,
mapped back onto the exact ring vertices so caps and walls share them bit
for bit. `tests/test_geometry.py` has 68 cases (27 of them throat, offset and
both across 30/45/60° and 2/3/4 mm), all watertight to 0.1% in volume.

![plan](../runs/p3_plan_both.png)

## 2. Do they help? Not at Re 200

Baseline-sized valve (4 stages, 3 mm channel, 45°, R 4.5 mm), 0.15 mm cells
(w = 20), 5 w extensions, Re 200, both directions converged:

| design | Di (whole domain) | Di_valve | forward Δp | reverse Δp | run |
|---|---|---|---|---|---|
| baseline | 1.0101 | 1.0151 | 3.009e-3 | 3.040e-3 | `runs/p3_base` |
| throat 2.0 mm | 0.9884 | 0.9827 | 3.088e-3 | 3.052e-3 | `runs/p3_throat20` |
| offset 2.0 mm | 0.9804 | 0.9705 | 3.013e-3 | 2.954e-3 | `runs/p3_offset20` |
| both | 0.9908 | 0.9859 | 2.913e-3 | 2.886e-3 | `runs/p3_both` |
| both, loops on one side | 0.9946 | 0.9915 | 2.818e-3 | 2.803e-3 | `runs/p3_both_same_side` |

Both levers push flow into the loops as intended, and both make the valve
*worse* at Re 200. The reverse pressure drop goes **down** when the offset is
added (2.954 against 3.040) even though the channel got longer: at this
Reynolds number the loop is a parallel resistor, and feeding it more flow
lowers the total resistance rather than creating a head-on collision loss.
The throat raises the forward drop more than the reverse one (the narrowed
path is in both directions, the junction asymmetry is weak). The inertial
mechanism a Tesla valve relies on has simply not switched on at Re 200 in
this family of geometries. That is consistent with Nguyen et al. (2021),
whose measured diodicity is about 1 below Re ≈ 100 and only rises steeply
past Re ≈ 200 to 300 (their Re is on the hydraulic diameter, ours on the
channel width, so the numbers are not directly comparable, but the picture
is the same).

### Re 400: the mechanism switches on, and the flow stops being steady

To see whether the picture changes once inertia matters, the baseline and the
throat+offset design were run at Re 400 on the 0.075 mm lattice (w = 40, the
finest the stability bound Re/w ≤ 10 allows), 5 w extensions, 400 000 steps
allowed per direction (45 minutes each on this CPU):

| design | direction | Δp (block mean) | spread in last block | mass balance | converged | run |
|---|---|---|---|---|---|---|
| baseline | forward | 3.088e-3 | 28% | 1.0014 | yes, 120k steps | `runs/p3_base_re400` |
| baseline | reverse | 3.455e-3 | 280% | 0.9415 | no, block means 3.35 to 3.78e-3 over the last 200k steps | |
| both (throat 2.0, offset 2.0) | forward | 3.057e-3 | 1.6% | 1.0002 | yes, 140k steps | `runs/p3_both_re400` |
| both | reverse | 3.100e-3 | 24% | 0.9997 | no, block means 3.07 to 3.11e-3 | |

Time-averaged: baseline Di 1.12, **Di_valve 1.18**; throat+offset Di 1.014,
Di_valve 1.021.

Three things to read off this, in order of confidence:

1. **The baseline's reverse flow is unsteady at Re 400.** The pressure drop
   never settles; the block means wander by ±6% and within a block the signal
   swings by almost three times its mean. The forward flow is unsteady too
   (28% swing) but its mean is stable. This is the regime change the
   literature places between Re 200 and 300 on the hydraulic diameter: flow
   separates at the loop junctions and the loop return collides with the
   main stream rather than merging. At Re 300 on the same geometry (Phase 2,
   w = 30, 5 w) both directions were clean to 0.6%.
2. **The time-mean rectification is real but the number is soft.** Di_valve
   1.18 is a 200k-step average of a signal that oscillates by ±140%, and the
   reverse run's inlet and outlet fluxes disagree by 6% at the end, where the
   steady runs agree to 0.1%. A 6% flux mismatch in a nominally incompressible
   solver means the density field is sloshing, so the block mean is an
   estimate to perhaps ±10%, not a measurement to four figures; it needs a
   w = 60 repeat (2.3 x the cells, 1.5 x the steps, about 2.5 h here) before it
   is quoted as the baseline's diodicity at Re 400.
3. **The throat and offset make the flow steadier and the valve worse,
   again.** The combined design is nearly steady forward (1.6%) and much
   calmer in reverse (24% against 280%), and scores 1.02 against the
   baseline's 1.18. Smoothing the junction with the 45° ramps appears to
   suppress the very separation that does the rectifying. That is the
   opposite of the Phase 2 hypothesis (that the levers would help by sending
   more flow round the loop), and it is the kind of thing a sweep is for: the
   objective is not flat at Re 400, and it does not point where intuition
   said it would.

What this means for the sweep is the question at Gate 3.

## 3. Sweep machinery (`sweep/`)

- `space.py`: nine variables in the unit cube. Channel width 2 to 4 mm,
  loop angle 30 to 60°, arc radius 1 to 2.5 w, leg 0 to 2.5 w, extra gap
  between stages 0.5 to 4 w, throat 0.5 to 1.0 w (1.0 = none; the 2 mm print
  floor wins), offset 0 to 1 w, alternating or not, and the stage count as a
  fraction of what fits in the 150 mm plate (2 up to 8). The pitch and the
  lead include whatever room the offset needs, so 95% of Latin-hypercube
  samples build (379 of 400; the rest are loop overlaps, no room for a
  throat, or too tall for 60 mm). Everything else is the Phase 1 baseline.
- `objective.py`: build, reject with the reason at no cost, else run the
  flow on the w = 20 lattice with 5 w extensions and score Di_valve at
  Re 200; optional extra Re recorded, divergence and errors caught and
  logged so the sweep never stops on one design.
- `run.py`: `screen` (Latin hypercube, seeded, baseline included), `refine`
  (optuna TPE when installed, otherwise perturbations of the top 10),
  `rescore` (top designs at w = 30 and Re 100/200/300), `report` (table and
  score-versus-variable figure). One JSON line per design, appended as soon
  as it is done; a rerun skips what is already there; `--workers N` runs N
  designs at a time in subprocesses for a CPU pod.
- `tests/test_sweep.py`: 6 tests. A four-design smoke run on a 0.3 mm
  lattice took 50 s per design; one random design (3 stages, 2.5 mm, 57°,
  throat 0.91 w, offset 0.33 w, loops on one side) scored 1.025 against the
  baseline's 1.014 on that coarse grid, which says the landscape is not
  flat even if it is low.

## 4. The CUDA kernel, second version

`teslavalve/lbm_cuda.py`: float32 populations, collide and stream as
separate passes (the first version recomputed each neighbour's collision
nine times), and one cooperative launch running thousands of steps with a
grid sync between phases. It needed the CUDA device-runtime library
(`cuda-cudart-dev`) in the env and the kernel's `_Kernel` object for
`max_cooperative_grid_blocks`.

| case | nodes | first version (µs/step) | second version (µs/step) | M node-updates/s |
|---|---|---|---|---|
| Poiseuille W = 20 | 4 800 | 1 546 | 146 | 33 |
| valve w = 20, 5 w | 35 200 | | 831 | 42 |
| valve w = 30, 5 w | 79 255 | 2 734 | 1 662 | 48 |
| valve w = 40, 5 w | 140 771 | 4 761 | 2 747 | 51 |

Poiseuille Δp is 1.0038 of the analytic value (the CPU gives 1.0033), and
the baseline at Re 200, w = 20 gives Di 1.0101 / Di_valve 1.0152 on the GPU
against 1.0101 / 1.0151 on the CPU, in 162 s against 201 s. The laptop GPU
has 6 streaming multiprocessors and allows 24 resident blocks under
cooperative launch, so this is still a small fraction of what the kernel
does on a datacentre card; the plan treats the datacentre number as an
expectation to be measured in the pod's first ten minutes.

## 5. Cost (details and the catalogue read in `sweep/runpod_plan.md`)

From the Runpod catalogue read of 2026-10-29 (pods, CUDA ≥ 12.8):

| option | price (read) | stock (read) | sweep wall time | cost | cap |
|---|---|---|---|---|---|
| RTX 4090, secure, EU-RO-1 | $0.89/h | HIGH | ≈ 4 h with setup | ≈ $4 | $20 |
| RTX 4090, community | $0.34/h | same pools | ≈ 4 h | ≈ $1.5 | $10 |
| A40 48 GB, secure | $0.59/h | HIGH (CA-MTL-1, EU-SE-1) | ≈ 4 h | ≈ $3 | $15 |
| CPU cpu3c 32 vCPU | $0.96/h | HIGH | ≈ 7 h, CPU code as is | ≈ $7 | $25 |

Recommended: the secure RTX 4090 at $0.89/h, cap $20, with the CPU pod as the
fallback if the kernel misbehaves there. `sweep/bootstrap.sh` sets a pod up
from a plain CUDA image (Miniforge, the env, the CUDA 12.8 libraries,
optuna), runs the tests and the CUDA smoke test, and writes `run_sweep.sh`
for the three stages under `nohup`; results come back as JSON lines with
`runpodctl receive`.

## 6. Gate 3

Nothing is created until you say yes in this conversation to a specific GPU
type, cloud, hourly price and spend cap. Before the GPU choice, the Re 400
result raises a question about the objective itself; the cost depends on the
answer, so it comes first.

### Question 1: which Reynolds number does the sweep optimise?

| option | objective | lattice | per design (both directions) | expected on an RTX 4090 | sweep (300 designs + rescore) | cost at $0.89/h | CPU-pod fallback |
|---|---|---|---|---|---|---|---|
| A: as planned | Di_valve at Re 200 | w = 20 (grid Re 10) | 2 x ~100k steps on ~35k nodes, steady | ~15 s | ≈ 2.3 h, call it 4 h | ≈ $4, cap $20 | yes, ≈ 7 h, ≈ $7 |
| B: Re 300 | Di_valve at Re 300 | w = 30 | 2 x ~150k steps on ~80k nodes, steady | ~45 s | ≈ 5 h, call it 7 h | ≈ $6, cap $20 | yes, ≈ 20 h, ≈ $20 |
| C: Re 400, time-averaged | mean Di_valve over the last 200k of 400k steps at Re 400 | w = 40 | 2 x 400k steps on ~140k nodes, unsteady | 75 to 220 s | 6 to 18 h, plus a w = 60 rescore of the top 10 (≈ 3 h) | $8 to $19, cap $30 | no: 45 min per design here, ≈ $70 on the CPU pod |

The 4090 times are the laptop's measured step costs (0.83 / 1.66 / 2.75 ms
at w 20 / 30 / 40) scaled by the ratio of memory bandwidth, 9 to 10 x, with a
spread for how well the kernel scales; the pod's first ten minutes measure
the real figure and the plan is re-costed from it before the screen starts.

The case for A: it is cheap, every design converges to a steady state, the
machinery is tested end to end at exactly these settings, and the CPU pod is a
genuine fallback if the GPU kernel misbehaves. The case against: at Re 200
every design tried so far scores between 0.97 and 1.03, so the "optimised"
valve would differ from the baseline by a per cent or two, which is not much
of a demo.

The case for C: it is the regime where the valve rectifies (the baseline's
time-mean Di_valve is around 1.18, the throat+offset design 1.02; the
landscape has structure), and it matches the published picture of where Tesla
valves work. The case against: the flow is unsteady, so the objective becomes
a time average that is noisy to a few per cent per design (the optimiser
copes with noise but needs more samples), the w = 40 lattice is at the
stability bound and some designs will diverge (caught and logged, but
wasted), the baseline's own Re 400 number is not yet confirmed at w = 60, and
there is no CPU fallback at this cost. It also needs two small code changes
before the sweep: a fixed-window time average in `sweep/objective.py` in
place of the convergence test, and the GPU solver wired in (one line per
direction, planned anyway).

B is the hedge: steady, cheap, but Phase 2 found Di_valve 1.009 to 1.013 for
the baseline there, so it is nearly as flat as A.

Recommendation: **C**, with the w = 60 check of the baseline at Re 400 run on
the pod first (ten minutes there, 2.5 hours here) and the plan re-costed from
the measured step time before any design is screened. If the w = 60 check
does not reproduce the Re 400 rectification within 10%, stop at that point
(under $1 spent) and fall back to A. If you would rather have the certain,
cheap result, A is ready to start as it stands.

### Question 2: the pod

A yes to one row (from the Runpod catalogue read of 2026-10-29, repeated
before the create):

| GPU | cloud | price | stock | cap for A | cap for C |
|---|---|---|---|---|---|
| RTX 4090 24 GB (recommended) | secure, EU-RO-1 | $0.89/h | HIGH | $20 | $30 |
| RTX 4090 24 GB | community | $0.34/h | same pools, interruptible | $10 | $15 |
| A40 48 GB | secure, CA-MTL-1 or EU-SE-1 | $0.59/h | HIGH | $15 | $25 |
| cpu3c 32 vCPU (fallback for A only) | secure | $0.96/h | HIGH | $25 | n/a |

On your yes: the create goes in with the CUDA floor 12.8 and no network
volume, `sweep/bootstrap.sh` sets the pod up and runs the tests and the CUDA
smoke test, the step time is read, the plan is re-costed in one line, and the
sweep starts under `nohup`. Results come back as JSON lines every 30 minutes;
the pod is stopped as soon as the final file is retrieved and the stop is
confirmed by a read. Every Runpod command is reported as it is sent.

## 7. Sweep results (2026-10-30, RTX 4090 pod `ewxiqskrh3o67x`)

Settings, as decided at Gate 3 (option C): objective Di_valve time-averaged
at Re 400 on the w = 40 lattice with 5 w extensions, 600k steps per
direction with the mean over the last 400k; screen of 200 Latin-hypercube
designs plus the baseline, refine of 100 (optuna TPE), rescore of the top 10
at w = 60 and Re 400 / 300 / 200. Pod time 10.5 h, billed $8.49 (GPU $8.42,
disk $0.07; `list-pod-billing` read at 14:05 UTC), against the $30 cap.
Raw results: `runs/sweep/{screen,refine,final}.jsonl`, `runs/sweep/sweep.log`,
figures in `runs/sweep/report/`.

### Headline

**No design beats the baseline at Re 400 with confidence.** Of 290 designs
that ran (11 were rejected as unprintable), three scored above the baseline's
1.256 at w = 40, and all three are noisy (quarter-window scatter 0.2 to 2.2).
At w = 60 one of them is level with the baseline and the other two fall below
it:

| design | w 40, Re 400 | w 60, Re 400 | noise (w 60) | Re 300 | Re 200 | plate mm |
|---|---|---|---|---|---|---|
| baseline (4 stages, w 3.0, alternating) | 1.256 | **1.253** | 0.04 | 1.010 | 1.014 | 129 x 41 |
| s1-0090 (6 stages, w 2.5, throat 0.62, offset 0.17) | 1.400 | 1.268 | 0.22 | 0.992 | 0.987 | 130 x 29 |
| s1-0095 (2 stages, w 3.7, throat 0.58) | 1.678 | 1.190 | 0.42 | 1.004 | 0.999 | 100 x 38 |
| s1-0188 (3 stages, w 3.6) | 1.385 | 0.917 | 0.22 | 0.933 | 0.999 | 134 x 50 |
| r2-0004 (2 stages, w 2.1, throat 0.67, offset 0.65, non-alternating) | 1.132 | **1.142** | 0.05 | 1.056 | 1.044 | 73 x 28 |
| r2-0052 (2 stages, w 2.0, leg 0.11, throat 0.62, offset 0.99, alternating) | 1.096 | 1.095 | 0.00 | 1.091 | 1.079 | 75 x 28 |
| r2-0076, r2-0017 (same family) | 1.09 | 1.09 | 0.00 | 1.09 | 1.08 | 76 x 29 |
| s1-0121 (2 stages, w 2.2, offset 0.93) | 1.101 | 1.093 | 0.03 | 0.989 | 0.981 | 77 x 32 |
| s1-0151 (2 stages, w 3.8, offset 0.67) | 1.192 | 0.970 | 0.12 | 1.006 | 1.005 | 98 x 39 |

(`noise` is the forward and reverse quarter-window scatters added in
quadrature; the w = 60 baseline agrees with the gate check of section 6 at
1.235, within 1.5%. Figure: `runs/sweep/report/rescore_vs_re.png`.)

The second finding is the useful one. **The refine converged on a steady
family** (2 stages, channel 2.0 mm, leg 0.0 to 0.2 w, throat 0.6 w, offset
0.95 to 1.0 w, alternating) that rectifies by 9% with no unsteadiness at all,
and keeps 8 to 9% at Re 300 and 200, where the baseline falls to 1%. The
best confirmed candidate is r2-0004, a non-alternating cousin with offset
0.65 w: Di_valve 1.142 +- 0.05 at Re 400, 1.056 at Re 300, 1.044 at Re 200, on
a plate 73 x 28 mm, half the baseline's footprint. Its rectification comes
from the asymmetric junction (the island-side throat and the jog away from
the loop) rather than from vortex separation, which is why it does not
switch off below Re 400 and does not flicker.

So there are two different "optimised" answers: the baseline keeps the
highest time-mean at Re 400 (1.25, but unsteady and only at Re 400), and the
r2 family is steady and robust at a lower level (1.09 to 1.14 across Re 200
to 400, smaller plate). Plan drawings of the two candidates:
`runs/sweep/report/r2-0004_plan.png`, `runs/sweep/report/r2-0052_plan.png`.

### What the design space says (screen of 189 successful designs)

| statistic | value |
|---|---|
| median Di_valve | 0.999 (quartiles 0.993 to 1.070 over screen + refine) |
| designs below 1 (anti-rectifying) | 101 of 290 |
| designs above 1.1 | 7 of 290 |
| steady designs (noise < 0.01) | 201 of 290; 36 have noise above 0.2 |
| score vs channel width | Spearman -0.30 (p 3e-5): narrow channels score higher |
| score vs alternate | -0.26 (p 3e-4): alternating loops score lower on average |
| score vs gap ratio | -0.22 (p 0.003): closer loops score higher |
| score vs n_stages | median 1.00 for N 2 to 5; stage count does not help at Re 400 |
| noise vs channel width, loop angle, alternate | +0.30, +0.29, +0.28: wide channels and steep loops go unsteady |
| score vs noise | -0.25: unsteady designs are on average worse, and the noisy high scores did not survive w = 60 |

Rejections (11): seven because the throat (minimum 2.0 mm) does not fit
between junctions at small arc radius, two plates over 150 x 60 mm, two
loops merged by a small pitch. Wall time: median 86 s per design at w = 40,
480 to 850 s per rescore at w = 60 (three Reynolds numbers, six runs).

### Caveats

1. **Noisy scores are not scores.** The w = 40 leaders (1.68, 1.40, 1.39)
   had scatters of 0.8, 0.2 and 2.2 and lost 0.1 to 0.5 at w = 60. The
   objective should penalise `noise` (or demand scatter below 5% before a
   score counts); it did not, so the top of the w = 40 ranking is
   unreliable while the steady part of it is sound.
2. **The refine was not a proper Bayesian optimisation.** `sweep.run refine`
   proposes all 100 designs up front and tells optuna the best known score
   as a placeholder for each, so the sampler collapsed onto its own early
   proposals: 95 of the 100 refine designs are in the 2-stage, 2.0 mm family
   and the refine median is 1.07. That family's steadiness and Re-robustness
   are real (confirmed at w = 60), but the refine did not search around the
   screen's leaders. The fix is a sequential ask / evaluate / tell loop,
   which costs nothing extra on a GPU because the runs are serial anyway.
3. **Bounds were hit**: channel width at its lower bound 2.0 mm, offset at
   its upper bound 1.0 w, leg at its lower bound. A second sweep should
   widen those (channel 1.5 mm needs a finer lattice; offset above 1 w
   needs the pitch check in `geometry.py`).
4. 2D, laminar, time-averaged over 400k lattice steps; the Re 400 values of
   the unsteady designs still carry 4% (baseline) to 20% scatter. The 3D
   OpenFOAM cross-check planned for the optimised design is the next
   evidence step.

### Recommendation for Gates 3b / 4

Print the baseline as planned (Phase 4), and take **r2-0004** as the
optimised design for the OpenFOAM 3D cross-check and Phase 5, on the grounds
that it is steady, confirmed at w = 60, holds across Re 200 to 400, and is
half the plate. If the demo story should be "highest diodicity at the design
point", the baseline already is that and the sweep has shown that the throat
and offset levers do not raise it. A second, noise-penalised sweep with the
sequential refine and widened bounds would cost about the same ($8 to $10)
and is the natural follow-up if a stronger steady design is wanted.
