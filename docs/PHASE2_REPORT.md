# Phase 2 report: 2D lattice Boltzmann harness and the baseline diodicity (2026-10-29)

## What was built

- `teslavalve/lbm.py`: D2Q9 lattice Boltzmann, two-relaxation-time (TRT)
  collision, sparse storage of fluid nodes only, half-way bounce-back on the
  rasterised wall mask, pull streaming, a parabolic velocity inlet and a
  fixed-density outlet. The inlet and outlet nodes get their non-equilibrium
  part from the neighbouring fluid node, projected onto the stress modes
  (regularised; Guo's plain extrapolation and a pure-equilibrium variant are
  kept as options). The stream-collide loop is numba `@njit(parallel=True)`.
  Convergence: the relative spread of the pressure drop over the last five
  checks (every 1000 steps) below 2e-4; an unsteady flow reports the mean and
  the spread instead.
- `teslavalve/diodicity.py`: the valve channel with the port wells cut off and
  the main channel extended straight by 10 w at each end; forward and reverse
  flow on the same lattice at each Re; Δp between planes one w inside the
  ends; `Di = Δp_rev / Δp_fwd` plus `Di_valve`, the same after subtracting the
  analytic Poiseuille drop of the straight runs between the planes and the
  first and last junction. The mean speed U is chosen per Re so the lattice
  density varies by at most 2% (compressibility error under 1% in Δp), with
  Mach < 0.1. Results, field figures and a Di-versus-Re plot go to `runs/`,
  `results.json` rewritten after every Re.
- `python -m teslavalve diodicity [--params F] [--set k=v] --re 25 50 100 200 300 --w-lat 30 --out NAME`.
- `tests/test_lbm.py`: Poiseuille within 1% at W = 10 and 20 cells, mass
  balance to 1e-3, parabolic profile (peak 1.5 x mean within 2%); a fore-aft
  symmetric obstacle gives Di = 1.000 ± 0.002 at Re 60; the baseline lattice
  builds with the right inlet width; a low-tau stability case (tau 0.508,
  U 0.0385) converges within 2% of Poiseuille. 5 tests, 70 s.
- `teslavalve/lbm_cuda.py`: a first CUDA twin of the kernel, smoke-tested
  (see the last section); not used for any number in this report.

Re = U w / ν with w the channel width. For water in the 3 mm channel,
Re 200 is U = 0.067 m/s, 0.8 mL/s.

## Two solver problems found and fixed on the way

1. **TRT collision relaxed every opposite pair twice.** The first version
   looped over directions 1 to 4 and relaxed each (i, opposite) pair from both
   ends, so the effective rates were wrong and the wall sat in the wrong place.
   Found by the Poiseuille test (Δp 33% high at tau 0.6, drifting with tau).
   After the fix the wall is at the half-way point and Δp is within 0.3% at
   tau 0.6, the residual being compressibility.
2. **Divergence at tau below about 0.52.** The first full sweep died at
   Re 200 on the w = 20 and w = 30 lattices and at Re 300 everywhere, a few
   thousand steps in, always starting at the inlet column. Probes on a plain
   straight channel reproduced it, so the valve geometry is not the cause;
   the three inlet schemes (Guo, regularised, equilibrium) all diverge at the
   same step, so the boundary scheme is not the cause either. The cause is the
   TRT magic parameter: with Λ fixed at 3/16, the odd relaxation time
   tau⁻ = 1/2 + Λ/(tau − 1/2) reaches 25 at tau 0.508, and the barely-relaxed
   odd modes blow up. Measured on the straight channel at tau 0.508,
   U 0.0385 (W = 20):

   | Λ | tau⁻ | outcome | Δp / Poiseuille |
   |---|---|---|---|
   | 0.0001 (BGK-like) | 0.51 | stable | 1.020 |
   | 0.001 | 0.63 | stable | 1.018 |
   | 0.003 | 0.89 | stable | 1.015 |
   | 0.01 | 1.80 | stable | 1.003 |
   | 0.02 | 3.1 | diverges at step 91 000 | |
   | 0.05, 0.1, 3/16, 1/4 | 7 to 25 | diverges by step 2500 | |

   The stability map with Λ = 3/16 (straight channel, 8000 steps):

   | tau | U 0.01 | 0.02 | 0.03 | 0.04 | 0.05 |
   |---|---|---|---|---|---|
   | 0.505 | ok | div | div | div | div |
   | 0.508 | ok | div | div | div | div |
   | 0.510 | ok | ok | div | div | div |
   | 0.515 | ok | ok | ok | div | div |
   | 0.520 | ok | ok | ok | ok | div |
   | 0.530 | ok | ok | ok | ok | ok |

   Fix: `magic_for(tau) = min(3/16, 1.5 (tau − 1/2))`, which caps tau⁻ at 2
   and leaves the exact-wall value 3/16 untouched for tau ≥ 0.625. With it,
   the valve lattice at w = 30 runs at Re 200 and 300 in both directions;
   w = 20 at Re 300 (grid Reynolds number Re / w = 15) still diverges, which
   is an under-resolution limit and is simply not used. The price is a wall
   position that is no longer exactly viscosity-independent at low tau; the
   measured error is 0.3% in Δp at tau 0.508 and, because Di is a ratio of
   two runs on the same lattice at the same tau, it cancels to first order.
   The first sweep's w = 40 results (Λ = 3/16, tau 0.519 and 0.527, which did
   not diverge) are kept in `runs/old_magic316/` as a direct check of what the
   change does to Di: see the resolution table below.

## Results

All runs: 0.1 mm cells (w = 30), 10 w straight extensions, inlet speed set
per Re for a 2% density variation, block-mean convergence to 2e-4. Δp* is the
pressure drop over the whole measured length in units of ½ρU², forward /
reverse. Wall times are for both directions on 12 cores, some of them with
another job sharing the machine.

### Baseline, four stages (`runs/baseline_w30`)

| Re | U (lattice) | tau | Di | Di_valve | Δp* fwd / rev | Mach | mass balance fwd / rev | steps fwd / rev | min |
|---|---|---|---|---|---|---|---|---|---|
| 25 | 0.0111 | 0.5400 | 0.9986 | 0.9971 | 43.64 / 43.58 | 0.029 | 0.9998 / 0.9998 | 98k / 96k | 24 |
| 50 | 0.0157 | 0.5283 | 0.9986 | 0.9972 | 22.62 / 22.59 | 0.041 | 1.0001 / 1.0001 | 122k / 118k | 22 |
| 100 | 0.0222 | 0.5200 | 1.0034 | 1.0066 | 11.85 / 11.89 | 0.058 | 0.9998 / 0.9999 | 129k / 142k | 22 |
| 200 | 0.0314 | 0.5141 | 1.0069 | 1.0129 | 6.20 / 6.24 | 0.082 | 1.0000 / 1.0000 | 168k / 210k | 19 |
| 300 | 0.0385 | 0.5115 | 1.0070 | 1.0128 | 4.20 / 4.23 | 0.101 | 1.0002 / 1.0018 | 140k / 140k | 29 |

Figures: `runs/baseline_w30/fields_Re{25,50,100,200,300}.png` (speed maps
with streamlines, both directions) and `di_vs_re.png`.

Re 300 in reverse did not settle under the first convergence test (spread of
Δp over five samples): Δp oscillated by ±45% with a period of 2890 steps. The
period equals the domain length over the lattice sound speed (1687 / 0.577 =
2924 steps), and shortening the extensions from 10 w to 5 w (1387 cells)
moved it to 2500 steps (2404 predicted) and let it decay. It is a weakly
damped acoustic standing wave between the velocity inlet and the pressure
outlet, not vortex shedding. The solver now samples Δp every 200 steps and
declares convergence when two consecutive 20 000-step block means agree, and
the start-up ramp is 10 000 steps. Three runs pin the Re 300 number down:

| run | domain | reverse flow | Di | Di_valve |
|---|---|---|---|---|
| `baseline_w30_re300` (the row above) | 10 w | oscillating, block mean at 140k steps | 1.0070 | 1.0128 |
| `baseline_w30_re300_tight` | 10 w | oscillation slowly growing to 600k steps, block mean creeping up | 1.0137 | 1.0252 |
| `baseline_w30_ext5` | 5 w | decays, steady by 140k steps | 1.0060 | 1.0090 |

In the 10 w domain the mode is self-sustained and slowly growing, so its block
mean is only good to about half a percent and the "tight" run is the least
trustworthy of the three. The 5 w run is clean in both directions, and its
Re 200 control shows the extension length does not matter for the valve
itself: Di_valve 1.0127 at 5 w against 1.0129 at 10 w, while the whole-domain
Di moves from 1.0069 to 1.0085 simply because less straight channel dilutes
it. So the honest Re 300 statement is Di_valve = 1.009 to 1.013 and whole-
domain Di 1.006 to 1.007; the valve effect does not grow from Re 200 to
Re 300 in this geometry. Two consequences for Phase 3: the objective should
be Di_valve, not Di, and the sweep should use 5 w extensions (cheaper and
free of the acoustic mode).

### Single stage (`runs/single_w30`, 967 x 152 cells, 38 422 fluid)

| Re | U (lattice) | tau | Di | Di_valve | Δp* fwd / rev | Mach | mass balance fwd / rev | steps fwd / rev | min |
|---|---|---|---|---|---|---|---|---|---|
| 25 | 0.0147 | 0.5528 | 0.9994 | 0.9961 | 27.08 / 27.07 | 0.038 | 1.0000 / 1.0000 | 82k / 80k | 4 |
| 50 | 0.0208 | 0.5374 | 0.9994 | 0.9964 | 13.75 / 13.74 | 0.054 | 1.0000 / 1.0000 | 98k / 95k | 5 |
| 100 | 0.0294 | 0.5264 | 1.0009 | 1.0049 | 7.01 / 7.02 | 0.077 | 1.0000 / 1.0000 | 116k / 115k | 5 |
| 200 | 0.0415 | 0.5187 | 1.0019 | 1.0095 | 3.57 / 3.58 | 0.109 | 1.0000 / 1.0000 | 183k / 234k | 9 |
| 300 | 0.0500 | 0.5150 | 1.0013 | 1.0065 | 2.40 / 2.40 | 0.131 | 1.0000 / 1.0000 | 178k / 286k | 9 |

The short single-stage domain lets the speed cap (0.05) apply at Re 200 and
300, so the Mach number there is above the 0.1 target; the density variation
is still under 2% and both directions share it, so Di is unaffected to first
order. All ten runs were steady.

### Resolution (four stages, Re 100 and 200)

| cells per width | cell | fluid cells | Di at Re 100 | Di at Re 200 | Λ |
|---|---|---|---|---|---|
| 20 | 0.15 mm | 39 200 | 1.0029 | 1.0083 | capped |
| 30 | 0.10 mm | 88 255 | 1.0034 | 1.0069 | capped |
| 40 | 0.075 mm | 156 771 | 1.0033 | 1.0063 | capped |
| 40 (first sweep) | 0.075 mm | 156 771 | 1.0033 | 1.0065 | 3/16 |

Di itself changes by under 0.2% between w = 30 and w = 40, far inside the 3%
acceptance. The more honest measure is the excess Di − 1, which is 0.0069 at
w = 30 and 0.0063 at w = 40 for Re 200: the valve effect is resolved to
within about a fifth of itself, which is as good as a signal this small gets
on these grids. The magic-parameter cap changes Di at w = 40 by 0.0000 at Re 100
and 0.0002 at Re 200 (rows three and four), so the stability fix did not move
the answer.

### Against the literature

| | this solver (2D, w = 30) | published |
|---|---|---|
| single stage, Re 25 to 300 | 0.999 to 1.002 (Di_valve 0.996 to 1.010) | 1.0 to 1.3, rising with Re (band in PLAN.md) |
| four stages, Re ≤ 100 | 0.999 to 1.003 | Nguyen 2021: Di ≈ 1 below Re ≈ 100 |
| four stages, Re 200 | 1.007 (Di_valve 1.013) | Nguyen 2021: turns on near Re 200; Thompson 2014: up to 1.9 at Re 200 with 10 stages |
| four stages, Re 300 | 1.006 to 1.007 (Di_valve 1.009 to 1.013) | Nguyen 2021: ≈ 2 for Re 300 to 1500; Mohammadzadeh: 2.2 with 10 stages |
| trend with Re | rising to Re 200 (0.9986 → 1.0069), flat from 200 to 300 | rising |
| trend with stages | 4 stages above 1 stage at every Re ≥ 100 | rising |

The solver reproduces the two qualitative facts (Di rises with Re and with
stage count, and is 1 within 0.2% at Re ≤ 50) and sits at the very bottom of
the published band everywhere, below the single-stage T45-R values of about
1.1 to 1.3 at Re 200 to 300. The gap is the geometry, not the solver: see the
next section. The Poiseuille, symmetry and resolution checks say the solver
is measuring this geometry correctly, and the sign and ordering of the small
effects it finds are right.

## What the flow field says about the design

The speed maps (`runs/baseline_w30/fields_Re*.png`) show the reason for the
small diodicity: the main channel is a straight through-path, and in both
directions nearly all the flow stays in it. Measured on the w = 20 lattice
(`runs/loopflow_w20.json`, flux through each loop arm over the main-channel
flow):

| Re | forward, per loop | reverse, per loop |
|---|---|---|
| 100 | 0.15 to 0.16 | 0.17 to 0.18 |
| 200 | 0.10 to 0.11 | 0.11 to 0.12 |

The loop carries a sixth of the flow at Re 100 and a tenth at Re 200, and
reverse is only two or three points above forward. The fraction falls with Re
because inertia keeps the flow straight, which is the opposite of what a Tesla
valve needs: the reverse flow should be forced round the loop and re-injected
against itself. Tesla's 1920 planform and the valves in Nguyen et al. (2021)
have no straight bypass; their main channel is itself a zig-zag of segments
separated by the islands, so every reverse stream has to turn. The T45-R
sketch used here, with a straight main and a long side loop (loop path about
26 mm against 12.7 mm direct), is a weak valve at these Reynolds numbers, and
the sweep as planned (angle, radius, pitch, stages) would be polishing a flat
objective.

Recommendation for Gate 2: before the Runpod sweep, add one or two parameters
that break the straight bypass, so the optimiser has something to find:

1. a throat: the direct path between the two junctions of each stage narrowed
   to `throat_w_mm` (say 1.5 to 3 mm), which pushes flow into the loop in both
   directions and lets the junction angles do their work; or
2. an offset: the main channel jogs by `offset_mm` at each stage, so the
   direct path is no longer a straight line (Tesla's own planform in the
   limit).

Both keep the printability rules (walls ≥ 1.2 mm, channel ≥ 2 mm, open under
the lid) and the same mesh and solver path. The literature check for the
present geometry still holds as a solver check: Di ≈ 1 below Re 100 is what
Nguyen et al. measured for a valve with ten times the loop engagement.

## Cost of the Phase 3 sweep from the measured throughput

Measured on this machine (12 logical cores, numba parallel, nothing else
running), from the first sweep's logs:

| cells per width | fluid nodes | ms per step | M node-updates / s | steps per direction (Re 100 → 300) | minutes per Re, both directions |
|---|---|---|---|---|---|
| 20 | 39 200 | 0.95 | 41 | 100k to 110k | 3 |
| 30 | 88 255 | 3.1 | 28 | 130k to 400k | 14 to 40 |
| 40 | 156 771 | 5.2 | 30 | 170k to 280k | 32 to 47 |

Step counts grow with Re because the inlet speed, and with it the rate of
convergence, is capped by compressibility, and they grow with w² because
settling is diffusive. At w = 30 one design costs about 20 minutes for the
objective (Di at Re 200) and about 80 minutes for the full Re 100 / 200 / 300
record, so a 100-design sweep is 33 h or 130 h of this CPU. The four-stage
lattice is also 88 000 nodes, far below what one GPU saturates (dense D2Q9
codes reach 1000 to 3000 M node-updates per second on a 4090 or A100), so on
a GPU the cost per step is launch latency, of order 30 to 50 µs, and a
Re 200 case is 15 to 20 s; running many designs in one process, each in its
own CUDA stream, gets the GPU to its throughput and puts a 100-design,
three-Re sweep at well under an hour of one GPU. Phase 3 therefore costs
mostly engineering (the CUDA port of the kernel and its validation against
these CPU numbers, about a day) and very little compute; the live Runpod
prices and the GPU step time from the smoke test go into the Phase 3 plan.
A CPU-only fallback on a 32-vCPU pod runs about three designs at a time and
is the right choice only if the port slips.

## CUDA smoke test

The GTX 1050 Ti (compute capability 6.1, driver 581.57, 4 GB) is detected by
numba, but numba 0.68 no longer carries CUDA support: it needs the
`numba-cuda` package (conda-forge 0.9.0) plus the CUDA runtime libraries.
To keep the `teslavalve` env untouched while the sweeps ran, the test used a
clone (`tv-cuda`) with the conda-forge CUDA 12.8 libraries (`cuda-nvvm`,
`cuda-nvrtc`, `cuda-cudart`) and numba's built-in CUDA target; the separate
`numba-cuda` package would not solve against a CUDA 12 pin on this channel
mix, and CUDA 13 has dropped Pascal, so 12.x it is.

`teslavalve/lbm_cuda.py` is a first port of the kernel: the same sparse
layout, collision fused with pull streaming, bounce-back, the regularised
inlet and outlet. `python -m teslavalve.lbm_cuda` runs it:

| case | nodes | µs per step | M node-updates / s | check |
|---|---|---|---|---|
| Poiseuille W = 20, tau 0.6 | 4 800 | 1 546 | 3 | Δp / analytic 1.0034, peak / mean 1.4947 (same as CPU) |
| valve w = 30, Re 200 | 88 255 | 2 734 | 32 | finite, speeds sane |
| valve w = 40, Re 200 | 156 771 | 4 761 | 33 | finite |

So the port is right, and on this GPU it is exactly as fast as the 12-core
CPU, for two reasons that both go away on a sweep GPU: every step is three
Python-side kernel launches (about 1.5 ms of overhead per step on Windows,
which is the whole cost of the 4 800-node case), and the kernel is in double
precision, which the 1050 Ti runs at 1/32 rate. The Phase 3 kernel needs
float32 storage, many steps per launch (a device-side loop or a CUDA graph)
and several designs per launch to fill the GPU; the per-step figures in the
cost section above are what such a kernel reaches on a datacentre GPU, not
what this one does, and must be measured on the Runpod GPU before the sweep
is committed to.
