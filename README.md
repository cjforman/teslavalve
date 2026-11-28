# TeslaValve

A Tesla valve fluid rectifier designed by simulation and printed on the E3D
ToolChanger. See `PLAN.md` for the phases, decisions and literature benchmarks.

Status (2026-10-31): Phases 0 to 3b delivered and both parts printed.
The Re 400 sweep ran on an RTX 4090 pod (301 designs, $8.49, pod terminated):
no design beats the baseline's time-mean Di_valve 1.25 at Re 400 in 2D, and a
steady 2-stage family holds 1.04 to 1.14 across Re 200 to 400; its best,
r2-0004, was chosen at Gate 3b. The 3D OpenFOAM cross-check then showed that
r2-0004 does not rectify at the printed 4 mm depth (Di_valve 0.98 at Re 400,
0.99 at Re 200), while a true-2D OpenFOAM control reproduces the lattice
Boltzmann result wherever that converged. The 2D optimum does not transfer to
the printed depth; a depth-aware objective would be the next phase.
Reports: `docs/PHASE1_REPORT.md` (geometry and STL), `docs/PHASE2_REPORT.md`
(2D lattice Boltzmann solver, baseline diodicity), `docs/PHASE3_REPORT.md`
(throat and offset parameters, sweep machinery, CUDA kernel, costs),
`docs/PHASE3B_REPORT.md` (3D cross-check), `docs/phase5_card.png` (comparison
card).

Layout: `teslavalve/` (geometry, mesh, solver, CUDA twin, CLI), `sweep/`
(design space, objective, runner, Runpod plan and bootstrap), `tests/`,
`tools/` (3D OpenFOAM pipeline `of3d.py`, loss profiles, comparison card,
movies), `runs/` (results; arrays, meshes and solver fields are not kept),
`assets/` (run drivers and logs per workpackage), `docs/`. Conda env `teslavalve`
(`environment.yml`); `tv-cuda` is a clone with the CUDA 12.8 libraries.

    python -m teslavalve geometry --out <dir> [--set key=value ...]
    python -m teslavalve diodicity --re 100 200 300 --w-lat 30 --ext 5 --out runs/<name>
    python -m teslavalve diodicity --re 400 --w-lat 40 --ext 5 --backend cuda --avg-steps 400000 --max-steps 600000 --out runs/<name>   # unsteady, time-averaged, GPU
    python -m sweep.run screen --n 200 --with-baseline --w-lat 40 --re 400 --backend cuda --avg-steps 400000 --max-steps 600000 --out runs/sweep/screen.jsonl
    python -m teslavalve.lbm_cuda            # in the tv-cuda env
