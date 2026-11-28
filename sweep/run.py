"""Run the sweep.

    python -m sweep.run screen  --n 200 --seed 1 --out runs/sweep/screen.jsonl [--w-lat 20] [--workers 1]
    python -m sweep.run refine  --n 100 --seed 2 --from runs/sweep/screen.jsonl --out runs/sweep/refine.jsonl
    python -m sweep.run rescore --top 10 --from runs/sweep/*.jsonl --re 100 200 300 --w-lat 30 --out runs/sweep/final.jsonl
    python -m sweep.run report  --from runs/sweep/*.jsonl [--out runs/sweep/report]

Every evaluated design is one JSON line (design, params, status, score, the
per-Re results and the wall time), appended as soon as it is done, so a run
can be stopped and resumed: designs whose id is already in the output file
are skipped. ``--workers N`` evaluates N designs at a time in subprocesses,
each with NUMBA_NUM_THREADS = cores / N.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

from .space import NAMES, baseline_design, latin_hypercube, unit_to_design


def _read(paths) -> list:
    rows = []
    for pattern in paths:
        for path in sorted(glob.glob(pattern)):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        rows.append(json.loads(line))
    return rows


def _append(path: str, row: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, default=_jsonable) + "\n")


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def _kw(a) -> dict:
    return dict(w_lat=a.w_lat, res=a.re, max_steps=a.max_steps, tol=a.tol, backend=a.backend,
                avg_steps=a.avg_steps, score_re=a.score_re)


def _evaluate_many(jobs: list, a) -> None:
    """jobs: list of (id, design). Runs them with the settings in ``a``, appending to ``a.out``."""
    out, workers = a.out, a.workers
    done = {r["id"] for r in _read([out])} if os.path.exists(out) else set()
    todo = [(i, d) for i, d in jobs if i not in done]
    print(f"{len(todo)} designs to run ({len(done)} already in {out})", flush=True)
    if workers <= 1:
        from .objective import evaluate
        for k, (i, d) in enumerate(todo):
            r = evaluate(d, **_kw(a))
            r["id"] = i
            _append(out, r)
            print(f"[{k + 1}/{len(todo)}] {i}: {r['status']} score {r['score']:.4f} ({r['seconds']} s) "
                  f"{r.get('reason', '')}", flush=True)
        return
    # subprocess pool: each worker evaluates one design per call
    threads = max(1, (os.cpu_count() or 1) // workers)
    env = dict(os.environ, NUMBA_NUM_THREADS=str(threads))
    running = []
    queue = list(todo)
    while queue or running:
        while queue and len(running) < workers:
            i, d = queue.pop(0)
            cmd = [sys.executable, "-m", "sweep.run", "one", "--w-lat", str(a.w_lat), "--max-steps", str(a.max_steps),
                   "--tol", str(a.tol), "--backend", a.backend, "--avg-steps", str(a.avg_steps),
                   "--re", *[str(x) for x in a.re], *(["--score-re", str(a.score_re)] if a.score_re is not None else []),
                   "--id", str(i), "--design", json.dumps(d), "--out", out]
            running.append((i, subprocess.Popen(cmd, env=env)))
        time.sleep(2.0)
        still = []
        for i, proc in running:
            if proc.poll() is None:
                still.append((i, proc))
            else:
                print(f"design {i} finished (exit {proc.returncode})", flush=True)
        running = still


def cmd_one(a) -> int:
    from .objective import evaluate
    d = json.loads(a.design)
    r = evaluate(d, **_kw(a))
    r["id"] = a.id
    _append(a.out, r)
    print(f"{a.id}: {r['status']} score {r['score']:.4f} ({r['seconds']} s)")
    return 0


def cmd_screen(a) -> int:
    U = latin_hypercube(a.n, a.seed)
    jobs = [(f"s{a.seed}-{k:04d}", unit_to_design(u)) for k, u in enumerate(U)]
    if a.with_baseline:
        jobs.insert(0, ("baseline", baseline_design()))
    _evaluate_many(jobs, a)
    return 0


def cmd_refine(a) -> int:
    """Refinement around the screen's results: optuna's TPE if installed, else
    Gaussian perturbations of the top designs (sigma 10% of each range)."""
    rows = [r for r in _read(a.src) if r["status"] == "ok" and np.isfinite(r["score"])]
    if not rows:
        print("no successful designs to refine from", file=sys.stderr)
        return 2
    rows.sort(key=lambda r: -r["score"])
    rng = np.random.default_rng(a.seed)
    try:
        import optuna  # noqa: F401
        have_optuna = True
    except ImportError:
        have_optuna = False
    jobs = []
    if have_optuna:
        import optuna
        from .space import VARIABLES
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=a.seed))
        for r in rows:
            u = _design_to_unit(r["design"])
            study.add_trial(optuna.trial.create_trial(
                params={n: float(x) for n, x in zip(NAMES, u)},
                distributions={n: optuna.distributions.FloatDistribution(0.0, 1.0) for n in NAMES},
                value=float(r["score"])))
        for k in range(a.n):
            t = study.ask({n: optuna.distributions.FloatDistribution(0.0, 1.0) for n in NAMES})
            u = np.array([t.params[n] for n in NAMES])
            jobs.append((f"r{a.seed}-{k:04d}", unit_to_design(u)))
            # tell optuna a provisional value so later asks spread out; replaced by the real run offline
            study.tell(t, float(rows[0]["score"]))
        print(f"refine: {a.n} TPE proposals from {len(rows)} prior designs")
    else:
        top = rows[:max(1, a.top)]
        for k in range(a.n):
            base = _design_to_unit(top[k % len(top)]["design"])
            u = np.clip(base + rng.normal(0.0, 0.1, size=len(NAMES)), 0.0, 1.0)
            jobs.append((f"r{a.seed}-{k:04d}", unit_to_design(u)))
        print(f"refine: {a.n} perturbations of the top {len(top)} designs (optuna not installed)")
    _evaluate_many(jobs, a)
    return 0


def _design_to_unit(d: dict) -> np.ndarray:
    from .space import VARIABLES
    u = []
    for n in NAMES:
        lo, hi, kind = VARIABLES[n]
        if kind == "float":
            u.append((float(d[n]) - lo) / (hi - lo))
        elif kind == "int":
            u.append((int(d[n]) - lo + 0.5) / (hi - lo + 1))
        else:
            u.append(1.0 if d[n] else 0.0)
    return np.clip(np.array(u), 0.0, 1.0)


def cmd_rescore(a) -> int:
    rows = [r for r in _read(a.src) if r["status"] == "ok" and np.isfinite(r["score"])]
    rows.sort(key=lambda r: -r["score"])
    jobs = [(r["id"] + "-final", r["design"]) for r in rows[:a.top]]
    _evaluate_many(jobs, a)
    return 0


def cmd_report(a) -> int:
    rows = _read(a.src)
    ok = [r for r in rows if r["status"] == "ok" and np.isfinite(r["score"])]
    status = {}
    for r in rows:
        status[r["status"]] = status.get(r["status"], 0) + 1
    print(f"{len(rows)} designs: {status}")
    ok.sort(key=lambda r: -r["score"])
    print(f"{'id':<14} {'Di_valve':>8} {'noise':>6} {'Di':>7} {'N':>2} {'w':>4} {'ang':>4} {'R/w':>4} {'leg/w':>5} {'gap/w':>5} {'thr':>4} {'off':>4} alt  plate")
    for r in ok[:a.top]:
        d = r["design"]
        print(f"{r['id']:<14} {r['score']:8.4f} {r.get('noise', float('nan')):6.3f} {r.get('Di', float('nan')):7.4f} {r['params']['n_stages']:>2} {d['channel_w_mm']:4.1f} "
              f"{d['loop_angle_deg']:4.0f} {d['arc_ratio']:4.2f} {d['leg_ratio']:5.2f} {d['gap_ratio']:5.2f} "
              f"{d['throat_ratio']:4.2f} {d['offset_ratio']:4.2f} {'y' if d['alternate'] else 'n':>3}  {r.get('plate_mm')}")
    if ok:
        secs = [r["seconds"] for r in ok]
        print(f"wall time per successful design: median {np.median(secs):.0f} s, max {max(secs):.0f} s")
    if a.out and ok:
        os.makedirs(a.out, exist_ok=True)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(3, 3, figsize=(12, 9))
        for ax, n in zip(axes.ravel(), NAMES):
            xs = [float(r["design"][n]) for r in ok]
            ys = [r["score"] for r in ok]
            ax.scatter(xs, ys, s=10, alpha=0.6)
            ax.set_xlabel(n)
            ax.set_ylabel("Di_valve (score)")
            ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "score_vs_variable.png"), dpi=130)
        with open(os.path.join(a.out, "top.json"), "w", encoding="utf-8") as f:
            json.dump(ok[:a.top], f, indent=1, default=_jsonable)
        print(f"figure and top designs in {a.out}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--w-lat", type=int, default=20)
        sp.add_argument("--re", type=float, nargs="+", default=[200.0])
        sp.add_argument("--workers", type=int, default=1)
        sp.add_argument("--max-steps", type=int, default=400_000)
        sp.add_argument("--tol", type=float, default=2e-4)
        sp.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
        sp.add_argument("--avg-steps", type=int, default=0, help="time-average over the last N steps (unsteady flow)")
        sp.add_argument("--score-re", type=float, default=None, help="Re the score is taken at (default: first --re)")
        sp.add_argument("--out", required=True)

    s = sub.add_parser("screen"); common(s)
    s.add_argument("--n", type=int, default=200); s.add_argument("--seed", type=int, default=1)
    s.add_argument("--with-baseline", action="store_true"); s.set_defaults(fn=cmd_screen)
    r = sub.add_parser("refine"); common(r)
    r.add_argument("--n", type=int, default=100); r.add_argument("--seed", type=int, default=2)
    r.add_argument("--top", type=int, default=10); r.add_argument("--from", dest="src", nargs="+", required=True)
    r.set_defaults(fn=cmd_refine)
    f = sub.add_parser("rescore"); common(f)
    f.add_argument("--top", type=int, default=10); f.add_argument("--from", dest="src", nargs="+", required=True)
    f.set_defaults(fn=cmd_rescore)
    o = sub.add_parser("one"); common(o)
    o.add_argument("--id", required=True); o.add_argument("--design", required=True); o.set_defaults(fn=cmd_one)
    p = sub.add_parser("report")
    p.add_argument("--from", dest="src", nargs="+", required=True); p.add_argument("--top", type=int, default=15)
    p.add_argument("--out", default=None); p.set_defaults(fn=cmd_report)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
