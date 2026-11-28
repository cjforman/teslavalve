#!/usr/bin/env python
"""Where the valve loses its pressure: excess loss along the flow, per OpenFOAM case.

For each case the slab-averaged pressure p(x) is taken along the channel axis
and the excess over a straight channel is accumulated from the inlet plane,

    E(s) = [p_in - p(s)] - G_s * L_straight(s),

s = distance downstream of the inlet plane, L_straight(s) = the length of
straight lead-in/lead-out channel traversed so far (the valve section between
the first and last junction, less one channel width each side, is not
subtracted), in units of the dynamic pressure 0.5 U^2. G_s is the developed
straight-channel gradient (rectangular duct in 3D, plane Poiseuille in 2D). E
is flat in the straight runs and climbs through the valve section; its value
at the outlet plane is the valve-only drop of the summary, whose
reverse/forward ratio is Di_valve. Reverse cases are
plotted against distance from their own inlet, so the two directions traverse
the junctions in opposite order.

  python tools/of3d_profile.py --out docs/of3d_profiles.png \
      --panel "2D, Re 400" runs/of3d/r2-0004_2d/Re400_fwd runs/of3d/r2-0004_2d/Re400_rev \
      --panel "3D, Re 400" runs/of3d/r2-0004/Re400_fwd runs/of3d/r2-0004/Re400_rev
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from of3d import MM, build, load_params, read_field, straight_gradient  # noqa: E402

SERIES = {"fwd": "#2a78d6", "rev": "#eb6834"}   # the card's validated pair
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e2dd"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
                     "text.color": INK, "axes.labelcolor": INK_2, "axes.edgecolor": GRID, "xtick.color": GRID,
                     "ytick.color": GRID, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
                     "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE})


def excess_profile(case: str, bin_w_mm: float = 0.5):
    out = os.path.dirname(os.path.abspath(case))
    info = json.load(open(os.path.join(out, "mesh_info.json")))
    setup = json.load(open(os.path.join(case, "setup.json")))
    tdir = max((float(d), d) for d in os.listdir(case) if d.replace(".", "", 1).isdigit() and float(d) > 0
               and os.path.isfile(os.path.join(case, d, "p")))[1]
    C = read_field(os.path.join(case, "constant", "C"), vector=True)
    V = read_field(os.path.join(case, "constant", "Vc"))
    p = read_field(os.path.join(case, tdir, "p"))
    x = C[:, 0] / MM
    edges = np.arange(info["x_in_mm"], info["x_out_mm"] + bin_w_mm, bin_w_mm)
    idx = np.clip(np.digitize(x, edges) - 1, 0, len(edges) - 2)
    pv = np.bincount(idx, weights=p * V, minlength=len(edges) - 1)
    vv = np.bincount(idx, weights=V, minlength=len(edges) - 1)
    ok = vv > 0
    xc = 0.5 * (edges[:-1] + edges[1:])[ok]
    pm = (pv[ok] / vv[ok])
    u = setup["u_mean"]
    G = straight_gradient(info, u)
    fwd = setup["direction"] == "fwd"
    x_in_plane, x_out_plane = (info["plane_in_mm"], info["plane_out_mm"]) if fwd else (info["plane_out_mm"], info["plane_in_mm"])
    s = (xc - x_in_plane) if fwd else (x_in_plane - xc)
    order = np.argsort(s)
    s, pm = s[order], pm[order]
    p_in = np.interp(0.0, s, pm)
    xa, xb = info["valve_xa_mm"], info["valve_xb_mm"]
    s_a, s_b = ((xa - x_in_plane), (xb - x_in_plane)) if fwd else ((x_in_plane - xb), (x_in_plane - xa))
    L_straight = np.clip(s, 0, s_a) + np.clip(s - s_b, 0, None)
    E = ((p_in - pm) - G * L_straight * MM) / (0.5 * u * u)
    m = (s >= 0) & (s <= abs(x_out_plane - x_in_plane))
    geo = build(load_params(os.path.join(out, "params.json"))) if os.path.isfile(os.path.join(out, "params.json")) else None
    junctions = [(a, b) for a, b, _ in geo.junctions] if geo else []
    if not junctions:
        junctions = [(info["valve_xa_mm"] + info["channel_w_mm"], info["valve_xb_mm"] - info["channel_w_mm"])]
    spans = [((a - x_in_plane), (b - x_in_plane)) if fwd else ((x_in_plane - b), (x_in_plane - a)) for a, b in junctions]
    return dict(s=s[m], E=E[m], direction=setup["direction"], Re=setup["Re"], spans=spans,
                E_end=float(np.interp(abs(x_out_plane - x_in_plane), s[m], E[m])), two_d=bool(info.get("two_d")),
                label=os.path.basename(case))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--panel", nargs="+", action="append", metavar=("TITLE", "CASE"), required=True)
    ap.add_argument("--out", default="docs/of3d_profiles.png")
    ap.add_argument("--bin", type=float, default=0.5, help="slab width, mm")
    a = ap.parse_args()
    n = len(a.panel)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4.2), sharey=True, squeeze=False)
    for ax, panel in zip(axes[0], a.panel):
        title, cases = panel[0], panel[1:]
        profs = [excess_profile(c, a.bin) for c in cases]
        for sp in profs[0]["spans"]:
            ax.axvspan(*sp, color=GRID, alpha=0.6, lw=0, zorder=0)
        for pr in profs:
            ax.plot(pr["s"], pr["E"], color=SERIES[pr["direction"]], lw=2, zorder=3,
                    label=f"{'forward' if pr['direction'] == 'fwd' else 'reverse'}  {pr['E_end']:.3f}")
        ends = {pr["direction"]: pr["E_end"] for pr in profs}
        if "fwd" in ends and "rev" in ends and ends["fwd"] > 0:
            title += f"   Di_valve {ends['rev'] / ends['fwd']:.3f}"
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xlabel("distance from the inlet plane, mm")
        ax.grid(True, axis="y", color=GRID, lw=0.8)
        ax.legend(frameon=False, loc="upper left", title="excess loss at the outlet plane, in 0.5 U²", title_fontsize=9)
        for pr in profs:
            print(f"{title}: {pr['label']}: E_end {pr['E_end']:.4f}  spans {['%.1f-%.1f' % s for s in pr['spans']]}")
    axes[0][0].set_ylabel("excess loss over a straight channel, E / (0.5 U²)")
    fig.text(0.01, 0.01, "shaded: the junction spans of the two stages (r2-0004); reverse runs are plotted from their own inlet",
             fontsize=8.5, color=INK_2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print("->", a.out)


if __name__ == "__main__":
    main()
