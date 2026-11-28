"""Vector/streamline plots of the saved movie fields, and the loop flow fraction per stage."""
import json
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "D:/Source/TeslaValve")
from teslavalve.geometry import ValveParams, build

OUT = "D:/Source/TeslaValve/runs/movie"
geo = build(ValveParams())
p = geo.params
axis_y = geo.ports[0].y
w = p.channel_w_mm

fields = {name: np.load(f"{OUT}/field_{name}.npz") for name in ("forward", "reverse")}
f0 = fields["forward"]
h = float(f0["h_mm"]); x0, y0 = (float(v) for v in f0["origin"])
nx, ny = f0["mask"].shape
xs = x0 + (np.arange(nx) + 0.5) * h
ys = y0 + (np.arange(ny) + 0.5) * h
U = float(f0["u_mean"])

# ---- loop flow fraction: flux in the main strip midway between the junctions vs the inlet flux
strip = np.abs(ys - axis_y) < w / 2 - 1e-9
report = {}
for name, f in fields.items():
    ux = np.nan_to_num(f["ux"]); rho = np.nan_to_num(f["rho"], nan=1.0)
    i_in = 40  # well inside the straight extension
    q_in = float((rho[i_in] * ux[i_in]).sum())
    rows = []
    for k, (a, b, side) in enumerate(geo.junctions):
        i = int(round((0.5 * (a + b) - x0) / h - 0.5))
        q_main = float((rho[i, strip] * ux[i, strip]).sum())
        rows.append(dict(stage=k + 1, side="above" if side > 0 else "below", x_mm=round(0.5 * (a + b), 1),
                         loop_fraction=round(1.0 - q_main / q_in, 3)))
    report[name] = rows
    print(name, "inlet flux", f"{q_in:.4f}", [(r["stage"], r["loop_fraction"]) for r in rows])
json.dump(report, open(f"{OUT}/loop_fractions.json", "w"), indent=1)

# ---- figure 1: whole plate, streamlines on a speed map, forward and reverse
fig, axes = plt.subplots(2, 1, figsize=(16, 6.2))
for ax, (name, f) in zip(axes, fields.items()):
    ux = np.nan_to_num(f["ux"]); uy = np.nan_to_num(f["uy"])
    sp = np.hypot(ux, uy) / U
    sp_m = np.ma.masked_where(~f["mask"], sp)
    im = ax.imshow(sp_m.T, origin="lower", extent=[xs[0], xs[-1], ys[0], ys[-1]], cmap="viridis", vmin=0, vmax=1.8,
                   interpolation="nearest")
    ax.set_facecolor("#555")
    ax.streamplot(xs, ys, ux.T, uy.T, density=(6, 1.2), color="white", linewidth=0.45, arrowsize=0.7,
                  broken_streamlines=False)
    for k, (a, b, s) in enumerate(geo.junctions):
        fr = report[name][k]["loop_fraction"]
        ax.text(0.5 * (a + b), axis_y + s * 14.5, f"loop {k+1}: {100*fr:.0f}% of flow", ha="center", va="center",
                fontsize=8, color="white", bbox=dict(fc="black", alpha=0.4, lw=0))
    ax.set_xlim(0, geo.size_mm[0]); ax.set_ylim(0, geo.size_mm[1])
    ax.set_aspect("equal"); ax.set_ylabel("mm")
    ax.set_title(f"{name}: Re 200, 2D lattice Boltzmann, streamlines on |u| / U_mean", fontsize=10)
axes[-1].set_xlabel("mm")
fig.colorbar(im, ax=axes, shrink=0.8, label="|u| / U_mean")
fig.savefig(f"{OUT}/flow_field_plate.png", dpi=140, bbox_inches="tight")
plt.close(fig)

# ---- figure 2: stage 1 zoomed, arrows (every 3rd cell) for forward and reverse
a, b, side = geo.junctions[0]
xlo, xhi = a - 12, b + 6
ylo, yhi = axis_y - 4, axis_y + 16
fig, axes = plt.subplots(1, 2, figsize=(16, 7.2))
for ax, (name, f) in zip(axes, fields.items()):
    ux = np.nan_to_num(f["ux"]); uy = np.nan_to_num(f["uy"])
    sp = np.hypot(ux, uy) / U
    sp_m = np.ma.masked_where(~f["mask"], sp)
    im = ax.imshow(sp_m.T, origin="lower", extent=[xs[0], xs[-1], ys[0], ys[-1]], cmap="viridis", vmin=0, vmax=1.8,
                   interpolation="nearest")
    ax.set_facecolor("#555")
    st = 3
    I = (xs >= xlo) & (xs <= xhi); J = (ys >= ylo) & (ys <= yhi)
    X, Y = np.meshgrid(xs[I][::st], ys[J][::st], indexing="ij")
    Ux = ux[np.ix_(I, J)][::st, ::st]; Uy = uy[np.ix_(I, J)][::st, ::st]
    M = f["mask"][np.ix_(I, J)][::st, ::st]
    ax.quiver(X[M], Y[M], Ux[M] / U, Uy[M] / U, color="white", scale=28, width=0.0022, headwidth=3.5, alpha=0.9)
    ax.set_xlim(xlo, xhi); ax.set_ylim(ylo, yhi); ax.set_aspect("equal")
    ax.set_xlabel("mm"); ax.set_ylabel("mm")
    fr = report[name][0]["loop_fraction"]
    ax.set_title(f"stage 1, {name}\narrows: velocity / U_mean, every 3rd cell; {100*fr:.0f}% of the flow takes the loop",
                 fontsize=10)
fig.colorbar(im, ax=axes, shrink=0.7, label="|u| / U_mean")
fig.savefig(f"{OUT}/flow_field_stage1.png", dpi=140, bbox_inches="tight")
plt.close(fig)
print("figures written")
