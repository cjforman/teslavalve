"""Plan drawing of a ValveGeometry (matplotlib, headless)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon as MplPolygon

from .geometry import ValveGeometry, polygon_rings


def plan_figure(geo: ValveGeometry, path: str, dpi: int = 150) -> None:
    p = geo.params
    W, H, Z = geo.size_mm
    fig_w = max(6.0, min(14.0, W / 12.0))
    fig, ax = plt.subplots(figsize=(fig_w, fig_w * (H + 18) / W))
    ax.add_patch(MplPolygon(polygon_rings(geo.plate)[0], closed=True, fc="#d9d9d9", ec="#444", lw=1))
    rings = polygon_rings(geo.channel)
    ax.add_patch(MplPolygon(rings[0], closed=True, fc="#9ecae1", ec="#08519c", lw=0.8))
    for r in rings[1:]:
        ax.add_patch(MplPolygon(r, closed=True, fc="#d9d9d9", ec="#08519c", lw=0.8))
    for b in geo.bolts:
        ax.add_patch(Circle((b.x, b.y), p.bolt_hole_d_mm / 2, fc="white", ec="#444", lw=0.8))
    for q in geo.ports:
        ax.add_patch(Circle((q.x, q.y), p.port_d_mm / 2, fc="white", ec="#08519c", lw=0.8, ls="--"))
    for c in geo.centrelines:
        xs, ys = c.xy
        ax.plot(xs, ys, color="#08519c", lw=0.5, alpha=0.5)
    ax.annotate("", xy=(geo.ports[1].x - 8, -3.5), xytext=(geo.ports[0].x + 8, -3.5),
                arrowprops=dict(arrowstyle="->", color="#08519c", lw=1.5))
    ax.text((geo.ports[0].x + geo.ports[1].x) / 2, -5.2, "forward flow", ha="center", va="top", fontsize=9, color="#08519c")
    ax.text(0, H + 2, f"{W:.1f} x {H:.1f} x {Z:.1f} mm   channel {p.channel_w_mm} mm wide, {p.channel_depth_mm} mm deep, "
            f"floor {p.floor_mm} mm   {p.n_stages} stages, loop {p.loop_angle_deg:.0f} deg, R {p.arc_radius_mm} mm, "
            f"pitch {p.stage_pitch_mm} mm   min wall {geo.notes.get('min_wall_mm')} mm",
            fontsize=8, va="bottom")
    ax.set_xlim(-2, W + 2)
    ax.set_ylim(-8, H + 8)
    ax.set_aspect("equal")
    ax.set_xlabel("mm")
    ax.set_ylabel("mm")
    ax.set_title("tesla_valve: plan view, open channel under a lid", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def flow_figure(lat, fwd, rev, info, r, path: str, dpi: int = 130) -> None:
    """Speed maps for the forward and reverse runs at one Re, with streamlines."""
    import numpy as np
    h = info["h_mm"]
    fig, axes = plt.subplots(2, 1, figsize=(14, 2 * 14 * lat.mask.shape[1] / lat.mask.shape[0] + 1.2))
    vmax = 0.0
    for res in (fwd, rev):
        rho, ux, uy = res.fields(lat)
        vmax = max(vmax, np.nanmax(np.hypot(ux, uy)))
    for ax, res, name in zip(axes, (fwd, rev), ("forward (+x)", "reverse (-x)")):
        rho, ux, uy = res.fields(lat)
        sp = np.hypot(ux, uy) / r["u_mean"]
        ext = [0, lat.mask.shape[0] * h, 0, lat.mask.shape[1] * h]
        im = ax.imshow(sp.T, origin="lower", extent=ext, cmap="viridis", vmin=0, vmax=vmax / r["u_mean"])
        xs = (np.arange(lat.mask.shape[0]) + 0.5) * h
        ys = (np.arange(lat.mask.shape[1]) + 0.5) * h
        step = max(1, lat.mask.shape[0] // 400)
        ax.streamplot(xs[::step], ys[::step], np.nan_to_num(ux.T)[::step, ::step], np.nan_to_num(uy.T)[::step, ::step],
                      density=(2.5, 0.8), color="white", linewidth=0.4, arrowsize=0.5)
        for px in (info["plane_in"], info["plane_out"]):
            ax.axvline((px + 0.5) * h, color="red", lw=0.6, ls="--")
        ax.set_title(f"Re {r['Re']:g} {name}: dp {res.dp:.3e} lattice units, "
                     f"{'converged' if res.converged else 'unsteady, spread %.1e' % res.unsteady_amplitude}", fontsize=9)
        ax.set_aspect("equal")
        ax.set_ylabel("mm")
    axes[-1].set_xlabel("mm")
    fig.colorbar(im, ax=axes, label="|u| / U_mean", shrink=0.8)
    fig.suptitle(f"Di = {r['Di']:.3f} (whole domain), Di_valve = {r['Di_valve']:.3f}", fontsize=11)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def di_figure(results: list, path: str, label: str = "", dpi: int = 150) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    re = [r["Re"] for r in results]
    ax.plot(re, [r["Di"] for r in results], "o-", label="Di, whole domain")
    ax.plot(re, [r["Di_valve"] for r in results], "s--", label="Di, valve section only")
    ax.axhline(1.0, color="grey", lw=0.6)
    ax.set_xlabel("Re = U w / nu")
    ax.set_ylabel("diodicity")
    ax.set_title(label or "Tesla valve diodicity (2D LBM)", fontsize=10)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
