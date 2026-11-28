"""Phase 5 comparison card: baseline Tesla valve versus the sweep's pick (r2-0004).

Renders one 16 x 9 inch figure (300 dpi, light background), left to right:
  1. the two plan layouts, drawn at the same mm scale;
  2. Di_valve against Re from the 2D lattice Boltzmann runs (time-averaged);
  3. a small facts table;
  4. the two printed parts, cropped from the timelapse final frames at the
     same pixel scale (same camera, same bed position).

All numbers and paths live in DATA / DESIGNS below. The "3D OpenFOAM check"
row and dashed 3D series are filled from --of3d, a JSON file of the form

  {"baseline": {"Re200": 1.03, "Re400": 1.19},
   "r2-0004":  {"Re200": 1.05, "Re400": 1.12}}

(values are Di_valve_3d; either Re key may be missing). A third design can be
added to DESIGNS later; the chart takes the next palette slot in fixed order.

Usage (from the project root, teslavalve env):
  python tools/phase5_card.py [--of3d path.json] [--out docs/phase5_card.png]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.transforms import offset_copy  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PARTS = Path(r"D:\OneDrive\work\Org\Forman\3DParts")  # read-only

# ---------------------------------------------------------------------------
# Data. Everything the card says comes from here.
# ---------------------------------------------------------------------------
TITLE = "Tesla valve: baseline versus the sweep's pick (r2-0004)"
SUBTITLE = (
    "301 designs screened in 2D on an RTX 4090 (9.6 h, \\$8.49); "
    "Re = U w / nu on the channel width; "
    "both parts printed 2026-10-30 on the E3D ToolChanger."
)
CHART_TITLE = "Diodicity of the valve section,\n2D lattice Boltzmann, time-averaged"

# Plate sizes are the plate itself, without the 11 mm brim. (The baseline's
# G-code extents including brim are 151 x 63 mm; r2-0004's are 96 x 50 mm.)
DESIGNS = {
    "baseline": {
        "name": "Baseline",
        "layout_label": "Baseline T45-R, 4 stages, 3.0 mm channel, 129 x 41 mm plate",
        "plan_png": PARTS / "tesla_valve" / "tesla_valve_plan.png",
        "plate_mm": (128.7271, 40.8428),
        "photo": PARTS / "tesla_valve" / "timelapse" / "frames" / "layer_9999_final.jpg",
        # (left, top, right, bottom) in the 1600 x 1200 frame; both boxes are
        # 760 x 450 px so the two parts appear at the same scale.
        "photo_crop": (350, 750, 1110, 1200),
        "print_date": "2026-10-30",
        "print_time": "2 h 53 min",
        # 2D LBM, time-averaged Di_valve; noise is the +- band where measured.
        "Re": [200, 300, 400],
        "Di": [1.014, 1.010, 1.253],
        "Di_noise": [None, None, 0.04],
        "facts": {
            "plate": "129 x 41 x 6 mm",
            "print_time": "2 h 53 min",
            "filament": "20.7 g",
            "di400": "1.25 \u00b1 0.04",
            "steady400": "no, vortex shedding",
            "of3d": "pending",
        },
    },
    "r2-0004": {
        "name": "r2-0004",
        "layout_label": "r2-0004, 2 stages, 2.1 mm channel, throat + offset, 73 x 28 mm plate",
        "plan_png": ROOT / "runs" / "sweep" / "report" / "r2-0004_plan.png",
        "plate_mm": (73.4, 28.0),
        "photo": PARTS / "tesla_valve_r2_0004" / "timelapse" / "frames" / "layer_9999_final.jpg",
        "photo_crop": (335, 747, 1095, 1197),
        "print_date": "2026-10-30",
        "print_time": "1 h 19 min",
        "Re": [200, 300, 400],
        "Di": [1.044, 1.056, 1.142],
        "Di_noise": [None, None, 0.05],
        "facts": {
            "plate": "73 x 28 x 6 mm",
            "print_time": "1 h 19 min",
            "filament": "9.0 g",
            "di400": "1.14 \u00b1 0.05",
            "steady400": "yes",
            "of3d": "pending",
        },
    },
}

FACT_ROWS = [  # (key, label)
    ("plate", "Plate size"),
    ("print_time", "Print time (measured)"),
    ("filament", "Filament"),
    ("di400", "Di_valve at Re 400 (2D)"),
    ("steady400", "Flow steady at Re 400"),
    ("of3d", "3D OpenFOAM check"),
]

Y_LIM = (0.95, 1.30)
PHOTO_AUTOCONTRAST = 0  # percent clipped per tail (luminance only); 0 = raw frame

# ---------------------------------------------------------------------------
# Palette: dataviz reference palette, light mode (references/palette.md).
# Categorical slots in fixed order; validated with validate_palette.py
# "#2a78d6,#eb6834" --mode light: all checks pass.
# ---------------------------------------------------------------------------
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]  # slot 1 blue, 2 orange, 3 aqua
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans"],
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": INK_2,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": INK_2,
    "ytick.labelcolor": INK_2,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
})


# ---------------------------------------------------------------------------
def plate_box_px(img: np.ndarray, plate_mm):
    """Locate the grey plate (#d9d9d9) in a plan PNG; return origin and px/mm."""
    a = img.astype(int)
    m = (np.abs(a[..., 0] - 217) < 4) & (np.abs(a[..., 1] - 217) < 4) & (np.abs(a[..., 2] - 217) < 4)
    rows, cols = m.sum(1), m.sum(0)
    ys = np.nonzero(rows > 0.3 * rows.max())[0]
    xs = np.nonzero(cols > 0.3 * cols.max())[0]
    x0, x1, y1 = xs.min() - 1, xs.max() + 1, ys.max() + 1  # include the 1 px outline
    px_per_mm = (x1 - x0) / plate_mm[0]
    return x0, y1, px_per_mm  # px of (0 mm, 0 mm), scale


def load_plan(design, margin=(1.5, 1.5, 7.3, 1.5)):
    """Crop a plan PNG to the plate plus the flow arrow; return (img, extent in mm)."""
    im = Image.open(design["plan_png"])
    if im.mode == "RGBA":
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[3])
        im = bg
    a = np.asarray(im.convert("RGB"))
    W, H = design["plate_mm"]
    ox, oy, s = plate_box_px(a, (W, H))
    left, right, below, above = -margin[0], W + margin[1], -margin[2], H + margin[3]
    c0, c1 = int(round(ox + left * s)), int(round(ox + right * s))
    r0, r1 = int(round(oy - above * s)), int(round(oy - below * s))
    c0, r0 = max(c0, 0), max(r0, 0)
    c1, r1 = min(c1, a.shape[1]), min(r1, a.shape[0])
    crop = a[r0:r1, c0:c1].copy()
    white = (crop >= 250).all(axis=2)  # page white -> card surface, no white box
    crop[white] = [int(SURFACE[i:i + 2], 16) for i in (1, 3, 5)]
    extent = ((c0 - ox) / s, (c1 - ox) / s, (oy - r1) / s, (oy - r0) / s)
    return crop, extent


def load_photo(design):
    im = Image.open(design["photo"]).convert("RGB").crop(design["photo_crop"])
    if PHOTO_AUTOCONTRAST:
        im = ImageOps.autocontrast(im, cutoff=PHOTO_AUTOCONTRAST, preserve_tone=True)
    return np.asarray(im)


def load_of3d(path):
    if not path:
        return {}
    data = json.loads(Path(path).read_text())
    out = {}
    for key, vals in data.items():
        if isinstance(vals, str):      # a note for the table instead of numbers, e.g. "not run"
            out[key] = vals
            continue
        pts = []
        for re_key, v in vals.items():
            if v is None:
                continue
            pts.append((int(re_key.lower().lstrip("re")), float(v)))
        out[key] = sorted(pts)
    return out


# ---------------------------------------------------------------------------
def fig_axes(fig, x, y_top, w, h):
    """Axes at a position given in inches (x from left, y_top from bottom)."""
    W, H = fig.get_size_inches()
    return fig.add_axes([x / W, (y_top - h) / H, w / W, h / H])


def fig_caption(fig, x, y_top, color, text, width_chars=48, fontsize=9.5):
    """Short line-key in the series colour, then the label in ink (wrapped)."""
    import textwrap
    W, H = fig.get_size_inches()
    ax = fig.add_axes([x / W, (y_top - 0.5) / H, 0.3 / W, 0.5 / H])
    ax.axis("off")
    ax.set_xlim(0, 0.3)
    ax.set_ylim(-0.5, 0)
    yk = -0.085
    ax.plot([0.0, 0.2], [yk, yk], color=color, lw=3, solid_capstyle="round", clip_on=False)
    if len(text) > width_chars and ", " in text:
        first, last = text.rsplit(", ", 1)
        text = first + "," + "\n" + last
    else:
        text = "\n".join(textwrap.wrap(text, width_chars))
    fig.text((x + 0.3) / W, y_top / H, text,
             ha="left", va="top", fontsize=fontsize, color=INK, linespacing=1.3)


def head(fig, x, y, text):
    W, H = fig.get_size_inches()
    fig.text(x / W, y / H, text, ha="left", va="top", fontsize=11.5,
             fontweight="semibold", color=INK, linespacing=1.25)


def draw_layouts(fig, x, width, row_tops):
    keys = list(DESIGNS)
    plans = [load_plan(DESIGNS[k]) for k in keys]
    span = max(ext[1] for _, ext in plans) - min(ext[0] for _, ext in plans)
    s = width / span  # inches per mm, shared by both layouts
    for i, (k, (img, ext)) in enumerate(zip(keys, plans)):
        w, h = (ext[1] - ext[0]) * s, (ext[3] - ext[2]) * s
        ax = fig_axes(fig, x, row_tops[i], w, h)
        ax.imshow(img, extent=ext, interpolation="lanczos")
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        ax.axis("off")
        fig_caption(fig, x, row_tops[i] - h - 0.08, SERIES[i],
                    DESIGNS[k]["layout_label"], width_chars=52)
        if i == len(keys) - 1 and w < width - 1.2:  # 20 mm scale bar in the spare space
            bx = x + w + 0.35
            by = row_tops[i] - h / 2
            sb = fig_axes(fig, bx, by + 0.2, 20 * s, 0.4)
            sb.axis("off")
            sb.set_xlim(0, 20)
            sb.set_ylim(0, 1)
            sb.plot([0, 20], [0.3, 0.3], color=INK_2, lw=1.5, solid_capstyle="butt")
            sb.plot([0, 0], [0.18, 0.42], color=INK_2, lw=1.0)
            sb.plot([20, 20], [0.18, 0.42], color=INK_2, lw=1.0)
            sb.text(10, 0.5, "20 mm", ha="center", va="bottom", fontsize=9, color=INK_2)


def draw_chart(ax, of3d):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0, pad=6)

    ax.axhline(1.0, color=AXIS, lw=1.2, zorder=1)
    ax.text(438, 0.993, "no rectification", ha="right", va="top", fontsize=9, color=MUTED)

    handles = []
    end_labels = []  # (x, y, text, fontsize, colour), placed after the y range is known
    lo, hi = Y_LIM
    for i, (k, d) in enumerate(DESIGNS.items()):
        c = SERIES[i]
        Re, Di = np.array(d["Re"]), np.array(d["Di"])
        ax.plot(Re, Di, color=c, lw=2, solid_joinstyle="round", solid_capstyle="round", zorder=3)
        for r, v, e in zip(Re, Di, d["Di_noise"]):
            if e:
                ax.errorbar(r, v, yerr=e, fmt="none", ecolor=c, elinewidth=1.0,
                            capsize=4, capthick=1.0, zorder=2)
        ax.plot(Re, Di, ls="none", marker="o", ms=8, mfc=c, mec=SURFACE, mew=2, zorder=4)
        end_labels.append((Re[-1], Di[-1], f"{d['name']}  {Di[-1]:.2f}", 10, INK))
        handles.append(Line2D([], [], color=c, lw=2, marker="o", ms=7, mfc=c, mec=SURFACE,
                              label=f"{d['name']}, 2D LBM"))
        pts = of3d.get(k)
        if pts and not isinstance(pts, str):
            r3, d3 = zip(*pts)
            ax.plot(r3, d3, color=c, lw=1.6, ls=(0, (4, 3)), marker="s", ms=6,
                    mfc=SURFACE, mec=c, mew=1.6, zorder=3)
            end_labels.append((r3[-1], d3[-1], f"{d['name']} 3D  {d3[-1]:.2f}", 9, INK_2))
            handles.append(Line2D([], [], color=c, lw=1.6, ls=(0, (4, 3)), marker="s", ms=6,
                                  mfc=SURFACE, mec=c, label=f"{d['name']}, 3D OpenFOAM"))
            lo, hi = min(lo, min(d3) - 0.02), max(hi, max(d3) + 0.02)

    ax.set_xlim(180, 440)
    ax.set_xticks([200, 300, 400])
    ax.set_ylim(lo, hi)
    ax.set_yticks(np.arange(1.0, hi + 1e-9, 0.05))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))

    # Direct end labels; where two would collide, spread them apart and draw a
    # thin leader from the point to its label rather than letting them overlap.
    min_sep = 0.05 * (hi - lo)
    order = sorted(range(len(end_labels)), key=lambda j: end_labels[j][1])
    ys = [end_labels[j][1] for j in order]
    for n in range(1, len(ys)):
        ys[n] = max(ys[n], ys[n - 1] + min_sep)
    shift = max(0.0, ys[-1] - (hi - 0.01)) if ys else 0.0
    ys = [v - shift for v in ys]
    for j, yl in zip(order, ys):
        x, y, text, fs, col = end_labels[j]
        moved = abs(yl - y) > 1e-9
        tr = offset_copy(ax.transData, fig=ax.figure, x=16 if moved else 10, y=0, units="points")
        ax.annotate(text, xy=(x, y), xytext=(x, yl), textcoords=tr, ha="left", va="center",
                    fontsize=fs, color=col,
                    arrowprops=(dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=2, shrinkB=5)
                                if moved else None))
    ax.set_xlabel("Re (channel width)", fontsize=10)
    ax.set_ylabel("Di$_{\\mathrm{valve}}$", fontsize=10.5)
    leg = ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=9,
                    handlelength=2.2, borderaxespad=0.2)
    for t in leg.get_texts():
        t.set_color(INK)
    ax.text(0.0, -0.11, "Error bars: \u00b1 noise of the time average at Re 400.",
            transform=ax.transAxes, fontsize=8.5, color=MUTED, va="top")


def draw_table(ax, of3d):
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    keys = list(DESIGNS)
    facts = {k: dict(DESIGNS[k]["facts"]) for k in keys}
    for k in keys:
        pts = of3d.get(k)
        if isinstance(pts, str):
            facts[k]["of3d"] = pts
        elif pts:
            facts[k]["of3d"] = "\n".join(f"Re {r}: {v:.2f}" for r, v in pts)
    cols = [0.0, 0.52][: len(keys)] if len(keys) <= 2 else list(np.linspace(0, 0.68, len(keys)))
    y = 0.965
    for i, k in enumerate(keys):  # column heads with series key
        ax.plot([cols[i], cols[i] + 0.07], [y - 0.012] * 2, color=SERIES[i], lw=3,
                solid_capstyle="round")
        ax.text(cols[i] + 0.1, y, DESIGNS[k]["name"], fontsize=10.5, fontweight="semibold",
                va="center", color=INK)
    y -= 0.05
    row_h = 0.135
    for key, label in FACT_ROWS:
        ax.plot([0, 1], [y, y], color=GRID, lw=0.8)
        ax.text(0, y - 0.022, label, fontsize=9, color=MUTED, va="top")
        for i, k in enumerate(keys):
            ax.text(cols[i], y - 0.062, facts[k][key], fontsize=10.5, color=INK, va="top")
        y -= row_h
    ax.plot([0, 1], [y, y], color=GRID, lw=0.8)


def draw_photos(fig, x, width, row_tops):
    for i, (k, d) in enumerate(DESIGNS.items()):
        img = load_photo(d)
        h = width * img.shape[0] / img.shape[1]
        ax = fig_axes(fig, x, row_tops[i], width, h)
        ax.imshow(img, interpolation="lanczos")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(AXIS)
            sp.set_linewidth(0.8)
        fig_caption(fig, x, row_tops[i] - h - 0.08, SERIES[i],
                    f"{d['name']}: printed {d['print_date']}, {d['print_time']}",
                    width_chars=60)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--of3d", help="JSON with 3D OpenFOAM Di_valve per design (Re200/Re400)")
    ap.add_argument("--out", default=str(ROOT / "docs" / "phase5_card.png"))
    args = ap.parse_args()
    of3d = load_of3d(args.of3d)

    fig = plt.figure(figsize=(16, 9), dpi=300)
    W, H = fig.get_size_inches()
    fig.text(0.4 / W, 8.5 / H, TITLE, fontsize=20, fontweight="semibold", color=INK,
             va="baseline")
    fig.text(0.4 / W, 8.12 / H, SUBTITLE, fontsize=11, color=INK_2, va="baseline")

    head_y = 7.6             # top of the section heads (inches)
    row_tops = [7.22, 3.85]  # baseline row, r2-0004 row (layouts and photos)

    head(fig, 0.4, head_y, "Layouts, drawn to the same scale")
    draw_layouts(fig, 0.4, 4.45, row_tops)

    head(fig, 5.55, head_y, CHART_TITLE)
    ax_chart = fig_axes(fig, 5.55, 6.95, 3.3, 5.6)
    draw_chart(ax_chart, of3d)

    ax_tab = fig_axes(fig, 9.8, 7.22, 2.62, 5.9)
    head(fig, 9.8, head_y, "Facts")
    draw_table(ax_tab, of3d)

    head(fig, 12.6, head_y, "Printed parts, same camera and scale")
    draw_photos(fig, 12.6, 3.15, row_tops)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
