"""The design space of the sweep and how a point in it becomes ValveParams.

Nine design variables. Continuous ones are sampled in [0, 1] and mapped
here, so the same code serves the Latin-hypercube screen and the refinement.
Everything not listed is fixed at the Phase 1 baseline (wall 1.6 mm, channel
4 mm deep on a 2 mm floor, 7 mm rim, 12 mm leads, 4.2 mm ports).
"""
from __future__ import annotations

import math

import numpy as np

from teslavalve.geometry import MIN_CHANNEL_MM, GeometryError, ValveParams, _leg_clearance, _loop_centreline

PLATE_MAX_MM = (150.0, 60.0)      # the sweep's own plate limit, well inside the 300 x 200 bed

# name: (low, high, kind)   kind: "float", "int", "bool"
VARIABLES = {
    "n_frac": (0.0, 1.0, "float"),             # stage count: 2 at 0, as many as fit in the plate (max 8) at 1
    "channel_w_mm": (2.0, 4.0, "float"),
    "loop_angle_deg": (30.0, 60.0, "float"),
    "arc_ratio": (1.0, 2.5, "float"),          # arc_radius_mm / channel_w_mm
    "leg_ratio": (0.0, 2.5, "float"),          # leg_mm / channel_w_mm
    "gap_ratio": (0.5, 4.0, "float"),          # straight main channel between stages beyond what the
                                               # offset needs, / channel_w_mm
    "throat_ratio": (0.5, 1.0, "float"),       # throat_w_mm / channel_w_mm; 1.0 = no throat
    "offset_ratio": (0.0, 1.0, "float"),       # offset_mm / channel_w_mm; 0 = straight main
    "alternate": (0, 1, "bool"),
}
N_STAGES_MAX = 8
NAMES = list(VARIABLES)


def unit_to_design(u: np.ndarray) -> dict:
    """A point in the unit cube (len(NAMES),) to a design dictionary."""
    d = {}
    for x, name in zip(u, NAMES):
        lo, hi, kind = VARIABLES[name]
        if kind == "float":
            d[name] = float(lo + (hi - lo) * x)
        elif kind == "int":
            d[name] = int(min(hi, math.floor(lo + (hi - lo + 1) * x)))
        else:
            d[name] = bool(x >= 0.5)
    return d


def design_to_params(d: dict) -> ValveParams:
    """Sweep variables to ValveParams. The pitch and the lead include whatever room the
    offset jog needs, and the stage count is chosen to fit the plate, so most samples
    are feasible; what is left for the geometry checks is loop overlap, wall thickness
    and plate height. Raises GeometryError when not even two stages fit."""
    w = float(d["channel_w_mm"])
    al = math.radians(float(d["loop_angle_deg"]))
    R = float(d["arc_ratio"]) * w
    span = 2.0 * R / math.sin(al)
    throat = float(d["throat_ratio"]) * w
    if throat >= w - 1e-9:
        throat = 0.0                            # no throat
    else:
        throat = max(throat, MIN_CHANNEL_MM)    # the print minimum wins over the ratio
        if throat >= w - 1e-9:
            throat = 0.0
    o = float(d["offset_ratio"]) * w
    alternate = bool(d["alternate"])
    base = ValveParams(channel_w_mm=w, loop_angle_deg=float(d["loop_angle_deg"]), arc_radius_mm=R,
                       leg_mm=float(d["leg_ratio"]) * w, offset_mm=o, throat_w_mm=throat, alternate=alternate)
    m = 0.5 * w
    if o > 0:
        need_gap = m + 2.0 * o + (_leg_clearance(base, o) if alternate else m)
        lead = max(base.lead_mm, m + 2.0 * o + base.port_well_d_mm / 2.0 + base.wall_mm + 0.5)
    else:
        need_gap = 0.0
        lead = base.lead_mm
    pitch = span + need_gap + float(d["gap_ratio"]) * w
    # how many stages fit in the plate length
    loop = _loop_centreline(lead, 1, base)
    start = min(-base.port_well_d_mm / 2.0, loop.bounds[0] - w / 2.0)
    avail = PLATE_MAX_MM[0] - 2.0 * base.rim_mm - (lead + span + lead + base.port_well_d_mm / 2.0 - start)
    n_max = 1 + int(math.floor(avail / pitch + 1e-9))
    if n_max < 2:
        raise GeometryError(f"not even two stages fit in {PLATE_MAX_MM[0]} mm (pitch {pitch:.1f} mm)")
    n_max = min(n_max, N_STAGES_MAX)
    n = 2 + int(round(float(d["n_frac"]) * (n_max - 2)))
    return ValveParams(
        n_stages=n,
        channel_w_mm=w,
        loop_angle_deg=float(d["loop_angle_deg"]),
        arc_radius_mm=R,
        leg_mm=float(d["leg_ratio"]) * w,
        stage_pitch_mm=pitch,
        alternate=alternate,
        lead_mm=lead,
        throat_w_mm=throat,
        offset_mm=o,
    )


def baseline_design() -> dict:
    """The Phase 1 baseline expressed in sweep variables."""
    return dict(n_frac=1.0, channel_w_mm=3.0, loop_angle_deg=45.0, arc_ratio=1.5, leg_ratio=2.0,
                gap_ratio=(24.0 - 2 * 4.5 / math.sin(math.radians(45))) / 3.0,
                throat_ratio=1.0, offset_ratio=0.0, alternate=True)   # n_frac 1.0 -> the 4 stages that fit


def latin_hypercube(n: int, seed: int) -> np.ndarray:
    from scipy.stats import qmc
    return qmc.LatinHypercube(d=len(NAMES), seed=seed).random(n)
