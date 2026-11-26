"""Similarity-floor schedules. This module is the project's contribution.

Three arms differ in exactly one function: how the similarity floor moves over
training. Everything else is held identical, and `fingerprint` in
`scripts/run_arm.py` is what proves it.

**Schedules are defined in pass-fraction space, not Tanimoto space.** The floor
that admits 25% of a lead's samples is a different Tanimoto number for every
lead (docs/01 change 4: the quantile is shared, the numeric floor is not).
Interpolating Tanimoto directly would therefore mean a different constraint
tightness per lead at the same point in training, which is the comparability
failure that change 4 exists to avoid. Interpolating the pass fraction and
mapping it through each lead's own measured `floor_by_pass_fraction` keeps the
constraint equally tight *in probability* across leads throughout the run.

The three arms traverse the same interval and differ only in direction:

    fixed       p = p_end                 for all t   (the matched control)
    curriculum  p = p_start -> p_end       (loose to tight)   <- the method
    loosening   p = p_end   -> p_start     (tight to loose)   (the direction control)

`fixed` and `curriculum` finish at the same floor, so the comparison is between
paths rather than destinations (docs/00 section 7). `loosening` is the mirror of
`curriculum` over the same endpoints: without it, a curriculum win shows only
that *moving* the floor helps, not that *tightening* does, and tightening is the
claim (docs/04).

Note the floor's two distinct roles (docs/01 change 4). These schedules set the
*training constraint*, the independent variable. The *evaluation filter* applied
before oracle scoring is always the final floor, identical across arms within a
lead, whatever path the arm took to get there.
"""
from __future__ import annotations

import numpy as np

ARMS = ("fixed", "curriculum", "loosening")
SHAPES = ("linear", "cosine", "step")


def pass_fraction(arm: str, progress: float, p_start: float, p_end: float,
                  shape: str = "linear") -> float:
    """Target gate pass fraction at `progress` in [0, 1] through training.

    `shape` is open question 5 in docs/03 and is deliberately a parameter rather
    than a constant. Linear is the default because it is the least assuming; the
    five-shape ablation was cut for time in docs/04, not settled.
    """
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")
    if shape not in SHAPES:
        raise ValueError(f"unknown shape {shape!r}; expected one of {SHAPES}")
    t = float(np.clip(progress, 0.0, 1.0))

    if arm == "fixed":
        return float(p_end)

    if shape == "linear":
        w = t
    elif shape == "cosine":
        w = 0.5 * (1.0 - np.cos(np.pi * t))
    else:  # step: hold, then switch at the midpoint
        w = 0.0 if t < 0.5 else 1.0

    lo, hi = (p_start, p_end) if arm == "curriculum" else (p_end, p_start)
    return float(lo + (hi - lo) * w)


def floor_for_pass_fraction(mapping: dict, p: float) -> float:
    """Map a target pass fraction to this lead's measured Tanimoto floor.

    `mapping` is `floor_by_pass_fraction` from configs/cores.yaml: the Tanimoto
    at which a stated fraction of the FROZEN policy's samples pass. Values
    between tabulated points are interpolated linearly, and p outside the
    measured range is clamped rather than extrapolated -- the probe never
    measured out there, so an extrapolated floor would be a fabricated number.
    """
    if not mapping:
        raise ValueError("no floor_by_pass_fraction for this lead; probe it first")
    xs = np.array(sorted(float(k) for k in mapping), dtype=float)
    ys = np.array([float(mapping[f"{x:.2f}"]) for x in xs], dtype=float)
    return float(np.interp(float(np.clip(p, xs.min(), xs.max())), xs, ys))


def floor_at(arm: str, progress: float, mapping: dict, p_start: float,
             p_end: float, shape: str = "linear") -> tuple[float, float]:
    """(target pass fraction, Tanimoto floor) for this arm at this progress."""
    p = pass_fraction(arm, progress, p_start, p_end, shape)
    return p, floor_for_pass_fraction(mapping, p)
