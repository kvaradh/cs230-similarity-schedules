"""Draw the primary endpoint as a per-lead paired-difference plot.

Every value is read from results/<run>/endpoint.json, never typed here, for the
same reason emit_numbers.py exists: a figure with a hand-copied number in it is
a figure that goes stale silently. Regenerate after any endpoint change.

    python scripts/figure_primary.py            # -> assets/primary_result.png

matplotlib is pinned in requirements.txt but is NOT part of the CI dependency
set, which installs five packages and runs no plotting. This script is
therefore not exercised by CI; it is exercised by rerunning it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parent.parent

INK = "#1b1b1b"
FAVOURS_A = "#2f6f4f"
FAVOURS_B = "#8c3b3b"
RULE = "#9a9a9a"


def load(run: str, endpoint: str) -> dict:
    path = REPO / "results" / run / "endpoint.json"
    with path.open() as fh:
        blob = json.load(fh)
    if endpoint not in blob:
        raise SystemExit(f"{path} has no '{endpoint}' block; found {list(blob)}")
    return blob[endpoint]


def draw(d: dict, out: Path) -> None:
    per_lead = d["per_lead_difference"]
    # Ascending, so the eye reads the spread rather than the lead ordering.
    items = sorted(per_lead.items(), key=lambda kv: kv[1])
    labels = [k for k, _ in items]
    values = [v for _, v in items]
    lo, hi = d["ci95"]
    mean = d["mean_difference"]

    fig, ax = plt.subplots(figsize=(7.2, 4.0))

    ax.axvline(0.0, color=INK, lw=1.0, zorder=2)
    ax.axvspan(lo, hi, color=FAVOURS_A, alpha=0.10, lw=0, zorder=1)
    ax.axvline(mean, color=FAVOURS_A, lw=1.6, ls="--", zorder=3)

    ys = range(len(values))
    for y, v in zip(ys, values):
        colour = FAVOURS_A if v > 0 else FAVOURS_B
        ax.plot([0, v], [y, y], color=colour, lw=1.2, alpha=0.55, zorder=3)
        ax.plot(v, y, "o", color=colour, ms=7, zorder=4)

    ax.set_yticks(list(ys))
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel(
        f"per-lead mean rank change, {d['arm_a']} minus {d['arm_b']}", fontsize=9.5
    )
    ax.tick_params(axis="x", labelsize=8.5)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    ax.grid(axis="x", color=RULE, alpha=0.20, lw=0.6)
    ax.set_axisbelow(True)

    favouring = d["leads_favouring_a"]
    # Two lines: the claim, then the statistics. One line overflows the axes and
    # silently truncates at this figure width.
    ax.set_title(
        "The schedule did not measurably help\n"
        f"{mean:+.4f}, 95% CI [{lo:+.4f}, {hi:+.4f}], p = {d['wilcoxon_p']:.3f}, "
        f"{favouring} of {d['n_leads']} leads favour the schedule",
        fontsize=10,
        color=INK,
        pad=10,
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    print(f"wrote {out.relative_to(REPO)}")
    print(
        f"  {mean:+.4f}  CI [{lo:+.4f}, {hi:+.4f}]  p={d['wilcoxon_p']:.4f}  "
        f"{favouring}/{d['n_leads']} leads  n={len(values)} points"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default="endpoint_primary")
    ap.add_argument("--endpoint", default="primary_boltz")
    ap.add_argument("--out", default="assets/primary_result.png")
    args = ap.parse_args()
    draw(load(args.run, args.endpoint), REPO / args.out)


if __name__ == "__main__":
    main()
