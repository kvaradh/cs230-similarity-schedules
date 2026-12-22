"""Draw the whole pipeline: training loop, reward model, held-out judges.

Replaces the Mermaid flowchart the README used to carry, node for node and edge
for edge, so that it matches the look of the other two figures instead of
GitHub's default grey. Colours, fonts and box style are imported from
`figure_method.py` rather than copied, so the two cannot drift apart.

    python scripts/figure_pipeline.py          # -> assets/pipeline.png

Boltz-2 sits outside the training loop on purpose. It is a held-out judge, run
offline after training, and it is never a reward term: putting an oracle that
costs minutes per complex inside a loop with tens of thousands of reward calls
is what the design exists to avoid. The box border tells you which side of that
line a thing is on.

Every count is read from `writeup/numbers.tex`, including the 2,043 compounds,
which is the split total plus the held-out molecules exactly as the README
derives it. The one literal is safe-gpt's 87M parameters, a property of the
pretrained checkpoint rather than of anything this project measured.

Text is fitted by measurement, not by eye: `fit_inside` shrinks each label until
its rendered bounding box clears its container, and gives up loudly rather than
letting a label touch a border.

matplotlib is pinned in requirements.txt but is not in the CI dependency set, so
this script is not exercised by CI.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from figure_method import (  # noqa: E402  (path set above)
    CARDINAL,
    COOLGREY,
    INK,
    REPO,
    RULE,
    plt,
    read_numbers_tex,
)
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

# Boxes as (x0, x1, y0, y1) on a 0-100 canvas. Laid out by hand so that every
# connector runs in a clear lane; the only line crossing in the figure is the
# solid feed to the judges passing over the dashed reward link, which is
# unavoidable without moving a box outside the loop it belongs to.
LOOP = (2, 70, 8, 74)
REWARD = (74, 98, 40, 78)
L = (4, 21, 50, 64)
P = (26, 44, 50, 64)
M = (50, 67, 50, 64)
G = (50, 67, 28, 42)
R = (24, 44, 28, 42)
A = (3, 20, 28, 42)
Z = (50, 64, 12, 22)
C = (77, 95, 58, 70)
D = (77, 95, 43, 55)
J = (74, 98, 22, 34)
E = (74, 98, 4, 16)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="assets/pipeline.png")
    args = ap.parse_args()

    m = read_numbers_tex()
    compounds = int(m["SplitTotal"]) + int(m["DataHoldoutTotal"])

    fig = plt.figure(figsize=(12, 5.8))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(-1, 81)
    ax.axis("off")

    placed: list[tuple] = []
    tags: list = []
    nodes: list[tuple] = []

    def container(rect, title, edge, lw=2.4, dashed=False):
        x0, x1, y0, y1 = rect
        ax.add_patch(
            FancyBboxPatch(
                (x0, y0), x1 - x0, y1 - y0,
                boxstyle="round,pad=0,rounding_size=1.6",
                linewidth=lw, edgecolor=edge, facecolor="white",
                linestyle="--" if dashed else "-", zorder=1,
            )
        )
        t = ax.text((x0 + x1) / 2, y1 - 3.2, title, fontsize=11.5,
                    fontweight="bold", color=edge, ha="center", va="center",
                    zorder=4)
        placed.append((t, (x0, x1, y1 - 6.4, y1)))

    def node(rect, lines, edge=RULE, head=INK, lw=2.2):
        x0, x1, y0, y1 = rect
        ax.add_patch(
            FancyBboxPatch(
                (x0, y0), x1 - x0, y1 - y0,
                boxstyle="round,pad=0,rounding_size=1.6",
                linewidth=lw, edgecolor=edge, facecolor="white", zorder=2,
            )
        )
        nodes.append(rect)
        cy = (y0 + y1) / 2
        step = 5.6
        start = cy + step * (len(lines) - 1) / 2
        for k, line in enumerate(lines):
            t = ax.text((x0 + x1) / 2, start - step * k, line,
                        fontsize=12 if k == 0 else 11.5,
                        fontweight="bold" if k == 0 else "normal",
                        color=head if k == 0 else INK,
                        ha="center", va="center", zorder=3)
            placed.append((t, rect))

    def link(points, colour=COOLGREY, dashed=False, lw=2.2):
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        if len(points) > 2:
            ax.plot(xs[:-1], ys[:-1], color=colour, lw=lw,
                    linestyle=(0, (4, 3)) if dashed else "-",
                    solid_capstyle="round", solid_joinstyle="round", zorder=5)
        ax.add_patch(
            FancyArrowPatch(
                points[-2], points[-1], arrowstyle="-|>", mutation_scale=18,
                linewidth=lw, color=colour, zorder=5,
                linestyle=(0, (4, 3)) if dashed else "-",
                shrinkA=0, shrinkB=0,
            )
        )

    def tag(x, y, text, colour=COOLGREY, size=10):
        t = ax.text(x, y, text, fontsize=size, color=colour, ha="center",
                    va="center", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="white",
                              edgecolor="none"))
        tags.append(t)

    container(LOOP, f"GRPO training loop, {m['TrainRuns']} runs", CARDINAL)
    container(REWARD, "Reward model (frozen during RL)", COOLGREY, lw=2.0,
              dashed=True)

    node(L, ["Starting lead", "+ its frozen core"])
    node(P, ["SAFE-GPT 87M", f"+ LoRA r={m['TrainLoraRank']}"],
         edge=CARDINAL, head=CARDINAL, lw=2.8)
    node(M, ["Generated", "molecules"])
    node(G, ["Similarity floor", "+ alert filter"])
    node(R, ["Reward:", "activity x QED x SA"])
    node(A, ["GRPO advantage", "within group"])
    node(Z, ["zero"])
    node(C, ["ChEMBL CDK2", f"{compounds:,} compounds"])
    node(D, ["D-MPNN ensemble", f"{m['SurrogateEnsembleSize']} members"],
         edge=COOLGREY)
    node(J, ["Held-out judges:", "Boltz-2 co-folding"], edge=COOLGREY)
    node(E, ["Pre-registered", "endpoint"], edge=COOLGREY)

    link([(21, 57), (26, 57)])
    link([(44, 57), (50, 57)])
    link([(58.5, 50), (58.5, 42)])
    link([(50, 35), (44, 35)])
    link([(58.5, 28), (58.5, 22)])
    link([(24, 35), (20, 35)])
    link([(50, 17), (11.5, 17), (11.5, 28)])
    link([(11.5, 42), (11.5, 46), (35, 46), (35, 50)], colour=CARDINAL, lw=2.8)
    link([(86, 58), (86, 55)])
    link([(77, 47), (39, 47), (39, 42)], dashed=True)
    link([(67, 57), (71.5, 57), (71.5, 28), (74, 28)])
    link([(86, 22), (86, 16)], colour=COOLGREY)

    tag(47, 38.4, "passes", COOLGREY, 9.5)
    tag(61.8, 25, "fails", COOLGREY, 9.5)
    tag(23, 48.2, "LoRA update", CARDINAL, 10)
    tag(52, 44.5, "predicts activity", COOLGREY, 9.5)

    fit_inside(fig, ax, placed)
    check_clear(fig, ax, tags, nodes)

    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print(f"wrote {out.relative_to(REPO)}")
    print(f"  {m['TrainRuns']} runs, LoRA r={m['TrainLoraRank']}, "
          f"{m['SurrogateEnsembleSize']} ensemble members, "
          f"{compounds:,} compounds")


def fit_inside(fig, ax, placed, margin_pt=4.0, floor=7.0) -> None:
    """Shrink every label until its rendered box clears its container.

    Matplotlib clips nothing here, so an overlong label simply runs over its
    border and still writes a valid PNG. Measuring is the only way to know;
    eyeballing a size is how the first attempt at the method figure shipped a
    title that ran off the axes.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    margin = margin_pt * fig.dpi / 72.0
    for t, rect in placed:
        x0, x1, y0, y1 = rect
        (px0, py0) = ax.transData.transform((x0, y0))
        (px1, py1) = ax.transData.transform((x1, y1))
        while t.get_fontsize() > floor:
            bb = t.get_window_extent(renderer=renderer)
            if (bb.x0 >= px0 + margin and bb.x1 <= px1 - margin
                    and bb.y0 >= py0 + margin and bb.y1 <= py1 - margin):
                break
            t.set_fontsize(t.get_fontsize() - 0.25)
        else:
            raise SystemExit(f"label will not fit its box: {t.get_text()!r}")


def check_clear(fig, ax, tags, nodes) -> None:
    """Assert no edge label overlaps a node box.

    An edge label that strays onto a border is the defect this figure replaced
    the Mermaid chart to avoid, and it is invisible in a thumbnail. Checking it
    here means a future layout edit cannot reintroduce it quietly.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for t in tags:
        bb = t.get_window_extent(renderer=renderer)
        for x0, x1, y0, y1 in nodes:
            (px0, py0) = ax.transData.transform((x0, y0))
            (px1, py1) = ax.transData.transform((x1, y1))
            if bb.x1 > px0 and bb.x0 < px1 and bb.y1 > py0 and bb.y0 < py1:
                raise SystemExit(
                    f"edge label {t.get_text()!r} overlaps a node box"
                )


if __name__ == "__main__":
    main()
