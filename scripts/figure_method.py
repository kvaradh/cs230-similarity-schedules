"""Draw the method: the training loop, the frozen reward model, the held-out judge.

    python scripts/figure_method.py            # -> assets/method.png

Counts and settings are read from `writeup/numbers.tex` and the core from
`configs/cores.yaml`. The one literal is safe-gpt's 87M parameters, which is a
property of the pretrained checkpoint.

Boltz-2 is drawn outside the loop because it only scores molecules offline and
is never a reward term. The core is drawn without stereochemistry because the
similarity floor cannot see it: its fingerprint uses `includeChirality=False`.

The script refuses to write the image if any text comes too close to a box edge
or a connector. matplotlib and rdkit are pinned in requirements.txt but are not
installed in CI, so CI does not run this.
"""

from __future__ import annotations

import argparse
import re
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

REPO = Path(__file__).resolve().parent.parent

CARDINAL = "#8C1515"
COOLGREY = "#4D4F53"
INK = "#1A1A1A"
RULE = "#C9C9C9"

matplotlib.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "text.color": INK,
    }
)

# One canvas unit is 0.1 inch in both directions. Boxes are (x0, x1, y0, y1).
WIDTH, HEIGHT = 114, 63
LOOP = (1, 78, 1, 62)
CORE = (3, 21, 28, 53)
POLICY = (29, 49, 28, 53)
GATE = (59, 75, 34, 50)
ZERO = (41, 51, 10, 19)
REWARD = (56, 75, 8, 21)
JUDGE = (88, 113, 43, 62)
MODEL = (88, 113, 5, 32)

CLEARANCE = 0.6  # smallest allowed gap between text and any line, in units


def read_numbers_tex() -> dict[str, str]:
    path = REPO / "writeup" / "numbers.tex"
    pat = re.compile(r"\\newcommand\{\\([A-Za-z]+)\}\{([^}]*)\}")
    out = dict(m.groups() for m in map(pat.match, path.read_text().splitlines()) if m)
    if not out:
        raise SystemExit(f"no macros parsed from {path}")
    return out


def core_image():
    import yaml
    from rdkit import Chem
    from rdkit.Chem.Draw import rdMolDraw2D

    leads = yaml.safe_load((REPO / "configs" / "cores.yaml").read_text())["leads"]
    mol = Chem.MolFromSmiles(leads["CHEMBL102926"]["core_smiles"])
    Chem.RemoveStereochemistry(mol)
    drawer = rdMolDraw2D.MolDraw2DCairo(1000, 800)
    drawer.drawOptions().bondLineWidth = 5
    drawer.drawOptions().clearBackground = False
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
    drawer.FinishDrawing()
    return plt.imread(BytesIO(drawer.GetDrawingText()), format="png")


def draw(m: dict[str, str], out: Path) -> None:
    fig = plt.figure(figsize=(WIDTH / 10, HEIGHT / 10))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, HEIGHT)
    ax.axis("off")

    boxes, texts, segments = [LOOP], [], []

    def box(rect, edge=RULE, lw=2.2):
        x0, x1, y0, y1 = rect
        ax.add_patch(
            FancyBboxPatch(
                (x0, y0), x1 - x0, y1 - y0,
                boxstyle="round,pad=0,rounding_size=1.5",
                linewidth=lw, edgecolor=edge, facecolor="white", zorder=1,
            )
        )
        if rect not in boxes:
            boxes.append(rect)

    def text(x, y, s, size=12.5, colour=INK, weight="normal", ha="center"):
        t = ax.text(x, y, s, fontsize=size, color=colour, fontweight=weight,
                    ha=ha, va="center", linespacing=1.2, zorder=4)
        texts.append(t)

    def badge(rect, s):
        x0, x1, _, y1 = rect
        pill = (x0 + 1.2, x1 - 1.2, y1 - 4.7, y1 - 1.2)
        ax.add_patch(
            FancyBboxPatch(
                (pill[0], pill[2]), pill[1] - pill[0], pill[3] - pill[2],
                boxstyle="round,pad=0,rounding_size=1.0",
                linewidth=0, facecolor=CARDINAL, zorder=2,
            )
        )
        boxes.append(pill)
        text((x0 + x1) / 2, y1 - 3.0, s, 9.6, "white", "bold")

    def stack(rect, title, lines, top, gap=3.1):
        cx = (rect[0] + rect[1]) / 2
        text(cx, top, title, 16, INK, "bold")
        for k, line in enumerate(lines):
            text(cx, top - 4.0 - gap * k, line)

    def link(*pts, colour=COOLGREY, lw=2.6, dashed=False, head=True):
        style = (0, (4, 2.5)) if dashed else "-"
        segments.extend(zip(pts, pts[1:]))
        (xa, ya), (xb, yb) = pts[-2:]
        tip = (xb + 2.5 * ((xa > xb) - (xa < xb)), yb + 2.5 * ((ya > yb) - (ya < yb)))
        ax.plot(*zip(*(pts[:-1] + (tip,) if head else pts)), color=colour, lw=lw,
                linestyle=style, solid_capstyle="round",
                solid_joinstyle="round", zorder=3)
        if head:
            ax.add_patch(
                FancyArrowPatch(tip, pts[-1], arrowstyle="-|>",
                                mutation_scale=20, linewidth=lw, color=colour,
                                shrinkA=0, shrinkB=1.5, zorder=3)
            )

    box(LOOP, CARDINAL, 2.6)
    text(3.5, 58, f"GRPO training loop, {m['TrainRuns']} runs", 15, CARDINAL,
         "bold", ha="left")

    box(CORE)
    text(12, 50, "lead core", 16, COOLGREY, "bold")
    im = fig.add_axes([4 / WIDTH, 34.5 / HEIGHT, 16 / WIDTH, 13 / HEIGHT])
    im.axis("off")
    im.imshow(core_image(), interpolation="bilinear")
    text(12, 31.6, "fixed input,\nnever trained", 12, COOLGREY)

    box(POLICY, CARDINAL, 2.8)
    badge(POLICY, "TRAINED HERE (RL)")
    stack(POLICY, "policy",
          ["safe-gpt, 87M", f"LoRA rank {m['TrainLoraRank']}",
           f"{int(m['TrainUpdates']):,} updates",
           f"group size {m['TrainGroupSize']}"], top=45)

    box(GATE)
    text(67, 44.5, "similarity\nfloor", 14.5, INK, "bold")
    text(67, 38, "+ alert filter")

    box(ZERO)
    text(46, 14.5, "zero", 14.5, INK, "bold")

    box(REWARD)
    stack(REWARD, "reward", ["activity × QED × SA"], top=16.6)

    box(MODEL, CARDINAL, 2.8)
    badge(MODEL, "TRAINED HERE, THEN FROZEN")
    stack(MODEL, "reward model",
          [f"{m['SurrogateEnsembleSize']}× Chemprop D-MPNN",
           f"{m['SurrogateEpochs']} epochs", "scaffold-disjoint split"],
          top=22.5, gap=3.6)

    box(JUDGE, COOLGREY, 2.6)
    stack(JUDGE, "held-out judge",
          ["Boltz-2 co-folding", "never in the reward"], top=56.5, gap=3.6)

    link((21, 42), (29, 42))
    text(25, 46, "SAFE\nstring", 11, COOLGREY)
    link((49, 42), (59, 42))
    text(54, 37.8, "decorated\nmolecule", 11, COOLGREY)
    link((54, 42), (54, 54.5), (88, 54.5))

    link((69, 34), (69, 21))
    text(70.4, 27.5, "passes", 11, COOLGREY, ha="left")
    link((62, 34), (62, 25), (46, 25), (46, 19))
    text(56, 27.5, "fails", 11, COOLGREY)
    link((88, 14.5), (75, 14.5), dashed=True)
    text(83, 18.6, "predicts\nactivity", 11, COOLGREY)

    # Passing and failing molecules both count toward the group's advantage.
    link((41, 14.5), (35, 14.5), colour=CARDINAL, lw=3.4, head=False)
    link((65.5, 8), (65.5, 4.5), (35, 4.5), (35, 28), colour=CARDINAL, lw=3.4)
    text(18.5, 17.5, "GRPO advantage", 15, CARDINAL, "bold")
    text(18.5, 12, "the policy is the only\nthing the loop changes", 12, CARDINAL)

    check_clear(fig, ax, texts, boxes, segments)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"wrote {out}")


def check_clear(fig, ax, texts, boxes, segments) -> None:
    """Exit if any text is within CLEARANCE of a box edge, connector or text."""
    fig.canvas.draw()
    to_units = ax.transData.inverted()
    found = []
    for t in texts:
        bb = t.get_window_extent().transformed(to_units)
        found.append((t.get_text().replace("\n", " "), bb.x0, bb.x1, bb.y0, bb.y1))

    lines = [(f"box {b}", s) for b in boxes for s in (
        (b[0], b[1], b[2], b[2]), (b[0], b[1], b[3], b[3]),
        (b[0], b[0], b[2], b[3]), (b[1], b[1], b[2], b[3]))]
    lines += [(f"connector {p}-{q}", (min(p[0], q[0]), max(p[0], q[0]),
                                      min(p[1], q[1]), max(p[1], q[1])))
              for p, q in segments]

    problems = []
    for i, (name, *a) in enumerate(found):
        others = lines + [(f"text {n!r}", tuple(b)) for n, *b in found[i + 1:]]
        for what, b in others:
            pad = 0 if what.startswith("text") else CLEARANCE
            if (a[0] - pad < b[1] and a[1] + pad > b[0]
                    and a[2] - pad < b[3] and a[3] + pad > b[2]):
                problems.append(f"{name!r} is too close to {what}")
    if problems:
        raise SystemExit("\n".join(problems))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="assets/method.png")
    args = ap.parse_args()
    draw(read_numbers_tex(), REPO / args.out)


if __name__ == "__main__":
    main()
