"""Draw what was trained, and which way information flows.

Adapted from `fig_schematic` in the poster's `make_figures.py`, which is not
committed; this is the version the repository can regenerate on its own. Every
number on the figure is read from `writeup/numbers.tex` rather than typed, so it
cannot drift from the report, and the core is read from `configs/cores.yaml`.

    python scripts/figure_method.py             # -> assets/method.png

The core is drawn with stereochemistry stripped on purpose. The Morgan
fingerprint behind the similarity gate is built with `includeChirality=False`,
so the floor cannot see stereochemistry; drawing wedge bonds here would claim a
constraint the experiment does not enforce. CHEMBL102926's core has no
stereocentres to begin with, which is why it is the one drawn.

matplotlib and rdkit are pinned in requirements.txt but are not in the CI
dependency set, so this script is not exercised by CI.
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

# Stanford identity colours, as the course's own poster template defines them.
# Red and green never carry the same distinction here: about 8% of men cannot
# separate them.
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


def read_numbers_tex() -> dict[str, str]:
    path = REPO / "writeup" / "numbers.tex"
    pat = re.compile(r"\\newcommand\{\\([A-Za-z]+)\}\{([^}]*)\}")
    out = {}
    for line in path.read_text().splitlines():
        m = pat.match(line.strip())
        if m:
            out[m.group(1)] = m.group(2)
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
    assert not Chem.FindMolChiralCenters(
        mol, includeUnassigned=True
    ), "the drawn core must be stereochemistry-free: the floor is stereo-blind"
    drawer = rdMolDraw2D.MolDraw2DCairo(1100, 680)
    drawer.drawOptions().bondLineWidth = 5
    drawer.drawOptions().clearBackground = False
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
    drawer.FinishDrawing()
    return plt.imread(BytesIO(drawer.GetDrawingText()), format="png")


def draw(macros: dict[str, str], out: Path) -> None:
    core_img = core_image()

    fig = plt.figure(figsize=(8.6, 3.05))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def box(x0, x1, y0, y1, edge, lw=2.6):
        ax.add_patch(
            FancyBboxPatch(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                boxstyle="round,pad=0,rounding_size=2.2",
                linewidth=lw,
                edgecolor=edge,
                facecolor="white",
                zorder=2,
            )
        )

    def badge(x0, x1, y, text, colour):
        """A pill whose text is measured and shrunk until it actually fits.

        Overflowing text is clipped silently by the pill, so eyeballing a size
        is how the first attempts at this went wrong.
        """
        ax.add_patch(
            FancyBboxPatch(
                (x0, y - 4.8),
                x1 - x0,
                9.6,
                boxstyle="round,pad=0,rounding_size=2.0",
                linewidth=0,
                facecolor=colour,
                zorder=3,
            )
        )
        t = ax.text(
            (x0 + x1) / 2, y, text, color="white", fontsize=13,
            fontweight="bold", ha="center", va="center", zorder=4,
        )
        renderer = fig.canvas.get_renderer()
        room = (x1 - x0 - 2.2) / 100 * fig.get_size_inches()[0] * fig.dpi
        while t.get_fontsize() > 8:
            if t.get_window_extent(renderer=renderer).width <= room:
                break
            t.set_fontsize(t.get_fontsize() - 0.25)
        else:
            raise SystemExit(f"badge text will not fit its pill: {text!r}")

    # The boxes stop at y=42 so the return arrow has a clear channel beneath
    # them: routed through the boxes it read as decoration, not as feedback.
    TOP, BOT = 100, 42
    CORE = (0.5, 24.0)
    POL = (33.0, 61.5)
    REW = (71.0, 99.5)

    box(*CORE, BOT, TOP, RULE, lw=2.2)
    ax.text(sum(CORE) / 2, TOP - 5.5, "lead core", fontsize=16,
            fontweight="bold", color=COOLGREY, ha="center", va="center")
    im = fig.add_axes([0.020, 0.545, 0.203, 0.325])
    im.axis("off")
    im.imshow(core_img, interpolation="bilinear")
    # At 13.5pt and BOT + 4.6 this line ran into the box border below it and
    # the molecule above it: a 3.05 in figure gives each unit of this 0-100
    # canvas about 2.2 pt, so the glyphs are ~6 units tall and the clearances
    # have to be read in those units, not guessed.
    ax.text(sum(CORE) / 2, BOT + 5.5, "fixed input, never trained",
            fontsize=12.5, color=COOLGREY, ha="center", va="center")

    for (x0, x1), title, lines, tag in (
        (
            POL,
            "policy",
            [
                r"$\mathtt{safe}$-$\mathtt{gpt}$, LoRA rank " + macros["TrainLoraRank"],
                macros["TrainUpdates"] + " GRPO updates,",
                "group size " + macros["TrainGroupSize"],
            ],
            "TRAINED HERE  (RL)",
        ),
        (
            REW,
            "reward model",
            [
                macros["SurrogateEnsembleSize"] + r"$\times$ Chemprop D-MPNN",
                macros["SurrogateEpochs"] + " epochs,",
                "scaffold-disjoint split",
            ],
            "TRAINED HERE, THEN FROZEN",
        ),
    ):
        box(x0, x1, BOT, TOP, CARDINAL)
        badge(x0 + 1.6, x1 - 1.6, TOP - 6.6, tag, CARDINAL)
        ax.text((x0 + x1) / 2, TOP - 19.5, title, fontsize=19.5,
                fontweight="bold", color=INK, ha="center", va="center")
        for k, line in enumerate(lines):
            ax.text((x0 + x1) / 2, TOP - 31.0 - 8.4 * k, line, fontsize=14.5,
                    color=INK, ha="center", va="center")

    def feed(xa, xb, y, label):
        ax.add_patch(
            FancyArrowPatch((xa, y), (xb, y), arrowstyle="-|>",
                            mutation_scale=26, linewidth=2.8,
                            color=COOLGREY, zorder=5)
        )
        ax.text((xa + xb) / 2, y + 9.5, label, fontsize=12, color=COOLGREY,
                ha="center", va="center", linespacing=1.15)

    feed(CORE[1] + 1.0, POL[0] - 1.0, 62, "SAFE\nstring")
    feed(POL[1] + 1.0, REW[0] - 1.0, 62, "decorated\nmolecule")

    # The one feedback path. It leaves the reward model and ends at the policy;
    # no arrow runs the other way, which is the whole point.
    ax.plot([85.5, 85.5, 48.5], [BOT - 1.5, 17, 17], color=CARDINAL, lw=4.0,
            solid_capstyle="round", solid_joinstyle="round", zorder=5)
    ax.add_patch(
        FancyArrowPatch((48.5, 17), (48.5, BOT - 2.2), arrowstyle="-|>",
                        mutation_scale=30, linewidth=4.0, color=CARDINAL, zorder=5)
    )
    ax.text(67, 10.5, "GRPO advantage", fontsize=14.5, fontweight="bold",
            color=CARDINAL, ha="center", va="top")
    ax.text(21, 17, "the policy is the only thing\nthe loop changes",
            fontsize=13.5, color=CARDINAL, ha="center", va="center",
            linespacing=1.2)

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"wrote {out.relative_to(REPO)}")
    print(
        f"  LoRA rank {macros['TrainLoraRank']}, {macros['TrainUpdates']} updates, "
        f"group size {macros['TrainGroupSize']}, "
        f"{macros['SurrogateEnsembleSize']}x D-MPNN, {macros['SurrogateEpochs']} epochs"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="assets/method.png")
    args = ap.parse_args()
    draw(read_numbers_tex(), REPO / args.out)


if __name__ == "__main__":
    main()
