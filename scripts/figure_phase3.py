#!/usr/bin/env python
"""The phase 3 figure: does the similarity constraint have room to operate?

    python scripts/figure_phase3.py results/probe_phase3 results/probe_phase3b

This is the milestone's centerpiece. It has to carry one argument in a single
look: the usable window is lead-specific, and core size alone does not set it.

Panel A -- per-lead Tanimoto distributions at each probed core, with the
candidate floor band shaded. Configurations are coloured by verdict, so the two
failure modes are visually distinct from the usable ones.

Panel B -- pass fraction against floor, one line per configuration. A usable
configuration crosses the [0.10, 0.90] band inside the floor range; a
never-binds one sits along the top; a no-signal one sits along the bottom.

Reads: probe_results.csv and per_sample_tanimoto.csv from each run directory
given as an argument, plus configs/evaluation_leads.txt. Writes, into --out
(results/phase3_combined/ by default): phase3_bindingness.pdf and
phase3_bindingness.png. The PDF is the one the writeup includes.

Generate the writeup's copy with `--compact --only-a`. Without `--compact` the
same PDF is scaled to about a third of its size in the column and its text
renders at 2-4pt; `--only-a` drops panel B, which does not survive the single
column either way.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
FLOORS = (0.35, 0.40, 0.45, 0.50, 0.55)
LO, HI = 0.10, 0.90
COLORS = {"usable": "#1b7837", "no signal": "#b2182b", "never binds": "#4393c3"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--leads", type=Path, default=REPO / "configs/evaluation_leads.txt")
    ap.add_argument("--out", type=Path, default=REPO / "results/phase3_combined")
    ap.add_argument("--only-a", action="store_true",
                    help="panel A alone. Panel B is a second view of the same "
                         "result -- a configuration below the band in B is one whose "
                         "whole distribution sits below it in A -- so for a "
                         "page-limited writeup A carries the finding by itself.")
    ap.add_argument("--compact", action="store_true",
                    help="size for a one-column LaTeX \\linewidth (5.5in) so the "
                         "figure is read at 100%% scale and its labels stay legible. "
                         "At the 13in default the same PDF is scaled to ~32%% in the "
                         "writeup and its text renders at 2-4pt.")
    args = ap.parse_args()

    res, samp = [], []
    for run in args.runs:
        base = run if run.is_absolute() else REPO / run
        if (base / "probe_results.csv").exists():
            res.append(pd.read_csv(base / "probe_results.csv"))
        if (base / "per_sample_tanimoto.csv").exists():
            samp.append(pd.read_csv(base / "per_sample_tanimoto.csv"))
    # A core re-probed in a later run carries a different core_label for the same
    # physical core, so deduping on the label keeps both copies and the same
    # configuration is counted twice. The core SMILES is the identity.
    res = pd.concat(res, ignore_index=True).drop_duplicates(
        subset=["lead", "core_smiles"], keep="last")
    per_sample = pd.concat(samp, ignore_index=True)

    leads = [l.strip() for l in args.leads.read_text().splitlines() if l.strip()]
    res = res[res.lead.isin(leads)].copy()
    res["verdict"] = res.apply(
        lambda r: "never binds" if r["pass_0.55"] > HI
        else "no signal" if r["pass_0.35"] < LO else "usable", axis=1)
    order = sorted(leads, key=lambda c: -res[res.lead == c].T_median.max()
                   if (res.lead == c).any() else 0)

    C, A1 = args.compact, args.only_a
    fig = plt.figure(figsize=((5.5, 2.45) if A1 else (5.5, 2.55)) if C
                     else (13, 7.2))
    if A1:
        ax = fig.add_subplot(1, 1, 1)
    else:
        gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0],
                              wspace=0.42 if C else 0.28)
        ax = fig.add_subplot(gs[0, 0])

    # Drawn from the stored five-number summaries rather than the raw samples:
    # a resumed probe run overwrites per_sample_tanimoto.csv with only its own
    # configurations, so that file is incomplete while probe_results.csv (which
    # is appended per configuration) is not.
    ypos, ylabels = [], []
    y = 0.0
    for cid in order:
        sub = res[res.lead == cid].sort_values("core_hac")
        for _, r in sub.iterrows():
            c = COLORS[r.verdict]
            ax.plot([r.T_min, r.T_max], [y, y], color=c, lw=1.0, alpha=0.7,
                    solid_capstyle="butt", zorder=2)
            ax.add_patch(plt.Rectangle((r.T_p25, y - 0.30), r.T_p75 - r.T_p25, 0.60,
                                       facecolor=c, alpha=0.55, edgecolor=c,
                                       lw=1.0, zorder=3))
            ax.plot([r.T_median], [y], marker="|", ms=15, color="black", mew=2.0,
                    zorder=4)
            ylabels.append(
                f"{cid.replace('CHEMBL','')} c{int(r.core_hac)}/{int(r.attachment_points)}"
                if C else
                f"{cid.replace('CHEMBL','')}  core {int(r.core_hac)}"
                f" / {int(r.attachment_points)}AP")
            ypos.append(y)
            y += 1.0
        y += 0.45

    ax.axvspan(min(FLOORS), max(FLOORS), color="0.85", zorder=0)
    for f in FLOORS:
        ax.axvline(f, color="0.6", lw=0.7, ls=":", zorder=1)
    ax.set_yticks(ypos)
    ax.set_yticklabels(ylabels, fontsize=(5.2 if A1 else 4.6) if C else 7.4)
    ax.set_xlabel("ECFP4 Tanimoto to the starting lead",
                  fontsize=7 if C else None)
    ax.tick_params(axis="x", labelsize=6 if C else None)
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.set_title(("Sampled similarity per lead and core" if A1 else
                  "A  Sampled similarity per lead and core") if C else
                 "A  Sampled similarity per lead and core\n"
                 "box = interquartile range, line = median, whisker = min-max;"
                 " shaded: candidate floors",
                 fontsize=7.5 if C else 9.5, loc="left")
    handles = [plt.Line2D([], [], color=v, lw=6, alpha=0.6, label=k)
               for k, v in COLORS.items()]
    ax.legend(handles=handles, fontsize=5.5 if C else 8, loc="lower right",
              framealpha=0.95, handlelength=1.4 if C else 2.0,
              borderpad=0.3 if C else 0.4, labelspacing=0.3 if C else 0.5)

    if not A1:
        ax2 = fig.add_subplot(gs[0, 1])
        for _, r in res.iterrows():
            ax2.plot(FLOORS, [r[f"pass_{f:.2f}"] for f in FLOORS],
                     marker="o", ms=3.4, lw=1.3, alpha=0.8,
                     color=COLORS[r.verdict])
        ax2.axhspan(LO, HI, color="0.9", zorder=0)
        ax2.axhline(LO, color="0.55", lw=0.8, ls="--")
        ax2.axhline(HI, color="0.55", lw=0.8, ls="--")
        ax2.set_xlabel("similarity floor", fontsize=7 if C else None)
        ax2.set_ylabel("fraction of samples passing", fontsize=7 if C else None)
        ax2.set_ylim(-0.03, 1.03); ax2.set_xticks(FLOORS)
        ax2.tick_params(labelsize=6 if C else None)
        ax2.set_title("B  Pass fraction vs floor" if C else
                      "B  Pass fraction vs floor, one line per core\n"
                      "shaded: usable band, 10-90% passing",
                      fontsize=7.5 if C else 10, loc="left")

    n_us = int((res.verdict == "usable").sum())
    if not C:
        fig.suptitle(
            f"Phase 3: the similarity constraint binds only in a narrow, "
            f"lead-specific window\n"
            f"{len(res)} core configurations over {res.lead.nunique()} leads, "
            f"2000 samples each -- {n_us} usable, "
            f"{int((res.verdict == 'no signal').sum())} give zero reward to every "
            f"sample, {int((res.verdict == 'never binds').sum())} never bind",
            fontsize=11.5, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 1.0) if C else (0, 0, 1, 0.93))

    args.out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(args.out / f"phase3_bindingness.{ext}", dpi=200,
                    bbox_inches="tight")
    print(f"wrote {args.out.relative_to(REPO)}/phase3_bindingness.png (+pdf)")
    print(res.groupby("verdict").size().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
