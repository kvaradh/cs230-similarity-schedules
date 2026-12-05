#!/usr/bin/env python
r"""Emit every scalar the report quotes as a LaTeX macro, from the artifacts.

    python scripts/emit_numbers.py
    # then in main.tex:  \input{numbers.tex}  and write \SurrogateTestRMSE

Why this exists. The milestone quotes the surrogate at RMSE 0.942 / Spearman
0.616. The committed surrogate is 0.9305 / 0.6330, and the committed best-of-N
is a different run again from the one the milestone's prose describes. Every
one of those numbers was correct when it was typed and became wrong when an
upstream artifact was replaced -- which happened three times (the lead swap,
the tautomer-curation fix, the reward-weight re-derivation), each time
invalidating numbers scattered across prose that nobody re-greps.

Two writeups have to agree with each other and with `results/`, and the project
requires that "which settings produced this" never be ambiguous. Hand-copying
cannot deliver that. So the report cites macros, this script generates them
from the artifacts on disk, and a stale number becomes impossible rather than
merely discouraged: if an artifact moves, the macro moves with it.

Every macro records its source in a comment beside it, so a reader of the
generated file can trace any number back to the run that produced it without
reading this script.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import yaml
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.results_store import (arm_fingerprints, arm_summaries,  # noqa: E402
                               graphga_summaries)


# tex_name strips every non-letter, so "fixed@p0.25" and "fixed@p0.5" both
# collapse to "FixedP" and collide. The words are run_arms.sbatch's own: it
# calls p0.25 the "tight baseline" and p0.50 the "MEAN-MATCHED control".
_ARM_TEX = {"fixed@p0.25": "fixed tight", "fixed@p0.5": "fixed matched"}


def arm_tex(label: str) -> str:
    return _ARM_TEX.get(label, label)


def tex_name(s: str) -> str:
    """LaTeX macro names may contain only letters."""
    parts = re.split(r"[^A-Za-z]+", s)
    return "".join(p[:1].upper() + p[1:] for p in parts if p)


class Numbers:
    def __init__(self) -> None:
        self.rows: list[tuple[str, str, str]] = []   # name, value, source

    def add(self, name: str, value, source: str, fmt: str = "{:.4f}") -> None:
        if value is None:
            print(f"  [missing] {name} ({source})")
            return
        v = fmt.format(value) if isinstance(value, float) else str(value)
        self.rows.append((tex_name(name), v, source))

    def add_placeholders_for(self, consumers) -> None:
        """Scan .tex consumers for \\Macro uses we did not define."""
        have = {n for n, _, _ in self.rows}
        wanted: set[str] = set()
        for c in consumers:
            path = Path(c)
            if not path.is_absolute():
                path = REPO / c
            if not path.exists():
                continue
            for m in re.finditer(r"\\([A-Z][A-Za-z]*)\b", path.read_text()):
                wanted.add(m.group(1))
        # Only names that look like ours: defined-looking CamelCase that we
        # know the vocabulary for. Anything else is a real LaTeX command.
        known_prefixes = ("Surrogate", "Split", "Uncertainty", "Weight",
                          "Weights", "Share", "Bestofn", "Hack", "Vina",
                          "Boltz", "Redock", "Artifact", "Endpoint", "Arm",
                          "Traj", "Collapse", "Robust", "Coverage",
                          "Power", "Contrast", "Dead", "LeadPr", "Pool",
                          "GraphGa", "Mmgbsa", "Oracle", "Data", "Train")
        missing = sorted(n for n in wanted - have
                         if n.startswith(known_prefixes))
        for n in missing:
            self.rows.append((n, r"\textbf{??}",
                              "PLACEHOLDER: artifact not on disk yet"))
        if missing:
            print("\n  placeholders for %d macro(s) the report cites but no "
                  "artifact provides yet:" % len(missing))
            for n in missing:
                print(f"    \\{n}")

    def regressions_against(self, dest: Path) -> list[str]:
        """Macros that hold a real number in `dest` but would not after this run.

        Guards the one way this script can destroy information. It is generated
        from artifacts under results/, so running it somewhere those artifacts
        are absent -- a fresh clone, most of all -- replaces real numbers with
        `\\textbf{??}` or drops them entirely. numbers.tex is the only record of
        some reported numbers, so that is a silent, total loss of the result,
        triggered by the command the README tells a reader to run.

        Gaining macros is normal and not reported: artifacts land over the
        course of a project and the report is written against the gaps. Only
        losses count.
        """
        if not dest.exists():
            return []
        old = dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*?)\}%",
                              dest.read_text()))
        new = {n: v for n, v, _ in self.rows}
        return sorted(n for n, v in old.items()
                      if r"\textbf{??}" not in v
                      and r"\textbf{??}" in new.get(n, r"\textbf{??}"))

    def write(self, dest: Path, force: bool = False) -> None:
        lost = self.regressions_against(dest)
        if lost and not force:
            print(f"\nREFUSING TO WRITE {dest}", file=sys.stderr)
            print(f"{len(lost)} macro(s) hold a real number there and would "
                  "lose it in this run:", file=sys.stderr)
            for n in lost[:10]:
                print(f"    \\{n}", file=sys.stderr)
            if len(lost) > 10:
                print(f"    ... and {len(lost) - 10} more", file=sys.stderr)
            print("\nThe artifacts those came from are not on this machine. "
                  "If this is a\nfresh clone, that is expected -- see the "
                  "Reproducing section of README.md\nfor which artifacts are "
                  "committed and which are not. Nothing is wrong\nwith the "
                  "repository; this script simply has nothing to recompute "
                  "them from.\n\nPass --force to overwrite anyway.",
                  file=sys.stderr)
            raise SystemExit(1)
        out = [r"% Generated by scripts/emit_numbers.py. Do not hand-edit:",
               r"% regenerate instead, or the report and results/ will diverge.",
               r"% Each macro names the artifact it came from.", ""]
        seen = set()
        for name, value, source in self.rows:
            if name in seen:
                raise SystemExit(f"duplicate macro name: {name}")
            seen.add(name)
            out.append(r"\newcommand{\%s}{%s}%% %s" % (name, value, source))
        dest.write_text("\n".join(out) + "\n")
        print(f"\nwrote {len(self.rows)} macros to {dest}")
        if lost:
            print(f"--force given: {len(lost)} macro(s) lost their value")


def md_table(summary_md: str, caption: str) -> dict[str, dict[str, float]]:
    """Parse one markdown table out of surrogate summary.md by its caption."""
    lines = summary_md.splitlines()
    try:
        i = next(k for k, l in enumerate(lines) if caption.lower() in l.lower())
    except StopIteration:
        return {}
    rows = {}
    for l in lines[i:]:
        if not l.startswith("|"):
            if rows:
                break
            continue
        cells = [c.strip() for c in l.strip("|").split("|")]
        if len(cells) < 4 or cells[0].startswith("-") or cells[1] == "rmse":
            continue
        try:
            rows[cells[0]] = {"rmse": float(cells[1]), "mae": float(cells[2]),
                              "spearman": float(cells[3])}
        except ValueError:
            continue
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--surrogate", default="surrogate_notautomer")
    ap.add_argument("--bestofn", default="bestofn_final2")
    ap.add_argument("--weights", default="weights_final2")
    ap.add_argument("--boltz-gate", default="boltz_gate40",
                    help="results/<id> holding the Boltz validation gate")
    ap.add_argument("--vina-gate", default="vina_gate_p2.5")
    ap.add_argument("--mmgbsa-unrestrained",
                    default="mmgbsa_unrestrained_p2.5",
                    help="the --restrain 0 arm, for the restraint contrast")
    ap.add_argument("--mmgbsa-replicate", default="mmgbsa_multipose_p2.5",
                    help="an earlier run at IDENTICAL settings to --mmgbsa-"
                         "gate. Emitted to quantify reproducibility, which is "
                         "the finding: same flags, same poses, different dG.")
    ap.add_argument("--mmgbsa-gate", default="mmgbsa_restrained_p2.5",
                    help="results/<id> holding the MM-GBSA validation gate. "
                         "Defaults to the MULTIPOSE run: the single-pose run "
                         "mmgbsa_gate_p2.5 scored only Vina's top pose, and "
                         "Vina's ranking failed this same gate, so that "
                         "number is superseded. See docs/01 change 8.")
    ap.add_argument("--mmgbsa-singlepose", default="mmgbsa_gate_p2.5",
                    help="the superseded single-pose run, emitted for the "
                         "comparison that shows pose choice mattered")
    ap.add_argument("--graphga-contrast", default="graphga_contrast",
                    help="run id of scripts/graphga_contrast.py's artifact")
    ap.add_argument("--trajectory-endpoint", default="endpoint_trajectory",
                    help="results/<id> for the initial/middle checkpoints. "
                         "A SECOND run is needed because the primary is "
                         "computed with --checkpoint final, which filters the "
                         "frame before the trajectory loop runs, so initial "
                         "and middle come back empty there. Only those two "
                         "checkpoints are read here; the final checkpoint and "
                         "every primary statistic stay sourced from "
                         "--endpoint, which is the pre-registered run.")
    ap.add_argument("--contrasts", nargs="*",
                    default=["contrast_movement", "contrast_direction",
                             "contrast_level"],
                    help="run dirs for the three mechanism contrasts from "
                         "run_arms.sbatch's design block")
    ap.add_argument("--arms-glob", default="results/arm_*/summary.json",
                    help="per-run summaries, for the training-efficiency "
                         "macros")
    ap.add_argument("--endpoint", default="endpoint_primary",
                    help="results/<id> holding compute_endpoint.py's "
                         "endpoint.json; absent until the arms are scored, "
                         "which is the normal state before the array drains")
    ap.add_argument("--redock-wide-grid", default="rg_prot_p5.0",
                    help="the wide-box arm of the same grid, for contrast")
    ap.add_argument("--redock-grid", default="rg_prot_p2.5",
                    help="prefix of the redocking grid cell to quote")
    ap.add_argument("--out", type=Path, default=REPO / "writeup/numbers.tex")
    ap.add_argument("--force", action="store_true",
                    help="overwrite --out even where that replaces a real "
                         "number with a placeholder. Needed only when the "
                         "artifacts a macro came from are genuinely gone and "
                         "the loss is intended.")
    ap.add_argument("--consumers", nargs="*",
                    default=["writeup/final.tex", "writeup/main.tex"],
                    help=".tex files to scan for macros we failed to produce, "
                         "so they get visible placeholders instead of "
                         "breaking the build")
    args = ap.parse_args()

    R = REPO / "results"
    N = Numbers()

    # ---- provenance, so the report can state which runs it describes -----
    N.add("artifact surrogate", args.surrogate.replace("_", r"\_"), "argument")
    N.add("artifact bestofn", args.bestofn.replace("_", r"\_"), "argument")

    # ---- the dataset, for the Dataset section ------------------------------
    # The ChEMBL release is INFERRED rather than read from the dump, which
    # records none; the provenance file says so and the report repeats it.
    dcfg = yaml.safe_load((REPO / "configs/data.yaml").read_text())
    N.add("data target", dcfg["target"]["chembl_id"], "configs/data.yaml")
    N.add("data primary endpoint", dcfg["primary_endpoint"],
          "configs/data.yaml")
    N.add("data split method", dcfg["split"]["method"], "configs/data.yaml")
    for k in ("train", "val", "test"):
        N.add(f"data split frac {k}", float(dcfg["split"][k]),
              "configs/data.yaml", "{:g}")
    N.add("data near lead per lead", dcfg["evaluation_leads"]["near_lead_per_lead"],
          "configs/data.yaml", "{:d}")
    N.add("data leads", dcfg["evaluation_leads"]["n"], "configs/data.yaml",
          "{:d}")
    # Both totals are quoted in prose, so they are derived here rather than
    # typed into the report: the near-lead set, and the held-out set the oracle
    # gates run on. A hand-typed total is how the milestone came to quote a
    # surrogate RMSE that three upstream changes had already replaced.
    _n_leads = dcfg["evaluation_leads"]["n"]
    _n_near = dcfg["evaluation_leads"]["near_lead_per_lead"]
    N.add("data near lead total", _n_leads * _n_near, "configs/data.yaml",
          "{:d}")
    N.add("data holdout total", _n_leads + _n_leads * _n_near,
          "configs/data.yaml", "{:d}")
    prov = REPO / "data/raw" / f"{dcfg['target']['chembl_id']}_provenance.json"
    if prov.exists():
        j = json.loads(prov.read_text())
        psrc = f"data/raw/{prov.name}"
        N.add("data raw records", j.get("n_raw_records"), psrc, "{:d}")
        N.add("data fetched", j.get("fetched_utc"), psrc)
        ch = j.get("chembl", {})
        N.add("data chembl release",
              str(ch.get("chembl_db_version", "")).replace("_", r"\_"), psrc)
        N.add("data chembl release date", ch.get("chembl_release_date"), psrc)
    else:
        print(f"  [absent] {prov}")

    # ---- surrogate --------------------------------------------------------
    smd = R / args.surrogate / "summary.md"
    if smd.exists():
        md = smd.read_text()
        src = f"{args.surrogate}/summary.md"
        test = md_table(md, "Held-out metrics")
        near = md_table(md, "Near-lead metrics")
        for label, key in (("D-MPNN, 5-ensemble", "Ensemble"),
                           ("Random forest + ECFP4", "Forest"),
                           ("Ridge + ECFP4", "Ridge"),
                           ("D-MPNN, single", "Single")):
            if label in test:
                N.add(f"surrogate test {key} RMSE", test[label]["rmse"], src)
                N.add(f"surrogate test {key} Spearman",
                      test[label]["spearman"], src)
            if label in near:
                N.add(f"surrogate near {key} RMSE", near[label]["rmse"], src)
                N.add(f"surrogate near {key} Spearman",
                      near[label]["spearman"], src)
        m = re.search(r"train/val/test:\s*(\d+)/(\d+)/(\d+)", md)
        if m:
            for k, v in zip(("Train", "Val", "Test"), m.groups()):
                N.add(f"split {k}", v, src)
            # The Dataset section quotes what the raw records become after
            # curation. Derive it from the same line rather than leaving
            # anyone to add the three splits up by hand.
            N.add("split total", sum(int(v) for v in m.groups()), src, "{:d}")
    cal = R / args.surrogate / "calibration_summary.json"
    if cal.exists():
        j = json.loads(cal.read_text())
        N.add("surrogate std error Spearman", j.get("spearman_std_vs_abs_error"),
              f"{args.surrogate}/calibration_summary.json")
    calcsv = R / args.surrogate / "calibration.csv"
    if calcsv.exists():
        c = pd.read_csv(calcsv)
        top = c.loc[c["bin"] == c["bin"].max(), "mean_abs_error"].iloc[0]
        rest = c.loc[c["bin"] != c["bin"].max(), "mean_abs_error"].mean()
        N.add("uncertainty top quintile MAE", float(top),
              f"{args.surrogate}/calibration.csv")
        N.add("uncertainty lower four MAE", float(rest),
              f"{args.surrogate}/calibration.csv")
        N.add("uncertainty ratio", float(top / rest),
              "derived from calibration.csv", "{:.2f}")

    # ---- surrogate training protocol -------------------------------------
    # The architecture and the regularisation/model-selection settings. Read
    # from the copy inside the run directory, which is the record of what
    # produced the surrogate numbers above, not from configs/.
    sycfg = R / args.surrogate / "surrogate.yaml"
    if sycfg.exists():
        sy = yaml.safe_load(sycfg.read_text()) or {}
        m, tr = sy.get("model") or {}, sy.get("training") or {}
        ssrc = f"{args.surrogate}/surrogate.yaml"
        N.add("surrogate depth", m.get("message_passing_depth"), ssrc, "{:d}")
        N.add("surrogate hidden", m.get("hidden_size"), ssrc, "{:d}")
        N.add("surrogate ffn layers", m.get("ffn_layers"), ssrc, "{:d}")
        N.add("surrogate dropout", m.get("dropout"), ssrc, "{:g}")
        N.add("surrogate ensemble size", sy.get("ensemble_size"), ssrc, "{:d}")
        N.add("surrogate epochs", tr.get("epochs"), ssrc, "{:d}")
        N.add("surrogate batch size", tr.get("batch_size"), ssrc, "{:d}")
        N.add("surrogate patience", tr.get("early_stopping_patience"), ssrc,
              "{:d}")
        lr = tr.get("lr")
        if lr is not None:
            N.add("surrogate lr", f"{float(lr):g}", ssrc)
    else:
        print(f"  [absent] {sycfg}")

    # ---- reward weights ---------------------------------------------------
    rcfg = yaml.safe_load((REPO / "configs/reward.yaml").read_text())
    w = rcfg.get("weights", {})
    for k in ("activity", "qed", "sa"):
        if k in w:
            N.add(f"weight {k}", float(w[k]), "configs/reward.yaml", "{:g}")
    N.add("uncertainty threshold",
          float(rcfg.get("uncertainty", {}).get("threshold", float("nan"))),
          "configs/reward.yaml")
    ws = R / args.weights / "weight_shares.json"
    if ws.exists():
        j = json.loads(ws.read_text())
        N.add("weights gate passing", j.get("n_gate_passing"),
              f"{args.weights}/weight_shares.json")
        # The achieved shares for the committed weights are already on disk,
        # in `recommended_achieves` -- derive_weights.py records them for the
        # ROUNDED weights it recommends, which are exactly the committed ones.
        # An earlier version of this looked in `variance_shares`, a table of
        # hand-picked candidate triples that contains no row for
        # (3.25, 1, 2.0), matched the key on the substring "applied", and
        # emitted the superseded (2, 1, 1.75) shares as though they described
        # the committed weights. So the recommendation is cross-checked against
        # configs/reward.yaml before its shares are emitted: if the two ever
        # disagree, the config and the derivation have drifted apart and
        # quoting either number would be wrong.
        want = (float(w.get("activity", 0)), float(w.get("qed", 0)),
                float(w.get("sa", 0)))
        rec = j.get("recommended_weights") or {}
        got = tuple(float(rec.get("component_" + k, float("nan")))
                    for k in ("activity", "qed", "sa"))
        ach = j.get("recommended_achieves") or {}
        if got == want and ach:
            for k, short in (("activity", "Activity"), ("qed", "QED"),
                             ("sa", "SA")):
                v = ach.get("component_" + k)
                if v is not None:
                    N.add(f"share {short}", float(v) * 100,
                          f"{args.weights} recommended_achieves", "{:.1f}")
        else:
            print(f"  [missing] achieved shares: configs/reward.yaml has "
                  f"{want} but {args.weights} recommends {got}. The config and "
                  "the derivation have drifted; re-run derive_weights.py "
                  "against the committed best-of-N.")

    # ---- best-of-N --------------------------------------------------------
    bo = R / args.bestofn / "best_of_n_summary.csv"
    if bo.exists():
        d = pd.read_csv(bo)
        src = f"{args.bestofn}/best_of_n_summary.csv"
        N.add("bestofn leads", len(d), src)
        N.add("bestofn N per lead", int(d.n_sampled.iloc[0]), src)
        N.add("bestofn pass min", float(d.pass_gate_frac.min()), src)
        N.add("bestofn pass max", float(d.pass_gate_frac.max()), src)
        N.add("bestofn pass mean", float(d.pass_gate_frac.mean()), src)
        N.add("bestofn pass sd", float(d.pass_gate_frac.std()), src)
        if "topk_beats_lead" in d:
            N.add("bestofn beats total", int(d.topk_beats_lead.sum()), src)
            N.add("bestofn leads with any beat",
                  int((d.topk_beats_lead > 0).sum()), src)
            k = int(d.topk_beats_lead.max())
            N.add("bestofn saturated leads",
                  int((d.topk_beats_lead == k).sum()), src)
            N.add("bestofn topk", k, src)
    verd = R / args.bestofn / "verdict.json"
    if verd.exists():
        j = json.loads(verd.read_text())
        N.add("hack eligible", j.get("hacks_eligible"),
              f"{args.bestofn}/verdict.json")
        N.add("hack beating", j.get("hacks_beating_passing_median"),
              f"{args.bestofn}/verdict.json")

    # ---- oracle validation ------------------------------------------------
    if args.boltz_gate:
        bg = R / args.boltz_gate / "boltz_gate.json"
        if bg.exists():
            j = json.loads(bg.read_text())
            src = f"{args.boltz_gate}/boltz_gate.json"
            N.add("boltz gate Spearman", j.get("spearman_all"), src)
            N.add("boltz gate P", j.get("p_all"), src, "{:.4f}")
            N.add("boltz gate N", j.get("n_all"), src)
            N.add("boltz gate pActivity min", j.get("p_activity_min"), src,
                  "{:.2f}")
            N.add("boltz gate pActivity max", j.get("p_activity_max"), src,
                  "{:.2f}")
            # Reported for the same reason as Vina's: a rank correlation that
            # is really molecular size in disguise says nothing about binding.
            # Boltz's gets STRONGER once size is partialled out, Vina's does
            # not, which is the like-for-like the report was missing.
            N.add("boltz gate partial",
                  j.get("partial_spearman_controlling_size"), src)
            N.add("boltz gate size confound",
                  j.get("spearman_size_vs_boltz"), src)
            # The affinity head is the gate; the binary head is an independent
            # second opinion from the same model, and runs the other way.
            N.add("boltz gate pbinary Spearman",
                  j.get("spearman_pbinary_all"), src)
            N.add("boltz gate pbinary P", j.get("p_pbinary_all"), src,
                  "{:.4g}")
    vg = R / args.vina_gate / "vina_gate.json"
    if vg.exists():
        j = json.loads(vg.read_text())
        src = f"{args.vina_gate}/vina_gate.json"
        N.add("vina gate Spearman", j.get("spearman_all"), src)
        N.add("vina gate P", j.get("p_all"), src, "{:.4g}")
        N.add("vina gate N", j.get("n_all"), src)
        N.add("vina gate partial", j.get("partial_spearman_controlling_size"),
              src)
        N.add("vina gate box volume", j.get("box_volume"), src, "{:.0f}")
        # The size confound, which is the one thing Vina DOES track here. The
        # two rank correlations are stored; their p-values are not, and
        # re-running scripts/vina_gate.py to capture them would mean docking
        # again. They are recomputed from the committed per-molecule table
        # instead, and the recomputed rho is checked against the stored one so
        # that a drifting artifact drops the macros rather than misreporting
        # them. Boltz's counterpart lives in boltz_gate.json above.
        vcsv = R / args.vina_gate / "vina_gate.csv"
        if vcsv.exists():
            V = pd.read_csv(vcsv).dropna(subset=["vina_top", "n_heavy",
                                                 "p_activity"])
            csrc = f"{args.vina_gate}/vina_gate.csv"
            pairs = (("size confound", "vina_top",
                      "spearman_size_vs_vina"),
                     ("size vs activity", "p_activity",
                      "spearman_size_vs_pactivity"))
            for tag, col, stored_key in pairs:
                r, pv = stats.spearmanr(V.n_heavy, V[col])
                stored = j.get(stored_key)
                if stored is not None and abs(float(r) - stored) > 1e-6:
                    print(f"  [drift] vina gate {tag}: recomputed {r:.6f} "
                          f"but {src} stores {stored:.6f}; macros omitted")
                    continue
                N.add(f"vina gate {tag}", float(r), csrc)
                N.add(f"vina gate {tag} P", float(pv), csrc, "{:.4f}")
        else:
            print(f"  [absent] {args.vina_gate}/vina_gate.csv")

    # ---- redocking control -------------------------------------------------
    cells = sorted(R.glob(f"{args.redock_grid}_s*/redock_control.json"))
    if cells:
        vals = [json.loads(p.read_text()) for p in cells]
        core_top = [v.get("rmsd_core_top_pose") for v in vals
                    if v.get("rmsd_core_top_pose") is not None]
        whole = [v.get("rmsd_top_pose") for v in vals
                 if v.get("rmsd_top_pose") is not None]
        src = f"{args.redock_grid}_s* ({len(cells)} seeds)"
        if core_top:
            N.add("redock core median", float(pd.Series(core_top).median()), src)
            N.add("redock core min", float(min(core_top)), src, "{:.2f}")
            N.add("redock core max", float(max(core_top)), src, "{:.2f}")
        if whole:
            N.add("redock whole median", float(pd.Series(whole).median()), src)
        N.add("redock seeds", len(cells), src)
        # The box-size comparison the report makes. Both top scores are medians
        # over the same seeds: the wide box's best-scoring pose is off-site and
        # outscores the tight box's, whose top pose IS the crystal pose. A
        # docking score therefore cannot validate a docking setup.
        wide = sorted(R.glob(f"{args.redock_wide_grid}_s*/redock_control.json"))
        if wide and cells:
            wv = [json.loads(q.read_text()) for q in wide]
            wsrc = f"{args.redock_wide_grid}_s* ({len(wv)} seeds)"
            N.add("redock wide core median",
                  float(pd.Series([v["rmsd_core_top_pose"] for v in wv])
                        .median()), wsrc, "{:.2f}")
            N.add("redock wide top score",
                  float(pd.Series([v["top_score"] for v in wv]).median()),
                  wsrc, "{:.2f}")
            N.add("redock tight top score",
                  float(pd.Series([v["top_score"] for v in vals]).median()),
                  src, "{:.2f}")
        # "the correct pose is always generated, the wide box merely mis-ranks
        # it": the worst best-of-n_poses core RMSD over EVERY grid cell run,
        # both boxes and both protonation states.
        every = sorted(R.glob("rg_*_s*/redock_control.json"))
        best = [json.loads(q.read_text()).get("rmsd_core_best_pose")
                for q in every]
        best = [b for b in best if b is not None]
        if best:
            N.add("redock core best worst", float(max(best)),
                  f"rg_*_s* ({len(best)} cells)", "{:.2f}")
        if vals[0].get("core_n_atoms"):
            N.add("redock core atoms", vals[0]["core_n_atoms"], src)

    # ---- Boltz replicate noise --------------------------------------------
    rp = R / "boltz_replicates" / "replicates.json"
    if rp.exists():
        j = json.loads(rp.read_text())
        src = "boltz_replicates/replicates.json"
        N.add("boltz noise sd", j.get("mean_within_molecule_sd_log10"), src)
        N.add("boltz noise kcal", j.get("kcal_per_mol"), src, "{:.2f}")
        N.add("boltz noise snr", j.get("snr"), src, "{:.2f}")
        N.add("boltz topk retained", j.get("topk_retained"), src)
        # What the replicate noise does to the gate when it is propagated.
        # frac_resamples_negative counts resamples with rho < 0, i.e. with the
        # SIGN the scorer needs, which is not the same claim as significance:
        # the report says "negative" for that reason and quotes the interval
        # beside it.
        N.add("boltz noise between sd", j.get("between_molecule_sd"), src)
        N.add("boltz gate resample sd", j.get("gate_spearman_noise_sd"), src)
        ci = j.get("gate_spearman_ci") or [None, None]
        N.add("boltz gate resample ci lo", ci[0], src)
        N.add("boltz gate resample ci hi", ci[1], src)
        frac = j.get("frac_resamples_negative")
        N.add("boltz gate resample frac negative",
              None if frac is None else 100.0 * frac, src, "{:.0f}")

    # ---- the arm endpoint ------------------------------------------------
    #
    # Every scalar the Results section quotes comes from here, so that the
    # report cannot state an endpoint the artifacts do not contain. Absent
    # before the array is scored; the placeholder pass below then emits a
    # visible \textbf{??} for each one and the document still compiles, which
    # is what lets the page budget be checked while Results is unwritten.
    ep = R / args.endpoint / "endpoint.json"
    if ep.exists():
        j = json.loads(ep.read_text())
        src = f"{args.endpoint}/endpoint.json"

        def paired(block, prefix, source):
            """One paired comparison -> its four scalars."""
            if not isinstance(block, dict) or "error" in block:
                return
            N.add(f"{prefix} diff", block.get("mean_difference"), source)
            ci = block.get("ci95") or [None, None]
            N.add(f"{prefix} ci lo", ci[0], source)
            N.add(f"{prefix} ci hi", ci[1], source)
            N.add(f"{prefix} p", block.get("wilcoxon_p"), source)
            N.add(f"{prefix} n leads", block.get("n_leads"), source)
            N.add(f"{prefix} leads favouring",
                  block.get("leads_favouring_a"), source)

        paired(j.get("primary_boltz"), "endpoint primary", src)
        paired(j.get("primary_vina"), "endpoint primary vina", src)
        # docs/01 change 7 robustness check: the superseded pooled unit
        paired((j.get("robustness_pooled_subset") or {}).get("boltz"),
               "robust pooled", src)
        # the over-optimisation trajectory
        for ck in ("initial", "middle", "final"):
            paired(((j.get("trajectory") or {}).get(ck) or {}).get("boltz"),
                   f"traj {ck}", src)
        N.add("endpoint candidate rows", j.get("n_candidate_rows"), src,
              "{:d}")
        N.add("coverage distinct", j.get("coverage_distinct_total"), src,
              "{:d}")
        N.add("coverage survivor rows", j.get("coverage_survivor_rows"), src,
              "{:d}")
        for ck, c in (j.get("coverage_by_checkpoint") or {}).items():
            N.add(f"coverage {ck} pass rate", c.get("pass_rate") * 100.0
                  if c.get("pass_rate") is not None else None, src, "{:.1f}")
            N.add(f"coverage {ck} distinct", c.get("distinct_survivors"),
                  src, "{:d}")
        N.add("endpoint top k", j.get("top_k"), src, "{:d}")
    else:
        print(f"  [absent] {ep.relative_to(REPO)} -- Results macros will be "
              "placeholders (expected until the arms are scored)")

    # --- the Graph-GA baseline ------------------------------------------------
    # Read from the 100 run summaries rather than from an endpoint, because
    # these are properties of the SEARCH (did it spend its budget, did it
    # optimize) and the report has to state them whether or not the baseline
    # ends up scored. The budget numbers in particular are the whole claim to
    # a fair comparison, so they are macros, not prose.
    rows, ga_src = graphga_summaries(REPO)
    if rows:
        import statistics as st
        src = f"{len(rows)} runs, {ga_src}"
        N.add("graph ga runs", len(rows), src, "{:d}")
        N.add("graph ga leads", len({r["lead"] for r in rows}), src, "{:d}")
        N.add("graph ga seeds", len({r["seed"] for r in rows}), src, "{:d}")
        budget = rows[0]["budget_evaluations"]
        N.add("graph ga budget", budget, src, "{:d}")
        for key, label in (("unique_evaluations", "unique"),
                           ("reward_proposals_incl_duplicates", "proposals"),
                           ("generations_run", "generations")):
            v = [r[key] for r in rows]
            N.add(f"graph ga {label} min", min(v), src, "{:d}")
            N.add(f"graph ga {label} max", max(v), src, "{:d}")
            N.add(f"graph ga {label} median", int(st.median(v)), src, "{:d}")
        # The ratio that answers "was the baseline starved?" under the
        # proposals convention, where GRPO spends exactly `budget`.
        prop = [r["reward_proposals_incl_duplicates"] for r in rows]
        N.add("graph ga proposal ratio min", min(prop) / budget, src, "{:.1f}")
        N.add("graph ga proposal ratio max", max(prop) / budget, src, "{:.1f}")
        for key, label in (("best_reward", "best reward"),
                           ("mean_reward_final_population", "final mean reward")):
            v = [r[key] for r in rows]
            N.add(f"graph ga {label} min", min(v), src)
            N.add(f"graph ga {label} max", max(v), src)
            N.add(f"graph ga {label} median", st.median(v), src)
        stops = Counter(r["stopped_on"] for r in rows)
        for k in ("converged", "budget", "time", "cap"):
            N.add(f"graph ga stopped {k}", stops.get(k, 0), src, "{:d}")
        over = [r["unique_evaluations"] - r["budget_evaluations"] for r in rows
                if r["unique_evaluations"] > r["budget_evaluations"]]
        N.add("graph ga over budget runs", len(over), src, "{:d}")
        N.add("graph ga max overshoot", max(over) if over else 0, src, "{:d}")
        N.add("graph ga max overshoot pct",
              100.0 * max(over) / budget if over else 0.0, src, "{:.3f}")
        N.add("graph ga init gate passing min",
              min(r["init_gate_passing"] for r in rows), src, "{:d}")
        N.add("graph ga init gate passing median",
              int(st.median([r["init_gate_passing"] for r in rows])), src, "{:d}")
        N.add("graph ga seconds median",
              int(st.median([r["ga_seconds"] for r in rows])), src, "{:d}")
        N.add("graph ga runs with no gate passing molecule",
              sum(1 for r in rows if r["best_reward"] <= 0), src, "{:d}")
        print(f"  [graph-ga] {len(rows)} runs, "
              f"{stops.get('time', 0)} stopped on the wall-clock ceiling")
    else:
        print("  [absent] results/graphga_s*_CHEMBL*/summary.json -- "
              "baseline macros will be placeholders")

    # --- the Graph-GA contrast ------------------------------------------------
    # Separate from the block above on purpose. Those macros are properties of
    # the SEARCH (did it spend its budget, did it optimize); these are the
    # COMPARISON against the arms, and the comparison needs four measurements
    # rather than one because the baseline is not another arm -- different
    # search, different action space, different molecule count. Emitting a
    # single "the GA won/lost" scalar would be the mistake the artifact exists
    # to prevent.
    gc = REPO / "results" / args.graphga_contrast / "contrast.json"
    if gc.exists():
        c = json.loads(gc.read_text())
        src = f"{args.graphga_contrast}/contrast.json"
        base = c["baseline_arm"]
        ref = c["draw_count_corrected"]["reference_arm"]
        N.add("graph ga contrast reference arm", arm_tex(ref), src)
        N.add("graph ga contrast distinct ga",
              c["distinct_molecules_per_cell"][base], src, "{:.1f}")
        N.add("graph ga contrast distinct arm",
              c["distinct_molecules_per_cell"][ref], src, "{:.1f}")
        N.add("graph ga contrast tanimoto ga",
              c["mean_tanimoto_to_lead"][base], src)
        N.add("graph ga contrast tanimoto arm",
              c["mean_tanimoto_to_lead"][ref], src)

        so = c["shared_objective"]
        N.add("graph ga contrast best reward ga",
              so["mean_best_reward_per_cell"][base], src)
        N.add("graph ga contrast best reward arm",
              so["mean_best_reward_per_cell"][ref], src)
        d = so["paired_vs_baseline"][ref]
        N.add("graph ga contrast reward diff", d["mean_difference"], src)
        N.add("graph ga contrast reward p", d["wilcoxon_p"], src)
        N.add("graph ga contrast reward leads", d["leads_favouring_arm"], src, "{:d}")
        N.add("graph ga contrast n leads", d["n_leads"], src, "{:d}")
        # The worst case across arms, so the report can say "every arm" and
        # cite the weakest instance of the claim rather than the strongest.
        worst = max((v["mean_difference"], a)
                    for a, v in so["paired_vs_baseline"].items()
                    if "error" not in v and a != "best-of-N")
        N.add("graph ga contrast reward diff weakest", worst[0], src)
        N.add("graph ga contrast reward diff weakest arm", arm_tex(worst[1]), src)
        N.add("graph ga contrast reward p max",
              max(v["wilcoxon_p"] for a, v in so["paired_vs_baseline"].items()
                  if "error" not in v and a != "best-of-N"), src)

        dc = c["draw_count_corrected"]
        N.add("graph ga contrast subsample n",
              dc["subsampled_to_n_distinct"], src, "{:d}")
        N.add("graph ga contrast subsample reps", dc["replicates"], src, "{:d}")
        N.add("graph ga contrast best reward ga subsampled",
              dc["baseline_best_reward_subsampled"], src)
        ds = dc["paired_vs_baseline"][ref]
        N.add("graph ga contrast reward diff subsampled", ds["mean_difference"], src)
        N.add("graph ga contrast reward p subsampled", ds["wilcoxon_p"], src)
        N.add("graph ga contrast reward leads subsampled",
              ds["leads_favouring_arm"], src, "{:d}")

        ret = c["action_space"]["best_molecule_retains_committed_core"]
        N.add("graph ga contrast core kept ga", ret[base]["retained"], src, "{:d}")
        N.add("graph ga contrast core cells", ret[base]["n"], src, "{:d}")
        N.add("graph ga contrast core kept arm", ret[ref]["retained"], src, "{:d}")
        N.add("graph ga contrast core abandoned ga",
              ret[base]["n"] - ret[base]["retained"], src, "{:d}")

        for scorer in ("boltz", "vina"):
            blk = c["oracle"].get(scorer)
            if not blk:
                continue
            tag = f"graph ga contrast {scorer}"
            N.add(f"{tag} ga", blk["mean_rank_change"][base], src)
            N.add(f"{tag} arm", blk["mean_rank_change"][ref], src)
            v = blk["paired_vs_baseline"][ref]
            N.add(f"{tag} diff", v["mean_difference"], src)
            N.add(f"{tag} p", v["wilcoxon_p"], src)
            N.add(f"{tag} leads", v["leads_favouring_arm"], src, "{:d}")

        ag = c.get("oracle_agreement") or {}
        N.add("oracle agreement n", ag.get("n"), src, "{:d}")
        N.add("oracle spearman vina boltz", ag.get("spearman_vina_boltz"), src)
        N.add("oracle spearman logp vina", ag.get("spearman_logp_vina"), src)
        N.add("oracle spearman logp boltz", ag.get("spearman_logp_boltz"), src)
        N.add("oracle partial spearman",
              ag.get("partial_spearman_controlling_logp"), src)

        ps = c["pool_shift"]
        N.add("pool arms only distinct", ps["arms_only"]["distinct_total"], src, "{:d}")
        N.add("pool with baseline distinct",
              ps["with_baseline"]["distinct_total"], src, "{:d}")
        pb = ps["with_baseline"]["primary_boltz"]
        if pb:
            N.add("pool with baseline primary boltz", pb["mean_difference"], src)
            N.add("pool with baseline primary boltz ci lo", pb["ci95"][0], src)
            N.add("pool with baseline primary boltz ci hi", pb["ci95"][1], src)
            N.add("pool with baseline primary boltz p", pb["wilcoxon_p"], src)
            N.add("pool with baseline primary boltz leads",
                  pb["leads_favouring_a"], src, "{:d}")
        print(f"  [graph-ga contrast] {base} vs {ref}: reward "
              f"{d['mean_difference']:+.4f} p={d['wilcoxon_p']:.4f}, core kept "
              f"{ret[base]['retained']}/{ret[base]['n']}")
    else:
        print(f"  [absent] {args.graphga_contrast}/contrast.json -- "
              "baseline contrast macros will be placeholders")

    # --- the initial/middle trajectory, from its own run --------------------
    tep = REPO / "results" / args.trajectory_endpoint / "endpoint.json"
    if tep.exists():
        tj = json.loads(tep.read_text())
        tsrc = f"{args.trajectory_endpoint}/endpoint.json"

        def paired_t(block, prefix):
            if not isinstance(block, dict) or "error" in block:
                return
            N.add(f"{prefix} diff", block.get("mean_difference"), tsrc)
            ci = block.get("ci95") or [None, None]
            N.add(f"{prefix} ci lo", ci[0], tsrc)
            N.add(f"{prefix} ci hi", ci[1], tsrc)
            N.add(f"{prefix} p", block.get("wilcoxon_p"), tsrc)
            N.add(f"{prefix} leads favouring",
                  block.get("leads_favouring_a"), tsrc)

        # ONLY initial and middle. The final checkpoint is already emitted
        # from the pre-registered run above, and Numbers.write refuses a
        # duplicate macro name, so adding it here would stop the build --
        # which is the behaviour we want rather than two sources silently
        # disagreeing about the headline.
        for ck in ("initial", "middle"):
            paired_t(((tj.get("trajectory") or {}).get(ck) or {}).get("boltz"),
                     f"traj {ck}")
            c = (tj.get("coverage_by_checkpoint") or {}).get(ck) or {}
            N.add(f"coverage {ck} pass rate",
                  c.get("pass_rate") * 100.0
                  if c.get("pass_rate") is not None else None, tsrc, "{:.1f}")
            N.add(f"coverage {ck} distinct", c.get("distinct_survivors"),
                  tsrc, "{:d}")
    else:
        print(f"  [absent] {args.trajectory_endpoint}/endpoint.json -- the "
              "initial/middle trajectory macros will be placeholders")

    # --- the three mechanism contrasts --------------------------------------
    for rid in args.contrasts:
        cp = REPO / "results" / rid / "endpoint.json"
        if not cp.exists():
            print(f"  [absent] {rid}/endpoint.json")
            continue
        cj = json.loads(cp.read_text())
        csrc = f"{rid}/endpoint.json"
        label = rid.replace("contrast_", "")
        for sc in ("boltz", "vina"):
            b = cj.get(f"primary_{sc}")
            if not isinstance(b, dict) or "error" in b:
                continue
            pre = f"contrast {label} {sc}"
            N.add(f"{pre} diff", b.get("mean_difference"), csrc)
            ci = b.get("ci95") or [None, None]
            N.add(f"{pre} ci lo", ci[0], csrc)
            N.add(f"{pre} ci hi", ci[1], csrc)
            N.add(f"{pre} p", b.get("wilcoxon_p"), csrc)
            N.add(f"{pre} leads favouring", b.get("leads_favouring_a"), csrc)

    # --- per-arm means and the collapse tests, from rank_change.csv ---------
    # The Results section needs a per-arm number for every arm, and the
    # project rule is that no number is typed into the writeup. rank_change.csv
    # is the primary run's per-(lead, arm, seed) table, so these are the same
    # rows the endpoint was computed from, aggregated the same way.
    rcp = REPO / "results" / args.endpoint / "rank_change.csv"
    if rcp.exists():
        R = pd.read_csv(rcp)
        rsrc = f"{args.endpoint}/rank_change.csv"
        for sc in ("boltz", "vina"):
            sub = R[(R.scorer == sc) & (R.weight == "unique")]
            for arm, g in sub.groupby("arm_label"):
                per_lead = g.groupby("lead").rank_change.mean()
                N.add(f"arm {arm_tex(arm)} {sc} rank change",
                      float(per_lead.mean()), rsrc)
                # How many distinct molecules each arm contributes to the
                # shared pool. The percentile is taken within that pool, so
                # the arms being unequal here is a threat to the comparison,
                # not a detail: it belongs in the writeup as a number.
                if sc == "boltz":
                    N.add(f"arm {arm_tex(arm)} unique mean",
                          float(g.n_unique.mean()), rsrc, "{:.1f}")
            # Where the known lead sits in a pool of novel molecules: the
            # leakage diagnostic. Reported because Boltz-2 was trained on
            # ChEMBL and these leads are in ChEMBL.
            lp = sub.groupby("lead").lead_pr.first()
            N.add(f"lead pr {sc} mean", float(lp.mean()), rsrc)
            N.add(f"lead pr {sc} median", float(lp.median()), rsrc)
            N.add(f"lead pr {sc} at ceiling",
                  int((lp >= 0.99999).sum()), rsrc, "{:d}")
        # The spread of distinct survivors per lead under the frozen policy,
        # which bounds what any oracle budget can resolve. best-of-N only, so
        # it is a property of the core and its floor rather than of training.
        bo = R[(R.scorer == "boltz") & (R.weight == "unique")
               & (R.arm_label == "best-of-N")]
        if len(bo):
            N.add("collapse bestofn unique min", int(bo.n_unique.min()), rsrc,
                  "{:d}")
            N.add("collapse bestofn unique max", int(bo.n_unique.max()), rsrc,
                  "{:d}")
        N.add("pool size per lead",
              int(R[(R.scorer == "boltz") & (R.weight == "unique")]
                  .groupby("lead").n_unique.sum().mean()), rsrc, "{:d}")

        # Absolute rank change at each checkpoint, which the pooled
        # --checkpoint all run cannot give: its rank_change.csv carries no
        # checkpoint column. One run per checkpoint, so the over-optimisation
        # claim cites an artifact rather than a log line.
        for ck in ("initial", "middle"):
            ckp = REPO / "results" / f"endpoint_ck_{ck}" / "rank_change.csv"
            if not ckp.exists():
                print(f"  [absent] endpoint_ck_{ck}/rank_change.csv")
                continue
            Rk = pd.read_csv(ckp)
            ksrc = f"endpoint_ck_{ck}/rank_change.csv"
            sub = Rk[(Rk.scorer == "boltz") & (Rk.weight == "unique")]
            for arm, g in sub.groupby("arm_label"):
                N.add(f"arm {arm_tex(arm)} boltz rank change {ck}",
                      float(g.groupby("lead").rank_change.mean().mean()),
                      ksrc)

        def collapse_pair(A, B, col, prefix):
            sub = R[(R.scorer == "boltz") & (R.weight == "unique")]
            a = sub[sub.arm_label == A].groupby("lead")[col].mean()
            b = sub[sub.arm_label == B].groupby("lead")[col].mean()
            j = pd.concat({"a": a, "b": b}, axis=1).dropna()
            if len(j) < 3:
                return
            w = stats.wilcoxon(j.a, j.b)
            N.add(f"{prefix} diff", float((j.a - j.b).mean()), rsrc)
            N.add(f"{prefix} p", float(w.pvalue), rsrc)
            N.add(f"{prefix} leads favouring",
                  int((j.a > j.b).sum()), rsrc, "{:d}")

        # Why the primary is null, decomposed. The paired test's unit is the
        # LEAD, so its variance is between-lead heterogeneity plus whatever
        # seed noise survives averaging 10 seeds. Splitting the two says
        # whether more seeds (cheap, no new leads, no surrogate retrain) or
        # more leads (blocked: every eligible lead sits in the surrogate's
        # training split) is the binding constraint.
        def power_decomposition(A, B, sc="boltz"):
            sub = R[(R.scorer == sc) & (R.weight == "unique")]
            a = sub[sub.arm_label == A].set_index(["lead", "seed"]).rank_change
            b = sub[sub.arm_label == B].set_index(["lead", "seed"]).rank_change
            j = pd.concat({"a": a, "b": b}, axis=1).dropna()
            if j.empty:
                return
            d = (j.a - j.b).groupby(level=0)
            lead_means, within = d.mean(), d.var(ddof=1)
            k = float(d.count().mean())
            tot = float(lead_means.var(ddof=1))
            seed = float(within.mean() / k)
            between = max(tot - seed, 0.0)
            eff = float(lead_means.mean())
            n = len(lead_means)
            N.add(f"power {sc} sd per lead", float(lead_means.std(ddof=1)),
                  rsrc)
            N.add(f"power {sc} seed share", 100.0 * seed / tot, rsrc,
                  "{:.1f}")
            N.add(f"power {sc} seeds per lead", int(round(k)), rsrc, "{:d}")
            # the asymptote: infinite seeds removes the seed term entirely
            if between > 0:
                t_inf = abs(eff) / (between ** 0.5) * (n ** 0.5)
                N.add(f"power {sc} seed limit p",
                      float(2 * stats.t.sf(t_inf, n - 1)), rsrc)
            # leads needed for 80% power at the observed effect size
            dz = abs(eff) / (tot ** 0.5)
            if dz > 0:
                N.add(f"power {sc} leads for eighty",
                      int(round((1.959964 + 0.841621) ** 2 / dz ** 2)), rsrc,
                      "{:d}")
            N.add(f"power {sc} cohen dz", dz, rsrc)

        power_decomposition("curriculum-linear", "fixed@p0.25")

        collapse_pair("curriculum-linear", "loosening-linear",
                      "n_unique", "collapse unique cur vs loose")
        collapse_pair("curriculum-linear", "loosening-linear",
                      "top_mol_share", "collapse topshare cur vs loose")
        collapse_pair("curriculum-linear", "fixed@p0.25",
                      "n_unique", "collapse unique cur vs tight")
        print(f"  [per-arm] {R.arm_label.nunique()} arms from {rsrc}")
    else:
        print(f"  [absent] {args.endpoint}/rank_change.csv -- per-arm and "
              "collapse macros will be placeholders")

    # --- training efficiency, from the 800 per-run summaries ----------------
    # These are the only comparisons in the project that reach significance.
    # The dead-group TRACE is a pre-registered secondary (docs/01:141); the
    # between-arm contrasts of it below are not, and the report labels them
    # descriptive. They are emitted so the report cites them from the
    # artifacts rather than by hand, exactly like every other number.
    arms, arms_src = arm_summaries(REPO)
    if arms:
        import collections
        import statistics as sst
        N.add("train seeds", len({j["seed"] for j in arms}), arms_src, "{:d}")
        N.add("train leads", len({j["lead"] for j in arms}), arms_src, "{:d}")
        per = collections.defaultdict(lambda: collections.defaultdict(dict))
        agg = collections.defaultdict(lambda: collections.defaultdict(list))
        for j in arms:
            a, lead = j["arm_label"], j["lead"]
            for k in ("dead_group_frac", "gate_pass_frac_mean",
                      "floor_first", "floor_last",
                      "reward_mean_first_quarter",
                      "reward_mean_last_quarter", "reward_delta"):
                agg[a][k].append(j[k])
                per[a].setdefault(lead, {}).setdefault(k, []).append(j[k])
        asrc = arms_src
        for a, d in sorted(agg.items()):
            tag = f"arm {arm_tex(a)}"
            N.add(f"{tag} dead group frac", sst.mean(d["dead_group_frac"]),
                  asrc)
            N.add(f"{tag} gate pass frac", sst.mean(d["gate_pass_frac_mean"]),
                  asrc)
            N.add(f"{tag} floor first", sst.mean(d["floor_first"]), asrc)
            N.add(f"{tag} floor last", sst.mean(d["floor_last"]), asrc)
            N.add(f"{tag} floor delta",
                  sst.mean(d["floor_last"]) - sst.mean(d["floor_first"]), asrc)
            N.add(f"{tag} reward first",
                  sst.mean(d["reward_mean_first_quarter"]), asrc)
            N.add(f"{tag} reward last",
                  sst.mean(d["reward_mean_last_quarter"]), asrc)
            N.add(f"{tag} reward delta", sst.mean(d["reward_delta"]), asrc)
            N.add(f"{tag} n runs", len(d["dead_group_frac"]), asrc, "{:d}")

        # Across every trained run: the objective moved, and by how much.
        all_delta = [j["reward_delta"] for j in arms]
        N.add("train reward delta mean", sst.mean(all_delta), asrc)
        N.add("train reward delta min", min(all_delta), asrc)
        N.add("train reward rose runs",
              sum(1 for v in all_delta if v > 0), asrc, "{:d}")
        N.add("train reward n runs", len(all_delta), asrc, "{:d}")

        # The hyperparameters the Methods section has to state. Taken from
        # the per-run fingerprints rather than from argparse defaults, and
        # emitted only where all 800 runs agree -- a value that differed
        # between runs is not a property of the experiment and is dropped
        # with a printed warning instead of being averaged into a fiction.
        fp_rows, fp_src = arm_fingerprints(REPO)
        shared = [r["shared"] for r in fp_rows]
        if shared:
            fsrc = f"{len(shared)} x {fp_src}"
            flat = []
            for sh in shared:
                row = {k: v for k, v in sh.items()
                       if not isinstance(v, (list, dict))}
                row.update({f"grpo.{k}": v
                            for k, v in sh.get("grpo", {}).items()})
                flat.append(row)
            want = (("updates", "train updates", "{:d}"),
                    ("group_size", "train group size", "{:d}"),
                    ("n_prompts", "train n prompts", "{:d}"),
                    ("n_prompts_used", "train n prompts used", "{:d}"),
                    ("max_completion_length", "train max completion", "{:d}"),
                    ("lora_rank", "train lora rank", "{:d}"),
                    ("lr", "train lr", "{:g}"),
                    ("beta", "train kl beta", "{:g}"),
                    ("temperature", "train temperature", "{:g}"),
                    ("grpo.optim", "train optimizer", None),
                    ("grpo.loss_type", "train loss type", None),
                    ("grpo.epsilon", "train clip epsilon", None),
                    ("grpo.scale_rewards", "train reward scaling", None),
                    ("grpo.lr_scheduler_type", "train lr schedule", None))
            for key, name, fmt in want:
                vals = {str(r.get(key)) for r in flat if key in r}
                if len(vals) != 1:
                    print(f"  [varies] {key} takes {len(vals)} values across "
                          f"runs; macro omitted")
                    continue
                raw = next(r[key] for r in flat if key in r)
                if fmt is None:
                    N.add(name, str(raw).replace("_", r"\_"), fsrc)
                else:
                    N.add(name, (int(float(raw)) if fmt == "{:d}"
                                 else float(raw)), fsrc, fmt)
            N.add("train runs", len(shared), fsrc, "{:d}")
            # references.bib cites RDKit with a version, which was typed by
            # hand and disagreed with what every run recorded. The .bbl note
            # expands this macro instead.
            rv = {sh.get("libs", {}).get("rdkit") for sh in shared}
            if len(rv) == 1 and None not in rv:
                N.add("rdkit version", str(rv.pop()), fsrc)
            else:
                print(f"  [varies] rdkit version takes {len(rv)} values; "
                      "macro omitted")
            # Methods argues the reward has to be cheap, and the reason is how
            # often it is called. Derive that from the same fingerprints
            # instead of leaving a reader to multiply two macros together.
            u = {r["updates"] for r in flat if "updates" in r}
            g = {r["group_size"] for r in flat if "group_size" in r}
            if len(u) == 1 and len(g) == 1:
                N.add("train reward calls",
                      int(u.pop()) * int(g.pop()), fsrc, "{:,d}")
            # The appendix states how many source modules the fingerprint
            # hashes. Read it off the runs rather than counting by hand: it
            # was typed as eighteen where all 800 runs record seventeen.
            counts = {sh.get("code", {}).get("n_source_files")
                      for sh in shared}
            if len(counts) == 1 and None not in counts:
                N.add("fingerprint source files", counts.pop(), fsrc, "{:d}")
            else:
                print(f"  [varies] code.n_source_files takes {len(counts)} "
                      "values across runs; macro omitted")

        # Wall cost, so the Methods section can state it without naming where
        # it ran. device_name is emitted only if every run used one model.
        secs, devs = [], set()
        for j in arms:
            secs.append(j.get("wall_seconds") or 0.0)
            devs.add(j.get("device_name"))
        if secs:
            N.add("train gpu hours", sum(secs) / 3600.0, asrc, "{:.1f}")
            N.add("train minutes per run",
                  (sum(secs) / len(secs)) / 60.0, asrc, "{:.1f}")
        if len(devs) == 1:
            N.add("train device", devs.pop(), asrc)
        else:
            print(f"  [varies] device_name takes {len(devs)} values; "
                  "macro omitted")

        def eff_pair(A, B, col, prefix):
            """Paired across leads, the same unit the endpoint uses."""
            leads = sorted(set(per[A]) & set(per[B]))
            if len(leads) < 3:
                return
            a = [sst.mean(per[A][l][col]) for l in leads]
            b = [sst.mean(per[B][l][col]) for l in leads]
            w = stats.wilcoxon(a, b)
            N.add(f"{prefix} diff", sst.mean(a) - sst.mean(b), asrc)
            N.add(f"{prefix} p", float(w.pvalue), asrc)
            N.add(f"{prefix} ratio",
                  (sst.mean(b) / sst.mean(a)) if sst.mean(a) else None, asrc,
                  "{:.2f}")
            N.add(f"{prefix} leads favouring",
                  sum(1 for x, y in zip(a, b) if x < y), asrc, "{:d}")
            N.add(f"{prefix} n leads", len(leads), asrc, "{:d}")

        for A, B, nm in (("curriculum-linear", "loosening-linear", "cur vs loose"),
                         ("curriculum-linear", "fixed@p0.25", "cur vs tight"),
                         ("curriculum-linear", "fixed@p0.5", "cur vs matched")):
            eff_pair(A, B, "dead_group_frac", f"dead {nm}")
        print(f"  [efficiency] {len(arms)} run summaries, "
              f"{len(agg)} arms")
    else:
        print(f"  [absent] {args.arms_glob} -- efficiency macros will be "
              "placeholders")

    # --- the MM-GBSA gate, the third scorer ---------------------------------
    mgp = REPO / "results" / args.mmgbsa_gate / "summary.json"
    if mgp.exists():
        mg = json.loads(mgp.read_text())
        msrc = f"{args.mmgbsa_gate}/summary.json"
        N.add("mmgbsa gate spearman", mg.get("spearman_all"), msrc)
        N.add("mmgbsa gate p", mg.get("p_all"), msrc)
        N.add("mmgbsa gate n", mg.get("n_all"), msrc, "{:d}")
        N.add("mmgbsa gate failed", mg.get("n_failed"), msrc, "{:d}")
        N.add("mmgbsa gate partial spearman",
              mg.get("partial_spearman_controlling_size"), msrc)
        N.add("mmgbsa gate size spearman",
              mg.get("spearman_size_vs_mmgbsa"), msrc)
        N.add("mmgbsa vina agreement",
              mg.get("spearman_vina_vs_mmgbsa"), msrc)
        N.add("mmgbsa gate restrain", mg.get("restrain_kcal_per_A2"), msrc,
              "{:.0f}")
        N.add("mmgbsa solvent", mg.get("solvent"), msrc)
        N.add("mmgbsa ligand ff", mg.get("ligand_ff"), msrc)
        N.add("mmgbsa n rescore", mg.get("n_rescore"), msrc, "{:d}")
        for sp in ("eval_lead", "near_lead"):
            N.add(f"mmgbsa gate spearman {sp}", mg.get(f"spearman_{sp}"), msrc)
            N.add(f"mmgbsa gate p {sp}", mg.get(f"p_{sp}"), msrc)

        # How much pose choice mattered. This is the measurement that says the
        # first run's defect was real: if Vina's top pose were usually right,
        # these would be small.
        mcsv = REPO / "results" / args.mmgbsa_gate / "mmgbsa_gate.csv"
        if mcsv.exists():
            M = pd.read_csv(mcsv).dropna(subset=["mmgbsa_dg"])
            csrc = f"{args.mmgbsa_gate}/mmgbsa_gate.csv"
            N.add("mmgbsa wrong top pose", int((M.best_pose != 0).sum()),
                  csrc, "{:d}")
            N.add("mmgbsa n molecules", len(M), csrc, "{:d}")
            N.add("mmgbsa dg spread median", float(M.dg_spread.median()),
                  csrc, "{:.2f}")
            N.add("mmgbsa dg spread max", float(M.dg_spread.max()),
                  csrc, "{:.2f}")
            r, pv = stats.spearmanr(M.dg_top_pose, M.p_activity)
            N.add("mmgbsa gate spearman top pose only", float(r), csrc)
            N.add("mmgbsa gate p top pose only", float(pv), csrc)
    else:
        print(f"  [absent] {args.mmgbsa_gate}/summary.json")

    # The restraint contrast, and what each half of the calculation carries.
    for rid, tag in ((args.mmgbsa_gate, "restrained"),
                     (args.mmgbsa_unrestrained, "unrestrained")):
        q = REPO / "results" / rid / "summary.json"
        if not q.exists():
            print(f"  [absent] {rid}/summary.json")
            continue
        j2 = json.loads(q.read_text())
        q2 = f"{rid}/summary.json"
        N.add(f"mmgbsa {tag} spearman", j2.get("spearman_all"), q2)
        N.add(f"mmgbsa {tag} p", j2.get("p_all"), q2)
        N.add(f"mmgbsa {tag} gas spearman", j2.get("spearman_de_gas"), q2)
        N.add(f"mmgbsa {tag} gas p", j2.get("p_de_gas"), q2)
        N.add(f"mmgbsa {tag} solv spearman", j2.get("spearman_dg_solv"), q2)
        N.add(f"mmgbsa {tag} solv p", j2.get("p_dg_solv"), q2)
        N.add(f"mmgbsa {tag} size spearman",
              j2.get("spearman_size_vs_mmgbsa"), q2)
        N.add(f"mmgbsa {tag} rmsd", j2.get("receptor_rmsd_median"), q2,
              "{:.2f}")

    # Reproducibility: two runs at identical settings on identical poses.
    rep = REPO / "results" / args.mmgbsa_replicate / "mmgbsa_gate.csv"
    cur = REPO / "results" / args.mmgbsa_gate / "mmgbsa_gate.csv"
    if rep.exists() and cur.exists():
        A = pd.read_csv(rep)[["molecule_chembl_id", "mmgbsa_dg", "vina_top",
                              "best_pose"]]
        B = pd.read_csv(cur)[["molecule_chembl_id", "mmgbsa_dg", "vina_top",
                              "best_pose"]]
        J = A.merge(B, on="molecule_chembl_id",
                    suffixes=("_a", "_b")).dropna()
        rsrc2 = f"{args.mmgbsa_replicate} vs {args.mmgbsa_gate}"
        dd = (J.mmgbsa_dg_a - J.mmgbsa_dg_b).abs()
        N.add("mmgbsa repro n", len(J), rsrc2, "{:d}")
        N.add("mmgbsa repro dg median", float(dd.median()), rsrc2, "{:.2f}")
        N.add("mmgbsa repro dg max", float(dd.max()), rsrc2, "{:.2f}")
        thresh = 1.0
        N.add("mmgbsa repro dg thresh", thresh, rsrc2, "{:g}")
        N.add("mmgbsa repro dg over thresh",
              int(dd.gt(thresh).sum()), rsrc2, "{:d}")
        N.add("mmgbsa repro vina identical",
              int((J.vina_top_a - J.vina_top_b).abs().lt(1e-6).sum()), rsrc2,
              "{:d}")
        N.add("mmgbsa repro same best pose",
              int((J.best_pose_a == J.best_pose_b).sum()), rsrc2, "{:d}")

    sp_path = REPO / "results" / args.mmgbsa_singlepose / "summary.json"
    if sp_path.exists():
        sp = json.loads(sp_path.read_text())
        ssrc = f"{args.mmgbsa_singlepose}/summary.json"
        N.add("mmgbsa singlepose spearman", sp.get("spearman_all"), ssrc)
        N.add("mmgbsa singlepose p", sp.get("p_all"), ssrc)
    else:
        print(f"  [absent] {args.mmgbsa_singlepose}/summary.json -- "
              "the superseded single-pose comparison will be a placeholder")

    # Any macro the report asks for that could not be produced gets a visible
    # placeholder, so the document COMPILES with gaps instead of dying on an
    # undefined control sequence. An in-progress report is the normal state
    # here -- the arm results do not exist yet -- and a build that fails
    # outright on the first missing artifact is useless for checking the page
    # count, which is a hard limit only a real compile settles.
    N.add_placeholders_for(args.consumers)
    N.write(args.out, force=args.force)
    print("\nIn main.tex add \\input{numbers.tex} and cite e.g. "
          r"\SurrogateTestEnsembleRMSE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
