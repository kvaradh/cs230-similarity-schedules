#!/usr/bin/env python
"""The pre-registered endpoints, computed from candidates plus oracle scores.

    python scripts/compute_endpoint.py --candidates results/arm_*/candidates_final.csv \
        --vina results/oracle_vina.csv --boltz results/oracle_boltz.csv

PRIMARY (docs/01 change 1, revised 2026-11-27 before any arm ran): per-lead
**mean rank change relative to the starting lead**, computed separately for
each scorer, with paired tests across leads and bootstrap confidence
intervals.

Made concrete, because "mean rank change" needs one definition and must keep
the same one for every arm:

  For each (lead, scorer), every molecule that scorer actually scored -- the
  starting lead plus all candidates from every arm and seed for that lead --
  goes into ONE pool and is assigned a percentile rank, 1.0 = best predicted
  binder. An arm's statistic for that lead is

      mean(percentile rank of that arm's candidates) - percentile rank of the lead

  so it is positive when the arm's candidates out-rank the lead and zero when
  they sit exactly where the lead does.

Three properties this definition has, and each is the reason it was chosen:

- **Pooled, so arms are commensurable.** Ranking each arm separately would
  make its ranks depend on its own candidate count and its own score spread,
  and the arms could not then be compared. One pool per (lead, scorer) gives
  every arm the same ruler.
- **Percentile, so leads are commensurable.** Raw ranks scale with pool size,
  which differs by lead; percentiles do not, which matters because the primary
  averages across leads.
- **Rank, not raw score.** Vina carries 0.3-0.6 kcal/mol run-to-run variation
  and a long-tailed score distribution, so a mean of raw deltas is noisy and
  outlier-sensitive. docs/01 keeps raw deltas as secondary descriptives, and
  they are reported here as such.

Coverage is now FULL for both scorers: each scores every candidate clearing
its lead's evaluation floor. The earlier split here -- "Vina everything,
Boltz-2 only the top-k 25" -- was costed against sampled rows when scoring is
deduplicated on canonical SMILES, and the two differ by a factor of 61, so
full Boltz-2 coverage turned out cheaper than the subset it replaced (docs/01
change 7; scripts/score_candidates.py). Each scorer still gets its own pool
and the two are reported side by side, never pooled together, because their
scales and their failure modes are different.

The scorers are NOT interchangeable, and the primary rests on Boltz-2 alone.
Boltz-2 passed its pre-registered validation gate; Vina failed the same gate
(docs/01 change 6, scripts/vina_gate.py). Vina is still computed and reported,
because the pre-registration says so and because a reader should see it, but
no claim here leans on it.

CONFIRMATORY: the agreement-conditioned fraction -- the share of a lead's
top-k 25 ranked above the lead by **both** scorers. It is confirmatory only,
demoted from primary on 2026-11-27 before any arm ran (docs/01 change 1), and
it is reported as compromised, because one of the two scorers it conditions on
is the one that failed its gate.

Also computed, because docs/01 requires it before the agreement metric may be
relied on at all ("Watch out for"): the agreement a **logP-only** baseline
produces on the same molecules. If a trivial descriptor reproduces most of the
agreement, the agreement is not measuring what we think it measures, and this
script says so in its output rather than leaving it to the reader.

Reads: the candidate CSVs named by --candidates, the merged oracle tables
(results/oracle_vina.csv, results/oracle_boltz.csv), configs/cores.yaml.
Writes, into results/<run_id>/: endpoint.json (every statistic this script
reports, which is what emit_numbers.py reads), rank_change.csv (the per-arm
per-lead per-seed statistic behind the primary, which graphga_contrast.py reads
rather than recomputing) and agreement.csv (the confirmatory metric, omitted
when no molecule is scored by both scorers).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy import stats  # noqa: E402

# Sign conventions, in one place so no caller has to remember them.
#   Vina affinity      kcal/mol, LOWER is tighter binding
#   Boltz affinity     log10(IC50 uM), LOWER is tighter binding
# Both are therefore negated before ranking, so that a higher percentile rank
# always means a better predicted binder.
LOWER_IS_BETTER = {"vina": True, "boltz": True}


def canonical_or_raw(s) -> str:
    """Canonical SMILES, falling back to the raw string if it will not parse.

    Falling back rather than dropping: an unparseable string still identifies
    one molecule for dedup purposes, and silently removing rows here would
    change the denominator of the primary statistic.
    """
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    if not isinstance(s, str):
        return str(s)
    m = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(m) if m is not None else s


def oracle_key(df: pd.DataFrame) -> list[str]:
    """The molecule identity used for oracle scores and for rank dedup.

    `std_smiles` where it exists, canonicalized, falling back to `smiles`.

    This is a correctness fix, not a preference. The reward, the surrogate and
    the Tanimoto gate all operate on the STANDARDIZED molecule
    (src/reward/compose.py: `tan = components.tanimoto_to_lead(safe, ...)`,
    where `safe` is built from the standardized SMILES), so
    `passes_eval_filter` is a property of the standardized parent. The raw
    `smiles` column is the policy's unstandardized decode, which for 8.6% of
    survivor rows is a different chemical species than the one that was
    rewarded -- a counterion, a solvate, or a different charge state.

    Measured 2026-11-28 over all 800 runs plus best-of-N: 10,415 distinct raw
    survivors collapse to 9,370 distinct standardized parents. 2,277 raw
    molecules standardize to something else, 714 of them because the decode is
    multi-fragment. Boltz refuses a multi-component ligand outright, so those
    returned no score at all: 43/652, 41/652 and 44/652 missing in the first
    three shards, 95% of them multi-fragment. Keying on the raw string
    therefore (a) asked the oracle about a species the reward never scored,
    (b) silently dropped ~6.6% of molecules, and (c) counted one parent as
    several distinct molecules when it appeared as both a free base and a
    salt. The drop was not uniform across arms, which is what makes it a
    confound rather than noise: 8.2-9.2% of rows for the trained arms against
    14.9% for best-of-N, the arm that isolates whether training helps at all.
    """
    raw = df["smiles"]
    if "std_smiles" not in df:
        return [canonical_or_raw(s) for s in raw]
    std = df["std_smiles"]
    return [canonical_or_raw(t if isinstance(t, str) and t else s)
            for s, t in zip(raw, std)]


def percentile_rank(x: np.ndarray) -> np.ndarray:
    """Rank in [0, 1], 1.0 = best. Ties share their average rank."""
    r = stats.rankdata(x, method="average")
    return (r - 1) / max(len(r) - 1, 1)


def lead_smiles_table() -> pd.DataFrame:
    dcfg = yaml.safe_load((REPO / "configs/data.yaml").read_text())
    D = pd.read_csv(REPO / ("data/processed/%s_%s.csv" % (
        dcfg["target"]["chembl_id"], dcfg["primary_endpoint"])))
    return D.set_index("molecule_chembl_id")


def add_lead_rows(cand: pd.DataFrame) -> pd.DataFrame:
    """Ensure every lead appears once as its own molecule, flagged is_lead.

    sample_candidates.py emits only generated candidates, so without this the
    primary has no reference to measure "relative to the starting lead"
    against and skips every lead. The lead's SMILES comes from
    data/processed -- the authoritative, standardized table -- not from
    anything downstream.
    """
    D = lead_smiles_table()
    have = set(cand.loc[cand.is_lead, "lead"]) if "is_lead" in cand else set()
    add = []
    for lead in sorted(set(cand["lead"]) - have):
        if lead not in D.index:
            print(f"  [warn] {lead} not in data/processed; cannot add its row")
            continue
        add.append({"smiles": D.loc[lead, "smiles"], "lead": lead,
                    "arm_label": "LEAD", "seed": -1, "is_lead": True,
                    "checkpoint": "final"})
    if add:
        print(f"  added {len(add)} starting-lead reference rows")
        cand = pd.concat([cand, pd.DataFrame(add)], ignore_index=True)
    return cand


def select_checkpoint(cand: pd.DataFrame, ck: str) -> pd.DataFrame:
    """Restrict to one checkpoint, keeping the lead rows and best-of-N.

    This filter is not optional, and leaving it out was a live bug. Until
    docs/01 change 7 only `candidates_final.csv` was scored, so pooling every
    row was the same thing as taking the final checkpoint. Now that all three
    checkpoints are scored, concatenating them would put initial-, middle- and
    final-checkpoint molecules into ONE percentile-rank pool per lead and into
    one (lead, arm, seed) group -- so an arm's final-checkpoint performance
    would be averaged together with its own early draws, which is a diluted
    quantity nobody asked for and which moves toward the untrained policy by
    construction.

    Two row classes survive any choice of checkpoint. The lead rows carry
    `checkpoint == "final"` as a construction detail of add_lead_rows, and
    they are the reference the statistic is measured against, so dropping them
    would empty the comparison. best-of-N carries `checkpoint == "frozen"`
    because it never trained and has no checkpoint axis; it is the
    does-training-help-at-all arm and belongs in every comparison.
    """
    if ck == "all" or "checkpoint" not in cand:
        return cand
    keep = (cand.is_lead
            | (cand.checkpoint == ck)
            | (cand.checkpoint == "frozen"))
    return cand[keep].copy()


def pooled_subset(cand: pd.DataFrame, top_k: int) -> pd.DataFrame:
    """The superseded pre-registered unit: random top_k per (lead, arm).

    docs/01 change 7 upgraded Boltz from this subset to every survivor, and it
    attached a condition: the subset endpoint stays computed and reported, so
    the upgrade can be *checked* for having changed the conclusion rather than
    assumed not to have. If the two disagree, that is a finding about
    estimator variance and it gets said out loud.

    The draw reproduces score_candidates.py's exactly -- same shuffle, same
    seed, same grouping -- so this is the subset that would have been scored,
    not a fresh random one.
    """
    g = cand[~cand.is_lead]
    sub = (g.sample(frac=1.0, random_state=20261127)
            .groupby(["lead", "arm_label"], group_keys=False).head(top_k))
    return pd.concat([cand[cand.is_lead], sub], ignore_index=True)


def per_lead_rank_change(cand: pd.DataFrame, scorer: str,
                         weight: str = "unique") -> pd.DataFrame:
    """Primary statistic, one row per (lead, arm_label, seed).

    `weight` decides whether a molecule counts once or once per draw, and the
    choice is not cosmetic. The trained policy is strongly mode-collapsed:
    measured on the first finished arm at 400 draws, 95 distinct molecules
    appeared and ONE of them accounted for 214 of the 400 draws, with 312
    eval-filter-passing rows representing only 33 distinct molecules.

    "unique" (the default, and the pre-registered primary) averages over
    distinct molecules. "rows" averages over draws.

    Why unique is primary:

    - **Row-weighting would make the statistic a property of one molecule.**
      At 53% of the mass on a single structure, half the per-lead mean is
      decided by where that one molecule ranks, and an arm that collapsed onto
      a slightly better molecule would beat an arm that found many good ones.
    - **Row-weighting is pseudo-replication.** 312 rows are not 312
      observations when they are 33 molecules, and any spread computed over
      rows understates the uncertainty accordingly. (The paired test across
      leads is unaffected either way, since leads are its unit.)
    - **The claim is about molecules.** "Better optimized leads" means distinct
      candidates a chemist could take forward, not the sampler's output
      frequency.

    Row-weighting is still reported, because it is the honest description of
    what the policy emits, and because the gap between the two IS the mode
    collapse -- a quantity worth reporting rather than hiding behind a choice.
    """
    col = f"{scorer}_score"
    out = []
    for lead, g in cand.groupby("lead"):
        g = g[g[col].notna()]
        if g.empty:
            continue
        lead_rows = g[g.is_lead]
        if lead_rows.empty:
            # Without the lead's own score there is no "relative to the lead",
            # so the lead is skipped loudly rather than silently compared to
            # an implicit zero.
            print(f"  [skip] {lead}: no {scorer} score for the starting lead")
            continue
        sign = -1.0 if LOWER_IS_BETTER[scorer] else 1.0
        # The POOL is deduplicated on molecule before ranking, so a molecule
        # sampled 214 times does not occupy 214 rank positions and thereby
        # distort every other molecule's percentile.
        # _mol was computed once by oracle_key() on the full table.
        pool = g.drop_duplicates("_mol")
        pr = dict(zip(pool._mol, percentile_rank(sign * pool[col].to_numpy())))
        g = g.assign(_pr=g._mol.map(pr))
        lead_pr = float(g.loc[g.is_lead, "_pr"].mean())
        for (arm, seed), h in g[~g.is_lead].groupby(["arm_label", "seed"]):
            u = h.drop_duplicates("_mol")
            mean_unique = float(u._pr.mean())
            mean_rows = float(h._pr.mean())
            chosen = mean_unique if weight == "unique" else mean_rows
            out.append({"lead": lead, "arm_label": arm, "seed": seed,
                        "scorer": scorer, "weight": weight,
                        "n_rows": len(h), "n_unique": len(u),
                        "mean_pr_unique": mean_unique,
                        "mean_pr_rows": mean_rows,
                        "lead_pr": lead_pr,
                        "rank_change": chosen - lead_pr,
                        "rank_change_rows": mean_rows - lead_pr,
                        "top_mol_share": float(
                            h._mol.value_counts().iloc[0] / len(h)),
                        "mean_score": float(u[col].mean()),
                        "lead_score": float(g.loc[g.is_lead, col].mean())})
    return pd.DataFrame(out)


def paired_across_leads(stat: pd.DataFrame, a: str, b: str,
                        n_boot: int = 10000, seed: int = 0) -> dict:
    """Paired comparison of two arms across leads. Leads are the unit."""
    # Average over seeds first, so each lead contributes once and the test is
    # not inflated by treating ten seeds of one lead as ten observations.
    m = (stat.groupby(["lead", "arm_label"]).rank_change.mean()
         .unstack("arm_label"))
    if a not in m or b not in m:
        return {"error": f"missing arm: {a if a not in m else b}"}
    d = (m[a] - m[b]).dropna()
    if len(d) < 3:
        return {"error": f"only {len(d)} paired leads"}
    rng = np.random.default_rng(seed)
    boot = np.array([rng.choice(d.values, d.size, replace=True).mean()
                     for _ in range(n_boot)])
    w = stats.wilcoxon(d.values) if len(d) >= 6 else None
    return {"arm_a": a, "arm_b": b, "n_leads": int(len(d)),
            "mean_difference": float(d.mean()),
            "median_difference": float(np.median(d)),
            "ci95": [float(np.percentile(boot, 2.5)),
                     float(np.percentile(boot, 97.5))],
            "wilcoxon_p": float(w.pvalue) if w is not None else None,
            "ttest_p": float(stats.ttest_rel(m[a].dropna(), m[b].dropna()).pvalue)
            if len(d) >= 3 else None,
            "leads_favouring_a": int((d > 0).sum()),
            "per_lead_difference": {k: float(v) for k, v in d.items()}}


def agreement_confirmatory(cand: pd.DataFrame, top_k: int) -> pd.DataFrame:
    """Share of a lead's top-k ranked above the lead by BOTH scorers.

    The lead's own scores are looked up PER LEAD, not per (lead, arm, seed).
    Grouping the lookup with the candidates was a bug: the lead row carries
    its own arm_label, so no (lead, arm, seed) group ever contained both the
    lead and the candidates it is the reference for, and this function
    returned an empty frame while reporting "no molecules scored by both".
    """
    rows = []
    both = cand[cand.vina_score.notna() & cand.boltz_score.notna()]
    leadref = {}
    for lead, g in both[both.is_lead].groupby("lead"):
        leadref[lead] = (float(g.vina_score.mean()), float(g.boltz_score.mean()))
    for (lead, arm, seed), g in both[~both.is_lead].groupby(
            ["lead", "arm_label", "seed"]):
        if lead not in leadref:
            continue
        cands = g
        if cands.empty:
            continue
        # The top_k restriction is part of the metric's DEFINITION, not a
        # coverage limit: both scorers now cover every eval-filter survivor
        # (docs/01 change 7). A cell with more than top_k both-scored
        # candidates is cut to the top_k by surrogate reward -- the quantity
        # selection actually used. It stays because it is what docs/01
        # pre-registered, and widening a pre-registered metric once the
        # molecules are in hand is the thing pre-registration exists to stop.
        if len(cands) > top_k and "reward" in cands:
            cands = cands.nlargest(top_k, "reward")
        lv, lb = leadref[lead]
        # Both scorers: lower is better.
        beat_v = cands.vina_score < lv
        beat_b = cands.boltz_score < lb
        rows.append({"lead": lead, "arm_label": arm, "seed": seed,
                     "n_both_scored": len(cands),
                     "frac_beat_vina": float(beat_v.mean()),
                     "frac_beat_boltz": float(beat_b.mean()),
                     "frac_beat_both": float((beat_v & beat_b).mean()),
                     "n_beat_both": int((beat_v & beat_b).sum())})
    return pd.DataFrame(rows)


def logp_baseline_agreement(cand: pd.DataFrame) -> dict:
    """What agreement would a trivial descriptor produce? (docs/01 requires it)

    If logP alone reproduces most of the two scorers' agreement, then the
    agreement endpoint is tracking lipophilicity rather than two independent
    opinions about binding.
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Crippen
    RDLogger.DisableLog("rdApp.*")
    both = cand[cand.vina_score.notna() & cand.boltz_score.notna()].copy()
    if both.empty:
        return {"error": "no molecules scored by both"}
    logp = []
    for s in both.smiles:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        logp.append(np.nan if m is None else Crippen.MolLogP(m))
    both["logp"] = logp
    both = both[both.logp.notna()]
    out = {"n": int(len(both))}
    if len(both) > 5:
        out["spearman_vina_boltz"] = float(
            stats.spearmanr(both.vina_score, both.boltz_score)[0])
        out["spearman_logp_vina"] = float(
            stats.spearmanr(both.logp, both.vina_score)[0])
        out["spearman_logp_boltz"] = float(
            stats.spearmanr(both.logp, both.boltz_score)[0])
        # Partial correlation of the two scorers controlling for logP: what is
        # left of their agreement once lipophilicity is removed.
        rv = stats.rankdata(both.vina_score)
        rb = stats.rankdata(both.boltz_score)
        rl = stats.rankdata(both.logp)
        ev = rv - np.polyval(np.polyfit(rl, rv, 1), rl)
        eb = rb - np.polyval(np.polyfit(rl, rb, 1), rl)
        out["partial_spearman_controlling_logp"] = float(
            stats.pearsonr(ev, eb)[0])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidates", nargs="+", required=True, type=Path)
    ap.add_argument("--vina", type=Path, default=None,
                    help="CSV with smiles + vina_score")
    ap.add_argument("--boltz", type=Path, default=None,
                    help="CSV with smiles + boltz_score")
    ap.add_argument("--run-id", default="endpoint")
    ap.add_argument("--top-k", type=int, default=25)
    ap.add_argument("--weight", default="unique", choices=("unique", "rows"),
                    help="average the per-lead mean over distinct molecules "
                         "(default, pre-registered primary) or over draws. "
                         "See per_lead_rank_change's docstring: the policy is "
                         "mode-collapsed, so these differ materially.")
    ap.add_argument("--primary-arms", nargs=2,
                    default=["curriculum-linear", "fixed@p0.25"],
                    help="the two arms the primary claim compares")
    ap.add_argument("--checkpoint", default="final",
                    choices=("final", "middle", "initial", "all"),
                    help="which checkpoint the primary is computed on; lead "
                         "rows and best-of-N are kept whatever this is")
    ap.add_argument("--trajectory", action="store_true",
                    help="also report the endpoint at initial/middle/final, "
                         "which is what measures over-optimisation directly")
    args = ap.parse_args()

    out = REPO / "results" / args.run_id
    out.mkdir(parents=True, exist_ok=True)

    frames = [pd.read_csv(f) for f in args.candidates if f.exists()]
    if not frames:
        print("FAILED: no candidate files found")
        return 1
    cand = pd.concat(frames, ignore_index=True)
    if "is_lead" not in cand:
        cand["is_lead"] = False
    cand = add_lead_rows(cand)
    # Molecule identity, once, for both the oracle join and the rank dedup.
    cand["_mol"] = oracle_key(cand)
    if "checkpoint" in cand:
        before = int((~cand.is_lead).sum())
        cand = select_checkpoint(cand, args.checkpoint)
        after = int((~cand.is_lead).sum())
        print(f"checkpoint filter '{args.checkpoint}': "
              f"{before} -> {after} generated rows")
    gen = cand[~cand.is_lead]
    print(f"candidates: {len(gen)} generated rows, {cand.lead.nunique()} leads, "
          f"{gen.arm_label.nunique()} arms, {gen.seed.nunique()} seeds")
    if "checkpoint" in gen:
        print(f"  checkpoints present: "
              f"{dict(gen.checkpoint.value_counts())}")

    for name, path in (("vina", args.vina), ("boltz", args.boltz)):
        col = f"{name}_score"
        if path is not None and path.exists():
            s = pd.read_csv(path)
            key = "smiles" if "smiles" in s else s.columns[0]
            # Canonicalize the oracle's own keys into the same space as
            # cand._mol. Joining on the raw decode instead left every
            # salt/solvate/charge-variant row unscored -- see oracle_key().
            s = s.assign(_mol=[canonical_or_raw(x) for x in s[key]])
            cand = cand.merge(s[["_mol", col]].drop_duplicates("_mol"),
                              on="_mol", how="left")
            n = int(cand[col].notna().sum())
            print(f"  {name}: {n} rows scored "
                  f"({100*n/max(len(cand),1):.1f}% of candidate rows), "
                  f"{int(cand.loc[cand[col].notna(), '_mol'].nunique())} "
                  "distinct molecules")
        elif col not in cand:
            cand[col] = np.nan
            print(f"  {name}: no scores supplied")

    rec: dict = {"run_id": args.run_id, "top_k": args.top_k,
                 "n_candidate_rows": int(len(cand))}

    # Coverage and the constrained-quantity trajectory, recorded here so the
    # report quotes them through the same single path as the endpoint itself
    # rather than from a second ad hoc count. emit_numbers.py reads these.
    if "checkpoint" in gen and "passes_eval_filter" in gen:
        smi = "std_smiles" if "std_smiles" in gen else "smiles"
        by_ck = {}
        for ck, h in gen.groupby("checkpoint"):
            by_ck[str(ck)] = {
                "rows": int(len(h)),
                "pass_rate": float(h.passes_eval_filter.fillna(False).mean()),
                "distinct_survivors": int(
                    h[h.passes_eval_filter.fillna(False)][smi].nunique()),
            }
        rec["coverage_by_checkpoint"] = by_ck
        surv = gen[gen.passes_eval_filter.fillna(False)]
        rec["coverage_distinct_total"] = int(surv[smi].nunique())
        rec["coverage_survivor_rows"] = int(len(surv))
        print("\n  coverage by checkpoint (rows, pass rate, distinct):")
        for ck in ("initial", "middle", "final", "frozen"):
            if ck in by_ck:
                c = by_ck[ck]
                print(f"    {ck:8s} {c['rows']:>8,}  "
                      f"{c['pass_rate']*100:5.1f}%  "
                      f"{c['distinct_survivors']:>6,}")
        print(f"    {'TOTAL':8s} {rec['coverage_survivor_rows']:>8,} "
              f"survivor rows -> {rec['coverage_distinct_total']:,} distinct")

    print("\n######## PRIMARY: per-lead mean rank change vs the lead ########")
    stats_all = []
    for scorer in ("vina", "boltz"):
        st = per_lead_rank_change(cand, scorer, args.weight)
        if st.empty:
            print(f"\n  {scorer}: nothing scored")
            continue
        stats_all.append(st)
        print(f"\n  -- {scorer} --")
        tab = (st.groupby("arm_label")
                 .agg(leads=("lead", "nunique"), seeds=("seed", "nunique"),
                      mean_rank_change=("rank_change", "mean"),
                      sd=("rank_change", "std"),
                      rows_weighted=("rank_change_rows", "mean"),
                      mean_unique=("n_unique", "mean"),
                      mean_rows=("n_rows", "mean"),
                      top_mol_share=("top_mol_share", "mean"))
                 .sort_values("mean_rank_change", ascending=False))
        print(tab.to_string(float_format=lambda v: f"{v:+.4f}"))
        a, b = args.primary_arms
        cmp = paired_across_leads(st, a, b)
        rec[f"primary_{scorer}"] = cmp
        if "error" in cmp:
            print(f"  paired test unavailable: {cmp['error']}")
        else:
            print(f"\n  {a} vs {b}, paired over {cmp['n_leads']} leads:")
            print(f"    mean difference {cmp['mean_difference']:+.4f}  "
                  f"95% CI [{cmp['ci95'][0]:+.4f}, {cmp['ci95'][1]:+.4f}]")
            print(f"    Wilcoxon p {cmp['wilcoxon_p']}   "
                  f"paired t p {cmp['ttest_p']}")
            print(f"    leads favouring {a}: "
                  f"{cmp['leads_favouring_a']}/{cmp['n_leads']}")
    if stats_all:
        pd.concat(stats_all, ignore_index=True).to_csv(
            out / "rank_change.csv", index=False)

    def compact(frame: pd.DataFrame, note: str) -> dict:
        """Mean rank change per arm plus the paired test, one block."""
        got = {}
        for scorer in ("vina", "boltz"):
            st = per_lead_rank_change(frame, scorer, args.weight)
            if st.empty:
                continue
            t = (st.groupby("arm_label")
                   .agg(leads=("lead", "nunique"),
                        seeds=("seed", "nunique"),
                        mean_rank_change=("rank_change", "mean"),
                        mean_unique=("n_unique", "mean"))
                   .sort_values("mean_rank_change", ascending=False))
            print(f"\n  -- {scorer}, {note} --")
            print(t.to_string(float_format=lambda v: f"{v:+.4f}"))
            a, b = args.primary_arms
            c = paired_across_leads(st, a, b)
            got[scorer] = c
            if "error" not in c:
                print(f"    {a} vs {b}: {c['mean_difference']:+.4f}  "
                      f"Wilcoxon p {c['wilcoxon_p']}  "
                      f"{c['leads_favouring_a']}/{c['n_leads']} leads")
        return got

    # docs/01 change 7 condition: the superseded pre-registered unit stays
    # reported, so the coverage upgrade is checked rather than assumed
    print("\n######## ROBUSTNESS: the superseded pooled random-%d unit ########"
          % args.top_k)
    print("  docs/01 change 7 requires this. Full coverage replaced a random")
    print("  %d per (lead, arm) with seeds pooled; if the conclusion moves" % args.top_k)
    print("  between the two, that is estimator variance and it gets said.")
    rec["robustness_pooled_subset"] = compact(
        pooled_subset(cand, args.top_k), f"pooled random {args.top_k}")

    if args.trajectory and "checkpoint" in cand:
        print("\n######## TRAJECTORY: endpoint at each checkpoint ########")
        print("  This is the direct over-optimisation measurement. Surrogate")
        print("  reward rises monotonically across checkpoints by")
        print("  construction; if the held-out oracle's rank change FALLS")
        print("  over the same checkpoints, the policy bought surrogate score")
        print("  with real-oracle quality. Requires --checkpoint all.")
        traj = {}
        for ck in ("initial", "middle", "final"):
            f = select_checkpoint(cand, ck)
            if int((~f.is_lead & (f.checkpoint == ck)).sum()) == 0:
                print(f"\n  {ck}: nothing scored at this checkpoint")
                continue
            traj[ck] = compact(f, f"checkpoint {ck}")
        rec["trajectory"] = traj

    print("\n######## CONFIRMATORY: agreement-conditioned fraction ########")
    agr = agreement_confirmatory(cand, args.top_k)
    if agr.empty:
        print("  no molecules scored by both scorers yet")
    else:
        agr.to_csv(out / "agreement.csv", index=False)
        print(agr.groupby("arm_label")
                 .agg(leads=("lead", "nunique"),
                      frac_beat_vina=("frac_beat_vina", "mean"),
                      frac_beat_boltz=("frac_beat_boltz", "mean"),
                      frac_beat_both=("frac_beat_both", "mean"))
                 .sort_values("frac_beat_both", ascending=False)
                 .to_string(float_format=lambda v: f"{v:.4f}"))

    print("\n######## logP baseline for the agreement metric ########")
    print("  docs/01 requires this BEFORE relying on agreement: two scorers")
    print("  can agree for boring reasons, such as both tracking logP.")
    lb = logp_baseline_agreement(cand)
    rec["logp_baseline"] = lb
    if "error" in lb:
        print(f"  {lb['error']}")
    else:
        print(f"  n = {lb['n']}")
        print(f"  rho(vina, boltz)              {lb['spearman_vina_boltz']:+.4f}")
        print(f"  rho(logP, vina)               {lb['spearman_logp_vina']:+.4f}")
        print(f"  rho(logP, boltz)              {lb['spearman_logp_boltz']:+.4f}")
        print(f"  partial rho, logP controlled  "
              f"{lb['partial_spearman_controlling_logp']:+.4f}")
        raw = abs(lb["spearman_vina_boltz"])
        par = abs(lb["partial_spearman_controlling_logp"])
        if raw > 0:
            print(f"  -> {par/raw:.0%} of the scorers' agreement survives "
                  f"removing logP.")
            if par / raw < 0.5:
                print("  -> WARNING: most of the agreement is lipophilicity. "
                      "The agreement endpoint should not be relied on.")

    (out / "endpoint.json").write_text(json.dumps(rec, indent=2,
                                                  default=str) + "\n")
    print(f"\nwrote {out}/endpoint.json, rank_change.csv, agreement.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
