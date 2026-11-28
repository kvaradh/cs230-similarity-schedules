#!/usr/bin/env python
"""Turn a trained adapter into a scored candidate set for the oracle.

    python scripts/sample_candidates.py --run results/arm_fixed@p0.25_s0_CHEMBL84347
    python scripts/sample_candidates.py --run results/arm_* --checkpoint final

This is the step docs/04 lists as missing: "`run_arm.py` saves
`adapter_initial/middle/final`; turning those into scored candidate sets for the
oracle is a separate thin script and does not exist yet."

What it does, per (run, checkpoint):
  1. loads the FROZEN base policy through src.policy.grpo.load_policy and
     attaches the adapter -- never by rebuilding the model another way
  2. samples completions from the SAME screened prompts the run trained on
  3. keeps molecules that parse AND retain the committed core
  4. scores every survivor with the real reward, at the run's own floor
  5. applies the EVALUATION filter -- the shared quantile from the run's
     summary.json, identical across arms within a lead -- and marks, rather
     than drops, the candidates that fail it
  6. writes results/<run_id>/candidates_<checkpoint>.csv

Design decisions that matter for the endpoint:

**Sampling is seeded from the run's own seed**, so a (lead, seed) cell draws the
same prompt sequence for every arm. The arms differ in their adapters, not in
what they were asked.

**Nothing is ranked here.** The file carries every gate-passing candidate with
its components, and selection happens downstream. That is deliberate: top-k by
surrogate reward is selection by the very quantity the policy over-optimised,
so which candidates reach the oracle is part of the endpoint and belongs where
it can be stated, not buried in a sampling script.

**The oracle subset should be drawn at RANDOM from the eval-filter survivors,
not taken as top-k.** With the primary now a per-lead MEAN (docs/01 change 1,
revised 2026-11-27), top-k is a biased estimator -- it conditions on the
surrogate's own opinion and so favours whichever arm exploited the surrogate
hardest. A random sample of the same size is unbiased for a mean at identical
cost. This script therefore emits a reproducible `oracle_sample` column rather
than leaving that choice to whoever runs the docking.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402

RDLogger.DisableLog("rdApp.*")

from src.policy.grpo import core_query, load_policy  # noqa: E402
from src.reward import compose  # noqa: E402
from src.surrogate import dmpnn  # noqa: E402

CHECKPOINTS = ("initial", "middle", "final")


def load_adapter(policy, adapter_dir: Path):
    """Attach a LoRA adapter to the frozen base policy.

    The base must come from load_policy(): it strips the tokenizer's
    post-processor, without which generation yields 0/16 decodable molecules
    and every reward is silently zero (CLAUDE.md).
    """
    from peft import PeftModel
    model = PeftModel.from_pretrained(policy.model, str(adapter_dir))
    model.eval()
    return model


def sample_from_adapter(policy, model, prompts: list[str], n: int,
                        max_new_tokens: int, temperature: float, seed: int,
                        batch: int = 32) -> list[tuple[str, str]]:
    """Return (prompt, completion) pairs. Batched for throughput."""
    import torch
    out: list[tuple[str, str]] = []
    device = next(model.parameters()).device
    rng = np.random.default_rng(seed)
    i = 0
    while len(out) < n:
        p = prompts[int(rng.integers(len(prompts)))]
        k = min(batch, n - len(out))
        enc = policy.tokenizer(p, return_tensors="pt").to(device)
        torch.manual_seed(seed * 100_003 + i)
        i += 1
        with torch.no_grad():
            gen = model.generate(
                **enc, do_sample=True, temperature=temperature,
                max_new_tokens=max_new_tokens, num_return_sequences=k,
                pad_token_id=policy.tokenizer.pad_token_id,
                eos_token_id=policy.tokenizer.eos_token_id)
        plen = enc["input_ids"].shape[1]
        for row in gen:
            out.append((p, policy.tokenizer.decode(row[plen:],
                                                   skip_special_tokens=True)))
    return out[:n]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", nargs="+", type=Path, required=True,
                    help="results/<run_id> directories from run_arm.py")
    ap.add_argument("--checkpoint", default="final", choices=CHECKPOINTS + ("all",))
    ap.add_argument("--n", type=int, default=400,
                    help="raw completions to draw per checkpoint")
    ap.add_argument("--oracle-n", type=int, default=25,
                    help="size of the random oracle subset drawn from the "
                         "eval-filter survivors; 25 matches docs/01 top-k 25 "
                         "in COUNT, but is drawn at random rather than by "
                         "surrogate reward -- see the module docstring")
    ap.add_argument("--max-new-tokens", type=int, default=72)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--accelerator", default="cpu")
    ap.add_argument("--surrogate-run", default=None,
                    help="default: whatever the run itself recorded")
    args = ap.parse_args()

    cores = yaml.safe_load((REPO / "configs/cores.yaml").read_text())["leads"]
    pdoc = yaml.safe_load((REPO / "configs/prompts.yaml").read_text()) or {}
    plead = pdoc.get("leads", pdoc)
    dcfg = yaml.safe_load((REPO / "configs/data.yaml").read_text())
    D = pd.read_csv(REPO / ("data/processed/%s_%s.csv" % (
        dcfg["target"]["chembl_id"], dcfg["primary_endpoint"]))
    ).set_index("molecule_chembl_id")

    policy = load_policy()
    members_cache: dict[str, list] = {}
    wanted = CHECKPOINTS if args.checkpoint == "all" else (args.checkpoint,)

    for run_dir in args.run:
        sfile = run_dir / "summary.json"
        if not sfile.exists():
            print(f"[skip] {run_dir.name}: no summary.json (run unfinished?)")
            continue
        s = json.loads(sfile.read_text())
        lead, seed = s["lead"], int(s["seed"])
        eval_floor = float(s["evaluation_filter_floor"])
        # surrogate_run lives in fingerprint.json's shared block, not in
        # summary.json.
        fp = json.loads((run_dir / "fingerprint.json").read_text())
        sur = args.surrogate_run or fp["shared"]["surrogate_run"]
        if sur not in members_cache:
            members_cache[sur] = dmpnn.load_ensemble(REPO / "results" / sur / "members")
        members = members_cache[sur]

        core_smi = cores[lead]["core_smiles"]
        q = core_query(core_smi)
        lead_smi = D.loc[lead, "smiles"]
        prompts = (plead.get(lead) or {}).get("prompts") or []
        if not prompts:
            print(f"[skip] {run_dir.name}: no screened prompts for {lead}")
            continue

        # The reward uses the run's own TRAINING floor for its gate, but the
        # evaluation filter is the shared quantile. Both are recorded.
        rcfg_raw = yaml.safe_load((run_dir / "reward.yaml").read_text())
        rcfg = compose.RewardConfig.from_yaml(rcfg_raw)

        for ck in wanted:
            adir = run_dir / f"adapter_{ck}"
            if not adir.exists():
                print(f"[skip] {run_dir.name}/{ck}: no adapter")
                continue
            t0 = time.time()
            # PeftModel.from_pretrained WRAPS the module it is given. Reusing
            # one base across checkpoints would stack adapters silently -- the
            # second checkpoint would be scored with both adapters active. So
            # attach, sample, then unload back to the bare base and assert the
            # wrapper is gone before the next checkpoint.
            model = load_adapter(policy, adir)
            try:
                pairs = sample_from_adapter(
                    policy, model, prompts, args.n, args.max_new_tokens,
                    args.temperature, seed)
            finally:
                base = model.unload()
                assert not hasattr(base, "peft_config"), (
                    "adapter still attached after unload; a later checkpoint "
                    "would be sampled with stacked adapters")
                policy.model = base

            rows = []
            for p, c in pairs:
                smi = policy.to_smiles(p, c)
                if not smi:
                    continue
                m = Chem.MolFromSmiles(smi)
                # valid is NOT core-retaining: a decoration can decode to a
                # disconnected molecule RDKit parses fine (CLAUDE.md).
                if m is None or not m.HasSubstructMatch(q):
                    continue
                rows.append(smi)

            if not rows:
                print(f"[warn] {run_dir.name}/{ck}: no core-retaining molecules "
                      f"from {args.n} draws")
                continue

            # Score at the EVALUATION floor, not the arm's own trajectory end.
            #
            # Using floor_last would mean each arm's reward column was gated at
            # a different threshold -- the loosening arm at its loosest point,
            # the curriculum arm at its tightest -- so "reward" would not be
            # comparable across arms, which is the one thing this experiment
            # requires. The training floor did its job during training; at
            # evaluation every arm is judged on the shared quantile
            # (docs/01 change 4, role 2). `passes_eval_filter` below is then
            # redundant with the gate, and kept because it is explicit.
            lead_cfg = compose.RewardConfig(
                **{**rcfg.__dict__, "similarity_floor": eval_floor})
            sc = compose.score(rows, lead_smi, members, lead_cfg, args.accelerator)
            df = pd.DataFrame({"smiles": rows, **{k: v for k, v in sc.items()}})
            df.insert(0, "run_id", s["run_id"])
            df.insert(1, "arm_label", s.get("arm_label", s["arm"]))
            df.insert(2, "checkpoint", ck)
            df.insert(3, "lead", lead)
            df.insert(4, "seed", seed)

            # The evaluation filter: the SHARED quantile, not the arm's floor.
            df["passes_eval_filter"] = df["tanimoto"] >= eval_floor
            df["eval_filter_floor"] = eval_floor

            # Reproducible RANDOM oracle subset among eval-filter survivors.
            df["oracle_sample"] = False
            elig = df.index[df.passes_eval_filter & df.valid & ~df.structural_alert]
            if len(elig):
                # NOT hash(ck): Python randomises str hashing per process
                # unless PYTHONHASHSEED is set, which would make this
                # "reproducible" sample differ between invocations. A fixed
                # table is reproducible by construction.
                ck_offset = {"initial": 0, "middle": 1, "final": 2}[ck]
                rng = np.random.default_rng(seed * 7919 + ck_offset * 104729)
                pick = rng.choice(elig, size=min(args.oracle_n, len(elig)),
                                  replace=False)
                df.loc[pick, "oracle_sample"] = True

            dest = run_dir / f"candidates_{ck}.csv"
            df.to_csv(dest, index=False)
            print(f"[ok] {s.get('arm_label', s['arm']):<20} {lead} s{seed} {ck:<7} "
                  f"drew {args.n} -> {len(df)} core-retaining, "
                  f"{int(df.passes_eval_filter.sum())} pass eval filter, "
                  f"{int(df.oracle_sample.sum())} sampled for the oracle "
                  f"({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
