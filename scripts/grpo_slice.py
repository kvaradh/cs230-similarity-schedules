#!/usr/bin/env python
"""Phase 1: the GRPO vertical slice. One lead, a small group, one number out.

    python scripts/grpo_slice.py --lead CHEMBL84347 --updates 30 --group-size 8

This is the project's gate, not a training pipeline. The project asks for a
vertical slice before any width, and docs/04 lists three unknowns it exists to
answer:

1. Does TRL's GRPOTrainer drive safe-gpt? Resolved -- pass the model object and
   a post-processor-stripped tokenizer. See src/policy/grpo.py.
2. Is the reward fast enough? Reported here as seconds per update.
3. Does generation stay inside the core? Reported here as core retention,
   which is NOT the same as validity: a decoration can decode to a valid but
   disconnected molecule that no longer contains the scaffold.

The reward is the real reward. A stand-in reward tests the trainer and nothing
else -- the earlier length-based probe trained happily while every completion
decoded to None, because a length reward does not care whether the output is a
molecule.

Reads: configs/{reward,data,cores}.yaml, the processed activity table, and
results/<surrogate-run>/members/. Writes, into results/<run_id>/:
reward_calls.csv (one row per reward call, which is where the seconds-per-call
figure comes from), trainer_log.csv (TRL's own log history), summary.json (the
three answers above), args.json, and copies of reward.yaml and cores.yaml.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from datasets import Dataset  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402

from src.policy.grpo import load_policy  # noqa: E402
from src.policy.schedules import floor_for_pass_fraction  # noqa: E402
from src.reward import compose  # noqa: E402
from src.surrogate import dmpnn  # noqa: E402

RDLogger.DisableLog("rdApp.*")


def core_query(core_smiles: str):
    m = Chem.MolFromSmiles(core_smiles)
    p = Chem.AdjustQueryParameters.NoAdjustments()
    p.makeDummiesQueries = True
    return Chem.AdjustQueryProperties(m, p)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lead", default="CHEMBL84347")
    ap.add_argument("--updates", type=int, default=30)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--n-prompts", type=int, default=64,
                    help="randomized SAFE encodings of the core; free augmentation")
    ap.add_argument("--max-completion-length", type=int, default=72)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--beta", type=float, default=0.04, help="KL to the frozen policy")
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--cores", type=Path, default=REPO / "configs/cores.yaml")
    ap.add_argument("--reward-config", type=Path, default=REPO / "configs/reward.yaml")
    ap.add_argument("--data-config", type=Path, default=REPO / "configs/data.yaml")
    ap.add_argument("--surrogate-run", default="surrogate_notautomer",
                    help="results/<run>/members/ holding the frozen ensemble. "
                         "Must be the surrogate the committed runs used: an "
                         "earlier generation is a different reward model, so "
                         "a slice run against one measures a reward the arms "
                         "never saw. results/README.md says which may be "
                         "quoted.")
    ap.add_argument("--accelerator", default="cpu")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    run_id = args.run_id or f"grpo_slice_{args.lead}"
    out_dir = REPO / "results" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    for c in (args.reward_config, args.cores):
        (out_dir / c.name).write_text(c.read_text())
    (out_dir / "args.json").write_text(json.dumps(vars(args), indent=2, default=str))

    dcfg = yaml.safe_load(args.data_config.read_text())
    target, endpoint = dcfg["target"]["chembl_id"], dcfg["primary_endpoint"]
    D = pd.read_csv(REPO / f"data/processed/{target}_{endpoint}.csv").set_index(
        "molecule_chembl_id")
    cores = yaml.safe_load(args.cores.read_text())["leads"]
    if args.lead not in cores:
        raise SystemExit(f"{args.lead} is not in {args.cores}")

    lead_smi = D.loc[args.lead, "smiles"]
    core_smi = cores[args.lead]["core_smiles"]
    q = core_query(core_smi)

    rcfg_raw = yaml.safe_load(args.reward_config.read_text())
    rcfg = compose.RewardConfig.from_yaml(rcfg_raw)
    pass_target = float(rcfg_raw.get("floor_pass_fraction", 0.25))
    mapping = cores[args.lead].get("floor_by_pass_fraction") or {}
    # floor_for_pass_fraction, NOT mapping.get(..., similarity_floor).
    # The dict get only works while the target is exactly a tabulated point.
    # At any other value every lead silently falls back to the SHARED
    # similarity_floor (0.45) -- the one shared number the per-lead
    # quantile design exists to avoid -- and still prints a plausible
    # floor. Measured 2026-11-28: identical to the old path at p=0.25
    # (max diff 0.00e+00), but p=0.20/0.30/0.40 collapse 10/10 leads.
    # The helper interpolates, clamps, and raises on an empty mapping.
    floor = floor_for_pass_fraction(mapping, pass_target)
    cfg = compose.RewardConfig(**{**rcfg.__dict__, "similarity_floor": floor})

    print(f"lead {args.lead}  floor={floor:.4f} (at {pass_target:.0%} pass)")
    print(f"core {core_smi}")

    members = dmpnn.load_ensemble(REPO / "results" / args.surrogate_run / "members")
    print(f"frozen surrogate: {len(members)} members from {args.surrogate_run}")

    policy = load_policy()
    prompts = [policy.core_prompt(core_smi, args.seed * 10_000 + i)
               for i in range(args.n_prompts)]
    uniq = len(set(prompts))
    print(f"prompts: {len(prompts)} ({uniq} distinct randomized encodings)")

    # Per-update diagnostics. The point of the slice is these, not the loss.
    log: list[dict] = []
    state = {"calls": 0, "t_reward": 0.0}

    def reward_fn(completions, prompts=None, **kwargs):
        t0 = time.perf_counter()
        smis = [policy.to_smiles(p, c) for p, c in zip(prompts, completions)]
        valid = [s is not None for s in smis]
        mols = [Chem.MolFromSmiles(s) if s else None for s in smis]
        in_core = [m is not None and m.HasSubstructMatch(q) for m in mols]

        rewards = np.zeros(len(smis), dtype=float)
        keep = [i for i, ok in enumerate(in_core) if ok]
        passes = np.zeros(len(smis), dtype=bool)
        if keep:
            sc = compose.score([smis[i] for i in keep], lead_smi, members, cfg,
                               args.accelerator)
            for j, i in enumerate(keep):
                rewards[i] = float(sc["reward"][j])
                passes[i] = bool(sc["passes_gate"][j])
        dt = time.perf_counter() - t0
        state["calls"] += 1
        state["t_reward"] += dt
        log.append({
            "call": state["calls"], "n": len(smis),
            "valid_frac": float(np.mean(valid)),
            "core_frac": float(np.mean(in_core)),
            "gate_pass_frac": float(np.mean(passes)),
            "reward_mean": float(rewards.mean()),
            "reward_max": float(rewards.max()),
            "reward_nonzero_frac": float((rewards > 0).mean()),
            "reward_seconds": round(dt, 3),
        })
        return rewards.tolist()

    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer

    ds = Dataset.from_dict({"prompt": prompts})
    gcfg = GRPOConfig(
        output_dir=str(out_dir / "trainer"),
        per_device_train_batch_size=args.group_size,
        num_generations=args.group_size,
        max_completion_length=args.max_completion_length,
        learning_rate=args.lr, beta=args.beta,
        max_steps=args.updates, logging_steps=1, save_strategy="no",
        report_to=[], use_vllm=False, use_cpu=(args.accelerator == "cpu"),
        seed=args.seed, temperature=1.0,
    )
    trainer = GRPOTrainer(
        model=policy.model, reward_funcs=[reward_fn], args=gcfg,
        train_dataset=ds, processing_class=policy.tokenizer,
        peft_config=LoraConfig(r=args.lora_rank, lora_alpha=2 * args.lora_rank,
                               lora_dropout=0.0, target_modules=["c_attn"],
                               task_type="CAUSAL_LM"),
    )
    trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    print(f"trainable params: {trainable/1e6:.3f}M")

    t0 = time.perf_counter()
    trainer.train()
    wall = time.perf_counter() - t0

    hist = pd.DataFrame(trainer.state.log_history)
    dl = pd.DataFrame(log)
    dl.to_csv(out_dir / "reward_calls.csv", index=False)
    hist.to_csv(out_dir / "trainer_log.csv", index=False)

    # frac_reward_zero_std IS the dead-group rate: a group whose rewards have
    # zero spread gives every member zero advantage, so the update carries no
    # gradient. docs/01 predicts (1-p)^G for pass probability p.
    dead = hist.get("frac_reward_zero_std")
    first, last = dl.head(max(1, len(dl) // 4)), dl.tail(max(1, len(dl) // 4))
    summary = {
        "run_id": run_id, "lead": args.lead, "floor": floor,
        "updates": args.updates, "group_size": args.group_size,
        "surrogate_run": args.surrogate_run,
        "wall_seconds": round(wall, 1),
        "seconds_per_update": round(wall / max(args.updates, 1), 2),
        "reward_seconds_total": round(state["t_reward"], 1),
        "reward_frac_of_wall": round(state["t_reward"] / wall, 3) if wall else None,
        "valid_frac_mean": round(float(dl.valid_frac.mean()), 4),
        "core_frac_mean": round(float(dl.core_frac.mean()), 4),
        "gate_pass_frac_mean": round(float(dl.gate_pass_frac.mean()), 4),
        "dead_group_frac_mean": (round(float(dead.mean()), 4)
                                 if dead is not None else None),
        "dead_group_predicted": round(
            float((1 - dl.gate_pass_frac.mean()) ** args.group_size), 4),
        "reward_mean_first_quarter": round(float(first.reward_mean.mean()), 4),
        "reward_mean_last_quarter": round(float(last.reward_mean.mean()), 4),
        "core_frac_first_quarter": round(float(first.core_frac.mean()), 4),
        "core_frac_last_quarter": round(float(last.core_frac.mean()), 4),
    }
    summary["reward_delta"] = round(
        summary["reward_mean_last_quarter"] - summary["reward_mean_first_quarter"], 4)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print("\n--- vertical slice ---")
    for k, v in summary.items():
        print(f"  {k:28s} {v}")
    print(f"\nwrote {out_dir.relative_to(REPO)}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
