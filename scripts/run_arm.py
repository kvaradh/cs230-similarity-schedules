#!/usr/bin/env python
"""Run one arm, for one lead, at one seed. The unit of a Slurm array task.

    python scripts/run_arm.py --arm curriculum --lead CHEMBL84347 --seed 0

The three arms differ in exactly one thing: how the similarity floor moves
(src/policy/schedules.py). docs/04 says that identicality must be asserted in
code rather than trusted to configuration discipline, because the difference
between `fixed` and `curriculum` IS the claim. So every run writes a
`fingerprint`: a hash over everything that must match across arms, with `arm`
and `shape` deliberately excluded. `scripts/verify_arms.py` then refuses a set
of runs whose fingerprints disagree within a (lead, seed) cell.

The floor's two roles are kept apart (docs/01 change 4). The schedule sets the
TRAINING constraint, which is the independent variable. The EVALUATION filter
written to the summary is always the final floor, identical across arms within a
lead regardless of the path taken.
"""
from __future__ import annotations

import argparse
import hashlib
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
from src.policy.schedules import ARMS, SHAPES, floor_at  # noqa: E402
from src.reward import compose  # noqa: E402
from src.surrogate import dmpnn  # noqa: E402

RDLogger.DisableLog("rdApp.*")


def core_query(core_smiles: str):
    m = Chem.MolFromSmiles(core_smiles)
    p = Chem.AdjustQueryParameters.NoAdjustments()
    p.makeDummiesQueries = True
    return Chem.AdjustQueryProperties(m, p)


def fingerprint(args, core_smiles: str, mapping: dict, reward_text: str,
                prompts: list[str]) -> dict:
    """Everything that must be identical across arms, and its hash.

    `arm` and `shape` are excluded on purpose: they are the independent
    variable. Anything else appearing here and differing between two runs
    invalidates their comparison.
    """
    shared = {
        "lead": args.lead,
        "seed": args.seed,
        "core_smiles": core_smiles,
        "floor_by_pass_fraction": {k: float(v) for k, v in sorted(mapping.items())},
        "p_start": args.p_start,
        "p_end": args.p_end,
        "updates": args.updates,
        "group_size": args.group_size,
        "n_prompts": args.n_prompts,
        "max_completion_length": args.max_completion_length,
        "lr": args.lr,
        "beta": args.beta,
        "temperature": args.temperature,
        "lora_rank": args.lora_rank,
        "surrogate_run": args.surrogate_run,
        "reward_config_sha256": hashlib.sha256(reward_text.encode()).hexdigest(),
        # The prompt set is part of the control, not an implementation detail:
        # two arms trained on different core encodings are not comparable, and
        # a screened set (scripts/screen_prompts.py) must be shared.
        "n_prompts_used": len(prompts),
        "prompts_sha256": hashlib.sha256(
            "\n".join(prompts).encode()).hexdigest(),
    }
    blob = json.dumps(shared, sort_keys=True, separators=(",", ":"))
    return {"shared": shared, "sha256": hashlib.sha256(blob.encode()).hexdigest()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--lead", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shape", default="linear", choices=SHAPES)
    ap.add_argument("--p-start", type=float, default=0.75,
                    help="loose end of the traversed interval (pass fraction)")
    ap.add_argument("--p-end", type=float, default=None,
                    help="tight end; default is reward.yaml floor_pass_fraction")
    ap.add_argument("--updates", type=int, default=1250)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--n-prompts", type=int, default=256)
    ap.add_argument("--max-completion-length", type=int, default=72)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--cores", type=Path, default=REPO / "configs/cores.yaml")
    ap.add_argument("--prompts", type=Path, default=REPO / "configs/prompts.yaml",
                    help="screened core encodings from scripts/screen_prompts.py")
    ap.add_argument("--allow-unscreened", action="store_true",
                    help="train on unscreened prompts; wastes updates, see docs/04")
    ap.add_argument("--reward-config", type=Path, default=REPO / "configs/reward.yaml")
    ap.add_argument("--data-config", type=Path, default=REPO / "configs/data.yaml")
    ap.add_argument("--surrogate-run", default="surrogate_relead84347")
    ap.add_argument("--accelerator", default="cpu")
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args()

    reward_text = args.reward_config.read_text()
    rcfg_raw = yaml.safe_load(reward_text)
    if args.p_end is None:
        args.p_end = float(rcfg_raw.get("floor_pass_fraction", 0.25))

    run_id = args.run_id or f"arm_{args.arm}_s{args.seed}_{args.lead}"
    out_dir = REPO / "results" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    for c in (args.reward_config, args.cores):
        (out_dir / c.name).write_text(c.read_text())

    dcfg = yaml.safe_load(args.data_config.read_text())
    target, endpoint = dcfg["target"]["chembl_id"], dcfg["primary_endpoint"]
    D = pd.read_csv(REPO / f"data/processed/{target}_{endpoint}.csv").set_index(
        "molecule_chembl_id")
    cores = yaml.safe_load(args.cores.read_text())["leads"]
    if args.lead not in cores:
        raise SystemExit(f"{args.lead} not in {args.cores}")

    lead_smi = D.loc[args.lead, "smiles"]
    core_smi = cores[args.lead]["core_smiles"]
    mapping = cores[args.lead].get("floor_by_pass_fraction") or {}
    q = core_query(core_smi)

    policy = load_policy()
    # Screened prompts, or a loud failure. An unscreened set costs real
    # updates: whether generation stays inside the core is a property of the
    # encoding (4/4 or 0/4, measured), and one bad encoding zeroes a whole
    # group because an update draws all G completions from a single prompt.
    # In the 30-update slice that pushed dead groups from the predicted 17% to
    # a measured 30%.
    if args.prompts.exists():
        pdoc = yaml.safe_load(args.prompts.read_text()) or {}
        entry = (pdoc.get("leads") or {}).get(args.lead) or {}
        prompts = list(entry.get("prompts") or [])
    else:
        prompts = []
    if not prompts:
        if not args.allow_unscreened:
            raise SystemExit(
                f"no screened prompts for {args.lead} in {args.prompts}.\n"
                f"Run: python scripts/screen_prompts.py\n"
                f"Or pass --allow-unscreened to train on raw encodings anyway.")
        print(f"  WARNING: unscreened prompts for {args.lead}")
        prompts = [policy.core_prompt(core_smi, args.seed * 10_000 + i)
                   for i in range(args.n_prompts)]
    else:
        print(f"  screened prompts: {len(prompts)}")

    fp = fingerprint(args, core_smi, mapping, reward_text, prompts)
    (out_dir / "fingerprint.json").write_text(json.dumps(fp, indent=2))

    rcfg = compose.RewardConfig.from_yaml(rcfg_raw)
    _, eval_floor = floor_at("fixed", 1.0, mapping, args.p_start, args.p_end)
    print(f"arm={args.arm} lead={args.lead} seed={args.seed} shape={args.shape}")
    print(f"  pass fraction {args.p_start} -> {args.p_end}")
    print(f"  evaluation filter floor (identical across arms): {eval_floor:.4f}")
    print(f"  fingerprint {fp['sha256'][:16]}")

    members = dmpnn.load_ensemble(REPO / "results" / args.surrogate_run / "members")

    # The floor moves during training, so the reward closure reads it from
    # mutable state that a callback advances. Deriving it from reward-call
    # counts instead would silently drift if TRL ever changes how many reward
    # calls a step makes.
    state = {"step": 0}
    trace: list[dict] = []
    # Append every row as it is produced. A cluster job killed at the walltime
    # otherwise loses the entire trace: trainer.train() writes nothing until it
    # returns, save_strategy is "no", and only the initial and middle adapters
    # survive via the callback. best_of_n.py learned this the same way.
    trace_path = out_dir / "trace.csv"
    if trace_path.exists():
        trace_path.unlink()

    def current_floor() -> tuple[float, float]:
        progress = state["step"] / max(args.updates - 1, 1)
        return floor_at(args.arm, progress, mapping, args.p_start, args.p_end,
                        args.shape)

    def reward_fn(completions, prompts=None, **kwargs):
        p_target, floor = current_floor()
        cfg = compose.RewardConfig(**{**rcfg.__dict__, "similarity_floor": floor})
        smis = [policy.to_smiles(pr, c) for pr, c in zip(prompts, completions)]
        mols = [Chem.MolFromSmiles(s) if s else None for s in smis]
        in_core = [m is not None and m.HasSubstructMatch(q) for m in mols]
        rewards = np.zeros(len(smis))
        passes = np.zeros(len(smis), dtype=bool)
        keep = [i for i, ok in enumerate(in_core) if ok]
        if keep:
            sc = compose.score([smis[i] for i in keep], lead_smi, members, cfg,
                               args.accelerator)
            for j, i in enumerate(keep):
                rewards[i] = float(sc["reward"][j])
                passes[i] = bool(sc["passes_gate"][j])
        row = {
            "step": state["step"], "pass_target": round(p_target, 4),
            "floor": round(floor, 4),
            "valid_frac": float(np.mean([s is not None for s in smis])),
            "core_frac": float(np.mean(in_core)),
            "gate_pass_frac": float(np.mean(passes)),
            "reward_mean": float(rewards.mean()),
            "reward_std": float(rewards.std()),
            "reward_nonzero_frac": float((rewards > 0).mean()),
            "group_dead": bool(rewards.std() == 0.0),
        }
        trace.append(row)
        pd.DataFrame([row]).to_csv(
            trace_path, mode="a", header=not trace_path.exists(), index=False)
        return rewards.tolist()

    from peft import LoraConfig
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    class StepTracker(TrainerCallback):
        """Advance the schedule, and snapshot the adapter at three points."""

        def on_step_begin(self, cfg, st, control, **kw):
            state["step"] = int(st.global_step)

        def on_step_end(self, cfg, st, control, model=None, **kw):
            marks = {0: "initial", args.updates // 2: "middle"}
            name = marks.get(int(st.global_step) - 1)
            if name and model is not None:
                model.save_pretrained(str(out_dir / f"adapter_{name}"))

    gcfg = GRPOConfig(
        output_dir=str(out_dir / "trainer"),
        per_device_train_batch_size=args.group_size,
        num_generations=args.group_size,
        max_completion_length=args.max_completion_length,
        learning_rate=args.lr, beta=args.beta, temperature=args.temperature,
        max_steps=args.updates, logging_steps=10, save_strategy="no",
        report_to=[], use_vllm=False, use_cpu=(args.accelerator == "cpu"),
        seed=args.seed,
    )
    trainer = GRPOTrainer(
        model=policy.model, reward_funcs=[reward_fn], args=gcfg,
        train_dataset=Dataset.from_dict({"prompt": prompts}),
        processing_class=policy.tokenizer,
        peft_config=LoraConfig(r=args.lora_rank, lora_alpha=2 * args.lora_rank,
                               lora_dropout=0.0, target_modules=["c_attn"],
                               task_type="CAUSAL_LM"),
        callbacks=[StepTracker()],
    )

    t0 = time.perf_counter()
    trainer.train()
    wall = time.perf_counter() - t0
    trainer.model.save_pretrained(str(out_dir / "adapter_final"))

    # trace.csv is already complete on disk from the incremental appends; this
    # frame is only for the summary statistics below.
    tr = pd.DataFrame(trace)
    pd.DataFrame(trainer.state.log_history).to_csv(out_dir / "trainer_log.csv",
                                                   index=False)
    q1, q4 = tr.head(max(1, len(tr) // 4)), tr.tail(max(1, len(tr) // 4))
    summary = {
        "run_id": run_id, "arm": args.arm, "lead": args.lead, "seed": args.seed,
        "shape": args.shape, "fingerprint_sha256": fp["sha256"],
        "evaluation_filter_floor": round(eval_floor, 4),
        "updates": args.updates, "group_size": args.group_size,
        "wall_seconds": round(wall, 1),
        "seconds_per_update": round(wall / max(args.updates, 1), 3),
        "floor_first": round(float(tr.floor.iloc[0]), 4),
        "floor_last": round(float(tr.floor.iloc[-1]), 4),
        "dead_group_frac": round(float(tr.group_dead.mean()), 4),
        "gate_pass_frac_mean": round(float(tr.gate_pass_frac.mean()), 4),
        "core_frac_mean": round(float(tr.core_frac.mean()), 4),
        "valid_frac_mean": round(float(tr.valid_frac.mean()), 4),
        "reward_mean_first_quarter": round(float(q1.reward_mean.mean()), 4),
        "reward_mean_last_quarter": round(float(q4.reward_mean.mean()), 4),
    }
    summary["reward_delta"] = round(
        summary["reward_mean_last_quarter"] - summary["reward_mean_first_quarter"], 4)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n--- arm summary ---")
    for k, v in summary.items():
        print(f"  {k:28s} {v}")
    print(f"\nwrote {out_dir.relative_to(REPO)}/")
    print("NOTE: candidate sampling for the oracle is a separate step; the three "
          "adapters are saved here.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
