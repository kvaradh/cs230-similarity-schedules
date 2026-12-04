# Cluster submission scripts

These ran the experiment on a Slurm cluster. They are included because the paper's
numbers came out of them and a reader should be able to see exactly what was submitted —
not because they will run unmodified anywhere else.

Nothing identifying the cluster is recorded here. That is deliberate and it is the only
reason any of these files are vague: every site-specific value is externalised into
`slurm/env.sh`, which is gitignored. Copy [`env.sh.example`](env.sh.example) to
`env.sh` and edit it.

## What you have to change for your own cluster

Four things, and they are all in one place or clearly marked:

| What | Where |
|---|---|
| Module collection, conda env, `HF_HOME`, any proxy | `slurm/env.sh` (from `env.sh.example`) |
| Scratch path — `/scratch/user/$USER/...` | the `cd` line near the top of each script |
| GPU type — `--gres=gpu:nvidia_l40s:1` | `run_arms.sbatch`, and the scoring scripts |
| Walltime and array width — `--time`, `--array` | the `#SBATCH` block of each script |

**The GPU type is not tuning, and should not be relaxed casually.** The partition this
ran on mixed three card types. Untyped, Slurm would spread the 800 tasks across all of
them, so `fixed` for a given (lead, seed) could train on one card while its `curriculum`
twin trained on another — different kernels, different reduction orders, and a divergence
that is not the floor schedule. That is the one thing the experiment requires to be
identical between those two arms. `scripts/verify_arms.py` checks the GPU model as part
of each run's fingerprint and will tell you if a cell is not a controlled comparison.

## The order things ran in

```
run_arms.sbatch           # 800 training runs: 8 configs x 10 seeds x 10 leads
run_graphga.sbatch        # 100 Graph-GA runs, the non-RL baseline (CPU)
sample_candidates.sbatch  # trained adapters -> scored candidate molecules
score_vina.sbatch         # offline oracle 1 (CPU, ~47 s/molecule)
score_boltz.sbatch        # offline oracle 2 (GPU, ~23 s/complex)
finish_endpoint.sbatch    # the pre-registered endpoints
contrasts.sbatch          # the mechanism contrasts
```

`topup_*.sbatch` re-score molecules a previous shard missed; `heal_oracles.sh` and
`finish_pipeline.sh` are unattended drivers that chain the above and were written to
survive a dropped laptop connection. `preflight_probe.sh` is a read-only survey of
what a cluster's documentation does not publish — walltimes, real GRES strings, actual
per-user caps — and is the script to run first on a new site.

## Cost, so nothing here looks cheaper than it was

Training is 800 runs at 10.4 min each — **139.1 GPU-hours**, about 16 hours of wall time
under the 8-GPU concurrency this ran at. Boltz-2 scoring is another **41–58 GPU-hours**.
Vina scoring is a 200-task CPU sweep at ~47 s/molecule. This is not an afternoon on a
laptop, and `docs/04-endgame-plan.md` records why: generation is 99.9% of training wall
time, so at the measured CPU rate a single run takes ~44 hours instead of ten minutes.
