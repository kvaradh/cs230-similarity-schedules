# Cluster submission scripts

These ran the experiment on a Slurm cluster. They are included because the report's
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

Every script here produced a committed artifact, or the inputs to one.

| Step | Script | Produces |
|---|---|---|
| 1 | `run_arms.sbatch` | 800 training runs: 8 configs x 10 seeds x 10 leads |
| 2 | `sample_candidates.sbatch` | trained adapters -> candidate molecules (CPU) |
| 3 | `python scripts/verify_arms.py`, then `python scripts/bestofn_candidates.py` | the 100/100 control check, and the best-of-N candidates the scorers need |
| 4 | `score_boltz.sbatch`, `score_vina.sbatch` | first oracle pass (GPU ~23 s/complex; CPU ~47 s/molecule) |
| 5 | `topup_and_endpoint.sh`, which submits `topup_boltz.sbatch` and `topup_vina.sbatch` | second oracle pass, on the corrected molecule key |
| 6 | `finish_endpoint.sbatch` | `results/endpoint_primary`, the pre-registered primary |
| 7 | `contrasts.sbatch`, `endpoint_checkpoints.sbatch`, `trajectory.sbatch` | the three mechanism contrasts and the per-checkpoint endpoints |
| 8 | `run_graphga.sbatch` | 100 Graph-GA runs, the non-RL baseline (CPU) |
| 9 | `graphga_and_endpoint.sh`, which submits `score_ga_boltz.sbatch` and `score_ga_vina.sbatch` | third oracle pass, Graph-GA's molecules only |
| 10 | `finish_baseline_endpoint.sbatch` | `results/endpoint_with_baseline` |

**Why three oracle passes.** The first scored the policy's raw output rather than the
standardized molecule the reward acts on, which is a different species for 8.6% of
rows. The second pass rescored only what that affected. The third exists because
Graph-GA's candidates did not exist when the second was submitted. `docs/04`, "The oracle
was scoring the wrong species", has the full account.

**Why steps 5 and 9 overlap steps 6 and 10.** The two `.sh` drivers polled the queue from
a login node and were killed there after submitting their arrays. The `.sbatch` files
are their last steps, run as jobs instead. The drivers stay because the snapshot and
target-list steps exist only in them.

The four MM-GBSA gate runs have no script here; their exact commands are in the
docstring of `scripts/mmgbsa_gate.py`.

## Cost, so nothing here looks cheaper than it was

Training is 800 runs at 10.4 min each — **139.1 GPU-hours**, about 16 hours of wall time
under the 8-GPU concurrency this ran at. Boltz-2 scoring is another **41–58 GPU-hours**.
Vina scoring is a 200-task CPU sweep at ~47 s/molecule. This is not an afternoon on a
laptop, and `docs/04-endgame-plan.md` records why: generation is 99.9% of training wall
time, so at the measured CPU rate a single run takes ~44 hours instead of ten minutes.
