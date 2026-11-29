"""Graph-GA on a lead, under the project's own reward and similarity gate.

A thin, auditable wrapper around mol_ga 0.2.1, which implements the graph
crossover and seven-operator mutation set of Jensen (2019) -- the algorithm
GuacaMol's Graph-GA baseline uses. The operators are deliberately NOT
reimplemented here: a hand-rolled GA that underperforms is indistinguishable
from evidence that GRPO wins, which is the one conclusion this baseline exists
to make falsifiable.

What this module is responsible for, and mol_ga is not:

1. **The fitness function is the project's reward**, not a benchmark oracle --
   the same `src.reward.compose.score` the arms trained against, gated at the
   same shared evaluation floor. A baseline optimizing a different objective
   would answer nothing.
2. **The starting population is the lead and mutants of it.** mol_ga's default
   is a sample from a molecule library, which here would start almost entirely
   below the Tanimoto floor and score exactly 0, leaving selection nothing to
   act on. This is lead optimization: the search starts at the lead.
3. **The budget is bounded before the run, not measured after it.** Generations
   are derived from the evaluation budget so the run cannot overspend.
"""

from __future__ import annotations

import math
import random
import sys
import time
from dataclasses import dataclass, field

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


@dataclass
class GAConfig:
    max_evaluations: int = 20000
    population_size: int = 100
    offspring_size: int = 200
    frac_graph_ga_mutate: float = 0.1
    attempts_per_slot: int = 40
    require_gate_pass: bool = True
    init_pool_cap: int = 300
    max_generations_cap: int = 2000
    min_new_per_chunk: int = 50
    max_seconds: int = 23400

    @classmethod
    def from_yaml(cls, cfg: dict) -> "GAConfig":
        init = cfg.get("init", {}) or {}
        return cls(
            max_evaluations=int(cfg["budget"]["max_evaluations"]),
            population_size=int(cfg["population_size"]),
            offspring_size=int(cfg["offspring_size"]),
            frac_graph_ga_mutate=float(cfg.get("frac_graph_ga_mutate", 0.1)),
            attempts_per_slot=int(init.get("attempts_per_slot", 40)),
            require_gate_pass=bool(init.get("require_gate_pass", True)),
            init_pool_cap=int(init.get("pool_cap", 300)),
            max_generations_cap=int(cfg.get("max_generations_cap", 2000)),
            min_new_per_chunk=int(cfg.get("min_new_per_chunk", 50)),
            max_seconds=int(cfg.get("max_seconds", 23400)),
        )

    def generations_for(self, already_used: int) -> int:
        """Generations affordable after the initial population is paid for.

        Derived rather than configured, and derived from the MEASURED cost of
        seeding rather than from `population_size`: the seed pool is scored to
        find out which mutants clear the floor, and that pool is larger than
        the population it yields (measured on CHEMBL84347: a 300-molecule pool
        gave 18 gate-passing mutants). Charging only `population_size` would
        have let the run overspend GRPO's budget by ~2x while reporting a
        number inside it.
        """
        left = self.max_evaluations - already_used
        return max(int(left // self.offspring_size), 1)


@dataclass
class GARun:
    population: list[tuple[float, str]]
    unique_evaluations: int
    generations: list[dict]
    init_size: int
    init_gate_pass: int
    budget: int
    seed_cost: int = 0
    planned_generations: int = 0
    chunks: int = 0
    proposals: int = 0
    stopped_on: str = "unknown"
    seconds: float = 0.0
    notes: list[str] = field(default_factory=list)


def _canon(smi: str) -> str | None:
    m = Chem.MolFromSmiles(smi)
    return Chem.MolToSmiles(m) if m is not None else None


def seed_population(lead_smiles: str, rewards_of, cfg: GAConfig,
                    rng: random.Random) -> tuple[list[str], int]:
    """The lead plus mutants of the lead, preferring gate-passing mutants.

    Returns (population, how many of them clear the gate). Mutants come from
    mol_ga's own mutation operator so one operator set is used throughout, and
    the lead itself is always included: it is the reference the endpoint
    measures rank change against, and a population that has lost it has
    wandered off the problem.
    """
    from mol_ga.graph_ga.mutate import mutate as ga_mutate

    lead = _canon(lead_smiles) or lead_smiles
    pool: dict[str, None] = {lead: None}
    budget = cfg.population_size * cfg.attempts_per_slot
    for _ in range(budget):
        if len(pool) >= cfg.init_pool_cap:
            break
        parent = rng.choice(list(pool))
        m = Chem.MolFromSmiles(parent)
        if m is None:
            continue
        try:
            child = ga_mutate(m, rng)
        except Exception:
            continue
        if child is None:
            continue
        cs = _canon(Chem.MolToSmiles(child))
        if cs:
            pool[cs] = None

    cands = list(pool)
    r = np.asarray(rewards_of(cands), dtype=float)
    passing = [s for s, v in zip(cands, r) if v > 0.0]

    if cfg.require_gate_pass and len(passing) >= 2:
        chosen = passing[: cfg.population_size]
        if lead not in chosen:
            chosen = [lead] + chosen[: cfg.population_size - 1]
        return chosen, len(passing)

    # Not enough mutants clear the floor. Keep the best-scoring ones anyway and
    # say so: a run that starts from an all-zero population is reported, not
    # silently treated as a result.
    order = np.argsort(-r)
    chosen = [cands[i] for i in order[: cfg.population_size]]
    if lead not in chosen:
        chosen = [lead] + chosen[: cfg.population_size - 1]
    return chosen, len(passing)


def run(lead_smiles: str, reward_fn, cfg: GAConfig, seed: int) -> GARun:
    """Optimize `reward_fn` from `lead_smiles`. reward_fn: list[str] -> list[float]."""
    from functools import partial

    from mol_ga import default_ga
    from mol_ga.graph_ga.gen_candidates import graph_ga_blended_generation

    rng = random.Random(seed)
    notes: list[str] = []

    # One cache across seeding AND the GA, so the budget covers every
    # surrogate call the baseline makes. mol_ga keeps its own cache, but it
    # never sees the seeding calls, and those are real evaluations: GRPO's
    # 20,000 counts everything it scored, so this must too.
    seen: dict[str, float] = {}

    def counted(smis):
        smis = list(smis)
        new = [s for s in smis if s not in seen]
        if new:
            seen.update(zip(new, reward_fn(new)))
        return [seen[s] for s in smis]

    pop, n_pass = seed_population(lead_smiles, counted, cfg, rng)
    seed_cost = len(seen)
    if n_pass < 2:
        notes.append(
            f"only {n_pass} of the initial mutants clear the floor; selection "
            "starts with little signal")

    # SPEND THE BUDGET, rather than run a generation count derived from it.
    #
    # Measured on CHEMBL84347 seed 0: 98 generations at 200 offspring each --
    # the count the budget affords if every offspring were novel -- consumed
    # only 7,022 distinct evaluations of 20,000, because the population
    # converges and offspring repeat into the cache. Stopping there would have
    # handed GRPO 20,000 reward calls and the baseline 7,022, then called it an
    # equal-budget comparison. A baseline that is weak because it was stopped
    # early is the one thing this control must not be.
    #
    # Continuation rather than one long run: mol_ga has no budget callback, so
    # each chunk restarts it from the population the last chunk reached,
    # sharing one cache so nothing is rescored. The loop ends when the budget
    # is spent, when a chunk discovers no new molecule at all (genuine
    # convergence, reported), or at the generation cap.
    # A WALL-CLOCK CEILING, not a tuning knob. The loop above stops on the
    # evaluation budget, convergence or the generation cap -- none of which is
    # bounded in TIME, and the array that runs this has an 8 h walltime. A run
    # killed by Slurm writes no summary.json and no candidates, so 100 runs
    # could each burn 8 h of CPU and leave nothing to report. The ceiling is
    # set below the walltime, the chunk length is trimmed so a chunk cannot
    # overrun it, and if it fires it is recorded in `stopped_on` and in the
    # notes -- a time-limited baseline is reported as one, never passed off as
    # a converged one.
    t0 = time.monotonic()
    population = list(pop)
    gen_info: list[dict] = []
    total_gens = 0
    chunk = 0
    stopped_on = "budget"
    while True:
        used_before = len(seen)
        if used_before >= cfg.max_evaluations:
            stopped_on = "budget"
            break
        elapsed = time.monotonic() - t0
        if elapsed >= cfg.max_seconds:
            notes.append(
                f"stopped on the {cfg.max_seconds} s wall-clock ceiling after "
                f"{total_gens} generations with {len(seen)} of "
                f"{cfg.max_evaluations} evaluations used. This run is time "
                "limited, not converged.")
            stopped_on = "time"
            break
        gens = min(cfg.generations_for(used_before),
                   cfg.max_generations_cap - total_gens)
        # Trim the chunk to what the remaining time affords, measured from this
        # run's own generations rather than assumed, so the ceiling cannot be
        # overshot by a whole chunk.
        if total_gens > 0:
            s_per_gen = elapsed / total_gens
            affordable = int((cfg.max_seconds - elapsed) / max(s_per_gen, 1e-9))
            gens = max(min(gens, affordable), 1)
        if gens <= 0:
            stopped_on = "cap"
            break
        print(f"[graph-ga] chunk {chunk}: {gens} generations, "
              f"{len(seen)}/{cfg.max_evaluations} unique evaluations, "
              f"{elapsed / 60:.1f} min elapsed", flush=True)
        res = default_ga(
            starting_population_smiles=population,
            scoring_function=counted,
            max_generations=gens,
            offspring_size=cfg.offspring_size,
            population_size=cfg.population_size,
            # frac_graph_ga_mutate belongs to the offspring generator, not to
            # the GA loop, so it is bound here rather than passed through.
            offspring_gen_func=partial(
                graph_ga_blended_generation,
                frac_graph_ga_mutate=cfg.frac_graph_ga_mutate),
            rng=rng,
        )
        population = [smi for _, smi in res.population]
        for g in res.gen_info:
            gen_info.append({**g, "chunk": chunk,
                             "unique_evals_at_chunk_end": None})
        if gen_info:
            gen_info[-1]["unique_evals_at_chunk_end"] = len(seen)
        total_gens += len(res.gen_info)
        chunk += 1
        gained = len(seen) - used_before
        if gained < cfg.min_new_per_chunk:
            stop = (f"converged: a chunk of {len(res.gen_info)} generations "
                    f"found only {gained} molecules the cache had not already "
                    f"scored, at {len(seen)} of {cfg.max_evaluations} "
                    "evaluations. The remaining budget cannot be spent by "
                    "this population, and is demonstrated so rather than "
                    "assumed.")
            notes.append(stop)
            stopped_on = "converged"
            break
        if total_gens >= cfg.max_generations_cap:
            notes.append(
                f"stopped at the {cfg.max_generations_cap}-generation cap with "
                f"{len(seen)} of {cfg.max_evaluations} evaluations used")
            stopped_on = "cap"
            break

    used = len(seen)
    # The dual accounting, both reported, because the two conventions in this
    # literature disagree and the comparison should survive either.
    #
    #   PROPOSALS  -- every molecule handed to the reward, duplicates
    #     included. GRPO's budget is 20,000 of these (1,250 updates x group
    #     size 16), since it pays for each sampled completion whether or not it
    #     has generated that molecule before.
    #   UNIQUE     -- distinct molecules scored. Under mode collapse GRPO's
    #     unique count is far below its 20,000 proposals, so matching on unique
    #     is the more generous convention for the baseline.
    #
    # The loop above targets UNIQUE, so Graph-GA is offered at least as many
    # evaluations as GRPO under either reading.
    proposals = len(pop) + cfg.init_pool_cap + total_gens * cfg.offspring_size
    if used > cfg.max_evaluations:
        # Should not happen given generations_for(), but an assertion that only
        # ever fires on a library change is worth its two lines.
        notes.append(f"BUDGET EXCEEDED: {used} > {cfg.max_evaluations}")
    return GARun(population=list(res.population), unique_evaluations=used,
                 generations=gen_info, init_size=len(pop),
                 init_gate_pass=n_pass, budget=cfg.max_evaluations,
                 seed_cost=seed_cost, planned_generations=total_gens,
                 chunks=chunk, proposals=proposals, stopped_on=stopped_on,
                 seconds=round(time.monotonic() - t0, 1), notes=notes)
