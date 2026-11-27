"""Load safe-gpt in the form TRL's GRPOTrainer needs, and convert between
SAFE prompts/completions and SMILES.

`SAFEDesign.scaffold_decoration` does prompt construction, generation and
decoding in one call. Under GRPO, TRL owns generation, so the other two halves
have to be available separately. This module is those halves, plus the two
adaptations that are not obvious and silently produce garbage if missed.

**The tokenizer must not append its EOS token to the prompt.** `safe`'s own
`_generate` strips it with `input_ids[k][:, :-1]`, commented "the model output
nonsense when we keep it", and that is exactly right: measured on a committed
core, generation yields 0/16 decodable molecules with the trailing `[SEP]` and
16/16 without it. TRL tokenizes plain-text prompts at
`grpo_trainer.py: prompt_ids = self.processing_class(text=prompts)["input_ids"]`
with `add_special_tokens` left at its default, so it *would* append `[SEP]`.
Rather than patch TRL, `load_policy` removes the tokenizer's post-processor, so
the default call appends nothing and the leading `[CLS]`, which is optional
(16/16 either way), is dropped with it. Verify with `assert_prompt_clean`.

**The policy is not a stock `AutoModelForCausalLM`.** It is
`SAFEDoubleHeadsModel`, a `GPT2DoubleHeadsModel` subclass. TRL accepts it
because its `model` argument is typed `str | PreTrainedModel | PeftModel`, so
the model object is passed directly and the `AutoModelForCausalLM` path, which
would not return this subclass, is never used.
"""
from __future__ import annotations

from dataclasses import dataclass

import datamol as dm
import numpy as np
import safe as sf
import torch
from rdkit import Chem

# core_query lives in decompose.py because it is pure RDKit, while this
# module imports safe/datamol/torch. The offline evaluators (docking,
# Boltz) run in an env WITHOUT the training stack -- importing it from
# here raised ModuleNotFoundError('datamol'), which redock_control.py's
# except-branch swallowed into a note, silently dropping core RMSD from
# five seeds of the redocking control. Re-exported, not duplicated: two
# copies could drift and then the control would measure a different core
# than the experiment decorates.
from src.policy.decompose import core_query  # noqa: F401


@dataclass
class Policy:
    """safe-gpt, its HF-compatible tokenizer, and its SAFE encoder."""

    model: object
    tokenizer: object
    safe_encoder: object

    def core_prompt(self, core_smiles: str, seed: int) -> str:
        """A randomized SAFE encoding of a core, as the generation prefix.

        Replicates `SAFEDesign._completion`: encode the scaffold without
        slicing it further, randomized so repeated calls give different but
        equivalent prefixes, then append '.' to signal that what follows is a
        new fragment. The randomization is per-seed, which makes several
        prompts per core available as free augmentation for the prompt dataset.
        """
        with dm.without_rdkit_log():
            with sf.utils.attr_as(self.safe_encoder, "slicer", None):
                enc = self.safe_encoder.encoder(
                    core_smiles, canonical=False, randomize=True,
                    constraints=None, allow_empty=True, seed=seed,
                )
        if enc.count("(") == enc.count(")"):
            enc = enc.rstrip(".") + "."
        return enc

    def to_smiles(self, prompt: str, completion: str) -> str | None:
        """Reassemble prompt + completion into one SAFE string and decode it.

        Returns None when the result is not a parseable molecule. The prompt is
        required because a completion alone is not a valid SAFE string: it
        closes attachment points opened in the prefix.
        """
        smi = sf.decode(prompt + completion, as_mol=False, fix=True,
                        remove_added_hs=True, canonical=True,
                        ignore_errors=True, remove_dummies=True)
        if not smi or Chem.MolFromSmiles(smi) is None:
            return None
        return smi

    def assert_prompt_clean(self, probe: str = "c1ccccc1.") -> None:
        """Fail loudly if the tokenizer would append EOS to a prompt.

        Cheap, and the failure it guards against is silent: every completion
        decodes to None, every reward is zero, and GRPO trains on noise while
        reporting a perfectly healthy-looking loss.
        """
        ids = self.tokenizer(probe)["input_ids"]
        if ids and ids[-1] == self.tokenizer.eos_token_id:
            raise RuntimeError(
                "tokenizer appends EOS to prompts; generation will be garbage. "
                "load_policy() should have removed the post-processor."
            )


def load_policy() -> Policy:
    """safe-gpt, configured so TRL can drive it."""
    from safe import SAFEDesign

    designer = SAFEDesign.load_default(verbose=False)
    tokenizer = designer.tokenizer.get_pretrained()
    # See the module docstring: this is the difference between valid chemistry
    # and silent garbage.
    tokenizer._tokenizer.post_processor = None
    policy = Policy(model=designer.model, tokenizer=tokenizer,
                    safe_encoder=designer.safe_encoder)
    policy.assert_prompt_clean()
    return policy


def screen_prompts(policy: Policy, core_smiles: str, n_candidates: int = 64,
                   n_probe: int = 4, max_new_tokens: int = 72,
                   threshold: float = 1.0, seed: int = 0) -> dict:
    """Keep only the core SAFE encodings the policy can actually decorate.

    Whether generation stays inside the core is a property of the *encoding*,
    not of chance. Measured on CHEMBL84347's committed core, 12 distinct
    randomized encodings split 9 at 4/4 core retention and 3 at 0/4, with
    nothing in between. One GRPO update samples one prompt and draws G
    completions from it, so a bad encoding zeroes the whole group: in the
    30-update slice that cost 4 of 30 updates outright and pushed the
    dead-group rate from the predicted 17% to a measured 30%.

    Screening therefore recovers real signal rather than tidying up. Run it on
    the FROZEN policy, like the floor calibration in docs/01 change 4, so the
    surviving prompt set cannot be influenced by, or tuned to, an arm's
    outcome, and is identical across arms by construction.
    """
    q = core_query(core_smiles)
    seen: list[str] = []
    for i in range(n_candidates):
        pr = policy.core_prompt(core_smiles, seed * 10_000 + i)
        if pr not in seen:
            seen.append(pr)

    kept, rejected = [], []
    for pr in seen:
        ids = policy.tokenizer(pr, return_tensors="pt")["input_ids"]
        torch.manual_seed(seed)
        out = policy.model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=True,
            max_new_tokens=max_new_tokens,
            pad_token_id=policy.tokenizer.pad_token_id,
            eos_token_id=policy.tokenizer.eos_token_id,
            num_return_sequences=n_probe)
        comps = policy.tokenizer.batch_decode(out[:, ids.shape[1]:],
                                              skip_special_tokens=True)
        smis = [policy.to_smiles(pr, c) for c in comps]
        mols = [Chem.MolFromSmiles(s) if s else None for s in smis]
        frac = float(np.mean([m is not None and m.HasSubstructMatch(q)
                              for m in mols]))
        (kept if frac >= threshold else rejected).append(
            {"prompt": pr, "core_frac": round(frac, 3)})

    return {
        "core_smiles": core_smiles, "seed": seed,
        "n_candidates": n_candidates, "n_distinct": len(seen),
        "n_probe": n_probe, "threshold": threshold,
        "kept": [k["prompt"] for k in kept],
        "n_kept": len(kept), "n_rejected": len(rejected),
        "rejected": rejected,
    }
