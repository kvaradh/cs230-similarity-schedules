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
import safe as sf
from rdkit import Chem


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
