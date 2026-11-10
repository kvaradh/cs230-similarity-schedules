"""Surrogate reward model: Chemprop D-MPNN ensemble plus cheap ECFP4 baselines.

Trained once on curated CDK2 data and then frozen (CLAUDE.md). It is the reward
model: it scores, it never generates, and nothing the policy does updates it.
"""
from . import baselines, dmpnn, evaluate  # noqa: F401
