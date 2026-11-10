"""Reward: four components, weighted geometric mean, hard similarity gate.

Exactly four components (CLAUDE.md): uncertainty-penalized predicted activity,
QED, synthetic accessibility, and Tanimoto to the lead. The last is a gate, not
a weighted term, and only its threshold moves -- in the curriculum arm only.
"""
from . import components, compose  # noqa: F401
