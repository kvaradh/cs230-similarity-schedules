"""Reward: four components, weighted geometric mean, hard similarity gate.

Exactly four components (docs/00-project-overview.md, section 5): uncertainty-penalized predicted activity,
QED, synthetic accessibility, and Tanimoto to the lead. The last is a gate, not
a weighted term, and only its threshold moves -- in the curriculum arm only.
"""
from . import components, compose  # noqa: F401
