"""Transform each component to [0,1] and combine as a weighted geometric mean.

Two choices here are load-bearing and both come from docs/00 section 5.

The mean is **geometric, not arithmetic**. Under an arithmetic mean, excellent
predicted activity masks terrible synthetic accessibility; under a geometric
mean any component near zero drags the whole score down. In lead optimization
every property has to be acceptable, not just the average, and the arithmetic
mean actively invites the degenerate solution this project is trying to avoid.

The similarity term is **a hard gate, not a weighted component**. Below the
floor the reward is zero regardless of everything else. Only the gate's
threshold moves, and only in the curriculum arm.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from rdkit import Chem

from . import components
from ..data.curate import _build_standardizer, standardize_smiles


@dataclass
class RewardConfig:
    # Activity: the ensemble mean, less a flat penalty where the ensemble's
    # spread clears the threshold below, then mapped from pActivity units onto
    # [0,1] by this window. NOT `mean - lambda * std`: that linear form was the
    # original design and was withdrawn, which is what the uncertainty_lambda
    # default of 0 below means. The window is config, not inferred from
    # the batch: a batch-relative transform would make the reward scale drift
    # as the policy improves, so the same molecule would score differently at
    # different points in training.
    activity_min: float = 4.0
    activity_max: float = 9.5
    uncertainty_lambda: float = 0.0
    # A linear uncertainty penalty is not supported by the calibration, so
    # lambda is 0 and a flat penalty applies above a threshold instead.
    #
    # THE NUMBERS LIVE IN configs/reward.yaml, NOT HERE. This comment used to
    # carry them, and carried the superseded set: 0.146 test / -0.225 near-lead
    # / 1.39x, which the config was corrected away from on 2026-11-25 because
    # they do not reproduce from the artifacts -- the negative near-lead figure,
    # the one that reads as "disagreement is anti-predictive", is not in them at
    # all. The config was fixed and this copy was not, which is the whole
    # argument for one source: a number duplicated into a code comment has no
    # mechanism keeping it true, unlike every scalar in the writeup
    # (scripts/emit_numbers.py). Read the calibration off the config.
    uncertainty_threshold: float | None = None
    uncertainty_penalty: float = 0.0
    # SA is 1 (easy) to 10 (hard); inverted and clamped to this window.
    sa_easy: float = 1.0
    sa_hard: float = 6.0
    weights: dict = field(
        default_factory=lambda: {"activity": 3.0, "qed": 1.0, "sa": 1.0}
    )
    similarity_floor: float = 0.45
    # Structural-alert catalogs applied as a validity gate, like the similarity
    # floor. Empty tuple = off, which is the behaviour before the hackability
    # check. See components.structural_alerts for why this is a gate and not a
    # fifth weighted component.
    alert_catalogs: tuple = ()

    @classmethod
    def from_yaml(cls, cfg: dict) -> "RewardConfig":
        a, u, s = cfg["activity"], cfg["uncertainty"], cfg["synthetic_accessibility"]
        return cls(
            activity_min=float(a["p_min"]),
            activity_max=float(a["p_max"]),
            uncertainty_lambda=float(u.get("lambda", 0.0)),
            uncertainty_threshold=(None if u.get("threshold") is None
                                   else float(u["threshold"])),
            uncertainty_penalty=float(u.get("penalty", 0.0)),
            sa_easy=float(s["easy"]),
            sa_hard=float(s["hard"]),
            weights=dict(cfg["weights"]),
            similarity_floor=float(cfg["similarity_floor"]),
            alert_catalogs=tuple(cfg.get("alert_catalogs") or ()),
        )


def _unit(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def weighted_geometric_mean(parts: dict[str, np.ndarray], weights: dict) -> np.ndarray:
    """prod(x_i ** w_i) ** (1 / sum w_i), computed in log space.

    Zeros are kept as zeros rather than nudged: a component at zero collapsing
    the score is the intended behaviour, not a numerical nuisance.
    """
    names = [n for n in parts if weights.get(n, 0.0) > 0]
    w = np.array([weights[n] for n in names], dtype=float)
    stacked = np.stack([np.asarray(parts[n], dtype=float) for n in names])
    stacked = np.clip(stacked, 0.0, 1.0)
    zero = (stacked <= 0).any(axis=0)
    with np.errstate(divide="ignore"):
        logs = np.where(stacked > 0, np.log(stacked), 0.0)
    out = np.exp((w[:, None] * logs).sum(axis=0) / w.sum())
    out[zero] = 0.0
    return out


# Elements a drug-like organic can be made of, plus the halogens and the
# biologically ordinary heteroatoms. Deliberately excludes metals: the
# surrogate is a D-MPNN trained on 1,594 organic CDK2 ligands and has no
# training signal for a platinum or rhenium complex, so a prediction for one is
# extrapolation dressed as a number.
_ALLOWED_ELEMENTS = frozenset(
    "H B C N O F Si P S Cl Se Br I".split())

_STD_TOOLS = None


def _std_tools():
    """Build the standardizer once. It is expensive to construct per call."""
    global _STD_TOOLS
    if _STD_TOOLS is None:
        _STD_TOOLS = _build_standardizer()
    return _STD_TOOLS


def score(
    smiles: list[str],
    lead_smiles: str,
    members,
    cfg: RewardConfig,
    accelerator: str = "cpu",
) -> dict[str, np.ndarray]:
    """Score a batch. Returns every component plus the gated final reward.

    Components are returned alongside the reward because the weights are meant
    to be derived from their observed distributions, not guessed (docs/00
    section 5), and because a reward you cannot decompose is one you cannot
    debug when it turns out to be hackable.
    """
    # Standardize before scoring, through the SAME function the training data
    # went through (a project rule: "molecules are standardized once, in src/data/,
    # never ad hoc downstream"). Until 2026-11-27 this path did nothing but
    # MolFromSmiles, so "valid" meant only that RDKit parsed the string -- and
    # RDKit parses a great deal that is not a small molecule. Measured over the
    # 2,000 best-of-N samples: 34 (1.7%) were multi-fragment and 265 (13.2%)
    # carried a net formal charge, against 0 and 1 of the 1,594 training
    # molecules (2,043 curated, split scaffold-disjoint 1,594/204/205).
    # Elements seen included Na, Si, Pt, Cu, Se, Ni, K, Re, Fe, B, Zn, Cr, Pb,
    # and a platinum complex was scored at pActivity 7.00 -- better than six of
    # the ten leads. On the salt-containing molecules, desalting moved Tanimoto
    # by up to 0.182 and QED by up to 0.347, so the reward was partly pricing
    # the counterion.
    #
    # The surrogate is a graph network trained on drug-like organics; it has no
    # basis for an opinion about rhenium. Rejecting these is not fastidiousness,
    # it is staying inside the model's domain.
    std_smiles, mols, reject = [], [], []
    for s in smiles:
        cs, _ = standardize_smiles(s, _std_tools())
        m = Chem.MolFromSmiles(cs) if cs else None
        if m is None:
            std_smiles.append(s); mols.append(None); reject.append("unparseable")
            continue
        off = sorted({a.GetSymbol() for a in m.GetAtoms()} - _ALLOWED_ELEMENTS)
        if off:
            std_smiles.append(cs); mols.append(None)
            reject.append("element:" + ",".join(off))
        elif len(Chem.GetMolFrags(m)) > 1:
            std_smiles.append(cs); mols.append(None); reject.append("multi_fragment")
        else:
            std_smiles.append(cs); mols.append(m); reject.append("")

    valid = np.array([m is not None for m in mols])
    safe = [m if m is not None else Chem.MolFromSmiles("C") for m in mols]

    # The surrogate sees the standardized form, matching how it was trained.
    mean, std = components.predicted_activity(members, std_smiles, accelerator)
    penalised = mean - cfg.uncertainty_lambda * std
    if cfg.uncertainty_threshold is not None:
        # Flat penalty above the threshold, nothing below it. This is the form
        # the calibration evidence actually supports.
        penalised = penalised - cfg.uncertainty_penalty * (
            std >= cfg.uncertainty_threshold
        )

    parts = {
        "activity": _unit(penalised, cfg.activity_min, cfg.activity_max),
        "qed": components.qed(safe),
        # Inverted: low SA score means easy to make, which should score high.
        "sa": 1.0 - _unit(components.synthetic_accessibility(safe),
                          cfg.sa_easy, cfg.sa_hard),
    }
    tan = components.tanimoto_to_lead(safe, lead_smiles)

    combined = weighted_geometric_mean(parts, cfg.weights)
    gate = tan >= cfg.similarity_floor
    if cfg.alert_catalogs:
        flagged, reasons = components.structural_alerts(safe, cfg.alert_catalogs)
    else:
        flagged = np.zeros(len(safe), dtype=bool)
        reasons = [""] * len(safe)
    reward = np.where(gate & valid & ~flagged, combined, 0.0)

    return {
        "valid": valid,
        "std_smiles": np.array(std_smiles, dtype=object),
        "reject_reason": np.array(reject, dtype=object),
        "activity_pred_mean": mean,
        "activity_pred_std": std,
        "tanimoto": tan,
        "passes_gate": gate,
        **{f"component_{k}": v for k, v in parts.items()},
        "combined_ungated": combined,
        "structural_alert": flagged,
        "alert_reason": np.array(reasons, dtype=object),
        "reward": reward,
    }
