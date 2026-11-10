"""Cheap ECFP4 baselines for the surrogate.

These exist to stop a single D-MPNN number being mistaken for a result. On a
few thousand molecules a fingerprint plus a classical regressor is often
competitive, and docs/00 says that should be verified rather than assumed. If
the random forest wins, that is a finding and gets reported (docs/02).
"""
from __future__ import annotations

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

RDLogger.DisableLog("rdApp.*")


def ecfp4(smiles: list[str], n_bits: int = 2048, radius: int = 2) -> np.ndarray:
    """ECFP4 count-free bit vectors. radius=2 is what 'ECFP4' means."""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    out = np.zeros((len(smiles), n_bits), dtype=np.uint8)
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"unparseable SMILES reached the surrogate: {smi!r}")
        out[i] = np.frombuffer(
            gen.GetFingerprintAsNumPy(mol).astype(np.uint8).tobytes(), dtype=np.uint8
        )
    return out


def fit_ridge(X, y, seed: int, alpha: float = 1.0):
    m = Ridge(alpha=alpha, random_state=seed) if "random_state" in Ridge().get_params() \
        else Ridge(alpha=alpha)
    return m.fit(X, y)


def fit_random_forest(X, y, seed: int, n_estimators: int = 500, n_jobs: int = -1):
    return RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=seed,
        n_jobs=n_jobs,
        min_samples_leaf=1,
    ).fit(X, y)
