"""Chemprop D-MPNN ensemble: the frozen reward model.

Structure matters here in one specific way (docs/00-project-overview.md, section 2): this model is trained
once and then frozen forever. It never sees anything the policy generates, and
nothing the policy does updates it. So the only thing this module does is fit
members and return predictions.

The ensemble is five members differing only by seed. Where they disagree, we
are off the training distribution, and that disagreement feeds the reward's
uncertainty penalty. The penalty is a FLAT deduction above a measured
uncertainty threshold, not the linear `mean - lambda * std` the design
originally called for: the calibration did not support a linear term, so
lambda is 0. The threshold and the penalty are in configs/reward.yaml, which
also records why the linear form was withdrawn; they are not repeated here,
because a number copied into a comment has nothing keeping it true.

Whether disagreement actually predicts error is a verification item, not an
assumption, and src/surrogate/evaluate.py is what measures it.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import torch
from chemprop import data, featurizers, models, nn
from lightning import pytorch as pl

# Chemprop and Lightning are both chatty; a 5-member ensemble makes it unreadable.
logging.getLogger("lightning.pytorch").setLevel(logging.WARNING)


@dataclass
class DMPNNConfig:
    depth: int = 3
    hidden_size: int = 300
    ffn_layers: int = 2
    dropout: float = 0.0
    epochs: int = 50
    batch_size: int = 64
    lr: float = 1e-3
    patience: int = 10

    @classmethod
    def from_yaml(cls, cfg: dict) -> "DMPNNConfig":
        m, t = cfg["model"], cfg["training"]
        return cls(
            depth=int(m["message_passing_depth"]),
            hidden_size=int(m["hidden_size"]),
            ffn_layers=int(m["ffn_layers"]),
            dropout=float(m["dropout"]),
            epochs=int(t["epochs"]),
            batch_size=int(t["batch_size"]),
            lr=float(t["lr"]),
            patience=int(t["early_stopping_patience"]),
        )


def _dataset(smiles: list[str], y: np.ndarray | None):
    feat = featurizers.SimpleMoleculeMolGraphFeaturizer()
    if y is None:
        pts = [data.MoleculeDatapoint.from_smi(s) for s in smiles]
    else:
        pts = [
            data.MoleculeDatapoint.from_smi(s, np.array([v], dtype=float))
            for s, v in zip(smiles, y)
        ]
    return data.MoleculeDataset(pts, feat)


def train_member(
    train_smiles: list[str],
    train_y: np.ndarray,
    val_smiles: list[str],
    val_y: np.ndarray,
    cfg: DMPNNConfig,
    seed: int,
    accelerator: str = "cpu",
) -> models.MPNN:
    """Fit one ensemble member. Seed is the only thing that differs between them."""
    pl.seed_everything(seed, workers=True)

    train_ds = _dataset(train_smiles, train_y)
    # Targets are standardized using TRAIN statistics only, and the scaler is
    # folded into the model as an output transform so predictions come back in
    # pActivity units. Fitting the scaler on val or test would leak.
    scaler = train_ds.normalize_targets()
    val_ds = _dataset(val_smiles, val_y)
    val_ds.normalize_targets(scaler)

    train_loader = data.build_dataloader(
        train_ds, batch_size=cfg.batch_size, shuffle=True, seed=seed
    )
    val_loader = data.build_dataloader(val_ds, batch_size=cfg.batch_size, shuffle=False)

    mp = nn.BondMessagePassing(
        d_h=cfg.hidden_size, depth=cfg.depth, dropout=cfg.dropout
    )
    ffn = nn.RegressionFFN(
        input_dim=cfg.hidden_size,
        hidden_dim=cfg.hidden_size,
        n_layers=cfg.ffn_layers,
        dropout=cfg.dropout,
        output_transform=nn.UnscaleTransform.from_standard_scaler(scaler),
    )
    model = models.MPNN(
        message_passing=mp,
        agg=nn.MeanAggregation(),
        predictor=ffn,
        batch_norm=True,
        max_lr=cfg.lr,
    )

    trainer = pl.Trainer(
        max_epochs=cfg.epochs,
        accelerator=accelerator,
        devices=1,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        logger=False,
        callbacks=[
            pl.callbacks.EarlyStopping(
                monitor="val_loss", patience=cfg.patience, mode="min"
            )
        ],
    )
    trainer.fit(model, train_loader, val_loader)
    return model


def predict(model: models.MPNN, smiles: list[str], accelerator: str = "cpu") -> np.ndarray:
    loader = data.build_dataloader(
        _dataset(smiles, None), batch_size=64, shuffle=False
    )
    trainer = pl.Trainer(
        accelerator=accelerator, devices=1, logger=False,
        enable_progress_bar=False, enable_model_summary=False,
    )
    with torch.inference_mode():
        batches = trainer.predict(model, loader)
    return torch.cat(batches).squeeze(-1).float().cpu().numpy()


def train_ensemble(
    train_smiles, train_y, val_smiles, val_y, cfg: DMPNNConfig,
    seeds: list[int], accelerator: str = "cpu",
) -> list[models.MPNN]:
    members = []
    for i, s in enumerate(seeds, 1):
        print(f"    member {i}/{len(seeds)} (seed {s})", flush=True)
        members.append(
            train_member(train_smiles, train_y, val_smiles, val_y, cfg, s, accelerator)
        )
    return members


def save_ensemble(members, out_dir) -> list:
    """Persist the frozen reward model.

    By design the surrogate is trained once and then frozen forever. If it is
    retrained every time something needs to score a molecule, "frozen" is a
    claim rather than a fact, and the reward silently changes between runs.
    """
    from pathlib import Path
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, m in enumerate(members):
        p = out / f"member_{i}.pt"
        torch.save(m, p)
        paths.append(p)
    return paths


def load_ensemble(out_dir) -> list:
    from pathlib import Path
    paths = sorted(Path(out_dir).glob("member_*.pt"))
    if not paths:
        raise FileNotFoundError(f"no ensemble members in {out_dir}")
    members = [torch.load(p, weights_only=False) for p in paths]
    for m in members:
        m.eval()
    return members


def predict_ensemble(
    members, smiles: list[str], accelerator: str = "cpu"
) -> tuple[np.ndarray, np.ndarray]:
    """Return (mean, std) across members. std is the uncertainty signal."""
    preds = np.stack([predict(m, smiles, accelerator) for m in members])
    return preds.mean(axis=0), preds.std(axis=0, ddof=0)
