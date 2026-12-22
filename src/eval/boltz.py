"""Boltz-2 as a held-out scorer: input construction, invocation, parsing.

Factored out of the one-off gate sbatch so that the validation gate, the
replicate-noise measurement and the eventual candidate scoring all drive
Boltz through the same code. The gate's numbers only transfer to the
candidates if the candidates are scored the same way.

Four things about this interface matter for getting correct scores:

**The MSA is computed once and reused.** Boltz will otherwise run an MSA
server per complex, which needs outbound internet -- and the compute nodes
have none (the site proxy answers "No route to host"). The cached MSA
lives in `results/boltz_msa/` and is produced on a login node.

**Only YAML files may sit in the input directory.** Boltz parses every file it
finds there, so a stray `truth.csv` left beside the inputs failed a run eight
seconds in. `write_inputs` creates the directory fresh and asserts the
invariant rather than trusting the caller.

**Seeding is explicit.** `boltz predict --seed` defaults to None, meaning no
seeding at all, so an unseeded run is not reproducible -- the pre-registered
validation gate (Spearman -0.4380) was itself unseeded. Every call here passes
a seed, and the seed is recorded with the result.

**An output directory is never reused.** Boltz keys its prediction cache by the
input file's NAME, and `run` below invokes `boltz predict` without
`--override`, so a prediction already sitting in the output directory is
accepted as this run's answer without being recomputed. Callers that name
inputs by position in a list -- `m000123`, as score_candidates.py does -- are
therefore one directory away from a silent error: a re-run whose molecule list
differs, because a shard resumed, because `--select` changed, or because
`--prescored` removed molecules, matches its own index against the earlier
run's prediction for a DIFFERENT molecule and records a confident affinity for
the wrong structure. Nothing downstream can detect that, because the number
looks exactly like a real one. `run` refuses a directory that already holds
predictions unless the caller says the names still mean the same molecules.
"""
from __future__ import annotations

import glob
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# Human CDK2, UniProt P24941. This is the construct the cached MSA was built
# for, so it must not be edited independently of regenerating that MSA -- a
# sequence that disagrees with its MSA silently degrades every prediction.
CDK2_SEQUENCE = (
    "MENFQKVEKIGEGTYGVVYKARNKLTGEVVALKKIRLDTETEGVPSTAIREISLLKELNHPNIVKLLDVIH"
    "TENKLYLVFEFLHQDLKKFMDASALTGIPLPLIKSYLFQLLQGLAFCHSHRVLHRDLKPQNLLINTEGAIK"
    "LADFGLARAFGVPVRTYTHEVVTLWYRAPEILLGCKYYSTAVDIWSLGCIFAEMVTRRALFPGDSEIDQLF"
    "RIFRTLGTPDEVVWPGVTSMPDYKPSFPKWARQDFSKVVPPLDEDGRSLLSQMLHYDPNKRISAKAALAHP"
    "FFQDVTKPVPHLRL"
)

DEFAULT_MSA_GLOB = "results/boltz_msa/boltz_results_cdk2_1oir/msa/*.csv"


def find_msa(pattern: str = DEFAULT_MSA_GLOB) -> Path:
    hits = sorted(glob.glob(str(REPO / pattern)))
    if not hits:
        raise FileNotFoundError(
            f"no cached MSA matching {pattern!r}. Build it on a LOGIN node "
            "(compute nodes have no outbound internet) before running Boltz.")
    return Path(hits[0])


def complex_yaml(smiles: str, msa: Path, sequence: str = CDK2_SEQUENCE) -> str:
    """One protein-ligand complex with an affinity head request."""
    if "'" in smiles:
        # The SMILES is single-quoted in the YAML; an embedded quote would
        # terminate it early and silently change the molecule.
        raise ValueError(f"SMILES contains a single quote: {smiles!r}")
    return (
        "version: 1\n"
        "sequences:\n"
        "  - protein:\n"
        "      id: A\n"
        f"      sequence: {sequence}\n"
        f"      msa: {msa}\n"
        "  - ligand:\n"
        "      id: L\n"
        f"      smiles: '{smiles}'\n"
        "properties:\n"
        "  - affinity:\n"
        "      binder: L\n"
    )


_SAFE_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")


def write_inputs(dest: Path, items: dict[str, str], msa: Path,
                 sequence: str = CDK2_SEQUENCE) -> Path:
    """Write one YAML per item into a FRESH directory. {name: smiles}."""
    import shutil
    dest = Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    for name, smiles in items.items():
        if not _SAFE_NAME.match(name):
            raise ValueError(f"unsafe input name {name!r}")
        (dest / f"{name}.yaml").write_text(
            complex_yaml(smiles, msa, sequence))
    stray = [p.name for p in dest.iterdir() if p.suffix != ".yaml"]
    assert not stray, f"non-YAML files in the Boltz input dir: {stray}"
    return dest


@dataclass
class BoltzRun:
    out_dir: Path
    seed: int
    seconds: float
    returncode: int
    stderr_tail: str


def run(input_dir: Path, out_dir: Path, cache: Path, seed: int,
        accelerator: str = "gpu", devices: int = 1,
        diffusion_samples_affinity: int | None = None,
        sampling_steps_affinity: int | None = None,
        extra: list[str] | None = None,
        allow_existing: bool = False) -> BoltzRun:
    """Invoke `boltz predict`. Defaults are Boltz's own, deliberately.

    `out_dir` must be fresh, and that is the hazard in the module docstring
    rather than a tidiness preference. Boltz keys its prediction cache by input
    name and this call omits `--override`, so anything already in `out_dir` is
    reused as if this run had produced it. Where input names are list indices,
    pointing a re-run at a directory filled from a different molecule list
    attaches the earlier molecule's affinity to this one and reports it with
    full confidence. The guard below refuses that; the `mkdir(exist_ok=True)`
    beneath it is for the parent directories, not permission to reuse.

    `allow_existing=True` is for callers whose input names ARE molecule
    identifiers, so that a cached prediction is keyed to the molecule and
    reusing it is correct -- boltz_replicates.py is the one such caller. Never
    pass it to silence the guard on index-named inputs: there the right
    recovery is a new output directory, or deleting this one and rescoring.
    """
    import time
    out_dir = Path(out_dir)
    existing = glob.glob(str(out_dir / "**" / "affinity_*.json"),
                         recursive=True)
    if existing and not allow_existing:
        raise FileExistsError(
            f"{out_dir} already holds {len(existing)} Boltz prediction(s). "
            "Boltz keys its cache by input NAME and this call omits "
            "--override, so a re-run whose molecule list differs would attach "
            "an earlier molecule's affinity to this one and report it as a "
            "confident score. Point this pass at a NEW out_dir, or delete "
            "this one and rescore from scratch. allow_existing=True is only "
            "correct when the input names are molecule identifiers rather "
            "than positions in a list.")
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = ["boltz", "predict", str(input_dir), "--out_dir", str(out_dir),
           "--cache", str(cache), "--accelerator", accelerator,
           "--devices", str(devices), "--seed", str(seed)]
    if diffusion_samples_affinity is not None:
        cmd += ["--diffusion_samples_affinity", str(diffusion_samples_affinity)]
    if sampling_steps_affinity is not None:
        cmd += ["--sampling_steps_affinity", str(sampling_steps_affinity)]
    cmd += extra or []
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    return BoltzRun(out_dir, seed, time.time() - t0, r.returncode,
                    (r.stderr or "")[-1200:])


def parse_affinities(out_dir: Path) -> dict[str, dict]:
    """{name: {affinity, p_binary}} from affinity_*.json under out_dir.

    Boltz's `affinity_pred_value` is log10(IC50 in uM), so LOWER means tighter
    binding and the correct rank correlation against pActivity is NEGATIVE.
    `affinity_probability_binary` runs the other way: higher is more likely a
    binder, so there the correct correlation is POSITIVE.
    """
    out: dict[str, dict] = {}
    for f in glob.glob(str(Path(out_dir) / "**" / "affinity_*.json"),
                       recursive=True):
        name = Path(f).name[len("affinity_"):-len(".json")]
        j = json.loads(Path(f).read_text())
        out[name] = {"affinity": j.get("affinity_pred_value"),
                     "p_binary": j.get("affinity_probability_binary")}
    return out
