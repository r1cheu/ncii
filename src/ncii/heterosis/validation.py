"""Split maternal families and match each test cross to its fold's predictions."""

from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple, cast

import numpy as np
import pandas as pd

from ncii.samples import read_fam, read_samples

from .metrics import BetterParentMode, compute_metrics

__all__ = ["FoldPredictions", "maternal_folds", "write_folds", "out_of_fold_metrics"]


def hybrid_pedigree(samples: pd.DataFrame) -> pd.DataFrame:
    hybrids = samples[samples["IID"].str.contains("~", regex=False)].copy()
    hybrids[["Mother", "Father"]] = hybrids["IID"].str.split("~", n=1, expand=True)
    return hybrids


def maternal_folds(
    samples: pd.DataFrame, *, n_folds: int, repeats: int, seed: int
) -> pd.DataFrame:
    """Shuffle mothers once per repeat and share the resulting splits across traits."""
    hybrids = hybrid_pedigree(samples)
    mothers = np.sort(hybrids["Mother"].unique())
    rng = np.random.default_rng(seed)
    frames = []
    for repeat in range(1, repeats + 1):
        groups = np.array_split(rng.permutation(mothers), n_folds)
        assignment = {
            mother: fold
            for fold, group in enumerate(groups, start=1)
            for mother in group
        }
        frames.append(
            hybrids.assign(repeat=repeat, fold=hybrids["Mother"].map(assignment))
        )
    return pd.concat(frames, ignore_index=True)


def write_folds(
    sample_list: Path,
    fam_path: Path,
    fold_list: Path,
    directories: Mapping[tuple[int, int], Path],
    *,
    n_folds: int,
    repeats: int,
    seed: int,
) -> None:
    """Write maternal splits and the training and scoring samples for each fold."""
    samples = read_samples(sample_list)
    hybrids = maternal_folds(samples, n_folds=n_folds, repeats=repeats, seed=seed)
    hybrids.to_csv(fold_list, sep="\t", index=False)
    # Some mothers have genotypes but no phenotype or sample-list entry.
    genotyped = read_fam(fam_path)
    splits = hybrids.groupby(["repeat", "fold"])
    for split, directory in directories.items():
        test = splits.get_group(split)
        directory.mkdir(parents=True, exist_ok=True)
        held_out = set(test["IID"]) | set(test["Mother"])
        train = samples[~samples["IID"].isin(held_out)]
        train.to_csv(directory / "train.tsv", sep="\t", index=False)

        # Score the held-out F1 and both references under the same model.
        score = genotyped[genotyped["IID"].isin(held_out | set(test["Father"]))]
        score.to_csv(directory / "score.tsv", sep="\t", index=False)


class FoldPredictions(NamedTuple):
    additive_only: Path
    joint: Path


def out_of_fold_metrics(
    predictions: Mapping[tuple[int, int], FoldPredictions],
    folds: Path,
    phenotype: Path,
    trait: str,
    bph_mode: BetterParentMode,
) -> pd.DataFrame:
    hybrids = pd.read_table(
        folds, dtype={"FID": str, "IID": str, "Mother": str, "Father": str}
    )
    obs_by_id = pd.read_table(
        phenotype,
        usecols=["IID", trait],
        index_col="IID",
        dtype={"IID": str, trait: float},
    )[trait]
    frames = []
    splits = hybrids.groupby(["repeat", "fold"])
    for (repeat, fold), paths in predictions.items():
        test = cast(pd.DataFrame, splits.get_group((repeat, fold)))
        pred_by_id = pd.read_table(paths.joint, index_col="IID", dtype={"IID": str})
        additive_only = pd.read_table(
            paths.additive_only, index_col="IID", dtype={"IID": str}
        )
        pred_by_id["A_only"] = additive_only.loc[pred_by_id.index, "A"]
        frame = compute_metrics(test, obs_by_id, pred_by_id, bph_mode)
        frame.insert(2, "repeat", repeat)
        frame.insert(3, "fold", fold)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)
