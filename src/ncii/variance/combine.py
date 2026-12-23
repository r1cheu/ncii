"""Prepare one model's variance estimates and tests for plotting."""

from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from ncii.fdr import adjust_bh
from ncii.traits import TRAIT_NAMES

from .reml import Model, model_terms


def combine(paths: Iterable[Path], model: Model, traits: Iterable[str]) -> pd.DataFrame:
    """Adjust each component across all runs before splitting plots by trait group."""
    frames = []
    for run, path in enumerate(paths, start=1):
        data = pd.read_table(path, usecols=lambda name: not name.endswith("_q"))
        data["trait"] = data["trait"].replace(TRAIT_NAMES)
        frames.append(data.assign(run=run))

    table = pd.concat(frames, ignore_index=True)
    table = table.loc[table["trait"].isin(traits)].copy()
    for key in model_terms(model):
        table[f"{key}_q"] = adjust_bh(table[f"{key}_p"])
    return table
