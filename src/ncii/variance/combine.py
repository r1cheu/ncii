"""Prepare one model's variance estimates and tests for plotting."""

from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from ncii.fdr import adjust_bh

from .reml import Model, model_terms


def combine(paths: Iterable[Path], model: Model, traits: Iterable[str]) -> pd.DataFrame:
    """Adjust each component across all runs before splitting plots by trait group."""
    order = {trait: i for i, trait in enumerate(traits)}
    frames = []
    for run, path in enumerate(paths, start=1):
        data = pd.read_table(path, usecols=lambda name: not name.endswith("_q"))
        # Saved runs may use a different trait order.
        data = data.loc[data["trait"].isin(order)]
        data = data.sort_values("trait", key=lambda names: names.map(order))
        frames.append(data.assign(run=run))

    table = pd.concat(frames, ignore_index=True)
    for key in model_terms(model):
        table[f"{key}_q"] = adjust_bh(table[f"{key}_p"])
    return table
