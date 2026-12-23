"""Multiple testing across traits."""

import pandas as pd
from scipy.stats import false_discovery_control


def adjust_bh(pvalues: pd.Series) -> pd.Series:
    """Adjust one family of tests, leaving untested traits at their original rows."""
    tested = pvalues.dropna()
    adjusted = false_discovery_control(tested.to_numpy(dtype=float), method="bh")
    return pd.Series(adjusted, index=tested.index).reindex(pvalues.index)
