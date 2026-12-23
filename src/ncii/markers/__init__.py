"""Select, group and extract markers for prediction and trend analyses."""

from .clump import MarkerMode, per_trait, plan, resolve, trend_loci
from .tasks import tasks

__all__ = [
    "MarkerMode",
    "per_trait",
    "plan",
    "tasks",
    "trend_loci",
    "resolve",
]
