"""Breeding-year analyses and summary integration."""

from .summary import adjust_trends
from .tasks import genetic_tasks, heterozygosity_task, phenotypic_task

__all__ = ["adjust_trends", "genetic_tasks", "heterozygosity_task", "phenotypic_task"]
