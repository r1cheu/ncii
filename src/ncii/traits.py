"""Analysis order, figure labels and names used in the source data."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "Trait",
    "TRAITS",
    "TRAIT_NAMES",
    "GROUP_TITLES",
    "group_by_trait",
    "source_name",
]


@dataclass(frozen=True)
class Trait:
    name: str
    abbreviation: str

    @property
    def label(self) -> str:
        return f"{self.name} ({self.abbreviation})"


TRAITS = {
    "FlagLeafLength": Trait("Flag leaf length", "FLL"),
    "FlagLeafWidth": Trait("Flag leaf width", "FLW"),
    "PanicleNeckLength": Trait("Panicle neck length", "PNL"),
    "PanicleNumber": Trait("Panicles per plant", "PN"),
    "TotalGrainNumberPerPlant": Trait("Total grains per plant", "TGN"),
    "TotalGrainNumberPerPanicle": Trait("Total grains per panicle", "TGNP"),
    "SeedSettingRate": Trait("Seed-setting rate", "SSR"),
    "FullGrainNumberPerPlant": Trait("Full grains per plant", "FGN"),
    "FullGrainNumberPerPanicle": Trait("Full grains per panicle", "FGNP"),
    "GrainToStrawRatio": Trait("Grain-to-straw ratio", "GSR"),
    "YieldPerPlant": Trait("Yield per plant", "YD"),
}

# Phenotype headers, GWAS directories and earlier summaries omit "PerPlant".
TRAIT_NAMES = {
    "TotalGrainNumber": "TotalGrainNumberPerPlant",
    "FullGrainNumber": "FullGrainNumberPerPlant",
}
_SOURCE_NAMES = {name: source for source, name in TRAIT_NAMES.items()}


def source_name(trait: str) -> str:
    return _SOURCE_NAMES.get(trait, trait)


GROUP_TITLES = {
    "yield": "Yield-related traits",
    "morph": "Morphological traits",
}


def group_by_trait(groups: Mapping[str, Iterable[str]]) -> dict[str, str]:
    """Keep analysis order when the input lists traits separately by group."""
    membership = {trait: group for group, traits in groups.items() for trait in traits}
    order = list(TRAITS)
    return {trait: membership[trait] for trait in sorted(membership, key=order.index)}
