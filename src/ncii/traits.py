"""Analysis order and figure labels keyed by phenotype column name."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = ["Trait", "TRAITS", "GROUP_TITLES", "group_by_trait"]


@dataclass(frozen=True)
class Trait:
    name: str
    abbreviation: str

    @property
    def label(self) -> str:
        return f"{self.name} ({self.abbreviation})"


TRAITS = {
    "YieldPerPlant": Trait("Yield per plant", "YD"),
    "TotalGrainNumberPerPanicle": Trait("Total grains per panicle", "TGNP"),
    "FullGrainNumberPerPanicle": Trait("Full grains per panicle", "FGNP"),
    "PanicleNumber": Trait("Panicles per plant", "PN"),
    "TotalGrainNumber": Trait("Total grains per plant", "TGN"),
    "FullGrainNumber": Trait("Full grains per plant", "FGN"),
    "SeedSettingRate": Trait("Seed-setting rate", "SSR"),
    "FlagLeafWidth": Trait("Flag leaf width", "FLW"),
    "FlagLeafLength": Trait("Flag leaf length", "FLL"),
    "PanicleNeckLength": Trait("Panicle neck length", "PNL"),
}

GROUP_TITLES = {
    "yield": "Yield-related traits",
    "morph": "Morphological traits",
}


def group_by_trait(groups: Mapping[str, Iterable[str]]) -> dict[str, str]:
    """Keep analysis order when the input lists traits separately by group."""
    membership = {trait: group for group, traits in groups.items() for trait in traits}
    order = list(TRAITS)
    return {trait: membership[trait] for trait in sorted(membership, key=order.index)}
