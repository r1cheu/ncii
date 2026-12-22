"""Shared figure labels keyed by the original phenotype column names."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Trait:
    name: str
    abbreviation: str

    @property
    def label(self) -> str:
        return f"{self.name} ({self.abbreviation})"


TRAITS = {
    "YieldPerPlant": Trait("Yield per plant", "YD"),
    "FullGrainNumber": Trait("Full grains per plant", "FGN"),
    "FullGrainNumberPerPanicle": Trait("Full grains per panicle", "FGNP"),
    "TotalGrainNumber": Trait("Total grains per plant", "TGN"),
    "TotalGrainNumberPerPanicle": Trait("Total grains per panicle", "TGNP"),
    "SeedSettingRate": Trait("Seed-setting rate", "SSR"),
    "PanicleNumber": Trait("Panicles per plant", "PN"),
    "KiloGrainWeight": Trait("Thousand-grain weight", "KGW"),
    "PlantHeight": Trait("Plant height", "PH"),
    "PanicleLength": Trait("Panicle length", "PL"),
    "PanicleNeckLength": Trait("Panicle neck length", "PNL"),
    "FlagLeafLength": Trait("Flag leaf length", "FLL"),
    "FlagLeafWidth": Trait("Flag leaf width", "FLW"),
    "StrawWeight": Trait("Straw weight", "SW"),
    "GrainToStrawRatio": Trait("Grain-to-straw ratio", "GSR"),
    "GrainShape": Trait("Grain shape", "GS"),
    "HeadingDate": Trait("Heading date", "HD"),
}

GROUP_TITLES = {
    "yield": "Yield-related traits",
    "morph": "Morphological traits",
}
