import tomllib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ncii.markers.clump import association_file
from ncii.prep.phenotype import read_trait
from ncii.traits import TRAITS, group_by_trait
from ncii.trends.genetic import read_hybrids


class TraitTests(unittest.TestCase):
    def test_pipeline_trait_sets_and_order(self):
        pipeline = Path(__file__).resolve().parents[1] / "pipeline"
        for path in pipeline.rglob("*.toml"):
            config = tomllib.loads(path.read_text())
            if "trait_groups" not in config:
                continue
            with self.subTest(path=path):
                expected = list(TRAITS)
                if path.name == "f1.toml":
                    expected.remove("PanicleNeckLength")
                    expected.remove("GrainToStrawRatio")
                groups = config["trait_groups"]
                self.assertCountEqual(sum(groups.values(), []), expected)
                self.assertEqual(list(group_by_trait(groups)), expected)
                if "traits" in config:
                    self.assertEqual(list(config["traits"]), expected)

    def test_per_plant_traits_use_original_headers_and_gwas_directories(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "phenotype.tsv"
            path.write_text(
                "FID\tIID\tTotalGrainNumber\tFullGrainNumber\tType\n"
                "f\ti\t20\t17\tHybrid\n"
            )
            names = ["TotalGrainNumberPerPlant", "FullGrainNumberPerPlant"]
            hybrids = read_hybrids(path, names, f1=False)
            self.assertEqual(hybrids[names].values.tolist(), [[20, 17]])
            for index, name in enumerate(names):
                self.assertEqual(read_trait(path, index).columns[-1], name)
                self.assertEqual(
                    association_file(root, name).parent.name,
                    name.removesuffix("PerPlant"),
                )
