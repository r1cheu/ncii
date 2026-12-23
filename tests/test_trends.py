import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from bed_reader import to_bed

from ncii.trends.combine import combine, select_traits
from ncii.trends.heterozygosity import calculate_rates
from ncii.workflow import start_run


class TrendTests(unittest.TestCase):
    def test_effect_alleles_and_dominance_use_their_own_leads(self):
        hybrids = pd.DataFrame({"FID": ["f", "f"], "IID": ["x", "y"]})
        loci = pd.DataFrame(
            {
                "trait": "height",
                "SNP": ["one", "two", "three", "one", "four"],
                "kind": ["A", "A", "A", "D", "D"],
                "A1": ["A", "A", "C", "A", "A"],
                "A2": ["C", "C", "A", "C", "C"],
                "BETA_A": [1, -1, 1, 1, 1],
                "BETA_D": [1, 1, 1, 1, -1],
            }
        )
        with TemporaryDirectory() as directory:
            bfile = Path(directory) / "sample"
            to_bed(
                bfile.with_suffix(".bed"),
                np.array([[2, 0, 0, 1], [1, np.nan, 2, np.nan]]),
                properties={
                    "fid": hybrids["FID"].tolist(),
                    "iid": hybrids["IID"].tolist(),
                    "sid": ["one", "two", "three", "four"],
                    "allele_1": ["A"] * 4,
                    "allele_2": ["C"] * 4,
                },
                count_A1=True,
            )
            rates = calculate_rates(hybrids, loci, bfile, ["height", "absent"])
            # Count A, C, C. For y only two additive leads are called.
            self.assertEqual(rates["increasing"][:2].tolist(), [100, 25])
            self.assertEqual(rates["positive"][:2].tolist(), [0, 100])
            self.assertEqual(rates.loc[0, "negative"], 100)
            self.assertEqual(rates.loc[0, "gap"], -100)
            self.assertTrue(pd.isna(rates.loc[1, "negative"]))
            self.assertTrue(
                rates.loc[2:, ["increasing", "positive", "negative"]].isna().all().all()
            )
            loci.loc[0, "A1"] = "T"
            with self.assertRaisesRegex(ValueError, "alleles differ"):
                calculate_rates(hybrids, loci, bfile, ["height"])

    def test_selection_depends_only_on_concordant_significant_phenotypes(self):
        traits = ["up", "down", "opposite", "boundary", "missing"]
        wa = pd.DataFrame(
            {
                "trait": traits,
                "population": "WA",
                "term": "paternal",
                "measure": "phenotype",
                "beta_per_decade": [1, -1, 1, 1, 1],
                "p_adj": 0.01,
            }
        )
        tl = wa.iloc[:4].assign(
            population="TL",
            beta_per_decade=[1, -1, -1, 1],
            p_adj=[0.01, 0.01, 0.01, 0.05],
        )
        data = pd.concat(
            [wa, tl, wa.assign(term="maternal"), tl.assign(measure="dominance")]
        )
        selected = select_traits(data, "paternal", 0.05)
        self.assertEqual(selected["trait"].tolist(), ["up", "down"])

    def test_wrong_population_and_f1_years_cannot_enter_parent_plots(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "summary.tsv"
            inputs = {"WA": {"genetic": path}}
            path.write_text("population\tterm\nTL\tpaternal\nTL\tmaternal\n")
            with self.assertRaisesRegex(ValueError, "WA"):
                combine(inputs)
            path.write_text("population\tterm\nWA\tf1\n")
            with self.assertRaisesRegex(ValueError, "parental"):
                combine(inputs)

    def test_run_paths_mirror_the_pipeline_and_snapshot_the_selected_config(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name, config in (
                ("trend/genetic_trend", "parent.toml"),
                ("mean_decomposition", "config.toml"),
            ):
                workflow = root / "pipeline" / name
                workflow.mkdir(parents=True)
                source = "[resources]\ntotal_cores = 2\nthreads = 1\n"
                (workflow / config).write_text(source)
                _, output, _ = start_run(str(workflow / "dodo.py"), config)
                self.assertEqual(output.parent, root / "results" / name)
                self.assertEqual((output / "config.toml").read_text(), source)
