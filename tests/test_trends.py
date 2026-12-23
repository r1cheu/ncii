import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from bed_reader import to_bed

from ncii.trends import adjust_trends
from ncii.trends.combine import combine, select_traits
from ncii.trends.heterozygosity import calculate_rates
from ncii.workflow import start_run


class TrendTests(unittest.TestCase):
    def test_bh_counts_only_observed_tests_per_term_and_measure(self):
        data = pd.DataFrame(
            {
                "term": ["maternal"] * 5 + ["paternal"],
                "measure": [
                    "positive",
                    "gap",
                    "positive",
                    "gap",
                    "positive",
                    "positive",
                ],
                "pvalue": [0.01, np.nan, np.nan, np.nan, 1.0, 0.01],
            }
        )
        result = adjust_trends(data)
        self.assertEqual(result["n_tests"].tolist(), [2, 0, 2, 0, 2, 1])
        np.testing.assert_allclose(
            result["p_adj"], [0.02, np.nan, np.nan, np.nan, 1.0, 0.01]
        )

    def test_combination_recomputes_bh_after_selecting_the_current_traits(self):
        data = pd.DataFrame(
            {
                "population": "WA",
                "trait": [
                    "FullGrainNumber",
                    "StrawWeight",
                    "FlagLeafWidth",
                    "FlagLeafLength",
                ],
                "measure": "phenotype",
                "group": ["yield", "morph", "morph", "morph"],
                "pvalue": [0.01, 0.3, 0.8, 0.04],
                "p_adj": 1.0,
                "p_adj_group": 1.0,
                "n_tests_group": [1, 3, 3, 3],
            }
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "summary.tsv"
            pd.concat([data.assign(term=t) for t in ["maternal", "paternal"]]).to_csv(
                path, sep="\t", index=False
            )
            combined = combine({"WA": {"phenotype": path}})
        result = combined.query("term == 'paternal'")
        self.assertEqual(
            result["trait"].tolist(),
            ["FlagLeafLength", "FlagLeafWidth", "FullGrainNumberPerPlant"],
        )
        self.assertEqual(result["n_tests"].tolist(), [3, 3, 3])
        self.assertNotIn("n_tests_group", result)
        self.assertNotIn("p_adj_group", result)
        self.assertEqual(result["group"].tolist(), ["morph", "morph", "yield"])
        np.testing.assert_allclose(result["p_adj"], [0.06, 0.8, 0.03])

    def test_effect_alleles_and_dominance_use_their_own_leads(self):
        hybrids = pd.DataFrame({"FID": ["f", "f"], "IID": ["x", "y"]})
        loci = pd.DataFrame(
            {
                "trait": "height",
                "SNP": ["one", "two", "three", "one", "four"],
                "kind": ["A", "A", "A", "D", "D"],
                "A1": "A",
                "A2": "C",
                "BETA_A": [1, -1, 1, 1, 1],
                "BETA_D": [1, 1, 1, 1, -1],
            }
        )
        with TemporaryDirectory() as directory:
            bfile = Path(directory) / "sample"
            to_bed(
                bfile.with_suffix(".bed"),
                np.array([[2, 0, 2, 1], [1, np.nan, 0, np.nan]]),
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
            # Count A, C, A. For y only two additive leads are called.
            self.assertEqual(rates["increasing"][:2].tolist(), [100, 25])
            self.assertEqual(rates["positive"][:2].tolist(), [0, 100])
            self.assertEqual(rates.loc[0, "negative"], 100)
            self.assertEqual(rates.loc[0, "gap"], -100)
            self.assertTrue(pd.isna(rates.loc[1, "negative"]))
            self.assertTrue(
                rates.loc[2:, ["increasing", "positive", "negative"]].isna().all().all()
            )
            loci.loc[0, ["A1", "A2"]] = ["C", "A"]
            with self.assertRaisesRegex(ValueError, "A1/A2 order differs"):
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
