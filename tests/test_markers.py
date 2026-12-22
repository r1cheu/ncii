import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ncii import markers


class MarkerTests(unittest.TestCase):
    def test_group_without_leads_is_excluded_only_in_qtl_mode(self):
        traits = {"height": 0, "yield": 1, "width": 2}
        groups = {"height": "morph", "width": "morph", "yield": "yield"}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan = markers.plan(
                traits, groups, root, marker_mode=markers.MarkerMode.QTL, kind="group"
            )
            assert plan is not None
            for prefix, members in plan.items():
                prefix.parent.mkdir(parents=True)
                if members == ["yield"]:
                    prefix.with_suffix(".log").write_text(
                        "No significant --clump results"
                    )
                else:
                    prefix.with_suffix(".clumps").write_text("ID\nlead1\n")
            active, sets = markers.resolve(plan, traits)
            self.assertEqual(active, {"height": 0, "width": 2})
            self.assertEqual(list(sets.values()), [["height", "width"]])

            genome = markers.plan(
                traits, groups, root, marker_mode=markers.MarkerMode.GENOME
            )
            self.assertEqual(
                markers.resolve(genome, traits), (traits, {None: list(traits)})
            )
