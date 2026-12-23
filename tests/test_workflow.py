import runpy
import tomllib
from pathlib import Path

import doit
import pytest

from ncii import plink, prediction, prep, workflow
from ncii.workflow import start_run

TREND = Path(__file__).parents[1] / "pipeline" / "trend"


def test_run_preserves_the_selected_configuration_after_edits(tmp_path):
    workflow = tmp_path / "pipeline" / "trend"
    workflow.mkdir(parents=True)
    source = workflow / "config.toml"
    source.write_text("[resources]\ntotal_cores = 8\nthreads = 2\n")

    _, output, _ = start_run(str(workflow / "dodo.py"))
    source.write_text("[resources]\ntotal_cores = 16\nthreads = 4\n")

    saved = tomllib.loads((output / "config.toml").read_text())
    assert saved["resources"] == {"total_cores": 8, "threads": 2}


def load_parental_tasks(config, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(TREND))
    monkeypatch.setattr(doit, "get_var", lambda name, default=None: default)
    monkeypatch.setattr(workflow, "start_run", lambda *args: (config, tmp_path, {}))
    return runpy.run_path(str(TREND / "dodo.py"))


def test_parental_plot_only_uses_phenotypes_and_frequencies(tmp_path, monkeypatch):
    config = tomllib.loads((TREND / "config.toml").read_text())
    config["plot"].pop("input", None)
    tasks = load_parental_tasks(config, tmp_path, monkeypatch)
    assert "task_genetic" not in tasks
    combine = tasks["task_combine"]()
    assert combine["file_dep"] == [
        tmp_path / analysis / "summary.tsv"
        for analysis in ("phenotypic", "frequency_analysis")
    ]

    config["plot"]["input"] = [
        {
            "phenotype": "old/phenotypic",
            "genetic": "old/genetic",
            "frequency_analysis": "old/frequencies",
        }
    ]
    replot = load_parental_tasks(config, tmp_path, monkeypatch)["task_combine"]()
    assert [p.parent.name for p in replot["file_dep"]] == [
        "phenotypic",
        "frequencies",
    ]


def test_parental_clumping_shares_thresholds_and_keeps_tests_separate(
    tmp_path, monkeypatch
):
    config = {
        "resources": {"threads": 2},
        "input": {
            "phenotype": "pheno.tsv",
            "sample_list": "samples.tsv",
            "bfile": "geno",
            "gwas_dir": "gwas",
        },
        "traits": {"YieldPerPlant": 11},
        "trait_groups": {"yield": ["YieldPerPlant"]},
        "clump": {"clump_p1": 0.002, "clump_p2": 0.003},
        "plot": {"fdr": 0.05},
    }
    tasks = load_parental_tasks(config, tmp_path, monkeypatch)

    clumps = list(tasks["task_frequency_analysis_clump"]())
    assert len({task["targets"][0] for task in clumps}) == 2
    for task, kind in zip(clumps, ("A", "D"), strict=True):
        command = task["actions"][-1]
        assert f"--clump-p-field P_{kind} " in command
        assert "--clump-p1 0.002 --clump-p2 0.003" in command


@pytest.mark.parametrize("qtl", [False, True], ids=["genome", "qtl"])
@pytest.mark.parametrize("pca, het", [(0, False), (5, False), (0, True), (5, True)])
def test_prepared_files_feed_prediction(tmp_path, qtl, pca, het):
    inputs = prep.PrepInputs(tmp_path / "ids", tmp_path / "data.tsv", tmp_path / "raw")
    options = prep.PrepOptions(num_pc=pca, include_het=het)
    training = tmp_path / "training"
    scoring = tmp_path / "scoring"
    traits = {"height": 0, "weight": 1}
    prepared = {t: prep.outputs(training / t, options) for t in traits}
    tasks = list(prep.tasks(traits, training, inputs, options))
    available = {target for task in tasks for target in task["targets"]}
    for files in prepared.values():
        assert files.phenotype in available
        assert len(files.covariates) == bool(pca) + het
        assert set(files.covariates) <= available

    available.update(plink.bfile_path(inputs.bfile))
    available.add(inputs.sample)
    clump = tmp_path / "leads.clumps" if qtl else None
    if clump:
        available.add(clump)
    for task in prediction.tasks(
        prepared,
        scoring,
        inputs.bfile,
        clump=clump,
        sample=inputs.sample,
        mcmc={"iters": 30, "burn_in": 10, "thin": 2},
        threads=1,
    ):
        assert set(task["file_dep"]) <= available
        if task["basename"] == "train":
            command = task["actions"][-1]
            assert command[command.index("-m") + 1] == "C"
            assert command[command.index("--mode") + 1] == "AD"
            files = prepared[task["name"]]
            if not qtl:
                assert command[command.index("--bfile") + 1] == str(files.pruned)
            assert {files.phenotype, *files.covariates} <= set(task["file_dep"])
        available.update(task["targets"])

    predictions = {trait: prediction.output_path(scoring / trait) for trait in traits}
    assert set(predictions.values()) <= available
