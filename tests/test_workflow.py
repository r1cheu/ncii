import tomllib

import pytest

from ncii import plink, prediction, prep, trends
from ncii.workflow import start_run


def test_run_preserves_the_selected_configuration_after_edits(tmp_path):
    workflow = tmp_path / "pipeline" / "trend" / "genetic_trend"
    workflow.mkdir(parents=True)
    source = workflow / "parent.toml"
    source.write_text("[resources]\ntotal_cores = 8\nthreads = 2\n")

    _, output, _ = start_run(str(workflow / "dodo.py"), "parent.toml")
    source.write_text("[resources]\ntotal_cores = 16\nthreads = 4\n")

    saved = tomllib.loads((output / "config.toml").read_text())
    assert saved["resources"] == {"total_cores": 8, "threads": 2}


@pytest.mark.parametrize("qtl", [False, True], ids=["genome", "qtl"])
@pytest.mark.parametrize("pca, het", [(0, False), (5, False), (0, True), (5, True)])
def test_prepared_files_feed_prediction_and_genetic_trends(tmp_path, qtl, pca, het):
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
            files = prepared[task["name"]]
            assert {files.phenotype, *files.covariates} <= set(task["file_dep"])
        available.update(task["targets"])

    predictions = {trait: prediction.output_path(scoring / trait) for trait in traits}
    assert set(predictions.values()) <= available
    regressions = trends.genetic_tasks(
        predictions,
        tmp_path / "analysis",
        inputs.phenotype,
        inputs.sample,
        {"height": "morph", "weight": "yield"},
        f1=False,
    )
    available.add(inputs.phenotype)
    for task in regressions:
        assert set(task["file_dep"]) <= available
        available.update(task["targets"])
