import runpy
import sys
import tomllib
from pathlib import Path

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


def load_trend_tasks(config, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(TREND))
    monkeypatch.setattr(workflow, "start_run", lambda *args: (config, tmp_path, {}))
    return runpy.run_path(str(TREND / "dodo.py"))


def test_trend_replot_uses_only_the_saved_summary(tmp_path, monkeypatch):
    config = tomllib.loads((TREND / "config.toml").read_text())
    config["plot"]["summary"] = "results/trend/previous/summary.tsv"
    tasks = load_trend_tasks(config, tmp_path, monkeypatch)
    plot = tasks["task_plot"]()
    assert tasks["ROOT_DIR"] / config["plot"]["summary"] in plot["file_dep"]
    assert not set(plot["file_dep"]).intersection(
        tasks["task_breeding_year"]()["targets"]
    )


def test_trend_clumps_additive_and_dominance_separately(tmp_path, monkeypatch):
    config = tomllib.loads((TREND / "config.toml").read_text())
    config["traits"] = {"YieldPerPlant": 11}
    config["gwas"].update(clump_p1=0.002, clump_p2=0.003, clump_kb=750)
    tasks = load_trend_tasks(config, tmp_path, monkeypatch)
    clumps = list(tasks["task_clump"]())
    assert len({task["targets"][0] for task in clumps}) == 2
    for task, kind in zip(clumps, ("A", "D"), strict=True):
        command = task["actions"][-1]
        assert config["gwas"]["bfile"] in command
        assert f"--clump-p-field P_{kind} " in command
        assert "--clump-p1 0.002 --clump-p2 0.003" in command
        assert "--clump-kb 750 " in command


def test_trend_uses_ncii_genotypes_for_both_qtl_rates_and_genome_het(
    tmp_path, monkeypatch
):
    config = tomllib.loads((TREND / "config.toml").read_text())
    config["ncii"]["bfile"] = str(tmp_path / "pseudo")
    config["gwas"]["bfile"] = str(tmp_path / "ld")
    tasks = load_trend_tasks(config, tmp_path, monkeypatch)
    assert not list(tasks["task_bayesc"]())
    analysis = tasks["task_breeding_year"]()
    counts = tasks["task_heterozygosity"]()
    samples = tasks["task_samples"]()
    pseudo = set(plink.bfile_path(tmp_path / "pseudo"))
    ld = set(plink.bfile_path(tmp_path / "ld"))
    assert pseudo <= set(counts["file_dep"])
    assert pseudo <= set(analysis["file_dep"])
    assert ld.isdisjoint(analysis["file_dep"])
    assert ld <= set(next(tasks["task_clump"]())["file_dep"])
    assert samples["targets"][0] in counts["file_dep"]
    assert counts["targets"][0] in analysis["file_dep"]
    for panel in ("WA", "TL"):
        path = tasks["ROOT_DIR"] / config["ncii"][panel]
        assert path in analysis["file_dep"]
        assert path in samples["file_dep"]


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


def test_trend_optional_bayesc_trains_and_scores_within_ncii(tmp_path, monkeypatch):
    config = tomllib.loads((TREND / "config.toml").read_text())
    config["bayesc"]["enabled"] = True
    tasks = load_trend_tasks(config, tmp_path, monkeypatch)
    assert tasks["DOIT_CONFIG"]["default_tasks"] == ["plot"]
    root = tasks["ROOT_DIR"]
    samples = tasks["task_samples"]()["targets"][0]
    models = {task["name"]: task for task in tasks["task_bayesc"]()}
    analysis = tasks["task_breeding_year"]()
    assert "PanicleNeckLength" not in tasks["TRAITS"]
    assert len(tasks["TRAITS"]) == 9
    for trait in tasks["TRAITS"]:
        inputs = models[f"intersect_sample_{trait}"]["file_dep"]
        assert samples in inputs
        assert (root / config["ncii"]["bfile"]).with_suffix(".fam") in inputs
        train = models[f"train_{trait}"]
        command = train["actions"][-1]
        assert not {"--fixed", "--random"}.intersection(command)
        assert command[command.index("--gm") + 1] == "NC"
        assert command[command.index("--seed") + 1] == str(config["bayesc"]["seed"])
        assert tmp_path / "bayesc" / trait / "pruned.bed" in train["file_dep"]
        extract = models[f"extract_genome_{trait}"]
        assert samples in extract["file_dep"]
        assert set(plink.bfile_path(tasks["BFILE"])) <= set(extract["file_dep"])
        trait_dir = tmp_path / "bayesc" / trait
        for file in ("genome.bed", "mcmc.draws.csc", "mcmc.effect", "mcmc.lut"):
            assert trait_dir / file in analysis["file_dep"]
            assert trait_dir / file in train["targets"] + extract["targets"]
        assert set(models[f"predict_{trait}"]["targets"]) <= set(analysis["file_dep"])
    assert set(analysis["targets"]) & set(tasks["task_plot"]()["file_dep"]) == {
        tmp_path / "summary.tsv"
    }


def test_mean_decomposition_fits_both_models_only_in_cv(tmp_path, monkeypatch):
    pipeline = TREND.parent / "mean_decomposition"
    config = tomllib.loads((pipeline / "config.toml").read_text())
    config["traits"] = {"YieldPerPlant": 11}
    config["params"].update(folds=2, repeats=1)
    monkeypatch.syspath_prepend(str(pipeline))
    monkeypatch.delitem(sys.modules, "plot", raising=False)
    monkeypatch.setattr(workflow, "start_run", lambda *args: (config, tmp_path, {}))
    tasks = runpy.run_path(str(pipeline / "dodo.py"))
    full = list(tasks["task_full_model"]())
    assert [t["basename"] for t in full if t["basename"].startswith("full_train")] == [
        "full_train"
    ]
    cv = list(tasks["task_cross_validation"]())
    evaluation = next(tasks["task_heterosis"]())
    for fold in (1, 2):
        group = {
            t["basename"]: t
            for t in cv
            if t["name"] == f"repeat_1_fold_{fold}_YieldPerPlant"
        }
        assert group["train"]["file_dep"] == group["train_A_only"]["file_dep"]
        assert set(group["train"]["targets"]).isdisjoint(
            group["train_A_only"]["targets"]
        )
        for mode, suffix in (("A", "_A_only"), ("AD", "")):
            train = group[f"train{suffix}"]
            cmd = train["actions"][-1]
            assert cmd[cmd.index("--mode") + 1] == mode
            score = group[f"predict{suffix}"]
            prefix = Path(cmd[cmd.index("--out") + 1])
            assert prefix.with_suffix(".lut") in score["file_dep"]
            assert prefix.with_suffix(".effect") in score["file_dep"]
            assert score["targets"][0] in evaluation["file_dep"]
