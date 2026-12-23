import tomllib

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
