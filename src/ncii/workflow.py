import tomllib
from datetime import datetime
from pathlib import Path
from typing import Any

__all__ = ["start_run"]


def start_run(
    dodo: str, config_name: str = "config.toml"
) -> tuple[dict[str, Any], Path, dict[str, Any]]:
    workflow = Path(dodo).resolve().parent
    pipeline = next(parent for parent in workflow.parents if parent.name == "pipeline")
    source = (workflow / config_name).read_bytes()
    config = tomllib.loads(source.decode("utf-8"))

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out_dir = pipeline.parent / "results" / workflow.relative_to(pipeline) / run_id
    out_dir.mkdir(parents=True)
    (out_dir / "config.toml").write_bytes(source)
    print(f"Results: {out_dir}")

    resources = config["resources"]
    doit_config = {
        "dep_file": str(out_dir / ".doit.db"),
        "num_process": max(1, resources["total_cores"] // resources["threads"]),
        "par_type": "thread",
        "check_file_uptodate": "timestamp",
    }
    return config, out_dir, doit_config
