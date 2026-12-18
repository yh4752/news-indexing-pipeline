"""RECONSTRUCTED local-only Airflow standalone launcher with explicit schedule inputs."""

import json
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

from news_rag_reconstruction.orchestration import DagConfig


def prepare_runtime(runtime: Path, dags: Path, config: DagConfig, port: int) -> dict[str, str]:
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("port must be in 1..65535")
    runtime = runtime.resolve()
    runtime.mkdir(parents=True, exist_ok=True)
    home = runtime / "airflow"
    home.mkdir(exist_ok=True)
    config_path = runtime / "airflow-dag.json"
    config_path.write_text(json.dumps(asdict(config), indent=2) + "\n")
    return {
        "AIRFLOW_HOME": str(home),
        "AIRFLOW_CONFIG": str(home / "airflow.cfg"),
        "AIRFLOW__DATABASE__SQL_ALCHEMY_CONN": f"sqlite:///{home / 'airflow.db'}",
        "AIRFLOW__CORE__DAGS_FOLDER": str(dags.resolve()),
        "NEWS_RAG_DAG_CONFIG": str(config_path),
        "AIRFLOW__API__HOST": "127.0.0.1",
        "AIRFLOW__API__PORT": str(port),
        "AIRFLOW__API__BASE_URL": f"http://127.0.0.1:{port}",
        "AIRFLOW__CORE__EXECUTION_API_SERVER_URL": f"http://127.0.0.1:{port}/execution/",
        "AIRFLOW__CORE__LOAD_EXAMPLES": "False",
        "AIRFLOW__CORE__PARALLELISM": "2",
        "AIRFLOW__API__WORKERS": "1",
        "AIRFLOW__DAG_PROCESSOR__REFRESH_INTERVAL": "10",
        "AIRFLOW__DAG_PROCESSOR__MIN_FILE_PROCESS_INTERVAL": "10",
        "AIRFLOW__LOGGING__LOGGING_LEVEL": "INFO",
    }


def runtime_environment(
    overrides: Mapping[str, str], inherited: Mapping[str, str]
) -> dict[str, str]:
    """Exclude ambient Airflow configs/connections, including command/secret variants."""
    return {
        **{key: value for key, value in inherited.items() if not key.startswith("AIRFLOW_")},
        **overrides,
    }
