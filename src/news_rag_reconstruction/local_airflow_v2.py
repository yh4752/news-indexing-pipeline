"""RECONSTRUCTED isolated v2 Airflow launcher; Source collection remains an upstream concern."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from news_rag_reconstruction.local_airflow import prepare_runtime, runtime_environment
from news_rag_reconstruction.orchestration import DagConfig


def prepare_v2_runtime(runtime: Path, dags: Path, config: DagConfig, port: int) -> dict[str, str]:
    if config.interval_minutes != 10:
        raise ValueError("v2 runtime requires the explicit 10-minute configuration")
    env = prepare_runtime(runtime / "v2-airflow", dags, config, port)
    env["NEWS_RAG_V2_DAG_CONFIG"] = env.pop("NEWS_RAG_DAG_CONFIG")
    return env


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--docker-url", required=True)
    parser.add_argument("--port", type=int, default=28682)
    parser.add_argument("--test", action="store_true", help="Run a manual DAG test and exit")
    args = parser.parse_args()
    root = args.workspace.resolve()
    job = root / "configs/local-indexing-v2.json"
    cache = root / "evidence/private/local-runtime/models"
    if not job.is_file() or not cache.is_dir():
        raise ValueError("v2 job configuration and prewarmed model cache are required")
    config = DagConfig(
        dag_id="reconstructed_v2_indexing",
        task_id="index_new_articles",
        hours=(),
        minute=0,
        timezone="Asia/Seoul",
        start_date="2026-10-10T00:00:00+09:00",
        image="news-rag-worker:jp-public-v2",
        docker_url=args.docker_url,
        network="news-search-public-demo_default",
        job_config_host=str(job),
        model_cache_host=str(cache),
        retries=1,
        retry_delay_seconds=60,
        execution_timeout_seconds=600,
        docker_timeout_seconds=30,
        catchup=False,
        max_active_runs=1,
        interval_minutes=10,
        state_volume="news-search-public-demo_state",
    )
    overrides = prepare_v2_runtime(
        root / "evidence/private/local-runtime", root / "dags", config, args.port
    )
    env = runtime_environment(overrides, os.environ)
    env.pop("NEWS_RAG_DAG_CONFIG", None)
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    if args.test:
        airflow = [sys.executable, "-m", "airflow"]
        subprocess.run([*airflow, "db", "migrate"], env=env, check=True)
        subprocess.run([*airflow, "dags", "test", config.dag_id], env=env, check=True)
        return
    try:
        subprocess.run([sys.executable, "-m", "airflow", "standalone"], env=env, check=True)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
