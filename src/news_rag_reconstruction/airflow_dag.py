"""RECONSTRUCTED one-DockerOperator DAG; import does not connect to external services."""

from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from airflow.providers.docker.operators.docker import DockerOperator
from airflow.sdk import DAG
from airflow.timetables.trigger import CronTriggerTimetable
from docker.types import Mount

from news_rag_reconstruction.orchestration import DagConfig


def create_dag(config: DagConfig) -> DAG:
    zone = ZoneInfo(config.timezone)
    v2 = config.interval_minutes is not None
    mounts: list[Mount | dict[Any, Any]] = [
        Mount(
            target="/config/job.json", source=config.job_config_host, type="bind", read_only=True
        ),
        Mount(target="/model-cache", source=config.model_cache_host, type="bind", read_only=v2),
    ]
    if v2:
        mounts.append(Mount(target="/state", source=config.state_volume, type="volume"))
    with DAG(
        dag_id=config.dag_id,
        description=f"RECONSTRUCTED {'v2 incremental' if v2 else 'v1 batch'} Source indexing",
        start_date=datetime.fromisoformat(config.start_date).astimezone(zone),
        schedule=CronTriggerTimetable(config.cron, timezone=config.timezone),
        catchup=config.catchup,
        max_active_runs=config.max_active_runs,
        is_paused_upon_creation=True,
        tags=["RECONSTRUCTED", "v2-indexing" if v2 else "v1-indexing"],
    ) as dag:
        DockerOperator(
            task_id=config.task_id,
            image=config.image,
            entrypoint=["/app/.venv/bin/python", "-m", "news_rag_reconstruction.index_v2"]
            if v2
            else None,
            command=["--config", "/config/job.json", "--state-dir", "/state/worker"]
            if v2
            else ["--config", "/config/job.json"],
            docker_url=config.docker_url,
            api_version="auto",
            network_mode=config.network,
            mount_tmp_dir=False,
            mounts=mounts,
            auto_remove="force",
            retries=config.retries,
            retry_delay=timedelta(seconds=config.retry_delay_seconds),
            execution_timeout=timedelta(seconds=config.execution_timeout_seconds),
            timeout=config.docker_timeout_seconds,
            mem_limit="1g",
            cpus=2,
            do_xcom_push=False,
        )
    return dag
