import importlib.util
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("airflow.sdk")

from airflow.providers.docker.operators.docker import DockerOperator
from airflow.timetables.base import TimeRestriction
from airflow.timetables.trigger import CronTriggerTimetable
from pendulum import datetime

from news_rag_reconstruction.airflow_dag import create_dag
from news_rag_reconstruction.orchestration import DagConfig


def config() -> dict[str, Any]:
    return {
        "dag_id": "fixture_v1",
        "task_id": "index_source",
        "hours": [9, 21],
        "minute": 0,
        "timezone": "Asia/Seoul",
        "start_date": "2026-10-08T00:00:00+09:00",
        "image": "news-rag-worker:test",
        "docker_url": "unix:///var/run/docker.sock",
        "network": "fixture_network",
        "job_config_host": "/fixture/job.json",
        "model_cache_host": "/fixture/cache",
        "retries": 1,
        "retry_delay_seconds": 300,
        "execution_timeout_seconds": 600,
        "docker_timeout_seconds": 30,
        "catchup": False,
        "max_active_runs": 1,
    }


def test_actual_sdk_dag_has_one_docker_task_and_two_timezone_slots() -> None:
    dag = create_dag(DagConfig.from_dict(config()))
    assert len(dag.tasks) == 1
    task = dag.tasks[0]
    assert isinstance(task, DockerOperator)
    assert dag.timezone.name == "Asia/Seoul"
    assert dag.catchup is False and dag.max_active_runs == 1
    assert dag.is_paused_upon_creation is True
    assert task.command == ["--config", "/config/job.json"]
    assert task.network_mode == "fixture_network"
    assert task.mount_tmp_dir is False and task.container_name is None
    assert task.auto_remove == "force"
    assert task.retries == 1 and task.retry_delay == timedelta(seconds=300)
    assert task.execution_timeout == timedelta(seconds=600)
    assert task.mounts[0]["ReadOnly"] is True
    # Use catchup=True only to inspect a fixed fixture date independently of wall clock.
    restriction = TimeRestriction(
        earliest=datetime(2026, 10, 8, tz="Asia/Seoul"), latest=None, catchup=True
    )
    assert isinstance(dag.timetable, CronTriggerTimetable)
    first = dag.timetable.next_dagrun_info(
        last_automated_data_interval=None, restriction=restriction
    )
    assert first is not None
    second = dag.timetable.next_dagrun_info(
        last_automated_data_interval=first.data_interval, restriction=restriction
    )
    assert second is not None
    assert first.run_after.in_timezone("Asia/Seoul").hour == 9
    assert second.run_after.in_timezone("Asia/Seoul").hour == 21


def test_unconfigured_dag_import_registers_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NEWS_RAG_DAG_CONFIG", raising=False)
    path = Path(__file__).parents[1] / "dags/news_v1.py"
    spec = importlib.util.spec_from_file_location("fixture_dag", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert not hasattr(module, "dag")
