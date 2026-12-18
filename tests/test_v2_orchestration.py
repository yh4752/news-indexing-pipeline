from pathlib import Path

import pytest

from news_rag_reconstruction.orchestration import DagConfig


def v2_config() -> DagConfig:
    return DagConfig(
        dag_id="fixture_v2",
        task_id="index_new_articles",
        hours=(),
        minute=0,
        timezone="Asia/Seoul",
        start_date="2026-10-10T00:00:00+09:00",
        image="news-rag-worker:v2-local",
        docker_url="unix:///fixture.sock",
        network="fixture",
        job_config_host="/fixture/job.json",
        model_cache_host="/fixture/cache",
        retries=1,
        retry_delay_seconds=60,
        execution_timeout_seconds=600,
        docker_timeout_seconds=30,
        catchup=False,
        max_active_runs=1,
        interval_minutes=10,
        state_volume="fixture_v2_state",
    )


def test_v2_schedule_and_state_are_explicit() -> None:
    config = v2_config()
    assert config.cron == "*/10 * * * *"
    from dataclasses import asdict, replace

    assert DagConfig.from_dict(asdict(config)) == config
    for values in (
        {"state_volume": None},
        {"hours": (9, 21)},
        {"max_active_runs": 2},
        {"interval_minutes": 7},
        {"catchup": True},
    ):
        with pytest.raises(ValueError):
            replace(config, **values)


def test_actual_v2_single_task_and_ten_minute_timetable() -> None:
    pytest.importorskip("airflow.sdk")
    from airflow.providers.docker.operators.docker import DockerOperator
    from airflow.timetables.base import TimeRestriction
    from airflow.timetables.trigger import CronTriggerTimetable
    from pendulum import datetime

    from news_rag_reconstruction.airflow_dag import create_dag

    dag = create_dag(v2_config())
    assert len(dag.tasks) == 1
    task = dag.tasks[0]
    assert isinstance(task, DockerOperator)
    assert task.entrypoint == ["/app/.venv/bin/python", "-m", "news_rag_reconstruction.index_v2"]
    assert task.command == ["--config", "/config/job.json", "--state-dir", "/state/worker"]
    assert task.mounts[-1]["Type"] == "volume"
    assert task.mounts[-1]["Source"] == "fixture_v2_state"
    assert task.mounts[-1]["ReadOnly"] is False
    assert task.mounts[1]["ReadOnly"] is True
    restriction = TimeRestriction(
        earliest=datetime(2026, 10, 10, tz="Asia/Seoul"), latest=None, catchup=True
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
    assert (second.run_after - first.run_after).total_seconds() == 600


def test_unconfigured_v2_import_has_no_dag(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("airflow.sdk")
    import runpy

    monkeypatch.delenv("NEWS_RAG_V2_DAG_CONFIG", raising=False)
    namespace = runpy.run_path(str(Path(__file__).parents[1] / "dags/news_v2.py"))
    assert "dag" not in namespace


def test_v2_runtime_is_isolated_and_registers_only_v2(tmp_path: Path) -> None:
    from news_rag_reconstruction.local_airflow_v2 import prepare_v2_runtime

    env = prepare_v2_runtime(tmp_path, tmp_path / "dags", v2_config(), 18082)
    assert "NEWS_RAG_DAG_CONFIG" not in env
    assert Path(env["NEWS_RAG_V2_DAG_CONFIG"]).is_file()
    assert "v2-airflow" in env["AIRFLOW_HOME"]
    assert env["AIRFLOW__API__PORT"] == "18082"
