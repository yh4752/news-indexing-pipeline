"""RECONSTRUCTED explicit v1 schedule/container settings; no historical defaults."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


@dataclass(frozen=True, slots=True)
class DagConfig:
    dag_id: str
    task_id: str
    hours: tuple[int, ...]
    minute: int
    timezone: str
    start_date: str
    image: str
    docker_url: str
    network: str
    job_config_host: str
    model_cache_host: str
    retries: int
    retry_delay_seconds: int
    execution_timeout_seconds: int
    docker_timeout_seconds: int
    catchup: bool
    max_active_runs: int
    interval_minutes: int | None = None
    state_volume: str | None = None

    def __post_init__(self) -> None:
        if self.interval_minutes is not None:
            if (
                type(self.interval_minutes) is not int
                or self.interval_minutes != 10
                or self.hours
                or self.minute != 0
                or not isinstance(self.state_volume, str)
                or not self.state_volume.strip()
                or self.max_active_runs != 1
                or self.catchup is not False
            ):
                raise ValueError(
                    "v2 requires 10-minute schedule, state volume, "
                    "no hours/catchup and one active run"
                )
        elif self.state_volume is not None:
            raise ValueError("state_volume is only supported with the v2 interval schedule")
        elif (
            len(self.hours) != 2
            or len(set(self.hours)) != 2
            or any(type(hour) is not int or not 0 <= hour <= 23 for hour in self.hours)
        ):
            raise ValueError("hours must contain exactly two different hours in 0..23")
        if type(self.minute) is not int or not 0 <= self.minute <= 59:
            raise ValueError("minute must be in 0..59")
        for key in (
            "dag_id",
            "task_id",
            "timezone",
            "start_date",
            "image",
            "docker_url",
            "network",
            "job_config_host",
            "model_cache_host",
        ):
            value = getattr(self, key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{key} must be a nonempty string")
        try:
            ZoneInfo(self.timezone)
        except ZoneInfoNotFoundError as error:
            raise ValueError("timezone must be a known IANA zone") from error
        if datetime.fromisoformat(self.start_date).utcoffset() is None:
            raise ValueError("start_date must be timezone-aware")
        for key in (
            "retries",
            "retry_delay_seconds",
            "execution_timeout_seconds",
            "docker_timeout_seconds",
            "max_active_runs",
        ):
            value = getattr(self, key)
            lower = 0 if key in {"retries", "retry_delay_seconds"} else 1
            if type(value) is not int or value < lower:
                raise ValueError(f"{key} must be an integer >= {lower}")
        if type(self.catchup) is not bool:
            raise ValueError("catchup must be a boolean")
        if (
            not Path(self.job_config_host).is_absolute()
            or not Path(self.model_cache_host).is_absolute()
        ):
            raise ValueError("Docker bind sources must be absolute host paths")

    @property
    def cron(self) -> str:
        if self.interval_minutes is not None:
            return f"*/{self.interval_minutes} * * * *"
        return f"{self.minute} {','.join(str(hour) for hour in sorted(self.hours))} * * *"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DagConfig":
        values = dict(data)
        hours = values.pop("hours")
        if not isinstance(hours, (list, tuple)):
            raise ValueError("hours must be a list of two integers")
        return cls(**values, hours=tuple(hours))
