import json
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any
from unittest.mock import Mock

import pytest

from news_rag_reconstruction.natural_dates import (
    AmbiguousDateError,
    DateInterpretationError,
    resolve_dates,
    search_with_dates,
)
from news_rag_reconstruction.search_models import SearchResult

NOW = datetime(2026, 10, 7, 23, tzinfo=UTC)


class Model:
    def __init__(self, output: str) -> None:
        self.output = output
        self.calls: list[tuple[str, str, Mapping[str, object]]] = []

    def complete(self, system: str, user: str, schema: Mapping[str, object]) -> str:
        self.calls.append((system, user, schema))
        return self.output


def resolved(start: str, end: str, text: str = "어제") -> Model:
    return Model(
        json.dumps(dict(status="resolved", start_date=start, end_date=end, temporal_text=text))
    )


def test_reference_date_uses_korean_clock_and_query_is_data() -> None:
    model = resolved("2026-10-07", "2026-10-07")
    result = resolve_dates(model, "어제 경제 뉴스", NOW, "Asia/Seoul")
    assert result.date_range is not None
    assert result.date_range.start == datetime(2026, 10, 6, 15, tzinfo=UTC)
    assert result.date_range.end == datetime(2026, 10, 7, 15, tzinfo=UTC)
    assert not result.date_range.contains(result.date_range.end)
    assert result.reference_time == NOW
    system, user, schema = model.calls[0]
    assert "2026-10-08" in system and "Thursday" in system
    assert "Asia/Seoul" in system
    assert user == "어제 경제 뉴스"
    assert schema["additionalProperties"] is False


@pytest.mark.parametrize(
    "start,end,expected_end",
    [
        ("2024-02-29", "2024-02-29", "2024-03-01"),
        ("2026-12-31", "2026-12-31", "2027-01-01"),
        ("2026-09-28", "2026-10-04", "2026-10-05"),
    ],
)
def test_calendar_boundaries(start: str, end: str, expected_end: str) -> None:
    dates = resolve_dates(resolved(start, end), "어제 뉴스", NOW, "UTC").date_range
    assert dates is not None
    assert dates.start.isoformat().startswith(start)
    assert dates.end.isoformat().startswith(expected_end)


def test_dst_day_is_not_always_24_hours() -> None:
    dates = resolve_dates(
        resolved("2026-03-08", "2026-03-08"), "어제 뉴스", NOW, "America/New_York"
    ).date_range
    assert dates is not None
    assert (dates.end - dates.start).total_seconds() == 23 * 3600


def test_none_searches_original_query_without_filter() -> None:
    model = Model(
        json.dumps(dict(status="none", start_date=None, end_date=None, temporal_text=None))
    )
    search = Mock(side_effect=lambda request: SearchResult(request.query, request.date_range, ()))
    result = search_with_dates(search, model, "경제 뉴스", 5, NOW, "Asia/Seoul")
    assert result.interpretation.status == "none"
    assert result.search.query == "경제 뉴스"
    assert result.search.date_range is None
    search.assert_called_once()


def test_resolved_search_reuses_exact_range_and_preserves_query() -> None:
    search = Mock(side_effect=lambda request: SearchResult(request.query, request.date_range, ()))
    result = search_with_dates(
        search, resolved("2026-10-07", "2026-10-07"), "어제 경제 뉴스", 3, NOW, "Asia/Seoul"
    )
    request = search.call_args.args[0]
    assert request.query == "어제 경제 뉴스" and request.top_k == 3
    assert request.date_range is result.interpretation.date_range


@pytest.mark.parametrize(
    "output",
    [
        "not json",
        "[]",
        "null",
        "```json\n{}\n```",
        "{}",
        '{"status":"none","status":"none","start_date":null,"end_date":null,"temporal_text":null}',
        json.dumps(dict(status="other", start_date=None, end_date=None, temporal_text=None)),
        json.dumps(
            dict(status="none", start_date=None, end_date=None, temporal_text=None, extra=1)
        ),
        json.dumps(dict(status="none", start_date=None, end_date=None, temporal_text="어제")),
        json.dumps(dict(status="resolved", start_date=None, end_date=None, temporal_text="어제")),
        json.dumps(
            dict(status="ambiguous", start_date="2026-10-07", end_date=None, temporal_text="어제")
        ),
        " " * 8193,
    ],
)
def test_invalid_output_stops_search(output: str) -> None:
    search = Mock()
    with pytest.raises(DateInterpretationError):
        search_with_dates(search, Model(output), "어제 뉴스", 5, NOW, "Asia/Seoul")
    search.assert_not_called()


@pytest.mark.parametrize(
    "start,end,text",
    [
        ("2026-02-29", "2026-03-01", "어제"),
        ("20261007", "2026-10-07", "어제"),
        ("2026-10-07T00:00:00", "2026-10-07", "어제"),
        ("2026-10-08", "2026-10-07", "어제"),
        ("9999-12-31", "9999-12-31", "어제"),
        ("2026-10-07", "2026-10-07", "없는 표현"),
        ("2026-10-07", "2026-10-07", " "),
    ],
)
def test_invalid_calendar_or_ungrounded_expression(start: str, end: str, text: str) -> None:
    with pytest.raises(DateInterpretationError):
        resolve_dates(resolved(start, end, text), "어제 뉴스", NOW, "Asia/Seoul")


def test_ambiguous_stops_search() -> None:
    model = Model(
        json.dumps(dict(status="ambiguous", start_date=None, end_date=None, temporal_text="최근"))
    )
    search = Mock()
    with pytest.raises(AmbiguousDateError):
        search_with_dates(search, model, "최근 뉴스", 5, NOW, "Asia/Seoul")
    search.assert_not_called()


@pytest.mark.parametrize("expression", ["최근", "최근에", "요즘"])
def test_model_cannot_invent_interval_for_bare_recency(expression: str) -> None:
    search = Mock()
    with pytest.raises(AmbiguousDateError):
        search_with_dates(
            search,
            resolved("2026-10-02", "2026-10-08", expression),
            expression + " 경제 뉴스",
            5,
            NOW,
            "Asia/Seoul",
        )
    search.assert_not_called()


@pytest.mark.parametrize(
    "query,text",
    [
        ("최근 뉴스", "최근 뉴스"),
        ("최근의 뉴스", "최근의"),
        ("요즘 경제 뉴스", "요즘 경제"),
    ],
)
def test_recency_guard_uses_query_not_model_expression_width(query: str, text: str) -> None:
    search = Mock()
    with pytest.raises(AmbiguousDateError):
        search_with_dates(
            search, resolved("2026-10-02", "2026-10-08", text), query, 5, NOW, "Asia/Seoul"
        )
    search.assert_not_called()


def test_known_bare_recency_cannot_be_hidden_by_no_date_output() -> None:
    model = Model(
        json.dumps(dict(status="none", start_date=None, end_date=None, temporal_text=None))
    )
    with pytest.raises(AmbiguousDateError):
        resolve_dates(model, "최근 뉴스", NOW, "Asia/Seoul")


@pytest.mark.parametrize(
    "query", ["최근 7일 경제 뉴스", "최근 일주일 경제 뉴스", "최근7일 경제 뉴스"]
)
def test_qualified_recency_is_allowed(query: str) -> None:
    result = resolve_dates(resolved("2026-10-02", "2026-10-08", "최근"), query, NOW, "Asia/Seoul")
    assert result.status == "resolved"


def test_non_temporal_nearest_neighbor_word_does_not_trigger_recency_guard() -> None:
    model = Model(
        json.dumps(dict(status="none", start_date=None, end_date=None, temporal_text=None))
    )
    assert resolve_dates(model, "최근접 이웃 연구 뉴스", NOW, "Asia/Seoul").status == "none"


@pytest.mark.parametrize(
    "query,top_k,now,zone",
    [
        ("", 5, NOW, "Asia/Seoul"),
        ("x" * 4097, 5, NOW, "Asia/Seoul"),
        ("뉴스", True, NOW, "Asia/Seoul"),
        ("뉴스", 101, NOW, "Asia/Seoul"),
        ("뉴스", 5, datetime(2026, 10, 8), "Asia/Seoul"),
        ("뉴스", 5, NOW, "No/Zone"),
    ],
)
def test_bad_input_never_calls_model(query: str, top_k: int, now: datetime, zone: str) -> None:
    model = Model("{}")
    with pytest.raises(ValueError):
        search_with_dates(Mock(), model, query, top_k, now, zone)
    assert not model.calls


def test_model_failure_stops_search() -> None:
    model: Any = Mock()
    model.complete.side_effect = RuntimeError("fixture unavailable")
    search = Mock()
    with pytest.raises(RuntimeError, match="unavailable"):
        search_with_dates(search, model, "어제 뉴스", 5, NOW, "Asia/Seoul")
    search.assert_not_called()


@pytest.mark.parametrize(
    "text,start,end",
    [
        ("지난주 수요일", "2026-10-01", "2026-10-01"),
        ("지난주 수요일", "2026-09-30", "2026-10-01"),
        ("지난주 수요일부터 어제까지", "2026-10-01", "2026-10-09"),
        ("지난 주 수요일부터 어제까지", "2026-09-30", "2026-10-10"),
    ],
)
def test_wrong_relative_weekday_arithmetic_stops_search(text: str, start: str, end: str) -> None:
    search = Mock()
    with pytest.raises(DateInterpretationError, match="calendar anchor"):
        search_with_dates(
            search,
            resolved(start, end, text),
            text + " 기사",
            5,
            datetime.fromisoformat("2026-10-10T15:00:00+09:00"),
            "Asia/Seoul",
        )
    search.assert_not_called()


@pytest.mark.parametrize(
    "reference,start,end,text",
    [
        ("2026-10-10T15:00:00+09:00", "2026-09-30", "2026-09-30", "지난주 수요일"),
        ("2026-10-10T15:00:00+09:00", "2026-09-30", "2026-10-09", "지난 주 수요일부터 어제까지"),
        ("2027-01-01T01:00:00+09:00", "2026-12-23", "2026-12-31", "지난주 수요일부터 어제까지"),
    ],
)
def test_prompt_provides_concrete_weekday_calendar_anchor(
    reference: str, start: str, end: str, text: str
) -> None:
    model = resolved(start, end, text)
    result = resolve_dates(model, text + " 기사", datetime.fromisoformat(reference), "Asia/Seoul")
    assert result.start_date.isoformat() == start if result.start_date else False
    assert "지난주 수요일=" + start in model.calls[0][0]
