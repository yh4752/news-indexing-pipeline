"""RECONSTRUCTED. A single ordered weekday span in a named local week."""

import re
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

from news_rag_reconstruction.natural_dates import DateInterpretation
from news_rag_reconstruction.search_models import DateRange, aware_datetime

_SPAN = re.compile(
    r"(先週|今週|来週)の?([月火水木金土日])曜(?:日)?(?:から|[〜～])([月火水木金土日])曜(?:日)?(?:まで)?"
    r"|(지난\s*주|이번\s*주|다음\s*주)\s*([월화수목금토일])요일(?:부터|[~〜])\s*"
    r"([월화수목금토일])요일(?:까지)?"
)
_OTHER = re.compile(
    r"先週|今週|来週|曜日?|昨日|今日|明日|一昨日|先月|今月|来月|今年|去年|来年|最近|"
    r"지난\s*주|이번\s*주|다음\s*주|요일|어제|오늘|내일|최근|올해|작년|"
    r"\d\s*[年月日時년월일시:/.-]"
)


def weekday_span(query: str, reference: datetime, timezone: str) -> DateInterpretation | None:
    match = _SPAN.search(query)
    if not match or _OTHER.search(query[: match.start()] + " " + query[match.end() :]):
        return None
    if match[1]:
        week = ("先週", "今週", "来週").index(match[1]) - 1
        start, end = ("月火水木金土日".index(match[i]) for i in (2, 3))
    else:
        week = ("지난주", "이번주", "다음주").index("".join(match[4].split())) - 1
        start, end = ("월화수목금토일".index(match[i]) for i in (5, 6))
    if end < start:
        return None
    zone = ZoneInfo(timezone)
    stamp = aware_datetime(reference)
    local = stamp.astimezone(zone).date()
    monday = local + timedelta(days=7 * week - local.weekday())
    first, last = monday + timedelta(days=start), monday + timedelta(days=end)
    dates = DateRange(
        datetime.combine(first, time.min, zone),
        datetime.combine(last + timedelta(days=1), time.min, zone),
    )
    return DateInterpretation("resolved", stamp, timezone, first, last, match[0], dates)
