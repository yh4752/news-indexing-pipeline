"""Run the public search code with private, frozen parser outputs. No LLM or writes."""

import argparse
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from news_rag_reconstruction.comparison import QueryFrame, retrieve
from news_rag_reconstruction.japanese_headlines import HeadlinePlan
from news_rag_reconstruction.natural_dates import resolve_dates
from news_rag_reconstruction.search_local import LocalSearchConfig, open_local_search
from news_rag_reconstruction.search_models import SearchRequest
from news_rag_reconstruction.week_ranges import weekday_span


@dataclass
class FrozenDate:
    raw: str | None

    def complete(self, system, user, schema):
        if self.raw is None:
            raise ValueError("missing date model response")
        return self.raw


def run(config, cases):
    rows = []
    with open_local_search(config) as service:
        for case in cases:
            stamp = datetime.fromisoformat(case["reference"])
            query = case["query"]
            zone = "Asia/Seoul"
            dates = weekday_span(query, stamp, zone) or resolve_dates(
                FrozenDate(case["dates"]), query, stamp, zone
            )
            request = SearchRequest(query, 10, dates.date_range)
            plan = HeadlinePlan.model_validate(case["plan"])
            frame = QueryFrame.project(plan, dates.temporal_text)
            result = {"key": case["key"]}
            for mode in ("plain", "baseline", "enhanced"):
                items = retrieve(service, request, plan, mode, frame).articles
                result[mode] = [item.article.article_id for item in items]
            # Only scoring sees relevance labels. Give IDs query-local aliases in the export.
            gold = case["gold"]
            names = {}
            for mode in ("plain", "baseline", "enhanced", "gold"):
                ids = gold if mode == "gold" else result[mode]
                result[mode] = (
                    None if ids is None else [names.setdefault(i, len(names)) for i in ids]
                )
            rows.append(result)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("cases", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rows = run(
        LocalSearchConfig.from_dict(json.loads(args.config.read_text())),
        json.loads(args.cases.read_text()),
    )
    with args.output.open("x") as f:
        for row in rows:
            print(json.dumps(row, separators=(",", ":")), file=f)
