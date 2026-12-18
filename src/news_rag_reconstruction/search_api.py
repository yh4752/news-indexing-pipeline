"""RECONSTRUCTED loopback retrieval API. No outbound LLM by default."""

import argparse
import json
import os
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from news_rag_reconstruction.adapters.date_http import ChatDateConfig, HttpDateModel
from news_rag_reconstruction.balanced_headlines import _GUIDANCE
from news_rag_reconstruction.comparison import Mode, QueryFrame, retrieve
from news_rag_reconstruction.japanese_headlines import _PROMPT, HeadlinePlan
from news_rag_reconstruction.natural_dates import DateModel, parse_json_object, resolve_dates
from news_rag_reconstruction.search import HybridSearchService
from news_rag_reconstruction.search_local import LocalSearchConfig, open_local_search
from news_rag_reconstruction.search_models import SearchRequest, SearchResult
from news_rag_reconstruction.week_ranges import weekday_span

EXAMPLE = "昨日の国土交通省の報道発表を教えて"


class SearchBody(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    query: str = Field(min_length=1, max_length=4096)
    mode: Mode = "baseline"
    top_k: int = Field(default=10, ge=1, le=100)


class SampleModel:
    """Two deterministic parser responses for the synthetic Docker exercise only."""

    def complete(self, system: str, user: str, schema: Mapping[str, object]) -> str:
        if user != EXAMPLE:
            raise ValueError("fixture query required")
        if schema.get("title") == "HeadlinePlan":
            return json.dumps({"sources": ["MLIT"], "entities": [], "groups": []})
        return json.dumps(
            dict(
                status="resolved",
                start_date="2026-12-15",
                end_date="2026-12-15",
                temporal_text="昨日",
            )
        )


def create_app(
    service: HybridSearchService, model: DateModel, clock: Callable[[], datetime]
) -> FastAPI:
    app = FastAPI(title="RECONSTRUCTED · Japanese news retrieval")
    lock = Lock()

    @app.post("/v1/search")
    def search(body: SearchBody) -> SearchResult:
        if isinstance(model, SampleModel) and body.query != EXAMPLE:
            raise HTTPException(422, detail=f"Fixture mode only supports: {EXAMPLE}")
        with lock:
            stamp = clock()
            zone = "Asia/Seoul"
            dates = weekday_span(body.query, stamp, zone) or resolve_dates(
                model, body.query, stamp, zone
            )
            request = SearchRequest(body.query, body.top_k, dates.date_range)
            raw = model.complete(_PROMPT + _GUIDANCE, body.query, HeadlinePlan.model_json_schema())
            plan = HeadlinePlan.model_validate(parse_json_object(raw))
            return retrieve(
                service, request, plan, body.mode, QueryFrame.project(plan, dates.temporal_text)
            )

    return app


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/local-search-v2.json"))
    p.add_argument("--llm-config", type=Path, help="Opt in to sending questions to this endpoint")
    args = p.parse_args()
    config = LocalSearchConfig.from_dict(json.loads(args.config.read_text()))
    with ExitStack() as stack:
        service = stack.enter_context(open_local_search(config))
        if args.llm_config:
            cfg = ChatDateConfig.from_dict(json.loads(args.llm_config.read_text()))
            client = stack.enter_context(httpx.Client(trust_env=False, follow_redirects=False))
            key = os.environ[cfg.api_key_env] if cfg.api_key_env else None
            if key and not cfg.endpoint.startswith("https://"):
                raise ValueError("an API key requires HTTPS")
            model = HttpDateModel(client, cfg, key)
            app = create_app(service, model, lambda: datetime.now(UTC))
        else:
            app = create_app(
                service, SampleModel(), lambda: datetime.fromisoformat("2026-12-16T12:00:00+09:00")
            )
        uvicorn.run(app, host="127.0.0.1", port=29680)


if __name__ == "__main__":
    main()
