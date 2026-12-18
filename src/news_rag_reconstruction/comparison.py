"""RECONSTRUCTED controlled comparison on one shared analysis, with no gold labels."""

from dataclasses import dataclass, replace
from typing import Literal

from news_rag_reconstruction.adapters.search_elasticsearch import ElasticsearchSearch
from news_rag_reconstruction.balanced_headlines import BalancedHeadlineSearch
from news_rag_reconstruction.japanese_headlines import HeadlinePlan
from news_rag_reconstruction.search import HybridSearchService
from news_rag_reconstruction.search_models import SearchRequest, SearchResult

Mode = Literal["plain", "baseline", "enhanced"]


@dataclass(frozen=True)
class QueryFrame:
    """Functional projection. Untyped aliases stay untyped; do not guess a person's role."""

    role: str | None
    subject_org: str | None
    time_hint: str | None
    person_hint: str | None
    topic_keywords: tuple[str, ...]
    candidate_entities: tuple[str, ...]

    @classmethod
    def project(cls, plan: HeadlinePlan, temporal_text: str | None) -> "QueryFrame":
        return cls(
            role=None,
            subject_org=None,
            time_hint=temporal_text,
            person_hint=None,
            topic_keywords=tuple(t for g in plan.groups for t in g),
            candidate_entities=tuple(t for g in plan.entities for t in g),
        )

    def hints(self) -> tuple[str, ...]:
        terms = (
            self.role,
            self.subject_org,
            self.person_hint,
            *self.candidate_entities,
            *self.topic_keywords,
        )
        return tuple(dict.fromkeys(t.strip() for t in terms if t and t.strip()))[:64]


def retrieve(
    service: HybridSearchService,
    request: SearchRequest,
    plan: HeadlinePlan,
    mode: Mode,
    frame: QueryFrame,
) -> SearchResult:
    if mode == "plain":
        return service.search(request)
    if not isinstance(service.lexical, ElasticsearchSearch):
        raise TypeError("comparison requires the Elasticsearch adapter")
    boosted = replace(service, lexical=replace(service.lexical, hints=frame.hints()))
    if mode == "baseline":
        return boosted.search(request)
    if mode != "enhanced":
        raise ValueError("unknown search mode")
    return BalancedHeadlineSearch(boosted.search, None).search_plan(request, plan)
