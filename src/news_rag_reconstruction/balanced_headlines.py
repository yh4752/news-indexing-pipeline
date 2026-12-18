"""RECONSTRUCTED. Preserve exact hits and recover only corroborated Japanese headlines."""

import re
from collections.abc import Callable
from dataclasses import dataclass, replace

from news_rag_reconstruction.japanese_headlines import (
    _PROMPT,
    _PUBLISHERS,
    HeadlinePlan,
    normalize,
    topic_matches,
)
from news_rag_reconstruction.natural_dates import DateModel, parse_json_object
from news_rag_reconstruction.search_models import SearchArticle, SearchRequest, SearchResult

_GUIDANCE = """
追加規則：発信元と題材は区別し、指定された発信元をentitiesに重複させない。
事件の場所として指定された国・都市、固有の対象は省略せず別々のentitiesにする。
地名は行政接尾辞なしの別称も含める。複数国の複合略称は一つの表現としても残す。
一般的な状況説明、続報や経緯を尋ねる表現を必須条件にしない。
複合語には短い言い換えを加える。逆の意味を含む上位語に広げない。
"""
# Opposed states should not be accepted on the strength of a shared topic alone.
_DIRECTIONS = (
    (("黒字", "흑자"), ("赤字", "적자")),
    (("利上げ", "금리인상"), ("利下げ", "금리인하")),
    (("値上げ", "가격인상"), ("値下げ", "가격인하")),
    (("増税", "증세"), ("減税", "감세")),
    (("可決", "가결"), ("否決", "부결")),
    (("優勝", "우승"), ("敗退", "탈락")),
)
_PLACE = re.compile(
    r"(?:^|[はがをにとやの、\s])([一-龯]{2,5})(?:市|区|町|村|県|府|都)(?=で|の|に|内|から)"
)
_TOKEN = re.compile(r"[一-龯]{2,}|[ァ-ヿ]{3,}|[a-z]{2,}")


def constraints(query: str) -> list[tuple[str, ...]]:
    text = normalize(query)
    required: list[tuple[str, ...]] = [(m[1],) for m in _PLACE.finditer(query)]
    for left, right in _DIRECTIONS:
        positive = any(t in text for t in left)
        negative = any(t in text for t in right)
        if positive != negative:
            required.append(left if positive else right)
    return required


def compound(text: str, word: str) -> bool:
    """Permit a short modifier or particle between two substantial parts of a term."""
    if not 4 <= len(word) <= 24:
        return False
    for i in range(2, len(word) - 1):
        pos = text.find(word[:i])
        if pos >= 0 and text.find(word[i:], pos + i, pos + len(word) + 3) >= 0:
            return True
    return False


def corroborated(
    plan: HeadlinePlan,
    text: str,
    question: str,
    tokens: set[str],
    ranks: list[tuple[int, SearchArticle]],
) -> bool:
    # A partial term alone, vector similarity alone or an unrelated name cannot rescue a hit.
    joint = any(
        v.ranking.bm25_rank is not None
        and v.ranking.dense_rank is not None
        and v.ranking.bm25_rank <= 10
        and v.ranking.dense_rank <= 10
        for _, v in ranks
    )
    leading = any(rank <= 5 for rank, _ in ranks)
    if not (joint or leading):
        return False
    entities = [[normalize(t) for t in group] for group in plan.entities]
    groups = [[normalize(t) for t in group] for group in plan.groups]
    matched = [max((len(t) for t in g if t in text), default=0) for g in entities]
    direct = [t for t in tokens if t in text]
    # A joint abbreviation in both the question and the headline can stand for
    # separately expanded entities. Never accept a lone mentioned person as a pair.
    if not all(matched):
        if len(entities) > 1:
            return (
                len(entities) == 2
                and joint
                and any(
                    len(t) >= 4
                    and t in question
                    and t in text
                    and any(t.startswith(w[0]) for w in entities[0])
                    and any(t[1] == w[0] for w in entities[1])
                    for g in groups
                    for t in g
                )
            )
        return joint and any(compound(text, t) for t in entities[0]) and bool(direct)
    supported = sum(any(topic_matches(text, t) or compound(text, t) for t in g) for g in groups)
    if entities:
        if supported and (joint or min(matched) >= 2):
            return True
        # Only trust a single rare name without an explicit event on a leading result.
        return leading and (
            joint
            or (
                min(matched) >= 3
                and any(
                    v.ranking.bm25_rank is not None and v.ranking.bm25_rank <= 5 for _, v in ranks
                )
            )
        )
    if not supported or not joint:
        return False
    if supported == len(groups) or supported >= 2:
        return True
    # Two independent surface clues, not just one generic place or term.
    return len(direct) >= 2 and sum(map(len, direct)) >= 4


def kana(text: str) -> str:
    """Compare Japanese sound spellings without changing the stored title."""
    return "".join(chr(ord(ch) + 96) if "ぁ" <= ch <= "ゖ" else ch for ch in text)


def fold_terms(plan: HeadlinePlan) -> HeadlinePlan:
    # Normalize before kana folding so mixed-kanji spellings are still recognized.
    # The model's list length was checked on ingress. Internal, trusted expansion
    # may add terms beyond that input cap. Copy only the normalized string lists.
    return plan.model_copy(
        update={
            "entities": [[kana(normalize(t)) for t in g] for g in plan.entities],
            "groups": [[kana(normalize(t)) for t in g] for g in plan.groups],
        }
    )


def strong_overlap(plan: HeadlinePlan, text: str, ranks: list[tuple[int, SearchArticle]]) -> bool:
    """Rescue partial compounds with support from both distinct retrieval channels."""
    if plan.entities or not plan.groups:
        return False
    # A single common two-character fragment cannot support an answer.
    if not any(
        v.ranking.bm25_rank is not None
        and v.ranking.bm25_rank <= 3
        and v.ranking.dense_rank is not None
        and v.ranking.dense_rank <= 3
        for _, v in ranks
    ):
        return False
    fragments = {
        t[i : i + 2]
        for group in plan.groups
        for t in group
        for i in range(len(t) - 1)
        if t[i : i + 2] in text
    }
    return len(fragments) >= 3


@dataclass(frozen=True)
class BalancedHeadlineSearch:
    search_candidates: Callable[[SearchRequest], SearchResult]
    model: DateModel | None
    compact: bool = False

    def search(self, request: SearchRequest) -> SearchResult:
        if self.model is None:
            raise ValueError("supply a model or use search_plan")
        raw = self.model.complete(
            _PROMPT if self.compact else _PROMPT + _GUIDANCE,
            request.query,
            HeadlinePlan.model_json_schema(),
        )
        return self.search_plan(request, HeadlinePlan.model_validate(parse_json_object(raw)))

    def search_plan(self, request: SearchRequest, frame: HeadlinePlan) -> SearchResult:
        # Refinement mutates groups. Do not change the caller's frozen analysis.
        plan = frame.model_copy(deep=True)
        plan.refine(request.query)
        aliases = {normalize(t) for s in plan.sources for t in _PUBLISHERS[s]}
        plan.entities = [g for g in plan.entities if not any(normalize(t) in aliases for t in g)]
        if not (plan.entities or plan.groups or plan.sources):
            return self.search_candidates(request)
        terms = dict.fromkeys(t for g in plan.entities + plan.groups for t in g)
        expanded = " ".join(terms) or request.query
        if len(expanded) > 4096:
            raise ValueError("expanded query exceeds the request limit")
        first = self.search_candidates(replace(request, query=expanded, top_k=100))
        batches = [first]
        if terms and expanded != request.query:
            batches.append(self.search_candidates(replace(request, top_k=100)))
        pool: dict[str, list[tuple[int, SearchArticle]]] = {}
        for batch in batches:
            for rank, item in enumerate(batch.articles, 1):
                pool.setdefault(item.article.article_id, []).append((rank, item))
        if self.compact:
            plan = fold_terms(plan)
        question = normalize(request.query)
        tokens = set(_TOKEN.findall(request.query.casefold()))
        anchors = {t for t in map(normalize, terms) if len(t) >= 2 and t in question}
        required = constraints(request.query)
        confirmed = []
        reserve = []
        for ranks in pool.values():
            item = ranks[0][1]
            title = item.article.title
            org = item.article.organization
            text = normalize(title)
            if plan.sources and org not in plan.sources:
                continue
            if not all(any(t in text for t in g) for g in required):
                continue
            support = sum(len(t) for t in anchors if t in text)
            comparison = kana(text) if self.compact else text
            if plan.accepts(comparison, org):
                # A single character in a general synonym list is not enough evidence.
                if (
                    self.compact
                    and not plan.entities
                    and plan.groups
                    and not any(
                        len(t) >= 2 and topic_matches(comparison, t) for g in plan.groups for t in g
                    )
                ):
                    continue
                confirmed.append((support, item))
            elif corroborated(plan, comparison, question, tokens, ranks) or (
                self.compact and strong_overlap(plan, comparison, ranks)
            ):
                reserve.append((support, min(i for i, _ in ranks), item))
        confirmed.sort(key=lambda pair: -pair[0])
        selected = [item for _, item in confirmed]
        # With existing strict hits, avoid padding a good list with weaker entity-only hits.
        if not selected:
            reserve.sort(key=lambda entry: (-entry[0], entry[1]))
            selected = [item for _, _, item in reserve]
        return replace(first, query=request.query, articles=tuple(selected[: request.top_k]))
