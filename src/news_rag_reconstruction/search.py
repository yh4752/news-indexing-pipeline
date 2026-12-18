"""RECONSTRUCTED article-grouped hybrid retrieval, independent of API and indexing."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Protocol

from news_rag_reconstruction.embeddings import EmbeddingProvider
from news_rag_reconstruction.models import Article, EmbeddingVector
from news_rag_reconstruction.search_models import (
    Bm25Hit,
    DateRange,
    DenseHit,
    FusedHit,
    SearchArticle,
    SearchOptions,
    SearchRequest,
    SearchResult,
    aware_datetime,
    bounded_integer,
)


class LexicalSearch(Protocol):
    def search(self, request: SearchRequest, limit: int) -> tuple[Bm25Hit, ...]: ...


class DenseSearch(Protocol):
    def search(
        self, vector: EmbeddingVector, date_range: DateRange | None, limit: int
    ) -> tuple[DenseHit, ...]: ...


class ArticleReader(Protocol):
    def read(self, article_ids: Sequence[str]) -> tuple[Article, ...]: ...


def fuse_articles(
    bm25: Sequence[Bm25Hit], dense: Sequence[DenseHit], constant: int
) -> tuple[FusedHit, ...]:
    """Give each backend at most one rank contribution per article."""
    bounded_integer(constant, "rrf_constant")
    if len({hit.article_id for hit in bm25}) != len(bm25):
        raise ValueError("duplicate BM25 article")
    if len({hit.point_id for hit in dense}) != len(dense):
        raise ValueError("duplicate dense point")
    lexical = {
        hit.article_id: (rank, hit)
        for rank, hit in enumerate(sorted(bm25, key=lambda h: (-h.score, h.article_id)), 1)
    }
    representatives: dict[str, DenseHit] = {}
    for hit in sorted(
        dense, key=lambda h: (-h.score, h.article_id, h.chunk_index, str(h.point_id))
    ):
        representatives.setdefault(hit.article_id, hit)
    semantic = {
        article_id: (rank, hit) for rank, (article_id, hit) in enumerate(representatives.items(), 1)
    }
    results = []
    for article_id in lexical.keys() | semantic.keys():
        lexical_value = lexical.get(article_id)
        semantic_value = semantic.get(article_id)
        bm25_rank = lexical_value[0] if lexical_value else None
        dense_rank = semantic_value[0] if semantic_value else None
        results.append(
            FusedHit(
                article_id=article_id,
                score=(1 / (constant + bm25_rank) if bm25_rank is not None else 0)
                + (1 / (constant + dense_rank) if dense_rank is not None else 0),
                bm25_rank=bm25_rank,
                dense_rank=dense_rank,
                bm25_score=lexical_value[1].score if lexical_value else None,
                dense_score=semantic_value[1].score if semantic_value else None,
                evidence=semantic_value[1] if semantic_value else None,
            )
        )
    return tuple(sorted(results, key=lambda hit: (-hit.score, hit.article_id)))


@dataclass(frozen=True, slots=True)
class HybridSearchService:
    lexical: LexicalSearch
    dense: DenseSearch
    articles: ArticleReader
    embedding: EmbeddingProvider
    options: SearchOptions

    def search(self, request: SearchRequest) -> SearchResult:
        lexical = self.lexical.search(request, self.options.bm25_limit)
        vectors = tuple(self.embedding.embed_texts([request.query]))
        if len(vectors) != 1:
            raise ValueError("query embedding must return exactly one vector")
        vector = vectors[0]
        if (
            len(vector.values) != self.options.dimension
            or not all(isfinite(value) for value in vector.values)
            or not any(value != 0 for value in vector.values)
        ):
            raise ValueError("query embedding dimension/finite/nonzero check failed")
        semantic = self.dense.search(vector, request.date_range, self.options.dense_limit)
        if len(lexical) > self.options.bm25_limit or len(semantic) > self.options.dense_limit:
            raise ValueError("backend exceeded candidate limit")
        if request.date_range is not None and any(
            not request.date_range.contains(hit.published_at) for hit in semantic
        ):
            raise ValueError("dense date violates requested range")
        selected = fuse_articles(lexical, semantic, self.options.rrf_constant)[: request.top_k]
        if not selected:
            return SearchResult(request.query, request.date_range, ())
        ids = tuple(hit.article_id for hit in selected)
        articles = self.articles.read(ids)
        by_id = {article.article_id: article for article in articles}
        if len(articles) != len(ids) or set(by_id) != set(ids):
            raise ValueError("canonical article set does not match requested IDs")
        results = []
        for ranking in selected:
            article = by_id[ranking.article_id]
            published = aware_datetime(article.published_at) if article.published_at else None
            if request.date_range is not None and not request.date_range.contains(published):
                raise ValueError("canonical article date violates requested range")
            if ranking.evidence is not None and ranking.evidence.published_at != published:
                raise ValueError("dense and canonical article dates do not match")
            results.append(SearchArticle(article, ranking))
        return SearchResult(request.query, request.date_range, tuple(results))
