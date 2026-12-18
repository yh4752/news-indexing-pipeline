"""Seed only the three public synthetic fixtures, never the observation corpus."""

from datetime import datetime
from pathlib import Path

from elasticsearch import Elasticsearch
from fastembed import TextEmbedding

from news_rag_reconstruction.models import Article
from news_rag_reconstruction.news_bootstrap import seed_source
from news_rag_reconstruction.rss import RssRecord


def seed():
    fixtures = [
        ("A", "MLIT", "国土交通省が橋の点検計画を発表", 15),
        ("B", "NHK", "国土交通省の点検計画について専門家が解説", 15),
        ("C", "MLIT", "国土交通省が鉄道の運行調査を発表", 14),
    ]
    records = []
    for key, source, title, day in fixtures:
        stamp = datetime.fromisoformat(f"2026-12-{day}T09:00:00+09:00")
        article = Article(key, title, title, source, stamp)
        records.append(
            RssRecord(
                article,
                f"https://example.org/{key}",
                "https://example.org/feed",
                "rss_headline_only",
            )
        )
    model_cache = Path("evidence/private/local-runtime/models")
    model_cache.mkdir(parents=True, exist_ok=True)
    TextEmbedding(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        cache_dir=str(model_cache),
        threads=1,
    )
    with Elasticsearch("http://127.0.0.1:29620") as es:
        print(
            "Synthetic Source IDs:",
            [a.article_id for a in seed_source(es, "reconstructed-rss-source-v1", records)],
        )


if __name__ == "__main__":
    seed()
