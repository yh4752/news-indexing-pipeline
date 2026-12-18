"""RECONSTRUCTED RSS input for local news runs, separate from historical ingestion."""

from dataclasses import dataclass
from datetime import datetime
from email.utils import parsedate_to_datetime
from hashlib import sha256
from html.parser import HTMLParser
from typing import Literal
from urllib.parse import urlsplit
from xml.etree import ElementTree

import httpx

from news_rag_reconstruction.models import Article


@dataclass(frozen=True, slots=True)
class RssRecord:
    article: Article
    source_url: str
    feed_url: str
    content_scope: Literal["rss_summary", "rss_headline_only"]


class _SummaryText(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"br", "p", "div", "li", "ul", "ol", "blockquote", "hr"}:
            self.parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"p", "div", "li", "ul", "ol", "blockquote"}:
            self.parts.append(" ")


def fetch_rss(client: httpx.Client, url: str, *, max_bytes: int) -> bytes:
    """Download a bounded feed; the caller configures HTTP timeouts."""
    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive")
    parts: list[bytes] = []
    size = 0
    with client.stream("GET", url) as response:
        response.raise_for_status()
        for part in response.iter_bytes(chunk_size=65536):
            size += len(part)
            if size > max_bytes:
                raise ValueError("RSS response exceeds byte limit")
            parts.append(part)
    return b"".join(parts)


def parse_rss(xml: bytes, *, feed_url: str, organization: str, limit: int) -> tuple[RssRecord, ...]:
    """Read RSS summaries without visiting article pages or inventing timestamps."""
    if limit <= 0:
        raise ValueError("limit must be positive")
    try:
        root = ElementTree.fromstring(xml)
    except ElementTree.ParseError as error:
        raise ValueError("invalid RSS XML") from error
    if root.tag != "rss" or root.find("channel") is None:
        raise ValueError("expected an RSS channel")
    records: list[RssRecord] = []
    seen: set[str] = set()
    for item in root.findall("./channel/item"):
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        address = urlsplit(link)
        if not title or address.scheme not in {"https", "http"} or not address.netloc:
            raise ValueError("RSS item requires a title and HTTP(S) article link")
        if link in seen:
            continue
        seen.add(link)
        summary = _SummaryText()
        summary.feed(item.findtext("description") or "")
        content = " ".join("".join(summary.parts).split())
        date = item.findtext("pubDate") or item.findtext("{http://purl.org/dc/elements/1.1/}date")
        published_at: datetime | None = None
        if date and date.strip():
            try:
                published_at = datetime.fromisoformat(date.strip())
            except ValueError:
                try:
                    published_at = parsedate_to_datetime(date.strip())
                except (ValueError, TypeError) as error:
                    raise ValueError("invalid RSS publication date") from error
        records.append(
            RssRecord(
                Article(
                    sha256(link.encode()).hexdigest(), title, content, organization, published_at
                ),
                source_url=link,
                feed_url=feed_url,
                content_scope="rss_summary" if content else "rss_headline_only",
            )
        )
        if len(records) == limit:
            break
    return tuple(records)
