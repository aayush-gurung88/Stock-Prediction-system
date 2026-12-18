"""Collect relevant financial headlines and official NEPSE notices."""

from __future__ import annotations

import argparse
import csv
import json
import re
import warnings
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from requests.exceptions import RequestException
from typing import Callable
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urljoin, urlparse, urlsplit, urlunsplit
from urllib.request import Request, urlopen

try:
    from .symbols import MACRO_MARKET_ALIASES, SYMBOLS, TRACKED_STOCK_SYMBOLS
except ImportError:
    from symbols import MACRO_MARKET_ALIASES, SYMBOLS, TRACKED_STOCK_SYMBOLS


DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "news_raw.csv"
SHARESANSAR_NEWS_URL = "https://www.sharesansar.com/news-page"
NEPSE_NOTICES_URL = "https://nepalstock.com.np/notice"
SEBON_NEWS_URL = "https://www.sebon.gov.np/"
NRB_MONETARY_POLICY_URL = "https://www.nrb.org.np/category/monetary-policy/"
NRB_MONETARY_OPERATIONS_URL = "https://www.nrb.org.np/category/monetary-operations/"
MERO_LAGANI_NEWS_URL = "https://merolagani.com/NewsList.aspx?id=15&type=latest"
FIELDNAMES = (
    "timestamp", "published_at", "collected_at", "source", "title", "url", "matched_symbols",
)
URL_DATE_PATTERN = re.compile(r"(20\d{2})[-_/](0[1-9]|1[0-2])[-_/]([0-3]\d)")
PAGE_DATE_PATTERN = re.compile(r"[A-Z][a-z]{2,8}\s+\d{1,2},\s+20\d{2}")


class LinkParser(HTMLParser):
    """Extract titled links without coupling collection to page-specific CSS."""

    def __init__(self, base_url: str) -> None:
        super().__init__()
        self.base_url = base_url
        self.links: list[tuple[str, str]] = []
        self._href: str | None = None
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            attributes = dict(attrs)
            self._href = attributes.get("href")
            self._parts = []

    def handle_data(self, data: str) -> None:
        if self._href is not None:
            self._parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag != "a" or self._href is None:
            return
        title = " ".join("".join(self._parts).split())
        href = self._href
        if title and len(title) >= 12:
            self.links.append((title, urljoin(self.base_url, href)))
        self._href = None
        self._parts = []


class PublishedDateParser(HTMLParser):
    """Extract publication timestamps exposed in standard article metadata."""

    DATE_ATTRIBUTES = {"article:published_time", "datepublished", "publishdate", "pubdate", "date"}

    def __init__(self) -> None:
        super().__init__()
        self.values: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = {key.casefold(): value for key, value in attrs if value}
        if tag == "meta":
            key = (attributes.get("property") or attributes.get("name") or "").casefold()
            if key in self.DATE_ATTRIBUTES and attributes.get("content"):
                self.values.append(attributes["content"])
        elif tag == "time" and attributes.get("datetime"):
            self.values.append(attributes["datetime"])


def matched_symbols(title: str, source: str = "") -> list[str]:
    """Return tracked-company matches and applicable market-wide coverage."""
    normalized = title.casefold()
    matches = []
    for symbol in TRACKED_STOCK_SYMBOLS:
        if any(re.search(rf"(?<![a-z0-9]){re.escape(alias.casefold())}(?![a-z0-9])", normalized) for alias in SYMBOLS[symbol]["aliases"]):
            matches.append(symbol)
    if any(re.search(rf"(?<![a-z0-9]){re.escape(alias.casefold())}(?![a-z0-9])", normalized) for alias in MACRO_MARKET_ALIASES):
        matches.insert(0, "NEPSE")
    # Curated items from an official market authority are market-wide coverage.
    if source in {"NEPSE Official", "SEBON Official", "NRB Official"} and "NEPSE" not in matches:
        matches.insert(0, "NEPSE")
    return matches


def listed_publication_time(html: str, url: str) -> str | None:
    """Find a displayed publication date immediately after an article link."""
    parsed_url = urlsplit(url)
    path_and_query = parsed_url.path
    if parsed_url.query:
        path_and_query += f"?{parsed_url.query}"
    for reference in (url, path_and_query, quote(path_and_query, safe="/?=&")):
        if len(reference) < 12:
            continue
        start = 0
        for _ in range(5):
            position = html.find(reference, start)
            if position < 0:
                break
            matched_date = PAGE_DATE_PATTERN.search(html, position, position + 1600)
            if matched_date:
                return parse_datetime(matched_date.group(0))
            start = position + len(reference)
    return None


def fetch_link_records(page_url: str) -> list[tuple[str, str, str | None]]:
    request = Request(page_url, headers={"User-Agent": "ArthaVed/1.0 news collector"})
    with urlopen(request, timeout=20) as response:
        html = response.read().decode("utf-8", errors="replace")
    parser = LinkParser(page_url)
    parser.feed(html)
    return [(title, url, listed_publication_time(html, url)) for title, url in parser.links]


def fetch_links(page_url: str) -> list[tuple[str, str]]:
    """Return title and URL pairs for simple callers and diagnostics."""
    return [(title, url) for title, url, _ in fetch_link_records(page_url)]


def parse_datetime(value: str) -> str | None:
    """Convert an ISO or common web timestamp to a UTC ISO timestamp."""
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        try:
            parsed = parsedate_to_datetime(value)
        except (TypeError, ValueError):
            try:
                parsed = datetime.strptime(value, "%B %d, %Y")
            except ValueError:
                try:
                    parsed = datetime.strptime(value, "%b %d, %Y")
                except ValueError:
                    return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).isoformat(timespec="seconds")


def publication_time(url: str, collected_at: str) -> str:
    """Use a source publication date when available, otherwise first-seen time."""
    matched_date = URL_DATE_PATTERN.search(url)
    if matched_date:
        candidate = f"{matched_date.group(1)}-{matched_date.group(2)}-{matched_date.group(3)}T00:00:00+00:00"
        if valid_publication(candidate, collected_at):
            return candidate
    try:
        parsed_url = urlsplit(url)
        request_url = urlunsplit((
            parsed_url.scheme,
            parsed_url.netloc,
            quote(parsed_url.path),
            quote(parsed_url.query, safe="=&/%"),
            "",
        ))
        request = Request(request_url, headers={"User-Agent": "ArthaVed/1.0 news collector"})
        with urlopen(request, timeout=10) as response:
            html = response.read().decode("utf-8", errors="replace")
        parser = PublishedDateParser()
        parser.feed(html)
        for value in parser.values:
            parsed = parse_datetime(value)
            if parsed:
                return parsed
    except (HTTPError, URLError, TimeoutError, OSError, UnicodeError):
        pass
    return collected_at


def valid_publication(value: str, collected_at: str) -> bool:
    """Reject invalid dates and dates later than the first collection time."""
    try:
        published = datetime.fromisoformat(value.replace("Z", "+00:00"))
        collected = datetime.fromisoformat(collected_at.replace("Z", "+00:00"))
        return published.tzinfo is not None and collected.tzinfo is not None and published <= collected
    except (ValueError, AttributeError, TypeError):
        return False


def articles_from_links(
    links: list[tuple[str, str, str | None]],
    source: str,
    include_url: Callable[[str], bool],
    limit: int = 100,
) -> list[dict[str, str]]:
    """Build deduplicated, relevance-tagged article records from selected links."""
    collected_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    existing_keys = {
        (article.get("title", "").casefold(), article.get("url", ""))
        for article in read_existing()
    }
    seen: set[tuple[str, str]] = set()
    articles = []
    for title, url, listed_at in links:
        if not include_url(url):
            continue
        key = (title.casefold(), url)
        if key in seen:
            continue
        seen.add(key)
        symbols = matched_symbols(title, source)
        if not symbols:
            continue
        published_at = listed_at or (publication_time(url, collected_at) if key not in existing_keys else collected_at)
        articles.append({
            "timestamp": published_at,
            "published_at": published_at,
            "collected_at": collected_at,
            "source": source,
            "title": unescape(title),
            "url": url,
            "matched_symbols": json.dumps(symbols),
        })
        if len(articles) >= limit:
            break
    return articles


def fetch_sharesansar_headlines() -> list[dict[str, str]]:
    return articles_from_links(
        fetch_link_records(SHARESANSAR_NEWS_URL),
        "ShareSansar",
        lambda url: "news" in url.lower() or "detail" in url.lower(),
    )


def fetch_nepse_notices() -> list[dict[str, str]]:
    """Fetch current general notices published by the Nepal Stock Exchange."""
    from nepse_scraper import NepseScraper
    from urllib3.exceptions import InsecureRequestWarning

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InsecureRequestWarning)
        notices = NepseScraper(verify_ssl=False).get_notices()

    collected_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    articles = []
    for notice in notices:
        title = " ".join(str(notice.get("noticeHeading", "")).split())
        if not title:
            continue
        articles.append({
            "timestamp": collected_at,
            "published_at": collected_at,
            "collected_at": collected_at,
            "source": "NEPSE Official",
            "title": title,
            "url": NEPSE_NOTICES_URL,
            "matched_symbols": json.dumps(matched_symbols(title, "NEPSE Official")),
        })
    return articles[:100]


def fetch_sebon_news() -> list[dict[str, str]]:
    """Fetch current market-regulation news published by SEBON."""
    return articles_from_links(
        fetch_link_records(SEBON_NEWS_URL),
        "SEBON Official",
        lambda url: urlparse(url).netloc.endswith("sebon.gov.np") and urlparse(url).path.startswith("/news/"),
        limit=25,
    )


def fetch_nrb_macro_updates() -> list[dict[str, str]]:
    """Fetch NRB monetary-policy and monetary-operation publications."""
    articles = []
    for page_url, path_prefix in (
        (NRB_MONETARY_POLICY_URL, "/ofg/"),
        (NRB_MONETARY_OPERATIONS_URL, "/pdm/"),
    ):
        articles.extend(articles_from_links(
            fetch_link_records(page_url),
            "NRB Official",
            lambda url, prefix=path_prefix: (
                urlparse(url).netloc.endswith("nrb.org.np")
                and urlparse(url).path.startswith(prefix)
            ),
            limit=10,
        ))
    return articles


def fetch_mero_lagani_headlines() -> list[dict[str, str]]:
    """Fetch current public market-news headlines from Mero Lagani."""
    return articles_from_links(
        fetch_link_records(MERO_LAGANI_NEWS_URL),
        "Mero Lagani",
        lambda url: (
            urlparse(url).netloc.endswith("merolagani.com")
            and urlparse(url).path.casefold() == "/newsdetail.aspx"
        ),
        limit=25,
    )


def collect_source(source: str, fetcher: Callable[[], list[dict[str, str]]]) -> list[dict[str, str]]:
    """Return source articles without preventing other sources from updating."""
    try:
        return fetcher()
    except (HTTPError, URLError, TimeoutError, OSError, RequestException) as error:
        print(f"[WARN] {source} collection unavailable: {error}")
        return []


def read_existing() -> list[dict[str, str]]:
    if not DATA_PATH.exists():
        return []
    with DATA_PATH.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def save_articles(articles: list[dict[str, str]]) -> tuple[int, int]:
    existing = read_existing()
    combined = existing + articles
    unique: list[dict[str, str]] = []
    positions: dict[tuple[str, str], int] = {}
    discarded = 0
    for article in combined:
        key = (article.get("title", "").casefold(), article.get("url", ""))
        if not key[0] or not key[1]:
            continue
        symbols = matched_symbols(article.get("title", ""), article.get("source", ""))
        if not symbols:
            discarded += 1
            continue
        cleaned = {field: article.get(field, "") for field in FIELDNAMES}
        url_date = URL_DATE_PATTERN.search(cleaned["url"])
        cleaned["collected_at"] = cleaned["collected_at"] or article.get("timestamp", "")
        cleaned["published_at"] = cleaned["published_at"] or article.get("timestamp", "")
        if not valid_publication(cleaned["published_at"], cleaned["collected_at"]):
            cleaned["published_at"] = ""
        if not cleaned["published_at"] and url_date:
            url_timestamp = f"{url_date.group(1)}-{url_date.group(2)}-{url_date.group(3)}T00:00:00+00:00"
            if valid_publication(url_timestamp, cleaned["collected_at"]):
                cleaned["published_at"] = url_timestamp
        cleaned["timestamp"] = cleaned["published_at"]
        cleaned["matched_symbols"] = json.dumps(symbols)
        if key in positions:
            existing_article = unique[positions[key]]
            existing_is_first_seen = not existing_article["published_at"] or existing_article["published_at"] == existing_article["collected_at"]
            candidate_has_source_date = bool(cleaned["published_at"]) and cleaned["published_at"] != cleaned["collected_at"]
            if existing_is_first_seen and candidate_has_source_date:
                cleaned["collected_at"] = existing_article["collected_at"]
                unique[positions[key]] = cleaned
            continue
        positions[key] = len(unique)
        unique.append(cleaned)
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    with DATA_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(unique)
    return len(unique), discarded


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect relevant headlines and official NEPSE notices.")
    parser.add_argument("--refilter-only", action="store_true", help="Apply the relevance filter to the current cache without fetching.")
    args = parser.parse_args()
    if args.refilter_only:
        original_count = len(read_existing())
        retained, _ = save_articles([])
        print(f"[OK] Relevance filter retained {retained} of {original_count} cached headline(s).")
        return 0
    sharesansar_articles = collect_source("ShareSansar", fetch_sharesansar_headlines)
    nepse_articles = collect_source("NEPSE Official", fetch_nepse_notices)
    sebon_articles = collect_source("SEBON Official", fetch_sebon_news)
    nrb_articles = collect_source("NRB Official", fetch_nrb_macro_updates)
    mero_lagani_articles = collect_source("Mero Lagani", fetch_mero_lagani_headlines)
    fetched = sharesansar_articles + nepse_articles + sebon_articles + nrb_articles + mero_lagani_articles
    total, discarded = save_articles(fetched)
    print(
        "[OK] Collected "
        f"{len(sharesansar_articles)} ShareSansar headline(s) and "
            f"{len(nepse_articles)} NEPSE notice(s), "
            f"{len(sebon_articles)} SEBON update(s), and "
            f"{len(nrb_articles)} NRB update(s), and "
            f"{len(mero_lagani_articles)} Mero Lagani headline(s); "
        f"cache contains {total} unique article(s), {discarded} discarded."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

