"""External search to find LinkedIn profiles for leaders the website didn't link to.

Backends (first configured wins): Tavily -> SerpAPI -> DuckDuckGo HTML (no key needed).
A result is only accepted when the person's name appears in the result title/slug, so we
don't attach a random profile to the wrong person.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from typing import Optional
from urllib.parse import parse_qs, unquote, urlparse

import httpx
from bs4 import BeautifulSoup

from .browser import USER_AGENT

log = logging.getLogger(__name__)
_PROFILE_RE = re.compile(r"https?://(?:[a-z]{2,3}\.)?linkedin\.com/in/[A-Za-z0-9_%\-]+", re.I)


def _norm(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()


def matches_person(name: str, title: str, url: str) -> bool:
    parts = [p for p in re.split(r"[\s.\-]+", _norm(name)) if len(p) > 1]
    if not parts:
        return False
    hay = _norm(title) + " " + _norm(unquote(url))
    first, last = parts[0], parts[-1]
    return last in hay and (first in hay or len(parts) == 1)


class LinkedInSearcher:
    def __init__(self, tavily_key: str = "", serpapi_key: str = "") -> None:
        self.tavily_key = tavily_key
        self.serpapi_key = serpapi_key
        self.http = httpx.AsyncClient(headers={"User-Agent": USER_AGENT}, timeout=15, follow_redirects=True)
        self.backend = "tavily" if tavily_key else "serpapi" if serpapi_key else "duckduckgo"
        self._disabled = False  # flipped if the backend blocks us, to avoid hammering it

    @property
    def disabled(self) -> bool:
        return self._disabled

    async def close(self) -> None:
        await self.http.aclose()

    async def find_profile(self, name: str, company: str) -> Optional[str]:
        if self._disabled:
            return None
        query = f'"{name}" {company} site:linkedin.com/in'
        try:
            results = await getattr(self, f"_{self.backend}")(query)
        except Exception as exc:  # search is best-effort; never break the pipeline
            log.info("LinkedIn search failed for %s (%s): %s", name, self.backend, exc)
            return None
        for title, url in results:
            m = _PROFILE_RE.search(url)
            if m and matches_person(name, title, m.group(0)):
                return m.group(0).split("?")[0]
        return None

    async def find_founders(self, company: str, limit: int = 3) -> list[tuple[str, str, str]]:
        """When the site names nobody, look for leaders on LinkedIn: returns (name, role, url).
        Only results whose title mentions the company are kept; names come from the title
        ("Jane Doe - Co-founder & CEO - Acme | LinkedIn")."""
        if self._disabled:
            return []
        query = f"{company} founder OR CEO OR CTO site:linkedin.com/in"
        try:
            results = await getattr(self, f"_{self.backend}")(query)
        except Exception as exc:
            log.info("Founder search failed for %s (%s): %s", company, self.backend, exc)
            return []
        out: list[tuple[str, str, str]] = []
        for title, url in results:
            m = _PROFILE_RE.search(url)
            if not m or _norm(company) not in _norm(title):
                continue
            parts = [p.strip() for p in re.split(r"\s[-–|]\s", title.replace("| LinkedIn", "")) if p.strip()]
            if len(parts) < 2 or not re.search(r"found|ceo|cto|coo|chief|president|head", parts[1], re.I):
                continue
            out.append((parts[0], parts[1], m.group(0).split("?")[0]))
            if len(out) >= limit:
                break
        return out

    async def _tavily(self, query: str) -> list[tuple[str, str]]:
        r = await self.http.post(
            "https://api.tavily.com/search",
            json={"api_key": self.tavily_key, "query": query, "max_results": 5, "include_domains": ["linkedin.com"]},
        )
        r.raise_for_status()
        return [(x.get("title", ""), x.get("url", "")) for x in r.json().get("results", [])]

    async def _serpapi(self, query: str) -> list[tuple[str, str]]:
        r = await self.http.get(
            "https://serpapi.com/search.json", params={"q": query, "api_key": self.serpapi_key, "num": 5}
        )
        r.raise_for_status()
        return [(x.get("title", ""), x.get("link", "")) for x in r.json().get("organic_results", [])]

    async def _duckduckgo(self, query: str) -> list[tuple[str, str]]:
        r = await self.http.post("https://html.duckduckgo.com/html/", data={"q": query})
        if r.status_code in (202, 403, 429) or "anomaly" in r.text[:5000].lower():
            log.info("DuckDuckGo rate-limited the search; disabling search for this run.")
            self._disabled = True
            return []
        soup = BeautifulSoup(r.text, "lxml")
        out: list[tuple[str, str]] = []
        for a in soup.select("a.result__a"):
            href = a.get("href", "")
            if "uddg=" in href:  # DDG wraps outbound links in a redirect
                href = parse_qs(urlparse(href).query).get("uddg", [href])[0]
            out.append((a.get_text(" ", strip=True), href))
        return out[:5]
