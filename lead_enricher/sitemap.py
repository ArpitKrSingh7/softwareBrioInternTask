"""robots.txt + sitemap.xml discovery.

Sitemaps surface pages the homepage never links to (funding announcements, team pages,
support pages). robots.txt is honoured for every subpage we visit.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import httpx

log = logging.getLogger(__name__)

_LOC_RE = re.compile(r"<loc>\s*([^<\s]+)\s*</loc>", re.I)
# Child sitemaps that are almost never useful for company intel (docs, KB, i18n, images...).
_SKIP_CHILD = re.compile(r"(docs|kb|knowledge|help-center|image|video|i18n|/[a-z]{2}(-[a-z]{2})?/|templates|library)", re.I)
MAX_SITEMAP_URLS = 3_000
MAX_CHILD_SITEMAPS = 3
USER_AGENT_TOKEN = "*"


@dataclass
class SiteMeta:
    robots: RobotFileParser | None = None
    sitemap_urls: list[str] = field(default_factory=list)

    def allowed(self, url: str) -> bool:
        if not self.robots:
            return True
        try:
            return self.robots.can_fetch(USER_AGENT_TOKEN, url)
        except Exception:
            return True


def parse_sitemap(xml: str) -> tuple[list[str], list[str]]:
    """Return (page_urls, child_sitemap_urls) from a urlset or sitemapindex document."""
    locs = [l.replace("&amp;", "&") for l in _LOC_RE.findall(xml)]
    if "<sitemapindex" in xml[:2000].lower():
        return [], locs
    return locs, []


async def load_site_meta(http: httpx.AsyncClient, base_url: str, budget_s: float = 15.0) -> SiteMeta:
    """Best-effort, time-boxed: returns whatever was collected when the budget runs out, and
    any failure just yields an empty SiteMeta (the crawl continues on homepage links)."""
    deadline = time.monotonic() + budget_s
    p = urlparse(base_url)
    origin = f"{p.scheme}://{p.netloc}"
    meta = SiteMeta()
    sitemap_roots: list[str] = []

    try:
        r = await http.get(f"{origin}/robots.txt", timeout=min(10.0, budget_s))
        if r.status_code == 200 and "html" not in r.headers.get("content-type", ""):
            rp = RobotFileParser()
            rp.parse(r.text.splitlines())
            meta.robots = rp
            sitemap_roots = [ln.split(":", 1)[1].strip() for ln in r.text.splitlines()
                             if ln.lower().startswith("sitemap:")]
    except httpx.HTTPError as exc:
        log.debug("robots.txt unavailable for %s: %s", origin, exc)

    queue = sitemap_roots or [f"{origin}/sitemap.xml"]
    seen_children = 0
    urls: dict[str, None] = {}
    while queue and len(urls) < MAX_SITEMAP_URLS and seen_children <= MAX_CHILD_SITEMAPS:
        remaining = deadline - time.monotonic()
        if remaining < 1:
            log.debug("%s: sitemap budget exhausted with %d URLs", origin, len(urls))
            break
        sm = queue.pop(0)
        if sm.endswith(".gz"):
            continue
        try:
            r = await http.get(sm, timeout=remaining)
            if r.status_code != 200:
                continue
        except httpx.HTTPError:
            continue
        seen_children += 1
        pages, children = parse_sitemap(r.text)
        for u in pages:
            urls.setdefault(u.split("#")[0].rstrip("/"), None)
        queue.extend(c for c in children if not _SKIP_CHILD.search(urlparse(c).path))
    meta.sitemap_urls = list(urls)[:MAX_SITEMAP_URLS]
    log.debug("%s: robots=%s sitemap_urls=%d", origin, bool(meta.robots), len(meta.sitemap_urls))
    return meta
