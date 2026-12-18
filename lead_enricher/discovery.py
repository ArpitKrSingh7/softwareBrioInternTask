"""Subpage discovery: heuristic link ranking (the LLM navigator can re-rank these candidates)."""

from __future__ import annotations

import re
from urllib.parse import urlparse

# keyword -> weight. Matched against URL path and anchor text.
_KEYWORDS: dict[str, int] = {
    "about": 10, "team": 10, "leadership": 10, "founder": 9, "people": 7, "company": 9,
    "contact": 8, "pricing": 6, "plans": 4, "customers": 4, "enterprise": 3, "careers": 3,
    "jobs": 2, "press": 3, "newsroom": 3, "investors": 3, "support": 3, "story": 5, "mission": 5,
}
_NEGATIVE = re.compile(
    r"(login|signin|sign-in|signup|sign-up|register|privacy|terms|legal|cookie|gdpr|dpa|security|"
    r"status\.|/docs?/|/blog/.+|/changelog|/api/|/download|/careers/.+|/jobs/.+|\.pdf$|\.zip$|/tag/|/category/|"
    r"/events?/.+|/webinars?/|/templates?/|/integrations?/.+|/customers/.+)",
    re.I,
)
_LOCALE_PREFIX = re.compile(r"^/(?:[a-z]{2}(?:-[a-z]{2})?)/", re.I)

# Paths worth probing directly when the homepage doesn't link to them.
COMMON_PATHS = ["/about", "/company", "/team", "/contact", "/pricing", "/about-us"]


def score_link(url: str, anchor: str) -> int:
    parsed = urlparse(url)
    path = parsed.path.lower().rstrip("/")
    if not path or path == "":
        return -100  # homepage itself
    if _NEGATIVE.search(url) or (_LOCALE_PREFIX.match(parsed.path + "/") and not path.startswith("/en")):
        return -50
    hay = f"{path} {anchor.lower()}"
    score = sum(w for kw, w in _KEYWORDS.items() if kw in hay)
    depth = len([p for p in path.split("/") if p])
    score -= (depth - 1) * 3  # prefer top-level pages
    if parsed.query:
        score -= 4
    if _is_subdomain(parsed.netloc):
        score -= 2  # subdomains (blog., docs.) are usually less relevant
    return score


def rank_candidates(
    links: list[tuple[str, str]], homepage: str, sitemap_urls: list[str] | None = None, limit: int = 25
) -> list[tuple[str, str, int]]:
    """Return up to `limit` (url, label, score) candidates, best first.

    Sources: homepage links (anchor text helps scoring), then sitemap entries. Common paths
    like /about are only *guessed* when there is no sitemap to tell us they don't exist,
    which avoids wasting page budget on 404s.
    """
    sitemap_urls = sitemap_urls or []
    by_path: dict[str, tuple[str, str, int]] = {}
    sources = [(u, a) for u, a in links] + [(u, "(from sitemap)") for u in sitemap_urls]
    for url, anchor in sources:
        if not _same_site(url, homepage):
            continue
        if anchor == "(from sitemap)" and _depth(url) > 2:
            continue  # deep sitemap entries are content pages (templates, docs, posts), not company pages
        s = score_link(url, anchor if not anchor.startswith("(") else "")
        if s <= 0:
            continue
        pu = urlparse(url)
        key = f"{_strip_www(pu.netloc)}{pu.path.lower().rstrip('/')}"
        if key not in by_path or by_path[key][2] < s:
            by_path[key] = (url.rstrip("/"), anchor, s)

    ranked = sorted(by_path.values(), key=lambda t: -t[2])
    if not sitemap_urls:
        base = homepage.rstrip("/")
        for i, p in enumerate(COMMON_PATHS):
            if f"{_strip_www(urlparse(homepage).netloc)}{p}" not in by_path:
                ranked.append((base + p, "(guessed common path)", 1 - i))  # low-priority probes
    return ranked[:limit]


# --------------------------------------------------------------------------- #
# Gap-targeted ranking for the agent's second round                           #
# --------------------------------------------------------------------------- #

_GAP_KEYWORDS: dict[str, dict[str, int]] = {
    "leadership": {
        "founder": 10, "leadership": 10, "team": 9, "series": 9, "funding": 9, "raise": 8, "raised": 8,
        "about": 8, "seed": 6, "announc": 6, "story": 5, "company": 5, "press": 5, "newsroom": 5,
        "introducing": 3, "investors": 3, "careers": 3, "letter": 4,
    },
    "emails": {
        "contact": 10, "support": 9, "imprint": 8, "impressum": 8, "privacy": 7, "security": 6,
        "help": 6, "press": 6, "sales": 6, "legal": 5, "terms": 4, "partners": 3, "enterprise": 3,
    },
}
_GAP_NEGATIVE = re.compile(
    r"(login|signin|sign-in|signup|sign-up|register|/dashboard|/docs?/|/api/|\.pdf$|\.zip$|/tag/|/category/|"
    r"opt-out|\[|/legal/.+/.+)",
    re.I,
)


def rank_gap_candidates(
    urls: list[tuple[str, str]], gaps: list[str], visited: set[str], homepage: str, limit: int = 20
) -> list[tuple[str, str, int]]:
    """Rank unvisited (url, label) pairs by how likely they are to fill the given gaps
    (e.g. funding announcements usually name founders; privacy/support pages list inboxes)."""
    weights: dict[str, int] = {}
    for g in gaps:
        for k, w in _GAP_KEYWORDS.get(g, {}).items():
            weights[k] = max(weights.get(k, 0), w)
    best: dict[str, tuple[str, str, int]] = {}
    for url, label in urls:
        u = url.rstrip("/")
        p = urlparse(u)
        path = p.path.lower()
        if u in visited or not path.strip("/") or not _same_site(u, homepage) or _GAP_NEGATIVE.search(u):
            continue
        if _depth(u) > 3:
            continue
        if _LOCALE_PREFIX.match(p.path + "/") and not path.startswith("/en"):
            continue
        hay = f"{path} {label.lower()}"
        score = sum(w for k, w in weights.items() if k in hay)
        if score <= 0:
            continue
        score -= len([x for x in path.split("/") if x]) - 1  # mild depth penalty: blog posts allowed
        if score > 0 and (path not in best or best[path][2] < score):
            best[path] = (u, label, score)
    return sorted(best.values(), key=lambda t: -t[2])[:limit]


_MULTI_PART_SUFFIXES = ("co.uk", "org.uk", "ac.uk", "com.au", "net.au", "co.in", "co.jp", "com.br", "co.nz", "com.sg")


def _depth(url: str) -> int:
    return len([p for p in urlparse(url).path.split("/") if p])


def _strip_www(netloc: str) -> str:
    h = netloc.lower().split(":")[0]
    return h[4:] if h.startswith("www.") else h


def _is_subdomain(netloc: str) -> bool:
    """True for blog.acme.com / docs.acme.co.uk; False for acme.com, www.acme.co.uk."""
    host = _strip_www(netloc)
    labels = host.split(".")
    base = 3 if any(host.endswith("." + s) for s in _MULTI_PART_SUFFIXES) else 2
    return len(labels) > base


def _same_site(url: str, homepage: str) -> bool:
    return _strip_www(urlparse(url).netloc) == _strip_www(urlparse(homepage).netloc)
