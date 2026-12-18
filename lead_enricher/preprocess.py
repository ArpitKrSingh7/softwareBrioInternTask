"""HTML -> compact, LLM-ready markdown, plus deterministic regex signal extraction.

The LLM never sees raw HTML. We strip scripts/styles/SVGs/nav/footer boilerplate,
convert what's left to markdown, collapse whitespace and de-duplicate lines that
repeat across pages (cookie banners, CTAs, menus).
"""

from __future__ import annotations

import json
import re
from html import unescape
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup, Comment
from markdownify import markdownify

# Tags that never carry useful text for us.
_DROP_TAGS = [
    "script", "style", "noscript", "svg", "path", "canvas", "iframe", "video", "audio",
    "picture", "source", "img", "form", "input", "button", "select", "textarea", "link", "meta",
    "template", "dialog", "pre",
]
# Structural boilerplate. Footer is kept separately for emails/social links before removal.
_BOILERPLATE_TAGS = ["nav", "header", "footer", "aside"]
_BOILERPLATE_ATTR_RE = re.compile(
    r"(cookie|consent|gdpr|banner|newsletter|modal|popup|navbar|nav-|menu|breadcrumb|skip-link|announcement)",
    re.I,
)

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,24}\b")
LINKEDIN_RE = re.compile(r"https?://(?:[a-z]{2,3}\.)?linkedin\.com/(?:in|company)/[A-Za-z0-9_%\-]+/?", re.I)
_ESCAPE_RE = re.compile(r"\\?u00[0-9a-fA-F]{2}(?=[A-Za-z0-9._%+-]*@)|\\[nrt]")
_IGNORED_EMAIL_PARTS = ("example.", "sentry", "wixpress", "@2x", ".png", ".jpg", ".svg", ".webp", "domain.com")


def extract_emails(text: str) -> list[str]:
    # Undo JSON/JS escapes (e.g. "\\u003einfo@x.com" in hydration payloads) before matching.
    text = _ESCAPE_RE.sub(" ", text)
    out: dict[str, None] = {}
    for m in EMAIL_RE.findall(text):
        e = m.lower().rstrip(".")
        if not any(bad in e for bad in _IGNORED_EMAIL_PARTS):
            out.setdefault(e, None)
    return list(out)


def extract_linkedin(html_or_text: str) -> list[str]:
    out: dict[str, None] = {}
    for m in LINKEDIN_RE.findall(html_or_text):
        out.setdefault(m.rstrip("/"), None)
    return list(out)


def extract_links(html: str, base_url: str) -> list[tuple[str, str]]:
    """Return (absolute_url, anchor_text) for every same-site link on the page."""
    soup = BeautifulSoup(html, "lxml")
    base_host = _root_host(urlparse(base_url).netloc)
    seen: dict[str, str] = {}
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if href.startswith(("mailto:", "tel:", "javascript:", "#")):
            continue
        url = urljoin(base_url, href).split("#")[0]
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or _root_host(parsed.netloc) != base_host:
            continue
        text = " ".join(a.get_text(" ", strip=True).split())[:80]
        if url not in seen or (text and not seen[url]):
            seen[url] = text
    return list(seen.items())


def _root_host(netloc: str) -> str:
    host = netloc.lower().split(":")[0]
    return host[4:] if host.startswith("www.") else host


def extract_jsonld_people(html: str) -> list[dict[str, str]]:
    """Pull schema.org Person entries (founders, authors, employees) out of JSON-LD blocks.

    Structured data is often richer than the visible page: blog posts carry their author,
    Organization blocks sometimes list founders. Returned as {name, relation, job_title, url}.
    """
    soup = BeautifulSoup(html, "lxml")
    out: dict[str, dict[str, str]] = {}

    def walk(node: object, relation: str) -> None:
        if isinstance(node, list):
            for x in node:
                walk(x, relation)
        elif isinstance(node, dict):
            types = node.get("@type")
            types = types if isinstance(types, list) else [types]
            if "Person" in types and isinstance(node.get("name"), str):
                name = " ".join(node["name"].split())
                if 3 <= len(name) <= 80:
                    same_as = node.get("sameAs") or node.get("url") or ""
                    if isinstance(same_as, list):
                        same_as = next((x for x in same_as if "linkedin.com" in str(x)), same_as[0] if same_as else "")
                    out.setdefault(name, {
                        "name": name, "relation": relation,
                        "job_title": str(node.get("jobTitle") or ""), "url": str(same_as),
                    })
            for k, v in node.items():
                if isinstance(v, (dict, list)):
                    walk(v, k if k in ("founder", "founders", "author", "employee", "member", "ceo") else relation)

    for tag in soup.find_all("script", attrs={"type": "application/ld+json"}):
        try:
            walk(json.loads(tag.string or ""), "mentioned")
        except (ValueError, TypeError):
            continue
    return list(out.values())


def html_to_markdown(html: str, max_chars: int) -> tuple[str, str]:
    """Return (clean_markdown, title). The meta description is prepended: it is a dense,
    author-written summary of the page and costs only a few tokens."""
    soup = BeautifulSoup(html, "lxml")
    title = (soup.title.get_text(strip=True) if soup.title else "")[:200]
    desc_tag = soup.find("meta", attrs={"name": "description"}) or soup.find("meta", attrs={"property": "og:description"})
    description = (desc_tag.get("content") or "").strip()[:400] if desc_tag else ""

    for c in soup.find_all(string=lambda s: isinstance(s, Comment)):
        c.extract()
    for tag in soup(_DROP_TAGS):
        tag.decompose()
    for tag in soup(_BOILERPLATE_TAGS):
        tag.decompose()
    for tag in soup.find_all(True):
        if tag.attrs is None:  # already removed with a parent
            continue
        attrs = " ".join(
            [*(tag.get("class") or []), tag.get("id") or "", tag.get("role") or "", tag.get("aria-label") or ""]
        )
        if attrs and _BOILERPLATE_ATTR_RE.search(attrs) and tag.name not in ("body", "main", "html"):
            tag.decompose()

    root = soup.find("main") or soup.body or soup
    md = markdownify(str(root), heading_style="ATX", strip=["a"], bullets="-")
    md = _squash(md)
    if description and description[:60] not in md:
        md = f"> {description}\n{md}"
    return md[:max_chars], title


def _squash(md: str) -> str:
    lines: list[str] = []
    prev = ""
    for raw in md.splitlines():
        line = re.sub(r"[ \t\u00a0]+", " ", raw).strip()
        if not line or line == prev:
            continue
        if len(line) <= 2 and not line.startswith("#"):  # stray bullets / separators
            continue
        lines.append(line)
        prev = line
    return "\n".join(lines)


def dedupe_across_pages(pages: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Drop lines that already appeared on a previous page (shared banners/CTAs)."""
    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    for url, md in pages:
        kept = []
        for line in md.splitlines():
            key = line.lower()
            if len(key) > 25 and key in seen:
                continue
            seen.add(key)
            kept.append(line)
        out.append((url, "\n".join(kept)))
    return out


def page_title(html: str) -> str | None:
    """<title> text, HTML entities decoded, wherever it sits in the document."""
    head_end = html.lower().find("</head>")
    head = html[: head_end if head_end != -1 else len(html)]
    m = re.search(r"<title[^>]*>(.*?)</title>", head, re.I | re.S)  # not <svg><title> in the body
    if not m:
        return None
    text = re.sub(r"<!--.*?-->", "", m.group(1), flags=re.S)
    return " ".join(unescape(text).split())[:150] or None


def fair_share(lengths: list[int], budget: int) -> list[int]:
    """Split a character budget across pages: short pages take only what they need and the
    leftover is redistributed to longer pages (water-filling). sum(result) <= budget."""
    alloc = [0] * len(lengths)
    remaining = budget
    pending = sorted(range(len(lengths)), key=lambda i: lengths[i])
    while pending and remaining > 0:
        share = remaining // len(pending)
        i = pending[0]
        if lengths[i] <= share:
            alloc[i] = lengths[i]
            remaining -= lengths[i]
            pending.pop(0)
        else:
            for j in pending:
                alloc[j] = share
            remaining -= share * len(pending)
            break
    return alloc


def approx_tokens(text: str) -> int:
    """~4 chars per token heuristic (good enough for reporting savings)."""
    return max(1, len(text) // 4)
