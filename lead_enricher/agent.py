"""Per-domain enrichment agent.

The agent works in rounds:

  Round 1  homepage -> robots.txt + sitemap -> rank candidate pages (links + sitemap)
           -> LLM navigator picks pages -> fetch (failed pages are backfilled)
           -> clean to markdown + deterministic signals -> LLM structured extraction
  Round 2+ inspect the extraction for gaps (no leaders? no emails?) -> rank *unvisited*
           pages for those gaps (funding posts name founders, privacy/support pages list
           inboxes) -> LLM navigator picks -> fetch -> LLM refines the existing extraction
  Finally  grounding (drop anything not in the fetched content) -> LinkedIn search for
           leaders without a profile -> blended confidence score.

Every step degrades gracefully: a failure is recorded in `errors`, never raised.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Optional
from urllib.parse import urlparse

from .browser import BrowserSession, FetchResult, PageFetcher
from .config import Settings
from .discovery import rank_candidates, rank_gap_candidates
from .llm import LLMClient, _short
from .models import CompanyExtraction, EnrichmentResult, NavigationChoice, PageResult, TeamMember
from .preprocess import (
    approx_tokens,
    dedupe_across_pages,
    extract_emails,
    fair_share,
    extract_jsonld_people,
    extract_links,
    extract_linkedin,
    html_to_markdown,
    page_title,
)
from .search import LinkedInSearcher, matches_person
from .sitemap import SiteMeta, load_site_meta

log = logging.getLogger(__name__)

NAVIGATOR_SYSTEM = (
    "You are a web research agent deciding which pages of a company website to read next. "
    "You may only choose URLs from the candidate list. Prefer one page per topic and avoid "
    "pages unlikely to add new information."
)

EXTRACTION_SYSTEM = """You extract structured company intelligence from website content.

Rules:
- Use ONLY the provided content. Never use outside knowledge and never invent facts.
- company_overview: exactly two sentences, specific (product + what it enables), no marketing fluff.
- target_audience: concrete ICP (roles, company types/sizes, use cases), one sentence.
- contact_emails: only addresses that appear verbatim in the content or in the "Emails found" list. Prefer generic inboxes (contact@, sales@, support@, press@, security@, privacy@...). Exclude personal addresses of individual employees. Empty list if none.
- key_people: only founders, executives and leadership of THIS company whose leadership role is stated in the content (page text or structured data, e.g. "Jane Doe, CEO and Co-Founder"). Exclude customers, testimonial authors, investors/advisors of other companies, event speakers, and blog authors whose role is not stated. Use the exact names written. linkedin_url only if that exact URL is in the content or the "LinkedIn URLs found" list, otherwise null. Empty list if nobody qualifies.
- For each person also give source_type and a verbatim evidence snippet. A quote followed by a name and title (e.g. "We went live in two weeks" - Jane Doe, VP Engineering) is a CUSTOMER TESTIMONIAL: mark it testimonial_or_customer, even if the customer's company isn't named.
- confidence_score: 0.9-1.0 all fields well supported; 0.6-0.8 overview/ICP solid but people or emails missing; 0.3-0.5 sparse content; <0.3 content mostly missing/blocked.
"""

REFINE_SYSTEM = EXTRACTION_SYSTEM + """
You are UPDATING an existing extraction with additional pages. Keep existing values that are still
correct, add newly supported facts (especially for the listed gaps), and return the complete object.
"""

_GENERIC_INBOXES = ("contact", "hello", "hi", "info", "sales", "support", "help", "press", "media", "pr",
                    "security", "privacy", "legal", "partners", "partnerships", "team", "careers", "jobs", "abuse",
                    "billing", "accounts", "admin", "office", "marketing", "hr", "dpo", "compliance", "enterprise",
                    "business", "inquiries", "enquiries", "feedback", "community", "events", "accommodations",
                    "investors", "ir", "trust", "gdpr", "dmca", "copyright", "developers", "devrel", "ops")
# Roles that describe content, not the company's leadership.
_NON_LEADER_ROLE = re.compile(r"^\s*(author|writer|contributor|guest|speaker|host|editor|blogger|panelist)\b", re.I)


def is_generic_inbox(email: str) -> bool:
    """support@, help-events@, info-jp@ -> True; amanda.martin@, jimmy@ -> False (personal)."""
    first = re.split(r"[.\-_+]", email.split("@")[0].lower())[0]
    return first in _GENERIC_INBOXES


_LEADER_ROLE = re.compile(r"(found|\bceo\b|\bcto\b|\bcoo\b|\bcfo\b|chief|president|managing director)", re.I)


def normalize_domain(domain: str) -> str:
    d = domain.strip().lower()
    d = re.sub(r"^https?://", "", d).split("/")[0]
    return d[4:] if d.startswith("www.") else d


def _key(url: str) -> str:
    p = urlparse(url)
    host = p.netloc.lower()
    host = host[4:] if host.startswith("www.") else host
    return f"{host}{p.path.rstrip('/')}"


@dataclass
class _Crawl:
    """Mutable crawl state for one domain."""

    home: FetchResult
    meta: SiteMeta
    pages: list[FetchResult] = field(default_factory=list)  # successful, unique pages, in visit order
    markdown: dict[str, str] = field(default_factory=dict)  # final_url -> cleaned markdown
    visited: set[str] = field(default_factory=set)  # normalised keys of requested + final URLs
    links: dict[str, str] = field(default_factory=dict)  # every same-site link seen -> anchor text

    def add_page(self, r: FetchResult, max_chars: int) -> Optional[str]:
        self.visited.update({_key(r.url), _key(r.final_url)})
        if not r.ok or r.final_url in self.markdown:
            return None
        md, _ = html_to_markdown(r.html, max_chars)
        self.markdown[r.final_url] = md
        self.pages.append(r)
        for u, a in extract_links(r.html, r.final_url):
            if a or u not in self.links:
                self.links[u] = a
        return md

    @property
    def all_html(self) -> str:
        return "\n".join(p.html for p in self.pages)


class EnrichmentAgent:
    def __init__(
        self, settings: Settings, fetcher: PageFetcher, llm: LLMClient, searcher: Optional[LinkedInSearcher]
    ) -> None:
        self.s = settings
        self.fetcher = fetcher
        self.llm = llm
        self.searcher = searcher

    # ------------------------------------------------------------------ #
    # Entry point                                                         #
    # ------------------------------------------------------------------ #

    async def run(self, domain: str) -> EnrichmentResult:
        t0 = time.monotonic()
        res = EnrichmentResult(domain=normalize_domain(domain), model=f"{self.s.provider}:{self.llm.model}")
        ctx: Optional[BrowserSession] = None
        try:
            ctx = await self.fetcher.new_context()
            await asyncio.wait_for(self._enrich(res, ctx), timeout=self.s.domain_timeout_s)
        except asyncio.TimeoutError:
            res.errors.append(f"domain time budget of {self.s.domain_timeout_s}s exceeded; returning partial data")
            if res.data:
                self._score(res, res.data)
            res.status = "partial" if res.data else "failed"
        except Exception as exc:  # last-resort guard: one bad site must never kill the batch
            log.exception("Unhandled error while enriching %s", res.domain)
            res.errors.append(f"unhandled: {type(exc).__name__}: {exc}"[:300])
            res.status = "partial" if res.data else "failed"
        finally:
            if ctx:
                try:
                    await ctx.close()
                except Exception:
                    pass
            res.duration_seconds = round(time.monotonic() - t0, 2)
        return res

    def _trace(self, res: EnrichmentResult, msg: str) -> None:
        res.trace.append(msg)
        log.info("[%s] %s", res.domain, msg)

    # ------------------------------------------------------------------ #
    # Orchestration                                                       #
    # ------------------------------------------------------------------ #

    async def _enrich(self, res: EnrichmentResult, ctx: Optional[BrowserSession]) -> None:
        # robots.txt/sitemap discovery runs in parallel with the (slow) headless homepage load.
        meta_task = asyncio.create_task(load_site_meta(self.fetcher.http, f"https://{res.domain}"))
        home = await self._fetch_homepage(res, ctx)
        if not home:
            meta_task.cancel()
            res.status = "failed"
            res.errors.append("homepage unreachable; no content to extract from")
            return
        try:
            meta = await asyncio.wait_for(meta_task, timeout=20)
        except (asyncio.TimeoutError, Exception) as exc:  # discovery is an optimisation, never fatal
            meta = SiteMeta()
            res.errors.append(f"robots/sitemap discovery failed ({type(exc).__name__}); using homepage links only")
        crawl = _Crawl(home=home, meta=meta)
        res.pages[-1].chars_clean = len(crawl.add_page(home, self.s.max_chars_per_page) or "")
        self._trace(res, f"homepage ok via {home.via}; robots.txt {'found' if meta.robots else 'absent'}; "
                         f"sitemap URLs: {len(meta.sitemap_urls)}; homepage links: {len(crawl.links)}")

        # ---- Round 1: broad discovery --------------------------------------------------
        candidates = [c for c in rank_candidates(list(crawl.links.items()), home.final_url, meta.sitemap_urls)
                      if self._allowed(crawl, c[0])]
        k = max(0, self.s.max_pages_per_site - 1)
        goal = ("company overview/about, leadership/team/founders, contact info/emails, "
                "and pricing or customers (to infer the ICP)")
        chosen = await self._choose_pages(res, candidates, k, goal, round_no=1)
        backups = [u for u, _, _ in candidates if u not in chosen]
        new = await self._visit(res, ctx, crawl, chosen, backups)
        self._trace(res, f"round 1: read {len(new) + 1} pages: {[urlparse(p.final_url).path or '/' for p in crawl.pages]}")

        try:
            data = await self.llm.structured(
                CompanyExtraction, EXTRACTION_SYSTEM, self._context(res, crawl, crawl.pages), res.usage
            )
        except Exception as exc:
            res.errors.append(f"llm extraction failed: {_short(exc)}")
            res.status = "failed"
            return
        self._ground(res, data, crawl)
        res.data = data

        # ---- Round 2+: gap filling -----------------------------------------------------
        for round_no in range(2, self.s.max_rounds + 1):
            gaps = self._gaps(data)
            if not gaps:
                self._trace(res, f"round {round_no}: no gaps left, stopping")
                break
            pool = list(crawl.links.items()) + [(u, "(from sitemap)") for u in meta.sitemap_urls]
            gap_cands = [c for c in rank_gap_candidates(pool, gaps, set(), home.final_url, limit=40)
                         if _key(c[0]) not in crawl.visited and self._allowed(crawl, c[0])][:20]
            if not gap_cands:
                self._trace(res, f"round {round_no}: gaps {gaps} but no promising unvisited pages, stopping")
                break
            goal = " and ".join({"leadership": "names and roles of founders/executives (e.g. funding "
                                               "announcements, about/team pages, posts signed by the CEO)",
                                 "emails": "public contact email addresses (contact, support, privacy, "
                                           "security or legal pages)"}[g] for g in gaps)
            chosen = await self._choose_pages(res, gap_cands, self.s.gap_pages, goal, round_no=round_no)
            new = await self._visit(res, ctx, crawl, chosen, [u for u, _, _ in gap_cands if u not in chosen])
            if not new:
                self._trace(res, f"round {round_no}: no new pages could be fetched, stopping")
                break
            self._trace(res, f"round {round_no}: filling gaps {gaps} with {[urlparse(p.final_url).path for p in new]}")
            try:
                refined = await self.llm.structured(
                    CompanyExtraction, REFINE_SYSTEM, self._refine_prompt(res, crawl, data, new, gaps), res.usage
                )
            except Exception as exc:
                res.errors.append(f"round {round_no} refinement failed, keeping round-1 data: {exc}"[:300])
                break
            data = self._merge(data, refined)
            self._ground(res, data, crawl)
            res.data = data

        # ---- Finalise -------------------------------------------------------------------
        if self.llm.model != self.s.model:
            self._trace(res, f"primary model {self.s.model} unavailable; used fallback model {self.llm.model}")
            res.model = f"{self.s.provider}:{self.llm.model} (fallback)"
        await self._search_linkedin(res, data)
        data.contact_emails.sort()
        self._score(res, data)
        res.data = data
        res.status = "success" if data.key_people and data.contact_emails else "partial"

    # ------------------------------------------------------------------ #
    # Browsing                                                            #
    # ------------------------------------------------------------------ #

    async def _fetch_homepage(self, res: EnrichmentResult, ctx: Optional[BrowserSession]) -> Optional[FetchResult]:
        for url in (f"https://{res.domain}", f"https://www.{res.domain}", f"http://{res.domain}"):
            r = await self.fetcher.fetch(url, ctx)
            res.pages.append(self._page_record(r))
            if r.ok:
                return r
            res.errors.append(f"{url}: {r.error}")
        return None

    def _allowed(self, crawl: _Crawl, url: str) -> bool:
        return not self.s.respect_robots or crawl.meta.allowed(url)

    async def _visit(
        self, res: EnrichmentResult, ctx: Optional[BrowserSession], crawl: _Crawl, urls: list[str], backups: list[str]
    ) -> list[FetchResult]:
        """Fetch `urls` concurrently; for each one that fails, try the next backup URL instead."""
        sem = asyncio.Semaphore(3)

        async def grab(u: str) -> FetchResult:
            async with sem:
                return await self.fetcher.fetch(u, ctx)

        new: list[FetchResult] = []
        todo = [u for u in urls if _key(u) not in crawl.visited]
        backups = [u for u in backups if _key(u) not in crawl.visited and u not in todo]
        for _attempt in range(2):  # initial batch + one backfill batch
            if not todo:
                break
            for u in todo:
                crawl.visited.add(_key(u))
            results = await asyncio.gather(*(grab(u) for u in todo))
            failed = 0
            for r in results:
                rec = self._page_record(r)
                md = crawl.add_page(r, self.s.max_chars_per_page)
                rec.chars_clean = len(md or "")
                res.pages.append(rec)
                if md is not None:
                    new.append(r)
                elif not r.ok:
                    failed += 1
                    res.errors.append(f"{r.url}: {r.error}")
            todo = [u for u in backups if _key(u) not in crawl.visited][:failed]
            backups = backups[failed:]
            if todo:
                self._trace(res, f"backfilling {failed} failed page(s) with {todo}")
        return new

    async def _choose_pages(
        self, res: EnrichmentResult, candidates: list[tuple[str, str, int]], k: int, goal: str, round_no: int
    ) -> list[str]:
        heuristic = [u for u, _, _ in candidates[:k]]
        if not self.s.use_llm_navigator or len(candidates) <= k or k == 0:
            return heuristic
        listing = "\n".join(f"- {u}  (link text: {a or 'n/a'})" for u, a, _ in candidates)
        prompt = (f"Company domain: {res.domain}\nGoal: find {goal}.\nCandidate URLs:\n{listing}\n\n"
                  f"Choose up to {k} URLs, best first.")
        try:
            choice = await self.llm.structured(NavigationChoice, NAVIGATOR_SYSTEM, prompt, res.usage, max_repairs=1)
            allowed = {u for u, _, _ in candidates}
            picked = list(dict.fromkeys(u.rstrip("/") for u in choice.urls if u.rstrip("/") in allowed))[:k]
            if picked:
                self._trace(res, f"round {round_no} navigator: {choice.reasoning}")
                return picked + [u for u in heuristic if u not in picked][: k - len(picked)]
        except Exception as exc:
            res.errors.append(f"llm navigator failed, using heuristic ranking: {exc}"[:200])
        return heuristic

    # ------------------------------------------------------------------ #
    # Context building                                                    #
    # ------------------------------------------------------------------ #

    def _signals_header(self, res: EnrichmentResult, crawl: _Crawl) -> str:
        html = crawl.all_html
        emails = extract_emails(html)
        linkedin = extract_linkedin(html)
        people_li = [u for u in linkedin if "/in/" in u.lower()]
        company_li = [u for u in linkedin if "/company/" in u.lower()]
        jsonld: list[str] = []
        for p in crawl.pages:
            for person in extract_jsonld_people(p.html):
                desc = f"{person['name']} ({person['relation']}"
                desc += f", {person['job_title']}" if person["job_title"] else ""
                desc += f", {person['url']}" if "linkedin.com" in person["url"] else ""
                jsonld.append(desc + f", on {urlparse(p.final_url).path or '/'})")
        res.sources["emails_regex"] = emails[:25]
        if company_li:
            res.sources["company_linkedin"] = company_li[:3]
        if jsonld:
            res.sources["jsonld_people"] = list(dict.fromkeys(jsonld))[:20]
        return "\n".join([
            f"# Company website: {res.domain}",
            "Emails found on site: " + (", ".join(emails[:25]) or "none"),
            "LinkedIn URLs found on site: " + (", ".join(people_li[:25]) or "none"),
            "People in structured data (JSON-LD): " + ("; ".join(list(dict.fromkeys(jsonld))[:20]) or "none"),
        ])

    def _pages_block(self, pages: list[FetchResult], crawl: _Crawl, budget: int) -> str:
        page_md = dedupe_across_pages([(p.final_url, crawl.markdown[p.final_url]) for p in pages])
        allot = fair_share([len(md) for _, md in page_md], max(budget, 0))
        parts = [f"\n=== PAGE {urlparse(u).path or '/'} ===\n{md[:n]}" for (u, md), n in zip(page_md, allot)]
        return "".join(parts)[:budget]

    def _context(self, res: EnrichmentResult, crawl: _Crawl, pages: list[FetchResult]) -> str:
        header = self._signals_header(res, crawl)
        context = header + self._pages_block(pages, crawl, self.s.max_context_chars - len(header))
        raw = sum(len(p.html) for p in crawl.pages)
        res.token_savings = {
            "raw_html_tokens_est": int(raw // 4),
            "llm_context_tokens_est": approx_tokens(context),
            "reduction_pct": round(100 * (1 - len(context) / max(raw, 1)), 1),
        }
        return context

    def _refine_prompt(
        self, res: EnrichmentResult, crawl: _Crawl, data: CompanyExtraction, new: list[FetchResult], gaps: list[str]
    ) -> str:
        header = self._signals_header(res, crawl)
        current = json.dumps(data.model_dump(), ensure_ascii=False)
        budget = self.s.max_context_chars - len(header) - len(current)
        return (f"{header}\n\n# Current extraction\n{current}\n\n# Gaps to fill: {', '.join(gaps)}\n\n"
                f"# Additional pages{self._pages_block(new, crawl, budget)}")

    # ------------------------------------------------------------------ #
    # Post-processing                                                     #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _gaps(data: CompanyExtraction) -> list[str]:
        """Missing leadership = nobody with a founder/C-level/president role (a General Counsel
        alone doesn't tell a sales team who the decision-maker is)."""
        gaps = []
        if not any(_LEADER_ROLE.search(p.role or "") for p in data.key_people):
            gaps.append("leadership")
        if not data.contact_emails:
            gaps.append("emails")
        return gaps

    @staticmethod
    def _merge(old: CompanyExtraction, new: CompanyExtraction) -> CompanyExtraction:
        """The refined extraction wins, but nothing found in earlier rounds is lost."""
        emails = list(dict.fromkeys(new.contact_emails + old.contact_emails))
        people = {p.name.lower(): p for p in old.key_people}
        for p in new.key_people:
            prev = people.get(p.name.lower())
            if prev and not p.linkedin_url:
                p.linkedin_url = prev.linkedin_url
            people[p.name.lower()] = p
        return new.model_copy(update={"contact_emails": emails, "key_people": list(people.values())})

    def _ground(self, res: EnrichmentResult, data: CompanyExtraction, crawl: _Crawl) -> None:
        """Remove anything the LLM produced that isn't backed by the fetched content."""
        html = crawl.all_html
        regex_emails = extract_emails(html)
        linkedin = extract_linkedin(html)
        people_li = [u for u in linkedin if "/in/" in u.lower()]
        jsonld = [f"{p['name']} {p['job_title']}" for pg in crawl.pages for p in extract_jsonld_people(pg.html)]
        # Ground against what a human could see (page text) plus extracted signals - not against
        # minified JS bundles, where a surname like "Lane" could match by accident.
        corpus = "\n".join([*crawl.markdown.values(), *regex_emails, *linkedin, *jsonld]).lower()
        root = res.domain.split(".")[0]

        kept = [e for e in data.contact_emails if e in corpus]
        for e in sorted(set(data.contact_emails) - set(kept)):
            res.errors.append(f"dropped ungrounded email: {e}")
        personal = [e for e in kept if not is_generic_inbox(e)]
        if personal:  # the brief asks for generic inboxes; don't harvest individuals' addresses
            kept = [e for e in kept if e not in personal]
            res.errors.append(f"dropped {len(personal)} personal (non-generic) email address(es)")
        for e in regex_emails:  # site-owned inboxes the model missed
            if root in e.split("@")[-1] and e not in kept and is_generic_inbox(e):
                kept.append(e)
        data.contact_emails = kept

        people = []
        corpus_words = set(re.findall(r"[a-z0-9]+", corpus))
        for p in data.key_people:
            parts = p.name.split()
            if not p.role or _NON_LEADER_ROLE.match(p.role):
                res.errors.append(f"dropped {p.name}: role '{p.role or 'none'}' is not a stated leadership role")
                continue
            if p.source_type in ("testimonial_or_customer", "investor_or_advisor"):
                res.errors.append(f"dropped {p.source_type.replace('_', ' ')}: {p.name} ({p.role or 'n/a'})")
                continue
            ev_words = [w for w in re.findall(r"[a-z0-9]+", p.evidence.lower()) if len(w) > 2]
            if ev_words and sum(w in corpus_words for w in ev_words) / len(ev_words) < 0.7:
                res.errors.append(f"dropped person with unverifiable evidence: {p.name}")
                continue
            if parts and re.search(rf"\b{re.escape(parts[-1].lower())}\b", corpus):
                if p.linkedin_url and p.linkedin_url.lower().rstrip("/") not in corpus:
                    p.linkedin_url = None
                if not p.linkedin_url:  # match a profile URL found on-site by name
                    p.linkedin_url = next((u for u in people_li if matches_person(p.name, "", u)), None)
                people.append(p)
            else:
                res.errors.append(f"dropped ungrounded person: {p.name}")
        data.key_people = people

    async def _search_linkedin(self, res: EnrichmentResult, data: CompanyExtraction) -> None:
        if not self.searcher:
            return
        found = []
        if not data.key_people:  # nobody named on-site: try discovering leaders externally
            for name, role, url in await self.searcher.find_founders(data.company_name or res.domain):
                data.key_people.append(TeamMember(name=name, role=role, linkedin_url=url))
                found.append(f"{name} (discovered via search) -> {url}")
        for p in data.key_people[:6]:
            if p.linkedin_url:
                continue
            url = await self.searcher.find_profile(p.name, data.company_name or res.domain)
            if url:
                p.linkedin_url = url
                found.append(f"{p.name} -> {url}")
        if found:
            res.sources[f"linkedin_via_{self.searcher.backend}"] = found
            self._trace(res, f"LinkedIn search ({self.searcher.backend}) found {len(found)} profile(s)")
        elif any(not p.linkedin_url for p in data.key_people) or not data.key_people:
            self._trace(res, f"LinkedIn search ({self.searcher.backend}) found nothing"
                             + (" (search backend rate-limited)" if self.searcher.disabled else ""))
            if self.searcher.disabled:
                res.errors.append(f"LinkedIn search skipped: {self.searcher.backend} rate-limited this client; "
                                  "set TAVILY_API_KEY or SERPAPI_API_KEY for reliable lookups")

    def _score(self, res: EnrichmentResult, data: CompanyExtraction) -> None:
        """Blend the model's self-assessment with an objective completeness score."""
        if any(s.startswith("llm_self_assessment") for s in res.sources.get("confidence_breakdown", [])):
            return  # already scored (e.g. timeout path after finalisation)
        n_people = len(data.key_people)
        sentences = len(re.findall(r"[.!?](?:\s|$)", data.company_overview.strip()))
        completeness = (
            0.30 * (1.0 if sentences >= 2 else 0.5 if data.company_overview else 0.0)
            + 0.15 * (1.0 if len(data.target_audience) > 15 else 0.0)
            + 0.20 * (1.0 if data.contact_emails else 0.0)
            + 0.25 * min(n_people / 3, 1.0)
            + 0.10 * (sum(1 for p in data.key_people if p.linkedin_url) / n_people if n_people else 0.0)
        )
        ok_pages = sum(1 for p in res.pages if p.ok)
        coverage = min(ok_pages / max(self.s.max_pages_per_site, 1), 1.0)
        llm_score = data.confidence_score
        data.confidence_score = round(0.4 * llm_score + 0.45 * completeness + 0.15 * coverage, 2)
        res.sources["confidence_breakdown"] = [
            f"llm_self_assessment={llm_score:.2f}",
            f"field_completeness={completeness:.2f}",
            f"page_coverage={coverage:.2f}",
        ]

    @staticmethod
    def _page_record(r: FetchResult) -> PageResult:
        title = page_title(r.html) if r.html else None
        return PageResult(
            url=r.url, status=r.status, ok=r.ok, fetched_with=r.via, title=title,
            chars_raw_html=len(r.html), error=r.error,
        )
