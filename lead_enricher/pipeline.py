"""Batch runner: enrich many domains concurrently and write JSON/CSV output."""

from __future__ import annotations

import asyncio
import csv
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from .agent import EnrichmentAgent
from .browser import PageFetcher
from .config import Settings
from .llm import LLMClient
from .models import EnrichmentResult
from .search import LinkedInSearcher

log = logging.getLogger(__name__)


async def enrich_domains(domains: list[str], settings: Settings) -> list[EnrichmentResult]:
    llm = LLMClient(settings)
    searcher = (
        LinkedInSearcher(settings.tavily_api_key, settings.serpapi_api_key) if settings.use_search else None
    )
    sem = asyncio.Semaphore(settings.concurrency)
    try:
        async with PageFetcher(timeout_ms=settings.page_timeout_ms, headless=settings.headless) as fetcher:
            agent = EnrichmentAgent(settings, fetcher, llm, searcher)

            async def one(d: str) -> EnrichmentResult:
                async with sem:
                    log.info("Enriching %s ...", d)
                    r = await agent.run(d)
                    log.info("Done %s: %s in %.1fs, %d tokens, $%.5f", r.domain, r.status,
                             r.duration_seconds, r.usage.total_tokens, r.usage.estimated_cost_usd)
                    return r

            # return_exceptions: belt-and-braces; agent.run already never raises.
            raw = await asyncio.gather(*(one(d) for d in domains), return_exceptions=True)
    finally:
        if searcher:
            await searcher.close()

    results: list[EnrichmentResult] = []
    for d, r in zip(domains, raw):
        if isinstance(r, BaseException):
            results.append(EnrichmentResult(domain=d, status="failed", errors=[f"{type(r).__name__}: {r}"]))
        else:
            results.append(r)
    return results


def write_json(results: list[EnrichmentResult], path: Path, settings: Settings) -> None:
    total_tokens = sum(r.usage.total_tokens for r in results)
    total_cost = round(sum(r.usage.estimated_cost_usd for r in results), 6)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": f"{settings.provider}:{settings.model}",
        "models_used": sorted({r.model for r in results if r.model}),
        "summary": {
            "domains": len(results),
            "succeeded": sum(r.status == "success" for r in results),
            "partial": sum(r.status == "partial" for r in results),
            "failed": sum(r.status == "failed" for r in results),
            "total_tokens": total_tokens,
            "total_estimated_cost_usd": total_cost,
        },
        "results": [r.model_dump(mode="json") for r in results],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def write_csv(results: list[EnrichmentResult], path: Path) -> None:
    cols = ["domain", "status", "company_name", "company_overview", "target_audience", "contact_emails",
            "key_people", "confidence_score", "pages_ok", "total_tokens", "estimated_cost_usd", "errors"]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in results:
            d = r.data
            w.writerow({
                "domain": r.domain,
                "status": r.status,
                "company_name": d.company_name if d else "",
                "company_overview": d.company_overview if d else "",
                "target_audience": d.target_audience if d else "",
                "contact_emails": "; ".join(d.contact_emails) if d else "",
                "key_people": "; ".join(
                    f"{p.name} ({p.role or 'n/a'})" + (f" <{p.linkedin_url}>" if p.linkedin_url else "")
                    for p in d.key_people
                ) if d else "",
                "confidence_score": d.confidence_score if d else 0.0,
                "pages_ok": sum(p.ok for p in r.pages),
                "total_tokens": r.usage.total_tokens,
                "estimated_cost_usd": r.usage.estimated_cost_usd,
                "errors": " | ".join(r.errors)[:1000],
            })
