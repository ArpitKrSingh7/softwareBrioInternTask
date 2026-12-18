"""End-to-end agent test with a fake website and a fake LLM (no network)."""

import asyncio
import csv
import json

from lead_enricher import agent as agent_mod
from lead_enricher.agent import EnrichmentAgent
from lead_enricher.browser import FetchResult
from lead_enricher.config import Settings
from lead_enricher.models import CompanyExtraction, NavigationChoice, TeamMember, UsageStats
from lead_enricher.pipeline import write_csv, write_json
from lead_enricher.report import write_html
from lead_enricher.sitemap import SiteMeta

SITE = {
    "https://acme.dev": """<html><head><title>Acme &amp; Co</title></head><body>
        <nav><a href="/about">About</a><a href="/team">Team</a><a href="/pricing">Pricing</a></nav>
        <main><h1>Acme builds payment APIs</h1><p>For fintech developers.</p></main></body></html>""",
    "https://acme.dev/about": "<html><body><main><p>Acme was founded in 2020.</p></main></body></html>",
    "https://acme.dev/pricing": "<html><body><main><p>Free tier, Pro $20.</p></main></body></html>",
    "https://acme.dev/contact": "<html><body><main><p>Write to hello@acme.dev</p></main></body></html>",
    "https://acme.dev/blog/series-a": """<html><head><script type="application/ld+json">
        {"@type": "BlogPosting", "author": {"@type": "Person", "name": "Jane Roe", "jobTitle": "CEO"}}
        </script></head><body><main><p>Jane Roe, CEO and Co-Founder, announces our Series A.</p></main></body></html>""",
}
SITEMAP = ["https://acme.dev/about", "https://acme.dev/team", "https://acme.dev/pricing",
           "https://acme.dev/contact", "https://acme.dev/blog/series-a"]


class FakeFetcher:
    http = None

    def __init__(self):
        self.requested = []

    async def new_context(self):
        return None

    async def fetch(self, url, session):
        self.requested.append(url)
        html = SITE.get(url.rstrip("/"))
        if html is None:
            return FetchResult(url=url, final_url=url, status=404, error="HTTP 404", via="httpx")
        return FetchResult(url=url, final_url=url, html=html, status=200, ok=True, via="httpx")


class FakeLLM:
    model = "fake-model"

    def __init__(self):
        self.calls = 0

    async def structured(self, schema, system, user, usage: UsageStats, **_):
        self.calls += 1
        usage.llm_calls += 1
        usage.total_tokens += 100
        if schema is NavigationChoice:
            return NavigationChoice(reasoning="test", urls=[])  # forces heuristic ranking
        if "Current extraction" not in user:  # round 1: misses leaders + hallucinates
            return CompanyExtraction(
                company_name="Acme", company_overview="Acme builds payment APIs. It serves fintechs.",
                target_audience="Fintech developers building payment flows",
                contact_emails=["ceo@made-up.com"],
                key_people=[TeamMember(name="Ghost Person", role="CEO"),
                            TeamMember(name="Pat Quote", role="VP Engineering", source_type="testimonial_or_customer")],
                confidence_score=0.5, confidence_reason="round 1",
            )
        assert "series-a" in user.lower() and "Jane Roe" in user  # round 2 saw the gap page + JSON-LD
        return CompanyExtraction(
            company_name="Acme", company_overview="Acme builds payment APIs. It serves fintechs.",
            target_audience="Fintech developers building payment flows",
            contact_emails=["hello@acme.dev"],
            key_people=[TeamMember(name="Jane Roe", role="CEO and Co-Founder", source_type="press_or_funding_post",
                                   evidence="Jane Roe, CEO and Co-Founder, announces our Series A.")],
            confidence_score=0.9, confidence_reason="round 2",
        )


def test_agent_end_to_end(monkeypatch, tmp_path):
    async def fake_meta(http, base):
        return SiteMeta(sitemap_urls=SITEMAP)

    monkeypatch.setattr(agent_mod, "load_site_meta", fake_meta)
    monkeypatch.setenv("GROQ_API_KEY", "test")
    settings = Settings()
    settings.max_pages_per_site = 3
    settings.use_search = False
    fetcher, llm = FakeFetcher(), FakeLLM()
    res = asyncio.run(EnrichmentAgent(settings, fetcher, llm, None).run("https://www.acme.dev/"))

    assert res.domain == "acme.dev"
    assert res.status == "success"
    # /team 404s in round 1 and its slot is backfilled with the next candidate
    assert any(p.url.endswith("/team") and p.status == 404 for p in res.pages)
    assert any("backfilling" in t for t in res.trace)
    # hallucinations from round 1 are dropped by grounding
    assert any("ceo@made-up.com" in e for e in res.errors)
    assert any("Ghost Person" in e for e in res.errors)
    assert any("testimonial or customer: Pat Quote" in e for e in res.errors)
    # round 2 filled the leadership gap from the funding post
    assert [p.name for p in res.data.key_people] == ["Jane Roe"]
    assert res.data.contact_emails == ["hello@acme.dev"]
    assert res.pages[0].title == "Acme & Co"
    assert 0 < res.data.confidence_score <= 1

    write_json([res], tmp_path / "out.json", settings)
    write_csv([res], tmp_path / "out.csv")
    write_html([res], tmp_path / "report.html", "groq:test")
    html = (tmp_path / "report.html").read_text()
    assert "Jane Roe" in html and "announces our Series A" in html and "<script" not in html
    payload = json.loads((tmp_path / "out.json").read_text())
    assert payload["summary"]["succeeded"] == 1
    row = next(csv.DictReader((tmp_path / "out.csv").open()))
    assert row["domain"] == "acme.dev" and "Jane Roe" in row["key_people"]


def test_unreachable_domain_never_raises(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test")
    settings = Settings()
    res = asyncio.run(EnrichmentAgent(settings, FakeFetcher(), FakeLLM(), None).run("nope.invalid"))
    assert res.status == "failed" and res.data is None
    assert any("homepage unreachable" in e for e in res.errors)
