"""Offline unit tests (no network, no LLM key needed): pytest -q"""

import asyncio
import json
from types import SimpleNamespace

import httpx
import openai
import pytest

from lead_enricher.browser import looks_like_bot_wall
from lead_enricher.config import Settings
from lead_enricher.discovery import rank_candidates, score_link
from lead_enricher.llm import LLMClient, strict_schema
from lead_enricher.models import CompanyExtraction, UsageStats
from lead_enricher.preprocess import extract_emails, extract_linkedin, extract_links, html_to_markdown
from lead_enricher.search import matches_person

HTML = """
<html><head><title>Acme</title><style>.x{color:red}</style><script>var a=1;</script></head>
<body>
 <nav><a href="/pricing">Pricing</a><a href="/about">About us</a><a href="https://twitter.com/acme">X</a></nav>
 <div class="cookie-banner">We use cookies</div>
 <main><h1>Acme builds rockets</h1><p>For   developers.</p><svg><path d="M0"/></svg>
 <p>Jane Doe, CEO <a href="https://www.linkedin.com/in/jane-doe-123/">in</a></p></main>
 <footer>Email <a href="mailto:hello@acme.com">hello@acme.com</a> logo@2x.png</footer>
</body></html>
"""


def test_markdown_strips_boilerplate():
    md, title = html_to_markdown(HTML, 10_000)
    assert title == "Acme"
    assert "# Acme builds rockets" in md
    assert "For developers." in md
    for junk in ("color:red", "var a", "cookies", "M0", "Pricing"):
        assert junk not in md


def test_regex_signals():
    assert extract_emails(HTML) == ["hello@acme.com"]
    assert extract_linkedin(HTML) == ["https://www.linkedin.com/in/jane-doe-123"]


def test_links_same_site_only():
    urls = [u for u, _ in extract_links(HTML, "https://acme.com/")]
    assert "https://acme.com/pricing" in urls and "https://acme.com/about" in urls
    assert not any("twitter" in u for u in urls)


def test_link_ranking():
    assert score_link("https://acme.com/about", "About") > score_link("https://acme.com/pricing", "Pricing")
    assert score_link("https://acme.com/privacy", "Privacy") < 0
    assert score_link("https://acme.com/blog/some-post", "About our team") < 0
    ranked = rank_candidates([("https://acme.com/team", "Team")], "https://acme.com")
    assert ranked[0][0] == "https://acme.com/team"
    assert any(u.endswith("/contact") for u, _, _ in ranked)  # guessed fallback


def test_bot_wall_detection():
    assert looks_like_bot_wall("<title>Just a moment...</title>", 403)
    assert not looks_like_bot_wall("<html>normal page</html>", 200)


def test_strict_schema_is_strict():
    js = strict_schema(CompanyExtraction)

    def check(node):
        if isinstance(node, dict):
            assert "$ref" not in node and "default" not in node
            if node.get("type") == "object" and "properties" in node:
                assert node["additionalProperties"] is False
                assert set(node["required"]) == set(node["properties"])
            for v in node.values():
                check(v)
        elif isinstance(node, list):
            for v in node:
                check(v)

    check(js)


def test_model_validation():
    data = CompanyExtraction(
        company_name="Acme", company_overview="A. B.", target_audience="Devs",
        contact_emails=["Hello@Acme.com", "hello@acme.com", "not-an-email"],
        key_people=[{"name": "Jane", "role": "CEO", "linkedin_url": "https://twitter.com/jane"}],
        confidence_score=0.5, confidence_reason="ok",
    )
    assert data.contact_emails == ["hello@acme.com"]
    assert data.key_people[0].linkedin_url is None
    with pytest.raises(Exception):
        CompanyExtraction(company_name="x", company_overview="x", target_audience="x",
                          confidence_score=1.5, confidence_reason="x")


def test_person_matching():
    assert matches_person("Paul Copplestone", "", "https://linkedin.com/in/paulcopplestone")
    assert not matches_person("Paul Copplestone", "John Smith - CEO", "https://linkedin.com/in/jsmith")


class _FakeCompletions:
    """Rejects json_schema mode, then returns invalid JSON once, then valid JSON via tool call."""

    def __init__(self):
        self.calls = []

    async def create(self, **kw):
        self.calls.append(kw)
        if kw.get("response_format", {}).get("type") == "json_schema":
            req = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
            raise openai.BadRequestError("json_schema not supported",
                                         response=httpx.Response(400, request=req), body=None)
        good = {"company_name": "Acme", "company_overview": "Acme builds rockets. For devs.",
                "target_audience": "Developers", "contact_emails": [], "key_people": [],
                "confidence_score": 0.7, "confidence_reason": "ok"}
        args = json.dumps(good) if len(self.calls) > 2 else json.dumps({**good, "confidence_score": 7})
        msg = SimpleNamespace(content=None, tool_calls=[SimpleNamespace(function=SimpleNamespace(arguments=args))])
        usage = SimpleNamespace(prompt_tokens=100, completion_tokens=20)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage)


def test_llm_mode_fallback_and_repair(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "test")
    client = LLMClient(Settings())
    fake = _FakeCompletions()
    client.client = SimpleNamespace(chat=SimpleNamespace(completions=fake))
    usage = UsageStats()
    out = asyncio.run(client.structured(CompanyExtraction, "sys", "user", usage))
    assert out.confidence_score == 0.7
    assert "json_schema" in client._unsupported
    assert usage.llm_calls == 2 and usage.total_tokens == 240 and usage.estimated_cost_usd > 0


def test_fair_share_redistributes_unused_budget():
    from lead_enricher.preprocess import fair_share
    assert fair_share([100, 5000, 5000], 3000) == [100, 1450, 1450]
    assert fair_share([10, 20], 1000) == [10, 20]
    assert sum(fair_share([4000] * 10, 3000)) <= 3000


def test_subdomain_detection_handles_multi_part_tlds():
    from lead_enricher.discovery import _is_subdomain
    assert not _is_subdomain("www.acme.co.uk") and not _is_subdomain("acme.com")
    assert _is_subdomain("docs.acme.com") and _is_subdomain("blog.acme.co.uk")


def test_sitemap_parsing():
    from lead_enricher.sitemap import parse_sitemap
    pages, kids = parse_sitemap("<urlset><url><loc>https://a.com/x</loc></url></urlset>")
    assert pages == ["https://a.com/x"] and kids == []
    pages, kids = parse_sitemap("<sitemapindex><sitemap><loc>https://a.com/s1.xml</loc></sitemap></sitemapindex>")
    assert pages == [] and kids == ["https://a.com/s1.xml"]


def test_jsonld_people():
    from lead_enricher.preprocess import extract_jsonld_people
    html = ('<script type="application/ld+json">{"@type":"Organization","founder":'
            '[{"@type":"Person","name":"Ann Lee","jobTitle":"CEO"}]}</script>')
    assert extract_jsonld_people(html) == [{"name": "Ann Lee", "relation": "founder", "job_title": "CEO", "url": ""}]


def test_page_title_ignores_svg_titles_and_entities():
    from lead_enricher.preprocess import page_title
    html = "<html><head><title>A &amp; B<!----></title></head><body><svg><title>Close banner</title></svg></body>"
    assert page_title(html) == "A & B"


def test_deep_sitemap_urls_are_not_round1_candidates():
    ranked = rank_candidates([], "https://acme.com", ["https://acme.com/about",
                                                     "https://acme.com/x/y/z/founder-template"])
    assert [u for u, _, _ in ranked] == ["https://acme.com/about"]


def test_rate_limit_switches_to_fallback_model(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "test")
    client = LLMClient(Settings())
    primary, fallback = client.model, client.fallback_model
    assert fallback and fallback != primary
    good = json.dumps({"company_name": "A", "company_overview": "A. B.", "target_audience": "Devs",
                       "contact_emails": [], "key_people": [], "confidence_score": 0.5, "confidence_reason": "x"})

    async def create(**kw):
        if kw["model"] == primary:
            req = httpx.Request("POST", "https://example.invalid")
            raise openai.RateLimitError("Rate limit reached in organization `org_secret123456`",
                                        response=httpx.Response(429, request=req), body=None)
        msg = SimpleNamespace(content=good, tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)],
                               usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5))

    client.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    out = asyncio.run(client.structured(CompanyExtraction, "sys", "user", UsageStats()))
    assert out.company_name == "A" and client.model == fallback


def test_error_text_redacts_account_ids():
    from lead_enricher.llm import _short
    assert "org_secret" not in _short(Exception("limit in organization `org_secret123456` reached"))


def test_retry_after_parsing():
    from lead_enricher.llm import _retry_after_seconds
    assert _retry_after_seconds("Please try again in 7.5s.") == 7.5
    assert _retry_after_seconds("Please try again in 1m2s") == 62
    assert _retry_after_seconds("try again in 850ms") == 0.85
    assert _retry_after_seconds("no hint") is None


def test_generic_inbox_detection():
    from lead_enricher.agent import is_generic_inbox
    for e in ("support@vapi.ai", "help-events@supabase.com", "info-jp@postman.com", "security@x.io"):
        assert is_generic_inbox(e)
    for e in ("amanda.martin@vapi.ai", "jimmy@vapi.ai", "mhar@vapi.ai"):
        assert not is_generic_inbox(e)
