# Autonomous Lead Enrichment Agent

Give it a list of company domains. For each one, a headless browser reads the company's public website. An agent decides which pages to read, and comes back for a second pass when data is missing. The cleaned page text then goes to an LLM, which extracts structured lead data that is validated against a schema:

| Field | Description |
|---|---|
| `company_overview` | A two-sentence summary of what the company does |
| `target_audience` | Who the product is built for (the ICP) |
| `contact_emails` | Generic public inboxes found on the site (contact@, support@, security@…). Personal addresses are excluded |
| `key_people` | Founders and executives: name, role, and LinkedIn URL. The URL comes from the site, or from a web search if the site doesn't link it |
| `confidence_score` | 0.0–1.0. A blend of the LLM's own estimate, how many fields were filled, and how many pages loaded |

**Demo video (2 min):** https://youtu.be/-HNb5ZxBXb4

Each run writes three files:
- **`output.json`**: the full record for each domain, including pages visited, the agent's step-by-step trace, errors, tokens, cost and token savings.
- **`output.csv`**: one flat row per domain.
- **`report.html`**: a single-file visual report that needs no server. Open it in any browser.

## Results on the assignment domains

These results are from the sample run in `output.json`, `output.csv` and `report.html`.

| Domain | Status | Confidence | Generic emails | Leaders found | Tokens | Est. cost |
|---|---|---|---|---|---|---|
| postman.com | success | 0.98 | `help@`, `info@`, `info-jp@` | Abhinav Asthana (CEO & Co-Founder), Ankit Sobti (CTO & Co-Founder), Abhijit Kane (Co-Founder), all with LinkedIn URLs | 7.1k | $0.0009 |
| supabase.com | success | 0.84 | `security@`, `privacy@`, `legal@`, `abuse@`, `help-events@` | Paul Copplestone (CEO & Co-Founder) | 13.7k | $0.0017 |
| vapi.ai | partial | 0.82 | `support@vapi.ai` | none: no page states a leader's role | 12.6k | $0.0016 |

All three domains together cost under **half a cent**. The page text sent to the LLM is **99.2–99.8% smaller** than the raw HTML.

Examples of what the agent did on this run:
- **Supabase** names its founder only in its blog. Round 1 read the homepage, `/company`, contact and pricing pages, and found no founder or C-level person. In round 2 the agent took `/blog/supabase-series-f` from the sitemap, a page the homepage doesn't link to, and found *"Paul Copplestone, CEO and Co-Founder"*.
- **Vapi** doesn't link its support page from the homepage either. The sitemap surfaced `/support`, which contains `support@vapi.ai`. In round 2 the agent read the Series B post and the careers page looking for leaders, but neither states a leader's role.
- **Vapi's homepage** quotes customers, for example *"… — Jason Mitura, VP of Software Development"*. These were tagged `testimonial_or_customer` and dropped, so they weren't reported as Vapi leadership.
- **Model fallback:** while this sample was generated, the free daily quota for `openai/gpt-oss-120b` on Groq ran out. The client switched to `openai/gpt-oss-20b` and the run finished without manual intervention. `output.json` records this in `models_used` and in each domain's `trace`.

## Architecture

```
main.py                   CLI: argparse, rich terminal summary, writes JSON/CSV/HTML
lead_enricher/
  config.py               .env settings + provider presets (Groq/OpenAI/Together/OpenRouter/Ollama)
  models.py               Pydantic schemas: LLM contract (CompanyExtraction, NavigationChoice) + output records
  browser.py              Playwright fetcher: retries/backoff, bot-wall detection, crash recovery, httpx fallback
  sitemap.py              robots.txt (honoured) + sitemap.xml / sitemap-index discovery, time-boxed
  discovery.py            Link scoring for round 1, gap-targeted scoring for round 2
  preprocess.py           HTML -> clean markdown, JSON-LD people, regex emails/LinkedIn, budget splitting
  llm.py                  Structured outputs with mode fallback + validation-repair loop + cost tracking
  search.py               LinkedIn lookup: Tavily -> SerpAPI -> DuckDuckGo
  agent.py                The per-domain agent (rounds, grounding, scoring)
  pipeline.py             Concurrent batch runner, JSON/CSV writers
  report.py               Self-contained HTML report
tests/                    21 offline tests incl. an end-to-end agent run on a fake site + fake LLM
domains.txt               Example input file
pyproject.toml            Package metadata + pytest config (requirements.txt mirrors the dependencies)
.env.example              Template for your .env
```

### Agent loop (one domain)

```
             ┌──────────────── homepage (Playwright) ─────────────┐   in parallel:
             │                                                    │   robots.txt + sitemap
             ▼                                                    ▼
   Round 1   rank candidates (homepage links + sitemap, robots-filtered)
             → LLM navigator picks up to N pages (heuristic fallback)
             → fetch concurrently; any 404/timeout slot is backfilled with the next candidate
             → clean markdown + signals (regex emails, LinkedIn URLs, JSON-LD people)
             → LLM structured extraction → grounding
             │
   Round 2   gaps? (no founder/C-level found, or no emails)
             → rank *unvisited* pages for those gaps (funding posts, about/team pages,
               contact/support/privacy pages) → LLM navigator → fetch
             → LLM refines the existing extraction (merge: nothing found earlier is lost)
             │
   Finalise  LinkedIn search for leaders without a profile → blended confidence score
```

Every decision is written to `trace` in the output. For example, Supabase's trace includes *"round 2: filling gaps ['leadership'] with ['/contribute/about', '/blog/supabase-series-f', '/careers']"*.

### Step-by-step details

1. **Browsing.**
   - Each domain gets its own isolated Chromium session. Images, fonts and media are blocked so pages load faster.
   - After loading, the browser waits briefly for the network to go quiet (capped at 6 s) and scrolls the page so lazy-loaded sections render.
   - The homepage is tried at `https://`, then `www.`, then `http://`.
2. **Discovery.**
   - Links are scored by keyword (about, team, leadership, contact, pricing…). Pages that don't help, such as login, legal, docs and other-language versions, score lower.
   - Sitemap entries are added as candidates, so pages the homepage never links to can still be found.
   - Common paths like `/about` are guessed only when the site has no sitemap. This avoids wasting page slots on 404s.
3. **Pre-processing (saves tokens).**
   - Removes `script/style/svg/nav/header/footer/form/pre`, cookie and modal banners, and HTML comments.
   - Converts what's left to markdown, collapses whitespace, and adds the page's meta description at the top.
   - Drops lines already seen on an earlier page (shared banners and CTAs).
   - Splits the character budget across pages: short pages take only what they need and the leftover goes to longer pages.
   - Pulls emails, LinkedIn URLs and JSON-LD `Person` entries (founders, authors) out of the **raw** HTML first, so cleaning doesn't lose them.
4. **Structured extraction.**
   - The Pydantic schema is converted to a strict JSON Schema: `$defs` inlined, every field required, `additionalProperties: false`.
   - Modes are tried in order: `response_format=json_schema` (strict), then a forced tool call, then `json_object` with the schema in the prompt. A mode the provider rejects is skipped for the rest of the run.
   - If Pydantic rejects the output, the validation errors go back to the model with a request to fix it (up to 2 retries).
5. **Grounding.**
   - Every email must appear in the fetched content, and only generic inboxes are kept. Personal addresses are dropped.
   - Every person needs a stated leadership role and a verbatim evidence snippet that can be checked against the page. People tagged as testimonials, customers or investors are dropped.
   - Every person's surname must appear as a whole word in the visible page text or in the extracted structured data. Minified JS doesn't count.
   - LinkedIn URLs found on the site are matched to people by name.
   - Anything dropped is listed in `errors`.
6. **Confidence score.** `0.40 × LLM self-assessment + 0.45 × field completeness + 0.15 × page coverage`. The breakdown is saved in `sources.confidence_breakdown`.

### Resilience

| Problem | How it's handled |
|---|---|
| Timeouts / 5xx / 429 from sites | Up to 2 retries with exponential backoff and jitter; if the browser still fails, one plain `httpx` request is tried |
| 404 / 410 | No retry. The page slot is backfilled with the next-best candidate |
| DNS / TLS errors | Fail at once, no retry |
| Bot walls (Cloudflare, captcha, "Access denied") | Detected from the page text and status; retried, then the HTTP fallback is tried |
| Chromium crash | The browser and the domain's session are relaunched automatically on next use |
| Slow or huge sitemaps | Time-boxed; whatever was collected before the limit is used |
| LLM per-minute rate limits | The client waits the "try again in Ns" time the provider gives, then retries (on top of the SDK's own backoff) |
| LLM daily quota exhausted / model retired | Switches automatically to `LLM_FALLBACK_MODEL` (on Groq, `openai/gpt-oss-20b`) |
| Unsupported structured-output mode / malformed JSON | The next mode in the list is used, then the repair loop runs |
| One domain hangs | A per-domain time limit (`DOMAIN_TIMEOUT_S`) returns whatever was extracted so far |
| Any unexpected exception | Caught per domain. That domain is marked `failed` or `partial`, and the batch continues |

## Setup

Requires Python 3.10+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # or: pip install -e ".[dev]"
playwright install chromium            # add --with-deps on a fresh Linux machine
cp .env.example .env                   # then add one API key (see below)
```

### Environment variables (`.env`)

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `groq` | `groq`, `openai`, `together`, `openrouter` or `ollama` |
| `GROQ_API_KEY` / `OPENAI_API_KEY` / … | – | Key for the chosen provider (free Groq key: https://console.groq.com/keys) |
| `LLM_MODEL` | provider preset | e.g. `openai/gpt-oss-120b` on Groq, `gpt-4o-mini` on OpenAI |
| `LLM_FALLBACK_MODEL` | `openai/gpt-oss-20b` on Groq | Used automatically when the main model's quota runs out |
| `LLM_BASE_URL`, `LLM_API_KEY` | – | Any other OpenAI-compatible endpoint |
| `TAVILY_API_KEY` / `SERPAPI_API_KEY` | – | Optional. Gives reliable LinkedIn lookup; without one, DuckDuckGo is used and is often rate-limited |
| `MAX_PAGES_PER_SITE` | 6 | Pages read in round 1, including the homepage |
| `MAX_ROUNDS` / `GAP_PAGES` | 2 / 3 | Number of gap-filling rounds, and pages read per gap round |
| `MAX_CONTEXT_CHARS` | 24000 | Character budget for the LLM context |
| `CONCURRENCY` | 2 | Domains processed in parallel |
| `DOMAIN_TIMEOUT_S` | 240 | Time limit for each domain |
| `RESPECT_ROBOTS` | true | Skip subpages that robots.txt disallows |

To run without any API key, use a local model:

```bash
ollama pull qwen2.5:7b
LLM_PROVIDER=ollama python main.py
```

## Run

```bash
python main.py                                    # the 3 assignment domains -> output.json, output.csv, report.html
python main.py stripe.com linear.app -o out.json  # any domains
python main.py -i domains.txt --max-pages 8       # from a file (one domain per line)
python main.py --no-search --no-navigator -v      # heuristic-only navigation, verbose logs
python main.py --headed                           # watch the browser
pytest -q                                         # 21 offline tests, no network or key needed
```

## Output format (`output.json`, abridged excerpt of the sample run)

```json
{
  "model": "groq:openai/gpt-oss-120b",
  "models_used": [
    "groq:openai/gpt-oss-20b (fallback)"
  ],
  "summary": {
    "domains": 3,
    "succeeded": 2,
    "partial": 1,
    "failed": 0,
    "total_tokens": 33297,
    "total_estimated_cost_usd": 0.004203
  },
  "results": [
    {
      "domain": "supabase.com",
      "status": "success",
      "data": {
        "company_name": "Supabase",
        "company_overview": "Build production-grade applications with a Postgres database, Authenti ...",
        "target_audience": "Developers and product teams building backend services, real ...",
        "contact_emails": [
          "abuse@supabase.com",
          "help-events@supabase.com",
          "legal@supabase.com"
        ],
        "key_people": [
          {
            "name": "Paul Copplestone",
            "role": "CEO and Co-Founder",
            "linkedin_url": null,
            "source_type": "press_or_funding_post",
            "evidence": "Paul CopplestoneCEO and Co-Founder"
          }
        ],
        "confidence_score": 0.84,
        "confidence_reason": "..."
      },
      "pages": [
        {
          "url": "https://supabase.com/blog/supabase-series-f",
          "status": 200,
          "ok": true,
          "fetched_with": "playwright",
          "title": "Supabase Series F",
          "chars_raw_html": 183484,
          "chars_clean": 3748,
          "error": null
        }
      ],
      "usage": {
        "llm_calls": 4,
        "prompt_tokens": 11421,
        "completion_tokens": 2265,
        "total_tokens": 13686,
        "estimated_cost_usd": 0.00167
      },
      "token_savings": {
        "raw_html_tokens_est": 626694,
        "llm_context_tokens_est": 5234,
        "reduction_pct": 99.2
      },
      "trace": [
        "round 2: filling gaps ['leadership'] with ['/contribute/about', '/blog/supabase-series-f', '/careers']"
      ],
      "sources": {
        "emails_regex": [
          "..."
        ],
        "jsonld_people": [
          "Paul Copplestone (author, on /blog/supabase-series-f)"
        ],
        "confidence_breakdown": [
          "llm_self_assessment=0.90",
          "field_completeness=0.73",
          "page_coverage=1.00"
        ]
      },
      "errors": [
        "..."
      ]
    }
  ]
}
```

## Design decisions

- **Two passes instead of a bigger crawl.** Reading 15 pages per site costs more and dilutes the context. The second pass reads only the pages that can fill a specific missing field.
- **The LLM navigates, but only from a fixed list.** The navigator picks from the ranked candidate URLs, so it can't make up a URL. If the navigator call fails, the heuristic ranking is used instead.
- **A wrong lead is worse than a missing one.** The prompt excludes investors, customers and blog authors unless their role is stated. Grounding then removes anything that isn't on the page. That's why vapi.ai has no leaders: its Series B post shows only an author byline, not a role.
- **Works with several providers.** Any OpenAI-compatible endpoint works, and if a model doesn't support a structured-output mode, the next mode is used automatically.

## Limitations

- Without `TAVILY_API_KEY` or `SERPAPI_API_KEY`, the LinkedIn lookup uses DuckDuckGo, which usually rate-limits automated clients. That's why Paul Copplestone (Supabase) has no LinkedIn URL in the sample output. Adding a free Tavily key fixes this.
- Team pages that only appear after clicking (modals, tabs) would need click-driven navigation.
- Cost estimates use the price table in `llm.py`. Update it if provider prices change.
