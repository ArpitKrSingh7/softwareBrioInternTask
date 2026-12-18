"""Self-contained HTML report (no external assets) for reviewing a run in the browser."""

from __future__ import annotations

from datetime import datetime, timezone
from html import escape
from pathlib import Path
from urllib.parse import urlparse

from .models import EnrichmentResult

_CSS = """
:root{--bg:#f7f7f5;--card:#fff;--fg:#1c1c1a;--muted:#6b6b66;--line:#e4e4df;--accent:#2f5bd3;
--ok:#1f7a4d;--okbg:#e3f3ea;--warn:#8a5a00;--warnbg:#fbf0d9;--bad:#a12b2b;--badbg:#f8e1e1;--bar:#e9e9e4}
@media (prefers-color-scheme:dark){:root{--bg:#141413;--card:#1d1d1b;--fg:#ececE8;--muted:#9a9a93;
--line:#2e2e2b;--accent:#7c9cf5;--ok:#6fd39d;--okbg:#17301f;--warn:#e9b75a;--warnbg:#33290f;--bad:#f08a8a;
--badbg:#3a1a1a;--bar:#2b2b28}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
.wrap{max-width:1080px;margin:0 auto;padding:32px 16px 64px}
h1{font-size:24px;margin:0 0 4px}h2{font-size:20px;margin:0}h3{font-size:13px;text-transform:uppercase;
letter-spacing:.06em;color:var(--muted);margin:20px 0 8px}
.sub{color:var(--muted);margin:0 0 24px}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin-bottom:28px}
.stat{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.stat b{display:block;font-size:22px}.stat span{color:var(--muted);font-size:13px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:22px;margin-bottom:20px}
.head{display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between}
.badge{font-size:12px;font-weight:600;padding:3px 10px;border-radius:999px}
.success{color:var(--ok);background:var(--okbg)}.partial{color:var(--warn);background:var(--warnbg)}
.failed{color:var(--bad);background:var(--badbg)}
.domain{color:var(--muted);font-size:14px;margin-left:6px}
.conf{display:flex;align-items:center;gap:8px;font-size:13px;color:var(--muted)}
.bar{width:120px;height:8px;background:var(--bar);border-radius:99px;overflow:hidden}
.bar i{display:block;height:100%;background:var(--accent)}
p{margin:0}.grid{display:grid;grid-template-columns:1fr 1fr;gap:0 28px}
@media (max-width:720px){.grid{grid-template-columns:1fr}}
table{width:100%;border-collapse:collapse;font-size:14px}
td,th{text-align:left;padding:7px 8px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--muted);font-weight:500;font-size:12px}
a{color:var(--accent);text-decoration:none}a:hover{text-decoration:underline}
.chips{display:flex;flex-wrap:wrap;gap:6px}.chip{border:1px solid var(--line);border-radius:6px;
padding:2px 8px;font-size:13px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
.empty{color:var(--muted);font-style:italic}
.meta{display:flex;flex-wrap:wrap;gap:18px;margin-top:18px;padding-top:14px;border-top:1px solid var(--line);
font-size:13px;color:var(--muted)}
details{margin-top:12px}summary{cursor:pointer;color:var(--muted);font-size:13px}
ol,ul{margin:8px 0 0;padding-left:20px;font-size:13px}.err{color:var(--bad)}
.code{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px}
.tablewrap{overflow-x:auto}.ev{color:var(--muted);font-size:13px;max-width:380px}
"""


def _people(r: EnrichmentResult) -> str:
    if not r.data or not r.data.key_people:
        return '<p class="empty">No leadership named on the site.</p>'
    rows = "".join(
        f"<tr><td>{escape(p.name)}</td><td>{escape(p.role or '-')}</td>"
        f'<td class="ev">{escape(p.evidence) or "-"}</td><td>'
        + (f'<a href="{escape(p.linkedin_url)}" target="_blank" rel="noopener">profile</a>'
           if p.linkedin_url else '<span class="empty">-</span>')
        + "</td></tr>"
        for p in r.data.key_people
    )
    return f'<div class="tablewrap"><table><tr><th>Name</th><th>Role</th><th>Evidence on site</th><th>LinkedIn</th></tr>{rows}</table></div>'


def _pages(r: EnrichmentResult) -> str:
    rows = "".join(
        f'<tr><td class="code">{escape(urlparse(p.url).path or "/")}</td>'
        f'<td>{p.status or "-"}</td><td>{"ok" if p.ok else escape(p.error or "failed")}</td>'
        f"<td>{p.fetched_with or '-'}</td><td>{p.chars_raw_html:,}</td><td>{p.chars_clean:,}</td></tr>"
        for p in r.pages
    )
    return ('<div class="tablewrap"><table><tr><th>Path</th><th>HTTP</th><th>Result</th><th>Via</th>'
            f"<th>Raw HTML chars</th><th>Clean chars</th></tr>{rows}</table></div>")


def _card(r: EnrichmentResult) -> str:
    d = r.data
    name = escape(d.company_name) if d else escape(r.domain)
    conf = d.confidence_score if d else 0.0
    emails = ("".join(f'<span class="chip">{escape(e)}</span>' for e in d.contact_emails)
              if d and d.contact_emails else '<span class="empty">None found</span>')
    body = (
        f'<div class="grid"><div><h3>Overview</h3><p>{escape(d.company_overview)}</p></div>'
        f'<div><h3>Target audience / ICP</h3><p>{escape(d.target_audience)}</p></div></div>'
        f'<h3>Contact emails</h3><div class="chips">{emails}</div>'
        f"<h3>Key people</h3>{_people(r)}"
        f'<h3>Confidence</h3><p>{escape(d.confidence_reason)}'
        f' <span class="code">({escape(", ".join(r.sources.get("confidence_breakdown", [])))})</span></p>'
        if d else '<p class="empty">No data extracted.</p>'
    )
    trace = "".join(f"<li>{escape(t)}</li>" for t in r.trace)
    errors = "".join(f'<li class="err">{escape(e)}</li>' for e in r.errors)
    savings = r.token_savings.get("reduction_pct")
    return f"""
<section class="card">
  <div class="head">
    <div><h2>{name}<span class="domain">{escape(r.domain)}</span></h2></div>
    <div style="display:flex;gap:14px;align-items:center">
      <div class="conf">confidence <div class="bar"><i style="width:{conf * 100:.0f}%"></i></div> {conf:.2f}</div>
      <span class="badge {escape(r.status)}">{escape(r.status)}</span>
    </div>
  </div>
  {body}
  <div class="meta">
    <span>{sum(p.ok for p in r.pages)}/{len(r.pages)} pages ok</span>
    <span>{r.usage.llm_calls} LLM calls</span>
    <span>{r.usage.total_tokens:,} tokens</span>
    <span>${r.usage.estimated_cost_usd:.5f}</span>
    <span>{r.duration_seconds:.1f}s</span>
    {f"<span>{savings}% smaller than raw HTML</span>" if savings is not None else ""}
  </div>
  <details><summary>Agent trace ({len(r.trace)} steps)</summary><ol>{trace}</ol></details>
  <details><summary>Pages visited ({len(r.pages)})</summary>{_pages(r)}</details>
  {f'<details><summary>Warnings and errors ({len(r.errors)})</summary><ul>{errors}</ul></details>' if errors else ''}
</section>"""


def write_html(results: list[EnrichmentResult], path: Path, model: str) -> None:
    tokens = sum(r.usage.total_tokens for r in results)
    cost = sum(r.usage.estimated_cost_usd for r in results)
    ok = sum(r.status == "success" for r in results)
    when = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    model_names = ", ".join(m.split(":", 1)[-1] for m in model.split(", "))
    stats = "".join(
        f'<div class="stat"><b>{v}</b><span>{k}</span></div>'
        for k, v in [("domains", len(results)), ("fully enriched", ok), ("tokens", f"{tokens:,}"),
                     ("est. cost", f"${cost:.4f}"), ("model", f'<small style="font-size:15px">{escape(model_names)}</small>')]
    )
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Lead enrichment report</title>
<style>{_CSS}</style></head><body><div class="wrap">
<h1>Lead enrichment report</h1><p class="sub">Generated {when}</p>
<div class="stats">{stats}</div>
{''.join(_card(r) for r in results)}
</div></body></html>"""
    path.write_text(html, encoding="utf-8")
