"""CLI entry point.

Examples:
    python main.py postman.com supabase.com vapi.ai
    python main.py --input domains.txt --output output.json --csv output.csv
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

from lead_enricher.config import Settings
from lead_enricher.pipeline import enrich_domains, write_csv, write_json
from lead_enricher.report import write_html

DEFAULT_DOMAINS = ["postman.com", "supabase.com", "vapi.ai"]
console = Console()


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Autonomous lead enrichment agent")
    p.add_argument("domains", nargs="*", help="Company domains (default: the 3 assignment targets)")
    p.add_argument("-i", "--input", type=Path, help="Text file with one domain per line")
    p.add_argument("-o", "--output", type=Path, default=Path("output.json"), help="JSON output path")
    p.add_argument("--csv", type=Path, default=Path("output.csv"), help="CSV output path ('' to skip)")
    p.add_argument("--html", type=Path, default=Path("report.html"), help="HTML report path ('' to skip)")
    p.add_argument("--max-pages", type=int, help="Max pages to visit per site (incl. homepage)")
    p.add_argument("--no-search", action="store_true", help="Disable external LinkedIn search")
    p.add_argument("--no-navigator", action="store_true", help="Use heuristic link ranking only")
    p.add_argument("--headed", action="store_true", help="Show the browser window")
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args(argv)


def load_domains(args: argparse.Namespace) -> list[str]:
    domains = list(args.domains)
    if args.input:
        domains += [ln.strip() for ln in args.input.read_text().splitlines()
                    if ln.strip() and not ln.startswith("#")]
    return list(dict.fromkeys(domains or DEFAULT_DOMAINS))  # dedupe, keep order


def print_summary(results) -> None:
    t = Table(title="Lead enrichment results", header_style="bold")
    for col, kw in [("Domain", {}), ("Status", {}), ("Conf.", {"justify": "right"}), ("Emails", {"justify": "right"}),
                    ("People", {"justify": "right"}), ("Pages ok", {"justify": "right"}),
                    ("Tokens", {"justify": "right"}), ("Cost $", {"justify": "right"}), ("Time s", {"justify": "right"})]:
        t.add_column(col, no_wrap=True, **kw)
    for r in results:
        d = r.data
        t.add_row(
            r.domain,
            {"success": "[green]success", "partial": "[yellow]partial"}.get(r.status, "[red]failed"),
            f"{d.confidence_score:.2f}" if d else "-",
            str(len(d.contact_emails)) if d else "-",
            str(len(d.key_people)) if d else "-",
            f"{sum(p.ok for p in r.pages)}/{len(r.pages)}",
            f"{r.usage.total_tokens:,}",
            f"{r.usage.estimated_cost_usd:.5f}",
            f"{r.duration_seconds:.1f}",
        )
    console.print(t)
    for r in results:
        d = r.data
        console.rule(f"[bold]{r.domain}[/bold]", align="left")
        if not d:
            console.print(f"  [red]no data[/red]: {r.errors[-1] if r.errors else 'unknown error'}")
            continue
        console.print(f"  [bold]Overview[/bold]  {d.company_overview}")
        console.print(f"  [bold]ICP[/bold]       {d.target_audience}")
        console.print(f"  [bold]Emails[/bold]    {', '.join(d.contact_emails) or '-'}")
        for p in d.key_people:
            console.print(f"  [bold]Person[/bold]    {p.name} - {p.role or '?'}"
                          + (f"  [dim]{p.linkedin_url}[/dim]" if p.linkedin_url else ""))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv if argv is not None else sys.argv[1:])
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(message)s", datefmt="%H:%M:%S",
        handlers=[RichHandler(console=console, show_path=False, rich_tracebacks=True)],
    )
    for noisy in ("httpx", "httpx2", "httpcore", "openai", "asyncio"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    settings = Settings()
    if args.max_pages:
        settings.max_pages_per_site = args.max_pages
    if args.no_search:
        settings.use_search = False
    if args.no_navigator:
        settings.use_llm_navigator = False
    if args.headed:
        settings.headless = False
    try:
        settings.validate()
    except ValueError as exc:
        console.print(f"[red]Config error:[/red] {exc}")
        return 2

    domains = load_domains(args)
    console.print(f"Model: [bold]{settings.provider}:{settings.model}[/bold]  Domains: {', '.join(domains)}")
    results = asyncio.run(enrich_domains(domains, settings))

    write_json(results, args.output, settings)
    written = [str(args.output)]
    if str(args.csv) not in ("", "."):
        write_csv(results, args.csv)
        written.append(str(args.csv))
    if str(args.html) not in ("", "."):
        used = sorted({r.model for r in results if r.model}) or [f"{settings.provider}:{settings.model}"]
        write_html(results, args.html, ", ".join(used))
        written.append(str(args.html))
    print_summary(results)
    total = sum(r.usage.estimated_cost_usd for r in results)
    console.print(f"Wrote [bold]{', '.join(written)}[/bold]  |  total est. cost ${total:.5f}")
    return 0 if any(r.status != "failed" for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
