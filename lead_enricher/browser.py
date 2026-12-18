"""Headless-browser page fetching with retries, bot-wall detection and an HTTP fallback."""

from __future__ import annotations

import asyncio
import logging
import random
from dataclasses import dataclass
from typing import Optional

import httpx
from playwright.async_api import Browser, BrowserContext, Page, Playwright
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import TimeoutError as PlaywrightTimeout
from playwright.async_api import async_playwright

log = logging.getLogger(__name__)

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)
_BLOCKED_RESOURCES = {"image", "media", "font"}
_BOT_WALL_MARKERS = (
    "just a moment...",
    "cf-browser-verification",
    "challenge-platform",
    "attention required! | cloudflare",
    "verify you are human",
    "are you a robot",
    "captcha-delivery",
    "access denied",
    "request unsuccessful. incapsula",
    "px-captcha",
)
_RETRYABLE_STATUS = {408, 425, 429, 500, 502, 503, 504}
_FATAL_ERRORS = ("ERR_NAME_NOT_RESOLVED", "ERR_CERT", "ERR_SSL", "ConnectError", "ERR_ADDRESS_UNREACHABLE")


@dataclass
class FetchResult:
    url: str
    final_url: str
    html: str = ""
    status: Optional[int] = None
    ok: bool = False
    via: str = "playwright"
    error: Optional[str] = None


def looks_like_bot_wall(html: str, status: Optional[int]) -> bool:
    head = html[:20_000].lower()
    if any(m in head for m in _BOT_WALL_MARKERS):
        # Real pages can mention "captcha" in passing; require short pages or a blocking status.
        return status in (403, 429, 503) or len(html) < 60_000
    return False


class PageFetcher:
    """Owns one Playwright browser; hands out one isolated context per domain."""

    def __init__(self, timeout_ms: int = 25_000, headless: bool = True, retries: int = 2) -> None:
        self.timeout_ms = timeout_ms
        self.headless = headless
        self.retries = retries
        self._pw: Optional[Playwright] = None
        self._browser: Optional[Browser] = None
        self._launch_lock = asyncio.Lock()
        self._closing = False
        self._http = httpx.AsyncClient(
            headers={"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"},
            follow_redirects=True,
            timeout=timeout_ms / 1000,
        )

    @property
    def http(self) -> httpx.AsyncClient:
        """Shared plain-HTTP client (robots.txt, sitemaps, fallback fetches)."""
        return self._http

    async def __aenter__(self) -> "PageFetcher":
        try:
            self._pw = await async_playwright().start()
            await self._launch()
        except Exception as exc:  # browser missing / sandbox issues -> HTTP-only mode
            log.warning("Playwright unavailable (%s); falling back to plain HTTP fetching.", exc)
            self._browser = None
        return self

    async def __aexit__(self, *exc: object) -> None:
        self._closing = True
        await self._http.aclose()
        for closer in (self._browser.close if self._browser else None, self._pw.stop if self._pw else None):
            if closer:
                try:
                    await closer()
                except Exception:
                    pass

    async def _launch(self) -> None:
        assert self._pw is not None
        self._browser = await self._pw.chromium.launch(
            headless=self.headless,
            args=["--disable-blink-features=AutomationControlled", "--disable-dev-shm-usage"],
        )
        self._browser.on("disconnected", lambda _: None if self._closing else
                         log.warning("Chromium disconnected; it will be relaunched on next use."))

    async def _ensure_browser(self) -> Optional[Browser]:
        """Relaunch Chromium if it crashed or was closed (one relaunch at a time)."""
        if not self._pw:
            return None
        async with self._launch_lock:
            if not self._browser or not self._browser.is_connected():
                try:
                    await self._launch()
                    log.info("Chromium relaunched.")
                except Exception as exc:
                    log.warning("Chromium relaunch failed (%s); using plain HTTP.", exc)
                    self._browser = None
        return self._browser

    async def _make_context(self) -> Optional[BrowserContext]:
        browser = await self._ensure_browser()
        if not browser:
            return None
        ctx = await browser.new_context(
            user_agent=USER_AGENT,
            viewport={"width": 1366, "height": 900},
            locale="en-US",
            java_script_enabled=True,
        )
        await ctx.add_init_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined});")

        async def _block(route):  # skip heavy assets: faster loads, less bandwidth
            if route.request.resource_type in _BLOCKED_RESOURCES:
                await route.abort()
            else:
                await route.continue_()

        await ctx.route("**/*", _block)
        return ctx

    async def new_context(self) -> Optional["BrowserSession"]:
        """One isolated, self-healing browser session per domain (None = HTTP-only mode)."""
        if not self._pw:
            return None
        try:
            ctx = await self._make_context()
        except PlaywrightError as exc:
            log.warning("Could not open a browser context (%s); using plain HTTP for this domain.", exc)
            return None
        return BrowserSession(self, ctx) if ctx else None

    async def fetch(self, url: str, session: Optional["BrowserSession"]) -> FetchResult:
        """Fetch a page, retrying transient failures; falls back to httpx if the browser fails."""
        last: FetchResult = FetchResult(url=url, final_url=url, error="not attempted")
        for attempt in range(self.retries + 1):
            last = await (self._fetch_browser(url, session) if session else self._fetch_http(url))
            if last.ok or last.status in (404, 410):
                return last
            if last.error and any(m in last.error for m in _FATAL_ERRORS):
                return last  # DNS / TLS failures won't fix themselves on retry
            if last.status is not None and last.status not in _RETRYABLE_STATUS and not last.error:
                break
            if attempt < self.retries:
                backoff = (2**attempt) + random.uniform(0, 0.5)
                log.debug("Retrying %s in %.1fs (%s)", url, backoff, last.error or last.status)
                await asyncio.sleep(backoff)

        # Browser path failed (timeout, bot wall, crash): try a plain HTTP request once.
        if session and last.status not in (404, 410):
            http_res = await self._fetch_http(url)
            if http_res.ok:
                return http_res
        return last

    async def _fetch_browser(self, url: str, session: "BrowserSession") -> FetchResult:
        try:
            page = await session.new_page()
        except PlaywrightError as exc:
            return FetchResult(url=url, final_url=url, error=f"browser error: {str(exc).splitlines()[0][:200]}")
        try:
            resp = await page.goto(url, wait_until="domcontentloaded", timeout=self.timeout_ms)
            status = resp.status if resp else None
            # Let client-side rendering settle, but don't hang on chatty analytics.
            try:
                await page.wait_for_load_state("networkidle", timeout=6_000)
            except PlaywrightTimeout:
                pass
            # Scroll to trigger lazy-loaded sections (team grids, footers).
            await page.evaluate(
                "async () => { for (let i = 0; i < 6; i++) { window.scrollBy(0, document.body.scrollHeight / 6);"
                " await new Promise(r => setTimeout(r, 250)); } }"
            )
            html = await page.content()
            res = FetchResult(url=url, final_url=page.url, html=html, status=status, via="playwright")
            if status and status >= 400:
                res.error = f"HTTP {status}"
            elif looks_like_bot_wall(html, status):
                res.error = "bot-protection challenge detected"
            else:
                res.ok = True
            return res
        except PlaywrightTimeout:
            return FetchResult(url=url, final_url=url, error=f"timeout after {self.timeout_ms} ms")
        except PlaywrightError as exc:
            return FetchResult(url=url, final_url=url, error=f"browser error: {str(exc).splitlines()[0][:200]}")
        finally:
            try:
                await page.close()
            except PlaywrightError:
                pass  # page/context already gone (crash) - nothing to clean up

    async def _fetch_http(self, url: str) -> FetchResult:
        try:
            r = await self._http.get(url)
            res = FetchResult(url=url, final_url=str(r.url), html=r.text, status=r.status_code, via="httpx")
            if r.status_code >= 400:
                res.error = f"HTTP {r.status_code}"
            elif looks_like_bot_wall(r.text, r.status_code):
                res.error = "bot-protection challenge detected"
            else:
                res.ok = True
            return res
        except httpx.TimeoutException:
            return FetchResult(url=url, final_url=url, via="httpx", error="timeout")
        except httpx.HTTPError as exc:
            return FetchResult(url=url, final_url=url, via="httpx", error=f"http error: {exc.__class__.__name__}: {exc}"[:200])


class BrowserSession:
    """A domain's browser context that transparently rebuilds itself if Chromium crashes."""

    def __init__(self, fetcher: PageFetcher, ctx: BrowserContext) -> None:
        self._fetcher = fetcher
        self._ctx: Optional[BrowserContext] = ctx

    async def new_page(self) -> Page:
        try:
            if self._ctx is None:
                raise PlaywrightError("context not available")
            return await self._ctx.new_page()
        except PlaywrightError:
            log.info("Browser context lost; rebuilding it.")
            self._ctx = await self._fetcher._make_context()
            if self._ctx is None:
                raise PlaywrightError("browser unavailable")
            return await self._ctx.new_page()

    async def close(self) -> None:
        if self._ctx:
            try:
                await self._ctx.close()
            except PlaywrightError:
                pass
