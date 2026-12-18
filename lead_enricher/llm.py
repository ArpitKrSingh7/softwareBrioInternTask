"""LLM client: strict structured outputs with automatic mode fallback, validation-repair and cost tracking.

Works with any OpenAI-compatible endpoint (Groq, OpenAI, Together, OpenRouter, Ollama).
Structured-output strategy, tried in order until one is supported by the provider/model:
  1. response_format=json_schema (strict)   - native constrained decoding
  2. forced tool call with the schema        - widely supported function calling
  3. response_format=json_object + schema in the prompt
Every response is validated with Pydantic; on a validation error the model gets the error
back and is asked to repair its output.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import re
from typing import Any, Optional, TypeVar

import openai
from openai import AsyncOpenAI
from pydantic import BaseModel, ValidationError

from .config import Settings
from .models import UsageStats

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

# USD per 1M tokens (input, output). Unknown models fall back to DEFAULT_PRICE.
PRICING: dict[str, tuple[float, float]] = {
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "openai/gpt-oss-120b": (0.15, 0.60),
    "openai/gpt-oss-20b": (0.075, 0.30),
    "meta-llama/llama-4-scout-17b-16e-instruct": (0.11, 0.34),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4o": (2.50, 10.00),
    "meta-llama/Llama-3.3-70B-Instruct-Turbo": (0.88, 0.88),
    "openai/gpt-4o-mini": (0.15, 0.60),
}
DEFAULT_PRICE = (0.50, 1.50)

_MODES = ("json_schema", "tool", "json_object")


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int, provider: str) -> float:
    if provider == "ollama":
        return 0.0
    pin, pout = PRICING.get(model, DEFAULT_PRICE)
    return round(prompt_tokens / 1e6 * pin + completion_tokens / 1e6 * pout, 6)


def strict_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Convert a Pydantic JSON schema into the subset accepted by OpenAI-style strict mode:
    inline $defs, every property required, no additionalProperties, no unsupported keywords."""
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(copy.deepcopy(defs[node["$ref"].split("/")[-1]]))
            node = {k: walk(v) for k, v in node.items()
                    if k not in ("default", "title", "minimum", "maximum", "examples")}
            if node.get("type") == "object" and "properties" in node:
                node["required"] = list(node["properties"].keys())
                node["additionalProperties"] = False
            return node
        if isinstance(node, list):
            return [walk(x) for x in node]
        return node

    return walk(schema)


class LLMClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model = settings.model
        self.client = AsyncOpenAI(
            api_key=settings.api_key, base_url=settings.base_url, max_retries=2, timeout=120
        )
        # Modes that failed with a "not supported" error are skipped for the rest of the run.
        self._unsupported: set[str] = set()
        self.fallback_model = settings.fallback_model if settings.fallback_model != settings.model else ""
        self._switch_lock = asyncio.Lock()

    async def _switch_to_fallback(self, failed_model: str, exc: Exception) -> bool:
        """Quota exhausted / model retired on the primary model -> continue on the fallback model."""
        async with self._switch_lock:
            if self.model != failed_model:  # another task already switched
                return True
            if not self.fallback_model:
                return False
            log.warning("Model %s unavailable (%s); switching to fallback %s.", failed_model, _short(exc)[:120],
                        self.fallback_model)
            self.model, self.fallback_model = self.fallback_model, ""
            self._unsupported.clear()  # structured-output support differs per model
            return True

    async def structured(
        self,
        schema: type[T],
        system: str,
        user: str,
        usage: UsageStats,
        max_repairs: int = 2,
        temperature: float = 0.1,
    ) -> T:
        js = strict_schema(schema)
        name = schema.__name__
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        last_err: Optional[Exception] = None

        for mode in _MODES:
            if mode in self._unsupported:
                continue
            msgs = list(messages)
            for attempt in range(max_repairs + 1):
                try:
                    raw = await self._call_with_fallback(mode, name, js, msgs, usage, temperature)
                except openai.BadRequestError as exc:
                    # Provider/model doesn't support this structured-output mode -> next mode.
                    log.info("Mode %s rejected by %s (%s); falling back.", mode, self.model, _short(exc))
                    self._unsupported.add(mode)
                    last_err = exc
                    break
                try:
                    return schema.model_validate_json(_strip_fences(raw))
                except ValidationError as exc:
                    last_err = exc
                    log.info("Validation failed (%s, attempt %d): %s", mode, attempt + 1, _short(exc))
                    msgs = msgs + [
                        {"role": "assistant", "content": raw[:4000]},
                        {"role": "user", "content": (
                            "Your JSON did not match the schema. Errors:\n"
                            f"{exc}\nReturn ONLY the corrected JSON object."
                        )},
                    ]
        raise RuntimeError(f"Structured extraction failed in all modes: {_short(last_err)}")

    async def _call_with_fallback(self, *args: Any) -> str:
        """Rate-limit policy on top of the SDK's own retries:
        - per-minute limits (TPM/RPM): wait the time the provider asks for, then retry;
        - daily quota exhausted or model retired: switch to the fallback model once."""
        for _ in range(6):
            model = self.model
            try:
                return await self._call(*args)
            except openai.NotFoundError as exc:
                if await self._switch_to_fallback(model, exc):
                    continue
                raise
            except openai.RateLimitError as exc:
                wait = _retry_after_seconds(str(exc))
                if "per day" not in str(exc).lower() and wait is not None and wait <= 90:
                    log.info("Rate limited on %s; waiting %.0fs as requested by the provider.", model, wait)
                    await asyncio.sleep(wait + 1)
                    continue
                if await self._switch_to_fallback(model, exc):
                    continue
                raise
        raise RuntimeError("LLM call kept hitting rate limits")

    async def _call(
        self,
        mode: str,
        name: str,
        js: dict[str, Any],
        messages: list[dict[str, Any]],
        usage: UsageStats,
        temperature: float,
    ) -> str:
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": temperature}
        if mode == "json_schema":
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": name, "schema": js, "strict": True},
            }
        elif mode == "tool":
            kwargs["tools"] = [{
                "type": "function",
                "function": {"name": f"record_{name}", "description": f"Record the {name}.", "parameters": js},
            }]
            kwargs["tool_choice"] = {"type": "function", "function": {"name": f"record_{name}"}}
        else:
            kwargs["response_format"] = {"type": "json_object"}
            kwargs["messages"] = messages[:-1] + [{
                "role": "user",
                "content": messages[-1]["content"]
                + f"\n\nRespond with a single JSON object matching this JSON Schema:\n{json.dumps(js)}",
            }]

        resp = await self.client.chat.completions.create(**kwargs)
        self._track(resp, usage)
        msg = resp.choices[0].message
        if mode == "tool" and msg.tool_calls:
            return msg.tool_calls[0].function.arguments
        return msg.content or ""

    def _track(self, resp: Any, usage: UsageStats) -> None:
        u = getattr(resp, "usage", None)
        usage.llm_calls += 1
        if not u:
            return
        pt, ct = u.prompt_tokens or 0, u.completion_tokens or 0
        usage.prompt_tokens += pt
        usage.completion_tokens += ct
        usage.total_tokens += pt + ct
        usage.estimated_cost_usd = round(
            usage.estimated_cost_usd + estimate_cost(self.model, pt, ct, self.settings.provider), 6
        )


def _retry_after_seconds(message: str) -> Optional[float]:
    """Parse 'Please try again in 1m2.5s' / 'in 850ms' / 'in 7.2s' from a rate-limit message."""
    m = re.search(r"try again in (?:(\d+)m(?!s))?(?:([\d.]+)(ms|s))?", message)
    if not m or not (m.group(1) or m.group(2)):
        return None
    secs = int(m.group(1) or 0) * 60
    if m.group(2):
        secs += float(m.group(2)) / (1000 if m.group(3) == "ms" else 1)
    return secs


def _strip_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[-1].rsplit("```", 1)[0]
    start, end = t.find("{"), t.rfind("}")
    return t[start : end + 1] if start != -1 and end != -1 else t


def _short(exc: Optional[BaseException]) -> str:
    """One-line error text with account identifiers removed (it ends up in output files)."""
    if not exc:
        return "unknown error"
    text = re.sub(r"(organization|org|project)[ _]`?[A-Za-z0-9_\-]{8,}`?", r"\1 <redacted>", str(exc))
    return text.replace("\n", " ")[:300]
