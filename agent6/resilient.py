"""Resilient, capability-aware gateway client.

Routing policy per call:
  - estimate the input size (prompt + system + messages + tools),
  - SMALL/normal (< HUGE_TOKENS): try the gateway's auto_route first (it tracks
    live rate limits), then fall back through capability-ordered providers,
  - LARGE (>= HUGE_TOKENS): skip auto_route entirely (it would 503) and go
    straight to providers whose context window actually fits, best-first.

On each forced-provider attempt the output cap is clamped to that provider's
limit. Only if EVERY suitable provider fails does it raise — and the loop catches
that so one failure never stops the run.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))  # import client.py from gateway dir

import httpx              # noqa: E402
from client import LLM    # noqa: E402

from .routing import HUGE_TOKENS, cap_output, estimate_tokens, plan_providers  # noqa: E402

RETRYABLE_STATUS = {500, 502, 503, 504}


class ResilientLLM(LLM):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.last_provider = None   # provider/model that served the most recent call
        self.last_model = None

    def _record(self, result):
        if isinstance(result, dict):
            self.last_provider = result.get("provider")
            self.last_model = result.get("model")
        return result

    def chat(self, prompt: str | None = None, **kwargs):
        text = "".join(str(x) for x in (
            prompt or "", kwargs.get("system") or "",
            kwargs.get("messages") or "", kwargs.get("tools") or "",
        ))
        est = estimate_tokens(text)
        order = plan_providers(est, needs_reasoning=bool(kwargs.get("reasoning")))
        large = est >= HUGE_TOKENS
        errors: list[str] = []

        # Small/normal: let the gateway's live-routed pick go first.
        if not large:
            try:
                return self._record(super().chat(prompt, **kwargs))
            except httpx.HTTPStatusError as e:
                if e.response.status_code not in RETRYABLE_STATUS:
                    raise  # 4xx is a real request error, not a flaky provider
                errors.append(f"auto={e.response.status_code}")
            except httpx.RequestError as e:
                errors.append(f"auto={type(e).__name__}")

        # Capability-aware, context-fitting provider order (bypasses HUGE 503).
        for prov in order:
            kw = dict(kwargs)
            kw.pop("auto_route", None)           # explicit provider overrides routing
            kw["provider"] = prov
            kw["max_tokens"] = cap_output(prov, kw.get("max_tokens"))
            try:
                return self._record(super().chat(prompt, **kw))
            except httpx.HTTPStatusError as e:
                errors.append(f"{prov}={e.response.status_code}")
            except httpx.RequestError as e:
                errors.append(f"{prov}={type(e).__name__}")

        raise RuntimeError("all suitable providers failed: " + ", ".join(errors))
