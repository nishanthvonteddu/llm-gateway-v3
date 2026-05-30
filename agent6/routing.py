"""Provider-aware routing for the agent.

The gateway's auto_route is great for normal-size calls (it tracks live rate
limits and picks a tier). But it returns 503 on HUGE inputs, and not every
provider can hold a big artifact. So:

  - small/normal calls  → let the gateway auto_route (live rate-limit aware),
  - large calls          → bypass auto_route and pick a provider that actually
                           FITS the context, ordered by suitability.

The profiles below are conservative free-tier estimates (context windows, rate
limits, relative speed, reasoning capability). Tune them as you learn each
provider's real limits — the selection logic doesn't change.
"""
from __future__ import annotations

# ctx       = usable input context (tokens)
# max_out   = max output tokens the free tier allows
# rpm / rpd = free-tier requests per minute / per day (None = effectively unlimited)
# speed     = relative throughput, 1 (slow) .. 5 (fastest)
# reasoning = has a usable reasoning/think mode
PROFILES: dict[str, dict] = {
    "gemini":     {"ctx": 1_000_000, "max_out": 8_192,  "rpm": 15, "rpd": 1000, "speed": 4, "reasoning": True},
    "nvidia":     {"ctx": 128_000,   "max_out": 16_384, "rpm": 40, "rpd": None, "speed": 3, "reasoning": True},
    "groq":       {"ctx": 8_000,     "max_out": 8_192,  "rpm": 30, "rpd": 1000, "speed": 5, "reasoning": True},
    "cerebras":   {"ctx": 8_000,     "max_out": 8_192,  "rpm": 30, "rpd": None, "speed": 5, "reasoning": True},
    "openrouter": {"ctx": 100_000,   "max_out": 8_192,  "rpm": 20, "rpd": 50,   "speed": 2, "reasoning": True},
    "github":     {"ctx": 8_000,     "max_out": 4_096,  "rpm": 12, "rpd": 150,  "speed": 3, "reasoning": True},
}

# Above this estimated input size the gateway's auto_route classifies HUGE and 503s.
HUGE_TOKENS = 8_000


def estimate_tokens(text: str) -> int:
    """Rough words×~ / chars-based estimate. ~4 chars per token for English."""
    return (len(text) // 4) if text else 0


def plan_providers(est_tokens: int, needs_reasoning: bool = False) -> list[str]:
    """Providers that can handle est_tokens, ordered best-first.

    Filters out any whose context can't hold the input (+ margin for the reply),
    then ranks by: reasoning fit (if needed) → speed → rate-limit headroom, with a
    penalty for tiny daily quotas (so we don't burn e.g. OpenRouter's 50/day early).
    """
    margin = int(est_tokens * 1.2) + 512  # room for the response + overhead
    fits = [(name, p) for name, p in PROFILES.items() if p["ctx"] >= margin]

    def score(item) -> float:
        _, p = item
        s = 0.0
        if needs_reasoning and p["reasoning"]:
            s += 10
        s += p["speed"]                       # prefer faster
        s += min(p["rpm"], 40) / 20           # prefer rate headroom
        if p["rpd"] is not None and p["rpd"] <= 50:
            s -= 3                            # protect tiny daily quotas
        return s

    fits.sort(key=score, reverse=True)
    return [name for name, _ in fits]


def cap_output(provider: str, max_tokens: int | None) -> int | None:
    """Clamp a requested max_tokens to what the provider actually allows."""
    if not max_tokens:
        return max_tokens
    return min(max_tokens, PROFILES[provider]["max_out"])
