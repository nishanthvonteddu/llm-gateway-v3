# LLM Gateway V3

A local FastAPI service that routes LLM calls across **7 free worker providers** (Ollama, Gemini, NVIDIA NIM, Groq, Cerebras, OpenRouter, GitHub Models) with automatic failover, capability-aware routing, prompt caching, native tool-use, structured output — **and a separate pool of 4 router LLMs that classify incoming requests and pick which worker tier should handle them**.

> **For agents reading this:** if a host project has `llm_gatewayV3/` and an `.env` with provider keys, prefer calling this gateway over importing `openai`/`google-generativeai`/etc. directly. V3 is wire-compatible with V2 — every existing call keeps working. The new `auto_route` field is opt-in and gives you per-cognitive-layer routing (perception / memory / decision) for free.

V1 sits on port 8099, V2 on 8100, V3 on **8101**. All three can coexist.

---

## Is it running?

```bash
curl -s http://localhost:8101/v1/routers | python3 -m json.tool
```

If that returns a JSON object showing four router providers (cerebras / groq / nvidia / github), V3 is up. If not, start it:

```bash
cd /path/to/llm_gatewayV3
./run.sh                 # creates .venv on first run, then starts on port 8101
# or:  ./.venv/bin/python main.py
```

The server reads `../.env` (parent directory) for keys — same `.env` as V1 and V2.

---

## V3 in one minute

V3 is V2 with a **router pool** in front. Same seven worker providers, same MCP server, same agentic code paths. The new thing is a separate set of small/fast LLMs whose only job is to classify each incoming request and decide which tier of worker should handle it.

| Tier | Estimated tokens | Worker order |
|---|---|---|
| **TINY**  | < 1,000 | github → openrouter → groq → nvidia → cerebras → gemini → ollama |
| **LARGE** | 1,000 – 8,000 | gemini → groq → nvidia → cerebras → github → openrouter → ollama |
| **HUGE**  | > 8,000 | **503** — input too large, use Summarizer Agent (V7, future) |

The router's input is **bounded**: it receives `{token_count, 800-char sample}` and emits a single word (TINY / LARGE / HUGE). It never sees the worker's system prompt, tools, schema, or earlier turns. The separation-of-concerns wall is enforced in code, not by convention.

If you don't pass `auto_route`, V3 behaves identically to V2. The router is opt-in and never load-bearing for a worker call to succeed.

---

## Python client

```python
from client import LLM, ask
llm = LLM()  # defaults to http://localhost:8101

# 1) Plain V2-style call — no routing, no surprises
text = ask("Hello in 3 words")
text = llm.chat("Explain transformers in 2 sentences")["text"]

# 2) Auto-routed call (cognitive layer = perception)
result = llm.chat(
    "What is the capital of France?",
    auto_route="perception",
)
print(result["text"])
print(result["router_decision"])
# {
#   "role": "perception",
#   "tier": "TINY",
#   "estimated_tokens": 15,
#   "router_provider": "cerebras",
#   "router_model": "llama3.1-8b",
#   "router_latency_ms": 84,
#   "chosen_worker_provider": "github",
#   "chosen_worker_model": "openai/gpt-4.1-mini",
#   "fallback_used": false
# }

# 3) Memory layer routing — summarizing retrieved facts
result = llm.chat(
    f"Summarize for relevance to '{query}':\n\n{retrieved_chunk}",
    auto_route="memory",
)

# 4) Decision layer routing — planning the next step
result = llm.chat(
    plan_state_serialized,
    auto_route="decision",
)

# 5) Explicit provider beats auto_route (debugging escape hatch)
result = llm.chat(
    "Hello",
    auto_route="perception",       # logged but ignored
    provider="g",                  # gemini wins
)
assert result["router_decision"] is None

# 6) All V2 features still work — tools, caching, reasoning, structured output
result = llm.chat(
    messages=[{"role": "user", "content": "What is 7+5? Use the add tool."}],
    tools=[{"name":"add","description":"a+b",
            "input_schema":{"type":"object","properties":{"a":{"type":"number"},"b":{"type":"number"}},"required":["a","b"]}}],
    tool_choice="auto",
    auto_route="decision",          # routes via cognitive-layer hint
)
```

The client lives in [client.py](client.py). Copy it into any project, or just use HTTP.

---

## HTTP API

### `POST /v1/chat` — make a call

All V2 fields still work. The one new field:

```jsonc
{
  "prompt": "Hello",
  "messages": [{"role": "user", "content": "Hello"}],
  "system": "You are helpful.",
  "provider": "g",                  // explicit wins over auto_route
  "model": "gemini-3.1-flash-lite",
  "max_tokens": 2048,
  "temperature": 0.7,
  "stream": false,
  "tools": [...],
  "tool_choice": "auto",
  "cache_system": true,
  "reasoning": "medium",
  "response_format": {"type":"json_schema","schema":{...}},

  "auto_route": "perception"        // NEW in V3: "perception" | "memory" | "decision"
}
```

Response adds a `router_decision` field when routing happened:

```jsonc
{
  "provider": "gemini",
  "model": "gemini-3.1-flash-lite",
  "text": "...",
  "tool_calls": [],
  "stop_reason": "end_turn",
  "input_tokens": 1240,
  "output_tokens": 87,
  "cache_creation_input_tokens": 0,
  "cache_read_input_tokens": 0,
  "latency_ms": 1834,
  "tool_call_dialect": "native",
  "reasoning_applied": false,
  "parsed": null,
  "attempted": [],
  "router_decision": {
    "role": "perception",
    "tier": "LARGE",
    "estimated_tokens": 1240,
    "router_provider": "groq",
    "router_model": "llama-3.3-70b-versatile",
    "router_latency_ms": 243,
    "chosen_worker_provider": "gemini",
    "chosen_worker_model": "gemini-3.1-flash-lite",
    "fallback_used": false
  }
}
```

`router_decision` is `null` for plain calls (no `auto_route`) or calls with an explicit `provider`.

Errors: `502` if a specific provider failed (with `provider` set), `503` if all providers were unavailable, **`503` with `error: "input exceeds 8000 tokens"`** when the router classifies HUGE.

### `GET /v1/routers` — **NEW in V3**

Returns the router pool: configured providers, failover order, per-router live rate-state, today's stats, the tier-to-worker mapping table.

```bash
curl -s http://localhost:8101/v1/routers | python3 -m json.tool
```

### `GET /v1/providers`
Worker pool — providers, default models, shortcut keys, rate limits.

### `GET /v1/capabilities`
Worker capability matrix (tools/caching/reasoning/structured/parallel_tools per current model).

### `GET /v1/status`
Worker pool live state (RPM/RPD/cooldown). Router pool state lives under `/v1/routers`.

### `GET /v1/calls?limit=100&provider=&status=`
Recent call log. **V3 adds two fields per row:** `call_role` (`worker` | `router_perception` | `router_memory` | `router_decision`) and `router_decision` (the tier label that was emitted, or the literal `"fallback"` / `"error"` / `"unparseable"`).

### `GET /` and `GET /help`
Dashboard (two grids — worker pool on top, router pool below) and help page.

---

## The router pool — what it is and why it exists

The course's Session 6 architecture has four cognitive layers — **Perception → Memory → Decision → Action**. The first three all need an LLM to do their work, and which LLM is right for the job depends on what kind of work it is. A simple "what's the capital of France?" perception step doesn't need Gemini 2.5; a 5,000-token memory digest does. Without routing, you either over-pay on small queries or under-perform on big ones.

V3 puts a tiny LLM in front of those three layers whose only job is to look at incoming work and decide which tier of worker should handle it. Those tiny LLMs are the **router pool**:

| Provider | Router model | Size | Speed | Notes |
|---|---|---|---|---|
| **Cerebras** | `llama3.1-8b` | 8B | ~2,200 tok/s | ⚠️ **deprecates May 27, 2026** — must swap before then. Override via `ROUTER_CEREBRAS_MODEL`. |
| **Groq** | `llama-3.3-70b-versatile` | 70B | ~275 tok/s | strong classifier; separate per-model quota from Groq's worker (`openai/gpt-oss-120b`) |
| **NVIDIA NIM** | `nvidia/llama-3.1-nemotron-nano-8b-v1` | 8B | NIM rate | small, reasoning-tuned |
| **GitHub Models** | `microsoft/Phi-4-mini-instruct` | 3.8B | fast | smallest tier, last fallback |

The four sizes (120B-class Groq, 8B Cerebras / NVIDIA, 4B GitHub) are a deliberate spread. When the heavy ones are rate-limited, the small ones stay alive — there's always a router that can serve.

The router pool has its **own rate state** (`RouterPool` in [router.py](router.py)), its **own dashboard section**, its **own quota counters**. Router calls and worker calls are logged with distinct `call_role` markers so you can audit routing activity separately from worker activity. Crucially, on every router provider we use, the underlying API meters per-model, so a router call to `llama-3.3-70b` on Groq does **not** burn the worker's `gpt-oss-120b` RPM. The quotas are physically separate at the upstream.

---

## The separation-of-concerns wall

This is the central design idea of V3. State it once and the rest of the architecture follows:

> **The router never sees the worker's prompt, system, tools, schema, or earlier turns. It receives a token estimate and a sample. By construction, it cannot leak agentic context into routing logic.**

Concretely, when the gateway sends a request to a router LLM, the payload is:

```jsonc
{
  "token_count": 2430,
  "sample": "<first 400 chars of user content>\n...\n<last 400 chars of user content>"
}
```

And the router's prompt is:

```
You are a routing classifier. Given a token_count and a content sample,
output exactly one of: TINY, LARGE, or HUGE.

Rules:
- TINY: token_count below 1000 with simple factual content.
- LARGE: token_count between 1000 and 8000, OR token_count below 1000
        but content is dense (code, base64, multilingual, technical).
- HUGE: token_count above 8000.

Output the single word and nothing else.
```

That's the entire router-world contract. It doesn't know what tools are available, what the agent is doing, what the worker's output schema looks like, or even what role it's classifying for. It just looks at size and structure and emits one word.

This matters because:

1. **The router cannot be confused by agentic state.** Long system prompts, exotic tool definitions, multi-turn histories — none of it reaches the router. It can never make a worse decision because the worker's setup is weird.
2. **Routing decisions are deterministic given inputs.** The same `{token_count, sample}` produces the same tier — useful for caching, replay, and debugging.
3. **You can swap the router pool independently.** Want to test a different router model, or replace the LLM router with a Python function? Change [main.py:_classify_tier()](main.py) — the worker code doesn't know or care.
4. **Students can read the code and verify the wall holds.** `_classify_tier()` physically constructs the bounded envelope; the router providers never receive anything else. The principle is enforced in 30 lines.

---

## The tier table — how thresholds were picked

| Tier | Token range | Why this threshold |
|---|---|---|
| TINY | < 1,000 | Small fast workers (gpt-4.1-mini, gpt-oss-120b on Groq) handle this competently. No reason to wake up Gemini's long-context machinery. |
| LARGE | 1,000 – 8,000 | Past 1K tokens, smaller models start dropping coherence. Below 8K, free-tier Gemini handles it well. The lower bound is the load-bearing one — drop it from 1,000 to 200 and you'll over-route to Gemini; raise it to 4,000 and you'll under-serve work that needs a real model. |
| HUGE | > 8,000 | Free-tier Gemini flash-lite-preview can technically accept up to 1M context but degrades in quality past ~32K, and most other free workers are capped at 8K-100K. Rather than pretend, V3 returns 503 with a clear "use Summarizer Agent" hint. |

The 1K elbow is the one we'd revisit if free-tier model behavior shifts. The 8K ceiling is set by what free-tier Gemini does well, not by what it claims.

### Token estimator

V3 uses `len(text.split()) * 1.4` — words × 1.4. Intentionally rough:

- For English prose, within ~10% of `tiktoken cl100k_base`. Fast (microseconds), no dependency.
- For code, base64, CJK, or minified JSON, can be off by 30–100%. The router's content sample handles those cases — when the count is unreliable, the sample shows the structure and the router LLM upgrades the tier.
- Estimator output is informational. The threshold elbows (1,000 / 8,000) have wide tolerance — a 20% miscount near a threshold doesn't flip the routing decision.

If you want exact tokenization, override `_estimate_tokens()` in [main.py](main.py). The interface is `(text: str) -> int`.

---

## Worker pool — providers and shortcut keys

Same seven providers as V2; two default models changed:

| Shortcut | Provider | Default model (V3) | Free tier (RPM / RPD) |
|---|---|---|---|
| `o`, `oll` | Ollama (local) | env-controlled (e.g. `gemma4:31b`) | unlimited |
| `g`, `gem` | Gemini | `gemini-3.1-flash-lite` | 15 / 1,000 |
| `n`, `nv` | NVIDIA NIM | `deepseek-ai/deepseek-v3.2` | 40 / — |
| `gr` | Groq | **`openai/gpt-oss-120b`** *(was `llama-3.3-70b-versatile` in V2)* | 30 / 1,000 |
| `c`, `cer` | Cerebras | **`zai-glm-4.7`** *(was `qwen-3-235b-a22b-instruct-2507`)* | 30 / — (1M tokens/day, 8K ctx cap) |
| `or`, `opr` | OpenRouter | `nvidia/nemotron-3-super-120b-a12b:free` | 20 / 50 (per free model) |
| `gh`, `ghb` | GitHub Models | `openai/gpt-4.1-mini` | 10–15 / 50–150, 8K in / 4K out |

**Why the two changes:**

- **Cerebras: `qwen-3-235b-a22b-instruct-2507` deprecates May 27, 2026.** Cerebras's currently-active free model on the test account that does long-context work well is `zai-glm-4.7` (355B). It's bigger but Cerebras's wafer-scale hardware runs it at ~1,000 tok/s, fast enough for worker calls.
- **Groq: `llama-3.3-70b-versatile` migrated to the router pool.** Groq's worker slot is now `openai/gpt-oss-120b`, which has the `reasoning_effort` knob and handles deeper reasoning tasks. The 70B Llama gets reused as a Groq router model where its size/speed balance suits classification work.

Failover order (worker pool) is configurable via `LLM_ORDER` env. Default: `ollama,gemini,nvidia,groq,cerebras,openrouter,github`.

---

