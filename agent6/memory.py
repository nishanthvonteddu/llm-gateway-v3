"""Memory layer — a persisted store of reusable FACTS (not process logs).

Memory holds durable knowledge distilled from answers — e.g. "Claude Shannon was
born April 30 1916…" — so a future question can be answered without redoing the
work. It deliberately does NOT store process steps ('fetched a page'), tool
args, links, temporary artifact ids, or ephemeral data (current time, fx rates).

Read once per user input; written as answers are produced. Retrieval is keyword
overlap with a recency fallback — swap in embeddings later without changing the
read()/record() interface.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .schemas import MemoryRecord, MemoryWrite


def _norm_tokens(text: str) -> set[str]:
    """Alphanumeric tokens, lightly stemmed (drop -ing/-ed/-s) so 'founding' and
    'founded' match — makes near-duplicate detection robust to rephrasing."""
    out = set()
    for t in re.findall(r"[a-z0-9]+", text.lower()):
        for suf in ("ing", "ed", "s"):
            if t.endswith(suf) and len(t) > len(suf) + 2:
                t = t[: -len(suf)]
                break
        out.add(t)
    return out

MEMORY_SYSTEM = (
    "You are the MEMORY layer. Read the text below (an answer or result) and decide "
    "whether it contains a DURABLE, REUSABLE FACT — knowledge that would help answer "
    "a FUTURE question (e.g. a person's dates, a definition, a stable attribute).\n"
    "Set store=false for: process steps ('fetched a page', 'called a tool'), links/"
    "ids, restatements of the question, or EPHEMERAL data (the current time, today's "
    "exchange rate). When store=true, give a short topic and ONE self-contained fact "
    "statement that stands on its own without the question.\n"
    "Respond ONLY with a JSON object matching the required schema."
)


class Memory:
    def __init__(self, session_dir: Path):
        self.path = session_dir / "memory.json"
        self.records: list[dict] = []
        if self.path.exists():
            try:
                text = self.path.read_text(encoding="utf-8").strip()
                self.records = json.loads(text) if text else []
            except (json.JSONDecodeError, OSError):
                # Empty or corrupt file (e.g. an interrupted prior write) — start fresh.
                self.records = []

    def distill(self, llm, query: str, outcome: str) -> MemoryWrite:
        """Ask the memory LLM (auto_route='memory') whether `outcome` holds a reusable
        fact, and what it is. The loop persists it only if store=True."""
        prompt = f"User goal: {query}\n\nText to assess:\n{outcome}"
        res = llm.chat(
            prompt,
            system=MEMORY_SYSTEM,
            auto_route="memory",
            response_format={"type": "json_schema", "schema": MemoryWrite.model_json_schema()},
        )
        return MemoryWrite.model_validate(res["parsed"])

    def read(self, query: str, k: int = 5) -> list[dict]:
        """Return up to k facts relevant to the query (keyword overlap), else the k
        most recent."""
        q = set(query.lower().split())
        scored = []
        for r in self.records:
            blob = f"{r.get('topic', '')} {r.get('fact', '')}".lower()
            overlap = len(q & set(blob.split()))
            scored.append((overlap, r))
        scored.sort(key=lambda x: x[0], reverse=True)
        hits = [r for score, r in scored if score > 0][:k]
        return hits or self.records[-k:]

    def record(self, record: MemoryRecord) -> None:
        """Persist a fact, skipping near-duplicates (same topic + high word overlap),
        so a reworded restatement of a known fact isn't stored twice."""
        if not record.fact:
            return
        new = _norm_tokens(record.fact)
        for r in self.records:
            old = _norm_tokens(r.get("fact", ""))
            if not old:
                continue
            jaccard = len(new & old) / len(new | old)
            containment = len(new & old) / min(len(new), len(old))
            # High overlap OR one fact subsumes the other ⇒ near-duplicate. Topic label
            # is ignored here so a reworded/subset restatement is still caught.
            if jaccard > 0.5 or containment > 0.7:
                return
        self.records.append(record.model_dump())
        self.path.write_text(json.dumps(self.records, indent=2), encoding="utf-8")
