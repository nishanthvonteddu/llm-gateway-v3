"""Decision layer — per-task solver using native tool-calling (FUNCTION_CALL).

Given ONE task + context (memory, attached artifact content, history) and the tool
set, the model reasons, then takes exactly ONE action — answer in text, or call one
tool. We use the gateway's NATIVE tool-calling so the provider constrains tool
arguments to each tool's schema (reliable args); the structured action comes back as
a FUNCTION_CALL with a validated name + args.
"""
from __future__ import annotations

import json

from .schemas import Decision, ToolCall

SYSTEM = (
    "You are the DECISION layer of an agent. You are given ONE task plus context "
    "(memory facts, attached artifact content, recent history) and a set of tools. "
    "Decide the single next step for THIS task only.\n"
    "\n"
    "THINK STEP BY STEP in your reply, keeping REASONING separate from the ACTION:\n"
    "  1. Restate the task in one sentence.\n"
    "  2. Tag the reasoning type — lookup | extraction | arithmetic | logic | planning.\n"
    "  3. Check: is the answer already in the attached content / memory / history?\n"
    "Then take EXACTLY ONE action:\n"
    "  - If you already have enough → write the final answer in plain text; do NOT "
    "call a tool.\n"
    "  - If you need external info or an action → CALL EXACTLY ONE TOOL, filling ALL "
    "of its required arguments with real values (never empty).\n"
    "\n"
    "SELF-CHECK before you act: is the choice grounded in the provided content (not "
    "guessed)? If calling a tool, are the arguments complete and NOT a repeat of a "
    "tool already run with the same arguments (check history)?\n"
    "\n"
    "FALLBACKS — if unsure or blocked:\n"
    "  - Needed info NOT in the provided content → do NOT guess; call the right tool.\n"
    "  - A previous tool call failed (see history) → call a DIFFERENT tool or use "
    "different arguments; never repeat the failed call.\n"
    "  - The task can't be done with the available tools → say so plainly in text; "
    "never fabricate.\n"
    "\n"
    "EXAMPLES:\n"
    "  - Task 'Extract the birth date from the attached page' → the attached "
    "artifact's lead line gives it, so answer directly (no tool): 'Born 30 March 1853.'\n"
    "  - Task 'Fetch <url>' → not in history yet, so call fetch_url with the url "
    "argument set to <url>.\n"
    "\n"
    "Focus only on the given task, not the wider goal."
)


def _prompt(task: str, notes: str, hits: list[dict], attached: dict, history: list[dict]) -> str:
    parts = [f"Task:\n{task}"]
    if notes:
        parts.append(f"Notes from perception:\n{notes}")
    if hits:
        parts.append("Memory facts:\n" + json.dumps(hits, indent=2))
    if attached:
        blocks = "\n\n".join(f"--- artifact {aid} ---\n{content}" for aid, content in attached.items())
        parts.append("Full artifact content (hydrated for this task):\n" + blocks)
    if history:
        parts.append("Recent history:\n" + json.dumps(history[-5:], indent=2))
    return "\n\n".join(parts)


def next_step(llm, task: str, notes: str, hits: list[dict], attached: dict,
              history: list[dict], tools: list[dict]) -> Decision:
    result = llm.chat(
        _prompt(task, notes, hits, attached, history),
        system=SYSTEM,
        auto_route="decision",
        tools=tools,
        tool_choice="auto",
    )
    calls = result.get("tool_calls") or []
    if calls:
        tc = calls[0]
        return Decision(kind="tool", tool=ToolCall(name=tc["name"], args=tc.get("arguments", {})))
    return Decision(kind="answer", answer=result.get("text", ""))
