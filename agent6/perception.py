"""Perception layer — planner + completion judge.

Two responsibilities, split so the task plan stays stable:
  - plan(goal)   : decompose the goal into a FIXED, coarse task list ONCE.
  - assess(...)  : each turn, judge the EXISTING task list from history — which
                   tasks are done, which to do next, and whether the goal is
                   complete. It never rewrites task descriptions or ids.

Perception is tool-agnostic and does not act. The loop owns the task list; ids
are assigned/preserved in code, so the plan can't silently reset or re-expand.
"""
from __future__ import annotations

import json

from .schemas import Assessment, Plan, Task

PLAN_SYSTEM = (
    "You are the PERCEPTION layer's PLANNER. You decompose a user goal into a task "
    "list. You do not act and do not use tools.\n"
    "\n"
    "THINK STEP BY STEP, then fill the JSON fields in this order: reasoning → "
    "reasoning_type → self_check → tasks.\n"
    "  - reasoning: work through what the goal needs and how many tasks it splits into.\n"
    "  - reasoning_type: use 'planning'.\n"
    "  - self_check: confirm your task list obeys every HARD RULE below; note any doubt.\n"
    "\n"
    "HARD RULES (decompose into the FEWEST tasks; group related sub-questions into ONE):\n"
    "  1. If the goal asks to fetch / open / read / look up a URL or external source, "
    "output EXACTLY TWO tasks: (1) fetch that source, (2) extract the requested info "
    "FROM the fetched content. NEVER merge fetch and extract.\n"
    "  2. If the goal is a plain question already answered by the provided memory, "
    "output ONE task: answer it from memory.\n"
    "  3. NEVER plan a fetch unless the goal explicitly asks for one.\n"
    "\n"
    "FALLBACKS: if the goal is ambiguous, plan the smallest reasonable task and note the "
    "ambiguity in self_check rather than guessing wildly. If unsure whether memory "
    "suffices, prefer planning the work over assuming.\n"
    "\n"
    "EXAMPLES (one per rule — copy this exact shape):\n"
    "\n"
    "  Rule 1 — goal: 'Fetch <url> and tell me X, Y, Z' →\n"
    '    {"reasoning":"Goal explicitly says fetch a URL then report 3 facts → rule 1: '
    'fetch then extract.","reasoning_type":"planning","self_check":"Two tasks, fetch '
    'separated from extract — obeys rule 1.","tasks":['
    '{"id":1,"desc":"Fetch <url>","status":"pending"},'
    '{"id":2,"desc":"Extract X, Y, Z from the fetched page","status":"pending"}]}\n'
    "\n"
    "  Rule 2 — goal: 'When was Marie Curie born?'  (memory already has her birth year) →\n"
    '    {"reasoning":"Plain question; memory already contains Marie Curie\'s birth '
    'date → rule 2: answer from memory.","reasoning_type":"planning","self_check":"No '
    'fetch requested, memory suffices, single task — obeys rule 2.","tasks":['
    '{"id":1,"desc":"Answer Marie Curie\'s birth date from memory","status":"pending"}]}\n'
    "\n"
    "  Rule 3 — goal: 'What is the capital of France?'  (no fetch asked, not in memory) →\n"
    '    {"reasoning":"Plain factual question, no fetch requested and not in memory → '
    'rule 3 forbids planning a fetch; answer directly.","reasoning_type":"planning",'
    '"self_check":"No fetch planned; one task — obeys rule 3.","tasks":['
    '{"id":1,"desc":"Answer the capital of France","status":"pending"}]}\n'
    "\n"
    "Assign ids 1..N, status 'pending'. Respond ONLY with a JSON object matching the schema."
)

ASSESS_SYSTEM = (
    "You are the PERCEPTION layer's ASSESSOR. You judge a FIXED task list against the "
    "history of outcomes. You do NOT change task descriptions or ids and do NOT invent "
    "tasks.\n"
    "\n"
    "THINK STEP BY STEP, then fill the JSON fields in this order: reasoning → "
    "reasoning_type → self_check → completed_task_ids → current_task_id → "
    "needed_artifacts → is_complete → final_answer → notes.\n"
    "  - reasoning: for EACH task, state whether history shows it satisfied and why.\n"
    "  - reasoning_type: 'lookup' when checking history, 'logic' when judging completion.\n"
    "  - self_check: verify the consistency rule below holds before you finalize.\n"
    "\n"
    "RULES:\n"
    "  - completed_task_ids: ids the history CLEARLY satisfies.\n"
    "  - current_task_id: the first NOT-yet-satisfied task (-1 if all are satisfied).\n"
    "  - needed_artifacts: artifact ids from history whose FULL content the current "
    "task needs. For an EXTRACT-from-fetched-content task, set this to the fetched "
    "page's artifact id.\n"
    "  - is_complete: true IFF every task is satisfied; then write final_answer by "
    "synthesizing the results in history (NOT from your own knowledge).\n"
    "  - GROUNDING: an extract/read-from-content task is 'done' ONLY if history shows "
    "the artifact's content was actually READ (attached) and the info obtained — a "
    "fetch ALONE never satisfies an extract task.\n"
    "  - CONSISTENCY (self-check this): is_complete=true IFF current_task_id=-1.\n"
    "\n"
    "FALLBACKS: if history is empty or inconclusive for a task, leave it pending (do "
    "NOT mark done on assumption). If an earlier step errored in history, keep its task "
    "pending so it is retried. Never fabricate a final_answer that history doesn't support.\n"
    "\n"
    "Respond ONLY with a JSON object matching the schema."
)


def _ctx(history: list[dict]) -> str:
    if not history:
        return ""
    return "History of outcomes:\n" + json.dumps(history[-8:], indent=2)


def plan(llm, goal: str, hits: list[dict] | None = None) -> list[Task]:
    """Decompose the goal into a fixed task list (called once). Memory hits let it
    right-size: a plain question answered by memory needs only one task."""
    prompt = "\n\n".join(p for p in [
        ("Relevant memory:\n" + json.dumps(hits, indent=2)) if hits else "",
        f"User goal:\n{goal}",
    ] if p)
    result = llm.chat(
        prompt,
        system=PLAN_SYSTEM,
        auto_route="perception",
        response_format={"type": "json_schema", "schema": Plan.model_json_schema()},
    )
    tasks = Plan.model_validate(result["parsed"]).tasks
    # Enforce stable, 1..N ids in code regardless of what the model emitted.
    for i, t in enumerate(tasks, start=1):
        t.id, t.status = i, "pending"
    return tasks or [Task(id=1, desc=goal, status="pending")]


def assess(llm, goal: str, tasks: list[Task], history: list[dict]) -> Assessment:
    """Judge the existing task list from history (statuses only — no rewriting).

    Memory is NOT consulted here: it was read once at the start of the run. Inside
    the loop perception judges purely from the task list + history of outcomes.
    """
    prompt = "\n\n".join(p for p in [
        "Task list:\n" + json.dumps([t.model_dump() for t in tasks], indent=2),
        _ctx(history),
        f"User goal:\n{goal}",
    ] if p)
    result = llm.chat(
        prompt,
        system=ASSESS_SYSTEM,
        auto_route="perception",
        response_format={"type": "json_schema", "schema": Assessment.model_json_schema()},
    )
    return Assessment.model_validate(result["parsed"])


def synthesize(llm, goal: str, history: list[dict]) -> str:
    """Last-resort final answer from history if assess didn't supply one."""
    prompt = (
        f"User goal:\n{goal}\n\n"
        f"Results gathered:\n{json.dumps(history, indent=2)}\n\n"
        "Write the final answer to the user's goal using only the results above."
    )
    res = llm.chat(prompt, system="Write a concise, direct final answer from the gathered results.")
    return res.get("text", "")
