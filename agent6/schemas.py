"""Pydantic contracts the agent loop codes against.

Every LLM output that the loop *branches on* is typed here (Observation,
Decision). The final answer is the one human-facing string and stays free text.
Storage records (MemoryRecord) and tool results (ToolResult) are typed too so
memory/action have stable shapes. Iterate these per use-case.
"""
from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


# ── Reasoning trace (shared) ──────────────────────────────────────────────────
class Reasoned(BaseModel):
    """Reasoning fields emitted BEFORE the conclusion, so the model thinks first
    and the trace is captured in structured (parse-safe) form."""
    reasoning: str = Field("", description="Step-by-step reasoning leading to your output below. Think before you conclude.")
    reasoning_type: Literal["planning", "lookup", "extraction", "arithmetic", "logic", "other"] = Field(
        "other", description="The kind of reasoning used for this step.")
    self_check: str = Field("", description="A sanity-check of your own output against the rules; state any uncertainty.")


# ── Perception output ────────────────────────────────────────────────────────
class Task(BaseModel):
    """One unit of the decomposed goal. Perception maintains these across turns."""
    id: int = Field(description="Stable id; keep it once assigned, never renumber.")
    desc: str = Field(description="What this task accomplishes.")
    status: Literal["pending", "done"] = Field("pending",
                             description="'done' once history shows it's satisfied; else 'pending' (a tried-but-unfinished task stays pending so it is retried).")


class Plan(Reasoned):
    """Perception's ONE-TIME decomposition of the goal into tasks."""
    tasks: list[Task] = Field(default_factory=list,
                             description="The FEWEST coarse tasks needed to satisfy the goal (often 1-3). Assign ids 1..N, all status 'pending'. Group related sub-questions into one task.")


class Assessment(Reasoned):
    """Perception's per-turn judgement over a FIXED task list (the loop owns it).

    Perception does NOT rewrite tasks here — it only reports which are now done,
    which to work next, and whether the whole goal is complete.
    """
    completed_task_ids: list[int] = Field(default_factory=list,
                             description="ids of tasks the history now shows are SATISFIED.")
    current_task_id: int = Field(-1,
                             description="id of the next task to work on (first not-done). -1 if all done.")
    needed_artifacts: list[str] = Field(default_factory=list,
                             description="IDs of artifacts (seen in history) whose FULL content the current task needs.")
    is_complete: bool = Field(False,
                             description="True ONLY when every task is done and the goal is satisfied.")
    final_answer: str = Field("", description="Answer to the user. Required when is_complete=true.")
    notes: str = Field("", description="Context to pass to decision for the current task.")


# ── Memory-write decision ────────────────────────────────────────────────────
class MemoryWrite(BaseModel):
    """The memory LLM's verdict: is there a reusable FACT here, and what is it?"""
    store: bool = Field(description="True ONLY if the text contains a durable, reusable fact (knowledge useful for FUTURE questions). False for process steps ('fetched a page'), links, ids, or ephemeral data (current time, fx rates).")
    topic: str = Field("", description="Short subject for retrieval, e.g. 'Claude Shannon'. Empty when store=false.")
    fact: str = Field("", description="The knowledge as a self-contained statement, e.g. 'Claude Shannon was born April 30 1916 and died Feb 24 2001'. Empty when store=false.")


# ── Decision output ──────────────────────────────────────────────────────────
class ToolCall(BaseModel):
    name: str
    args: dict[str, Any] = Field(default_factory=dict)


class Decision(Reasoned):
    """Reason, then take ONE action: answer the user, or call exactly one tool.
    Emitted as a single structured JSON object (reasoning fields first)."""
    kind: Literal["answer", "tool"] = Field(description="'answer' to reply directly, 'tool' to call one tool.")
    answer: str = Field("", description="The reply, when kind='answer'. Empty when kind='tool'.")
    tool: Optional[ToolCall] = Field(None, description="The tool to call (name + args), when kind='tool'.")


# ── Action output ────────────────────────────────────────────────────────────
class ToolResult(BaseModel):
    ok: bool
    descriptor: str = ""                 # short text summary of what happened
    artifact_id: Optional[str] = None    # set later when large/binary output is stored
    error: Optional[str] = None


# ── Memory record ────────────────────────────────────────────────────────────
class MemoryRecord(BaseModel):
    """Persisted knowledge — a reusable fact, NOT process/tool/artifact metadata."""
    topic: str = ""    # subject, for retrieval
    fact: str = ""     # the self-contained, reusable knowledge
