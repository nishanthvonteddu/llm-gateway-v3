"""agent6 — the loop that wires the four layers together.

    plan once ─► [ assess ─► (done? finish) ─► decide ─► act ─► remember ] repeat

Perception decomposes the goal into a FIXED task list once; each turn it only
ASSESSES that list (statuses, current task, completion) — the loop owns the list,
so ids are stable and the plan can't wobble. Decision solves one task (tool or
direct). Action runs tools via MCP. Memory's LLM decides what to store.

Run (from the llm_gatewayV3 dir):  uv run python -m agent6.agent6 "your query here"
(The gateway must be up on :8101 — ./run.sh — for perception/decision to work.)
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from . import decision, perception
from .action import Action
from .artifacts import ArtifactStore
from .memory import Memory
from .resilient import ResilientLLM
from .schemas import MemoryRecord

HERE = Path(__file__).resolve().parent
MAX_STEPS = 12


def _log(label: str, text: str = "") -> None:
    print(f"[{label}]".ljust(16) + text)


def _show_tasks(tasks) -> None:
    """Reference-style task list, indented under the layer line above it."""
    for t in tasks:
        mark = "done" if t.status == "done" else "open"
        print(" " * 16 + f"[{mark}] {t.desc}")


def _remember(memory, llm, query: str, text: str) -> None:
    """Distill a reusable FACT from an answer and store it (skips process/ephemeral)."""
    if not text:
        return
    w = memory.distill(llm, query, text)
    if w.store:
        _log("memory", f"via {llm.last_provider} · stored: {w.fact[:80]}")
        memory.record(MemoryRecord(topic=w.topic, fact=w.fact))


async def run(query: str, session_id: str = "default") -> str:
    session_dir = HERE / "sessions" / session_id
    session_dir.mkdir(parents=True, exist_ok=True)

    llm = ResilientLLM()           # capability-aware routing + provider failover
    memory = Memory(session_dir)
    artifacts = ArtifactStore()    # in-memory, temporary — gone when this run ends
    history: list[dict] = []
    gathered = False               # did any tool fetch NEW info this run?
    attempted: set[int] = set()    # task ids actually worked on (guards premature 'done')

    async with Action(artifacts, errlog_path=str(session_dir / "mcp.log")) as action:
        tools = await action.list_tools()

        # Read memory ONCE per user input (not per iteration). These facts inform
        # planning and stay available to decision as fixed context. Inside the loop
        # we only WRITE memory — the stored facts are for the NEXT user input.
        mem = memory.read(query)
        _log("memory.read", f"{len(mem)} hits (once, for this run)")

        # PLAN ONCE — perception right-sizes the plan (plain question answered by
        # memory ⇒ one task; explicit fetch ⇒ two: fetch then extract).
        tasks = perception.plan(llm, query, mem)
        _log("plan", f"via {llm.last_provider} · {len(tasks)} task(s)")
        _show_tasks(tasks)
        by_id = {t.id: t for t in tasks}

        for step in range(1, MAX_STEPS + 1):
            print(f"\n─── iter {step} ───")
            try:
                # ASSESS — update statuses on the FIXED list; pick next; check done.
                # No memory read here: perception judges from the task list + history.
                a = perception.assess(llm, query, tasks, history)
                perc_prov = llm.last_provider
                # GUARD: a task can only be marked done if it was actually worked on
                # this run. Stops a hallucinating assessor from declaring tasks/goal
                # complete with no evidence (e.g. fabricating an answer on iter 1).
                for tid in a.completed_task_ids:
                    if tid in by_id and tid in attempted:
                        by_id[tid].status = "done"
                ignored = [t for t in a.completed_task_ids if t not in attempted]
                if ignored:
                    _log("perception", f"via {perc_prov} · ignored premature done {ignored} (no work yet)")
                else:
                    _log("perception", f"via {perc_prov}")
                _show_tasks(tasks)

                # Completion relies on GUARDED statuses, not the model's is_complete flag.
                all_done = bool(tasks) and all(t.status == "done" for t in tasks)
                if all_done:
                    if a.final_answer:
                        answer, ans_prov = a.final_answer, perc_prov
                    else:
                        answer = perception.synthesize(llm, query, history)
                        ans_prov = llm.last_provider
                    # Only store if we actually gathered new info this run; answering
                    # from memory/knowledge adds nothing new (and would re-store it).
                    if gathered:
                        _remember(memory, llm, query, answer)
                    print(f"\n[done] all {len(tasks)} goals satisfied (answer via {ans_prov})\n")
                    print("FINAL: " + answer)
                    return answer

                current = by_id.get(a.current_task_id) or next(
                    (t for t in tasks if t.status != "done"), None)
                if current is None:
                    continue
                task = current.desc
                attempted.add(current.id)   # this task is now being worked on

                # Hydrate any artifacts the current task needs.
                attached = {aid: artifacts.get(aid).content
                            for aid in a.needed_artifacts if aid in artifacts}
                for aid in attached:
                    _log("attach", f"{aid} ({artifacts.get(aid).size} bytes)")

                # DECISION — solve the task: call a tool, or answer directly.
                dec = decision.next_step(llm, task, a.notes, mem, attached, history, tools)
                dec_prov = llm.last_provider

                if dec.kind == "answer":
                    # A direct answer SOLVES the current task → mark it done in code
                    # (reliable, no re-answer loop). The FINAL answer is NOT given here:
                    # PERCEPTION produces it on the next assess pass, once it sees ALL
                    # tasks complete (the completion block at the top of the loop).
                    _log("decision", f"via {dec_prov} · ANSWER: {dec.answer[:90]}")
                    current.status = "done"
                    history.append({"step": step, "task": task, "solved": dec.answer})
                    continue

                _log("decision", f"via {dec_prov} · TOOL_CALL: {dec.tool.name}({dec.tool.args})")

                # ACTION — tool steps (fetch, etc.) are process, NOT memory. We record
                # them in history (so perception can attach the artifact) but do not
                # write them to memory; only distilled facts from answers go to memory.
                result = await action.execute(dec.tool)
                gathered = True   # a tool ran → this run produced new info
                _log("action", f"→ {result.descriptor[:100]}")

                history.append({
                    "step": step, "task": task, "tool": dec.tool.name, "args": dec.tool.args,
                    "ok": result.ok, "result": result.descriptor,
                    "artifact_id": result.artifact_id, "error": result.error,
                })
            except Exception as e:
                # A call can fully fail even after failover — don't stop the run.
                _log("error", f"{e} — continuing")
                history.append({"step": step, "error": str(e)})
                continue

    return "[agent6] stopped: max steps reached without an answer"


async def _repl() -> None:
    """Interactive mode: type queries one per line. Memory persists across queries
    in the session (so a fact learned in one query is reusable in the next)."""
    print("agent6 — type a query and press Enter (or 'quit' / Ctrl-D to exit).")
    while True:
        try:
            q = input("\nquery> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q.lower() in ("quit", "exit", "q"):
            break
        await run(q)


if __name__ == "__main__":
    args = " ".join(sys.argv[1:]).strip()
    if args:
        asyncio.run(run(args))      # one-shot:  ... -m agent6.agent6 "your query"
    else:
        asyncio.run(_repl())        # interactive: ... -m agent6.agent6   (then type queries)
