"""
Task Memory Advisor

Purpose:
- Summarize task outcomes and success trends from memory.
- Identify tasks/approaches to avoid and propose alternate strategy.
- Build minimal context payload for LLM (memory-first).
- Keep per-session cache to resolve references like "do the first task again".
"""

import re
import json
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple

from memory_system import AgentMemorySystem
from intent_inference import infer_goal


ORDINAL_WORDS = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "last": -1,
}


@dataclass
class CachedTask:
    index: int
    instruction: str
    scene: str
    goals: List[str]
    memory_used: bool
    should_call_llm: bool
    approach: str
    minimal_packet: Dict[str, Any]


class SessionTaskCache:
    def __init__(self):
        self.tasks: List[CachedTask] = []

    def add(self, task: CachedTask):
        self.tasks.append(task)

    def get(self, ref: str) -> Optional[CachedTask]:
        if not self.tasks:
            return None

        t = ref.strip().lower()
        if not t:
            return self.tasks[-1]

        if t.isdigit():
            idx = int(t)
            if 1 <= idx <= len(self.tasks):
                return self.tasks[idx - 1]
            return None

        if t in ORDINAL_WORDS:
            val = ORDINAL_WORDS[t]
            if val == -1:
                return self.tasks[-1]
            if 1 <= val <= len(self.tasks):
                return self.tasks[val - 1]
            return None

        m = re.search(r"(first|second|third|fourth|fifth|last|\d+)", t)
        if m:
            return self.get(m.group(1))

        return None

    def list_tasks(self) -> List[CachedTask]:
        return self.tasks


class TaskMemoryAdvisor:
    def __init__(self, memory_path: str = "memory", scene: str = "FloorPlan1"):
        self.memory = AgentMemorySystem(memory_path=memory_path)
        self.scene = scene
        self.cache = SessionTaskCache()

    # ---------- reporting ----------
    def summarize_tasks(self, scene: Optional[str] = None, limit: int = 10) -> List[Dict[str, Any]]:
        """Aggregate task outcomes from feedback table (includes failures)."""
        scene = scene or self.scene
        conn = self.memory.memory_store.get_connection()
        cur = conn.cursor()
        rows = cur.execute(
            """
            SELECT user_message,
                   COUNT(*) AS attempts,
                   SUM(CASE WHEN outcome_success = 1 THEN 1 ELSE 0 END) AS success_count,
                   SUM(CASE WHEN feedback_value < 0 THEN 1 ELSE 0 END) AS negative_feedbacks,
                   MAX(timestamp) AS last_seen
            FROM interaction_feedback
            WHERE scene = ?
            GROUP BY user_message
            ORDER BY attempts DESC, last_seen DESC
            LIMIT ?
            """,
            (scene, max(1, int(limit))),
        ).fetchall()
        conn.close()

        out: List[Dict[str, Any]] = []
        for r in rows:
            attempts = int(r["attempts"] or 0)
            succ = int(r["success_count"] or 0)
            neg = int(r["negative_feedbacks"] or 0)
            rate = (succ / attempts) if attempts else 0.0
            out.append(
                {
                    "task": str(r["user_message"] or ""),
                    "attempts": attempts,
                    "success_rate": round(rate, 3),
                    "negative_feedbacks": neg,
                }
            )
        return out

    def tasks_not_to_perform(self, scene: Optional[str] = None) -> List[Dict[str, Any]]:
        """Identify risky tasks and propose alternative approach."""
        scene = scene or self.scene
        risky: List[Dict[str, Any]] = []

        summary = self.summarize_tasks(scene=scene, limit=100)
        for item in summary:
            attempts = item["attempts"]
            success_rate = item["success_rate"]
            neg = item["negative_feedbacks"]
            if attempts >= 2 and (success_rate < 0.5 or neg >= 2):
                risky.append(
                    {
                        "task": item["task"],
                        "reason": f"Low performance: success_rate={success_rate:.2f}, negative_feedback={neg}/{attempts}",
                        "new_approach": (
                            "Use memory-first approach: retrieve known successful procedure and intermediate subtasks, "
                            "then run fallback planner with shorter plan constraints."
                        ),
                    }
                )

        # Add planner-method risk signals.
        conn = self.memory.memory_store.get_connection()
        cur = conn.cursor()
        method_rows = cur.execute(
            """
            SELECT method, goal, attempts, failures, consecutive_failures
            FROM planner_method_stats
            WHERE scene = ?
            ORDER BY consecutive_failures DESC, failures DESC
            LIMIT 30
            """,
            (scene,),
        ).fetchall()
        conn.close()

        for r in method_rows:
            attempts = int(r["attempts"] or 0)
            failures = int(r["failures"] or 0)
            consec = int(r["consecutive_failures"] or 0)
            if attempts < 2:
                continue
            fail_rate = failures / max(1, attempts)
            if fail_rate >= 0.6 or consec >= 2:
                risky.append(
                    {
                        "task": f"goal={r['goal']}",
                        "reason": (
                            f"Planner '{r['method']}' unstable: fail_rate={fail_rate:.2f}, "
                            f"consecutive_failures={consec}"
                        ),
                        "new_approach": (
                            "Do not use this planner path first. Use alternate planner method and enforce "
                            "minimal-step execution with procedural-memory guidance."
                        ),
                    }
                )

        # Deduplicate by task+reason
        seen = set()
        deduped = []
        for x in risky:
            key = (x["task"], x["reason"])
            if key in seen:
                continue
            seen.add(key)
            deduped.append(x)

        return deduped

    # ---------- minimal LLM context ----------
    def _build_goal_from_instruction(self, instruction: str) -> List[str]:
        try:
            data = infer_goal(instruction)
            goals = data.get("goals") if isinstance(data, dict) else None
            if isinstance(goals, list) and goals:
                return [str(g) for g in goals if str(g).strip()]
        except Exception:
            pass
        return ["GetSpecificObject"]

    def build_minimal_execution_packet(self, instruction: str, scene: Optional[str] = None) -> Dict[str, Any]:
        """
        Memory-first packet builder.
        If memory is strong, avoid LLM call and use local procedure/subtasks.
        """
        scene = scene or self.scene
        goals = self._build_goal_from_instruction(instruction)

        goal_payload: List[Dict[str, Any]] = []
        memory_used = False
        should_call_llm = False

        for goal in goals:
            insights = self.memory.get_task_insights(goal, scene)
            subtasks = self.memory.suggest_intermediate_tasks(goal, scene, limit=5)

            success_rate, attempts = insights.get("success_rate", (0.5, 0))
            procedure = insights.get("known_procedure") or insights.get("generalized_procedure")
            similar = insights.get("similar_episodes", []) or insights.get("generalized_episodes", [])

            local_ready = bool(procedure or subtasks or similar)
            strong_local = bool(local_ready and attempts >= 1 and success_rate >= 0.6)

            if local_ready:
                memory_used = True

            # Minimal context only: no long histories.
            tiny_examples = []
            for ep in (similar[:2] if isinstance(similar, list) else []):
                tiny_examples.append(
                    {
                        "goal": ep.get("goal"),
                        "scene": ep.get("scene"),
                        "steps": ep.get("steps", len(ep.get("actions", [])) if isinstance(ep, dict) else 0),
                        "similarity": ep.get("similarity", None),
                    }
                )

            procedure_steps = []
            if procedure and isinstance(procedure, dict):
                for s in (procedure.get("steps", [])[:5]):
                    procedure_steps.append(
                        {
                            "action": s.get("action"),
                            "objectType": s.get("objectType", ""),
                            "target": s.get("target", ""),
                        }
                    )

            goal_payload.append(
                {
                    "goal": goal,
                    "success_rate": round(float(success_rate), 3),
                    "attempts": int(attempts),
                    "recommended_subtasks": subtasks[:5],
                    "known_procedure_steps": procedure_steps,
                    "example_memories": tiny_examples,
                    "use_local_memory_first": strong_local,
                }
            )

            if not strong_local:
                should_call_llm = True

        # planner guidance (minimal)
        planner_guidance = []
        for method in ("smart_planner_llm", "smart_planner_fallback"):
            stats = self.memory.get_planner_method_stats(method, goals[0], scene)
            planner_guidance.append(
                {
                    "method": method,
                    "failure_rate": round(float(stats.get("failure_rate", 0.0)), 3),
                    "consecutive_failures": int(stats.get("consecutive_failures", 0)),
                    "usable_now": self.memory.should_use_planner_method(method, goals[0], scene),
                }
            )

        # choose approach
        if memory_used and not should_call_llm:
            approach = "Use local memory only: execute known procedure + recommended subtasks."
        elif memory_used and should_call_llm:
            approach = "Use local memory first, send only minimal packet to LLM for missing steps."
        else:
            approach = "Insufficient memory; call LLM with compact context packet only."

        packet = {
            "instruction": instruction,
            "scene": scene,
            "goals": goals,
            "approach": approach,
            "memory_used": memory_used,
            "should_call_llm": should_call_llm,
            "goal_context": goal_payload,
            "planner_guidance": planner_guidance,
            "preference_rules": self.memory.get_preference_rules(limit=3),
        }

        # cache for session references
        idx = len(self.cache.list_tasks()) + 1
        self.cache.add(
            CachedTask(
                index=idx,
                instruction=instruction,
                scene=scene,
                goals=goals,
                memory_used=memory_used,
                should_call_llm=should_call_llm,
                approach=approach,
                minimal_packet=packet,
            )
        )

        return packet

    def resolve_task_reference(self, text: str) -> Optional[CachedTask]:
        """Resolve 'first task again', 'do task 2 again', 'last task again'."""
        t = text.lower()
        if "again" not in t and "repeat" not in t:
            return None

        # direct ordinal in sentence
        m = re.search(r"\b(first|second|third|fourth|fifth|last|\d+)\b", t)
        if m:
            return self.cache.get(m.group(1))

        # plain "do it again" -> last
        return self.cache.get("last")


def _print_json(data: Any):
    print(json.dumps(data, indent=2, ensure_ascii=True))


def main():
    advisor = TaskMemoryAdvisor(memory_path="memory", scene="FloorPlan1")

    print("Task Memory Advisor")
    print("Commands:")
    print("  summary                -> show task success summary")
    print("  avoid                  -> show tasks not to perform + alternate approach")
    print("  plan <instruction>     -> build minimal memory-first execution packet")
    print("  again <n|first|last>   -> reuse cached task packet")
    print("  cache                  -> list session task cache")
    print("  scene <FloorPlanX>     -> change active scene")
    print("  exit                   -> quit")

    while True:
        try:
            cmd = input("advisor> ").strip()
            if not cmd:
                continue

            if cmd.lower() in {"exit", "quit"}:
                break

            if cmd.lower().startswith("scene "):
                advisor.scene = cmd.split(" ", 1)[1].strip()
                print(f"Scene set to {advisor.scene}")
                continue

            if cmd.lower() == "summary":
                _print_json(advisor.summarize_tasks())
                continue

            if cmd.lower() == "avoid":
                _print_json(advisor.tasks_not_to_perform())
                continue

            if cmd.lower() == "cache":
                out = [asdict(t) for t in advisor.cache.list_tasks()]
                _print_json(out)
                continue

            if cmd.lower().startswith("again"):
                ref = cmd.split(" ", 1)[1].strip() if " " in cmd else "last"
                hit = advisor.cache.get(ref)
                if not hit:
                    print("No cached task for that reference.")
                    continue
                print(f"Reusing cached task #{hit.index}: {hit.instruction}")
                _print_json(hit.minimal_packet)
                continue

            # Natural phrase support: "can you do the first task again"
            hit = advisor.resolve_task_reference(cmd)
            if hit:
                print(f"Resolved reference -> cached task #{hit.index}: {hit.instruction}")
                _print_json(hit.minimal_packet)
                continue

            if cmd.lower().startswith("plan "):
                instruction = cmd.split(" ", 1)[1].strip()
                _print_json(advisor.build_minimal_execution_packet(instruction))
                continue

            print("Unknown command. Use: summary | avoid | plan <instruction> | again <ref> | cache | scene <x> | exit")

        except KeyboardInterrupt:
            print("\nExiting advisor...")
            break
        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    main()
