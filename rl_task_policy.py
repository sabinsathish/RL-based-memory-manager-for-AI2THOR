import hashlib
import json
import math
import re
import time
from typing import Any, Dict, List, Optional


class RLTaskPolicy:
    """
    Lightweight contextual bandit for task-planning strategy selection.

    This is not full deep RL. It is a pragmatic reinforcement layer that:
    - clusters similar tasks by normalized task signature
    - tracks rewards for planning strategy profiles
    - chooses the best strategy with a small exploration bonus
    - learns from empty plans and failed executions
    """

    STRATEGIES = {
        "balanced": {
            "prefer_fallback": False,
            "planning_hint": "",
        },
        "concise": {
            "prefer_fallback": False,
            "planning_hint": (
                "Keep the plan short, grounded in exact scene objects, and avoid speculative extra steps. "
                "If holding the wrong item, explicitly recover first."
            ),
        },
        "recovery": {
            "prefer_fallback": True,
            "planning_hint": (
                "Previous similar attempts failed. Prefer a conservative recovery plan, reuse successful memory if "
                "available, and do not return an empty plan unless the goal is explicitly satisfied."
            ),
        },
    }

    def __init__(self, store: Any):
        self.store = store
        self._init_schema()

    def _init_schema(self) -> None:
        conn = self.store.get_connection()
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS rl_task_policy (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_signature TEXT,
                strategy TEXT,
                q_value REAL DEFAULT 0.0,
                attempts INTEGER DEFAULT 0,
                successes INTEGER DEFAULT 0,
                failures INTEGER DEFAULT 0,
                empty_plans INTEGER DEFAULT 0,
                last_reward REAL DEFAULT 0.0,
                last_updated REAL,
                UNIQUE(task_signature, strategy)
            )
            """
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_rl_task_policy_sig ON rl_task_policy(task_signature)")
        conn.commit()
        conn.close()

    def _normalize_text(self, text: str) -> str:
        t = (text or "").lower().strip()
        t = re.sub(r"[^a-z0-9\s]", " ", t)
        t = re.sub(r"\s+", " ", t).strip()
        stop = {
            "the", "a", "an", "to", "in", "on", "at", "for", "of", "and", "or", "please",
            "me", "you", "can", "could", "would",
        }
        tokens = [token for token in t.split() if token not in stop]
        return " ".join(tokens[:24])

    def task_signature(self, scene: str, instruction: str, goal: str) -> str:
        payload = {
            "scene": scene,
            "instruction": self._normalize_text(instruction),
            "goal": self._normalize_text(goal),
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=True)
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    def choose(self, scene: str, instruction: str, goal: str) -> Dict[str, Any]:
        signature = self.task_signature(scene, instruction, goal)
        conn = self.store.get_connection()
        cur = conn.cursor()
        rows = cur.execute(
            """
            SELECT strategy, q_value, attempts, successes, failures, empty_plans
            FROM rl_task_policy
            WHERE task_signature = ?
            """,
            (signature,),
        ).fetchall()
        conn.close()

        stats = {
            str(row["strategy"]): {
                "q_value": float(row["q_value"] or 0.0),
                "attempts": int(row["attempts"] or 0),
                "successes": int(row["successes"] or 0),
                "failures": int(row["failures"] or 0),
                "empty_plans": int(row["empty_plans"] or 0),
            }
            for row in rows
        }

        total_attempts = sum(item["attempts"] for item in stats.values())
        best_strategy = "balanced"
        best_score = float("-inf")
        for strategy in self.STRATEGIES:
            row = stats.get(strategy, {})
            attempts = int(row.get("attempts", 0))
            q_value = float(row.get("q_value", 0.0))
            empty_penalty = 0.15 * float(row.get("empty_plans", 0))
            exploration = math.sqrt(math.log(total_attempts + 2.0) / (attempts + 1.0))
            score = q_value + (0.35 * exploration) - empty_penalty
            if score > best_score:
                best_score = score
                best_strategy = strategy

        chosen = dict(self.STRATEGIES[best_strategy])
        chosen["strategy"] = best_strategy
        chosen["task_signature"] = signature
        chosen["stats"] = stats.get(best_strategy, {"attempts": 0, "q_value": 0.0})
        return chosen

    def update(self,
               task_signature: str,
               strategy: str,
               success: bool,
               empty_plan: bool = False,
               reward_bonus: float = 0.0) -> None:
        if strategy not in self.STRATEGIES:
            return

        base_reward = 1.0 if success else -0.75
        if empty_plan:
            base_reward -= 0.5
        reward = base_reward + float(reward_bonus)

        conn = self.store.get_connection()
        cur = conn.cursor()
        cur.execute(
            """
            INSERT OR IGNORE INTO rl_task_policy(
                task_signature, strategy, q_value, attempts, successes, failures, empty_plans, last_reward, last_updated
            )
            VALUES (?, ?, 0.0, 0, 0, 0, 0, 0.0, ?)
            """,
            (task_signature, strategy, time.time()),
        )
        row = cur.execute(
            """
            SELECT q_value, attempts, successes, failures, empty_plans
            FROM rl_task_policy
            WHERE task_signature = ? AND strategy = ?
            """,
            (task_signature, strategy),
        ).fetchone()
        attempts = int(row["attempts"] or 0) + 1
        alpha = 1.0 / max(1, attempts)
        q_value = float(row["q_value"] or 0.0)
        updated_q = q_value + (alpha * (reward - q_value))
        successes = int(row["successes"] or 0) + (1 if success else 0)
        failures = int(row["failures"] or 0) + (0 if success else 1)
        empty_plans = int(row["empty_plans"] or 0) + (1 if empty_plan else 0)

        cur.execute(
            """
            UPDATE rl_task_policy
            SET q_value = ?, attempts = ?, successes = ?, failures = ?, empty_plans = ?,
                last_reward = ?, last_updated = ?
            WHERE task_signature = ? AND strategy = ?
            """,
            (
                updated_q,
                attempts,
                successes,
                failures,
                empty_plans,
                reward,
                time.time(),
                task_signature,
                strategy,
            ),
        )
        conn.commit()
        conn.close()

    def summarize(self, scene: str, instruction: str, goal: str) -> List[str]:
        choice = self.choose(scene, instruction, goal)
        stats = choice.get("stats", {})
        return [
            f"rl_strategy={choice.get('strategy')}",
            f"rl_attempts={stats.get('attempts', 0)}",
            f"rl_q={float(stats.get('q_value', 0.0)):.2f}",
        ]
