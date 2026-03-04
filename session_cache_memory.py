"""
Session Cache Memory (ephemeral, in-process only)

Purpose:
- Keep short-lived task experience for the current run.
- Improve repeated tasks without touching persistent memory.
- Provide compact structured hints for planner routing.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import re
import time


@dataclass
class SessionTaskRecord:
    timestamp: float
    scene: str
    instruction: str
    goal: str
    plan: List[Dict[str, Any]]
    success: bool
    message: str
    error_type: str


class SessionCacheMemory:
    def __init__(self, max_records: int = 100):
        self.max_records = max_records
        self.records: List[SessionTaskRecord] = []

    def _normalize(self, text: str) -> str:
        t = (text or "").lower().strip()
        t = re.sub(r"[^a-z0-9\s]", " ", t)
        t = re.sub(r"\s+", " ", t).strip()
        return t

    def _classify_error(self, message: str) -> str:
        m = (message or "").lower()
        if "visibility" in m or "not found within the specified visibility" in m:
            return "visibility_target_missing"
        if "not holding" in m or "hands full" in m:
            return "inventory_mismatch"
        if "not in scene" in m:
            return "object_absent"
        if "cannot reach" in m:
            return "navigation_unreachable"
        return "generic_failure"

    def add_attempt(self,
                    scene: str,
                    instruction: str,
                    goal: str,
                    plan: Optional[List[Dict[str, Any]]],
                    success: bool,
                    message: str):
        rec = SessionTaskRecord(
            timestamp=time.time(),
            scene=scene,
            instruction=instruction,
            goal=goal,
            plan=(plan or []),
            success=bool(success),
            message=message or "",
            error_type="" if success else self._classify_error(message),
        )
        self.records.append(rec)
        if len(self.records) > self.max_records:
            self.records = self.records[-self.max_records:]

    def get_structured_hint(self, scene: str, instruction: str, goal: str) -> Dict[str, Any]:
        """
        Return compact context for repeated-task improvement.
        """
        norm_i = self._normalize(instruction)
        norm_g = self._normalize(goal)

        same_scene = [r for r in self.records if r.scene == scene]
        exact = [r for r in same_scene if self._normalize(r.instruction) == norm_i or self._normalize(r.goal) == norm_g]
        related = exact if exact else same_scene[-12:]

        latest_success = None
        for r in reversed(related):
            if r.success and r.plan:
                latest_success = r
                break

        fail_types: Dict[str, int] = {}
        for r in related:
            if r.success:
                continue
            fail_types[r.error_type] = fail_types.get(r.error_type, 0) + 1

        avoid_rules: List[str] = []
        if fail_types.get("visibility_target_missing", 0) > 0:
            avoid_rules.append("Before PutObject/OpenObject/Toggle actions, ensure NavigateToObject(target) immediately beforehand.")
        if fail_types.get("inventory_mismatch", 0) > 0:
            avoid_rules.append("Validate held object matches planned objectType before placement actions.")
        if fail_types.get("navigation_unreachable", 0) > 0:
            avoid_rules.append("Prefer shorter plan and nearest viable object instance.")

        return {
            "session_repeat_detected": bool(exact),
            "similar_attempts": len(related),
            "latest_success_plan": (latest_success.plan[:8] if latest_success else []),
            "recent_failure_types": fail_types,
            "avoid_rules": avoid_rules[:4],
        }
