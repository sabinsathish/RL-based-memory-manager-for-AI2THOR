import json
from typing import Any, Dict, List, Optional

from llm_client import call_policy


def _normalize_mode(mode: str) -> str:
    m = (mode or "").upper().strip()
    if m in {"TASK", "INFO", "CLARIFY", "CONTROL"}:
        return m
    return "INFO"


def route_user_input(
    user_text: str,
    conversation_context: Optional[List[Dict[str, str]]] = None,
    scene_state_summary: str = "",
    memory_snippets: Optional[List[str]] = None,
    last_action_outcome: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Dynamic router using policy LLM only (no regex/keyword rules)."""
    decision = call_policy(
        user_message=user_text,
        conversation_context=conversation_context or [],
        scene_state_summary=scene_state_summary,
        memory_snippets=memory_snippets or [],
        last_action_outcome=last_action_outcome or {},
        policy_addon=(
            "You are routing only. Choose exactly one mode among CONTROL, TASK, INFO, CLARIFY. "
            "Use CLARIFY when user intent is ambiguous or missing key details. "
            "If uncertain, choose CLARIFY. Keep response concise."
        ),
    )

    mode = _normalize_mode(str(decision.get("mode", "INFO")))
    confidence = decision.get("confidence", 0.0)
    try:
        confidence = max(0.0, min(1.0, float(confidence)))
    except Exception:
        confidence = 0.0

    why = str(decision.get("response", "")).strip() or "Policy router decision"

    return {
        "mode": mode,
        "confidence": confidence,
        "why": why,
        "response": str(decision.get("response", "")).strip(),
        "safety": decision.get("safety"),
        "ask_confirmation": bool(decision.get("ask_confirmation", False)),
        "raw": decision,
    }
