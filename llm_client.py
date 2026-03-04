import requests, json
import re
import time
from typing import Any, Dict, List, Optional

# Import configuration from centralized config file
try:
    from config import LLM_CONFIG
    LLM_URL = LLM_CONFIG["url"]
    MODEL = LLM_CONFIG["model"]
    API_TOKEN = LLM_CONFIG["api_token"]
    TIMEOUT = LLM_CONFIG.get("timeout", 60)
except ImportError:
    # Fallback to direct configuration if config.py not available
    LLM_URL = "http://134.199.203.175:8000/v1/chat/completions"
    MODEL = "openai/gpt-oss-120b"
    API_TOKEN ="GGimQV2tUrculnHvUnt7KnLg5W3nm6OhqF5+NZLs9a2TvmyPG"
    TIMEOUT = 30

def call_llm(system_prompt, user_prompt, temperature=0.1):
    """
    Call GPT-OSS-120B language model (OpenAI-compatible /v1/chat/completions).

    Adds:
    - env/config-driven URL/model/token
    - retries for transient failures (429/502/503/504)
    - only sends Authorization header if token is provided
    """
    # If caller uses default temperature, prefer config default when available
    try:
        from config import LLM_CONFIG
        if temperature == 0.1 and "default_temperature" in LLM_CONFIG:
            temperature = LLM_CONFIG.get("default_temperature", temperature)
        max_retries = int(LLM_CONFIG.get("max_retries", 3))
        timeout = int(LLM_CONFIG.get("timeout", TIMEOUT))
    except Exception:
        max_retries = 3
        timeout = TIMEOUT

    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "temperature": temperature
    }

    headers = {"Content-Type": "application/json"}
    if API_TOKEN:
        headers["Authorization"] = f"Bearer {API_TOKEN}"

    last_err = None
    for attempt in range(max_retries):
        try:
            r = requests.post(LLM_URL, json=payload, headers=headers, timeout=timeout)

            # Retry common transient errors from big model servers
            if r.status_code in (429, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue

            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]

        except requests.exceptions.Timeout:
            last_err = Exception(f"LLM request timed out after {timeout} seconds")
        except requests.exceptions.ConnectionError:
            last_err = Exception(f"Cannot connect to LLM server at {LLM_URL}")
        except requests.exceptions.HTTPError as e:
            last_err = Exception(f"LLM server error: {e} (status={getattr(r, 'status_code', 'unknown')})")
        except KeyError:
            last_err = Exception("Unexpected LLM response format")
        except Exception as e:
            last_err = e

        time.sleep(1.0 * (attempt + 1))

    raise Exception(f"LLM server error after {max_retries} retries: {last_err}")


def _extract_balanced_json_fragment(text: str) -> Optional[str]:
    start = None
    opening = None
    closing = None
    for idx, ch in enumerate(text):
        if ch == "{":
            start = idx
            opening, closing = "{", "}"
            break
        if ch == "[":
            start = idx
            opening, closing = "[", "]"
            break

    if start is None:
        return None

    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
            continue
        if ch == opening:
            depth += 1
            continue
        if ch == closing:
            depth -= 1
            if depth == 0:
                return text[start:idx + 1]

    return None


def parse_llm_json(raw: Any) -> Any:
    if isinstance(raw, (dict, list)):
        return raw
    if raw is None:
        raise ValueError("LLM output was empty")

    text = str(raw).strip()
    if not text:
        raise ValueError("LLM output was empty")

    candidates: List[str] = []
    candidates.append(text)

    fence_stripped = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE).strip()
    fence_stripped = re.sub(r"\s*```$", "", fence_stripped).strip()
    if fence_stripped != text:
        candidates.append(fence_stripped)

    fragment = _extract_balanced_json_fragment(fence_stripped)
    if fragment and fragment not in candidates:
        candidates.append(fragment)

    cleaned_candidates: List[str] = []
    for candidate in candidates:
        cleaned_candidates.append(candidate)
        trailing_comma_fixed = re.sub(r",(\s*[}\]])", r"\1", candidate)
        if trailing_comma_fixed != candidate:
            cleaned_candidates.append(trailing_comma_fixed)

    last_error = None
    for candidate in cleaned_candidates:
        try:
            return json.loads(candidate)
        except Exception as e:
            last_error = e

    raise ValueError(f"Failed to parse LLM JSON: {last_error}")


def _normalize_policy_output(raw: Any) -> Dict[str, Any]:
    """Validate and normalize policy JSON output."""
    if not isinstance(raw, dict):
        raise ValueError("Policy output must be a JSON object")

    mode = str(raw.get("mode", "")).upper()
    if mode not in {"TASK", "INFO", "CLARIFY", "CONTROL"}:
        raise ValueError(f"Invalid policy mode: {mode}")

    response = raw.get("response", "")
    if response is None:
        response = ""
    response = str(response)

    goal = raw.get("goal")
    if goal is None:
        goal = {}
    if not isinstance(goal, dict):
        goal = {"label": str(goal), "arguments": {}}
    goal.setdefault("label", "")
    goal.setdefault("arguments", {})
    if not isinstance(goal["arguments"], dict):
        goal["arguments"] = {}

    safety = raw.get("safety")
    if safety is not None and not isinstance(safety, dict):
        safety = {"reason": str(safety)}

    try:
        confidence = float(raw.get("confidence", 0.0))
    except Exception:
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))

    ask_confirmation = bool(raw.get("ask_confirmation", False))

    return {
        "mode": mode,
        "response": response,
        "goal": goal,
        "safety": safety,
        "confidence": confidence,
        "ask_confirmation": ask_confirmation,
    }


def call_policy(user_message: str,
                conversation_context: Optional[List[Dict[str, str]]] = None,
                scene_state_summary: str = "",
                memory_snippets: Optional[List[str]] = None,
                last_action_outcome: Optional[Dict[str, Any]] = None,
                policy_addon: str = "") -> Dict[str, Any]:
    """
    Policy-level router. Returns strict JSON with:
      mode, response, goal, safety, confidence, ask_confirmation

    Retries once if the model returns invalid JSON/schema.
    """
    context = conversation_context or []
    snippets = memory_snippets or []

    policy_system_prompt = (
        "You are a decision policy layer for a robot assistant.\n"
        "Decide what to do before how to do it.\n"
        "Return ONLY valid JSON (no markdown, no prose) with this exact schema:\n"
        "{\n"
        "  \"mode\": \"TASK\" | \"INFO\" | \"CLARIFY\" | \"CONTROL\",\n"
        "  \"response\": \"string\",\n"
        "  \"goal\": {\"label\": \"string\", \"arguments\": {}},\n"
        "  \"safety\": {\"blocked\": boolean, \"reason\": \"string\", \"explanation\": \"string\"} | null,\n"
        "  \"confidence\": 0.0,\n"
        "  \"ask_confirmation\": false\n"
        "}\n"
        "Rules:\n"
        "- Use TASK only when the user is asking for environment actions.\n"
        "- Use INFO for questions/explanations.\n"
        "- Use CLARIFY when request is ambiguous/missing key details.\n"
        "- Do NOT ask the user for an object's location if the task can be solved from scene metadata.\n"
        "- If a user requests an action on a named object/container, prefer TASK and let the planner use metadata to find it.\n"
        "- Ask CLARIFY only when the target object or intended action itself is ambiguous, not when location is unknown.\n"
        "- Use CONTROL for meta control commands.\n"
        "- If impossible/unsafe, include safety with blocked=true and clear reason.\n"
        "- Keep response concise and natural. For TASK, response can be empty.\n"
        "- ask_confirmation should be true only for ambiguous risky TASK requests."
    )

    policy_user_payload = {
        "user_message": user_message,
        "conversation_context": context[-8:],
        "scene_state_summary": scene_state_summary,
        "memory_snippets": snippets[:12],
        "last_action_outcome": last_action_outcome or {},
        "policy_addon": policy_addon or "",
    }
    user_prompt = json.dumps(policy_user_payload, ensure_ascii=True, indent=2)

    attempts = 2
    last_error = None
    for i in range(attempts):
        try:
            raw = call_llm(
                system_prompt=policy_system_prompt,
                user_prompt=user_prompt,
                temperature=0.0
            )
            parsed = parse_llm_json(raw)
            return _normalize_policy_output(parsed)
        except Exception as e:
            last_error = e
            if i == attempts - 1:
                break
            user_prompt = (
                user_prompt
                + "\n\nPrevious output was invalid. Return JSON only and match the required schema exactly."
            )

    raise Exception(f"Policy call failed: {last_error}")

def test_llm_connection():
    """
    Test connection to LLM server
    
    Returns:
        bool: True if connection successful
    """
    try:
        response = call_llm(
            system_prompt="You are a helpful assistant.",
            user_prompt="Say 'OK' if you can hear me.",
            temperature=0.0
        )
        print(f"✅ LLM connection successful")
        print(f"   Server: {LLM_URL}")
        print(f"   Model: {MODEL}")
        print(f"   Response: {response[:50]}...")
        return True
    
    except Exception as e:
        print(f"❌ LLM connection failed: {e}")
        print(f"   Server: {LLM_URL}")
        return False

if __name__ == "__main__":
    # Test LLM connection when run directly
    print("\n🧪 Testing LLM Connection...")
    test_llm_connection()
