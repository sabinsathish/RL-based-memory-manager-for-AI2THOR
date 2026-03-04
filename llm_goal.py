import requests
from llm_client import parse_llm_json

LLM_URL = "http://134.199.203.175:8000/v1/chat/completions"
MODEL = "openai/gpt-oss-120b"
API_TOKEN = "EkHD/x1g2mjG1DhV9Dw/MFkKMYuF8KiSHhviXBWR2/NJK3qcv"
SYSTEM_PROMPT = """
You are an embodied AI agent assistant.
Convert a user request into **one or more symbolic goals**.
Do NOT output actions. Use environment-agnostic symbolic predicates.

Allowed predicates:
- Has(agent, Object)
- At(agent, Location)
- Open(Object)
- Clean(Object)

Output JSON only. Example:
{ "goals": ["Has(agent, Apple)", "At(agent, Table)"] }
"""

def get_goals(user_text):
    # Hard commonsense overrides
    user_text = user_text.lower()
    if "thirsty" in user_text:
        return ["Has(agent, Apple)"]
    if "hungry" in user_text:
        return ["Has(agent, Apple)"]
    if "sit" in user_text or "tired" in user_text:
        return ["At(agent, Chair)"]

    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text}
        ],
        "temperature": 0.1
    }

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_TOKEN}"
    }

    r = requests.post(LLM_URL, json=payload, headers=headers, timeout=60)
    r.raise_for_status()
    data = r.json()["choices"][0]["message"]["content"]
    return parse_llm_json(data)["goals"]
