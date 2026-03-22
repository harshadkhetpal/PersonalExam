from __future__ import annotations

import json


def extract_json_from_text(text: str) -> dict:
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = candidate.strip("`")
        if candidate.startswith("json"):
            candidate = candidate[4:].strip()

    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass

    start = candidate.find("{")
    end = candidate.rfind("}")
    if start >= 0 and end > start:
        possible = candidate[start : end + 1]
        return json.loads(possible)

    raise ValueError("No valid JSON object found in model response.")
