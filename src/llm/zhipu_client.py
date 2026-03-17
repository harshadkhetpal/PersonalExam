from __future__ import annotations

from pathlib import Path
from typing import Any

import requests

from src.utils.io_utils import image_to_data_url
from src.utils.json_utils import extract_json_from_text


class ZhipuClient:
    def __init__(self, api_key: str, base_url: str, timeout: int = 120):
        self.api_key = api_key
        self.base_url = base_url
        self.timeout = timeout

    def _chat(self, model: str, messages: list[dict[str, Any]], temperature: float = 0.1) -> str:
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        response = requests.post(
            self.base_url,
            headers=headers,
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()

        content = data["choices"][0]["message"]["content"]
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            text_parts = [item.get("text", "") for item in content if isinstance(item, dict)]
            return "\n".join([part for part in text_parts if part])
        return str(content)

    def extract_concepts_from_image(self, model: str, image_path: Path, prompt: str) -> dict:
        image_data_url = image_to_data_url(image_path)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                ],
            }
        ]
        raw = self._chat(model=model, messages=messages, temperature=0.1)
        return extract_json_from_text(raw)

    def infer_relations(self, model: str, prompt: str) -> dict:
        messages = [{"role": "user", "content": prompt}]
        raw = self._chat(model=model, messages=messages, temperature=0.1)
        return extract_json_from_text(raw)
