from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


load_dotenv(override=True)


@dataclass
class Settings:
    zhipu_api_key: str
    zhipu_base_url: str
    zhipu_multimodal_model: str
    zhipu_text_model: str
    materials_dir: Path | None
    output_dir: Path
    request_timeout: int = 120

    @classmethod
    def from_env(cls) -> "Settings":
        materials_dir_value = os.getenv("MATERIALS_DIR", "").strip()
        output_dir_value = os.getenv("OUTPUT_DIR", "./outputs").strip()

        materials_dir = Path(materials_dir_value).expanduser() if materials_dir_value else None
        output_dir = Path(output_dir_value).expanduser()

        return cls(
            zhipu_api_key=os.getenv("ZHIPU_API_KEY", "").strip(),
            zhipu_base_url=os.getenv(
                "ZHIPU_BASE_URL",
                "https://open.bigmodel.cn/api/paas/v4/chat/completions",
            ).strip(),
            zhipu_multimodal_model=os.getenv("ZHIPU_MULTIMODAL_MODEL", "glm-4.6v").strip(),
            zhipu_text_model=os.getenv("ZHIPU_TEXT_MODEL", "glm-4.7").strip(),
            materials_dir=materials_dir,
            output_dir=output_dir,
            request_timeout=int(os.getenv("REQUEST_TIMEOUT", "120")),
        )

    def validate(self) -> None:
        missing = []
        if not self.zhipu_api_key:
            missing.append("ZHIPU_API_KEY")
        if self.materials_dir is None:
            missing.append("MATERIALS_DIR")

        if missing:
            joined = ", ".join(missing)
            raise ValueError(f"Missing required config: {joined}")

        assert self.materials_dir is not None
        if not self.materials_dir.exists():
            raise FileNotFoundError(f"Materials directory not found: {self.materials_dir}")
