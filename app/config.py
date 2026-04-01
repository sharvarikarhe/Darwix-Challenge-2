from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent

STYLE_PRESETS: dict[str, dict[str, str]] = {
    "cinematic": {
        "label": "Cinematic Film",
        "description": "Polished corporate storytelling with warm realism and filmic depth.",
        "style_lock": (
            "cinematic corporate photography, Sony A7 III, 85mm lens, shallow depth of field, "
            "warm neutral tones, subtle film grain, premium commercial composition, 4K"
        ),
        "palette": "warm white, slate grey, deep teal accents",
        "setting_hint": "modern office or customer environment with grounded realism",
    },
    "photorealistic": {
        "label": "Photorealistic",
        "description": "Clean, high-fidelity realism with natural lighting.",
        "style_lock": (
            "photorealistic documentary-style photography, crisp realistic textures, natural light, "
            "balanced contrast, full-frame camera realism, editorial business photography"
        ),
        "palette": "soft neutrals, steel blue, natural skin tones",
        "setting_hint": "real-world workplace with practical detail and subtle depth",
    },
    "illustration": {
        "label": "Digital Illustration",
        "description": "Stylized modern illustration for pitch-friendly explainers.",
        "style_lock": (
            "high-end digital illustration, clean shapes, layered lighting, subtle gradients, "
            "editorial storytelling art, polished concept-art finish"
        ),
        "palette": "sunlit cream, ink blue, coral highlights",
        "setting_hint": "stylized professional environments with simplified but expressive detail",
    },
    "watercolor": {
        "label": "Watercolor",
        "description": "Soft, expressive scenes with painterly transitions.",
        "style_lock": (
            "refined watercolor illustration, textured paper wash, soft edge blending, "
            "storybook composition, elegant hand-painted business scenes"
        ),
        "palette": "powder blue, sage, muted terracotta, parchment white",
        "setting_hint": "softly rendered business scenes with atmospheric backgrounds",
    },
}


class Settings(BaseSettings):
    app_name: str = "Pitch Visualizer"
    debug: bool = Field(default=False, validation_alias="APP_DEBUG")

    llm_provider: str = "openai"
    llm_model: str = "gpt-4.1-mini"
    llm_review_model: str = "gpt-4.1-mini"
    anthropic_api_key: str | None = None
    anthropic_base_url: str = "https://api.anthropic.com/v1"

    image_provider: str = "auto"
    fal_api_key: str | None = None
    fal_base_url: str = "https://fal.run"
    fal_image_model: str = "fal-ai/flux-pro/v1.1-ultra"
    fal_demo_image_model: str = "fal-ai/flux/schnell"
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_text_model: str = "gpt-4.1-mini"
    openai_review_model: str = "gpt-4.1-mini"
    openai_image_model: str = "gpt-image-1"

    enable_llm_analysis: bool = True
    enable_prompt_supercharge: bool = True
    enable_review_loop: bool = True
    enable_semantic_grouping: bool = True

    min_scenes: int = 3
    max_scenes: int = 5
    concurrent_image_jobs: int = 4
    max_review_attempts: int = 3
    request_timeout: float = 90.0
    default_style: str = "cinematic"
    semantic_similarity_threshold: float = 0.58
    review_pass_threshold: float = 0.78
    image_size: str = "1536x1024"

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def resolved_image_provider(self) -> str:
        if self.image_provider == "auto":
            if self.fal_api_key:
                return "fal"
            return "openai" if self.openai_api_key else "mock"
        return self.image_provider

    @property
    def resolved_llm_provider(self) -> str:
        if self.llm_provider == "openai" and self.openai_api_key:
            return "openai"
        if self.llm_provider == "anthropic" and self.anthropic_api_key:
            return "anthropic"
        if self.openai_api_key:
            return "openai"
        if self.anthropic_api_key:
            return "anthropic"
        return "none"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def get_style_preset(style_name: str) -> dict[str, str]:
    return STYLE_PRESETS.get(style_name, STYLE_PRESETS["cinematic"])
