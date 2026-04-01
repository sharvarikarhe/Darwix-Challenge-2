from __future__ import annotations

import base64
import html
import mimetypes
from dataclasses import dataclass
from hashlib import md5
from textwrap import wrap

import httpx

from app.config import Settings, get_style_preset


class OpenAIClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    async def _post(self, path: str, payload: dict) -> dict:
        headers = {
            "Authorization": f"Bearer {self.settings.openai_api_key}",
            "Content-Type": "application/json",
        }
        async with httpx.AsyncClient(
            base_url=self.settings.openai_base_url,
            timeout=self.settings.request_timeout,
        ) as client:
            response = await client.post(path, json=payload, headers=headers)
            response.raise_for_status()
            return response.json()

    async def generate_image(self, prompt: str) -> str:
        response_data = await self._post(
            "/images/generations",
            {
                "model": self.settings.openai_image_model,
                "prompt": prompt,
                "size": self.settings.image_size,
                "quality": "medium",
                "n": 1,
                "output_format": "png",
                "background": "opaque",
            },
        )
        image_b64 = response_data["data"][0]["b64_json"]
        return f"data:image/png;base64,{image_b64}"


class FalImageClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    async def _post(self, model_id: str, payload: dict) -> dict:
        headers = {
            "Authorization": f"Key {self.settings.fal_api_key}",
            "Content-Type": "application/json",
        }
        async with httpx.AsyncClient(
            base_url=self.settings.fal_base_url,
            timeout=self.settings.request_timeout,
        ) as client:
            response = await client.post(f"/{model_id}", json=payload, headers=headers)
            response.raise_for_status()
            return response.json()

    async def _fetch_image_as_data_uri(self, image_ref: str) -> str:
        if image_ref.startswith("data:image/"):
            return image_ref

        async with httpx.AsyncClient(timeout=self.settings.request_timeout) as client:
            response = await client.get(image_ref)
            response.raise_for_status()
            content = response.content
            content_type = response.headers.get("content-type", "").split(";")[0].strip()
            mime_type = content_type or mimetypes.guess_type(image_ref)[0] or "image/png"
        encoded = base64.b64encode(content).decode("utf-8")
        return f"data:{mime_type};base64,{encoded}"

    async def generate_image(self, prompt: str, use_fast_fallback: bool = False) -> str:
        model_id = self.settings.fal_demo_image_model if use_fast_fallback else self.settings.fal_image_model
        response_data = await self._post(
            model_id,
            {
                "prompt": prompt,
                "num_images": 1,
                "enable_safety_checker": True,
                "sync_mode": True,
                "output_format": "png",
                "image_size": "landscape_4_3",
            },
        )
        image_entry = response_data["images"][0]
        image_ref = image_entry.get("url") or image_entry.get("image")
        if not image_ref:
            raise ValueError("fal response did not contain an image reference.")
        return await self._fetch_image_as_data_uri(image_ref)


@dataclass
class MockImageProvider:
    settings: Settings

    async def generate_image(self, prompt: str, panel_number: int, style_name: str) -> str:
        seed = md5(f"{prompt}|{panel_number}|{style_name}".encode("utf-8")).hexdigest()
        primary = f"#{seed[:6]}"
        secondary = f"#{seed[6:12]}"
        accent = f"#{seed[12:18]}"
        preset = get_style_preset(style_name)
        safe_prompt = html.escape(" ".join(wrap(prompt, width=62)[:6]))
        svg = f"""
<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="720" viewBox="0 0 1280 720">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="{primary}" />
      <stop offset="100%" stop-color="{secondary}" />
    </linearGradient>
  </defs>
  <rect width="1280" height="720" fill="url(#bg)" />
  <circle cx="1040" cy="130" r="220" fill="{accent}" opacity="0.22" />
  <circle cx="180" cy="620" r="200" fill="#ffffff" opacity="0.08" />
  <rect x="72" y="72" width="1136" height="576" rx="28" fill="#0f172acc" stroke="#ffffff22" />
  <text x="110" y="148" fill="#e2e8f0" font-size="30" font-family="Segoe UI, Arial, sans-serif" font-weight="700">
    Pitch Visualizer Preview
  </text>
  <text x="110" y="192" fill="#cbd5e1" font-size="18" font-family="Segoe UI, Arial, sans-serif">
    Panel {panel_number} · {html.escape(preset['label'])}
  </text>
  <text x="110" y="260" fill="#f8fafc" font-size="28" font-family="Segoe UI, Arial, sans-serif" font-weight="600">
    {html.escape(preset['description'])}
  </text>
  <foreignObject x="110" y="320" width="1060" height="220">
    <div xmlns="http://www.w3.org/1999/xhtml" style="color:#e2e8f0;font-size:22px;line-height:1.45;font-family:'Segoe UI',Arial,sans-serif;">
      {safe_prompt}
    </div>
  </foreignObject>
  <text x="110" y="596" fill="#bfdbfe" font-size="18" font-family="Segoe UI, Arial, sans-serif">
    Palette: {html.escape(preset['palette'])}
  </text>
</svg>
""".strip()
        encoded = base64.b64encode(svg.encode("utf-8")).decode("utf-8")
        return f"data:image/svg+xml;base64,{encoded}"
