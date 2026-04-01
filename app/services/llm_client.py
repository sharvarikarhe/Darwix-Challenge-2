from __future__ import annotations

import json
import re
from typing import Any

import httpx

from app.config import Settings


def _extract_json_blob(text: str) -> dict[str, Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"(\{.*\}|\[.*\])", text, re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(1))


def _normalize_openai_json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    if isinstance(schema, dict):
        normalized = {key: _normalize_openai_json_schema(value) for key, value in schema.items()}
        if normalized.get("type") == "object":
            normalized.setdefault("additionalProperties", False)
            properties = normalized.get("properties")
            if isinstance(properties, dict):
                normalized["required"] = list(properties.keys())
        return normalized
    if isinstance(schema, list):
        return [_normalize_openai_json_schema(item) for item in schema]
    return schema


class LLMClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    async def _openai_post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {self.settings.openai_api_key}",
            "Content-Type": "application/json",
        }
        async with httpx.AsyncClient(
            base_url=self.settings.openai_base_url,
            timeout=self.settings.request_timeout,
        ) as client:
            response = await client.post(path, headers=headers, json=payload)
            response.raise_for_status()
            return response.json()

    async def _anthropic_post(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {
            "x-api-key": self.settings.anthropic_api_key or "",
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        async with httpx.AsyncClient(
            base_url=self.settings.anthropic_base_url,
            timeout=self.settings.request_timeout,
        ) as client:
            response = await client.post("/messages", headers=headers, json=payload)
            response.raise_for_status()
            return response.json()

    def _extract_openai_text(self, response_data: dict[str, Any]) -> str:
        if isinstance(response_data.get("output_text"), str) and response_data["output_text"].strip():
            return response_data["output_text"].strip()

        chunks: list[str] = []
        for item in response_data.get("output", []):
            if not isinstance(item, dict):
                continue
            for content in item.get("content", []):
                if isinstance(content, dict) and isinstance(content.get("text"), str):
                    chunks.append(content["text"])
        if not chunks:
            raise ValueError("OpenAI response did not include text output.")
        return "\n".join(chunks).strip()

    def _extract_anthropic_text(self, response_data: dict[str, Any]) -> str:
        blocks = response_data.get("content", [])
        chunks = [block.get("text", "") for block in blocks if isinstance(block, dict) and block.get("type") == "text"]
        text = "\n".join(chunk for chunk in chunks if chunk).strip()
        if not text:
            raise ValueError("Anthropic response did not include text output.")
        return text

    async def generate_text(
        self,
        *,
        instructions: str,
        user_input: str | None = None,
        input_items: list[dict[str, Any]] | None = None,
        model: str | None = None,
    ) -> str:
        provider = self.settings.resolved_llm_provider
        if provider == "openai":
            payload: dict[str, Any] = {
                "model": model or self.settings.llm_model,
                "instructions": instructions,
                "input": input_items
                or [{"role": "user", "content": [{"type": "input_text", "text": user_input or ""}]}],
            }
            response_data = await self._openai_post("/responses", payload)
            return self._extract_openai_text(response_data)

        if provider == "anthropic":
            if input_items is not None:
                raise ValueError("Anthropic text generation in this app currently supports text-only inputs.")
            payload = {
                "model": model or self.settings.llm_model,
                "max_tokens": 2048,
                "system": instructions,
                "messages": [{"role": "user", "content": user_input or ""}],
            }
            response_data = await self._anthropic_post(payload)
            return self._extract_anthropic_text(response_data)

        raise ValueError("No LLM provider is configured.")

    async def generate_structured_output(
        self,
        *,
        schema_name: str,
        schema: dict[str, Any],
        instructions: str,
        user_input: str | None = None,
        input_items: list[dict[str, Any]] | None = None,
        model: str | None = None,
        retry_with_strict_json: bool = True,
    ) -> dict[str, Any]:
        provider = self.settings.resolved_llm_provider
        strict_instructions = (
            f"{instructions}\n\nReturn only raw JSON matching the requested schema. "
            "Do not use markdown, commentary, or explanation."
        )

        if provider == "openai":
            strict_schema = _normalize_openai_json_schema(schema)
            payload: dict[str, Any] = {
                "model": model or self.settings.llm_model,
                "instructions": instructions,
                "text": {
                    "format": {
                        "type": "json_schema",
                        "name": schema_name,
                        "schema": strict_schema,
                        "strict": True,
                    }
                },
                "input": input_items
                or [{"role": "user", "content": [{"type": "input_text", "text": user_input or ""}]}],
            }
            try:
                response_data = await self._openai_post("/responses", payload)
                return _extract_json_blob(self._extract_openai_text(response_data))
            except Exception:
                if not retry_with_strict_json:
                    raise
                payload["instructions"] = strict_instructions
                response_data = await self._openai_post("/responses", payload)
                return _extract_json_blob(self._extract_openai_text(response_data))

        if provider == "anthropic":
            if input_items is not None:
                raise ValueError("Anthropic structured output in this app currently supports text-only inputs.")
            payload = {
                "model": model or self.settings.llm_model,
                "max_tokens": 2048,
                "system": strict_instructions,
                "messages": [{"role": "user", "content": user_input or ""}],
            }
            try:
                response_data = await self._anthropic_post(payload)
                return _extract_json_blob(self._extract_anthropic_text(response_data))
            except Exception:
                if not retry_with_strict_json:
                    raise
                payload["system"] = f"{strict_instructions}\nYou must respond with one JSON object and nothing else."
                response_data = await self._anthropic_post(payload)
                return _extract_json_blob(self._extract_anthropic_text(response_data))

        raise ValueError("No LLM provider is configured.")

    async def review_image_structured_output(
        self,
        *,
        schema_name: str,
        schema: dict[str, Any],
        instructions: str,
        input_items: list[dict[str, Any]],
    ) -> dict[str, Any]:
        if not self.settings.openai_api_key:
            raise ValueError("OpenAI API key is required for vision review.")

        payload: dict[str, Any] = {
            "model": self.settings.llm_review_model,
            "instructions": (
                f"{instructions}\n\nReturn only raw JSON matching the requested schema. "
                "Do not add commentary."
            ),
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": schema_name,
                    "schema": _normalize_openai_json_schema(schema),
                    "strict": True,
                }
            },
            "input": input_items,
        }
        response_data = await self._openai_post("/responses", payload)
        return _extract_json_blob(self._extract_openai_text(response_data))
