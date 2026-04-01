from __future__ import annotations

import asyncio
import json
from collections import Counter

import httpx

from app.main import app, pipeline, settings


SAMPLE_TEXT = (
    "Acme Health was spending hours every week pulling patient operations data from multiple dashboards, "
    "and leadership still lacked a clear picture of delays. Sarah, the operations director, was frustrated "
    "that her team could only spot staffing issues after the damage was already done. After adopting Darwix, "
    "the team unified those signals into one live view and started acting on bottlenecks the same day. "
    "Within a month, Sarah was presenting steadier staffing outcomes and faster decisions to the executive team with confidence."
)


async def main() -> None:
    print("Pitch Visualizer smoke test")
    print(f"Provider: {settings.resolved_image_provider}")
    print(f"LLM enabled: {bool(settings.openai_api_key)}")

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        index_response = await client.get("/")
        print(f"GET / -> {index_response.status_code}, contains UI form: {'Generate Storyboard' in index_response.text}")

        create_response = await client.post(
            "/api/storyboards",
            json={"text": SAMPLE_TEXT, "style_name": "cinematic"},
            timeout=300.0,
        )
        create_response.raise_for_status()
        storyboard_id = create_response.json()["storyboard_id"]
        print(f"POST /api/storyboards -> 200, storyboard_id={storyboard_id}")

        event_counter: Counter[str] = Counter()
        panels: list[dict] = []
        analysis_payload = None

        async with client.stream(
            "GET",
            f"/api/storyboards/{storyboard_id}/stream",
            timeout=600.0,
        ) as stream_response:
            current_event = None
            async for line in stream_response.aiter_lines():
                if not line:
                    continue
                if line.startswith("event: "):
                    current_event = line.removeprefix("event: ").strip()
                    event_counter[current_event] += 1
                elif line.startswith("data: "):
                    payload = json.loads(line.removeprefix("data: ").strip())
                    if current_event == "analysis":
                        analysis_payload = payload
                    elif current_event == "panel":
                        panels.append(payload)
                    elif current_event == "failure":
                        raise RuntimeError(payload["message"])

        print(f"SSE events: {dict(event_counter)}")
        print(f"Panels generated: {len(panels)}")

        if analysis_payload:
            print(f"Scenes planned: {len(analysis_payload['scenes'])}")
            print(f"Arc setup: {analysis_payload['analysis']['arc']['setup']}")
            print(f"Visual bible objects: {analysis_payload['visual_bible']['recurring_objects']}")

        if panels:
            first_panel = panels[0]
            print(f"First panel beat: {first_panel['beat']}")
            print(f"First panel caption: {first_panel['caption']}")
            print(f"First panel prompt preview: {first_panel['engineered_prompt'][:160]}")
            print(f"First panel image url prefix: {first_panel['image_url'][:32]}")
            print(f"First panel provider: {first_panel['provider']}")

            regen_response = await client.post(
                f"/api/storyboards/{storyboard_id}/panels/{first_panel['panel_number']}/regenerate",
                timeout=300.0,
            )
            regen_response.raise_for_status()
            regen_panel = regen_response.json()
            print(f"POST regenerate -> 200 for panel {regen_panel['panel_number']}")
            print(f"Regenerated prompt preview: {regen_panel['engineered_prompt'][:160]}")

        restyle_response = await client.post(
            f"/api/storyboards/{storyboard_id}/restyle",
            json={"style_name": "watercolor"},
            timeout=300.0,
        )
        restyle_response.raise_for_status()
        restyled_storyboard_id = restyle_response.json()["storyboard_id"]
        print(f"POST restyle -> 200, storyboard_id={restyled_storyboard_id}")

    embedding_model_status = pipeline.scene_planner.settings.enable_semantic_grouping
    print(f"Semantic grouping flag enabled: {embedding_model_status}")


if __name__ == "__main__":
    asyncio.run(main())
