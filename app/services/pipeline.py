from __future__ import annotations

import asyncio
import json
from typing import AsyncIterator

from app.config import Settings
from app.models import GeneratedPanel, GenerationRequest, PanelSpec, StoryboardSession
from app.services.analysis import NarrativeAnalyzer, ScenePlanner
from app.services.llm_client import LLMClient
from app.services.prompting import PanelDesigner, PanelReviewer, PromptEngineer, VisualBibleBuilder
from app.services.providers import FalImageClient, MockImageProvider, OpenAIClient


def sse_event(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


class StoryboardStore:
    def __init__(self) -> None:
        self._sessions: dict[str, StoryboardSession] = {}

    def save(self, session: StoryboardSession) -> StoryboardSession:
        self._sessions[session.storyboard_id] = session
        return session

    def get(self, storyboard_id: str) -> StoryboardSession | None:
        return self._sessions.get(storyboard_id)


class StoryboardPipeline:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.llm_client = LLMClient(settings) if settings.resolved_llm_provider != "none" else None
        self.openai_client = OpenAIClient(settings) if settings.openai_api_key else None
        self.fal_client = FalImageClient(settings) if settings.fal_api_key else None
        self.analyzer = NarrativeAnalyzer(settings, self.llm_client)
        self.scene_planner = ScenePlanner(settings)
        self.visual_bible_builder = VisualBibleBuilder(settings, self.llm_client)
        self.panel_designer = PanelDesigner(settings)
        self.prompt_engineer = PromptEngineer(settings, self.llm_client)
        self.panel_reviewer = PanelReviewer(settings, self.llm_client)
        self.mock_image_provider = MockImageProvider(settings)
        self.store = StoryboardStore()

    async def prepare_storyboard(self, request: GenerationRequest) -> StoryboardSession:
        analysis = await self.analyzer.analyze(request.text)
        scenes = self.scene_planner.plan(request.text, analysis)
        visual_bible = await self.visual_bible_builder.build(analysis, scenes, request.style_name)
        panel_specs = self.panel_designer.design(scenes, analysis, visual_bible)

        prompts = await asyncio.gather(
            *[self.prompt_engineer.supercharge(panel, visual_bible, request.style_name) for panel in panel_specs]
        )
        for panel, prompt in zip(panel_specs, prompts, strict=False):
            panel.prompt = prompt

        session = StoryboardSession(
            original_text=request.text,
            style_name=request.style_name,
            analysis=analysis,
            scenes=scenes,
            visual_bible=visual_bible,
            panel_specs=panel_specs,
        )
        return self.store.save(session)

    async def _generate_image(self, prompt: str, panel: PanelSpec, style_name: str) -> tuple[str, str]:
        provider = self.settings.resolved_image_provider
        if provider == "fal" and self.fal_client:
            try:
                return await self.fal_client.generate_image(prompt), "fal"
            except Exception:
                try:
                    return await self.fal_client.generate_image(prompt, use_fast_fallback=True), "fal-fast"
                except Exception:
                    pass
        if provider == "openai" and self.openai_client:
            try:
                return await self.openai_client.generate_image(prompt), "openai"
            except Exception:
                pass
        return await self.mock_image_provider.generate_image(prompt, panel.panel_number, style_name), "placeholder"

    async def _review_and_repair(
        self,
        session: StoryboardSession,
        panel: PanelSpec,
        prompt: str,
        image_url: str,
        provider: str,
    ) -> GeneratedPanel:
        prior_panels = [session.panels[key] for key in sorted(session.panels)]
        try:
            review = await self.panel_reviewer.review(
                panel=panel,
                prompt=prompt,
                image_url=image_url,
                visual_bible=session.visual_bible,
                previous_panels=prior_panels,
            )
        except Exception:
            review = self.panel_reviewer.fallback_review(panel=panel, prompt=prompt, previous_panels=prior_panels)

        repaired = False
        attempts = 1
        current_prompt = prompt
        current_image_url = image_url
        current_provider = provider
        current_review = review

        while not current_review.passed and current_review.revised_prompt and attempts < self.settings.max_review_attempts:
            repaired = True
            attempts += 1
            current_prompt = current_review.revised_prompt
            current_image_url, current_provider = await self._generate_image(current_prompt, panel, session.style_name)
            try:
                current_review = await self.panel_reviewer.review(
                    panel=panel,
                    prompt=current_prompt,
                    image_url=current_image_url,
                    visual_bible=session.visual_bible,
                    previous_panels=[session.panels[key] for key in sorted(session.panels)],
                )
            except Exception:
                current_review = self.panel_reviewer.fallback_review(
                    panel=panel,
                    prompt=current_prompt,
                    previous_panels=[session.panels[key] for key in sorted(session.panels)],
                )

        generated = GeneratedPanel(
            panel_number=panel.panel_number,
            beat=panel.beat,
            caption=panel.caption,
            engineered_prompt=current_prompt,
            image_url=current_image_url,
            review_passed=current_review.passed,
            review_notes=current_review.issues,
            review_score=current_review.score,
            repaired=repaired,
            review_attempts=attempts,
            style_name=session.style_name,
            provider=current_provider,
        )
        session.panels[panel.panel_number] = generated
        return generated

    async def _generate_single_panel(
        self,
        session: StoryboardSession,
        panel: PanelSpec,
        regeneration_note: str | None = None,
    ) -> GeneratedPanel:
        prompt = panel.prompt or panel.caption
        if regeneration_note:
            prompt = f"{prompt} {regeneration_note}"
        image_url, provider = await self._generate_image(prompt, panel, session.style_name)
        return await self._review_and_repair(session, panel, prompt, image_url, provider)

    async def _seed_panel_generation(self, session: StoryboardSession, panel: PanelSpec) -> tuple[PanelSpec, str, str, str]:
        prompt = panel.prompt or panel.caption
        image_url, provider = await self._generate_image(prompt, panel, session.style_name)
        return panel, prompt, image_url, provider

    async def stream_storyboard(self, storyboard_id: str) -> AsyncIterator[str]:
        session = self.store.get(storyboard_id)
        if not session:
            yield sse_event("failure", {"message": "Storyboard session was not found."})
            return

        yield sse_event(
            "analysis",
            {
                "storyboard_id": session.storyboard_id,
                "analysis": session.analysis.model_dump(mode="json"),
                "visual_bible": session.visual_bible.model_dump(mode="json"),
                "scenes": [scene.model_dump(mode="json") for scene in session.scenes],
                "panel_specs": [panel.model_dump(mode="json") for panel in session.panel_specs],
            },
        )

        if session.status == "completed":
            for panel_number in sorted(session.panels):
                yield sse_event("panel", session.panels[panel_number].model_dump(mode="json"))
            yield sse_event("complete", {"storyboard_id": session.storyboard_id})
            return

        session.status = "generating"
        semaphore = asyncio.Semaphore(self.settings.concurrent_image_jobs)

        async def guarded_seed(panel_spec: PanelSpec) -> tuple[PanelSpec, str, str, str]:
            async with semaphore:
                return await self._seed_panel_generation(session, panel_spec)

        try:
            seeded_panels = await asyncio.gather(
                *[guarded_seed(panel_spec) for panel_spec in session.panel_specs]
            )
            for completed, (panel_spec, prompt, image_url, provider) in enumerate(seeded_panels, start=1):
                panel = await self._review_and_repair(session, panel_spec, prompt, image_url, provider)
                yield sse_event(
                    "progress",
                    {
                        "completed": completed,
                        "total": len(session.panel_specs),
                        "latest_panel": panel.panel_number,
                    },
                )
                yield sse_event("panel", panel.model_dump(mode="json"))
            session.status = "completed"
            yield sse_event("complete", {"storyboard_id": session.storyboard_id})
        except Exception as exc:
            session.status = "failed"
            session.error = str(exc)
            yield sse_event("failure", {"message": session.error})

    async def regenerate_panel(
        self,
        storyboard_id: str,
        panel_number: int,
    ) -> GeneratedPanel:
        session = self.store.get(storyboard_id)
        if not session:
            raise KeyError("Storyboard not found.")
        panel = next((item for item in session.panel_specs if item.panel_number == panel_number), None)
        if not panel:
            raise KeyError("Panel not found.")
        return await self._generate_single_panel(
            session,
            panel,
            regeneration_note="Refine the panel with stronger beat clarity, preserved character continuity, and more distinct composition.",
        )

    async def restyle_storyboard(self, storyboard_id: str, style_name: str) -> StoryboardSession:
        session = self.store.get(storyboard_id)
        if not session:
            raise KeyError("Storyboard not found.")
        return await self.prepare_storyboard(GenerationRequest(text=session.original_text, style_name=style_name))
