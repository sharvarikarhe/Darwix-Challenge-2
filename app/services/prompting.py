from __future__ import annotations

from textwrap import shorten

from app.config import Settings, get_style_preset
from app.models import GeneratedPanel, PanelSpec, ReviewResult, ScenePlan, StoryAnalysis, VisualBible
from app.services.llm_client import LLMClient


class VisualBibleBuilder:
    def __init__(self, settings: Settings, llm_client: LLMClient | None = None) -> None:
        self.settings = settings
        self.llm_client = llm_client

    async def build(
        self,
        analysis: StoryAnalysis,
        scenes: list[ScenePlan],
        style_name: str,
    ) -> VisualBible:
        preset = get_style_preset(style_name)
        if self.llm_client and self.settings.enable_llm_analysis:
            schema = VisualBible.model_json_schema()
            instructions = (
                "You are building a global visual bible for a multi-panel sales storyboard. "
                "Make it explicit enough to preserve character identity, color continuity, props, and framing. "
                "Return JSON only. Character memory should be visual anchors, not biographies."
            )
            user_input = (
                f"Analysis: {analysis.model_dump_json()}\n"
                f"Scenes: {[scene.model_dump() for scene in scenes]}\n"
                f"Style preset: {preset}"
            )
            try:
                payload = await self.llm_client.generate_structured_output(
                    schema_name="visual_bible",
                    schema=schema,
                    instructions=instructions,
                    user_input=user_input,
                )
                return VisualBible.model_validate(payload)
            except Exception:
                pass

        protagonist = analysis.protagonist or "mid-40s operations lead"
        secondary = analysis.secondary_characters[0] if analysis.secondary_characters else "supporting colleague"
        recurring = analysis.visual_anchors[:4] or ["silver laptop", "dashboard", "coffee mug"]
        primary_setting = analysis.primary_setting or preset["setting_hint"]
        return VisualBible(
            character_memory=[
                f"Protagonist: {protagonist}, polished business attire, confident posture, recognizable face carried across all panels",
                f"Secondary: {secondary}, quieter supporting presence when the scene calls for collaboration",
            ],
            style_lock=preset["style_lock"],
            setting_grammar=primary_setting,
            recurring_objects=recurring,
            palette=preset["palette"],
            framing_rules="no text overlays, no extreme Dutch angles, grounded commercial framing, consistent professional realism",
        )


class PanelDesigner:
    SHOT_PATTERNS = {
        3: [
            ("wide establishing shot", "eye-level", "environment-led composition"),
            ("medium interaction shot", "eye-level", "subject and props balanced in frame"),
            ("wide outcome shot", "slight low angle", "team success framed with breathing room"),
        ],
        4: [
            ("wide establishing shot", "eye-level", "setting-first composition with space for context"),
            ("medium interaction shot", "eye-level", "subject and friction visible together"),
            ("close-up emotional shot", "tight eye-level", "emotion-first crop with props in foreground"),
            ("wide outcome shot", "slight low angle", "aspirational composition showing business momentum"),
        ],
        5: [
            ("wide establishing shot", "eye-level", "setting-first composition with space for context"),
            ("medium interaction shot", "eye-level", "subject and operational challenge balanced in frame"),
            ("close-up emotional shot", "tight eye-level", "emotion-first crop with visible stress cues"),
            ("over-the-shoulder product shot", "over-the-shoulder", "interface-led composition with clear protagonist continuity"),
            ("wide outcome shot", "slight low angle", "aspirational composition showing transformed operations"),
        ],
    }

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def _infer_subject(self, scene: ScenePlan, analysis: StoryAnalysis) -> str:
        protagonist = analysis.protagonist or "the main customer stakeholder"
        if scene.beat == "outcome":
            return f"{protagonist} presenting improved results to leadership"
        if scene.beat == "intervention":
            return f"{protagonist} using the solution with calm control"
        if scene.beat == "conflict":
            return f"{protagonist} under pressure from fragmented operations"
        return f"{protagonist} in their everyday business environment"

    def _infer_action(self, scene: ScenePlan) -> str:
        source = shorten(scene.source_text, width=120, placeholder="...")
        if scene.beat == "conflict":
            return f"frustrated, physically managing friction and delay inspired by: {source}"
        if scene.beat == "intervention":
            return f"discovering clarity, actively using a unified workflow inspired by: {source}"
        if scene.beat == "outcome":
            return f"sharing confident business progress inspired by: {source}"
        return f"establishing the world and stakes inspired by: {source}"

    def _lighting_for(self, beat: str) -> str:
        return {
            "context": "soft natural morning light that introduces the environment",
            "conflict": "cool fluorescent office lighting with gentle contrast that emphasizes tension",
            "intervention": "focused neutral light with crisp highlights on the product moment",
            "outcome": "bright warm daylight that signals confidence and forward movement",
        }[beat]

    def _mood_for(self, beat: str) -> str:
        return {
            "context": "grounded and observant",
            "conflict": "overwhelmed but determined",
            "intervention": "hopeful and increasingly in control",
            "outcome": "relieved, confident, and future-facing",
        }[beat]

    def design(
        self,
        scenes: list[ScenePlan],
        analysis: StoryAnalysis,
        visual_bible: VisualBible,
    ) -> list[PanelSpec]:
        shot_pattern = self.SHOT_PATTERNS.get(len(scenes), self.SHOT_PATTERNS[4])
        panel_specs: list[PanelSpec] = []
        for idx, scene in enumerate(scenes, start=1):
            shot_type, camera_angle, composition = shot_pattern[min(idx - 1, len(shot_pattern) - 1)]
            key_objects = list(dict.fromkeys((analysis.visual_anchors + visual_bible.recurring_objects)))[:6]
            panel_specs.append(
                PanelSpec(
                    panel_number=idx,
                    beat=scene.beat,
                    caption=scene.source_text,
                    shot_type=shot_type,
                    camera_angle=camera_angle,
                    composition=composition,
                    subject=self._infer_subject(scene, analysis),
                    action=self._infer_action(scene),
                    setting=scene.setting or visual_bible.setting_grammar,
                    lighting=self._lighting_for(scene.beat),
                    mood=self._mood_for(scene.beat),
                    palette_notes=visual_bible.palette,
                    key_objects=key_objects,
                    continuity_notes=(
                        f"Preserve protagonist identity, visual bible props, shared palette, and the setting grammar from prior panels. "
                        f"{scene.transition_reason}"
                    ),
                    negative_constraints=[
                        "no visible text overlays",
                        "no extra characters stealing focus",
                        "no surreal distortions",
                        "no inconsistent wardrobe drift",
                    ],
                )
            )
        return panel_specs


class PromptEngineer:
    def __init__(self, settings: Settings, llm_client: LLMClient | None = None) -> None:
        self.settings = settings
        self.llm_client = llm_client

    async def supercharge(
        self,
        panel: PanelSpec,
        visual_bible: VisualBible,
        style_name: str,
    ) -> str:
        if self.llm_client and self.settings.enable_prompt_supercharge:
            instructions = (
                "You are a film director of photography writing a single text-to-image prompt. "
                "Write one vivid paragraph under 170 words. Include focal subject appearance anchors from the visual bible, "
                "visible action, setting, shot type, camera angle, composition, lighting, mood, palette, named props, "
                "negative constraints, and append the style lock verbatim at the end. Do not use bullets or quotes."
            )
            user_input = (
                f"Panel spec: {panel.model_dump_json()}\n"
                f"Visual bible: {visual_bible.model_dump_json()}\n"
                f"Style preset: {style_name}"
            )
            try:
                return await self.llm_client.generate_text(
                    instructions=instructions,
                    user_input=user_input,
                )
            except Exception:
                pass

        objects = ", ".join(panel.key_objects[:5]) if panel.key_objects else "business props"
        negative_constraints = ", ".join(panel.negative_constraints)
        characters = "; ".join(visual_bible.character_memory)
        return (
            f"{panel.shot_type}, {panel.camera_angle}, {panel.composition}; {panel.subject}, {panel.action}; "
            f"setting: {panel.setting}; lighting: {panel.lighting}; mood: {panel.mood}; palette: {panel.palette_notes}; "
            f"props: {objects}; continuity anchors: {characters}; {visual_bible.framing_rules}; "
            f"avoid: {negative_constraints}; {visual_bible.style_lock}."
        )


class PanelReviewer:
    def __init__(self, settings: Settings, llm_client: LLMClient | None = None) -> None:
        self.settings = settings
        self.llm_client = llm_client

    async def review(
        self,
        panel: PanelSpec,
        prompt: str,
        image_url: str,
        visual_bible: VisualBible,
        previous_panels: list[GeneratedPanel],
    ) -> ReviewResult:
        if self.llm_client and self.settings.enable_review_loop:
            schema = ReviewResult.model_json_schema()
            prior_context = [
                {
                    "type": "input_text",
                    "text": (
                        f"Previous approved panel {previous.panel_number}: beat={previous.beat}, "
                        f"caption={previous.caption}, review_notes={previous.review_notes}"
                    ),
                }
                for previous in previous_panels[-2:]
            ]
            prior_images = [
                {"type": "input_image", "image_url": previous.image_url, "detail": "low"}
                for previous in previous_panels[-2:]
            ]
            instructions = (
                "You are a strict storyboard QA reviewer. Review the generated panel against the panel spec, "
                "the shared visual bible, and nearby approved panels. Score it from 0 to 1. "
                "Fail any panel that breaks character continuity, setting continuity, shot type, prompt intent, "
                "or duplicates a previous panel too closely. When failing, provide a revised_prompt that fixes the issues."
            )
            input_items = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": (
                                f"Panel spec: {panel.model_dump_json()}\n"
                                f"Prompt used: {prompt}\n"
                                f"Visual bible: {visual_bible.model_dump_json()}\n"
                                "Checklist: caption match, protagonist consistency, setting continuity, shot type, style coherence, duplication."
                            ),
                        },
                        *prior_context,
                        *prior_images,
                        {"type": "input_image", "image_url": image_url, "detail": "low"},
                    ],
                }
            ]
            try:
                payload = await self.llm_client.review_image_structured_output(
                    schema_name="panel_review",
                    schema=schema,
                    instructions=instructions,
                    input_items=input_items,
                )
                result = ReviewResult.model_validate(payload)
                result.passed = result.passed and result.score >= self.settings.review_pass_threshold
                return result
            except Exception:
                pass
        return self.fallback_review(panel=panel, prompt=prompt, previous_panels=previous_panels)

    def fallback_review(
        self,
        *,
        panel: PanelSpec,
        prompt: str,
        previous_panels: list[GeneratedPanel],
    ) -> ReviewResult:
        issues: list[str] = []
        score = 1.0
        if panel.shot_type.split()[0] not in prompt.lower():
            issues.append("Prompt lost the intended shot framing cue.")
            score -= 0.18
        if len(prompt) < 120:
            issues.append("Prompt is too terse to reliably preserve continuity.")
            score -= 0.12
        if previous_panels and prompt[:80] == previous_panels[-1].engineered_prompt[:80]:
            issues.append("Prompt is too similar to the previous panel and risks visual duplication.")
            score -= 0.2

        revised_prompt = None
        if score < self.settings.review_pass_threshold:
            revised_prompt = (
                f"{prompt} Clarify the exact {panel.shot_type}, keep the same protagonist identity, "
                f"make the beat '{panel.beat}' unmistakable, and differentiate composition from adjacent panels."
            )

        return ReviewResult(
            passed=score >= self.settings.review_pass_threshold and not issues,
            issues=issues or ["Review unavailable; heuristic fallback used."],
            score=max(score, 0.0),
            revised_prompt=revised_prompt,
        )
