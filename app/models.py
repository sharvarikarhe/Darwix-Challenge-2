from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field

BeatType = Literal["context", "conflict", "intervention", "outcome"]


class NarrativeArc(BaseModel):
    setup: str
    problem: str
    solution: str
    outcome: str


class StoryAnalysis(BaseModel):
    arc: NarrativeArc
    named_entities: list[str] = Field(default_factory=list)
    organizations: list[str] = Field(default_factory=list)
    people: list[str] = Field(default_factory=list)
    products: list[str] = Field(default_factory=list)
    locations: list[str] = Field(default_factory=list)
    emotional_progression: list[str] = Field(default_factory=list)
    business_meaning: str
    sales_proof: str = ""
    visual_anchors: list[str] = Field(default_factory=list)
    protagonist: str | None = None
    secondary_characters: list[str] = Field(default_factory=list)
    primary_setting: str | None = None
    core_claim: str | None = None
    key_moments: list[str] = Field(default_factory=list)


class ScenePlan(BaseModel):
    index: int
    summary: str
    source_text: str
    source_sentence_indices: list[int] = Field(default_factory=list)
    beat: BeatType
    action_focus: str
    setting: str
    character_state: str
    business_state: str
    semantic_cohesion: float = 0.0
    merge_rationale: str
    transition_reason: str


class VisualBible(BaseModel):
    character_memory: list[str] = Field(default_factory=list)
    style_lock: str
    setting_grammar: str
    recurring_objects: list[str] = Field(default_factory=list)
    palette: str
    framing_rules: str


class PanelSpec(BaseModel):
    panel_number: int
    beat: BeatType
    caption: str
    shot_type: str
    camera_angle: str
    composition: str
    subject: str
    action: str
    setting: str
    lighting: str
    mood: str
    palette_notes: str
    key_objects: list[str] = Field(default_factory=list)
    continuity_notes: str
    negative_constraints: list[str] = Field(default_factory=list)
    prompt: str | None = None


class ReviewResult(BaseModel):
    passed: bool = True
    issues: list[str] = Field(default_factory=list)
    score: float = 1.0
    revised_prompt: str | None = None


class GeneratedPanel(BaseModel):
    panel_number: int
    beat: BeatType
    caption: str
    engineered_prompt: str
    image_url: str
    review_passed: bool = True
    review_notes: list[str] = Field(default_factory=list)
    review_score: float = 1.0
    repaired: bool = False
    review_attempts: int = 1
    style_name: str
    provider: str


class GenerationRequest(BaseModel):
    text: str = Field(min_length=20)
    style_name: str = "cinematic"


class RestyleRequest(BaseModel):
    style_name: str = "cinematic"


class StoryboardSession(BaseModel):
    storyboard_id: str = Field(default_factory=lambda: uuid4().hex)
    original_text: str
    style_name: str
    analysis: StoryAnalysis
    scenes: list[ScenePlan]
    visual_bible: VisualBible
    panel_specs: list[PanelSpec]
    panels: dict[int, GeneratedPanel] = Field(default_factory=dict)
    status: Literal["created", "generating", "completed", "failed"] = "created"
    error: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
