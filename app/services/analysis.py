from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from statistics import mean
from textwrap import shorten

from app.config import Settings
from app.models import NarrativeArc, ScenePlan, StoryAnalysis
from app.services.llm_client import LLMClient

try:
    import spacy
except ImportError:  # pragma: no cover - optional dependency
    spacy = None

try:
    from sentence_transformers import SentenceTransformer
except ImportError:  # pragma: no cover - optional dependency
    SentenceTransformer = None

_NLP = None
_EMBEDDING_MODEL = None

FALLBACK_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "had",
    "has",
    "have",
    "in",
    "into",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "there",
    "they",
    "to",
    "was",
    "were",
    "with",
}

BEAT_ORDER = ["context", "conflict", "intervention", "outcome"]
BEAT_POSITION_PRIORS = {
    "context": 0.08,
    "conflict": 0.35,
    "intervention": 0.66,
    "outcome": 0.92,
}
DEFAULT_EMOTIONAL_PROGRESSION = ["concerned", "strained", "hopeful", "confident"]


@dataclass
class SentenceDescriptor:
    index: int
    text: str
    content_terms: set[str] = field(default_factory=set)
    entities: set[str] = field(default_factory=set)
    root_verb: str | None = None
    subject: str | None = None
    object_hint: str | None = None
    setting_candidates: list[str] = field(default_factory=list)

    @property
    def action_focus(self) -> str:
        if self.root_verb and self.object_hint:
            return f"{self.root_verb} {self.object_hint}".strip()
        if self.root_verb:
            return self.root_verb
        return "operational work"


@dataclass
class SceneCandidate:
    sentences: list[SentenceDescriptor]
    semantic_cohesion: float
    merge_rationale: str

    @property
    def text(self) -> str:
        return " ".join(sentence.text for sentence in self.sentences).strip()


def _safe_mean(values: list[float], default: float = 0.0) -> float:
    return mean(values) if values else default


def _token_overlap(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)


def _cosine_similarity(vec_a: Counter[str], vec_b: Counter[str]) -> float:
    shared = set(vec_a) & set(vec_b)
    numerator = sum(vec_a[token] * vec_b[token] for token in shared)
    norm_a = math.sqrt(sum(value * value for value in vec_a.values()))
    norm_b = math.sqrt(sum(value * value for value in vec_b.values()))
    if not norm_a or not norm_b:
        return 0.0
    return numerator / (norm_a * norm_b)


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _clean_words(text: str) -> list[str]:
    return [
        token
        for token in re.findall(r"[A-Za-z][A-Za-z\-']+", text.lower())
        if token not in FALLBACK_STOPWORDS
    ]


def _fallback_similarity(left: str, right: str) -> float:
    return _cosine_similarity(Counter(_clean_words(left)), Counter(_clean_words(right)))


def _top_keywords(text: str, limit: int = 8) -> list[str]:
    return [word for word, _ in Counter(_clean_words(text)).most_common(limit)]


def _vector_cosine(vec_a, vec_b) -> float:
    try:
        return float(sum(float(a) * float(b) for a, b in zip(vec_a, vec_b, strict=False)))
    except Exception:
        return 0.0


def _get_nlp():
    global _NLP
    if _NLP is not None:
        return _NLP
    if spacy is None:
        return None
    try:
        _NLP = spacy.load("en_core_web_sm")
        return _NLP
    except Exception:  # pragma: no cover - optional dependency
        pass
    try:
        _NLP = spacy.blank("en")
        _NLP.add_pipe("sentencizer")
    except Exception:
        _NLP = None
    return _NLP


def _get_embedding_model():
    global _EMBEDDING_MODEL
    if _EMBEDDING_MODEL is not None:
        return _EMBEDDING_MODEL
    if SentenceTransformer is None:
        return None
    try:
        _EMBEDDING_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    except Exception:  # pragma: no cover - optional dependency
        _EMBEDDING_MODEL = False
    return None if _EMBEDDING_MODEL is False else _EMBEDDING_MODEL


def sentence_split(text: str) -> list[str]:
    normalized = _normalize_text(text)
    nlp = _get_nlp()
    if nlp is not None:
        doc = nlp(normalized)
        sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
        if sentences:
            return sentences
    return [chunk.strip() for chunk in re.split(r"(?<=[.!?])\s+|\n+", normalized) if chunk.strip()]


def _sentence_doc(text: str):
    nlp = _get_nlp()
    return nlp(text) if nlp is not None else None


def _extract_setting_candidates(doc) -> list[str]:
    if doc is None:
        return []

    candidates: list[str] = []
    for ent in getattr(doc, "ents", []):
        if ent.label_ in {"GPE", "LOC", "FAC"}:
            candidates.append(ent.text.strip())

    for token in doc:
        if token.dep_ == "prep" and token.lower_ in {"in", "at", "inside", "within", "across", "through", "on"}:
            subtree_text = " ".join(child.text for child in token.subtree).strip()
            if len(subtree_text.split()) <= 8:
                candidates.append(subtree_text)

    try:
        noun_chunks = list(doc.noun_chunks)
    except Exception:
        noun_chunks = []

    for chunk in noun_chunks:
        lowered = chunk.text.lower()
        if any(
            marker in lowered
            for marker in {"office", "desk", "floor", "meeting room", "dashboard", "workspace", "clinic", "warehouse"}
        ):
            candidates.append(chunk.text.strip())

    return list(dict.fromkeys(candidate for candidate in candidates if candidate))


def _content_terms_from_doc(doc) -> set[str]:
    if doc is None:
        return set(_clean_words(""))
    terms = {
        token.lemma_.lower()
        for token in doc
        if token.is_alpha and not token.is_stop and token.pos_ in {"NOUN", "PROPN", "VERB", "ADJ"}
    }
    return {term for term in terms if term}


def _extract_descriptor(index: int, text: str) -> SentenceDescriptor:
    doc = _sentence_doc(text)
    if doc is None:
        terms = set(_clean_words(text))
        return SentenceDescriptor(index=index, text=text, content_terms=terms)

    root = next((token for token in doc if token.dep_ == "ROOT"), None)
    subject = next((token.text for token in doc if token.dep_ in {"nsubj", "nsubjpass"}), None)
    object_hint = next(
        (
            " ".join(child.text for child in token.subtree).strip()
            for token in doc
            if token.dep_ in {"dobj", "pobj", "attr", "oprd"}
        ),
        None,
    )
    entities = {ent.text.strip() for ent in getattr(doc, "ents", []) if ent.text.strip()}
    return SentenceDescriptor(
        index=index,
        text=text,
        content_terms=_content_terms_from_doc(doc),
        entities=entities,
        root_verb=root.lemma_.lower() if root is not None and root.pos_ in {"VERB", "AUX"} else None,
        subject=subject,
        object_hint=object_hint,
        setting_candidates=_extract_setting_candidates(doc),
    )


def _choose_protagonist(people: list[str], organizations: list[str]) -> str:
    if people:
        return people[0]
    if organizations:
        return organizations[0]
    return "customer stakeholder"


def _dominant_terms(text: str, limit: int = 6) -> list[str]:
    doc = _sentence_doc(text)
    if doc is not None:
        terms = [
            token.lemma_.lower()
            for token in doc
            if token.is_alpha and not token.is_stop and token.pos_ in {"NOUN", "PROPN"}
        ]
        ranked = Counter(term for term in terms if term).most_common(limit)
        if ranked:
            return [term for term, _ in ranked]
    return _top_keywords(text, limit=limit)


def _extract_entities(text: str) -> dict[str, list[str]]:
    doc = _sentence_doc(text)
    entities = {"people": [], "organizations": [], "products": [], "locations": []}
    if doc is not None and getattr(doc, "ents", None):
        for ent in doc.ents:
            value = ent.text.strip()
            if ent.label_ == "PERSON" and value not in entities["people"]:
                entities["people"].append(value)
            elif ent.label_ == "ORG" and value not in entities["organizations"]:
                entities["organizations"].append(value)
            elif ent.label_ == "PRODUCT" and value not in entities["products"]:
                entities["products"].append(value)
            elif ent.label_ in {"GPE", "LOC", "FAC"} and value not in entities["locations"]:
                entities["locations"].append(value)

    title_case = re.findall(r"\b[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*\b", text)
    for token in title_case:
        if (
            token not in entities["people"]
            and token not in entities["organizations"]
            and token not in entities["products"]
            and token not in entities["locations"]
        ):
            entities["organizations"].append(token)
    return entities


def _representative_setting(descriptors: list[SentenceDescriptor], fallback: str | None) -> str:
    settings = [candidate for descriptor in descriptors for candidate in descriptor.setting_candidates]
    if settings:
        return Counter(settings).most_common(1)[0][0]
    return fallback or "professional workplace"


def _representative_action(descriptors: list[SentenceDescriptor]) -> str:
    actions = [descriptor.action_focus for descriptor in descriptors if descriptor.action_focus]
    if actions:
        return Counter(actions).most_common(1)[0][0]
    return "operational work"


def _build_arc_similarity_lookup(texts: list[str], analysis: StoryAnalysis) -> dict[str, list[float]]:
    arc_texts = {
        "context": analysis.arc.setup,
        "conflict": analysis.arc.problem,
        "intervention": analysis.arc.solution,
        "outcome": analysis.arc.outcome,
    }
    model = _get_embedding_model()
    if model is not None:
        try:
            embeddings = model.encode(texts, normalize_embeddings=True)
            arc_embeddings = model.encode(list(arc_texts.values()), normalize_embeddings=True)
            return {
                beat: [_vector_cosine(group_embedding, arc_embeddings[idx]) for group_embedding in embeddings]
                for idx, beat in enumerate(BEAT_ORDER)
            }
        except Exception:
            pass

    return {
        beat: [_fallback_similarity(text, arc_text) for text in texts]
        for beat, arc_text in arc_texts.items()
    }


def _position_prior(index: int, total: int, beat: str) -> float:
    if total <= 1:
        return 1.0 if beat in {"context", "outcome"} else 0.4
    normalized_position = index / max(total - 1, 1)
    expected = BEAT_POSITION_PRIORS[beat]
    return max(0.0, 1.0 - abs(normalized_position - expected))


def _assign_beats(scene_texts: list[str], analysis: StoryAnalysis) -> list[str]:
    similarities = _build_arc_similarity_lookup(scene_texts, analysis)
    total = len(scene_texts)
    dp: list[dict[str, tuple[float, list[str]]]] = []

    for index in range(total):
        current: dict[str, tuple[float, list[str]]] = {}
        for beat in BEAT_ORDER:
            score = similarities[beat][index] + 0.25 * _position_prior(index, total, beat)
            if index == 0 and beat == "context":
                score += 0.12
            if index == total - 1 and beat == "outcome":
                score += 0.12

            best_score = -9999.0
            best_path: list[str] | None = None
            if index == 0:
                current[beat] = (score, [beat])
                continue

            for previous_beat in BEAT_ORDER:
                if BEAT_ORDER.index(previous_beat) > BEAT_ORDER.index(beat):
                    continue
                previous_score, previous_path = dp[index - 1][previous_beat]
                transition_bonus = 0.03 if previous_beat != beat else 0.0
                candidate_score = previous_score + score + transition_bonus
                if candidate_score > best_score:
                    best_score = candidate_score
                    best_path = previous_path + [beat]
            current[beat] = (best_score, best_path or [beat])
        dp.append(current)

    final_state = max(dp[-1].values(), key=lambda item: item[0])
    return final_state[1]


def _adjacency_scores(sentences: list[str], settings: Settings) -> list[float]:
    if len(sentences) < 2:
        return []
    if not settings.enable_semantic_grouping:
        return [_fallback_similarity(sentences[index], sentences[index + 1]) for index in range(len(sentences) - 1)]

    model = _get_embedding_model()
    if model is not None:
        try:
            embeddings = model.encode(sentences, normalize_embeddings=True)
            return [_vector_cosine(embeddings[index], embeddings[index + 1]) for index in range(len(sentences) - 1)]
        except Exception:
            pass
    return [_fallback_similarity(sentences[index], sentences[index + 1]) for index in range(len(sentences) - 1)]


def _candidate_change_penalty(left: SentenceDescriptor, right: SentenceDescriptor) -> float:
    penalties = []
    penalties.append(1.0 - _token_overlap(left.content_terms, right.content_terms))
    penalties.append(1.0 - _token_overlap(left.entities, right.entities))
    if left.subject and right.subject:
        penalties.append(0.0 if left.subject == right.subject else 0.35)
    if left.root_verb and right.root_verb:
        penalties.append(0.0 if left.root_verb == right.root_verb else 0.18)
    if left.setting_candidates and right.setting_candidates:
        penalties.append(1.0 - _token_overlap(set(left.setting_candidates), set(right.setting_candidates)))
    return _safe_mean([penalty for penalty in penalties if penalty >= 0.0], default=0.4)


def _merge_rationale(similarity: float, penalty: float) -> str:
    return (
        "Merged because adjacent sentences stayed on the same narrative beat "
        f"(semantic similarity {similarity:.2f}, transition penalty {penalty:.2f})."
    )


def _split_on_clause_boundaries(text: str) -> list[str]:
    parts = [
        chunk.strip(" ,")
        for chunk in re.split(r",| and | but | while | as | because | so that ", text, maxsplit=1)
        if chunk.strip(" ,")
    ]
    return parts if len(parts) >= 2 else [text]


class NarrativeAnalyzer:
    def __init__(self, settings: Settings, llm_client: LLMClient | None = None) -> None:
        self.settings = settings
        self.llm_client = llm_client

    async def analyze(self, text: str) -> StoryAnalysis:
        if self.llm_client and self.settings.enable_llm_analysis:
            schema = StoryAnalysis.model_json_schema()
            instructions = (
                "You are a story strategist for a sales storyboard system. "
                "Extract a structured story model from the narrative. "
                "Return JSON only. Keep the narrative arc concise, visual anchors concrete, "
                "and the sales_proof focused on what the story proves to a buyer."
            )
            try:
                payload = await self.llm_client.generate_structured_output(
                    schema_name="story_analysis",
                    schema=schema,
                    instructions=instructions,
                    user_input=text,
                )
                return StoryAnalysis.model_validate(payload)
            except Exception:
                pass
        return self._fallback_analysis(text)

    def _fallback_analysis(self, text: str) -> StoryAnalysis:
        sentences = sentence_split(text)
        entities = _extract_entities(text)
        people = entities["people"]
        organizations = entities["organizations"]
        products = entities["products"]
        locations = entities["locations"]

        protagonist = _choose_protagonist(people, organizations)
        visual_anchors = _dominant_terms(text, limit=6) or ["dashboard", "laptop", "meeting room"]
        primary_setting = _representative_setting(
            [_extract_descriptor(index + 1, sentence) for index, sentence in enumerate(sentences)],
            fallback="professional workplace",
        )
        emotional_progression = DEFAULT_EMOTIONAL_PROGRESSION[:]
        arc = NarrativeArc(
            setup=sentences[0] if sentences else text,
            problem=sentences[1] if len(sentences) > 1 else sentences[0] if sentences else text,
            solution=sentences[-2] if len(sentences) > 2 else sentences[-1] if sentences else text,
            outcome=sentences[-1] if sentences else text,
        )
        return StoryAnalysis(
            arc=arc,
            named_entities=list(dict.fromkeys(people + organizations + products + locations))[:10],
            organizations=organizations[:5],
            people=people[:5],
            products=products[:5],
            locations=locations[:5],
            emotional_progression=emotional_progression,
            business_meaning=(
                f"The story shows how {protagonist} moves from fragmented work to clearer business control."
            ),
            sales_proof=(
                "The solution makes problems visible early enough to act, align teams, and communicate measurable improvement."
            ),
            visual_anchors=visual_anchors,
            protagonist=protagonist,
            secondary_characters=people[1:4],
            primary_setting=primary_setting,
            core_claim=shorten(f"{arc.solution} {arc.outcome}", width=140, placeholder="..."),
            key_moments=sentences[: min(len(sentences), 5)],
        )


class ScenePlanner:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def _target_scene_count(self, sentence_count: int) -> int:
        return min(self.settings.max_scenes, max(self.settings.min_scenes, sentence_count))

    def _merge_until_target(
        self,
        candidates: list[SceneCandidate],
        adjacency_scores: list[float],
        target: int,
    ) -> list[SceneCandidate]:
        groups = candidates[:]
        while len(groups) > target:
            best_index = None
            best_score = -999.0
            for index in range(len(groups) - 1):
                left = groups[index].sentences[-1]
                right = groups[index + 1].sentences[0]
                similarity = adjacency_scores[min(index, len(adjacency_scores) - 1)] if adjacency_scores else 0.0
                penalty = _candidate_change_penalty(left, right)
                merge_score = similarity - 0.45 * penalty
                if merge_score > best_score:
                    best_score = merge_score
                    best_index = index

            if best_index is None:
                break

            left = groups[best_index].sentences[-1]
            right = groups[best_index + 1].sentences[0]
            penalty = _candidate_change_penalty(left, right)
            similarity = adjacency_scores[min(best_index, len(adjacency_scores) - 1)] if adjacency_scores else 0.0
            merged = SceneCandidate(
                sentences=groups[best_index].sentences + groups[best_index + 1].sentences,
                semantic_cohesion=max(similarity - penalty, 0.0),
                merge_rationale=_merge_rationale(similarity, penalty),
            )
            groups[best_index : best_index + 2] = [merged]
        return groups

    def _split_until_minimum(self, candidates: list[SceneCandidate], target: int) -> list[SceneCandidate]:
        groups = candidates[:]
        while len(groups) < target:
            longest_index = max(range(len(groups)), key=lambda idx: len(groups[idx].text))
            candidate = groups[longest_index]
            if len(candidate.sentences) > 1:
                midpoint = len(candidate.sentences) // 2
                groups[longest_index : longest_index + 1] = [
                    SceneCandidate(
                        sentences=candidate.sentences[:midpoint],
                        semantic_cohesion=candidate.semantic_cohesion,
                        merge_rationale="Split to preserve storyboard pacing.",
                    ),
                    SceneCandidate(
                        sentences=candidate.sentences[midpoint:],
                        semantic_cohesion=candidate.semantic_cohesion,
                        merge_rationale="Split to preserve storyboard pacing.",
                    ),
                ]
                continue

            parts = _split_on_clause_boundaries(candidate.text)
            if len(parts) < 2:
                break
            base_index = candidate.sentences[0].index
            groups[longest_index : longest_index + 1] = [
                SceneCandidate(
                    sentences=[_extract_descriptor(base_index, parts[0])],
                    semantic_cohesion=candidate.semantic_cohesion,
                    merge_rationale="Split on clause boundary to maintain at least three storyboard beats.",
                ),
                SceneCandidate(
                    sentences=[_extract_descriptor(base_index, parts[1])],
                    semantic_cohesion=candidate.semantic_cohesion,
                    merge_rationale="Split on clause boundary to maintain at least three storyboard beats.",
                ),
            ]
        return groups

    def _character_state_for_beat(self, beat: str, analysis: StoryAnalysis, index: int, total: int) -> str:
        progression = analysis.emotional_progression or DEFAULT_EMOTIONAL_PROGRESSION
        if len(progression) == 1:
            return progression[0]
        beat_to_progression_index = {
            "context": 0,
            "conflict": min(1, len(progression) - 1),
            "intervention": min(max(len(progression) - 2, 0), len(progression) - 1),
            "outcome": len(progression) - 1,
        }
        mapped_index = beat_to_progression_index[beat]
        if total > 1:
            mapped_index = min(
                len(progression) - 1,
                max(mapped_index, round((index / (total - 1)) * (len(progression) - 1))),
            )
        return progression[mapped_index]

    def _business_state_for_beat(self, beat: str, analysis: StoryAnalysis) -> str:
        mapping = {
            "context": analysis.arc.setup,
            "conflict": analysis.arc.problem,
            "intervention": analysis.arc.solution,
            "outcome": analysis.arc.outcome,
        }
        return shorten(mapping[beat], width=96, placeholder="...")

    def plan(self, text: str, analysis: StoryAnalysis) -> list[ScenePlan]:
        sentences = sentence_split(text)
        if not sentences:
            sentences = [text.strip()]

        descriptors = [_extract_descriptor(index + 1, sentence) for index, sentence in enumerate(sentences)]
        candidates = [
            SceneCandidate(
                sentences=[descriptor],
                semantic_cohesion=1.0,
                merge_rationale="Initial sentence boundary before semantic grouping.",
            )
            for descriptor in descriptors
        ]

        target = self._target_scene_count(len(sentences))
        adjacency_scores = _adjacency_scores(sentences, self.settings)
        grouped = self._merge_until_target(candidates, adjacency_scores, target=min(target, len(sentences)))
        grouped = self._split_until_minimum(grouped, target=max(self.settings.min_scenes, min(target, self.settings.max_scenes)))

        scene_texts = [candidate.text for candidate in grouped]
        beats = _assign_beats(scene_texts, analysis)

        plans: list[ScenePlan] = []
        total = len(grouped)
        for position, (candidate, beat) in enumerate(zip(grouped, beats, strict=False), start=1):
            sentence_indices = [descriptor.index for descriptor in candidate.sentences]
            setting = _representative_setting(candidate.sentences, fallback=analysis.primary_setting)
            action_focus = _representative_action(candidate.sentences)
            summary = shorten(candidate.text, width=140, placeholder="...")
            plans.append(
                ScenePlan(
                    index=position,
                    summary=summary,
                    source_text=candidate.text,
                    source_sentence_indices=sentence_indices,
                    beat=beat,
                    action_focus=action_focus,
                    setting=setting,
                    character_state=self._character_state_for_beat(beat, analysis, position - 1, total),
                    business_state=self._business_state_for_beat(beat, analysis),
                    semantic_cohesion=round(candidate.semantic_cohesion, 3),
                    merge_rationale=candidate.merge_rationale,
                    transition_reason=(
                        f"This panel carries the {beat} beat by moving the narrative toward {self._business_state_for_beat(beat, analysis)}."
                    ),
                )
            )
        return plans
