# Pitch Visualizer

Pitch Visualizer converts a short customer narrative into a storyboard-ready visual sequence. The system is built around a narrative-to-storyboard design pipeline, not a naive text-to-image loop: it understands the story, plans scenes, locks continuity with a visual bible, designs panels, supercharges prompts, generates images in parallel, reviews each panel, and streams the approved storyboard into the UI.

## Why This Approach

The strongest challenge submissions are not just image generators. They are storyboard systems. This project follows that philosophy directly:

1. Analyze the story first.
2. Break it into meaningful visual beats.
3. Build a global continuity guide.
4. Convert scenes into structured panel specs.
5. Turn panel specs into cinematography-aware prompts.
6. Generate panel images concurrently.
7. Review and repair weak panels.
8. Reveal the storyboard progressively in the browser.

## The 8-Stage Pipeline

### 1. Narrative Understanding

`NarrativeAnalyzer` extracts a structured story model from raw text.

It captures:

- Core narrative arc: setup, problem, solution, outcome
- Named entities
- Emotional progression
- Business meaning and sales proof
- Visual anchors
- Protagonist, secondary characters, and primary setting

If OpenAI text models are configured, this is produced through structured JSON output. Otherwise the app falls back to local heuristics.

### 2. Semantic Scene Planning

`ScenePlanner` uses spaCy sentence tokenization and `sentence-transformers` semantic similarity to group adjacent sentences into 3-5 scenes. It also tracks:

- Action focus
- Setting
- Character state
- Business state
- Merge rationale
- Narrative beat type: `context`, `conflict`, `intervention`, `outcome`

This is more intentional than splitting on punctuation alone.

### 3. Global Visual Bible

`VisualBibleBuilder` creates persistent continuity anchors shared by all panels:

- Character memory
- Style lock
- Setting grammar
- Recurring objects
- Palette
- Framing rules

This is the main mechanism used to reduce identity drift and style inconsistency across the board.

### 4. Panel Spec Generation

`PanelDesigner` produces structured panel specs before prompt generation.

Each panel includes:

- Beat type
- Caption
- Shot type
- Camera angle
- Composition rule
- Subject
- Action
- Setting
- Lighting
- Mood
- Palette notes
- Key objects
- Continuity notes
- Negative constraints

### 5. Prompt Supercharging

`PromptEngineer` turns each panel spec plus the visual bible into a cinematography-grade prompt.

The final prompt explicitly includes:

- Appearance anchors
- Visible action
- Framing and angle
- Lighting and mood
- Props
- Palette
- Continuity instructions
- Style lock

With OpenAI text models enabled, this uses an LLM prompt-refinement pass. Otherwise it uses a deterministic prompt template.

### 6. Parallel Async Image Generation

`StoryboardPipeline` fires image generation calls concurrently with `asyncio` and an in-flight concurrency limit.

Supported providers:

- `fal`: preferred live image provider for FLUX-based generation
- `openai`: OpenAI Images API
- `mock`: offline SVG demo renderer

Provider selection is configurable through environment variables. In `auto` mode the app prefers `fal` if `FAL_API_KEY` is available, then `openai`, then `mock`.

### 7. Reviewer and Repair Loop

`PanelReviewer` reviews each generated panel against:

- The panel spec
- The visual bible
- Nearby approved panels

The review checks:

- Caption match
- Character continuity
- Setting continuity
- Shot-type adherence
- Style consistency
- Duplication risk

Panels that fail get a revised prompt and are regenerated individually up to the configured retry limit.

### 8. Progressive Storyboard UI

The UI is built with FastAPI, Jinja2, and Server-Sent Events.

It provides:

- Story input
- Style selector
- Story model summary
- Visual bible summary
- Scene plan track
- Live generation progress
- Progressive panel reveal
- Prompt disclosure
- Per-panel regeneration
- Whole-board restyling

## Project Structure

```text
app/
  main.py
  config.py
  models.py
  services/
    analysis.py
    llm_client.py
    prompting.py
    providers.py
    pipeline.py
  static/
    styles.css
    app.js
  templates/
    index.html
scripts/
  smoke_test.py
```

## Setup

### 1. Create a virtual environment

Using `uv`:

```powershell
uv venv .venv
```

### 2. Install dependencies

```powershell
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt -r requirements-advanced.txt pytest
```

Optional: install the full spaCy English model for the best tokenization experience:

```powershell
uv pip install --python .\.venv\Scripts\python.exe https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
```

### 3. Configure environment variables

Copy `.env.example` to `.env` and set the keys you want to use.

Important variables:

```env
LLM_PROVIDER=openai
LLM_MODEL=gpt-4.1-mini
LLM_REVIEW_MODEL=gpt-4.1-mini
ANTHROPIC_API_KEY=
IMAGE_PROVIDER=auto
FAL_API_KEY=
OPENAI_API_KEY=
OPENAI_TEXT_MODEL=gpt-4.1-mini
OPENAI_REVIEW_MODEL=gpt-4.1-mini
OPENAI_IMAGE_MODEL=gpt-image-1
FAL_IMAGE_MODEL=fal-ai/flux-pro/v1.1-ultra
FAL_DEMO_IMAGE_MODEL=fal-ai/flux/schnell
```

Provider behavior:

- `auto`: prefer `fal`, then `openai`, then `mock`
- `fal`: force FLUX-based image generation through fal
- `openai`: force OpenAI image generation
- `mock`: force the local demo renderer

LLM behavior:

- `LLM_PROVIDER=openai`: use OpenAI Responses for structured analysis, bible generation, prompt engineering, and review
- `LLM_PROVIDER=anthropic`: use Anthropic for text stages when configured
- Review still prefers OpenAI vision when available because image review plus structured JSON is most reliable there

### 4. Run the app

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000`.

## Prompt Engineering Method

The original sentence is never used as the final image prompt.

Instead, each final prompt is derived from:

- The planned scene beat
- Structured panel decisions
- The global visual bible
- Negative constraints
- Style lock
- Camera and composition choices

This lets the image model focus on rendering a single designed scene instead of trying to infer the storyboard structure from raw narrative text.

## API Endpoints

- `GET /`  
  Renders the main app

- `GET /health`  
  Returns provider and LLM status

- `POST /api/storyboards`  
  Creates a new storyboard session

- `GET /api/storyboards/{storyboard_id}/stream`  
  Streams analysis, progress, panel, and completion events over SSE

- `POST /api/storyboards/{storyboard_id}/panels/{panel_number}/regenerate`  
  Regenerates one panel with stronger repair guidance

- `POST /api/storyboards/{storyboard_id}/restyle`  
  Creates a new storyboard session from the same narrative with a different style

## Verification

A smoke test is included:

```powershell
.\.venv\Scripts\python.exe -m scripts.smoke_test
```

The smoke test checks:

- Home page render
- Storyboard creation
- SSE analysis/progress/panel/complete flow
- Live panel generation
- Per-panel regeneration
- Whole-board restyling

## Design Notes

- The system is intentionally structured around inspectable intermediate representations.
- The review loop is panel-level, not whole-board, to avoid wasting image calls.
- Structured LLM calls go through a shared client with strict JSON retries, so narrative analysis and bible generation degrade more gracefully than single-pass prompting.
- The UI shows both the engineered prompt and the scene-plan decisions so judges can inspect the thinking, not just the output.
- `fal` support is included to align with the recommended FLUX-style generation path, while OpenAI remains available for text analysis, prompt refinement, review, and fallback image generation.

## Current Tradeoffs

- Character consistency is prompt-based rather than fine-tuned.
- The strongest review behavior depends on a vision-capable OpenAI review model.
- If the full spaCy model is not installed, the app falls back to the lightweight sentencizer.
- When live image generation fails, the app falls back to a placeholder-style mock render rather than breaking storyboard delivery.
