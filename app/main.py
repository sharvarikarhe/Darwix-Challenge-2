from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.config import STYLE_PRESETS, get_settings
from app.models import GenerationRequest, RestyleRequest
from app.services.pipeline import StoryboardPipeline

settings = get_settings()
app = FastAPI(title=settings.app_name, debug=settings.debug)
pipeline = StoryboardPipeline(settings)

BASE_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "app_name": settings.app_name,
            "styles": STYLE_PRESETS,
            "default_style": settings.default_style,
            "provider": settings.resolved_image_provider,
        },
    )


@app.get("/health")
async def healthcheck() -> JSONResponse:
    return JSONResponse(
        {
            "status": "ok",
            "provider": settings.resolved_image_provider,
            "llm_provider": settings.resolved_llm_provider,
            "llm_enabled": settings.resolved_llm_provider != "none",
        }
    )


@app.post("/api/storyboards")
async def create_storyboard(payload: GenerationRequest) -> JSONResponse:
    style_name = payload.style_name if payload.style_name in STYLE_PRESETS else settings.default_style
    request_payload = GenerationRequest(text=payload.text, style_name=style_name)
    session = await pipeline.prepare_storyboard(request_payload)
    return JSONResponse({"storyboard_id": session.storyboard_id})


@app.post("/api/storyboards/{storyboard_id}/restyle")
async def restyle_storyboard(storyboard_id: str, payload: RestyleRequest) -> JSONResponse:
    style_name = payload.style_name if payload.style_name in STYLE_PRESETS else settings.default_style
    try:
        session = await pipeline.restyle_storyboard(storyboard_id, style_name)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return JSONResponse({"storyboard_id": session.storyboard_id})


@app.get("/api/storyboards/{storyboard_id}/stream")
async def stream_storyboard(storyboard_id: str) -> StreamingResponse:
    return StreamingResponse(
        pipeline.stream_storyboard(storyboard_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/storyboards/{storyboard_id}/panels/{panel_number}/regenerate")
async def regenerate_panel(storyboard_id: str, panel_number: int) -> JSONResponse:
    try:
        panel = await pipeline.regenerate_panel(storyboard_id, panel_number)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return JSONResponse(panel.model_dump(mode="json"))
