from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt

from app.domain import decide_priority
from app.model_adapter import ModelAdapter
from app.settings import ConfigurationError, Settings


class TriageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    delay_hours: float = Field(..., ge=0.0, le=168.0)
    failed_delivery_attempts: StrictInt = Field(..., ge=0, le=10)
    alternative_available: StrictBool


class TriageResponse(BaseModel):
    priority: str
    score: float
    model_version: str
    threshold_used: float


def _build_runtime(app: FastAPI) -> None:
    settings = Settings.from_env()
    adapter = ModelAdapter(
        model_path=settings.model_path,
        model_version=settings.model_version,
    )
    adapter.load()
    app.state.settings = settings
    app.state.model_adapter = adapter


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        _build_runtime(app)
    except ConfigurationError as exc:
        raise RuntimeError(str(exc)) from exc
    yield


app = FastAPI(
    title="Istidrak Delivery-Exception Triage API",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health", status_code=status.HTTP_200_OK)
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/ready")
def ready(request: Request) -> dict[str, str]:
    adapter: ModelAdapter | None = getattr(request.app.state, "model_adapter", None)
    if adapter is None or not adapter.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not ready.",
        )
    return {
        "status": "ready",
        "model_version": adapter.model_version,
    }


@app.post("/v1/predict", response_model=TriageResponse, status_code=status.HTTP_200_OK)
def predict(payload: TriageRequest, request: Request) -> TriageResponse:
    settings: Settings | None = getattr(request.app.state, "settings", None)
    adapter: ModelAdapter | None = getattr(request.app.state, "model_adapter", None)

    if settings is None or adapter is None or not adapter.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not available; cannot score triage request.",
        )

    score = adapter.predict_score(
        delay_hours=payload.delay_hours,
        failed_delivery_attempts=payload.failed_delivery_attempts,
        alternative_available=payload.alternative_available,
    )
    priority = decide_priority(score=score, threshold=settings.priority_threshold)

    return TriageResponse(
        priority=priority,
        score=round(score, 6),
        model_version=adapter.model_version,
        threshold_used=settings.priority_threshold,
    )
