
import base64
from io import BytesIO
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.model import ModelService


app = FastAPI(
    title="The Mirror That Lies API",
    version="1.0.0",
    description="Educational API for synthetic face generation.",
)

model_service = ModelService()


class PredictRequest(BaseModel):
    age_group: Literal["<35", "35+"]
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    n_images: int = Field(default=1, ge=1, le=4)


class PredictResponse(BaseModel):
    label: str
    model: str
    age_group: str
    seed: int
    images_base64: list[str]


def image_to_base64(image) -> str:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": "conditional_dcgan",
        "model_exists": model_service.model_exists,
        "model_loaded": model_service.loaded,
        "device": str(model_service.device),
        "model_path": str(model_service.model_path),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    try:
        images = model_service.generate(
            age_group=request.age_group,
            seed=request.seed,
            n_images=request.n_images,
        )
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc

    return PredictResponse(
        label="SYNTHETIC IMAGE - NOT A REAL PERSON",
        model="conditional_dcgan",
        age_group=request.age_group,
        seed=request.seed,
        images_base64=[image_to_base64(x) for x in images],
    )
