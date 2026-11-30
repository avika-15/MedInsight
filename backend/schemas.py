"""
Pydantic schemas for request/response validation.
"""

from pydantic import BaseModel, Field
from typing import Dict, List


class ClassProbability(BaseModel):
    class_name: str = Field(..., description="Class label (e.g. 'COVID', 'Normal')")
    probability: float = Field(..., ge=0.0, le=1.0, description="Model confidence [0, 1]")


class PredictionResponse(BaseModel):
    predicted_class: str = Field(..., description="Top predicted class label")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence for top class [0, 1]")
    probabilities: List[ClassProbability] = Field(
        ..., description="Sorted list of all class probabilities (descending)"
    )
    model_architecture: str = Field(..., description="Model used for prediction")
    disclaimer: str = Field(
        default=(
            "This is an educational research prototype. "
            "Results must NOT be used for clinical diagnosis or medical decision-making."
        )
    )


class ModelInfoResponse(BaseModel):
    model_architecture: str
    num_classes: int
    classes: List[str]
    input_size: List[int]
    hf_repo: str
    test_metrics: Dict[str, float]
    status: str


class HealthResponse(BaseModel):
    status: str = Field(..., description="'ok' if service is healthy")
    model_loaded: bool = Field(..., description="Whether the ML model is loaded and ready")
    model_architecture: str
    version: str = "1.0.0"


class ErrorResponse(BaseModel):
    detail: str
