"""
Pydantic request/response schemas for the inference API.
"""

from pydantic import BaseModel, Field, conlist
from typing import List


class IrisFeatures(BaseModel):
    sepal_length: float = Field(..., example=5.1, description="Sepal length in cm")
    sepal_width: float = Field(..., example=3.5, description="Sepal width in cm")
    petal_length: float = Field(..., example=1.4, description="Petal length in cm")
    petal_width: float = Field(..., example=0.2, description="Petal width in cm")


class PredictRequest(BaseModel):
    # Single sample
    instances: List[IrisFeatures] = Field(
        ...,
        description="One or more samples to classify",
        example=[
            {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2,
            }
        ],
    )


class Prediction(BaseModel):
    predicted_class: str
    predicted_class_index: int
    probabilities: dict


class PredictResponse(BaseModel):
    predictions: List[Prediction]


class HealthResponse(BaseModel):
    model_config = {"protected_namespaces": ()}

    status: str
    model_loaded: bool
