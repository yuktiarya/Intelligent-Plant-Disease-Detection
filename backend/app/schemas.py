
# Define Pydantic schemas for prediction responses and prediction history.

from typing import List, Optional

from pydantic import BaseModel, Field


# Define the structure of one prediction from the top three results.
class TopPrediction(BaseModel):

    disease: str = Field(
        description="Predicted plant disease class name"
    )

    confidence: float = Field(
        ge=0,
        le=100,
        description="Prediction confidence percentage"
    )


# Define the structure of disease information.
class DiseaseInformation(BaseModel):

    crop: str

    disease: str

    status: str

    description: str

    precautions: List[str]


# Define the complete response returned by the prediction endpoint.
class PredictionResponse(BaseModel):
    prediction_id: int
    predicted_disease: str

    confidence: float = Field(
        ge=0,
        le=100
    )

    top_predictions: List[TopPrediction]

    gradcam_image: str = Field(
        description="Base64-encoded Grad-CAM PNG image"
    )

    disease_information: Optional[DiseaseInformation] = None


# Define the structure of a prediction history record.
class PredictionHistory(BaseModel):

    id: int

    predicted_disease: str

    confidence: float

    image_name: str

    created_at: str


# Define the response returned when the API saves a prediction.
class PredictionSaveResponse(BaseModel):

    message: str

    prediction_id: int


# Define the response returned by the health-check endpoint.
class HealthResponse(BaseModel):

    status: str

    model_loaded: bool
