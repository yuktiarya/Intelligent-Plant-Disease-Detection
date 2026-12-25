
# Define API endpoints for plant disease prediction and prediction history.

import io

from pathlib import Path

from PIL import Image, UnidentifiedImageError

from fastapi import (
    APIRouter,
    File,
    HTTPException,
    Request,
    UploadFile
)

from app.database import (
    save_prediction,
    get_prediction_history
)

from app.disease_info import get_disease_info

from app.schemas import (
    PredictionResponse,
    PredictionHistory
)


# Create an API router for prediction-related endpoints.
router = APIRouter(
    prefix="/api",
    tags=["Plant Disease Prediction"]
)


# Set the maximum accepted image size to 10 MB.
MAX_IMAGE_SIZE = 10 * 1024 * 1024


# Define the endpoint for uploading an image and predicting its disease.
@router.post(
    "/predict",
    response_model=PredictionResponse
)
async def predict_disease(
    request: Request,
    file: UploadFile = File(...)
):

    # Accept only supported image formats.
    allowed_extensions = {
        ".jpg",
        ".jpeg",
        ".png"
    }

    # Check the uploaded filename extension.
    file_extension = Path(
        file.filename or ""
    ).suffix.lower()

    if file_extension not in allowed_extensions:

        raise HTTPException(
            status_code=400,
            detail="Only JPG, JPEG, and PNG images are supported."
        )

    # Read the uploaded image bytes.
    image_bytes = await file.read()

    # Validate the image size.
    if not image_bytes:

        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty."
        )

    if len(image_bytes) > MAX_IMAGE_SIZE:

        raise HTTPException(
            status_code=413,
            detail="Image size must not exceed 10 MB."
        )

    try:

        # Decode the uploaded image.
        image = Image.open(
            io.BytesIO(image_bytes)
        )

        # Convert the image into RGB format.
        image = image.convert("RGB")

    except (UnidentifiedImageError, OSError, ValueError):

        raise HTTPException(
            status_code=400,
            detail="The uploaded file is not a valid image."
        )

    # Retrieve the prediction service initialized at application startup.
    predictor = getattr(
        request.app.state,
        "predictor",
        None
    )

    if predictor is None:

        raise HTTPException(
            status_code=503,
            detail="Prediction model is not available."
        )

    try:

        # Generate disease prediction and Grad-CAM visualization.
        result = predictor.predict(image)

        # Retrieve educational disease information.
        disease_information = get_disease_info(
            result["predicted_disease"]
        )

        # Extract the original filename safely.
        image_name = Path(
            file.filename or "uploaded_image"
        ).name

        # Save prediction details in SQLite.
        prediction_id = save_prediction(

            predicted_disease=result["predicted_disease"],

            confidence=result["confidence"],

            image_name=image_name
        )

        # Return the complete prediction response.
        return {

            "predicted_disease": result["predicted_disease"],

            "confidence": result["confidence"],

            "top_predictions": result["top_predictions"],

            "gradcam_image": result["gradcam_image"],

            "disease_information": disease_information,

            "prediction_id": prediction_id

        }

    except HTTPException:

        raise

    except Exception as error:

        print("Prediction error:", str(error))

        raise HTTPException(
            status_code=500,
            detail="An error occurred while processing the image."
        )


# Define the endpoint for retrieving previous predictions.
@router.get(
    "/history",
    response_model=list[PredictionHistory]
)
def prediction_history(limit: int = 50):

    # Validate the requested history limit.
    if limit < 1 or limit > 100:

        raise HTTPException(
            status_code=400,
            detail="Limit must be between 1 and 100."
        )

    try:

        # Retrieve recent prediction records from SQLite.
        history = get_prediction_history(
            limit=limit
        )

        return history

    except Exception as error:

        print("History retrieval error:", str(error))

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve prediction history."
        )
