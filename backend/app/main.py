
# Initialize the FastAPI application and connect all backend components.

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.model_loader import ModelLoader
from app.predictor import PlantDiseasePredictor
from app.database import init_db
from app.routes.prediction import router


# Initialize the database and trained model during application startup.
@asynccontextmanager
async def lifespan(app: FastAPI):

    # Initialize the SQLite database.
    init_db()

    # Load the trained MobileNetV2 model.
    model_loader = ModelLoader()

    model_loader.load_model()

    # Create the prediction service.
    app.state.predictor = PlantDiseasePredictor(
        model_loader
    )

    print("Backend started successfully!")

    yield

    # Remove Grad-CAM hooks when the application shuts down.
    app.state.predictor.gradcam.remove_hooks()

    print("Backend shut down successfully!")


# Create the FastAPI application.
app = FastAPI(

    title="Intelligent Plant Disease Detection API",

    description=(
        "An AI-powered API for plant disease classification "
        "and Grad-CAM explainability."
    ),

    version="1.0.0",

    lifespan=lifespan
)


# Configure CORS for frontend communication.
app.add_middleware(

    CORSMiddleware,

    allow_origins=["*"],

    allow_credentials=True,

    allow_methods=["*"],

    allow_headers=["*"]
)


# Register the prediction and history API routes.
app.include_router(router)


# Define the home endpoint.
@app.get("/")
def home():

    # Return a message confirming that the API is running.
    return {
        "message": "Intelligent Plant Disease Detection API is running!"
    }


# Define the health-check endpoint.
@app.get("/health")
def health():

    # Check whether the prediction model has been loaded.
    return {
        "status": "healthy",

        "model_loaded": (
            hasattr(app.state, "predictor")
            and app.state.predictor.model is not None
        )
    }
