"""Explicit PlantDoc-to-PlantVillage label scopes for external evaluation."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PLANTDOC_TEST = PROJECT_ROOT / "data" / "raw" / "plant_doc" / "test"

CANDIDATE_CLASS_MAPPING = {
    "Apple Scab Leaf": "Apple___Apple_scab",
    "Apple rust leaf": "Apple___Cedar_apple_rust",
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "grape leaf black rot": "Grape___Black_rot",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Squash Powdery mildew leaf": "Squash___Powdery_mildew",
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
}

PROVISIONAL_MAPPING = {
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
}

# Broad or mixed PlantDoc categories are not assigned a single disease label
# for the primary score.
CLASS_MAPPING = {
    plantdoc_class: model_class
    for plantdoc_class, model_class in CANDIDATE_CLASS_MAPPING.items()
    if plantdoc_class not in PROVISIONAL_MAPPING
}

MAPPING_RATIONALE = {
    "Bell_pepper leaf spot": (
        "Generic symptom label; the folder does not establish bacterial "
        "spot as the cause for every image."
    ),
    "Corn rust leaf": (
        "Mixed rust category: filenames explicitly identify common and "
        "southern rust, so the complete folder cannot map to Common Rust."
    ),
    "Corn leaf blight": (
        "Broad blight label; not specific enough to map to Northern Leaf Blight."
    ),
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
