
# Provide disease descriptions and general preventive precautions for predicted plant diseases.

import re


# Store general information for healthy plants.
HEALTHY_INFO = {
    "status": "Healthy",
    "description": (
        "The model classified this leaf as healthy based on its "
        "visual patterns. No visible disease pattern was identified "
        "by the classifier."
    ),
    "precautions": [
        "Continue regular plant monitoring.",
        "Maintain proper watering and soil drainage.",
        "Provide sufficient sunlight and nutrients.",
        "Inspect leaves regularly for any unusual changes."
    ]
}


# Provide general information for common disease categories.
DISEASE_CATEGORIES = {

    "scab": {
        "description": (
            "Scab is a fungal disease that can cause rough, "
            "dark, or corky lesions on leaves and other plant parts."
        ),
        "precautions": [
            "Remove and dispose of affected plant debris.",
            "Maintain good air circulation around plants.",
            "Avoid overhead watering where practical.",
            "Monitor nearby plants for similar symptoms."
        ]
    },

    "black_rot": {
        "description": (
            "Black rot is a plant disease associated with dark "
            "lesions and tissue damage. Symptoms vary by crop."
        ),
        "precautions": [
            "Remove infected plant material.",
            "Avoid injuring plants during handling.",
            "Keep growing areas clean.",
            "Monitor plants for spreading symptoms."
        ]
    },

    "rust": {
        "description": (
            "Rust diseases are commonly fungal and may produce "
            "yellow, orange, brown, or reddish spots on leaves."
        ),
        "precautions": [
            "Remove heavily affected leaves when appropriate.",
            "Improve air circulation.",
            "Avoid prolonged leaf wetness.",
            "Inspect nearby plants regularly."
        ]
    },

    "powdery_mildew": {
        "description": (
            "Powdery mildew is a fungal disease that often appears "
            "as white or gray powder-like growth on leaf surfaces."
        ),
        "precautions": [
            "Improve air circulation around plants.",
            "Avoid excessive nitrogen fertilization.",
            "Remove severely affected plant debris.",
            "Monitor new leaf growth."
        ]
    },

    "leaf_spot": {
        "description": (
            "Leaf spot refers to diseases that produce visible "
            "spots or lesions on plant leaves. Causes may be fungal "
            "or bacterial."
        ),
        "precautions": [
            "Remove affected leaves when appropriate.",
            "Avoid splashing water between plants.",
            "Keep foliage as dry as practical.",
            "Monitor the size and spread of lesions."
        ]
    },

    "blight": {
        "description": (
            "Blight is a general term for plant diseases that cause "
            "rapid damage, browning, or death of leaf tissue."
        ),
        "precautions": [
            "Remove infected plant debris.",
            "Avoid unnecessary leaf wetness.",
            "Maintain suitable plant spacing.",
            "Monitor nearby plants for symptoms."
        ]
    },

    "bacterial_spot": {
        "description": (
            "Bacterial spot can produce small dark or water-soaked "
            "lesions on leaves and sometimes other plant parts."
        ),
        "precautions": [
            "Avoid handling wet plants.",
            "Disinfect gardening tools between plants.",
            "Remove infected plant debris.",
            "Avoid overhead irrigation where practical."
        ]
    },

    "mosaic_virus": {
        "description": (
            "Mosaic virus symptoms may include irregular light and "
            "dark green patterns, leaf distortion, and reduced growth."
        ),
        "precautions": [
            "Isolate plants showing suspicious symptoms.",
            "Control insect vectors using locally recommended methods.",
            "Disinfect tools after handling affected plants.",
            "Seek expert confirmation of suspected viral infection."
        ]
    },

    "yellow_leaf_curl_virus": {
        "description": (
            "Yellow leaf curl virus can cause yellowing, upward "
            "leaf curling, and reduced plant growth."
        ),
        "precautions": [
            "Monitor whitefly populations.",
            "Remove suspected infected plants when advised.",
            "Control weeds that may host insect vectors.",
            "Use healthy planting material."
        ]
    },

    "spider_mites": {
        "description": (
            "Spider mites are tiny plant-feeding pests that can "
            "cause stippling, yellowing, and fine webbing on leaves."
        ),
        "precautions": [
            "Inspect the undersides of leaves.",
            "Monitor plants for fine webbing.",
            "Use integrated pest management practices.",
            "Seek local agricultural advice before applying treatments."
        ]
    },

    "greening": {
        "description": (
            "Citrus greening, also known as Huanglongbing, is a "
            "serious bacterial disease associated with yellowing, "
            "uneven fruit development, and declining tree health."
        ),
        "precautions": [
            "Monitor citrus trees for suspicious symptoms.",
            "Check for Asian citrus psyllid activity.",
            "Use certified healthy planting material.",
            "Contact local agricultural experts for confirmation."
        ]
    },

    "esca": {
        "description": (
            "Esca is a grapevine trunk disease complex that can "
            "cause leaf discoloration and declining vine health."
        ),
        "precautions": [
            "Inspect vines for unusual leaf symptoms.",
            "Remove dead or severely affected plant material appropriately.",
            "Avoid unnecessary wounds during pruning.",
            "Seek advice from a grape disease specialist."
        ]
    },

    "cedar_apple_rust": {
        "description": (
            "Cedar-apple rust is a fungal disease that can produce "
            "yellow-orange spots on apple leaves."
        ),
        "precautions": [
            "Monitor apple leaves during the growing season.",
            "Remove infected fallen leaves.",
            "Inspect nearby susceptible plants.",
            "Seek locally appropriate disease-management advice."
        ]
    },

    "cercospora": {
        "description": (
            "Cercospora leaf diseases are fungal diseases that "
            "commonly produce spots or lesions on leaves."
        ),
        "precautions": [
            "Remove infected crop debris.",
            "Maintain appropriate plant spacing.",
            "Avoid prolonged leaf wetness.",
            "Monitor the crop for further symptoms."
        ]
    }
}


# Convert dataset class names into readable crop and disease names.
def format_disease_name(disease_name):

    readable_name = disease_name.replace("___", " - ")
    readable_name = readable_name.replace("__", " - ")
    readable_name = readable_name.replace("_", " ")

    return readable_name.strip()


# Identify a general disease category from the model class name.
def identify_disease_category(disease_name):

    normalized_name = disease_name.lower()

    # Match specific disease names before broader categories.
    category_keywords = [
        ("yellow_leaf_curl_virus", "yellow_leaf_curl_virus"),
        ("citrus_greening", "greening"),
        ("huanglongbing", "greening"),
        ("cedar_apple_rust", "cedar_apple_rust"),
        ("spider_mites", "spider_mites"),
        ("esca", "esca"),
        ("powdery_mildew", "powdery_mildew"),
        ("bacterial_spot", "bacterial_spot"),
        ("mosaic_virus", "mosaic_virus"),
        ("cercospora", "cercospora"),
        ("leaf_spot", "leaf_spot"),
        ("blight", "blight"),
        ("black_rot", "black_rot"),
        ("scab", "scab"),
        ("rust", "rust")
    ]

    for keyword, category in category_keywords:

        if keyword in normalized_name:
            return category

    return None


# Extract the crop name from the PlantVillage class name.
def extract_crop_name(disease_name):

    parts = re.split(r"___|__", disease_name)

    crop_name = parts[0].replace("_", " ").strip()

    return crop_name


# Return disease information for a predicted class.
def get_disease_info(disease_name):

    normalized_name = disease_name.lower()

    crop_name = extract_crop_name(disease_name)

    readable_name = format_disease_name(disease_name)

    # Check whether the predicted class represents a healthy plant.
    if "healthy" in normalized_name:

        return {
            "crop": crop_name,
            "disease": readable_name,
            **HEALTHY_INFO
        }

    # Identify the corresponding disease category.
    category = identify_disease_category(disease_name)

    # Use category-specific information when available.
    if category in DISEASE_CATEGORIES:

        disease_details = DISEASE_CATEGORIES[category]

    else:

        # Provide safe fallback information for unlisted diseases.
        disease_details = {
            "description": (
                f"The model classified this image as {readable_name}. "
                "The specific cause and severity cannot be confirmed "
                "from an image classification alone."
            ),
            "precautions": [
                "Inspect the plant for additional symptoms.",
                "Remove fallen or severely affected plant debris when appropriate.",
                "Maintain proper watering and plant hygiene.",
                "Consult a local agricultural expert for confirmation."
            ]
        }

    return {
        "crop": crop_name,
        "disease": readable_name,
        "status": "Possible disease detected",
        "description": disease_details["description"],
        "precautions": disease_details["precautions"]
    }
