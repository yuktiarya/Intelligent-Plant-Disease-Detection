
# ============================================================
# 1. Import libraries required by the Streamlit application.
# ============================================================

import streamlit as st
import requests
import pandas as pd
import base64

from PIL import Image
from io import BytesIO


# ============================================================
# 2. Configure the Streamlit page.
# ============================================================

st.set_page_config(
    page_title="Intelligent Plant Disease Detection",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ============================================================
# 3. Define backend API URLs and endpoints.
# ============================================================

API_URL = "https://intelligent-plant-disease-detection-2.onrender.com"

PREDICT_ENDPOINT = f"{API_URL}/api/predict"
HISTORY_ENDPOINT = f"{API_URL}/api/history"
HEALTH_ENDPOINT = f"{API_URL}/health"


# ============================================================
# 4. Initialize Streamlit session state.
# ============================================================

if "prediction_result" not in st.session_state:
    st.session_state["prediction_result"] = None

if "history_data" not in st.session_state:
    st.session_state["history_data"] = None


# ============================================================
# 5. Apply custom CSS for a modern responsive dashboard.
# ============================================================

st.markdown(
    """
    <style>

    /* Main application background and content width. */
    .block-container {
        max-width: 1250px;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    /* Main heading. */
    .main-title {
        text-align: center;
        font-size: 2.5rem;
        font-weight: 800;
        color: #238636;
        margin-bottom: 0.4rem;
    }

    /* Application subtitle. */
    .subtitle {
        text-align: center;
        color: #8a9690;
        font-size: 1.05rem;
        margin-bottom: 1.8rem;
    }

    /* Section headings. */
    .section-title {
        font-size: 1.65rem;
        font-weight: 700;
        margin-top: 1rem;
        margin-bottom: 0.5rem;
    }

    /* Prediction result card. */
    .prediction-card {
        background: #eaf7ed;
        border: 1px solid #b7dfbf;
        border-radius: 16px;
        padding: 24px;
        margin-top: 10px;
        color: #183c22;
    }

    .prediction-label {
        color: #52735a;
        font-size: 0.95rem;
        font-weight: 600;
    }

    .prediction-disease {
        color: #176b2c;
        font-size: 1.65rem;
        font-weight: 800;
        overflow-wrap: anywhere;
        margin-top: 8px;
        margin-bottom: 15px;
    }

    /* Information cards. */
    .info-card {
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 14px;
        padding: 20px;
        margin-bottom: 15px;
    }

    /* Disclaimer. */
    .disclaimer {
        background: #fff7df;
        border: 1px solid #f0d58a;
        color: #755400;
        border-radius: 12px;
        padding: 16px;
        margin-top: 20px;
        line-height: 1.6;
    }

    /* Footer. */
    .footer {
        text-align: center;
        color: #89918c;
        font-size: 0.9rem;
        padding: 20px 0;
    }

    /* Buttons. */
    div.stButton > button {
        border-radius: 10px;
        font-weight: 600;
        min-height: 42px;
    }

    /* Uploaded image corners. */
    [data-testid="stImage"] img {
        border-radius: 14px;
    }

    /* Mobile responsiveness. */
    @media (max-width: 768px) {

        .block-container {
            padding-left: 1rem;
            padding-right: 1rem;
        }

        .main-title {
            font-size: 1.8rem;
        }

        .subtitle {
            font-size: 0.9rem;
        }

        .prediction-disease {
            font-size: 1.25rem;
        }
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 6. Display the application header.
# ============================================================

st.markdown(
    """
    <div class="main-title">
        🌿 Intelligent Plant Disease Detection
    </div>

    <div class="subtitle">
        AI-powered plant disease screening using Deep Learning,
        MobileNetV2 and Grad-CAM Explainability
    </div>
    """,
    unsafe_allow_html=True
)

st.divider()


# ============================================================
# 7. Check the FastAPI backend connection.
# ============================================================

backend_connected = False

try:

    health_response = requests.get(
        HEALTH_ENDPOINT,
        timeout=5
    )

    if health_response.status_code == 200:

        health_data = health_response.json()

        if health_data.get("model_loaded"):

            backend_connected = True

            st.success(
                "🟢 Backend Connected | MobileNetV2 Model Loaded"
            )

        else:

            st.warning(
                "Backend is running, but the model is not loaded."
            )

    else:

        st.error(
            f"Backend health check failed: "
            f"{health_response.status_code}"
        )

except requests.exceptions.RequestException:

    st.error(
        "Backend is unavailable. Please start the FastAPI server."
    )


st.divider()


# ============================================================
# 8. Create prediction and history navigation tabs.
# ============================================================

prediction_tab, history_tab = st.tabs(
    [
        "🔍 Disease Prediction",
        "📋 Prediction History"
    ]
)


# ============================================================
# 9. Build the plant image upload interface.
# ============================================================

with prediction_tab:

    st.markdown(
        '<div class="section-title">📸 Upload a Plant Leaf Image</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Upload a clear image of a plant leaf to identify "
        "possible diseases."
    )

    uploaded_file = st.file_uploader(
        "Choose a leaf image",
        type=["jpg", "jpeg", "png"],
        help="Supported formats: JPG, JPEG and PNG."
    )

    if uploaded_file is not None:

        try:

            # Read the uploaded image safely.
            image = Image.open(uploaded_file).convert("RGB")

            st.divider()

            # Display the uploaded image and prediction action.
            image_col, action_col = st.columns(
                [1.2, 1],
                gap="large"
            )

            with image_col:

                st.subheader("Uploaded Image")

                st.image(
                    image,
                    caption="Original plant leaf image",
                    width="stretch"
                )

            with action_col:

                st.subheader("Analyze Your Leaf")

                st.write(
                    "Our deep learning model will analyze "
                    "the uploaded image."
                )

                st.write("")

                analyze_button = st.button(
                    "🔬 Analyze Leaf",
                    type="primary",
                    width="stretch",
                    disabled=not backend_connected
                )

                if analyze_button:

                    with st.spinner(
                        "Analyzing your plant leaf..."
                    ):

                        try:

                            # Prepare the image for the prediction API.
                            files = {
                                "file": (
                                    uploaded_file.name,
                                    uploaded_file.getvalue(),
                                    uploaded_file.type
                                )
                            }

                            # Send the image to FastAPI.
                            response = requests.post(
                                PREDICT_ENDPOINT,
                                files=files,
                                timeout=180
                            )

                            # Process the API response.
                            if response.status_code == 200:

                                result = response.json()

                                st.session_state[
                                    "prediction_result"
                                ] = result

                                st.success(
                                    "Prediction completed successfully!"
                                )

                            else:

                                st.error(
                                    f"Prediction failed: "
                                    f"{response.status_code}"
                                )

                                st.code(response.text)

                        except requests.exceptions.Timeout:

                            st.error(
                                "Prediction timed out. "
                                "Please try again."
                            )

                        except requests.exceptions.RequestException as error:

                            st.error(
                                f"API connection error: {error}"
                            )

        except Exception as error:

            st.error(
                f"Unable to read the uploaded image: {error}"
            )


    # ========================================================
    # 10. Display the prediction results.
    # ========================================================

    if st.session_state["prediction_result"]:

        result = st.session_state["prediction_result"]

        st.divider()

        st.markdown(
            '<div class="section-title">🌱 Prediction Results</div>',
            unsafe_allow_html=True
        )

        result_col1, result_col2 = st.columns(
            [1, 1],
            gap="large"
        )

        with result_col1:

            # Display predicted disease and confidence.
            predicted_disease = result.get(
                "predicted_disease",
                "Unknown"
            )

            confidence = result.get(
                "confidence",
                0
            )

            prediction_id = result.get(
                "prediction_id",
                "N/A"
            )

            prediction_card = (
                '<div class="prediction-card">'
                '<div class="prediction-label">'
                'PREDICTED DISEASE'
                '</div>'
                f'<div class="prediction-disease">{predicted_disease}</div>'
                '</div>'
            )

            st.markdown(
                prediction_card,
                unsafe_allow_html=True
            )


            st.metric(
                "Model Confidence",
                f"{confidence:.2f}%"
            )

            st.caption(
                f"Prediction ID: {prediction_id}"
            )

        with result_col2:

            # Display the top three model predictions.
            st.subheader("Top 3 Predictions")

            top_predictions = result.get(
                "top_predictions",
                []
            )

            if top_predictions:

                top_df = pd.DataFrame(
                    top_predictions
                )

                st.dataframe(
                    top_df,
                    width="stretch",
                    hide_index=True
                )

            else:

                st.info(
                    "Top predictions are not available."
                )


        # ====================================================
        # 11. Display Grad-CAM explainability visualization.
        # ====================================================

        st.divider()

        st.subheader("🔬 Grad-CAM Explainability")

        gradcam_image = result.get(
            "gradcam_image"
        )

        if gradcam_image:

            try:

                image_bytes = base64.b64decode(
                    gradcam_image
                )

                heatmap = Image.open(
                    BytesIO(image_bytes)
                )

                cam_col1, cam_col2 = st.columns(
                    [1, 1],
                    gap="large"
                )

                with cam_col1:

                    st.image(
                        heatmap,
                        caption="Grad-CAM visualization",
                        width="stretch"
                    )

                with cam_col2:

                    st.markdown(
                        """
                        **Understanding Grad-CAM**

                        Grad-CAM highlights image regions that
                        contributed to the model's prediction.

                        - Red and yellow: stronger activation.
                        - Green: moderate activation.
                        - Blue: weaker activation.

                        These regions explain model attention,
                        not necessarily the exact location
                        of a disease.
                        """
                    )

            except Exception as error:

                st.warning(
                    f"Could not display Grad-CAM image: {error}"
                )

        else:

            st.info(
                "Grad-CAM image is not available."
            )


        # ====================================================
        # 12. Display disease information and precautions.
        # ====================================================

        st.divider()

        st.subheader("📖 Disease Information")

        disease_info = result.get(
            "disease_information"
        )

        if disease_info:

            info_col1, info_col2 = st.columns(
                [1, 1],
                gap="large"
            )

            with info_col1:

                st.markdown("### 🌿 Crop")

                st.write(
                    disease_info.get(
                        "crop",
                        "Not available"
                    )
                )

                st.markdown("### 🦠 Disease")

                st.write(
                    disease_info.get(
                        "disease",
                        "Not available"
                    )
                )

            with info_col2:

                st.markdown("### 📌 Detection Status")

                st.write(
                    disease_info.get(
                        "status",
                        "Not available"
                    )
                )

                st.markdown("### 📝 Description")

                st.write(
                    disease_info.get(
                        "description",
                        "Not available"
                    )
                )

            # Display general precautions.
            precautions = disease_info.get(
                "precautions",
                []
            )

            if precautions:

                st.markdown("### 🛡️ General Precautions")

                for precaution in precautions:

                    st.markdown(
                        f"- {precaution}"
                    )

        else:

            st.info(
                "Disease information is not available."
            )


        # ====================================================
        # 13. Display the agricultural screening disclaimer.
        # ====================================================

        st.warning(
            "This application provides preliminary disease "
            "screening, not a definitive agricultural diagnosis. "
            "Consult an agricultural expert before making "
            "treatment decisions."
        )


# ============================================================
# 14. Build the prediction history interface.
# ============================================================

with history_tab:

    st.markdown(
        '<div class="section-title">📋 Prediction History</div>',
        unsafe_allow_html=True
    )

    st.write(
        "View previously saved plant disease predictions."
    )

    refresh_button = st.button(
        "🔄 Refresh History",
        width="content"
    )

    if refresh_button:

        if not backend_connected:

            st.error(
                "Please connect to the backend first."
            )

        else:

            try:

                # Request saved predictions from FastAPI.
                history_response = requests.get(
                    HISTORY_ENDPOINT,
                    params={"limit": 50},
                    timeout=15
                )

                if history_response.status_code == 200:

                    history_data = history_response.json()

                    st.session_state[
                        "history_data"
                    ] = history_data

                    st.success(
                        "Prediction history loaded successfully."
                    )

                else:

                    st.error(
                        f"Unable to retrieve history: "
                        f"{history_response.status_code}"
                    )

            except requests.exceptions.RequestException as error:

                st.error(
                    f"History API error: {error}"
                )


    # ========================================================
    # 15. Display saved prediction history.
    # ========================================================

    if st.session_state["history_data"] is not None:

        history_data = st.session_state["history_data"]

        if history_data:

            history_df = pd.DataFrame(
                history_data
            )

            st.dataframe(
                history_df,
                width="stretch",
                hide_index=True
            )

            st.metric(
                "Total Records Retrieved",
                len(history_data)
            )

        else:

            st.info(
                "No prediction history found."
            )

    else:

        st.info(
            "Click Refresh History to load previous predictions."
        )


# ============================================================
# 16. Display the application footer.
# ============================================================

st.divider()

st.markdown(
    '<div class="footer">'
    '<strong>Intelligent Plant Disease Detection</strong>'
    '<br><br>'
    'Powered by PyTorch | MobileNetV2 | Grad-CAM | FastAPI'
    '<br><br>'
    'AI-assisted preliminary plant disease screening'
    '</div>',
    unsafe_allow_html=True
)
