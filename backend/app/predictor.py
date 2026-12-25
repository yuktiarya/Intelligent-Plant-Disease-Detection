
# Handle image preprocessing, disease prediction, confidence calculation, and Grad-CAM generation.

import io
import base64

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image

from app.gradcam import GradCAM


class PlantDiseasePredictor:

    def __init__(self, model_loader):

        # Get the trained model and configuration from ModelLoader.
        self.model_loader = model_loader

        self.model = model_loader.model
        self.device = model_loader.device
        self.transform = model_loader.transform

        self.idx_to_class = model_loader.idx_to_class

        # Select the final convolutional feature layer for Grad-CAM.
        target_layer = self.model.features[-1]

        self.gradcam = GradCAM(
            self.model,
            target_layer
        )

    def create_gradcam_image(self, original_image, heatmap):

        # Resize the original image to match the heatmap dimensions.
        original_image = original_image.resize((224, 224))

        original_array = np.array(original_image)

        # Convert the normalized heatmap into an 8-bit image.
        heatmap_uint8 = np.uint8(heatmap * 255)

        # Apply a color map to make important regions visible.
        colored_heatmap = cv2.applyColorMap(
            heatmap_uint8,
            cv2.COLORMAP_JET
        )

        # Convert the heatmap from BGR to RGB.
        colored_heatmap = cv2.cvtColor(
            colored_heatmap,
            cv2.COLOR_BGR2RGB
        )

        # Blend the original image with the heatmap.
        overlay = cv2.addWeighted(
            original_array,
            0.6,
            colored_heatmap,
            0.4,
            0
        )

        # Convert the combined image into a PIL image.
        overlay_image = Image.fromarray(overlay)

        # Save the image into an in-memory buffer.
        buffer = io.BytesIO()

        overlay_image.save(
            buffer,
            format="PNG"
        )

        # Encode the PNG image into a Base64 string.
        encoded_image = base64.b64encode(
            buffer.getvalue()
        ).decode("utf-8")

        return encoded_image

    def predict(self, image):

        # Convert the uploaded image into RGB format.
        original_image = image.convert("RGB")

        # Apply the model's preprocessing transformations.
        input_tensor = self.transform(
            original_image
        ).unsqueeze(0).to(self.device)

        # Enable gradients because Grad-CAM requires backpropagation.
        with torch.enable_grad():

            # Pass the image through the trained model.
            outputs = self.model(input_tensor)

            # Convert model logits into class probabilities.
            probabilities = F.softmax(
                outputs.detach(),
                dim=1
            )

            # Get the top three predicted classes.
            top_probabilities, top_indices = torch.topk(
                probabilities,
                k=min(3, len(self.idx_to_class)),
                dim=1
            )

            # Get the class index with the highest probability.
            predicted_index = top_indices[0][0].item()

            # Convert the predicted index into a disease name.
            predicted_class = self.idx_to_class[
                predicted_index
            ]

            # Calculate the prediction confidence.
            confidence = (
                top_probabilities[0][0].item() * 100
            )

            # Generate Grad-CAM for the predicted disease class.
            heatmap = self.gradcam.generate(
                input_tensor,
                predicted_index
            )

        # Prepare the top three predictions for the API response.
        top_predictions = []

        for probability, index in zip(
            top_probabilities[0],
            top_indices[0]
        ):

            top_predictions.append({

                "disease": self.idx_to_class[
                    index.item()
                ],

                "confidence": round(
                    probability.item() * 100,
                    2
                )
            })

        # Generate the Base64 Grad-CAM visualization.
        gradcam_image = self.create_gradcam_image(
            original_image,
            heatmap
        )

        # Return all prediction results.
        return {

            "predicted_disease": predicted_class,

            "confidence": round(
                confidence,
                2
            ),

            "top_predictions": top_predictions,

            "gradcam_image": gradcam_image
        }
