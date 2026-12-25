
# Load the trained MobileNetV2 model and prepare it for image prediction.

from pathlib import Path

import torch
import torch.nn as nn

from torchvision import transforms
from torchvision.models import mobilenet_v2


# Get the root directory of the project.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Locate the trained MobileNetV2 checkpoint.
MODEL_PATH = PROJECT_ROOT / "models" / "best_mobilenetv2.pth"


class ModelLoader:

    def __init__(self, checkpoint_path: Path = MODEL_PATH):

        # Select GPU if CUDA is available; otherwise use CPU.
        self.device = torch.device("cpu")
        self.checkpoint_path = Path(checkpoint_path)

        self.model = None
        self.class_to_idx = None
        self.idx_to_class = None
        self.checkpoint = None

        # Apply the same preprocessing used during model evaluation.
        self.transform = transforms.Compose([

            transforms.Resize((224, 224)),

            transforms.ToTensor(),

            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def load_model(self):

        # Check whether the trained model checkpoint exists.
        if not self.checkpoint_path.exists():

            raise FileNotFoundError(
                f"Model checkpoint not found: {self.checkpoint_path}"
            )

        print("Loading MobileNetV2 checkpoint...")

        # Load the saved model checkpoint.
        self.checkpoint = torch.load(
            self.checkpoint_path,
            map_location=self.device,
            weights_only=True
        )

        # Restore the class-to-index mapping.
        self.class_to_idx = self.checkpoint["class_to_idx"]

        # Create an index-to-class mapping.
        self.idx_to_class = {
            index: class_name
            for class_name, index in self.class_to_idx.items()
        }

        # Calculate the number of output classes.
        num_classes = len(self.class_to_idx)

        # Initialize MobileNetV2 architecture without downloading weights.
        self.model = mobilenet_v2(weights=None)

        # Replace the original classifier with our trained 38-class classifier.
        self.model.classifier = nn.Sequential(

            nn.Dropout(0.2),

            nn.Linear(
                self.model.last_channel,
                num_classes
            )
        )

        # Load the trained parameters into the model.
        self.model.load_state_dict(
            self.checkpoint["model_state_dict"]
        )

        # Move the model to the selected device.
        self.model = self.model.to(self.device)

        # Set the model to evaluation mode.
        self.model.eval()

        print("\nMobileNetV2 loaded successfully!")

        print("Device:", self.device)

        print("Number of classes:", num_classes)

        print("Checkpoint:", self.checkpoint_path)

        return self.model
