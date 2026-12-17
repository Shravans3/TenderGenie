
# TASK 3: Serve FashionMNIST CNN model using FastAPI

# 1. Import required libraries
import io
import os
from pathlib import Path
from contextlib import asynccontextmanager

import torch
import torch.nn as nn

from PIL import Image, UnidentifiedImageError
from torchvision import transforms

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel


# 2. Configure device and model path
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Find the model checkpoint saved in TASK2
CHECKPOINT_PATH = Path(
    os.getenv("MODEL_PATH", "/models/best_model.pth")
)


# 3. Define the same CNN architecture used in Task 2
class FashionCNN(nn.Module):

    def __init__(self):
        super().__init__()

        # CNN feature extraction layers
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        # Classification layers
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# 4. FashionMNIST class names
class_names = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]


# 5. Transform uploaded images into model input format
transform = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.ToTensor()
])


# 6. Create a variable to store the loaded model
model = None


# 7. Load model once when the API starts
@asynccontextmanager
async def lifespan(app: FastAPI):
    global model

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {CHECKPOINT_PATH}"
        )

    # Create the model
    model = FashionCNN().to(device)

    # Load trained weights
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    # Set model to evaluation mode
    model.eval()

    print("FashionMNIST model loaded successfully!")

    yield

    # Clear model when API shuts down
    model = None


# 8. Create FastAPI application
app = FastAPI(
    title="FashionMNIST Prediction API",
    description="Upload a clothing image to predict its category.",
    lifespan=lifespan
)


# 9. Define response format using Pydantic
class PredictionResponse(BaseModel):
    label: str
    confidence: float


# 10. Create POST endpoint for image prediction
@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded."
        )

    # Check whether the uploaded file is an image
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Uploaded file must be an image."
        )

    # Read uploaded image data
    contents = await file.read()
    await file.close()

    try:
        # Verify that the uploaded file is a valid image
        image = Image.open(io.BytesIO(contents))
        image.verify()

        # Reopen image and convert it to grayscale
        image = Image.open(io.BytesIO(contents)).convert("L")

    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(
            status_code=400,
            detail="Invalid image file."
        )

    # Apply transformations and add batch dimension
    image_tensor = transform(image).unsqueeze(0).to(device)

    # Generate prediction without calculating gradients
    with torch.no_grad():
        outputs = model(image_tensor)

        # Convert model outputs into probabilities
        probabilities = torch.softmax(outputs, dim=1)

        # Find the class with the highest probability
        confidence, predicted_class = torch.max(
            probabilities, dim=1
        )

    # Get predicted label and confidence
    label = class_names[predicted_class.item()]
    confidence_value = confidence.item()

    # Return prediction as JSON
    return {
        "label": label,
        "confidence": round(confidence_value, 4)
    }
