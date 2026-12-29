import io
import os
import secrets
import warnings
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel
from torchvision import transforms

from fashion_model import CLASS_NAMES, REJECT_CLASS_INDEX, FashionCNN
from fashion_preprocessing import preprocess_image


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DEFAULT_CHECKPOINT_PATH = (
    Path(__file__).resolve().parent.parent / "TASK2" / "checkpoints" / "best_model.pth"
)
CHECKPOINT_PATH = Path(os.getenv("MODEL_PATH", str(DEFAULT_CHECKPOINT_PATH)))
API_KEY = os.getenv("API_KEY", "")
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
tensor_transform = transforms.ToTensor()
model: FashionCNN | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global model

    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {CHECKPOINT_PATH}")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True,
    )
    model = FashionCNN().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print("FashionMNIST model loaded successfully.")

    yield

    model = None


app = FastAPI(
    title="FashionMNIST Prediction API",
    description="Upload a clothing image to predict its category.",
    lifespan=lifespan,
)


class PredictionResponse(BaseModel):
    label: str
    confidence: float
    accepted: bool


def verify_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> None:
    if not API_KEY:
        raise HTTPException(
            status_code=503,
            detail="Prediction API key is not configured.",
        )
    if x_api_key is None or not secrets.compare_digest(
        x_api_key.encode("utf-8"),
        API_KEY.encode("utf-8"),
    ):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


@app.get("/health")
def health() -> dict[str, str]:
    if not API_KEY:
        raise HTTPException(
            status_code=503,
            detail="Prediction API key is not configured.",
        )
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    return {"status": "ok"}


def _image_tensor(contents: bytes) -> torch.Tensor:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(contents)) as image:
                if image.width * image.height > MAX_IMAGE_PIXELS:
                    raise HTTPException(
                        status_code=413,
                        detail="Image exceeds the maximum pixel limit.",
                    )
                image.verify()

            with Image.open(io.BytesIO(contents)) as image:
                if image.width * image.height > MAX_IMAGE_PIXELS:
                    raise HTTPException(
                        status_code=413,
                        detail="Image exceeds the maximum pixel limit.",
                    )
                prepared_image = preprocess_image(image)

    except HTTPException:
        raise
    except (Image.DecompressionBombWarning, Image.DecompressionBombError) as error:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds the maximum pixel limit.",
        ) from error
    except (SyntaxError, UnidentifiedImageError, OSError, ValueError) as error:
        raise HTTPException(status_code=400, detail="Invalid image file.") from error

    return tensor_transform(prepared_image).unsqueeze(0).to(device)


@app.post(
    "/predict",
    response_model=PredictionResponse,
    dependencies=[Depends(verify_api_key)],
)
def predict(file: UploadFile = File(...)) -> PredictionResponse:
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Uploaded file must be an image.",
        )

    try:
        contents = file.file.read(MAX_UPLOAD_BYTES + 1)
    finally:
        file.file.close()

    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Uploaded file exceeds the maximum size.",
        )

    image_tensor = _image_tensor(contents)
    with torch.inference_mode():
        logits = model(image_tensor)
        probabilities = torch.softmax(logits, dim=1)
        confidence, predicted_class = torch.max(probabilities, dim=1)

    class_index = int(predicted_class.item())
    return PredictionResponse(
        label=CLASS_NAMES[class_index],
        confidence=round(float(confidence.item()), 4),
        accepted=class_index != REJECT_CLASS_INDEX,
    )
