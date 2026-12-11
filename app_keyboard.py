import argparse
import base64
import os
from io import BytesIO
from pathlib import Path

import uvicorn
from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent

os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runs_keyboard" / "settings"))

from ultralytics import YOLO


def create_app(weights):
    model = YOLO(weights)
    app = FastAPI(title="Детектирование клавиатур")

    @app.get("/")
    def home():
        return FileResponse(ROOT / "templates" / "keyboard.html")

    @app.post("/detect")
    def detect(
        photo: bytes = Body(media_type="application/octet-stream"),
        confidence: float = Query(0.25, ge=0.01, le=1)
    ):
        try:
            with Image.open(BytesIO(photo)) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
        except (OSError, ValueError, Image.DecompressionBombError):
            raise HTTPException(
                400, "Не удалось открыть фото. Выберите JPG или PNG."
            ) from None

        result = model.predict(
            image,
            conf=confidence,
            imgsz=320,
            device="cpu",
            verbose=False
        )[0]

        jpeg = BytesIO()
        Image.fromarray(result.plot()[:, :, ::-1]).save(jpeg, format="JPEG")

        return {
            "count": len(result.boxes),
            "image": base64.b64encode(jpeg.getvalue()).decode("ascii")
        }

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--weights",
        default=str(ROOT / "weights" / "keyboard_best.pt")
    )
    args = parser.parse_args()

    weights = Path(args.weights)

    if not weights.exists():
        raise FileNotFoundError(f"Модель не найдена: {weights}")

    uvicorn.run(create_app(weights), host="127.0.0.1", port=8001)

