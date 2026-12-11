import argparse
import base64
from io import BytesIO
import os
from pathlib import Path

import uvicorn
from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from PIL import Image, ImageOps
from PIL.Image import open as open_image

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runs" / "settings"))


from ultralytics import YOLO


def create_app(weights):
    # Загружаем модель один раз при запуске сервера.
    model = YOLO(weights)
    app = FastAPI(title="Детектирование цветов")

    @app.get("/")
    def home():
        return FileResponse(ROOT / "templates" / "flowers.html")

    @app.post("/detect")
    def detect(photo: bytes = Body(media_type="application/octet-stream"),
               confidence: float = Query(0.25, ge=0.01, le=1)):
        # Читаем фотографию, учитывая поворот из её метаданных.
        try:
            with open_image(BytesIO(photo), formats=("JPEG", "PNG")) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
        except (OSError, ValueError, Image.DecompressionBombError):
            raise HTTPException(400, "Не удалось открыть фото. Выберите JPG или PNG.") from None

        # YOLO находит цветы, а plot() рисует рамки на фотографии.
        result = model.predict(image, conf=confidence, imgsz=320, device="cpu", verbose=False)[0]
        jpeg = BytesIO()
        # plot() возвращает BGR. Pillow сохраняет JPEG в RGB.
        Image.fromarray(result.plot()[..., ::-1]).save(jpeg, format="JPEG")
        return {"count": len(result.boxes), "image": base64.b64encode(jpeg.getvalue()).decode("ascii")}

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--student", action="store_true")
    # Для --student выбираем результат последнего обучения.
    weights = ROOT / "weights" / "demo_best.pt"
    if parser.parse_args().student:
        checkpoints = (ROOT / "runs").glob("student*/weights/best.pt")
        weights = max(checkpoints, key=lambda path: path.stat().st_mtime)
    uvicorn.run(create_app(weights), host="127.0.0.1", port=8000)
