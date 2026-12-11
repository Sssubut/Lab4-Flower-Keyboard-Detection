import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    # Используем локальные файлы и сохраняем настройки Ultralytics в проекте.
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runs" / "settings"))
    from ultralytics import YOLO

    # Для обучения и оценки используем один датасет и одинаковый размер входа.
    settings = dict(
        data=str(ROOT / "dataset_student" / "data.yaml"), imgsz=320,
        batch=4, device="cpu", workers=0,
        plots=False, project=str(ROOT / "runs"),
    )
    # Загружаем готовый детектор и дообучаем его на классе flower.
    model = YOLO(ROOT / "weights" / "yolo26n.pt")
    model.train(**settings, epochs=40, seed=42, mosaic=0.35, scale=0.30, name="student")

    # Берём веса, выбранные по val, и отдельно оцениваем их на test.
    best = model.trainer.best
    test = YOLO(best).val(**settings, split="test", name="test")
    print(f"\nЛучшие веса: {best}\nmAP50 на test: {test.box.map50:.3f}")
