from pathlib import Path
from ultralytics import YOLO
from PIL import Image

ROOT = Path(__file__).resolve().parent
model = YOLO(ROOT / "weights" / "yolo26n.pt")

keyboard_ids = [
    i for i, name in model.names.items()
    if name.lower() == "keyboard"
]

if not keyboard_ids:
    raise ValueError("Класс keyboard не найден")

images = ROOT / "keyboards"
labels = ROOT / "keyboard_auto_labels"
preview = ROOT / "keyboard_auto_preview"

labels.mkdir(exist_ok=True)
preview.mkdir(exist_ok=True)

files = [
    p for p in images.iterdir()
    if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
]

detected = 0

for image in files:
    result = model.predict(
        source=str(image),
        conf=0.25,
        imgsz=640,
        classes=keyboard_ids,
        verbose=False
    )[0]

    lines = []

    for box in result.boxes:
        x, y, w, h = box.xywhn[0].tolist()
        lines.append(f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}")

    if lines:
        detected += 1

    (labels / f"{image.stem}.txt").write_text(
        "\n".join(lines), encoding="utf-8"
    )

    Image.fromarray(result.plot()[:, :, ::-1]).save(
        preview / image.name
    )

print(f"Всего фотографий: {len(files)}")
print(f"Клавиатуры найдены на: {detected}")
print(f"Разметка сохранена: {labels}")
print(f"Фотографии для проверки: {preview}")
