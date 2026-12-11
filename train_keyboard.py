import os
import random
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "keyboard_dataset"

with zipfile.ZipFile(ROOT / "keyboard_labels.zip") as z:
    classes = [x.strip() for x in z.read("classes.txt").decode("utf-8-sig").splitlines() if x.strip()]
    if classes != ["keyboard"]:
        raise ValueError(f"Неверные классы: {classes}")

    old_labels = {
        Path(n).stem: z.read(n).decode("utf-8-sig")
        for n in z.namelist()
        if n.lower().endswith(".txt") and Path(n).name.lower() != "classes.txt"
    }

old_images = list((ROOT / "keyboard_images").glob("*"))
old_images = [p for p in old_images if p.suffix.lower() in [".jpg", ".jpeg", ".png"]]

new_images = list((ROOT / "keyboards").glob("*"))
new_images = [p for p in new_images if p.suffix.lower() in [".jpg", ".jpeg", ".png"]]

items = []

for image in old_images:
    if image.stem not in old_labels:
        raise ValueError(f"Нет старой разметки: {image.name}")
    items.append((image, old_labels[image.stem], "old_"))

skipped = 0

for image in new_images:
    label = ROOT / "keyboard_auto_labels" / f"{image.stem}.txt"

    if not label.exists():
        raise ValueError(f"Нет автоматической разметки: {image.name}")

    content = label.read_text(encoding="utf-8-sig")

    if content.strip():
        items.append((image, content, "new_"))
    else:
        skipped += 1

random.Random(42).shuffle(items)

if DATA.exists():
    shutil.rmtree(DATA)

n_test = max(1, round(len(items) * 0.1))
n_val = max(1, round(len(items) * 0.1))

splits = {
    "test": items[:n_test],
    "val": items[n_test:n_test + n_val],
    "train": items[n_test + n_val:]
}

for split, files in splits.items():
    img_dir = DATA / "images" / split
    lbl_dir = DATA / "labels" / split
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)

    for image, label, prefix in files:
        name = prefix + image.stem
        shutil.copy2(image, img_dir / (name + image.suffix.lower()))
        (lbl_dir / (name + ".txt")).write_text(label, encoding="utf-8")

(DATA / "data.yaml").write_text(
    f"path: '{DATA.as_posix()}'\n"
    "train: images/train\n"
    "val: images/val\n"
    "test: images/test\n"
    "names:\n"
    "  0: keyboard\n",
    encoding="utf-8"
)

print("Датасет подготовлен.")
print("Общее количество:", len(items))
print("Пропущено без рамок:", skipped)
print("Train:", len(splits["train"]))
print("Val:", len(splits["val"]))
print("Test:", len(splits["test"]))

os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runs_keyboard" / "settings"))

from ultralytics import YOLO

model = YOLO(ROOT / "weights" / "yolo26n.pt")

model.train(
    data=str(DATA / "data.yaml"),
    epochs=40,
    imgsz=320,
    batch=4,
    device="cpu",
    workers=0,
    plots=False,
    project=str(ROOT / "runs_keyboard"),
    name="keyboard",
    seed=42,
    mosaic=0.35,
    scale=0.30
)

best = ROOT / "runs_keyboard" / "keyboard" / "weights" / "best.pt"

test = YOLO(str(best)).val(
    data=str(DATA / "data.yaml"),
    split="test",
    imgsz=320,
    device="cpu",
    workers=0,
    plots=False
)

print("\nЛучшая модель:", best)
print(f"mAP50 на test: {test.box.map50:.3f}")
