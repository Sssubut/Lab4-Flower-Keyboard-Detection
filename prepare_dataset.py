from pathlib import Path
from shutil import copy2, copytree, ignore_patterns
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    photos = sorted((ROOT / "practice_images").glob("*.jpg"))
    # Читаем из ZIP одноимённый .txt для каждого фото.
    with ZipFile(ROOT / "student_labels.zip") as archive:
        if archive.read("classes.txt").decode("utf-8-sig").split() != ["flower"]:
            raise ValueError("В Tuliq должен быть один класс с именем flower.")
        labels = {photo.stem: archive.read(f"{photo.stem}.txt") for photo in photos}

    # Копируем готовые выборки и добавляем новые фото только в train.
    target = ROOT / "dataset_student"
    copytree(ROOT / "dataset", target, dirs_exist_ok=True, ignore=ignore_patterns("*.cache"))
    # При повторной разметке YOLO должна прочитать свежие метки.
    (target / "labels" / "train.cache").unlink(missing_ok=True)
    for photo in photos:
        copy2(photo, target / "images" / "train")
        (target / "labels" / "train" / f"{photo.stem}.txt").write_bytes(labels[photo.stem])
    print(f"В train добавлено фото: {len(photos)}")
