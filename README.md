# Лабораторная работа 4. Детектирование цветов

## 1. Разметьте фотографии

1. Откройте `tools/tuliq-image-annotator/index.html`. Нажмите **Add a folder** и выберите `practice_images`.
2. Добавьте класс `flower` через **Add a class → Add**. Инструментом **▭** обведите головку каждого цветка отдельной рамкой. Два фото `practice_bg_*.jpg` оставьте без рамок.
3. До закрытия вкладки выберите **YOLO (.txt)** и нажмите **Export**. Сохраните архив как `student_labels.zip` рядом с `prepare_dataset.py`.

## 2. Откройте проект в PyCharm

Выберите готовое окружение Python 3.11. Если его нет и установка пакетов разрешена, выполните в PowerShell из папки проекта такой набор команд.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Выберите `.venv\Scripts\python.exe` как интерпретатор. Выполняйте следующие команды в терминале PyCharm с активным окружением.

## 3. Проверка готового примера

```powershell
python app_flowers.py
```

Проверьте готовый детектор на фото цветов и фона из `dataset/images/test`. Затем остановите сервер клавишами **Ctrl+C**. [Открыть детектор](http://127.0.0.1:8000)

## 4. Дообучите YOLO26n

```powershell
python prepare_dataset.py
python train_flowers.py
```

К 23 готовым обучающим фото добавятся 8 ваших. Запишите `mAP50` на `test` из консоли.

## 5. Проверьте свой детектор

```powershell
python app_flowers.py --student
```

Проверьте три фото из `dataset/images/test` — с одним цветком, с несколькими и фон. На одном фото сравните пороги 0,25 и 0,50. [Открыть детектор](http://127.0.0.1:8000)

**Что сдать** — `student_labels.zip`, `mAP50` на `test`, три результата из браузера и 2–3 предложения о пропущенных цветках и лишних рамках при смене порога.
