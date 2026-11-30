# Обнаружение автомобилей на аэроснимках

Модель обводит легковые автомобили, фургоны, грузовики и автобусы одним классом
`automobile` (классы 4, 5, 6 и 9 в VisDrone DET). В репозитории уже есть веса,
30 снимков, их разметка и результаты. Полный датасет и обучение для запуска не нужны.

## Запуск

Установите Python 3.12 и Git. Репозиторий приватный. Если вам прислали
приглашение, примите его на GitHub и при клонировании войдите под тем же
аккаунтом. Git автоматически скачает основную ветку `main`.

```sh
git clone https://github.com/kkochetkov05/aerial-vehicle-detection.git
cd aerial-vehicle-detection
```

**Windows (PowerShell):**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

**macOS / Linux:**

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py
```

Программа работает на CPU. Интернет нужен для клонирования и установки
зависимостей. Устанавливать или скачивать веса отдельно не нужно.

- `test/` — 30 исходных снимков; `annotations/` — разметка VisDrone.
- `yolo11s-automobiles.pt` — веса; `automobiles.json` — выбранный порог 0.35.
- `output/` — 30 снимков с рамками, `metrics.json` и `per_image.csv`.
- [`deliverables/`](deliverables/) — презентация в PPTX и PDF и сценарий выступления в DOCX.

Повторный запуск обновляет файлы в `output/`. Для своих изображений задайте
`INPUT_DIR` и `OUTPUT_DIR` в `main.py`. Если соответствующей разметки нет,
программа сохранит рамки и не будет считать метрики для этих снимков.

## Результат

На 30 демонстрационных снимках — **775 верных обнаружений** из 1013 объектов
разметки, 81 ложная рамка и 238 пропусков. F1 вырос с **69,19% до 82,93%**.
На полном тесте из 1610 снимков F1 выбранной модели — **81,52%**.
Демонстрационная выборка участвовала в разработке и не является независимым тестом.

![Пример обнаружения автомобилей](output/0000216_00520_d_0000001.jpg)

[Методика и полное сравнение](REPORT.md) ·
[Как считаются метрики](METRICS.md) ·
[Метрики 30 снимков](output/metrics.json) ·
[VisDrone DET](https://github.com/VisDrone/VisDrone2018-DET-toolkit).
