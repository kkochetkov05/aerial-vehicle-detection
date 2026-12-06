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

Положите свои снимки JPG или PNG в папку `input/`. Для пробного запуска можно
скопировать любой снимок из `archive/test/`.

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

Для каждого снимка программа сохраняет изображение с рамками в `output/image/`
и JSON с предсказаниями в `output/annotation/`. Для `street.jpg` получатся
`output/image/street.jpg` и `output/annotation/street.jpg.json`. В JSON записаны имя
и размеры изображения и список `objects`.
Каждый объект содержит класс, уверенность и рамку `bbox_xyxy` в пикселях
(левый верхний и правый нижний углы, начало координат в левом верхнем углу).
Если машин нет, список пуст. При повторном запуске одноимённые результаты обновляются.

Веса и порог уверенности 0,35 задаёт `automobiles.json`.
Презентация и сценарий находятся в [deliverables/](deliverables/).

## Архив эксперимента

Прежняя программа с расчётом метрик находится в `archive/main_archive.py`.
Из корня проекта запустите `.venv/bin/python archive/main_archive.py`
(в PowerShell — `.\.venv\Scripts\python.exe archive/main_archive.py`).
Она читает `archive/test/` и `archive/annotations/` и обновляет `archive/output/`.

## Результат

На 30 демонстрационных снимках — **775 верных обнаружений** из 1013 объектов
разметки, 81 ложная рамка и 238 пропусков. F1 вырос с **69,19% до 82,93%**.
На полном тесте из 1610 снимков F1 выбранной модели — **81,52%**.
Демонстрационная выборка участвовала в разработке и не является независимым тестом.

![Пример обнаружения автомобилей](archive/output/0000216_00520_d_0000001.jpg)

[Методика и полное сравнение](archive/REPORT.md) ·
[Как считаются метрики](archive/METRICS.md) ·
[Метрики 30 снимков](archive/output/metrics.json) ·
[VisDrone DET](https://github.com/VisDrone/VisDrone2018-DET-toolkit).
