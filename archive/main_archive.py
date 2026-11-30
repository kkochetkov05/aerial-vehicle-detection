"""Обнаружение автомобилей на снимках и оценка по разметке VisDrone."""

import csv
import json
import os
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent
INPUT_DIR = ROOT / "test"
OUTPUT_DIR = ROOT / "output"
ANNOTATIONS_DIR = ROOT / "annotations"
MODEL_PATH = ROOT / "yolo11s.pt"
CONFIDENCE = 0.25
IMAGE_SIZE = 1280
MATCH_IOU = 0.5
NMS_IOU = 0.7
DEVICE = "cpu"
TILE_SIZE = 0  # 0 — целый снимок; иначе целый снимок + перекрывающиеся фрагменты.
SECOND_MODEL_PATH = None  # Исходная COCO-модель до завершения нового обучения.

# Готовая конфигурация публикуется только после автоматического сравнения.
CONFIG_DIR = ROOT if (ROOT / "automobiles.json").exists() else ROOT.parent
if (CONFIG_DIR / "automobiles.json").exists():
    deployment = json.loads((CONFIG_DIR / "automobiles.json").read_text())
    MODEL_PATH = CONFIG_DIR / deployment["model"]
    SECOND_MODEL_PATH = CONFIG_DIR / deployment["second_model"] if deployment["second_model"] else None
    CONFIDENCE = deployment["confidence"]


def merge_predictions(predictions):
    import torch
    from torchvision.ops import nms
    boxes = torch.tensor(predictions, dtype=torch.float32).reshape(-1, 6)
    return boxes[nms(boxes[:, :4], boxes[:, 4], 0.5)].tolist()


def tile_starts(length, size, overlap_ratio=0.2):
    if size <= 0 or not 0 <= overlap_ratio < 1:
        raise ValueError("Некорректный размер фрагмента или перекрытие")
    last = max(0, length - size)
    return sorted(set(range(0, last + 1, max(1, round(size * (1 - overlap_ratio))))) | {last})


def predict_cars(model, image, image_size=IMAGE_SIZE, confidence=CONFIDENCE,
                 tile_size=0, augment=False):
    import torch
    from torchvision.ops import nms

    car_ids = [i for i, name in model.names.items() if name in {"car", "bus", "truck", "automobile"}]
    if not car_ids:
        raise ValueError("В модели нет классов автомобилей")
    options = dict(classes=car_ids, conf=confidence, imgsz=image_size,
                   iou=NMS_IOU, max_det=1000, device=DEVICE, verbose=False, augment=augment)
    boxes = [model.predict(image, **options)[0].boxes.data.cpu()]
    height, width = image.shape[:2]
    if tile_size and (height > tile_size or width > tile_size):
        for y in tile_starts(height, tile_size):
            for x in tile_starts(width, tile_size):
                part = image[y:y + tile_size, x:x + tile_size]
                found = model.predict(part, **options)[0].boxes.data.cpu().clone()
                found[:, [0, 2]] += x
                found[:, [1, 3]] += y
                boxes.append(found)
        merged = torch.cat(boxes)
        # Одна машина может попасть в несколько окон и в исходный снимок.
        return merged[nms(merged[:, :4], merged[:, 4], 0.5)].tolist()
    return boxes[0].tolist()

# Кэши остаются в проекте, в том числе при запуске из другой папки.
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT.parent / ".cache" / "ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT.parent / ".cache" / "matplotlib"))


def read_annotation(path):
    """Исходные id VisDrone: 4/5/6/9 = автомобили; 0 или score=0 = игнорируемая область."""
    cars, ignored = [], []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            x, y, w, h, score, category, truncation, occlusion = map(
                int, line.strip().rstrip(",").split(",")
            )
            if w <= 0 or h <= 0 or score not in (0, 1) or not 0 <= category <= 11:
                raise ValueError("некорректные размеры, score или класс")
        except ValueError as error:
            raise ValueError(f"{path}, строка {number}: {error}") from error
        box = [x, y, x + w, y + h]
        if score == 0 or category == 0:
            ignored.append(box)
        elif category in {4, 5, 6, 9}:
            cars.append(box)
    return cars, ignored


def overlap(a, b, prediction_area=False):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    denominator = area_a if prediction_area else area_a + area_b - intersection
    return intersection / denominator if denominator else 0.0


def evaluate(predictions, cars, ignored, threshold=MATCH_IOU):
    """predictions: [x1, y1, x2, y2, confidence]; соответствия один к одному."""
    matched = set()
    tp = fp = skipped = 0
    for prediction in sorted(predictions, key=lambda p: p[4], reverse=True):
        candidates = [(overlap(prediction, box), i) for i, box in enumerate(cars)
                      if i not in matched]
        best_iou, index = max(candidates, default=(0.0, -1))
        if index >= 0 and best_iou >= threshold:
            matched.add(index)
            tp += 1
        # shortcut: учебный протокол по отдельным ignore-рамкам; для сравнения
        # с публикациями заменить оценку официальным VisDrone toolkit.
        elif any(overlap(prediction, box, prediction_area=True) >= 0.5 for box in ignored):
            skipped += 1
        else:
            fp += 1
    return {"tp": tp, "fp": fp, "fn": len(cars) - tp, "ignored_predictions": skipped}


def summarize(rows):
    evaluated = [row for row in rows if row["ground_truth"] is not None]
    if not evaluated:
        return None
    tp, fp, fn = (sum(row[key] for row in evaluated) for key in ("tp", "fp", "fn"))
    return {
        "evaluated_images": len(evaluated),
        "ground_truth_cars": tp + fn,
        "evaluated_predictions": tp + fp,
        "tp": tp, "fp": fp, "fn": fn,
        "ignored_predictions": sum(row["ignored_predictions"] for row in evaluated),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "count_mae": sum(abs(row["predicted"] - row["ignored_predictions"]
                             - row["ground_truth"]) for row in evaluated) / len(evaluated),
    }


def main():
    for variable in ("YOLO_CONFIG_DIR", "MPLCONFIGDIR"):
        Path(os.environ[variable]).mkdir(parents=True, exist_ok=True)
    import cv2
    import numpy as np
    import ultralytics
    from ultralytics import YOLO

    if INPUT_DIR.resolve() == OUTPUT_DIR.resolve():
        raise ValueError("INPUT_DIR и OUTPUT_DIR должны быть разными: исходники нельзя перезаписывать.")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Нет весов модели: {MODEL_PATH}")
    if SECOND_MODEL_PATH is not None and not SECOND_MODEL_PATH.is_file():
        raise FileNotFoundError(f"Нет весов второй модели: {SECOND_MODEL_PATH}")
    images = sorted(p for p in INPUT_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not images:
        raise ValueError(f"В {INPUT_DIR} нет JPG/PNG изображений.")
    annotations = {}
    for path in images:
        annotation = ANNOTATIONS_DIR / f"{path.stem}.txt"
        annotations[path.name] = read_annotation(annotation) if annotation.exists() else None
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(MODEL_PATH))
    second_model = YOLO(str(SECOND_MODEL_PATH)) if SECOND_MODEL_PATH is not None else None
    # Первый вызов включает инициализацию; прогреваем отдельно от измерений.
    predict_cars(model, np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8))
    if second_model is not None:
        predict_cars(second_model, np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8))
    rows = []
    for number, path in enumerate(images, 1):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Не удалось прочитать изображение: {path}")
        started = perf_counter()
        predictions = predict_cars(model, image, IMAGE_SIZE, CONFIDENCE, TILE_SIZE)
        if second_model is not None:
            predictions = merge_predictions(predictions + predict_cars(
                second_model, image, IMAGE_SIZE, CONFIDENCE, TILE_SIZE))
        elapsed = perf_counter() - started
        row = {"image": path.name, "predicted": len(predictions), "ground_truth": None,
               "tp": None, "fp": None, "fn": None, "ignored_predictions": None,
               "prediction_seconds": round(elapsed, 4)}
        if annotations[path.name] is not None:
            cars, ignored = annotations[path.name]
            row.update(ground_truth=len(cars), **evaluate(predictions, cars, ignored))
        rows.append(row)
        plotted = image.copy()
        for x1, y1, x2, y2, score, category in predictions:
            cv2.rectangle(plotted, (round(x1), round(y1)), (round(x2), round(y2)), (0, 220, 0), 2)
        cv2.putText(plotted, f"automobile: {len(predictions)} | conf >= {CONFIDENCE}",
                    (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(plotted, f"automobile: {len(predictions)} | conf >= {CONFIDENCE}",
                    (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        if not cv2.imwrite(str(OUTPUT_DIR / path.name), plotted):
            raise OSError(f"Не удалось сохранить {OUTPUT_DIR / path.name}")
        print(f"[{number:02}/{len(images)}] {path.name}: найдено {len(predictions)}, "
              f"в разметке {row['ground_truth']}, {elapsed:.2f} с", flush=True)

    report = {
        "model": MODEL_PATH.name, "ultralytics": ultralytics.__version__,
        "second_model": SECOND_MODEL_PATH.name if SECOND_MODEL_PATH is not None else None,
        "dataset": str(INPUT_DIR.resolve()), "images": len(images),
        "confidence": CONFIDENCE, "image_size": IMAGE_SIZE, "match_iou": MATCH_IOU,
        "nms_iou": NMS_IOU, "max_det": 1000, "device": DEVICE,
        "tile_size": TILE_SIZE, "tile_overlap": 0.2, "merge_iou": 0.5,
        "protocol": "automobiles (VisDrone 4,5,6,9); confidence-ordered one-to-one IoU matching; unmatched "
                    "predictions with >=50% area in an ignore box excluded; not official VisDrone evaluation",
        "mean_prediction_seconds": sum(r["prediction_seconds"] for r in rows) / len(rows),
        "metrics": summarize(rows),
    }
    with (OUTPUT_DIR / "per_image.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                             encoding="utf-8")
    print("\n" + json.dumps(report, ensure_ascii=False, indent=2))
    missing = sum(row["ground_truth"] is None for row in rows)
    if missing:
        print(f"ВНИМАНИЕ: у {missing} снимков нет разметки; они не включены в метрики.")
    print(f"\nРезультаты: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
