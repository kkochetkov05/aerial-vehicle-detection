import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
INPUT_DIR = ROOT / "input"
OUTPUT_DIR = ROOT / "output"


def main():
    INPUT_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)
    if INPUT_DIR.samefile(OUTPUT_DIR):
        raise ValueError("Папки input и output должны быть разными.")
    image_dir = OUTPUT_DIR / "image"
    annotation_dir = OUTPUT_DIR / "annotation"
    image_dir.mkdir(exist_ok=True)
    annotation_dir.mkdir(exist_ok=True)
    if INPUT_DIR.samefile(image_dir) or INPUT_DIR.samefile(annotation_dir):
        raise ValueError("Папки с результатами должны отличаться от input.")
    images = sorted(path for path in INPUT_DIR.iterdir()
                    if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not images:
        print("Добавьте изображения JPG или PNG в папку input.")
        return

    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache" / "ultralytics"))
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
    import cv2
    from ultralytics import YOLO

    config = json.loads((ROOT / "automobiles.json").read_text(encoding="utf-8"))
    weights = ROOT / config["model"]
    if not weights.is_file():
        raise FileNotFoundError(weights)
    model = YOLO(str(weights))
    for path in images:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Не удалось прочитать {path}")
        result = model.predict(image, imgsz=1280, conf=config["confidence"], iou=0.7,
                               max_det=1000, device="cpu", verbose=False)[0]
        objects = []
        for x1, y1, x2, y2, score, category in result.boxes.data.tolist():
            objects.append({"class": result.names[int(category)], "confidence": score,
                            "bbox_xyxy": [x1, y1, x2, y2]})
            cv2.rectangle(image, (round(x1), round(y1)), (round(x2), round(y2)), (0, 220, 0), 2)
        height, width = image.shape[:2]
        annotation = {"image": path.name, "width": width, "height": height, "objects": objects}
        with TemporaryDirectory(dir=OUTPUT_DIR) as temp:
            marked = Path(temp) / path.name
            labels = Path(temp) / (path.name + ".json")
            if not cv2.imwrite(str(marked), image):
                raise OSError(f"Не удалось сохранить {path.name}")
            labels.write_text(json.dumps(annotation, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")
            marked.replace(image_dir / marked.name)
            labels.replace(annotation_dir / labels.name)
        print(f"{path.name}: {len(objects)} автомобилей")


if __name__ == "__main__":
    main()
