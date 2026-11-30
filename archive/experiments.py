"""Небольшие воспроизводимые опыты: sweep, train или holdout."""
import argparse
import csv
import json
import shutil
from pathlib import Path
from time import perf_counter

import main_archive as pipeline

ROOT = pipeline.ROOT
EXP = ROOT / 'experiments'
THRESHOLDS = [0.1, 0.15, 0.25, 0.35, 0.5]
CONFIGS = [
    dict(name='baseline', weights='yolo11s.pt', image_size=1280, tile_size=0),
    dict(name='resolution1920', weights='yolo11s.pt', image_size=1920, tile_size=0),
    dict(name='augmentation', weights='yolo11s.pt', image_size=1280, tile_size=0, augment=True),
    dict(name='tiles640', weights='yolo11s.pt', image_size=960, tile_size=640),
    dict(name='tiles960', weights='yolo11s.pt', image_size=1280, tile_size=960),
    dict(name='medium', weights='experiments/yolo11m.pt', image_size=1280, tile_size=0),
    dict(name='medium_tiles640', weights='experiments/yolo11m.pt', image_size=960, tile_size=640),
    dict(name='contrast', weights='yolo11s.pt', image_size=1280, tile_size=0, clahe=True),
]


def run(configs, image_dir, annotation_dir, destination, thresholds=THRESHOLDS):
    import cv2
    import numpy as np
    from ultralytics import YOLO
    destination.mkdir(parents=True, exist_ok=True)
    images = sorted(image_dir.glob('*.jpg'))
    if not images:
        raise ValueError(f'Нет снимков: {image_dir}')
    summaries = []
    for config in configs:
        if all((destination / f"{config['name']}_{threshold}.json").exists() for threshold in thresholds):
            summaries.extend(json.loads((destination / f"{config['name']}_{threshold}.json").read_text())['summary']
                             for threshold in thresholds)
            continue
        model = YOLO(str(ROOT / config['weights']))
        second = YOLO(str(ROOT / config['second_weights'])) if config.get('second_weights') else None
        options = {key: config[key] for key in ('image_size', 'tile_size', 'augment') if key in config}
        pipeline.predict_cars(model, np.zeros((1280, 1280, 3), dtype=np.uint8), confidence=min(thresholds), **options)
        if second is not None:
            pipeline.predict_cars(second, np.zeros((1280, 1280, 3), dtype=np.uint8), confidence=min(thresholds), **options)
        rows = {threshold: [] for threshold in thresholds}
        predictions = {}
        seconds = 0
        for index, path in enumerate(images, 1):
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f'Не читается {path}')
            cars, ignored = pipeline.read_annotation(annotation_dir / f'{path.stem}.txt')
            started = perf_counter()
            if config.get('clahe'):
                lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
                lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
                image = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
            boxes = pipeline.predict_cars(model, image, confidence=min(thresholds), **options)
            if second is not None:
                boxes = pipeline.merge_predictions(boxes + pipeline.predict_cars(
                    second, image, confidence=min(thresholds), **options))
            seconds += perf_counter() - started
            predictions[path.name] = boxes
            for threshold in thresholds:
                filtered = [box for box in boxes if box[4] >= threshold]
                rows[threshold].append(dict(image=path.name, predicted=len(filtered), ground_truth=len(cars),
                                            **pipeline.evaluate(filtered, cars, ignored)))
            if index % 10 == 0:
                print(config['name'], index, '/', len(images), flush=True)
        (destination / f"{config['name']}_predictions.json").write_text(json.dumps(predictions))
        for threshold in thresholds:
            result = dict(config, confidence=threshold, mean_seconds=seconds / len(images),
                          **pipeline.summarize(rows[threshold]))
            summaries.append(result)
            (destination / f"{config['name']}_{threshold}.json").write_text(
                json.dumps(dict(summary=result, images=rows[threshold]), indent=2))
            print(json.dumps(result), flush=True)
        (destination / 'summary.json').write_text(json.dumps(summaries, indent=2))
    (destination / 'summary.json').write_text(json.dumps(summaries, indent=2))
    keys = sorted(set().union(*(r.keys() for r in summaries)))
    with (destination / 'summary.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        writer.writerows(summaries)
    return summaries


def train(refine=False):
    import cv2
    from ultralytics import YOLO
    data = EXP / 'training_data'
    if not (data / 'source.json').exists():
        raise FileNotFoundError('Сначала скачайте подвыборку: см. experiments/download_subset.py')
    for split, images, annotations in [('train', data / 'images', data / 'annotations'),
                                        ('val', ROOT / 'test', ROOT / 'annotations')]:
        for folder in ('images', 'labels'):
            (data / 'yolo' / folder / split).mkdir(parents=True, exist_ok=True)
        for path in sorted(images.glob('*.jpg')):
            height, width = cv2.imread(str(path)).shape[:2]
            cars, _ = pipeline.read_annotation(annotations / f'{path.stem}.txt')
            lines = [f'0 {(x1+x2)/2/width} {(y1+y2)/2/height} {(x2-x1)/width} {(y2-y1)/height}'
                     for x1, y1, x2, y2 in cars]
            shutil.copy2(path, data / 'yolo/images' / split / path.name)
            (data / 'yolo/labels' / split / f'{path.stem}.txt').write_text('\n'.join(lines))
    yaml = data / 'cars.yaml'
    yaml.write_text(f'path: {data / "yolo"}\ntrain: images/train\nval: images/val\nnames:\n  0: car\n')
    weights = EXP / 'finetune/weights/best.pt' if refine else ROOT / 'yolo11s.pt'
    YOLO(str(weights)).train(
        data=str(yaml), epochs=8, imgsz=960, batch=4, device='mps', workers=0,
        optimizer='AdamW', lr0=0.0002 if refine else 0.001, freeze=0 if refine else 10,
        warmup_epochs=1, close_mosaic=2,
        degrees=45, flipud=0.5, seed=42, deterministic=True, patience=8,
        project=str(EXP), name='refine' if refine else 'finetune', exist_ok=False, plots=False, amp=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['sweep', 'train', 'refine', 'finetuned', 'refined', 'ensemble', 'holdout'])
    args = parser.parse_args()
    for variable in ('YOLO_CONFIG_DIR', 'MPLCONFIGDIR'):
        Path(pipeline.os.environ[variable]).mkdir(parents=True, exist_ok=True)
    if args.stage == 'sweep':
        run(CONFIGS, ROOT / 'test', ROOT / 'annotations', EXP / 'sweep')
    elif args.stage == 'train':
        train()
    elif args.stage == 'refine':
        train(refine=True)
    elif args.stage == 'ensemble':
        configs = [dict(name='ensemble_' + folder, weights='yolo11s.pt',
                        second_weights=f'experiments/{folder}/weights/best.pt', image_size=1280, tile_size=0)
                   for folder in ('finetune', 'refine')]
        run(configs, ROOT / 'test', ROOT / 'annotations', EXP / 'ensemble_sweep')
    elif args.stage in ('finetuned', 'refined'):
        folder = 'finetune' if args.stage == 'finetuned' else 'refine'
        configs = [dict(name=args.stage, weights=f'experiments/{folder}/weights/best.pt', image_size=1280, tile_size=0),
                   dict(name=args.stage + '_1920', weights=f'experiments/{folder}/weights/best.pt', image_size=1920, tile_size=0),
                   dict(name=args.stage + '_tiles640', weights=f'experiments/{folder}/weights/best.pt', image_size=960, tile_size=640)]
        run(configs, ROOT / 'test', ROOT / 'annotations', EXP / (args.stage + '_sweep'))
    else:
        selected = json.loads((EXP / 'selected.json').read_text())
        data = EXP / 'holdout_data'
        if not (data / 'source.json').exists():
            raise FileNotFoundError('Сначала скачайте отложенную подвыборку')
        # Настройки фиксируются до первого чтения результатов отложенной выборки.
        for config in [dict(CONFIGS[0], confidence=0.25), selected]:
            run([config], data / 'images', data / 'annotations', EXP / 'holdout' / config['name'],
                thresholds=[config['confidence']])
