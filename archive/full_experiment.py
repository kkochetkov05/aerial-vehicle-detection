"""Полный VisDrone DET: prepare → train → evaluate → report (без изменения main.py)."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import zipfile

import main_archive as pipeline
sys.path.insert(0, str(pipeline.ROOT / 'experiments'))
from download_subset import RemoteZipFile

ROOT = pipeline.ROOT
OUT = ROOT / 'experiments/full'
DATA = OUT / 'data'
SPLITS = {'train': 6471, 'val': 548, 'test-dev': 1610}


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def download_archive(split):
    target = OUT / 'archives' / f'VisDrone2019-DET-{split}.zip'
    target.parent.mkdir(parents=True, exist_ok=True)
    url = f'https://github.com/ultralytics/assets/releases/download/v0.0.0/{target.name}'
    if not target.exists():
        local = Path('/tmp') / target.name
        if local.exists() and zipfile.is_zipfile(local):
            shutil.copy2(local, target)
        else:
            remote = RemoteZipFile(url)
            parts = target.with_suffix('.parts')
            parts.mkdir(exist_ok=True)
            size = 4 * 1024 * 1024
            starts = list(range(0, remote.size, size))
            def get(start):
                end = min(start + size, remote.size) - 1
                part = parts / str(start)
                if not part.exists() or part.stat().st_size != end - start + 1:
                    content = remote.fetch(start, end)
                    if len(content) != end - start + 1:
                        raise ValueError('Неполный ответ сервера')
                    temp = part.with_suffix('.tmp')
                    temp.write_bytes(content)
                    temp.replace(part)
            with ThreadPoolExecutor(max_workers=8) as pool:
                for i, _ in enumerate(pool.map(get, starts), 1):
                    if i % 10 == 0:
                        print(f'Download {split}: {i}/{len(starts)} blocks', flush=True)
            temporary = target.with_suffix('.zip.tmp')
            with temporary.open('wb') as file:
                for start in starts:
                    with (parts / str(start)).open('rb') as part:
                        shutil.copyfileobj(part, file)
            with zipfile.ZipFile(temporary) as archive:
                bad = archive.testzip()
                if bad:
                    raise ValueError(f'CRC error: {bad}')
            temporary.replace(target)
    return target, url


def prepare():
    from PIL import Image
    manifest = {}
    seen_hashes, seen_sequences = {}, {}
    image_clipping = {}
    for split, expected in SPLITS.items():
        archive_path, url = download_archive(split)
        destination = DATA / split
        for kind in ('images', 'annotations', 'evaluation_annotations', 'labels'):
            (destination / kind).mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive_path) as archive:
            entries = [entry for entry in archive.infolist()
                       if '/images/' in entry.filename and entry.filename.endswith('.jpg')
                       or '/annotations/' in entry.filename and entry.filename.endswith('.txt')]
            for entry in entries:
                kind = 'images' if entry.filename.endswith('.jpg') else 'annotations'
                target = destination / kind / Path(entry.filename).name
                # ZipFile checks each extracted file's CRC. Avoid arbitrary archive paths.
                target.write_bytes(archive.read(entry))
        images = sorted(destination / 'images' / Path(entry.filename).name for entry in entries
                        if '/images/' in entry.filename and entry.filename.endswith('.jpg'))
        assert len(images) == expected, (split, len(images), expected)
        assert all((destination / 'annotations' / f'{path.stem}.txt').exists() for path in images)
        cars_total = empty = clipped = 0
        excluded_rows = []
        hashes = {}
        sequences = set()
        for path in images:
            image_clipping[path.name] = 0
            with Image.open(path) as image:
                width, height = image.size
                image.verify()
            original = destination / 'annotations' / f'{path.stem}.txt'
            cleaned = []
            for number, line in enumerate(original.read_text().splitlines(), 1):
                if not line.strip():
                    continue
                values = list(map(int, line.strip().rstrip(',').split(',')))
                if len(values) == 8 and (values[2] == 0 or values[3] == 0):
                    excluded_rows.append(dict(file=original.name, line=number, values=values))
                else:
                    cleaned.append(line)
            annotation = destination / 'evaluation_annotations' / original.name
            annotation.write_text('\n'.join(cleaned))
            cars, _ = pipeline.read_annotation(annotation)
            labels = []
            for x1, y1, x2, y2 in cars:
                box = [max(0, x1), max(0, y1), min(width, x2), min(height, y2)]
                clipped += box != [x1, y1, x2, y2]
                image_clipping[path.name] += box != [x1, y1, x2, y2]
                a, b, c, d = box
                if c <= a or d <= b:
                    raise ValueError(f'Car outside image: {path}')
                labels.append(f'0 {(a+c)/2/width:.8f} {(b+d)/2/height:.8f} {(c-a)/width:.8f} {(d-b)/height:.8f}')
            (destination / 'labels' / f'{path.stem}.txt').write_text('\n'.join(labels))
            cars_total += len(cars)
            empty += not cars
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            hashes[path.name] = digest
            sequence = path.name.split('_')[0]
            if digest in seen_hashes and seen_hashes[digest] != split:
                raise ValueError(f'Duplicate across splits: {path}')
            seen_hashes[digest] = split
            seen_sequences[sequence] = split
            sequences.add(sequence)
        manifest[split] = dict(images=len(images), cars=cars_total, empty_images=empty,
                               sequences=len(sequences), clipped_training_boxes=clipped,
                               excluded_zero_area_annotations=excluded_rows,
                               url=url, archive_sha256=hashlib.sha256(archive_path.read_bytes()).hexdigest(),
                               files=hashes)
        print(f'Prepared {split}: {len(images)} images, {cars_total} cars', flush=True)
    # Keep every sequence prefix in one split; test-dev is already disjoint.
    train_sequences = {name.split('_')[0] for name in manifest['train']['files']}
    val_sequences = {name.split('_')[0] for name in manifest['val']['files']}
    test_sequences = {name.split('_')[0] for name in manifest['test-dev']['files']}
    assert not test_sequences & (train_sequences | val_sequences)
    common = train_sequences & val_sequences
    moved = [name for name in manifest['val']['files'] if name.split('_')[0] in common]
    for name in moved:
        for kind in ('images', 'annotations', 'evaluation_annotations', 'labels'):
            filename = name if kind == 'images' else str(Path(name).with_suffix('.txt'))
            (DATA / 'val' / kind / filename).replace(DATA / 'train' / kind / filename)
        manifest['train']['files'][name] = manifest['val']['files'].pop(name)
    for split, metadata in manifest.items():
        assert {path.name for path in (DATA / split / 'images').glob('*.jpg')} == set(metadata['files'])
        metadata['source_image_count'] = SPLITS[split]
        metadata['images'] = len(metadata['files'])
        metadata['sequences'] = len({name.split('_')[0] for name in metadata['files']})
        counts = [len(pipeline.read_annotation(DATA / split / 'evaluation_annotations' / str(Path(name).with_suffix('.txt')))[0])
                  for name in metadata['files']]
        metadata['cars'] = sum(counts)
        metadata['empty_images'] = counts.count(0)
        metadata['clipped_training_boxes'] = sum(image_clipping[name] for name in metadata['files'])
    assert sum(row['images'] for row in manifest.values()) == sum(SPLITS.values())
    assert not ({name.split('_')[0] for name in manifest['val']['files']} & train_sequences)
    save_json(OUT / 'split_adjustments.json', dict(
        rule='Move official val images with a train sequence prefix into train; preserve test-dev',
        shared_prefixes=sorted(common), moved_val_to_train=moved))
    (DATA / 'cars.yaml').write_text(f'path: {DATA}\ntrain: train/images\nval: val/images\ntest: test-dev/images\nnames:\n  0: car\n')
    save_json(OUT / 'split_manifest.json', manifest)


def train():
    from ultralytics import YOLO
    if not (OUT / 'split_manifest.json').exists():
        raise FileNotFoundError('Run prepare first')
    complete = OUT / 'training_complete.json'
    if complete.exists():
        print('Training already complete', flush=True)
        return
    last = OUT / 'training/weights/last.pt'
    if last.exists():
        YOLO(str(last)).train(resume=True)
    else:
        YOLO(str(ROOT / 'yolo11s.pt')).train(
            data=str(DATA / 'cars.yaml'), epochs=12, imgsz=960, batch=4,
            device='mps', workers=0, optimizer='AdamW', lr0=0.0005,
            freeze=0, warmup_epochs=1, close_mosaic=2, degrees=45, flipud=0.5,
            seed=42, deterministic=True, patience=12, project=str(OUT),
            name='training', exist_ok=True, plots=True, amp=False, save_period=1)
    best = OUT / 'training/weights/best.pt'
    save_json(complete, dict(best_sha256=hashlib.sha256(best.read_bytes()).hexdigest()))


CONFIGS = {
    'baseline': ['baseline'],
    'previous_ensemble': ['baseline', 'previous'],
    'full_single': ['full'],
    'full_ensemble': ['baseline', 'full'],
}
WEIGHTS = {
    'baseline': ROOT / 'yolo11s.pt',
    'previous': ROOT / 'yolo11s-aerial.pt',
    'full': OUT / 'training/weights/best.pt',
}
THRESHOLDS = [.1, .15, .25, .35, .5]


def infer(split, name):
    import cv2
    import numpy as np
    from time import perf_counter
    from ultralytics import YOLO
    cache = OUT / 'predictions' / split / f'{name}.jsonl'
    cache.parent.mkdir(parents=True, exist_ok=True)
    metadata = dict(weights_sha256=hashlib.sha256(WEIGHTS[name].read_bytes()).hexdigest(),
                    split_sha256=hashlib.sha256((OUT / 'split_manifest.json').read_bytes()).hexdigest(),
                    image_size=1280, confidence=.001, nms_iou=.7, max_det=1000, device='cpu')
    meta_path = cache.with_suffix('.meta.json')
    if cache.exists():
        if json.loads(meta_path.read_text()) != metadata:
            raise ValueError(f'Cache parameters changed: {cache}')
    else:
        save_json(meta_path, metadata)
    found, times = {}, {}
    if cache.exists():
        # Recover only a partial final line after an interrupted append.
        with cache.open('rb+') as file:
            while True:
                position = file.tell()
                line = file.readline()
                if not line:
                    break
                if not line.endswith(b'\n'):
                    file.truncate(position)
                    break
                row = json.loads(line)
                found[row['image']] = row['boxes']
                times[row['image']] = row['seconds']
    paths = sorted((DATA / split / 'images').glob('*.jpg'))
    if len(found) == len(paths):
        return found, times
    model = YOLO(str(WEIGHTS[name]))
    pipeline.predict_cars(model, np.zeros((1280, 1280, 3), np.uint8), confidence=.001)
    with cache.open('a') as file:
        for index, path in enumerate(paths, 1):
            if path.name in found:
                continue
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f'Cannot read {path}')
            started = perf_counter()
            boxes = pipeline.predict_cars(model, image, image_size=1280, confidence=.001)
            seconds = perf_counter() - started
            file.write(json.dumps(dict(image=path.name, boxes=boxes, seconds=seconds)) + '\n')
            file.flush()
            found[path.name], times[path.name] = boxes, seconds
            if index % 50 == 0:
                print(f'Infer {split}/{name}: {index}/{len(paths)}', flush=True)
    return found, times


def predictions_for(config, cached):
    from time import perf_counter
    names = CONFIGS[config]
    if len(names) == 1:
        return cached[names[0]]
    predictions, times = {}, {}
    for image in cached[names[0]][0]:
        started = perf_counter()
        predictions[image] = pipeline.merge_predictions(
            cached[names[0]][0][image] + cached[names[1]][0][image])[:1000]
        times[image] = (cached[names[0]][1][image] + cached[names[1]][1][image]
                        + perf_counter() - started)
    return predictions, times


def evaluate_full():
    import csv
    import numpy as np
    from full_metrics import measure
    if not (OUT / 'training_complete.json').exists():
        raise FileNotFoundError('Training not complete')
    selected_path = OUT / 'selection.json'
    previous_seen = set(json.loads((ROOT / 'experiments/holdout_data/source.json').read_text())['images'])
    for split in ('val', 'test-dev'):
        annotations = {path.with_suffix('.jpg').name: pipeline.read_annotation(path)
                       for path in sorted((DATA / split / 'evaluation_annotations').glob('*.txt'))}
        cached = {name: infer(split, name) for name in WEIGHTS}
        selection = json.loads(selected_path.read_text()) if split == 'test-dev' else {}
        results = {}
        for config in CONFIGS:
            predictions, times = predictions_for(config, cached)
            if split == 'val':
                sweep = []
                for threshold in THRESHOLDS:
                    rows = []
                    for name, boxes in predictions.items():
                        cars, ignored = annotations[name]
                        filtered = [box for box in boxes if box[4] >= threshold]
                        rows.append(dict(image=name, predicted=len(filtered), ground_truth=len(cars),
                                         **pipeline.evaluate(filtered, cars, ignored)))
                    sweep.append(dict(confidence=threshold, **pipeline.summarize(rows)))
                # Baseline and old ensemble keep their original operating threshold.
                choice = next(row for row in sweep if row['confidence'] == .25) if config in (
                    'baseline', 'previous_ensemble') else max(sweep, key=lambda row: row['f1'])
                selection[config] = dict(confidence=choice['confidence'], validation_f1=choice['f1'])
                save_json(OUT / 'validation_sweep' / f'{config}.json', sweep)
            confidence = selection[config]['confidence']
            summary, rows, curves = measure(predictions, annotations, confidence)
            summary.update(mean_seconds=float(np.mean(list(times.values()))),
                           timing_protocol='CPU; confidence .001; image IO excluded; ensemble = summed calls + NMS')
            folder = OUT / 'evaluation' / split / config
            save_json(folder / 'metrics.json', summary)
            save_json(folder / 'pr_curve.json', curves)
            with (folder / 'per_image.csv').open('w', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            if split == 'test-dev':
                unseen = {name: boxes for name, boxes in predictions.items() if name not in previous_seen}
                unseen_summary, _, _ = measure(unseen, annotations, confidence)
                save_json(folder / 'unseen_metrics.json', unseen_summary)
            results[config] = summary
            print(f'Metrics {split}/{config}: F1={summary["f1"]:.4f}, AP50={summary["ap50"]:.4f}', flush=True)
        if split == 'val':
            winner = max(CONFIGS, key=lambda name: selection[name]['validation_f1'])
            selection['winner'] = winner
            selection['criterion'] = 'maximum F1 on complete val; thresholds fixed before test inference'
            selection['weights_sha256'] = {name: hashlib.sha256(path.read_bytes()).hexdigest()
                                          for name, path in WEIGHTS.items()}
            if selected_path.exists() and json.loads(selected_path.read_text()) != selection:
                raise ValueError('Frozen validation selection changed; use a new experiment directory')
            save_json(selected_path, selection)
        save_json(OUT / 'evaluation' / split / 'summary.json', results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['prepare', 'train', 'evaluate', 'all', 'finish'])
    stage = parser.parse_args().stage
    OUT.mkdir(parents=True, exist_ok=True)
    for variable in ('YOLO_CONFIG_DIR', 'MPLCONFIGDIR'):
        Path(os.environ[variable]).mkdir(parents=True, exist_ok=True)
    if stage in ('prepare', 'all'):
        prepare()
    if stage in ('train', 'all', 'finish'):
        train()
    if stage in ('evaluate', 'all', 'finish'):
        evaluate_full()
        from full_report import build_report
        build_report()
