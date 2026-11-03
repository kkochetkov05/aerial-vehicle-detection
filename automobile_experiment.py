"""Обучение автомобилей (VisDrone 4/5/6/9), затем автоматическая проверка."""
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil

import full_experiment as exp
from ultralytics import YOLO

ROOT = exp.ROOT
SOURCE = ROOT / 'experiments/full'
OUT = ROOT / 'experiments/automobiles'
DATA = OUT / 'data'


def prepare():
    from PIL import Image
    original = json.loads((SOURCE / 'split_manifest.json').read_text())
    manifest = {}
    for split, metadata in original.items():
        destination = DATA / split
        destination.mkdir(parents=True, exist_ok=True)
        for kind in ('images', 'evaluation_annotations'):
            target = destination / kind
            if not target.exists():
                if kind == 'images':
                    target.mkdir()
                    for image in (SOURCE / 'data' / split / kind).glob('*.jpg'):
                        os.link(image, target / image.name)
                else:
                    target.symlink_to(SOURCE / 'data' / split / kind, target_is_directory=True)
        labels = destination / 'labels'
        labels.mkdir(exist_ok=True)
        counts = {4: 0, 5: 0, 6: 0, 9: 0}
        empty = 0
        for name in metadata['files']:
            with Image.open(destination / 'images' / name) as image:
                width, height = image.size
            annotation = destination / 'evaluation_annotations' / str(Path(name).with_suffix('.txt'))
            cars, _ = exp.pipeline.read_annotation(annotation)
            for line in annotation.read_text().splitlines():
                fields = list(map(int, line.strip().rstrip(',').split(',')))
                if fields[4] == 1 and fields[5] in counts:
                    counts[fields[5]] += 1
            lines = []
            for x1, y1, x2, y2 in cars:
                x1, x2 = max(0,x1), min(width,x2)
                y1, y2 = max(0,y1), min(height,y2)
                assert x2>x1 and y2>y1
                lines.append(f'0 {(x1+x2)/2/width:.8f} {(y1+y2)/2/height:.8f} {(x2-x1)/width:.8f} {(y2-y1)/height:.8f}')
            (labels / annotation.name).write_text('\n'.join(lines))
            empty += not cars
        manifest[split] = dict(metadata, cars=sum(counts.values()), category_counts=counts, empty_images=empty)
        print(split,metadata['images'],counts,flush=True)
    exp.save_json(OUT / 'split_manifest.json',manifest)
    (DATA / 'automobiles.yaml').write_text(f'path: {DATA}\ntrain: train/images\nval: val/images\ntest: test-dev/images\nnames:\n  0: automobile\n')


def research():
    rows = list(csv.DictReader((SOURCE / 'training/results.csv').open()))
    history = [{key: float(row[key]) for key in ('epoch','metrics/mAP50(B)','metrics/mAP50-95(B)')} for row in rows]
    exp.save_json(OUT / 'epoch_plan.json', dict(
        evidence=history, max_epochs=20, patience=5, min_delta='Ultralytics default',
        reason='Previous 12-epoch car run still improved near its end; use 20 as a budget ceiling, validation early stopping, not a claimed optimum.',
        start='Original COCO yolo11s.pt, not passenger-car fine-tuned weights',
        test_policy='No test results used for epoch or threshold selection; test-dev has been seen in prior car-only research'))


def train():
    complete = OUT / 'training_complete.json'
    if complete.exists():
        return
    last = OUT / 'training/weights/last.pt'
    if last.exists():
        YOLO(str(last)).train(resume=True)
    else:
        model = YOLO(str(ROOT / 'yolo11s.pt'))
        def verify_targets(trainer):
            for split, dataset in [('train', trainer.train_loader.dataset), ('val', trainer.test_loader.dataset)]:
                import numpy as np
                expected=0
                for path in (DATA/split/'labels').glob('*.txt'):
                    rows=[list(map(float,line.split())) for line in path.read_text().splitlines() if line.strip()]
                    expected+=len(np.unique(np.asarray(rows,dtype=np.float32).reshape(-1,5),axis=0))
                assert sum(len(row['cls']) for row in dataset.labels)==expected, 'Wrong target labels loaded'
        model.add_callback('on_train_start', verify_targets)
        model.train(
            data=str(DATA / 'automobiles.yaml'), epochs=20, patience=5,
            imgsz=960,batch=4,device='mps',workers=0,optimizer='AdamW',lr0=.0005,
            freeze=0,warmup_epochs=1,close_mosaic=2,degrees=45,flipud=.5,
            seed=42,deterministic=True,project=str(OUT),name='training',
            exist_ok=True,plots=True,amp=False,save_period=1)
    exp.save_json(complete,dict(best_sha256=hashlib.sha256((OUT/'training/weights/best.pt').read_bytes()).hexdigest()))


def report():
    results = {split: json.loads((OUT/'evaluation'/split/'summary.json').read_text()) for split in ('val','test-dev')}
    selection = json.loads((OUT/'selection.json').read_text())
    lines=['# Автомобили: car + van + truck + bus','',
           'Один объединённый класс automobile: исходные классы VisDrone 4, 5, 6, 9.',
           'Снимки и разбиение сохранены: train=6499, val=520, test-dev=1610.',
           'Стартовые веса COCO; максимум 20 эпох, patience=5. Эпоха выбирается по mAP50–95 val, порог и вариант — по F1 val.',
           'Число 20 — ограничение бюджета по динамике предыдущего опыта, не доказанный оптимум.',
           'Test-dev уже использовался в прежнем исследовании легковых; повторный тест не полностью слепой.',
           'COCO baseline содержит car/bus/truck, отдельного van в COCO нет.',
           'Игнорируемые области учтены учебным оценщиком; при обучении не маскировались.',
           'Ключи cars в JSON означают весь объединённый целевой класс, а не только легковые.','',
           f"Выбран по val: **{selection['winner']}**.",'']
    for split, variants in results.items():
        lines += [f'## {split}','','| Вариант | Порог | P | R | F1 | AP50 | AP75 | mAP50–95 | MAE | RMSE | TP | FP | FN |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for name,m in variants.items():
            values=[name,str(m['confidence'])]+[f"{m[k]*100:.2f}%" for k in ('precision','recall','f1','ap50','ap75','map50_95')]+[f"{m[k]:.2f}" for k in ('count_mae','count_rmse')]+[str(m[k]) for k in ('tp','fp','fn')]
            lines.append('| '+' | '.join(values)+' |')
        lines.append('')
    lines += ['Все метрики, включая AR, Bias, IoU и время CPU, находятся в `evaluation/*/summary.json`.','Предсказания и времена — `predictions/`; метрики каждого снимка — `evaluation/*/*/per_image.csv`.','Прямое сравнение этих метрик с car-only некорректно: изменена целевая разметка.']
    (OUT/'REPORT.md').write_text('\n'.join(lines))
    shutil.copy2(OUT/'training/weights/best.pt',ROOT/'yolo11s-automobiles.pt')
    winner=selection['winner']
    deployment=dict(model='yolo11s.pt' if winner in ('baseline','full_ensemble') else 'yolo11s-automobiles.pt',
                    second_model='yolo11s-automobiles.pt' if winner=='full_ensemble' else None,
                    confidence=selection[winner]['confidence'])
    exp.pipeline.MODEL_PATH=ROOT/deployment['model']
    exp.pipeline.SECOND_MODEL_PATH=ROOT/deployment['second_model'] if deployment['second_model'] else None
    exp.pipeline.CONFIDENCE=deployment['confidence']
    exp.pipeline.main()
    exp.save_json(ROOT/'automobiles.json',deployment)
    print('COMPLETE:',OUT/'REPORT.md',flush=True)


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['prepare','finish','all'],default='all',nargs='?')
    stage=parser.parse_args().stage
    OUT.mkdir(parents=True,exist_ok=True)
    for variable in ('YOLO_CONFIG_DIR','MPLCONFIGDIR'):
        Path(os.environ[variable]).mkdir(parents=True,exist_ok=True)
    if stage in ('prepare','all'):
        prepare()
        research()
    if stage in ('finish','all'):
        train()
        exp.OUT,exp.DATA=OUT,DATA
        exp.CONFIGS={'baseline':['baseline'],'full_single':['full'],'full_ensemble':['baseline','full']}
        exp.WEIGHTS={'baseline':ROOT/'yolo11s.pt','full':OUT/'training/weights/best.pt'}
        exp.evaluate_full()
        report()
