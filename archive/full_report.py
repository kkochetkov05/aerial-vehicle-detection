"""Собрать отчёт только из завершённых результатов полного эксперимента."""
import csv
import json
from pathlib import Path

from full_experiment import OUT, ROOT, CONFIGS

LABELS = {'baseline': 'Исходная YOLO11s', 'previous_ensemble': 'Прежний ансамбль (400)',
          'full_single': 'Дообучение на полном train', 'full_ensemble': 'Новый ансамбль'}


def build_report():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    manifest = json.loads((OUT / 'split_manifest.json').read_text())
    selection = json.loads((OUT / 'selection.json').read_text())
    val = json.loads((OUT / 'evaluation/val/summary.json').read_text())
    test = json.loads((OUT / 'evaluation/test-dev/summary.json').read_text())
    unseen = {name: json.loads((OUT / 'evaluation/test-dev' / name / 'unseen_metrics.json').read_text())
              for name in CONFIGS}
    with (OUT / 'training/results.csv').open() as file:
        history = list(csv.DictReader(file))
    best_epoch = max(history, key=lambda row: float(row['metrics/mAP50-95(B)']))['epoch']
    lines = ['# Полный VisDrone DET: обучение и тестирование', '',
             'Этот отчёт создан из сохранённых результатов, а не из ожидаемых значений. '
             'Предварительный поиск подходов описан в [основном отчёте](../../REPORT.md).', '',
             '## Данные и разделение', '',
             '| Набор | Снимки | Машины car | Без машин | Префиксы последовательностей |',
             '|---|---:|---:|---:|---:|']
    for split, row in manifest.items():
        lines.append(f"| {split} | {row['images']} | {row['cars']} | {row['empty_images']} | {row['sequences']} |")
    lines += ['', 'За основу взято официальное разделение. Из-за 24 общих префиксов 28 снимков val перенесены в train. Все снимки включены, '
              'в том числе отрицательные. Проверено отсутствие побайтовых дубликатов и общих '
              'префиксов последовательностей между наборами. Это не исключает похожие места съёмки.', '',
              'В `split_manifest.json` сохранены списки изображений, SHA-256 файлов и архивов, '
              'адреса источников. Исходные аннотации лежат рядом с изображениями. '
              'Метки YOLO содержат только score=1, class=4 (car); другие классы не являются целью. '
              'Выходящие за границу координаты при обучении обрезаются по размеру изображения. '
              'В оценке используются исходные координаты из `evaluation_annotations`; '
              'нулевые по площади рамки исключены. Оригиналы находятся в `annotations`.', '',
              '## Обучение и выбор варианта', '',
              'Старт — исходная YOLO11s COCO, без наследования весов опыта на 400 снимках. '
              '12 эпох, 960 пикселей, batch=4, AdamW, lr0=0.0005, freeze=0, '
              'warmup=1, close_mosaic=2, degrees=45, flipud=0.5, seed=42, MPS, amp=False. '
              'Полные параметры: `training/args.yaml`; ход: `training/results.csv`.', '',
              f'Завершено эпох: **{len(history)}**. Лучшее значение mAP50–95 тренера — на эпохе '
              f'**{best_epoch}**. Числа тренера относятся к другому разрешению и протоколу '
              'игнорирования; основные результаты ниже посчитаны единым оценщиком проекта.', '',
              'На val проверены пороги 0.10, 0.15, 0.25, 0.35, 0.50 для двух новых вариантов. '
              'У исходной модели и прежнего ансамбля сохранён порог 0.25. '
              'Лучший вариант выбран по F1 на val. Все пороги и SHA-256 весов зафиксированы '
              'в `selection.json` до первого прохода по test-dev.', '',
              f"**Выбран на валидации: {LABELS[selection['winner']]}, "
              f"confidence={selection[selection['winner']]['confidence']}.**", '',
              'Новый ансамбль объединяет исходную и полностью дообученную модели с NMS IoU=0.5. '
              'Внутри YOLO NMS IoU=0.7. Все варианты оцениваются при размере 1280. '
              'Для AP используются рамки с confidence≥0.001, максимум 1000 на изображение '
              '(для ансамбля ограничение также применяется после объединения).', '']
    lines += ['### Обнаруженные дефекты разметки', '']
    for split, metadata in manifest.items():
        excluded = metadata['excluded_zero_area_annotations']
        lines.append(f'- {split}: исключено {len(excluded)} рамок нулевой площади; '
                     f"обрезано по границе изображения {metadata['clipped_training_boxes']} обучающих рамок.")
        for row in excluded:
            lines.append(f"  - `{row['file']}`, строка {row['line']}: `{row['values']}`.")
    lines.append('')
    def table(title, results):
        section = [f'## {title}', '', '| Метрика | ' + ' | '.join(LABELS[n] for n in CONFIGS) + ' |',
                   '|---|' + '---:|' * len(CONFIGS)]
        metrics = [('confidence', 'Порог confidence', False), ('evaluated_images', 'Снимки', False),
                   ('ground_truth_cars', 'Машины в разметке', False), ('tp', 'TP', False),
                   ('fp', 'FP', False), ('fn', 'FN', False), ('ignored_predictions', 'Исключённые рамки', False),
                   ('precision', 'Precision, %', True), ('recall', 'Recall, %', True), ('f1', 'F1, %', True),
                   ('ap50', 'AP50, %', True), ('ap75', 'AP75, %', True), ('map50_95', 'mAP50–95, %', True),
                   ('ar50_95_max1000', 'AR50–95@1000, %', True), ('mean_matched_iou', 'Средний IoU TP', False),
                   ('count_mae', 'MAE количества', False), ('count_rmse', 'RMSE количества', False),
                   ('count_bias', 'Bias количества', False), ('false_positives_per_image', 'FP на снимок', False)]
        for key, label, percent in metrics:
            values = []
            for name in CONFIGS:
                value = results[name][key]
                values.append(f'{value * 100:.2f}' if percent else str(value) if isinstance(value, int) else f'{value:.3f}')
            section.append(f'| {label} | ' + ' | '.join(values) + ' |')
        if all('mean_seconds' in row for row in results.values()):
            section.append('| Секунды на снимок (CPU, conf=0.001) | ' +
                           ' | '.join(f"{results[name]['mean_seconds']:.3f}" for name in CONFIGS) + ' |')
        return section + ['']
    lines += table('Валидация: 520 снимков', val)
    lines += table('Полный тест: 1610 снимков test-dev', test)
    lines += ['100 снимков этого теста использовались в предыдущем исследовании. Поэтому '
              'полный тест не называется полностью новым. Следующая таблица исключает эти 100 '
              'файлов; настройки остались теми же.', '']
    lines += table('Ранее не проверявшаяся часть теста: 1510 снимков', unseen)
    winner = selection['winner']
    base, chosen = test['baseline'], test[winner]
    lines += ['## Выводы', '',
              f"Выбор по валидации дал на полном test-dev F1={chosen['f1']*100:.2f}% "
              f"против {base['f1']*100:.2f}% у исходной модели "
              f"(разница {(chosen['f1']-base['f1'])*100:+.2f} п.п.). "
              f"Recall изменился с {base['recall']*100:.2f}% до {chosen['recall']*100:.2f}%, "
              f"Precision — с {base['precision']*100:.2f}% до {chosen['precision']*100:.2f}%.", '',
              f"mAP50–95: {base['map50_95']*100:.2f}% → {chosen['map50_95']*100:.2f}%; "
              f"MAE количества: {base['count_mae']:.2f} → {chosen['count_mae']:.2f}. "
              'Выбор победителя не меняется постфактум по тесту, даже если другой вариант '
              'оказался сильнее по отдельной метрике.', '',
              f"На ранее не проверявшихся 1510 снимках F1 выбранного варианта — "
              f"{unseen[winner]['f1']*100:.2f}%, исходного — {unseen['baseline']['f1']*100:.2f}%.", '',
              'Таблицы показывают отдельно влияние полного дообучения и объединения моделей. '
              'Сравнение с опытом на 400 снимках не изолирует только объём данных: изменились '
              'также число эпох, скорость обучения и заморозка. Причинный эффект одного '
              'размера обучающей выборки этим опытом не установлен.', '',
              '![Сравнение метрик](metrics.png)', '',
              '![Ход обучения](learning_curve.png)', '',
              '![Precision–Recall на тесте](pr_curve.png)', '',
              '## Ограничения метрик и времени', '',
              'AP — 101-точечная интерполяция по огибающей Precision; mAP — среднее по '
              'IoU=0.50:0.05:0.95 для единственного класса car. AR использует те же IoU '
              'при conf≥0.001 и max_det=1000. Рамки сопоставляются по убыванию уверенности '
              'один к одному. Непривязанные рамки, покрытые отдельной ignore-областью '
              'не менее чем на 50% площади, исключены. Это учебный протокол, не официальный '
              'VisDrone evaluator. Accuracy и TN не определены для произвольных рамок.', '',
              'MAE/RMSE/Bias используют количество после исключения ignore-рамок. '
              'Средний IoU вычислен только для TP при пороге confidence данного варианта '
              'и IoU≥0.5; он не учитывает пропуски.', '',
              'Время: CPU, после прогрева, без чтения и записи изображения, при низком '
              'confidence=0.001 для вычисления AP. Время ансамбля — сумма измеренных '
              'проходов двух моделей и NMS, а не отдельный сквозной запуск. '
              'Это время нельзя напрямую сравнивать с прежним опытом при conf=0.25. '
              'Обучение и инференс выполняются последовательно.', '',
              'Один seed и 12 эпох не доказывают сходимость или глобальный оптимум. '
              'Доверительные интервалы и повторное обучение с несколькими seed не выполнялись. '
              'Ignore-области во время обучения не маскировались. Наборы с видео и '
              'test-challenge без публичных аннотаций в опыт не включены.', '',
              '## Повторение и файлы', '',
              '```sh', '.venv/bin/python archive/full_experiment.py prepare',
              '.venv/bin/python archive/full_experiment.py train',
              '.venv/bin/python archive/full_experiment.py evaluate',
              '.venv/bin/python archive/full_report.py', '```', '',
              'Готовые этапы и предсказания повторно используются. Если меняются данные, '
              'веса или настройки, для нового опыта нужен новый каталог результатов; '
              'старые измерения нельзя смешивать с новыми. `main_archive.py` и демонстрационные '
              '30 снимков сохранены. Новые веса: `training/weights/best.pt`.', '',
              '- `evaluation/{val,test-dev}/<вариант>/metrics.json` — агрегаты;',
              '- `per_image.csv` в тех же папках — результат каждого снимка;',
              '- `unseen_metrics.json` — метрики на 1510 новых снимках;',
              '- `predictions/` — исходные рамки и времена, контрольные суммы весов;',
              '- `validation_sweep/` — все проверенные пороги;',
              '- `training/` — веса, настройки, потери и метрики по эпохам;',
              '- `split_manifest.json` — состав наборов и контрольные суммы.', '']
    (OUT / 'REPORT.md').write_text('\n'.join(lines))
    x = np.arange(len(CONFIGS))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for ax, values, title in zip(axes, [val, test], ['Validation: 520 images', 'Test-dev: 1610 images']):
        for offset, key, label in [(-.24, 'precision', 'Precision'), (0, 'recall', 'Recall'), (.24, 'f1', 'F1')]:
            bars = ax.bar(x + offset, [values[n][key]*100 for n in CONFIGS], .24, label=label)
            ax.bar_label(bars, fmt='%.1f', fontsize=8)
        ax.set_xticks(x, ['Baseline', 'Old ensemble', 'Full train', 'New ensemble'], rotation=15)
        ax.set_ylim(0, 100)
        ax.set_ylabel('%')
        ax.set_title(title)
        ax.legend(fontsize=8)
    fig.savefig(OUT / 'metrics.png', dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    epochs = [int(r['epoch']) for r in history]
    for key in ('train/box_loss', 'val/box_loss'):
        axes[0].plot(epochs, [float(r[key]) for r in history], marker='o', label=key)
    for key in ('metrics/mAP50(B)', 'metrics/mAP50-95(B)'):
        axes[1].plot(epochs, [float(r[key]) for r in history], marker='o', label=key)
    for ax in axes:
        ax.set_xlabel('Epoch')
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.savefig(OUT / 'learning_curve.png', dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    for name in CONFIGS:
        curve = json.loads((OUT / 'evaluation/test-dev' / name / 'pr_curve.json').read_text())['0.50']
        ax.plot(np.linspace(0, 1, 101), curve, label=name)
    ax.set(xlabel='Recall', ylabel='Interpolated precision', xlim=(0, 1), ylim=(0, 1), title='Test-dev PR envelope, IoU=0.50')
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
    fig.savefig(OUT / 'pr_curve.png', dpi=160)
    plt.close(fig)
    print(OUT / 'REPORT.md')


if __name__ == '__main__':
    build_report()
