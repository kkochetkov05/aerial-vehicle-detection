"""Метрики одного класса: confidence matching, AP по 101 точке, подсчёт машин."""
import numpy as np


def match(predictions, cars, ignored, thresholds=np.arange(0.5, 0.96, 0.05)):
    predictions = np.asarray(sorted(predictions, key=lambda row: row[4], reverse=True), dtype=float).reshape(-1, 6)
    cars = np.asarray(cars, dtype=float).reshape(-1, 4)
    ignored = np.asarray(ignored, dtype=float).reshape(-1, 4)
    def intersections(boxes):
        size = np.maximum(0, np.minimum(predictions[:, None, 2:4], boxes[None, :, 2:4])
                          - np.maximum(predictions[:, None, :2], boxes[None, :, :2]))
        return size.prod(axis=2)
    areas = np.maximum(0, predictions[:, 2:4] - predictions[:, :2]).prod(axis=1)
    intersection = intersections(cars)
    union = areas[:, None] + np.maximum(0, cars[:, 2:4] - cars[:, :2]).prod(axis=1)[None, :] - intersection
    ious = intersection / np.maximum(union, 1e-12)
    in_ignore = (intersections(ignored) / np.maximum(areas[:, None], 1e-12) >= 0.5).any(axis=1)
    tp = np.zeros((len(predictions), len(thresholds)), dtype=bool)
    valid = np.ones_like(tp)
    matched_iou = np.zeros(len(predictions))
    for column, threshold in enumerate(thresholds):
        used = np.zeros(len(cars), dtype=bool)
        for index in range(len(predictions)):
            scores = np.where(used, -1, ious[index])
            # Tie order matches main.evaluate (largest annotation index).
            best = len(cars) - 1 - scores[::-1].argmax() if len(cars) else -1
            if best >= 0 and scores[best] + 1e-12 >= threshold:
                tp[index, column] = True
                used[best] = True
                if column == 0:
                    matched_iou[index] = scores[best]
            elif in_ignore[index]:
                valid[index, column] = False
    return predictions[:, 4], tp, valid, matched_iou


def ap101(tp, total):
    tp = np.asarray(tp, dtype=bool)
    if total <= 0 or len(tp) == 0:
        return 0.0, np.zeros(101)
    recall = np.cumsum(tp) / total
    precision = np.cumsum(tp) / np.arange(1, len(tp) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    indices = np.searchsorted(recall, np.linspace(0, 1, 101), side='left')
    curve = np.r_[envelope, 0][indices]
    return float(curve.mean()), curve


def measure(predictions, annotations, confidence):
    import main_archive as main
    rows, all_scores, all_tp, all_valid, overlaps = [], [], [], [], []
    for name, boxes in predictions.items():
        cars, ignored = annotations[name]
        scores, tp, valid, ious = match(boxes, cars, ignored)
        selected = scores >= confidence
        t = int(tp[selected, 0].sum())
        skipped = int((~valid[selected, 0]).sum())
        rows.append(dict(image=name, ground_truth=len(cars), predicted=int(selected.sum()),
                         tp=t, fp=int(valid[selected, 0].sum())-t, fn=len(cars)-t,
                         ignored_predictions=skipped))
        overlaps.extend(ious[selected & tp[:, 0]].tolist())
        all_scores.append(scores)
        all_tp.append(tp)
        all_valid.append(valid)
    summary = main.summarize(rows)
    order = np.argsort(-np.concatenate(all_scores), kind='stable')
    successes = np.concatenate(all_tp)[order]
    valid = np.concatenate(all_valid)[order]
    aps, recalls = [], []
    curves = {}
    for column in range(10):
        flags = successes[valid[:, column], column]
        ap, curve = ap101(flags, summary['ground_truth_cars'])
        aps.append(ap)
        recalls.append(float(flags.sum() / summary['ground_truth_cars']) if summary['ground_truth_cars'] else 0.0)
        curves[f'{0.5 + column * .05:.2f}'] = curve.tolist()
    errors = np.array([row['predicted'] - row['ignored_predictions'] - row['ground_truth'] for row in rows])
    summary.update(confidence=confidence, ap50=aps[0], ap75=aps[5], map50_95=float(np.mean(aps)),
                   ar50_95_max1000=float(np.mean(recalls)), ap_by_iou=aps,
                   count_rmse=float(np.sqrt(np.mean(errors ** 2))), count_bias=float(errors.mean()),
                   mean_matched_iou=float(np.mean(overlaps)) if overlaps else 0.0,
                   false_positives_per_image=summary['fp']/len(rows),
                   miss_rate=1-summary['recall'])
    return summary, rows, curves
