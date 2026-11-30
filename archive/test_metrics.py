"""Проверки метрик без загрузки нейросети: python -m unittest -v."""

import tempfile
import unittest
from pathlib import Path

from main_archive import evaluate, overlap, read_annotation, summarize, tile_starts


class MetricsTests(unittest.TestCase):
    def test_all_automobile_categories(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'labels.txt'
            path.write_text('\n'.join(f'{i*20},0,10,10,1,{i},0,0' for i in range(1, 12)))
            cars, ignored = read_annotation(path)
            self.assertEqual([box[0]//20 for box in cars], [4, 5, 6, 9])
            self.assertEqual(ignored, [])

    def test_coco_automobile_filter(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        import numpy as np
        import torch
        from main_archive import predict_cars
        model = Mock()
        model.names = {0: 'person', 2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}
        model.predict.return_value = [SimpleNamespace(boxes=SimpleNamespace(data=torch.empty((0, 6))))]
        self.assertEqual(predict_cars(model, np.zeros((10, 10, 3), dtype=np.uint8)), [])
        self.assertEqual(model.predict.call_args.kwargs['classes'], [2, 5, 7])

    def test_tile_coverage(self):
        self.assertEqual(tile_starts(400, 640), [0])
        for length in (641, 1000, 1280, 1920):
            starts = tile_starts(length, 640)
            self.assertEqual(starts[0], 0)
            self.assertEqual(starts[-1] + 640, length)
            self.assertTrue(all(b - a <= 640 for a, b in zip(starts, starts[1:])))
        with self.assertRaises(ValueError):
            tile_starts(1000, 0)

    def test_tile_translation_and_duplicate_removal(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        import numpy as np
        import torch
        from main_archive import predict_cars
        model = Mock()
        model.names = {0: 'car'}
        model.predict.return_value = [SimpleNamespace(boxes=SimpleNamespace(
            data=torch.tensor([[0., 0., 5., 5., .9, 0.]])))]
        result = predict_cars(model, np.zeros((10, 30, 3), dtype=np.uint8), tile_size=20)
        self.assertEqual(len(result), 2)
        self.assertEqual(sorted(box[0] for box in result), [0, 10])

    def test_merge_predictions(self):
        from main_archive import merge_predictions
        self.assertEqual(merge_predictions([]), [])
        boxes = [[0, 0, 10, 10, .8, 0], [0, 0, 10, 10, .9, 2], [20, 0, 30, 10, .7, 0]]
        merged = merge_predictions(boxes)
        self.assertEqual(len(merged), 2)
        self.assertAlmostEqual(merged[0][4], .9)

    def test_overlap(self):
        self.assertEqual(overlap([0, 0, 10, 10], [0, 0, 10, 10]), 1)
        self.assertEqual(overlap([0, 0, 10, 10], [10, 0, 20, 10]), 0)
        self.assertAlmostEqual(overlap([0, 0, 10, 10], [5, 0, 15, 10]), 1 / 3)

    def test_duplicates_and_missed_car(self):
        result = evaluate([[0, 0, 10, 10, .8], [0, 0, 10, 10, .9]],
                          [[0, 0, 10, 10], [20, 20, 30, 30]], [])
        self.assertEqual(result, dict(tp=1, fp=1, fn=1, ignored_predictions=0))

    def test_ignore_and_valid_match_priority(self):
        result = evaluate([[0, 0, 10, 10, .9], [30, 30, 40, 40, .7]],
                          [[0, 0, 10, 10]], [[0, 0, 100, 100]])
        self.assertEqual(result, dict(tp=1, fp=0, fn=0, ignored_predictions=1))

    def test_confidence_order(self):
        result = evaluate([[3, 0, 13, 10, .1], [0, 0, 10, 10, .9]],
                          [[0, 0, 10, 10], [6, 0, 16, 10]], [])
        self.assertEqual(result['tp'], 2)

    def test_empty_and_no_ground_truth(self):
        self.assertEqual(evaluate([], [[0, 0, 10, 10]], [])['fn'], 1)
        self.assertEqual(evaluate([[0, 0, 10, 10, .9]], [], [])['fp'], 1)
        self.assertEqual(evaluate([], [], [])['fp'], 0)
        self.assertIsNone(summarize([{'ground_truth': None}]))

    def test_summary(self):
        rows = [dict(ground_truth=3, predicted=4, tp=2, fp=1, fn=1, ignored_predictions=1),
                dict(ground_truth=1, predicted=0, tp=0, fp=0, fn=1, ignored_predictions=0)]
        result = summarize(rows)
        self.assertAlmostEqual(result['precision'], 2 / 3)
        self.assertEqual(result['recall'], .5)
        self.assertAlmostEqual(result['f1'], 4 / 7)
        self.assertEqual(result['count_mae'], .5)

    def test_annotation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'labels.txt'
            path.write_text('1,2,3,4,1,4,0,0\n0,0,10,10,0,0,0,0\n1,1,2,2,1,5,0,0\n')
            self.assertEqual(read_annotation(path), ([[1, 2, 4, 6], [1, 1, 3, 3]], [[0, 0, 10, 10]]))
            path.write_text('1,2,-3,4,1,4,0,0\n')
            with self.assertRaises(ValueError):
                read_annotation(path)


if __name__ == '__main__':
    unittest.main()
