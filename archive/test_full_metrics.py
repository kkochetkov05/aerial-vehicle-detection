import unittest
import numpy as np
from full_metrics import ap101, match, measure
from main_archive import evaluate


class FullMetricsTests(unittest.TestCase):
    def test_ap(self):
        self.assertEqual(ap101([True], 1)[0], 1)
        self.assertEqual(ap101([False], 1)[0], 0)
        self.assertEqual(ap101([False, True], 1)[0], .5)
        self.assertAlmostEqual(ap101([True], 2)[0], 51/101)
        self.assertEqual(ap101([], 1)[0], 0)

    def test_matches_existing_protocol(self):
        rng = np.random.default_rng(42)
        for _ in range(25):
            cars = [[x, y, x+20, y+20] for x, y in rng.integers(0, 50, (10, 2))]
            boxes = [[x, y, x+20, y+20, float(score), 0]
                     for (x, y), score in zip(rng.integers(0, 50, (25, 2)), rng.random(25))]
            ignored = [[0, 0, 25, 25]]
            scores, tp, valid, _ = match(boxes, cars, ignored)
            for confidence in (.1, .25, .5):
                result = evaluate([b for b in boxes if b[4] >= confidence], cars, ignored)
                keep = scores >= confidence
                self.assertEqual(result['tp'], int(tp[keep, 0].sum()))
                self.assertEqual(result['fp'], int((valid[keep, 0] & ~tp[keep, 0]).sum()))
                self.assertEqual(result['ignored_predictions'], int((~valid[keep, 0]).sum()))

    def test_empty_ignore_and_counts(self):
        boxes = {'a': [[0, 0, 10, 10, .9, 0], [20, 20, 30, 30, .8, 0]], 'b': []}
        gt = {'a': ([[0, 0, 10, 10]], [[20, 20, 30, 30]]), 'b': ([[0, 0, 10, 10]], [])}
        summary, rows, _ = measure(boxes, gt, .25)
        self.assertEqual(summary['precision'], 1)
        self.assertEqual(summary['recall'], .5)
        self.assertEqual(summary['count_bias'], -.5)
        self.assertAlmostEqual(summary['count_rmse'], np.sqrt(.5))
        self.assertEqual(summary['ignored_predictions'], 1)
        self.assertEqual(summary['mean_matched_iou'], 1)
        self.assertEqual(len(rows), 2)


if __name__ == '__main__':
    unittest.main()
