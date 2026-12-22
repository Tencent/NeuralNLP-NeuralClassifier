import tempfile
import unittest

from evaluate.classification_evaluate import ClassificationEvaluator


class LevelPerformanceTest(unittest.TestCase):
    def test_all_labels_excluded(self):
        with tempfile.TemporaryDirectory() as directory:
            evaluator = ClassificationEvaluator(directory)
            for method in ("start", "contain"):
                with self.subTest(method=method):
                    counts = {"其他": 1}
                    metrics = evaluator.calculate_level_performance(
                        {0: "其他"}, counts.copy(), counts.copy(), counts.copy(),
                        exclude_method=method)
                    for metric in metrics:
                        self.assertEqual(metric, {"macro_average": 0, "micro_average": 0})

    def test_excluded_label_not_in_denominator(self):
        with tempfile.TemporaryDirectory() as directory:
            evaluator = ClassificationEvaluator(directory)
            metrics = evaluator.calculate_level_performance(
                {0: "其他", 1: "news"}, {"news": 1}, {"news": 2}, {"news": 2})
            for metric in metrics:
                self.assertEqual(metric["macro_average"], 0.5)
