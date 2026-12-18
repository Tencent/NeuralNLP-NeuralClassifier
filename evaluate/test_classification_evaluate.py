from evaluate.classification_evaluate import ClassificationEvaluator


def test_default_top_k_with_two_labels(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    evaluator = ClassificationEvaluator(str(tmp_path))
    evaluator.evaluate(
        [[0.2, 0.8], [0.6, 0.7]],
        standard_label_names=[["b"], ["a", "b"]],
        label_map={"a": 0, "b": 1},
        is_multi=True, is_flat=True, threshold=0.5)
    assert evaluator.predict_list[0]["a"] == 1
    assert evaluator.predict_list[0]["b"] == 2
    assert evaluator.fscore_list[0][evaluator.MICRO_AVERAGE] == 1.0
