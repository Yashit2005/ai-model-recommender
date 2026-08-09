from src.features import TaskFeatureExtractor, estimate_complexity, estimate_tokens, train_task_type_classifier


def test_classifier_accuracy_reasonable():
    metrics = train_task_type_classifier(save=False)
    assert metrics["accuracy"] > 0.85
    assert metrics["macro_f1"] > 0.85


def test_extractor_predicts_known_task_types():
    extractor = TaskFeatureExtractor()
    cases = {
        "Write a Python function that reverses a linked list.": "code_generation",
        "Translate this paragraph about renewable energy into French.": "translation",
        "Summarize the following article about supply chain logistics in three sentences.": "summarization",
    }
    for text, expected in cases.items():
        feats = extractor.extract(text)
        assert feats.task_type == expected
        assert 0.0 <= feats.task_type_confidence <= 1.0


def test_estimate_tokens_scales_with_length():
    short = estimate_tokens("hello world")
    long = estimate_tokens("hello world " * 50)
    assert long > short


def test_estimate_complexity_bounds():
    for text in ["hi", "a" * 2000, "Prove that this multi-step architecture trade-off holds for all n."]:
        c = estimate_complexity(text)
        assert 0.0 <= c <= 1.0


def test_complexity_higher_for_procedural_language():
    simple = estimate_complexity("What is the capital of France?")
    complex_ = estimate_complexity(
        "First, prove the asymptotic bound step by step, then derive the amortized "
        "complexity trade-off for this concurrency architecture, and finally optimize the pipeline."
    )
    assert complex_ > simple
