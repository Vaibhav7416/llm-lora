"""Hand-rolled text metrics."""

from __future__ import annotations

from local_llm_lora.eval.metrics import aggregate, bleu4, exact_match, rouge_l, tokenize


def test_tokenize_lowercases_and_splits_punctuation() -> None:
    assert tokenize("Hello, World!") == ["hello", ",", "world", "!"]


def test_exact_match_normalizes() -> None:
    assert exact_match("Paris", "paris") == 1.0
    assert exact_match("Paris", "Berlin") == 0.0


def test_bleu_perfect_score() -> None:
    assert bleu4("the cat sat on the mat", "the cat sat on the mat") == 1.0


def test_bleu_zero_on_disjoint() -> None:
    assert bleu4("completely different words here", "totally unrelated vocabulary") == 0.0


def test_bleu_partial_overlap_between_zero_and_one() -> None:
    score = bleu4("the cat sat on the mat", "the cat sat on a mat")
    assert 0.0 < score <= 1.0


def test_rouge_l_zero_on_disjoint() -> None:
    assert rouge_l("foo bar baz", "qux quux quuz") == 0.0


def test_rouge_l_one_on_identical() -> None:
    assert rouge_l("a b c d", "a b c d") == 1.0


def test_aggregate_reports_mean_std() -> None:
    out = aggregate([1.0, 3.0])
    assert out["mean"] == 2.0
    assert out["std"] == 1.0
    assert out["n"] == 2.0


def test_aggregate_handles_empty() -> None:
    assert aggregate([])["n"] == 0