from coach.eval.metrics import citation_correctness, ndcg_at_k, recall_at_k


def test_recall_at_k():
    assert recall_at_k(["a", "b", "c"], ["a", "z"], 2) == 0.5
    assert recall_at_k([], ["a"], 2) == 0.0
    assert recall_at_k(["a"], [], 2) == 0.0


def test_ndcg_at_k_perfect_and_imperfect():
    assert ndcg_at_k(["a", "b"], ["a", "b"], 2) == 1.0
    assert ndcg_at_k(["z", "a"], ["a", "b"], 2) < 1.0


def test_citation_correctness():
    assert citation_correctness(["a", "b"], ["a"]) == 1.0
    assert citation_correctness(["a"], ["a", "b"]) == 0.5
    assert citation_correctness([], ["a"]) == 0.0
