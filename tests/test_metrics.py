from src.metrics import agreement, exact_match, f1


def test_squad_metrics():
    assert exact_match("The Eiffel Tower", ["eiffel tower"]) == 1.0
    assert abs(f1("Paris France", ["Paris"]) - 2 / 3) < 1e-9
    assert agreement([["a", "b"], ["a", "c"]]) == 0.5
