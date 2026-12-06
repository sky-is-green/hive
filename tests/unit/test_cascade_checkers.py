"""The task checker must not reject a correct answer's formatting."""

from experiments.cascade.checkers import check


def test_boxed_number_with_latex_thousands_separators():
    task = {"checker": {"type": "boxed", "expect": "6290000"}}
    answer = r"The value rounds to \(6{,}290{,}000\).\n\n\[\boxed{6{,}290{,}000}\]"
    assert check(task, answer)


def test_boxed_fraction_is_unchanged():
    task = {"checker": {"type": "boxed", "expect": "-40/153"}}
    answer = r"\[\boxed{-\frac{40}{153}}\]"
    assert check(task, answer)


def test_number_uses_the_last_final_answer_marker():
    task = {"checker": {"type": "number", "expect": 245.0}}
    answer = (
        "The final answer is expected in dollars. If the question implies "
        "the raw number of cents, it would be 24500. Final answer: 245"
    )
    assert check(task, answer)


def test_boxed_exact_value_before_an_approximation():
    task = {"checker": {"type": "boxed", "expect": "40/243"}}
    answer = r"\boxed{\frac{40}{243}\approx 0.1646}"
    assert check(task, answer)


def test_checker_rejects_wrong_and_empty_answers():
    assert not check({"checker": {"type": "boxed", "expect": "40/243"}},
                     r"\boxed{\frac{41}{243}}")
    assert not check({"checker": {"type": "number", "expect": 245.0}},
                     "Final answer: 246")
    assert not check({"checker": {"type": "number", "expect": 245.0}}, "")
    assert not check({"checker": {"type": "choice", "expect": "B"}}, "A")


def test_checker_number_tolerance_boundary():
    task = {"checker": {"type": "number", "expect": 245.0, "tol": 0.5}}
    assert check(task, "Final answer: 245.5")
    assert not check(task, "Final answer: 245.6")
