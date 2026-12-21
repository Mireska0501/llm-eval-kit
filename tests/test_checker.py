from llm_eval_kit.checker import are_equivalent, check_answer


def test_factored_matches_expanded():
    assert are_equivalent("(x + 2)*(x + 3)", "x**2 + 5*x + 6")


def test_expanded_matches_factored():
    assert are_equivalent("x**2 + 5*x + 6", "(x + 2)*(x + 3)")


def test_wrong_answer_is_not_equivalent():
    assert not are_equivalent("(x + 1)*(x + 2)", "x**2 + 5*x + 6")


def test_numeric_tolerance():
    assert are_equivalent("2.0000001", "2")
    assert not are_equivalent("2.01", "2")


def test_caret_and_implicit_multiplication():
    assert are_equivalent("2x", "2*x")
    assert are_equivalent("x^2 + 1", "x**2 + 1")


def test_unparseable_returns_false_not_error():
    assert not are_equivalent("hello world", "2")
    assert not are_equivalent(None, "2")
    assert not are_equivalent("2", None)


def test_check_answer_extracts_boxed():
    correct, extracted = check_answer("Working... \\boxed{2}", "2")
    assert correct and extracted == "2"


def test_check_answer_returns_none_when_no_answer():
    correct, extracted = check_answer("I don't know.", "2")
    assert not correct and extracted is None
