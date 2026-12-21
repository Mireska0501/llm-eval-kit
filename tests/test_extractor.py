from llm_eval_kit.extractor import clean_latex, extract_answer


def test_boxed_wins_over_text():
    assert extract_answer("Some reasoning. \\boxed{(x + 2)*(x + 3)}") == "(x + 2)*(x + 3)"


def test_last_boxed_wins():
    assert extract_answer("\\boxed{1} then corrected \\boxed{2}") == "2"


def test_final_answer_marker():
    assert extract_answer("Step 1... Final answer: 5") == "5"


def test_answer_marker():
    assert extract_answer("Answer: x + 1") == "x + 1"


def test_bare_last_line():
    assert extract_answer("Let me think.\nx**2 + 5*x + 6") == "x**2 + 5*x + 6"


def test_empty_and_none():
    assert extract_answer("") is None
    assert extract_answer(None) is None
    assert extract_answer("   ") is None


def test_frac_cleaned():
    assert clean_latex(r"\frac{1}{2}") == "(1)/(2)"
    assert extract_answer(r"\boxed{\frac{1}{2}}") == "(1)/(2)"
