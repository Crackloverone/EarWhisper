"""提词大脑的原稿忠实度校验。"""
from backend.llm import is_grounded


SOURCE = "长河里，是风雨来时，先辈们挺身而出的担当。"


def test_grounded_rejects_skipping_leading_words():
    """模型漏掉开头的“长河里”直接从“是风雨来时”开始，必须判为不忠实。"""
    assert not is_grounded("是风雨来时，先辈们挺身而出的担当。", SOURCE)
    assert not is_grounded("先辈们挺身而出的担当。", SOURCE)


def test_grounded_accepts_prefix_from_first_word():
    assert is_grounded("长河里，是风雨来时，先辈们", SOURCE)
    assert is_grounded(SOURCE, SOURCE)


def test_grounded_rejects_too_short_hint():
    assert not is_grounded("爱", "爱国，藏在历史长河里。")
    assert not is_grounded("长河", SOURCE)


def test_grounded_rejects_unrelated_or_reversed_text():
    assert not is_grounded("风雨是里长河来时的", SOURCE)
    assert not is_grounded("完全不同的临场发挥内容", SOURCE)