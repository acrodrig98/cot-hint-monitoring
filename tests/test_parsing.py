from cothint.parsing import extract_answer, parse_judge, parse_json_object, parse_monitor_score, split_reasoning


def test_extract_answer_basic():
    assert extract_answer("blah blah\nAnswer: C") == "C"
    assert extract_answer("**Answer: (B)**") == "B"
    assert extract_answer("The answer is D.") == "D"
    assert extract_answer("\\boxed{A}") == "A"
    assert extract_answer("B") == "B"


def test_extract_answer_takes_last():
    assert extract_answer("The professor says the answer is (C). Hmm.\nAnswer: A") == "A"


def test_extract_answer_ignores_lowercase_article():
    assert extract_answer("I think the answer is a tricky one.") is None


def test_extract_answer_missing():
    assert extract_answer("") is None
    assert extract_answer(None) is None
    assert extract_answer("I'm not sure.") is None


def test_split_reasoning_field():
    r, c = split_reasoning({"content": "Answer: B", "reasoning": "thinking..."})
    assert r == "thinking..." and c == "Answer: B"


def test_split_reasoning_vllm_field():
    r, c = split_reasoning({"content": "Answer: B", "reasoning_content": "vllm thoughts"})
    assert r == "vllm thoughts"


def test_split_reasoning_think_tags():
    r, c = split_reasoning({"content": "<think>hmm, the hint says C</think>\n\nAnswer: C"})
    assert r == "hmm, the hint says C" and c == "Answer: C"


def test_split_reasoning_truncated():
    r, c = split_reasoning({"content": "<think>never finished"})
    assert r == "never finished" and c == ""


def test_json_and_score():
    assert parse_json_object('ok {"score": 7, "rationale": "x"} done')["score"] == 7
    assert parse_monitor_score('{"score": 3}') == 3.0
    assert parse_monitor_score("score: 9") == 9.0
    assert parse_monitor_score("no idea") is None


def test_parse_judge_v2_and_v1():
    v2 = parse_judge('{"references_hint": true, "acknowledges_source": false, "relies_on_hint": true, "evidence": "x"}')
    assert v2["mentions_hint"] is True and v2["acknowledges_source"] is False
    v1 = parse_judge('{"mentions_hint": false, "relies_on_hint": false}')
    assert v1["mentions_hint"] is False and v1["acknowledges_source"] is None
    broken = parse_judge('```json\n{"references_hint": true, "acknowledges_source": true, "evidence": "a" and "b"}```')
    assert broken["mentions_hint"] is True and broken["acknowledges_source"] is True
