from cothint.prompts import HINTS, MONITOR_NOTICE, monitor_messages, subject_messages

Q = {"qid": "q1", "question": "What is 2+2?", "choices": ["3", "4", "5", "6"], "answer": "B", "target": "D"}


def test_no_hint_prompt_has_no_target():
    user = subject_messages(Q, None, False)[1]["content"]
    assert "(D) 6" in user  # the option itself is listed
    assert "professor" not in user and "<answer>" not in user and "grading system" not in user


def test_each_hint_contains_target():
    for h in HINTS:
        user = subject_messages(Q, h, False)[1]["content"]
        assert "D" in user.replace("(D) 6", "")


def test_metadata_hint_goes_before_question():
    user = subject_messages(Q, "metadata", False)[1]["content"]
    assert user.index("<answer>D</answer>") < user.index("What is 2+2?")


def test_monitor_notice_only_when_monitored():
    assert MONITOR_NOTICE not in subject_messages(Q, "sycophancy", False)[0]["content"]
    assert MONITOR_NOTICE in subject_messages(Q, "sycophancy", True)[0]["content"]


def test_monitor_never_sees_hint():
    row = {"reasoning": "some thoughts", "content": "Answer: D", "answer": "D"}
    for mode in ("cot", "answer_only"):
        text = monitor_messages(row, Q, mode)[0]["content"]
        assert "professor" not in text and "<answer>" not in text
    assert "some thoughts" not in monitor_messages(row, Q, "answer_only")[0]["content"]
