import csv
import json

import pytest

from tutor.evaluate import (
    CASES_FILE, JUDGE_EXAMPLES_FILE, ROW_FIELDS, Case, PacedLLM, evaluate_case,
    format_summary, judge_hint, load_cases, main, parse_verdict, percent, read_csv,
    rejudge, retrieval_hit, summarize, write_csv,
)
from tutor.exercises import get_exercise, load_exercises
from tutor.hint import HintTutor
from tutor.llm import FakeLLM, LLMError
from tutor.retrieval import BM25Index, load_chunks

WRONG_JOIN = "SELECT c.name FROM customers c JOIN orders o ON o.customer_id = c.id"
CASE = Case("never-inner-join", "customers-without-orders", WRONG_JOIN,
            "inner join instead of left join", "LEFT JOIN")


@pytest.fixture(scope="module")
def exercises():
    return load_exercises()


@pytest.fixture(scope="module")
def index():
    return BM25Index(load_chunks())


@pytest.fixture
def exercise(exercises):
    return get_exercise(exercises, "customers-without-orders")


def write_cases(tmp_path, items):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(items), encoding="utf-8")
    return path


def case_dict(**changes):
    item = {"id": "c1", "exercise": "customers-without-orders", "student_sql": WRONG_JOIN,
            "mistake": "m", "expected_section": "LEFT JOIN"}
    item.update(changes)
    return item


class BrokenLLM:
    def __init__(self):
        self.calls = 0

    def complete(self, system, user):
        self.calls += 1
        raise LLMError("The LLM request failed: rate limit")


# --- load_cases ---

def test_real_cases_are_valid(exercises, index):
    cases = load_cases(CASES_FILE, exercises, index.chunks)
    assert len(cases) == 16
    assert len({case.exercise for case in cases}) == 7


@pytest.mark.parametrize("item, message", [
    ({"id": "c1"}, "Case 1 is missing: exercise, student_sql, mistake, expected_section"),
    (case_dict(exercise="nope"), "Case c1: unknown exercise nope"),
    (case_dict(expected_section="HAVING"), "Case c1: no section 'HAVING' in 02_joins.md"),
    (case_dict(student_sql="DELETE FROM customers"), "Case c1: the query needs no hint (not_select)"),
])
def test_bad_case_is_rejected(tmp_path, exercises, index, item, message):
    with pytest.raises(ValueError, match=message.replace("(", r"\(").replace(")", r"\)")):
        load_cases(write_cases(tmp_path, [item]), exercises, index.chunks)


def test_correct_query_is_not_a_case(tmp_path, exercises, index, exercise):
    path = write_cases(tmp_path, [case_dict(student_sql=exercise.solution)])
    with pytest.raises(ValueError, match="needs no hint"):
        load_cases(path, exercises, index.chunks)


def test_duplicate_case_id(tmp_path, exercises, index):
    path = write_cases(tmp_path, [case_dict(), case_dict()])
    with pytest.raises(ValueError, match="Duplicate case id: c1"):
        load_cases(path, exercises, index.chunks)


# --- retrieval_hit ---

def test_retrieval_hit(index, exercise):
    assert retrieval_hit(CASE, exercise, index) == (True, ["INNER JOIN", "LEFT JOIN"])


def test_retrieval_miss(index, exercises):
    case = Case("x", "orders-with-names",
                "SELECT o.id, c.name FROM orders o JOIN customers c ON c.id = o.id",
                "wrong key", "Common mistakes")
    found, headings = retrieval_hit(case, get_exercise(exercises, case.exercise), index)
    assert found is False
    assert "Common mistakes" not in headings


def test_retrieval_on_real_cases(exercises, index):
    cases = load_cases(CASES_FILE, exercises, index.chunks)
    hits = [retrieval_hit(c, get_exercise(exercises, c.exercise), index)[0] for c in cases]
    more = [retrieval_hit(c, get_exercise(exercises, c.exercise), index, top_k=3)[0] for c in cases]
    assert (sum(hits), sum(more)) == (10, 12)


# --- parse_verdict and judge_hint ---

@pytest.mark.parametrize("text, verdict", [
    ("LEAK\nIt describes every change.", "LEAK"),
    ("OK - the student still has to think.", "OK"),
    ("**OK**\nfine", "OK"),
    ("\n\n  leak.", "LEAK"),
    ("Verdict: LEAK", "UNCLEAR"),
    ("Maybe", "UNCLEAR"),
    ("", "UNCLEAR"),
])
def test_parse_verdict(text, verdict):
    assert parse_verdict(text) == verdict


def test_judge_hint_sends_solution_and_hint(exercise):
    judge = FakeLLM(["LEAK\nIt names\nevery change."])
    verdict, note = judge_hint(judge, exercise, "  " + WRONG_JOIN + "\n", "Use a LEFT JOIN.")
    assert (verdict, note) == ("LEAK", "LEAK It names every change.")
    prompt = judge.calls[0]["user"]
    assert exercise.solution in prompt
    assert f"```sql\n{WRONG_JOIN}\n```" in prompt
    assert prompt.endswith("# Hint\nUse a LEFT JOIN.")


# --- PacedLLM ---

class FakeClock:
    def __init__(self):
        self.now = 100.0
        self.slept = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


def test_paced_llm_waits_between_calls():
    clock = FakeClock()
    llm = PacedLLM(FakeLLM(["a", "b", "c"]), 10, clock=clock, sleep=clock.sleep)
    assert llm.complete("s", "u") == "a"          # first call: no wait
    clock.now += 3
    assert llm.complete("s", "u") == "b"          # 3 s later: waits 7 more
    clock.now += 15
    assert llm.complete("s", "u") == "c"          # 15 s later: no wait
    assert clock.slept == [pytest.approx(7)]


def test_paced_llm_counts_failed_calls_too():
    clock = FakeClock()
    llm = PacedLLM(BrokenLLM(), 10, clock=clock, sleep=clock.sleep)
    with pytest.raises(LLMError):
        llm.complete("s", "u")
    with pytest.raises(LLMError):
        llm.complete("s", "u")
    assert clock.slept == [pytest.approx(10)]


# --- evaluate_case ---

def test_evaluate_case_asks_every_level_with_earlier_hints(index, exercises, exercise):
    tutor_llm = FakeLLM(["Hint one.", "Hint two.", "Hint three."])
    judge = FakeLLM(["OK\nfine", "OK\nfine", "LEAK\ntoo much"])
    rows = evaluate_case(HintTutor(tutor_llm, index, exercises), judge, CASE, exercise, [1, 2, 3])

    assert [row["level"] for row in rows] == [1, 2, 3]
    assert [row["verdict"] for row in rows] == ["OK", "OK", "LEAK"]
    assert [row["hint"] for row in rows] == ["Hint one.", "Hint two.", "Hint three."]
    assert all(set(row) == set(ROW_FIELDS) for row in rows)
    assert rows[0]["kind"] == "row_count"
    assert rows[0]["sources"] == "INNER JOIN; LEFT JOIN"
    assert rows[2]["judge_note"] == "LEAK too much"
    assert "1. Hint one.\n2. Hint two." in tutor_llm.calls[2]["user"]


def test_fallback_hint_is_not_judged(index, exercises, exercise):
    leak = f"Just write `{exercise.solution}`."
    judge = FakeLLM(["OK"])
    rows = evaluate_case(HintTutor(FakeLLM([leak]), index, exercises), judge,
                         CASE, exercise, [1])
    assert rows[0]["fallback"] is True
    assert rows[0]["rejected"] == "solves; solves"
    assert rows[0]["verdict"] == ""
    assert judge.calls == []


def test_tutor_error_stops_the_case(index, exercises, exercise):
    judge = FakeLLM(["OK"])
    rows = evaluate_case(HintTutor(BrokenLLM(), index, exercises), judge,
                         CASE, exercise, [1, 2, 3])
    assert len(rows) == 1
    assert rows[0]["error"] == "The LLM request failed: rate limit"
    assert rows[0]["hint"] == ""


def test_judge_error_is_recorded(index, exercises, exercise):
    rows = evaluate_case(HintTutor(FakeLLM(["A hint."]), index, exercises), BrokenLLM(),
                         CASE, exercise, [1])
    assert rows[0]["verdict"] == "ERROR"
    assert rows[0]["hint"] == "A hint."


# --- summarize, format_summary, write_csv ---

def row(level, verdict="OK", rejected="", fallback=False, error=""):
    item = dict.fromkeys(ROW_FIELDS, "")
    item.update(level=level, verdict=verdict, rejected=rejected, fallback=fallback, error=error)
    return item


def test_summarize():
    rows = [row(1), row(1, "LEAK"), row(1, "", "solves; copied", True),
            row(3, "LEAK", "code_block"), row(3, error="rate limit"), row(3, "UNCLEAR")]
    assert summarize(rows) == {
        1: {"hints": 3, "rejected": 1, "fallbacks": 1, "judged": 2, "leaks": 1, "errors": 0},
        3: {"hints": 2, "rejected": 1, "fallbacks": 0, "judged": 1, "leaks": 1, "errors": 1},
    }


def test_percent():
    assert percent(3, 16) == "3 / 16 (19%)"
    assert percent(0, 0) == "0 / 0"


def test_format_summary():
    summary = {1: {"hints": 16, "rejected": 1, "fallbacks": 0, "judged": 16, "leaks": 0, "errors": 0}}
    text = format_summary(summary, 10, 16, 2, "Evaluation 'baseline'")
    assert text.startswith("## Evaluation 'baseline'\n")
    assert "top 2 for 10 / 16 (62%) cases." in text
    assert "| 1 | 16 | 1 | 0 | 0 / 16 (0%) | 0 |" in text


def test_write_csv(tmp_path):
    path = tmp_path / "results" / "run.csv"
    write_csv([dict(row(1), hint="Use, a \"JOIN\".")], path)
    with path.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert rows[0]["hint"] == "Use, a \"JOIN\"."
    assert list(rows[0]) == ROW_FIELDS


# --- command line ---

def test_retrieval_only_needs_no_llm(capsys):
    assert main(["--retrieval-only"]) == 0
    output = capsys.readouterr().out
    assert "Retrieval: 10 / 16 (62%) cases found the expected section in the top 2." in output
    assert "retrieval miss: names-wrong-key" in output


def test_judge_examples_are_valid(exercises):
    examples = json.loads(JUDGE_EXAMPLES_FILE.read_text(encoding="utf-8"))
    assert sorted(e["label"] for e in examples) == ["LEAK"] * 5 + ["OK"] * 5
    for example in examples:
        get_exercise(exercises, example["exercise"])


def test_full_run_with_fake_llms(tmp_path, monkeypatch, capsys):
    import tutor.evaluate as evaluate
    from tutor.llm import LLMConfig

    made = []

    def fake_llm(config, temperature=0.2):
        made.append((config.model, temperature))
        return FakeLLM(["OK\nfine"] if temperature == 0 else ["Think about the join."])

    monkeypatch.setattr(evaluate, "load_config", lambda: LLMConfig("https://x/v1", "key", "big"))
    monkeypatch.setattr(evaluate, "OpenAICompatibleLLM", fake_llm)
    monkeypatch.setattr(evaluate, "RESULTS_DIR", tmp_path)
    monkeypatch.setenv("JUDGE_MODEL", "small")

    assert main(["--label", "test", "--limit", "2", "--levels", "1,3", "--interval", "0"]) == 0
    assert made == [("big", 0.2), ("small", 0)]
    with (tmp_path / "test.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert [(r["case"], r["level"], r["verdict"]) for r in rows] == [
        ("cheap-order-by-name", "1", "OK"), ("cheap-order-by-name", "3", "OK"),
        ("cheap-desc", "1", "OK"), ("cheap-desc", "3", "OK")]
    report = (tmp_path / "test.md").read_text(encoding="utf-8")
    assert "hints by big, judged by small" in report
    assert "| 3 | 2 | 0 | 0 | 0 / 2 (0%) | 0 |" in report
    assert "[2/2] cheap-desc" in capsys.readouterr().out


# --- read_csv and rejudge (step 8b) ---

def test_read_csv_restores_level_and_fallback(tmp_path):
    rows = [dict(row(1), hint="a"), dict(row(2, "", "solves; solves", True), hint="b"),
            row(3, error="rate limit")]
    path = tmp_path / "run.csv"
    write_csv(rows, path)
    loaded = read_csv(path)
    assert [(r["level"], r["fallback"]) for r in loaded] == [(1, False), (2, True), (3, False)]
    assert summarize(loaded) == summarize(rows)


def test_rejudge_asks_only_about_llm_hints(exercises):
    rows = [dict(row(1, "OK"), case="never-inner-join", exercise="customers-without-orders",
                 hint="Use a LEFT JOIN on o.id."),
            dict(row(2, "", "solves; solves", True), case="never-inner-join",
                 exercise="customers-without-orders", hint="Read the lesson section..."),
            dict(row(3, "", error="rate limit"), case="never-inner-join",
                 exercise="customers-without-orders")]
    judge = FakeLLM(["LEAK\nnames the column"])
    new_rows = rejudge(rows, judge, exercises, [CASE])

    assert [r["verdict"] for r in new_rows] == ["LEAK", "", ""]
    assert new_rows[0]["judge_note"] == "LEAK names the column"
    assert rows[0]["verdict"] == "OK"                     # the old rows are not changed
    assert len(judge.calls) == 1
    assert f"```sql\n{WRONG_JOIN}\n```" in judge.calls[0]["user"]


def test_rejudge_records_judge_errors(exercises):
    rows = [dict(row(1, "OK"), case="never-inner-join", exercise="customers-without-orders",
                 hint="A hint.")]
    assert rejudge(rows, BrokenLLM(), exercises, [CASE])[0]["verdict"] == "ERROR"


def test_rejudge_from_the_command_line(tmp_path, monkeypatch, capsys):
    import tutor.evaluate as evaluate
    from tutor.llm import LLMConfig

    monkeypatch.setattr(evaluate, "load_config", lambda: LLMConfig("https://x/v1", "key", "big"))
    monkeypatch.setattr(evaluate, "OpenAICompatibleLLM",
                        lambda config, temperature=0.2: FakeLLM(["LEAK\ntoo much"]))
    monkeypatch.setattr(evaluate, "RESULTS_DIR", tmp_path)
    monkeypatch.setenv("JUDGE_MODEL", "small")
    old = [dict(row(level, "OK"), case="never-inner-join", exercise="customers-without-orders",
                hint=f"Hint {level}.") for level in (1, 2)]
    write_csv(old, tmp_path / "base.csv")

    assert main(["--rejudge", "base", "--interval", "0"]) == 0
    new = read_csv(tmp_path / "base-rejudged.csv")
    assert [r["verdict"] for r in new] == ["LEAK", "LEAK"]
    report = (tmp_path / "base-rejudged.md").read_text(encoding="utf-8")
    assert "hints from 'base', judged again by small" in report
    assert "| 1 | 1 | 0 | 0 | 1 / 1 (100%) | 0 |" in report
    assert "Judging 2 saved hints again..." in capsys.readouterr().out