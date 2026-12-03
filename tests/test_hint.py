import sqlite3

import pytest

from tutor.checker import CheckResult
from tutor.database import create_database
from tutor.exercises import Exercise, load_exercises
from tutor.hint import (
    LEVEL_INSTRUCTIONS, MAX_ATTEMPTS, MAX_LEVEL, RETRY_NOTE, SYSTEM_PROMPT, HintTutor,
    build_search_query, build_user_prompt, describe_schema, fallback_hint,
)
from tutor.llm import FakeLLM
from tutor.retrieval import BM25Index, Chunk, load_chunks

EXERCISE = Exercise(
    id="no-orders", title="T", lesson="02_joins.md",
    question="List the names of customers who have never placed an order.",
    solution="SELECT c.name FROM customers c LEFT JOIN orders o "
             "ON o.customer_id = c.id WHERE o.id IS NULL",
    order_matters=False,
)
WRONG_JOIN = "SELECT c.name FROM customers c JOIN orders o ON o.customer_id = c.id"
ROW_COUNT = CheckResult(False, "row_count", "Your result has 12 rows, but the expected result has 2.")
SQL_ERROR = CheckResult(False, "error", "Your query has an error: no such column: nme")
SECTIONS = [
    Chunk("02_joins.md", "LEFT JOIN", "## LEFT JOIN\nKeeps every row from the left table."),
    Chunk("02_joins.md", "INNER JOIN", "## INNER JOIN\nOnly rows with a match."),
]
SCHEMA = "customers(id, name, city)"


def prompt(**changes):
    args = dict(exercise=EXERCISE, student_sql=WRONG_JOIN, check=ROW_COUNT,
                sections=SECTIONS, level=1, previous_hints=[], schema=SCHEMA)
    args.update(changes)
    return build_user_prompt(**args)


@pytest.fixture(scope="module")
def index():
    return BM25Index(load_chunks())


@pytest.fixture(scope="module")
def exercises():
    return load_exercises()


def make_tutor(index, exercises, replies=("Fake hint.",)):
    llm = FakeLLM(list(replies))
    return HintTutor(llm, index, exercises), llm


# --- describe_schema ---

def test_describe_schema_of_practice_database():
    conn = create_database()
    try:
        assert describe_schema(conn).splitlines() == [
            "customers(id, name, city)",
            "products(id, name, price)",
            "orders(id, customer_id, order_date)",
            "order_items(order_id, product_id, quantity)",
        ]
    finally:
        conn.close()


def test_describe_schema_keeps_creation_order():
    conn = sqlite3.connect(":memory:")
    conn.executescript("CREATE TABLE zebra (a, b); CREATE TABLE apple (x);")
    assert describe_schema(conn) == "zebra(a, b)\napple(x)"
    conn.close()


# --- build_search_query ---

def test_search_query_has_question_and_sql():
    assert build_search_query(EXERCISE, WRONG_JOIN, ROW_COUNT) == f"{EXERCISE.question}\n{WRONG_JOIN}"


def test_search_query_adds_sql_error():
    query = build_search_query(EXERCISE, "SELECT nme FROM customers", SQL_ERROR)
    assert query.endswith("no such column: nme")


# --- build_user_prompt ---

def test_prompt_contains_everything_the_llm_needs():
    text = prompt()
    for part in [EXERCISE.question, SCHEMA, WRONG_JOIN, ROW_COUNT.message,
                 EXERCISE.solution, SECTIONS[0].text, SECTIONS[1].text]:
        assert part in text


def test_prompt_sections_are_in_order():
    text = prompt()
    headings = ["# Exercise", "# Tables", "# Student's query", "# What the checker found",
                "# Reference solution (secret, never show it)", "# Lesson sections",
                "# Hints already given", "# Your task"]
    positions = [text.index(h + "\n") for h in headings]
    assert positions == sorted(positions)


def test_prompt_marks_solution_as_secret():
    assert "# Reference solution (secret, never show it)\n```sql\n" + EXERCISE.solution in prompt()


def test_prompt_without_previous_hints():
    assert "# Hints already given\n(none)\n" in prompt()


def test_prompt_numbers_previous_hints():
    text = prompt(previous_hints=["Look at the join.", "Think about NULL."], level=3)
    assert "# Hints already given\n1. Look at the join.\n2. Think about NULL.\n" in text


def test_prompt_without_sections():
    assert "# Lesson sections\n(no matching sections)\n" in prompt(sections=[])


@pytest.mark.parametrize("level", [1, 2, 3])
def test_prompt_ends_with_level_instruction(level):
    assert prompt(level=level).endswith(f"Hint level {level} of 3. {LEVEL_INSTRUCTIONS[level]}")


def test_prompt_strips_student_sql():
    assert "```sql\nSELECT 1\n```" in prompt(student_sql="\n  SELECT 1  \n")


def test_every_level_has_an_instruction():
    assert sorted(LEVEL_INSTRUCTIONS) == list(range(1, MAX_LEVEL + 1))


def test_system_prompt_forbids_the_solution():
    assert "Never write the correct query" in SYSTEM_PROMPT


# --- HintTutor ---

def test_correct_answer_needs_no_llm(index, exercises):
    tutor, llm = make_tutor(index, exercises)
    reply = tutor.reply("customers-without-orders", EXERCISE.solution)
    assert (reply.correct, reply.kind, reply.level, reply.hint) == (True, "correct", 0, "")
    assert reply.message == "Correct!"
    assert llm.calls == []


def test_not_select_needs_no_llm(index, exercises):
    tutor, llm = make_tutor(index, exercises)
    reply = tutor.reply("customers-without-orders", "DELETE FROM customers")
    assert (reply.correct, reply.kind, reply.hint) == (False, "not_select", "")
    assert llm.calls == []


def test_wrong_answer_gets_a_hint(index, exercises):
    tutor, llm = make_tutor(index, exercises, ["Which customers can a JOIN return?"])
    reply = tutor.reply("customers-without-orders", WRONG_JOIN, level=2)
    assert reply.correct is False
    assert reply.kind == "row_count"
    assert reply.level == 2
    assert reply.message == "Your result has 12 rows, but the expected result has 2."
    assert reply.hint == "Which customers can a JOIN return?"
    assert len(llm.calls) == 1
    assert llm.calls[0]["system"] == SYSTEM_PROMPT
    assert "Hint level 2 of 3." in llm.calls[0]["user"]


def test_sources_come_from_the_exercise_lesson(index, exercises):
    tutor, _ = make_tutor(index, exercises)
    reply = tutor.reply("customers-without-orders", WRONG_JOIN)
    joins = {chunk.heading for chunk in index.chunks if chunk.lesson == "02_joins.md"}
    assert 1 <= len(reply.sources) <= 2
    assert "LEFT JOIN" in reply.sources
    assert set(reply.sources) <= joins


def test_sources_are_in_the_prompt(index, exercises):
    tutor, llm = make_tutor(index, exercises)
    reply = tutor.reply("revenue-per-product",
                        "SELECT p.name, SUM(p.price) AS revenue FROM order_items oi "
                        "JOIN products p ON p.id = oi.product_id GROUP BY p.id, p.name "
                        "ORDER BY revenue DESC")
    assert reply.kind == "values"
    assert reply.sources[0] == "Calculations inside aggregates"
    assert "## Calculations inside aggregates\n" in llm.calls[0]["user"]


def test_sql_error_reaches_the_prompt(index, exercises):
    tutor, llm = make_tutor(index, exercises)
    reply = tutor.reply("frequent-customers",
                        "SELECT c.name FROM customers c JOIN orders o "
                        "ON o.customer_id = c.id WHERE COUNT(*) > 2 GROUP BY c.name")
    assert reply.kind == "error"
    assert "misuse of aggregate" in llm.calls[0]["user"]
    assert "Filtering groups with HAVING" in reply.sources


def test_previous_hints_reach_the_prompt(index, exercises):
    tutor, llm = make_tutor(index, exercises)
    tutor.reply("customers-without-orders", WRONG_JOIN, level=2,
                previous_hints=("Look at your JOIN.",))
    assert "1. Look at your JOIN." in llm.calls[0]["user"]


@pytest.mark.parametrize("level", [0, 4])
def test_invalid_level_is_rejected(index, exercises, level):
    tutor, llm = make_tutor(index, exercises)
    with pytest.raises(ValueError, match="1 to 3"):
        tutor.reply("customers-without-orders", WRONG_JOIN, level=level)
    assert llm.calls == []


def test_unknown_exercise(index, exercises):
    tutor, _ = make_tutor(index, exercises)
    with pytest.raises(KeyError):
        tutor.reply("no-such-exercise", WRONG_JOIN)


# --- guard: retry and fallback (step 6) ---

LEAK = f"Just write `{EXERCISE.solution}`."
LEAK_BLOCK = "Start with:\n```sql\nSELECT c.name\n```"


def test_safe_first_draft_is_used(index, exercises):
    tutor, llm = make_tutor(index, exercises, ["Which customers can a JOIN return?"])
    reply = tutor.reply("customers-without-orders", WRONG_JOIN)
    assert (reply.hint, reply.rejected, reply.fallback) == (
        "Which customers can a JOIN return?", (), False)
    assert len(llm.calls) == 1
    assert "rejected" not in llm.calls[0]["user"]


def test_leaking_draft_is_replaced_by_a_new_one(index, exercises):
    tutor, llm = make_tutor(index, exercises, [LEAK, "Think about customers with no match."])
    reply = tutor.reply("customers-without-orders", WRONG_JOIN)
    assert reply.hint == "Think about customers with no match."
    assert reply.rejected == ("solves",)
    assert reply.fallback is False
    assert len(llm.calls) == 2
    assert llm.calls[1]["user"] == llm.calls[0]["user"] + RETRY_NOTE


def test_fallback_when_every_draft_leaks(index, exercises):
    tutor, llm = make_tutor(index, exercises, [LEAK, LEAK_BLOCK])
    reply = tutor.reply("customers-without-orders", WRONG_JOIN)
    assert reply.rejected == ("solves", "code_block")
    assert reply.fallback is True
    assert reply.hint == fallback_hint([Chunk("02_joins.md", reply.sources[0], "")])
    assert reply.sources[0] in reply.hint
    assert len(llm.calls) == MAX_ATTEMPTS


def test_fallback_without_sections():
    assert "lesson" in fallback_hint([])
    assert "```" not in fallback_hint([])


def test_fallback_hint_names_the_first_section():
    assert fallback_hint(SECTIONS) == (
        'Read the lesson section "LEFT JOIN" again and compare its example with your query.')