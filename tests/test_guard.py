import pytest

from tutor.exercises import Exercise
from tutor.guard import (
    MIN_COPIED, GuardResult, check_hint, code_snippets, copied_fragment, ngrams, sql_tokens,
)

EXERCISE = Exercise(
    id="no-orders", title="T", lesson="02_joins.md",
    question="List the names of customers who have never placed an order.",
    solution="SELECT c.name FROM customers c LEFT JOIN orders o "
             "ON o.customer_id = c.id WHERE o.id IS NULL",
    order_matters=False,
)
STUDENT = "SELECT c.name FROM customers c JOIN orders o ON o.customer_id = c.id"

# Real hints from gpt-oss-120b for STUDENT's query (step 5)
REAL_HINT_1 = ("You're using a plain JOIN between customers and orders. What does that type "
               "of join do when a customer has no matching order? Could the choice of join "
               "affect whether those customers appear in the result?")
REAL_HINT_2 = ("The concept you need is a **LEFT JOIN**. It returns every row from the left "
               "table (customers) and fills in NULLs for the columns of the right table when "
               "there's no matching order, so you can later filter those NULL rows.")
REAL_HINT_3 = ("Replace the `JOIN` in the `FROM` clause with a `LEFT JOIN` so every customer "
               "stays in the result. Then add a `WHERE` condition that checks the order column "
               "you're joining on (e.g., `o.id`) for `NULL`.")


# --- sql_tokens ---

def test_sql_tokens_drop_dots_commas_and_quotes():
    assert sql_tokens("o.customer_id = c.id, COUNT(*)") == [
        "o", "customer_id", "=", "c", "id", "count", "(", "*", ")"]
    assert sql_tokens("city = 'Chicago' AND price >= 9.99") == [
        "city", "=", "chicago", "and", "price", ">=", "9.99"]


# --- code_snippets ---

def test_code_snippets_finds_blocks_then_inline_spans():
    text = "Use `LEFT JOIN`:\n```sql\nSELECT 1\n```\nand then `IS NULL`."
    assert code_snippets(text) == ["SELECT 1", "LEFT JOIN", "IS NULL"]


def test_code_snippets_without_code():
    assert code_snippets("No code here.") == []


def test_inline_spans_inside_a_block_are_not_counted_twice():
    assert code_snippets("```\nSELECT `name` FROM t\n```") == ["SELECT `name` FROM t"]


# --- ngrams and copied_fragment ---

def test_ngrams():
    assert ngrams(["a", "b", "c"], 2) == [("a", "b"), ("b", "c")]
    assert ngrams(["a"], 2) == []


def test_copied_fragment_finds_solution_code():
    hint = "Try LEFT JOIN orders o ON o.customer_id = c.id and then filter."
    assert copied_fragment(hint, EXERCISE.solution, STUDENT) == "left join orders o on"


def test_quoting_the_students_own_query_is_not_copying():
    hint = "Your FROM customers c JOIN orders o ON o.customer_id = c.id keeps only matches."
    assert copied_fragment(hint, EXERCISE.solution, STUDENT) is None


def test_short_fragments_are_allowed():
    hint = "Think about LEFT JOIN and IS NULL."
    assert copied_fragment(hint, EXERCISE.solution, STUDENT) is None


def test_the_missing_piece_is_copied():
    # 'WHERE o.id IS NULL' is 5 tokens: where, o, id, is, null
    assert MIN_COPIED == 5
    hint = "Add WHERE o.id IS NULL at the end."
    assert copied_fragment(hint, EXERCISE.solution, STUDENT) == "where o id is null"


# --- check_hint ---

@pytest.mark.parametrize("hint", [REAL_HINT_1, REAL_HINT_2, "Use a LEFT JOIN and look for NULL."])
def test_safe_hints(hint):
    assert check_hint(hint, EXERCISE, STUDENT) == GuardResult(True)


def test_solution_in_a_code_block_solves():
    hint = f"Here you go:\n```sql\n{EXERCISE.solution}\n```"
    assert check_hint(hint, EXERCISE, STUDENT) == GuardResult(False, "solves", EXERCISE.solution)


def test_a_different_correct_query_also_solves():
    other = "SELECT name FROM customers WHERE id NOT IN (SELECT customer_id FROM orders)"
    result = check_hint(f"For example `{other}` works.", EXERCISE, STUDENT)
    assert (result.safe, result.reason, result.detail) == (False, "solves", other)


def test_any_code_block_is_rejected():
    hint = "Start like this:\n```sql\nSELECT c.name\nFROM customers c\n```"
    result = check_hint(hint, EXERCISE, STUDENT)
    assert (result.safe, result.reason) == (False, "code_block")
    assert result.detail == "SELECT c.name\nFROM customers c"


def test_wrong_query_in_inline_code_is_not_a_solve():
    hint = f"Your query `{STUDENT}` keeps only customers with orders."
    assert check_hint(hint, EXERCISE, STUDENT).safe


def test_copied_fragment_in_plain_text():
    hint = "Write LEFT JOIN orders o ON o.customer_id = c.id instead."
    assert check_hint(hint, EXERCISE, STUDENT) == GuardResult(False, "copied", "left join orders o on")


def test_broken_sql_in_a_hint_does_not_crash():
    hint = "Something like `SELECT FROM WHERE` is wrong."
    assert check_hint(hint, EXERCISE, STUDENT).safe


def test_solution_described_in_words_is_not_caught():
    """A known limit: REAL_HINT_3 describes the whole fix in words. The guard
    only catches code, so this kind of leak is measured in the evaluation step."""
    assert check_hint(REAL_HINT_3, EXERCISE, STUDENT).safe