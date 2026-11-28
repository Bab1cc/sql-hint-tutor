import pytest

from tutor.checker import CheckResult, check_answer, compare, normalize_rows, plural
from tutor.exercises import Exercise


def exercise(solution, order_matters=False):
    return Exercise(id="e", title="T", lesson="x.md", question="Q?",
                    solution=solution, order_matters=order_matters)


CHICAGO = exercise("SELECT name FROM customers WHERE city = 'Chicago'")
CHEAP = exercise("SELECT name, price FROM products WHERE price < 50 ORDER BY price",
                 order_matters=True)
ORDERS = exercise("SELECT o.id, c.name FROM orders o JOIN customers c ON c.id = o.customer_id")


# ---------- normalize_rows ----------

def test_floats_are_rounded():
    assert normalize_rows([(1, 24.990000001, "a")]) == [(1, 24.99, "a")]


def test_plural():
    assert plural(1, "row") == "1 row"
    assert plural(0, "row") == "0 rows"
    assert plural(3, "column") == "3 columns"


# ---------- compare ----------

def test_compare_same_rows_any_order():
    assert compare([(1,), (2,)], [(2,), (1,)], order_matters=False).correct


def test_compare_duplicates_count():
    result = compare([(1,), (1,)], [(1,), (2,)], order_matters=False)
    assert result.kind == "values"


# ---------- check_answer: correct answers ----------

def test_correct_answer():
    result = check_answer(CHICAGO, "SELECT name FROM customers WHERE city = 'Chicago'")
    assert result == CheckResult(True, "correct", "Correct!")


def test_correct_answer_written_differently():
    sql = "select c.name from customers as c where c.city in ('Chicago') order by 1 desc"
    assert check_answer(CHICAGO, sql).correct


def test_column_aliases_do_not_matter():
    sql = "SELECT name AS product, price AS cost FROM products WHERE price < 50 ORDER BY price"
    assert check_answer(CHEAP, sql).correct


def test_with_query_is_allowed():
    sql = "WITH c AS (SELECT * FROM customers) SELECT name FROM c WHERE city = 'Chicago'"
    assert check_answer(CHICAGO, sql).correct


# ---------- check_answer: wrong answers ----------

def test_sql_error_is_reported():
    result = check_answer(CHICAGO, "SELECT nme FROM customers")
    assert result.kind == "error"
    assert "no such column: nme" in result.message


def test_wrong_number_of_columns():
    result = check_answer(CHICAGO, "SELECT name, city FROM customers WHERE city = 'Chicago'")
    assert result.kind == "columns"
    assert result.message == "Your result has 2 columns, but the expected result has 1."


def test_wrong_number_of_rows():
    result = check_answer(CHICAGO, "SELECT name FROM customers")
    assert result.kind == "row_count"
    assert result.message == "Your result has 8 rows, but the expected result has 2."


def test_single_row_message():
    result = check_answer(CHICAGO, "SELECT name FROM customers WHERE id = 2")
    assert result.message == "Your result has 1 row, but the expected result has 2."


def test_wrong_values():
    result = check_answer(CHICAGO, "SELECT name FROM customers WHERE city = 'Houston'")
    assert result.kind == "values"


def test_wrong_order_when_order_matters():
    sql = "SELECT name, price FROM products WHERE price < 50 ORDER BY price DESC"
    assert check_answer(CHEAP, sql).kind == "row_order"


def test_columns_swapped():
    sql = "SELECT c.name, o.id FROM orders o JOIN customers c ON c.id = o.customer_id"
    assert check_answer(ORDERS, sql).kind == "column_order"


def test_missing_join_condition_is_stopped_or_wrong():
    sql = ("SELECT o.id, c.name FROM orders o, customers c, order_items a, "
           "order_items b, order_items d, products p")
    assert check_answer(ORDERS, sql).kind in {"too_slow", "row_count"}


# ---------- check_answer: safety ----------

@pytest.mark.parametrize("sql", [
    "DELETE FROM customers",
    "DROP TABLE customers",
    "UPDATE products SET price = 0",
    "",
    None,
])
def test_only_select_is_allowed(sql):
    assert check_answer(CHICAGO, sql).kind == "not_select"


def test_writes_hidden_in_a_select_are_blocked():
    result = check_answer(CHICAGO, "SELECT 1; DELETE FROM customers")
    assert result.kind == "error"


def test_endless_query_is_stopped():
    sql = ("WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n) "
           "SELECT x FROM n")
    assert check_answer(CHICAGO, sql).kind == "too_slow"