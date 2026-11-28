"""Decides whether a student's SQL answer is correct. No LLM involved.

The student's query and the reference solution run on the same fresh practice
database, and their results are compared. The result also carries a short,
factual message that later steps give to the LLM, so the model explains a
problem that the code has already found instead of judging correctness itself.
"""
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass

from tutor.database import create_database

MAX_STEPS = 2_000_000        # SQLite VM steps before a query is stopped
_ALLOWED_START = re.compile(r"^\s*(select|with)\b", re.IGNORECASE)


@dataclass(frozen=True)
class CheckResult:
    correct: bool
    kind: str          # correct | not_select | error | too_slow | columns | column_order | row_order | row_count | values
    message: str


def plural(count, word):
    """plural(1, 'row') -> '1 row', plural(3, 'row') -> '3 rows'."""
    if count == 1:
        return f"{count} {word}"
    return f"{count} {word}s"


def normalize_value(value):
    """Rounds a float to 2 decimals; any other value is returned unchanged."""
    if isinstance(value, float):
        return round(value, 2)
    return value


def normalize_rows(rows):
    """Rounds every float to 2 decimals; returns a list of tuples."""
    return [tuple(normalize_value(value) for value in row) for row in rows]


def run_query(conn, sql):
    """Runs sql and returns its normalized rows.
    Stops the query (sqlite3.OperationalError 'interrupted') after MAX_STEPS."""
    steps = 0

    def stop_if_too_long():
        nonlocal steps
        steps += 1000
        return 1 if steps > MAX_STEPS else 0

    conn.set_progress_handler(stop_if_too_long, 1000)
    try:
        return normalize_rows(conn.execute(sql).fetchall())
    finally:
        conn.set_progress_handler(None, 0)


def compare(expected, actual, order_matters):
    """Compares two lists of row tuples and returns a CheckResult.
    Checks, in this order: number of columns, number of rows, same rows
    (and their order if order_matters), swapped columns, different values."""
    if expected and actual and len(expected[0]) != len(actual[0]):
        return CheckResult(
            False, "columns",
            f"Your result has {plural(len(actual[0]), 'column')}, "
            f"but the expected result has {len(expected[0])}.",
        )

    if len(expected) != len(actual):
        return CheckResult(
            False, "row_count",
            f"Your result has {plural(len(actual), 'row')}, "
            f"but the expected result has {len(expected)}.",
        )

    if Counter(expected) == Counter(actual):
        if order_matters and expected != actual:
            return CheckResult(
                False, "row_order",
                "Your result has the right rows, but they are in the wrong order.",
            )
        return CheckResult(True, "correct", "Correct!")

    def sorted_values(rows):
        return Counter(tuple(sorted(row, key=repr)) for row in rows)

    if sorted_values(expected) == sorted_values(actual):
        return CheckResult(
            False, "column_order",
            "Your result has the right values, but the columns are in a different order.",
        )

    return CheckResult(
        False, "values",
        "Your result has the right number of rows and columns, "
        "but some of the values are different.",
    )


def check_answer(exercise, student_sql):
    """Runs the student's query and the exercise solution on a fresh read-only
    database and compares them."""
    if not _ALLOWED_START.match(student_sql or ""):
        return CheckResult(
            False, "not_select",
            "Only queries that start with SELECT or WITH are allowed.",
        )

    conn = create_database()
    try:
        conn.execute("PRAGMA query_only = ON")
        expected = run_query(conn, exercise.solution)

        try:
            actual = run_query(conn, student_sql)
        except sqlite3.OperationalError as error:
            if "interrupted" in str(error):
                return CheckResult(
                    False, "too_slow",
                    "Your query took too long and was stopped.",
                )
            return CheckResult(False, "error", f"Your query has an error: {error}")
        except sqlite3.Error as error:
            return CheckResult(False, "error", f"Your query has an error: {error}")
    finally:
        conn.close()

    return compare(expected, actual, exercise.order_matters)