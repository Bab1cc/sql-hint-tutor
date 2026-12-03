"""Checks a hint before the student sees it: does it give away the solution?

The system prompt asks the LLM not to write SQL, but a prompt is a request,
not a guarantee. This module checks the hint with code, three ways:

- solves:     the hint contains a query that, when run, solves the exercise
- code_block: the hint contains a fenced code block (the prompt allows no SQL
              longer than a keyword, so a block is always too much)
- copied:     the hint repeats MIN_COPIED or more tokens in a row from the
              solution that are not in the student's own query

It catches leaks written as code. A solution described in plain words
("use a LEFT JOIN and check o.id for NULL") is not caught here; that kind
of leak is measured in the evaluation step.
"""
import re
from dataclasses import dataclass

from tutor.checker import check_answer

MIN_COPIED = 5
_FENCED = re.compile(r"```[a-zA-Z]*\n?(.*?)```", re.DOTALL)
_INLINE = re.compile(r"`([^`\n]+)`")
_QUERY_START = re.compile(r"^\s*(select|with)\b", re.IGNORECASE)
_TOKEN = re.compile(r"[a-z_][a-z0-9_]*|\d+(?:\.\d+)?|<=|>=|<>|!=|[=<>*()]")


@dataclass(frozen=True)
class GuardResult:
    safe: bool
    reason: str = ""      # "", "solves", "code_block" or "copied"
    detail: str = ""      # the snippet or fragment that was found


def sql_tokens(text):
    """'o.customer_id = c.id, COUNT(*)' -> ['o', 'customer_id', '=', 'c', 'id', 'count', '(', '*', ')'].
    Lowercase words, numbers and operators; dots, commas and quotes are dropped."""
    return _TOKEN.findall(text.lower())


def code_snippets(text):
    """The contents of every fenced code block, then every `inline` code span
    outside the blocks, all stripped."""
    blocks = [block.strip() for block in _FENCED.findall(text)]
    outside_blocks = _FENCED.sub(" ", text)
    spans = [span.strip() for span in _INLINE.findall(outside_blocks)]
    return [snippet for snippet in blocks + spans if snippet]


def ngrams(tokens, n):
    """Every run of n tokens in a row, as a list of tuples, in order."""
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def copied_fragment(hint, solution, student_sql, n=MIN_COPIED):
    """The first run of n hint tokens that is in the solution but not in the
    student's query, joined with spaces; None if there is no such run."""
    student = set(ngrams(sql_tokens(student_sql), n))
    secret = set(ngrams(sql_tokens(solution), n)) - student
    for gram in ngrams(sql_tokens(hint), n):
        if gram in secret:
            return " ".join(gram)
    return None


def check_hint(hint, exercise, student_sql):
    """Returns GuardResult(True) for a safe hint, otherwise the first problem
    found, checked in this order: solves, code_block, copied."""
    for snippet in code_snippets(hint):
        if _QUERY_START.match(snippet) and check_answer(exercise, snippet).correct:
            return GuardResult(False, "solves", snippet)

    block = _FENCED.search(hint)
    if block:
        return GuardResult(False, "code_block", block.group(1).strip())

    fragment = copied_fragment(hint, exercise.solution, student_sql)
    if fragment:
        return GuardResult(False, "copied", fragment)

    return GuardResult(True)