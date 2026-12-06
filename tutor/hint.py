"""Turns a wrong answer into a hint: check -> search the lessons -> ask the LLM.

The code decides WHAT is wrong (checker.py) and WHICH lesson sections matter
(retrieval.py). The LLM only turns that into a short explanation for the
student, at one of three levels, from a gentle nudge to a concrete pointer.
"""
from dataclasses import dataclass

from tutor.checker import check_answer
from tutor.database import create_database
from tutor.exercises import get_exercise
from tutor.guard import check_hint

MAX_LEVEL = 3
NO_LLM_KINDS = {"correct", "not_select"}   # the checker's message is already the answer
MAX_ATTEMPTS = 2                           # LLM calls per hint before the fallback is used
RETRY_NOTE = """

# Your previous hint was rejected
It showed SQL from the solution. Write a new hint with no SQL code at all, only words."""

SYSTEM_PROMPT = """\
You are a patient SQL tutor for beginners. A student is working on an exercise \
and their query is wrong. Your job is to help them find the mistake themselves.

Rules:
- Never write the correct query, and never write a corrected version of the \
student's query. Do not show any SQL longer than a single keyword or function \
name, like LEFT JOIN or HAVING.
- The reference solution is secret. Use it only to understand the mistake; \
never quote it or copy any part of it.
- Explain only with ideas from the lesson sections you are given.
- Talk to the student directly, in 2 to 4 short sentences, in plain English.
- Don't repeat a hint the student has already received; go one step further.\
"""

LEVEL_INSTRUCTIONS = {
    1: "Ask one or two short questions that point to the part of the query where "
       "the problem is. Don't mention the correct column, keyword, operator or value.",
    2: "Name the SQL concept the student needs and explain in general how it works, "
       "with the lesson's example or another table, not the student's query. Don't "
       "say which column, operator or value to use in their query.",
    3: "Say concretely what to change in the student's query (which clause, and "
       "what it should do instead), but still don't write the query.",
}


@dataclass(frozen=True)
class TutorReply:
    correct: bool
    kind: str               # the checker's kind: correct, error, row_count, ...
    level: int              # 0 when no hint was needed
    message: str            # the checker's factual message
    hint: str               # what the student sees ("" when no hint was needed)
    sources: tuple = ()     # headings of the lesson sections given to the LLM
    rejected: tuple = ()    # guard reasons for every draft that was not shown
    fallback: bool = False  # True when every draft was rejected


def describe_schema(conn):
    """One line per table, in creation order: 'customers(id, name, city)'."""
    tables = [row[0] for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY rowid")]
    lines = []
    for table in tables:
        columns = [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]
        lines.append(f"{table}({', '.join(columns)})")
    return "\n".join(lines)


def build_search_query(exercise, student_sql, check):
    """Text to search the lessons with: the question, the student's SQL and,
    for SQL errors only, the error message."""
    parts = [exercise.question, student_sql]
    if check.kind == "error":
        parts.append(check.message)
    return "\n".join(parts)


def build_user_prompt(exercise, student_sql, check, sections, level, previous_hints, schema):
    """Everything the LLM needs for one hint, as clearly labelled sections."""
    lesson_text = "\n\n".join(chunk.text for chunk in sections) or "(no matching sections)"
    if previous_hints:
        given = "\n".join(f"{i}. {hint}" for i, hint in enumerate(previous_hints, start=1))
    else:
        given = "(none)"

    return f"""\
# Exercise
{exercise.question}

# Tables
{schema}

# Student's query
```sql
{student_sql.strip()}
```

# What the checker found
{check.message}

# Reference solution (secret, never show it)
```sql
{exercise.solution}
```

# Lesson sections
{lesson_text}

# Hints already given
{given}

# Your task
Hint level {level} of {MAX_LEVEL}. {LEVEL_INSTRUCTIONS[level]}"""


def fallback_hint(sections):
    """A safe hint written without the LLM, used when every draft leaked."""
    if sections:
        return (f'Read the lesson section "{sections[0].heading}" again and compare '
                "its example with your query.")
    return "Read the lesson for this exercise again and compare its examples with your query."


class HintTutor:
    def __init__(self, llm, index, exercises):
        self.llm = llm
        self.index = index
        self.exercises = exercises
        conn = create_database()
        try:
            self.schema = describe_schema(conn)
        finally:
            conn.close()

    def reply(self, exercise_id, student_sql, level=1, previous_hints=()):
        """Checks the answer and, if it's wrong, asks the LLM for a hint."""
        if level not in LEVEL_INSTRUCTIONS:
            raise ValueError(f"Hint level must be 1 to {MAX_LEVEL}, got {level}")

        exercise = get_exercise(self.exercises, exercise_id)
        check = check_answer(exercise, student_sql)
        if check.kind in NO_LLM_KINDS:
            return TutorReply(check.correct, check.kind, 0, check.message, "")

        query = build_search_query(exercise, student_sql, check)
        results = self.index.search(query, top_k=2, lesson=exercise.lesson)
        sections = [chunk for chunk, _ in results]

        prompt = build_user_prompt(exercise, student_sql, check, sections,
                                   level, list(previous_hints), self.schema)
        hint, rejected, fallback = self.safe_hint(exercise, student_sql, prompt, sections)
        return TutorReply(False, check.kind, level, check.message, hint,
                          tuple(chunk.heading for chunk in sections), rejected, fallback)

    def safe_hint(self, exercise, student_sql, prompt, sections):
        """Asks the LLM up to MAX_ATTEMPTS times for a hint that passes the guard.
        Returns (hint, tuple of rejected reasons, whether the fallback was used)."""
        rejected = []
        for _ in range(MAX_ATTEMPTS):
            text = prompt + RETRY_NOTE if rejected else prompt
            hint = self.llm.complete(SYSTEM_PROMPT, text)
            verdict = check_hint(hint, exercise, student_sql)
            if verdict.safe:
                return hint, tuple(rejected), False
            rejected.append(verdict.reason)
        return fallback_hint(sections), tuple(rejected), True


if __name__ == "__main__":
    import sys

    from tutor.exercises import load_exercises
    from tutor.llm import LLMError, OpenAICompatibleLLM, load_config
    from tutor.retrieval import BM25Index, load_chunks

    exercise_id = sys.argv[1] if len(sys.argv) > 1 else "customers-without-orders"
    student_sql = sys.argv[2] if len(sys.argv) > 2 else (
        "SELECT c.name FROM customers c JOIN orders o ON o.customer_id = c.id")

    try:
        tutor = HintTutor(OpenAICompatibleLLM(load_config()),
                          BM25Index(load_chunks()), load_exercises())
        hints = []
        for level in range(1, MAX_LEVEL + 1):
            reply = tutor.reply(exercise_id, student_sql, level, hints)
            if level == 1:
                print(f"Checker: {reply.message}")
                if not reply.hint:
                    break
                print(f"Lesson sections: {', '.join(reply.sources)}\n")
            if reply.rejected:
                print(f"(guard rejected: {', '.join(reply.rejected)})")
            print(f"Hint {level}: {reply.hint}\n")
            hints.append(reply.hint)
    except (LLMError, KeyError, ValueError) as error:
        raise SystemExit(f"Error: {error}")