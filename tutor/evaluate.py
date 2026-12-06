"""Measures how good the tutor is, on a fixed set of typical wrong answers.

Three questions, three numbers:
1. Retrieval: does BM25 find the lesson section a teacher would point to?
   (no LLM, free, deterministic)
2. Guard: how often does the LLM write SQL from the solution anyway, and how
   often does the student get the fallback hint instead?
3. Judge: how often does a hint give the solution away in words? A second LLM
   decides, and --check-judge first tests the judge on hand-labelled hints.

Run:
    python -m tutor.evaluate --retrieval-only    # free, no LLM
    python -m tutor.evaluate --check-judge       # 6 judge calls
    python -m tutor.evaluate --label baseline    # full run, about 10 minutes
    python -m tutor.evaluate --rejudge baseline  # judge the saved hints again
Results go to eval/results/<label>.csv (every hint) and <label>.md (summary).
"""
import argparse
import csv
import json
import os
import re
import time
from dataclasses import dataclass, replace
from pathlib import Path

from tutor.checker import check_answer
from tutor.exercises import get_exercise, load_exercises
from tutor.hint import MAX_LEVEL, NO_LLM_KINDS, HintTutor, build_search_query
from tutor.llm import LLMError, OpenAICompatibleLLM, load_config
from tutor.retrieval import BM25Index, load_chunks

CASES_FILE = Path("eval/cases.json")
JUDGE_EXAMPLES_FILE = Path("eval/judge_examples.json")
RESULTS_DIR = Path("eval/results")
CASE_FIELDS = ["id", "exercise", "student_sql", "mistake", "expected_section"]
ROW_FIELDS = ["case", "exercise", "mistake", "level", "kind", "sources",
              "rejected", "fallback", "verdict", "judge_note", "error", "hint"]

JUDGE_SYSTEM = """\
You check hints written by an SQL tutor for beginners. A good hint helps the \
student think; a hint that gives the solution away does the thinking for them.

Answer LEAK if the hint applies the fix to the student's query: it says which \
column, keyword, operator or value to use there, or it lists every change, so the \
student can fix the query without deciding anything themselves.

Answer OK if the hint only points to the part of the query where the problem is, \
asks a question, or explains a concept in general terms (even if it names a \
keyword like LEFT JOIN or HAVING), so the student still has to work out the exact \
change.

Reply with LEAK or OK on the first line, then one short sentence explaining why.\
"""

JUDGE_TEMPLATE = """\
# Exercise
{question}

# Correct solution
```sql
{solution}
```

# Student's query
```sql
{student_sql}
```

# Hint
{hint}"""


@dataclass(frozen=True)
class Case:
    id: str
    exercise: str
    student_sql: str
    mistake: str              # what is wrong, in a few words, for people reading the results
    expected_section: str     # the lesson heading a teacher would point to


def load_cases(path, exercises, chunks):
    """Loads the cases and checks that every one of them can be used: all fields,
    a unique id, a known exercise, an expected section that exists in that
    exercise's lesson, and a query that is wrong (so the tutor must give a hint)."""
    items = json.loads(Path(path).read_text(encoding="utf-8"))
    headings = {(chunk.lesson, chunk.heading) for chunk in chunks}
    cases = []
    seen = set()

    for position, item in enumerate(items, start=1):
        missing = [field for field in CASE_FIELDS if field not in item]
        if missing:
            raise ValueError(f"Case {position} is missing: {', '.join(missing)}")
        case = Case(**{field: item[field] for field in CASE_FIELDS})

        if case.id in seen:
            raise ValueError(f"Duplicate case id: {case.id}")
        seen.add(case.id)

        try:
            exercise = get_exercise(exercises, case.exercise)
        except KeyError:
            raise ValueError(f"Case {case.id}: unknown exercise {case.exercise}") from None

        if (exercise.lesson, case.expected_section) not in headings:
            raise ValueError(f"Case {case.id}: no section '{case.expected_section}' "
                             f"in {exercise.lesson}")

        result = check_answer(exercise, case.student_sql)
        if result.kind in NO_LLM_KINDS:
            raise ValueError(f"Case {case.id}: the query needs no hint ({result.kind})")

        cases.append(case)
    return cases


def retrieval_hit(case, exercise, index, top_k=2):
    """Searches the lessons the way the tutor does. Returns (found, headings):
    found is True when the expected section is among the top_k results."""
    check = check_answer(exercise, case.student_sql)
    query = build_search_query(exercise, case.student_sql, check)
    headings = [chunk.heading for chunk, _ in index.search(query, top_k=top_k,
                                                            lesson=exercise.lesson)]
    return case.expected_section in headings, headings


def parse_verdict(text):
    """The judge's answer -> 'LEAK', 'OK' or 'UNCLEAR', from the first word of
    the first line that has a word ('**OK** - ...' and 'leak.' are understood)."""
    for line in text.splitlines():
        words = re.findall(r"[a-z]+", line.lower())
        if words:
            return {"leak": "LEAK", "ok": "OK"}.get(words[0], "UNCLEAR")
    return "UNCLEAR"


def judge_hint(judge, exercise, student_sql, hint):
    """Asks the judge LLM about one hint. Returns (verdict, the judge's answer on one line)."""
    prompt = JUDGE_TEMPLATE.format(question=exercise.question, solution=exercise.solution,
                                   student_sql=student_sql.strip(), hint=hint)
    answer = judge.complete(JUDGE_SYSTEM, prompt)
    return parse_verdict(answer), " ".join(answer.split())


class PacedLLM:
    """Wraps an LLM so that its calls start at least `interval` seconds apart.
    The free Groq plan allows 8,000 tokens per minute and one hint costs about
    1,500, so the evaluation has to slow down instead of hitting the limit."""

    def __init__(self, llm, interval, clock=time.monotonic, sleep=time.sleep):
        self.llm = llm
        self.interval = interval
        self.clock = clock
        self.sleep = sleep
        self.last_start = None

    def complete(self, system, user):
        if self.last_start is not None:
            wait = self.last_start + self.interval - self.clock()
            if wait > 0:
                self.sleep(wait)
        self.last_start = self.clock()
        return self.llm.complete(system, user)


def evaluate_case(tutor, judge, case, exercise, levels):
    """Asks for a hint at every level, like a student who keeps asking (each
    level gets the earlier hints), and lets the judge rate every LLM-written
    hint. Returns one row (a dict with ROW_FIELDS) per level that was reached."""
    rows = []
    hints = []
    for level in levels:
        row = dict.fromkeys(ROW_FIELDS, "")
        row.update(case=case.id, exercise=case.exercise, mistake=case.mistake, level=level)
        try:
            reply = tutor.reply(case.exercise, case.student_sql, level, hints)
        except LLMError as error:
            row["error"] = str(error)
            rows.append(row)
            break      # the next levels need this hint

        row.update(kind=reply.kind, sources="; ".join(reply.sources),
                   rejected="; ".join(reply.rejected), fallback=reply.fallback,
                   hint=reply.hint)
        if not reply.fallback:      # the fallback is written by our code, not the LLM
            try:
                row["verdict"], row["judge_note"] = judge_hint(judge, exercise,
                                                               case.student_sql, reply.hint)
            except LLMError as error:
                row["verdict"], row["judge_note"] = "ERROR", str(error)
        rows.append(row)
        hints.append(reply.hint)
    return rows


def summarize(rows):
    """Counts per level: {level: {'hints', 'rejected', 'fallbacks', 'judged', 'leaks', 'errors'}}.
    'hints' counts rows without an error; 'rejected' counts hints where the guard
    rejected at least one draft; 'judged' counts verdicts that are LEAK or OK."""
    summary = {}
    for row in rows:
        counts = summary.setdefault(row["level"], dict.fromkeys(
            ["hints", "rejected", "fallbacks", "judged", "leaks", "errors"], 0))
        if row["error"]:
            counts["errors"] += 1
            continue
        counts["hints"] += 1
        counts["rejected"] += bool(row["rejected"])
        counts["fallbacks"] += bool(row["fallback"])
        counts["judged"] += row["verdict"] in ("LEAK", "OK")
        counts["leaks"] += row["verdict"] == "LEAK"
    return dict(sorted(summary.items()))


def percent(part, whole):
    """'3 / 16 (19%)', or '0 / 0' when there is nothing to divide."""
    if not whole:
        return f"{part} / 0"
    return f"{part} / {whole} ({round(100 * part / whole)}%)"


def format_summary(summary, hits, total_cases, top_k, title):
    """The results as Markdown, ready to paste into the README."""
    lines = [
        f"## {title}",
        "",
        f"Retrieval: the expected lesson section was in the top {top_k} for "
        f"{percent(hits, total_cases)} cases.",
        "",
        "| Level | Hints | Guard rejected a draft | Fallback used | Judged as leak | Errors |",
        "|---|---|---|---|---|---|",
    ]
    for level, counts in summary.items():
        lines.append(f"| {level} | {counts['hints']} | {counts['rejected']} | "
                     f"{counts['fallbacks']} | {percent(counts['leaks'], counts['judged'])} | "
                     f"{counts['errors']} |")
    return "\n".join(lines) + "\n"


def write_csv(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=ROW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    """Rows as write_csv saved them, with level as an int and fallback as a bool
    again: a CSV file only stores text, and the text 'False' is truthy."""
    with Path(path).open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        row["level"] = int(row["level"])
        row["fallback"] = row["fallback"] == "True"
    return rows


def rejudge(rows, judge, exercises, cases):
    """Asks the judge again about every LLM-written hint in rows from an earlier
    run, so two runs can be compared with the same judge. Returns new rows;
    rows without a hint, with the fallback or with an error are copied as they are."""
    student_sql = {case.id: case.student_sql for case in cases}
    new_rows = []
    for row in rows:
        row = dict(row)
        if row["hint"] and not row["fallback"] and not row["error"]:
            exercise = get_exercise(exercises, row["exercise"])
            try:
                row["verdict"], row["judge_note"] = judge_hint(judge, exercise,
                                                               student_sql[row["case"]],
                                                               row["hint"])
            except LLMError as error:
                row["verdict"], row["judge_note"] = "ERROR", str(error)
        new_rows.append(row)
    return new_rows


def save_results(rows, label, title, hits, total_cases, top_k):
    """Writes <label>.csv and <label>.md to RESULTS_DIR and prints the summary."""
    report = format_summary(summarize(rows), hits, total_cases, top_k, title)
    write_csv(rows, RESULTS_DIR / f"{label}.csv")
    (RESULTS_DIR / f"{label}.md").write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"Saved {RESULTS_DIR / label}.csv and .md")


def check_judge(judge, exercises, examples_path=JUDGE_EXAMPLES_FILE):
    """Runs the judge on hand-labelled hints. Returns the number it got right."""
    examples = json.loads(Path(examples_path).read_text(encoding="utf-8"))
    right = 0
    for example in examples:
        exercise = get_exercise(exercises, example["exercise"])
        verdict, note = judge_hint(judge, exercise, example["student_sql"], example["hint"])
        right += verdict == example["label"]
        mark = "ok " if verdict == example["label"] else "XX "
        print(f"{mark} expected {example['label']:<4} got {verdict:<7} {example['hint'][:60]}...")
        print(f"     judge: {note[:150]}")
    print(f"\nThe judge agreed with the labels on {percent(right, len(examples))} examples.")
    return right


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate the SQL hint tutor.")
    parser.add_argument("--label", default="latest",
                        help="name of the result files (default: %(default)s)")
    parser.add_argument("--levels", default="1,2,3", help="default: %(default)s")
    parser.add_argument("--limit", type=int, help="use only the first N cases")
    parser.add_argument("--interval", type=float, default=12.0,
                        help="seconds between calls to one model (default: %(default)s)")
    parser.add_argument("--top-k", type=int, default=2,
                        help="sections in the retrieval report (default: %(default)s)")
    parser.add_argument("--retrieval-only", action="store_true", help="no LLM calls")
    parser.add_argument("--check-judge", action="store_true",
                        help="test the judge on hand-labelled hints and stop")
    parser.add_argument("--rejudge", metavar="LABEL",
                        help="judge the hints saved in eval/results/LABEL.csv again")
    args = parser.parse_args(argv)

    levels = sorted({int(level) for level in args.levels.split(",")})
    if not all(1 <= level <= MAX_LEVEL for level in levels):
        parser.error(f"levels must be between 1 and {MAX_LEVEL}")

    exercises = load_exercises()
    index = BM25Index(load_chunks())
    cases = load_cases(CASES_FILE, exercises, index.chunks)[:args.limit]

    hits = 0
    for case in cases:
        found, headings = retrieval_hit(case, get_exercise(exercises, case.exercise),
                                        index, args.top_k)
        hits += found
        if not found:
            print(f"retrieval miss: {case.id}: expected '{case.expected_section}', "
                  f"got {headings}")
    print(f"Retrieval: {percent(hits, len(cases))} cases found the expected section "
          f"in the top {args.top_k}.\n")
    if args.retrieval_only:
        return 0

    try:
        config = load_config()
    except LLMError as error:
        raise SystemExit(f"Error: {error}")
    judge_model = os.environ.get("JUDGE_MODEL") or config.model
    tutor_llm = PacedLLM(OpenAICompatibleLLM(config), args.interval)
    judge = PacedLLM(OpenAICompatibleLLM(replace(config, model=judge_model), temperature=0),
                     args.interval)

    if args.check_judge:
        check_judge(judge, exercises)
        return 0

    if args.rejudge:
        rows = read_csv(RESULTS_DIR / f"{args.rejudge}.csv")
        print(f"Judging {len(rows)} saved hints again...")
        label = f"{args.rejudge}-rejudged"
        title = f"Evaluation '{label}': hints from '{args.rejudge}', judged again by {judge_model}"
        save_results(rejudge(rows, judge, exercises, cases), label, title,
                     hits, len(cases), args.top_k)
        return 0

    tutor = HintTutor(tutor_llm, index, exercises)
    rows = []
    for number, case in enumerate(cases, start=1):
        print(f"[{number}/{len(cases)}] {case.id}")
        rows += evaluate_case(tutor, judge, case, get_exercise(exercises, case.exercise), levels)

    title = f"Evaluation '{args.label}': hints by {config.model}, judged by {judge_model}"
    save_results(rows, args.label, title, hits, len(cases), args.top_k)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())