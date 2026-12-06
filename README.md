# SQL Hint Tutor

An AI tutor for SQL exercises that gives **hints instead of solutions**. A student writes a query; the tutor checks it against a reference solution and, if it's wrong, explains the mistake in three steps: a nudge, the idea, then a concrete pointer, without ever writing the correct query.

The key design choice: **the LLM never decides whether an answer is correct.** Code runs both queries and compares the results, code finds the relevant lesson section, and code checks every hint before the student sees it. The LLM only turns that into a short explanation.

```
$ python -m tutor.hint customers-without-orders "SELECT c.name FROM customers c JOIN orders o ON o.customer_id = c.id"
Checker: Your result has 12 rows, but the expected result has 2.
Lesson sections: INNER JOIN, LEFT JOIN

Hint 1: Are you using a join that only returns rows with matching orders?
        What could you add to keep customers that don't have any matching order rows?
```

## How it works

```mermaid
flowchart LR
    S["Student's query"] --> C["checker.py<br/>run both queries in read-only SQLite,<br/>compare the results"]
    C -->|correct| OK["Correct!<br/>(no LLM call)"]
    C -->|wrong| R["retrieval.py<br/>BM25 search in this<br/>exercise's lesson"]
    R --> P["hint.py<br/>prompt for level 1, 2 or 3"]
    P --> L["LLM"]
    L --> G{"guard.py<br/>does the hint reveal<br/>the solution?"}
    G -->|no| H["Hint for the student"]
    G -->|yes, twice| F["Fallback hint<br/>written by code"]
    G -->|yes, once| L
```

| Step | What it does |
|---|---|
| **Checker** | Runs the student's query and the reference solution on the same in-memory SQLite database. Only `SELECT` and `WITH` are allowed, the connection is read-only, and a step limit stops runaway queries. Results are compared as multisets, with row order checked only when the exercise asks for sorting. The checker tells the student *what* is wrong (wrong columns, wrong number of rows, wrong order, swapped columns, wrong values, or the SQL error), which is also what the LLM gets. |
| **Retrieval** | A BM25 index, written from scratch, over the lesson sections. The search text is the exercise, the student's query and the SQL error, and only the exercise's own lesson is searched. |
| **Hint levels** | Level 1 asks a question that points to the right part of the query. Level 2 explains the concept in general, on a different example. Level 3 says concretely what to change, and is meant as the last resort. Each level sees the hints already given. |
| **Guard** | Checks every hint with code: it runs any SQL in the hint and rejects it if it **solves** the exercise, rejects any code block, and rejects 5 or more tokens in a row **copied** from the solution (the student's own query may be quoted). A rejected hint is regenerated once; if that leaks too, the student gets a safe hint written by code. |
| **API** | FastAPI service with a small web page. `/check` never calls the LLM. Hints are limited to 60 per hour for the whole demo, to protect the free LLM quota. |

Any OpenAI-compatible API works (Groq, Gemini, OpenAI, a local Ollama): the address, key and model come from `.env`. The demo uses `openai/gpt-oss-120b` on Groq.

## Evaluation

A tutor that gives away the answer is useless, and you can't see that from a few manual tries, so the project measures it. `eval/cases.json` holds 16 typical student mistakes across all 7 exercises (a missing `ORDER BY`, `= NULL` instead of `IS NULL`, `COUNT` in `WHERE`, `SUM(price)` instead of `SUM(quantity * price)`...), each with the lesson section a teacher would point to. `python -m tutor.evaluate` asks for a hint at every level, the way a student who keeps asking would, and reports:

1. **Retrieval:** is the expected lesson section in the top 2 results? (no LLM)
2. **Guard:** how often the LLM wrote SQL from the solution anyway.
3. **Judge:** a second LLM (`openai/gpt-oss-20b`) decides whether each hint gives the fix away *in words*, which the guard can't catch.

The judge was tested first on 10 hand-labelled hints, half of them borderline cases from a real run: it agreed on 9. An earlier, vaguer judge prompt scored 6 of 6 on easy examples but was too strict on real hints, so the labelled set now includes hard cases.

**Result of one prompt change.** The first run showed that level-2 hints, which should only explain a concept, usually applied it directly to the student's query. Only the level-1 and level-2 instructions were changed, and the same judge rated both runs (the old hints were re-judged from the saved CSV):

| Level | Hints that gave the fix away, before | After |
|---|---|---|
| 1 | 1 / 16 (6%) | **0 / 16 (0%)** |
| 2 | 11 / 16 (69%) | **6 / 16 (38%)** |
| 3 | 16 / 16 | 16 / 16 (by design: the last resort) |

Retrieval found the expected section for 10 of 16 cases in the top 2, and 12 of 16 in the top 3. In the last run the guard rejected 2 of 50 drafts: the model rarely writes SQL, it leaks in words, which is why the judge is needed. Every hint, with the judge's reason, is in `eval/results/`.

## Known limitations

These came out of the evaluation, and they are the next things to work on:

- **A hint can be safe but misleading.** For a `LEFT JOIN` that counts customers without orders, two hints suggested filtering groups whose count is zero, but `COUNT(*)` is 1 for those customers. The judge rated them OK because they don't reveal the solution. The evaluation measures leaks, not whether a hint points in the right direction; that is the next metric to add.
- **Lexical search misses synonyms.** For `SELECT *` in the Chicago exercise, BM25 ranks "Combining conditions" first because it contains the word *Chicago*. With the new level-2 prompt, which leans on the lesson's example, a retrieval miss also makes the hint worse.
- **One correct-by-accident case.** The products under $50 happen to be stored in price order, so a query without `ORDER BY` passes that exercise. The test set avoids it, but the checker can't tell.
- **Small evaluation.** 16 cases and one run per configuration, with a model that is not deterministic. The judge is a little lenient with leading questions, so the level-1 number is probably slightly optimistic.
- **Level 3 is concrete on purpose.** For a one-character mistake (`>=` instead of `>`), any concrete pointer is the fix.
- **The rate limit lives in memory**, which is fine for one small instance but not for several.

## Getting started

Requires Python 3.11+ and a free API key from an OpenAI-compatible provider, for example [Groq](https://console.groq.com).

```bash
git clone https://github.com/Bab1cc/sql-hint-tutor.git
cd sql-hint-tutor
pip install -r requirements.txt
cp .env.example .env        # then put your own key in .env
```

`.env` is in `.gitignore`; only `.env.example`, with a placeholder key, is in the repository.

```bash
python -m uvicorn tutor.api:create_app --factory --reload   # http://127.0.0.1:8000, API docs at /docs
python -m tutor.hint                                        # three hints for an example mistake
python -m tutor.retrieval total revenue quantity times price
python -m tutor.evaluate --retrieval-only                   # free, no LLM calls
python -m tutor.evaluate --label my-run                     # full evaluation, about 10 minutes on the free Groq plan
```

## Testing

```bash
python -m pytest
```

181 `pytest` tests. None of them call a real LLM: the tutor receives its LLM client from outside, so tests pass a `FakeLLM` with prepared replies, and the evaluation's rate limiting runs on a fake clock. The tests cover result comparison (row order, swapped columns, rounding, slow and forbidden queries), BM25 ranking, the prompt layout, every guard rule on real hints from the model, retries and the fallback, every API endpoint and status code, and the evaluation pipeline end to end.

## Project structure

```
├── course/
│   ├── lessons/          # 3 lessons in Markdown, split into 16 sections for search
│   └── exercises.json    # 7 exercises with reference solutions
├── tutor/
│   ├── database.py       # the practice database (customers, products, orders, order_items)
│   ├── exercises.py      # loads and validates the exercises
│   ├── checker.py        # runs and compares queries
│   ├── retrieval.py      # BM25 search over lesson sections
│   ├── llm.py            # OpenAI-compatible client, .env config, FakeLLM for tests
│   ├── hint.py           # prompts, hint levels, the whole flow
│   ├── guard.py          # blocks hints that reveal the solution
│   ├── ratelimit.py      # hint limit for the public demo
│   ├── api.py            # FastAPI service
│   └── evaluate.py       # evaluation with an LLM judge
├── static/index.html     # the web page
├── eval/
│   ├── cases.json            # 16 typical mistakes
│   ├── judge_examples.json   # hand-labelled hints for testing the judge
│   └── results/              # every evaluated hint, and the summary tables
└── tests/
```

## Roadmap

- A second judge question: does the hint point toward a correct fix?
- Better retrieval: try the top 3 sections, or add embeddings next to BM25.
- More exercises and lessons (window functions, subqueries).
- Per-student progress and hint history on the server.