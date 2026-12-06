"""The tutor as a web service, built with FastAPI.

Run locally:
    python -m uvicorn tutor.api:create_app --factory --reload
Then open http://127.0.0.1:8000 for the tutor page, or http://127.0.0.1:8000/docs
to try every endpoint in the browser.

The routes are plain `def`, not `async def`: checking a query and calling the
LLM are blocking calls, and FastAPI runs plain `def` routes in a thread pool,
so one slow LLM call doesn't freeze the whole server.
"""
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from tutor.checker import check_answer
from tutor.exercises import get_exercise, load_exercises
from tutor.hint import MAX_LEVEL, HintTutor
from tutor.llm import LLMError
from tutor.ratelimit import RateLimiter

MAX_SQL_LENGTH = 2000
MAX_HINT_LENGTH = 1000
LLM_DOWN = "The hint service is not available right now. Try again in a minute."
TOO_MANY = "The demo has given a lot of hints in the last hour. Try again in a few minutes."
HINT_LIMIT = 60          # hints per hour for the whole demo, to protect the free LLM quota
HINT_WINDOW = 3600
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


# --- request bodies: FastAPI validates them and answers 422 when they're wrong ---

class AnswerIn(BaseModel):
    sql: str = Field(min_length=1, max_length=MAX_SQL_LENGTH)


class HintIn(AnswerIn):
    level: int = Field(default=1, ge=1, le=MAX_LEVEL)
    previous_hints: list[Annotated[str, Field(max_length=MAX_HINT_LENGTH)]] = Field(
        default_factory=list, max_length=MAX_LEVEL - 1)


# --- responses: only these fields are sent, so the solution can never leak out ---

class ExerciseOut(BaseModel):
    id: str
    title: str
    lesson: str
    question: str
    order_matters: bool


class CheckOut(BaseModel):
    correct: bool
    kind: str
    message: str


class HintOut(CheckOut):
    level: int
    hint: str
    sources: list[str]


def to_exercise_out(exercise):
    """The public part of an Exercise: everything except the solution."""
    return ExerciseOut(id=exercise.id, title=exercise.title, lesson=exercise.lesson,
                       question=exercise.question, order_matters=exercise.order_matters)


def build_tutor():
    """The real tutor: LLM settings from .env, lessons and exercises from course/."""
    from tutor.llm import OpenAICompatibleLLM, load_config
    from tutor.retrieval import BM25Index, load_chunks

    return HintTutor(OpenAICompatibleLLM(load_config()),
                     BM25Index(load_chunks()), load_exercises())


def create_app(tutor=None, limiter=None):
    """Builds the app. uvicorn calls create_app() (because of --factory), which
    makes the real tutor; tests pass a tutor with a FakeLLM instead, and can
    pass their own limiter."""
    if tutor is None:
        tutor = build_tutor()
    if limiter is None:
        limiter = RateLimiter(HINT_LIMIT, HINT_WINDOW)

    app = FastAPI(title="SQL Hint Tutor",
                  description="Checks SQL answers and gives hints instead of solutions.")

    def find(exercise_id):
        try:
            return get_exercise(tutor.exercises, exercise_id)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"Unknown exercise: {exercise_id}") from None

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/schema")
    def schema():
        return {"tables": tutor.schema.splitlines()}

    @app.get("/exercises", response_model=list[ExerciseOut])
    def list_exercises():
        return [to_exercise_out(exercise) for exercise in tutor.exercises]

    @app.get("/exercises/{exercise_id}", response_model=ExerciseOut)
    def exercise_details(exercise_id: str):
        return to_exercise_out(find(exercise_id))

    @app.post("/exercises/{exercise_id}/check", response_model=CheckOut)
    def check(exercise_id: str, answer: AnswerIn):
        result = check_answer(find(exercise_id), answer.sql)
        return CheckOut(correct=result.correct, kind=result.kind, message=result.message)

    @app.post("/exercises/{exercise_id}/hint", response_model=HintOut)
    def hint(exercise_id: str, body: HintIn):
        find(exercise_id)
        if not limiter.allow():      # after find(), so an unknown exercise uses nothing
            raise HTTPException(status_code=429, detail=TOO_MANY,
                                headers={"Retry-After": str(limiter.retry_after())})
        try:
            reply = tutor.reply(exercise_id, body.sql, body.level, body.previous_hints)
        except LLMError:
            raise HTTPException(status_code=503, detail=LLM_DOWN) from None
        return HintOut(correct=reply.correct, kind=reply.kind, message=reply.message,
                       level=reply.level, hint=reply.hint, sources=list(reply.sources))

    return app