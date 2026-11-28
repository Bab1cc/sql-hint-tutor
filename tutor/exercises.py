"""Loads the exercises and checks that every one of them is usable."""
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from tutor.database import create_database

COURSE_DIR = Path("course")
EXERCISES_FILE = COURSE_DIR / "exercises.json"
LESSONS_DIR = COURSE_DIR / "lessons"
REQUIRED_FIELDS = ["id", "title", "lesson", "question", "solution", "order_matters"]


@dataclass(frozen=True)
class Exercise:
    id: str
    title: str
    lesson: str
    question: str
    solution: str
    order_matters: bool


def load_exercises(path=EXERCISES_FILE, lessons_dir=LESSONS_DIR):
    """Reads exercises.json and returns a list of Exercise objects.

    Raises ValueError with a clear message when an exercise:
      - is missing one of REQUIRED_FIELDS     -> "Exercise 3 is missing: solution"
      - has an id that was already used       -> "Duplicate exercise id: e1"
      - points to a lesson file that doesn't exist
                                              -> "Exercise e1: lesson file not found: x.md"
      - has a solution that doesn't run on the practice database
                                              -> "Exercise e1: solution does not run: <error>"
    """
    items = json.loads(Path(path).read_text(encoding="utf-8"))
    conn = create_database()
    exercises = []
    seen_ids = set()

    try:
        for position, item in enumerate(items, start=1):
            missing = [f for f in REQUIRED_FIELDS if f not in item]
            if missing:
                raise ValueError(f"Exercise {position} is missing: {', '.join(missing)}")

            exercise = Exercise(**{f: item[f] for f in REQUIRED_FIELDS})

            if exercise.id in seen_ids:
                raise ValueError(f"Duplicate exercise id: {exercise.id}")
            seen_ids.add(exercise.id)

            if not (Path(lessons_dir) / exercise.lesson).is_file():
                raise ValueError(
                    f"Exercise {exercise.id}: lesson file not found: {exercise.lesson}"
                )

            try:
                conn.execute(exercise.solution).fetchall()
            except sqlite3.Error as error:
                raise ValueError(
                    f"Exercise {exercise.id}: solution does not run: {error}"
                ) from error

            exercises.append(exercise)
    finally:
        conn.close()

    return exercises


def get_exercise(exercises, exercise_id):
    """The exercise with this id. Raises KeyError('Unknown exercise: <id>') if there is none."""
    for exercise in exercises:
        if exercise.id == exercise_id:
            return exercise
    raise KeyError(f"Unknown exercise: {exercise_id}")


if __name__ == "__main__":
    for exercise in load_exercises():
        print(f"{exercise.id:<26} {exercise.lesson:<20} {exercise.title}")
