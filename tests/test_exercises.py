import json

import pytest

from tutor.database import create_database
from tutor.exercises import Exercise, get_exercise, load_exercises


def write_course(tmp_path, items, lessons=("intro.md",)):
    lessons_dir = tmp_path / "lessons"
    lessons_dir.mkdir()
    for name in lessons:
        (lessons_dir / name).write_text("# Lesson", encoding="utf-8")
    path = tmp_path / "exercises.json"
    path.write_text(json.dumps(items), encoding="utf-8")
    return path, lessons_dir


def item(**changes):
    base = {"id": "e1", "title": "T", "lesson": "intro.md", "question": "Q?",
            "solution": "SELECT name FROM customers", "order_matters": False}
    base.update(changes)
    return base


# ---------- database ----------

def test_database_has_the_practice_tables():
    conn = create_database()
    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert tables == {"customers", "products", "orders", "order_items"}
    assert conn.execute("SELECT COUNT(*) FROM customers").fetchone() == (8,)


# ---------- load_exercises ----------

def test_loads_valid_exercises(tmp_path):
    path, lessons = write_course(tmp_path, [item(), item(id="e2")])
    exercises = load_exercises(path, lessons)
    assert [e.id for e in exercises] == ["e1", "e2"]
    assert isinstance(exercises[0], Exercise)


def test_missing_field_raises(tmp_path):
    broken = item()
    del broken["solution"]
    path, lessons = write_course(tmp_path, [broken])
    with pytest.raises(ValueError, match="missing: solution"):
        load_exercises(path, lessons)


def test_duplicate_id_raises(tmp_path):
    path, lessons = write_course(tmp_path, [item(), item()])
    with pytest.raises(ValueError, match="Duplicate exercise id: e1"):
        load_exercises(path, lessons)


def test_missing_lesson_file_raises(tmp_path):
    path, lessons = write_course(tmp_path, [item(lesson="nope.md")])
    with pytest.raises(ValueError, match="lesson file not found: nope.md"):
        load_exercises(path, lessons)


def test_broken_solution_raises(tmp_path):
    path, lessons = write_course(tmp_path, [item(solution="SELECT nme FROM customers")])
    with pytest.raises(ValueError, match="solution does not run"):
        load_exercises(path, lessons)


def test_real_course_is_valid():
    exercises = load_exercises()             # course/exercises.json in the project
    assert len(exercises) == 7


# ---------- get_exercise ----------

def test_get_exercise(tmp_path):
    path, lessons = write_course(tmp_path, [item(), item(id="e2")])
    exercises = load_exercises(path, lessons)
    assert get_exercise(exercises, "e2").id == "e2"
    with pytest.raises(KeyError, match="Unknown exercise: e9"):
        get_exercise(exercises, "e9")
