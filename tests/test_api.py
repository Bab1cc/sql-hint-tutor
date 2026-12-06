import pytest
from fastapi.testclient import TestClient

from tutor.api import LLM_DOWN, TOO_MANY, create_app
from tutor.exercises import load_exercises
from tutor.hint import HintTutor
from tutor.llm import FakeLLM, LLMError
from tutor.ratelimit import RateLimiter
from tutor.retrieval import BM25Index, load_chunks

WRONG_JOIN = "SELECT c.name FROM customers c JOIN orders o ON o.customer_id = c.id"
PUBLIC_FIELDS = {"id", "title", "lesson", "question", "order_matters"}


class BrokenLLM:
    """An LLM that is always down."""

    def __init__(self):
        self.calls = 0

    def complete(self, system, user):
        self.calls += 1
        raise LLMError("The LLM request failed: timed out")


@pytest.fixture(scope="module")
def index():
    return BM25Index(load_chunks())


@pytest.fixture(scope="module")
def exercises():
    return load_exercises()


@pytest.fixture
def make_client(index, exercises):
    def make(llm=None, limiter=None):
        llm = llm or FakeLLM(["Which customers can a JOIN return?"])
        return TestClient(create_app(HintTutor(llm, index, exercises), limiter)), llm
    return make


@pytest.fixture
def client(make_client):
    return make_client()[0]


# --- reading ---

def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_list_exercises(client, exercises):
    response = client.get("/exercises")
    assert response.status_code == 200
    data = response.json()
    assert [item["id"] for item in data] == [exercise.id for exercise in exercises]
    assert all(set(item) == PUBLIC_FIELDS for item in data)


def test_solutions_are_never_sent(client, exercises):
    text = client.get("/exercises").text
    for exercise in exercises:
        assert exercise.solution not in text
        assert exercise.solution not in client.get(f"/exercises/{exercise.id}").text


def test_one_exercise(client):
    response = client.get("/exercises/customers-without-orders")
    assert response.status_code == 200
    assert response.json()["title"] == "Customers who never ordered"


def test_unknown_exercise_is_404(client):
    response = client.get("/exercises/nope")
    assert response.status_code == 404
    assert response.json() == {"detail": "Unknown exercise: nope"}


# --- check ---

def test_check_correct_answer(client, exercises):
    solution = exercises[0].solution
    response = client.post(f"/exercises/{exercises[0].id}/check", json={"sql": solution})
    assert response.status_code == 200
    assert response.json() == {"correct": True, "kind": "correct", "message": "Correct!"}


def test_check_wrong_answer(client):
    response = client.post("/exercises/customers-without-orders/check", json={"sql": WRONG_JOIN})
    assert response.json() == {
        "correct": False, "kind": "row_count",
        "message": "Your result has 12 rows, but the expected result has 2.",
    }


def test_check_rejects_other_statements_with_200(client):
    response = client.post("/exercises/chicago-customers/check", json={"sql": "DELETE FROM customers"})
    assert response.status_code == 200
    assert response.json()["kind"] == "not_select"


@pytest.mark.parametrize("body", [{}, {"sql": ""}, {"sql": "SELECT 1 " * 300}, {"sql": 5}])
def test_check_invalid_body_is_422(client, body):
    response = client.post("/exercises/chicago-customers/check", json=body)
    assert response.status_code == 422


def test_check_unknown_exercise_is_404(client):
    response = client.post("/exercises/nope/check", json={"sql": "SELECT 1"})
    assert response.status_code == 404


# --- hint ---

def test_hint_for_wrong_answer(make_client):
    client, llm = make_client()
    response = client.post("/exercises/customers-without-orders/hint", json={"sql": WRONG_JOIN})
    assert response.status_code == 200
    data = response.json()
    assert data["correct"] is False
    assert data["kind"] == "row_count"
    assert data["level"] == 1
    assert data["hint"] == "Which customers can a JOIN return?"
    assert "LEFT JOIN" in data["sources"]
    assert set(data) == {"correct", "kind", "message", "level", "hint", "sources"}
    assert len(llm.calls) == 1


def test_hint_for_correct_answer_needs_no_llm(make_client, exercises):
    client, llm = make_client()
    solution = exercises[0].solution
    data = client.post(f"/exercises/{exercises[0].id}/hint", json={"sql": solution}).json()
    assert (data["correct"], data["level"], data["hint"], data["sources"]) == (True, 0, "", [])
    assert llm.calls == []


def test_hint_level_and_previous_hints_reach_the_tutor(make_client):
    client, llm = make_client()
    body = {"sql": WRONG_JOIN, "level": 2, "previous_hints": ["Look at your JOIN."]}
    data = client.post("/exercises/customers-without-orders/hint", json=body).json()
    assert data["level"] == 2
    assert "1. Look at your JOIN." in llm.calls[0]["user"]


@pytest.mark.parametrize("body", [
    {"sql": WRONG_JOIN, "level": 0},
    {"sql": WRONG_JOIN, "level": 4},
    {"sql": WRONG_JOIN, "previous_hints": ["a", "b", "c"]},
    {"sql": WRONG_JOIN, "previous_hints": ["x" * 1001]},
])
def test_invalid_hint_request_is_422_and_costs_nothing(make_client, body):
    client, llm = make_client()
    response = client.post("/exercises/customers-without-orders/hint", json=body)
    assert response.status_code == 422
    assert llm.calls == []


def test_hint_unknown_exercise_is_404(make_client):
    client, llm = make_client()
    response = client.post("/exercises/nope/hint", json={"sql": WRONG_JOIN})
    assert response.status_code == 404
    assert llm.calls == []


def test_llm_down_is_503(make_client):
    llm = BrokenLLM()
    client, _ = make_client(llm)
    response = client.post("/exercises/customers-without-orders/hint", json={"sql": WRONG_JOIN})
    assert response.status_code == 503
    assert response.json() == {"detail": LLM_DOWN}
    assert llm.calls == 1


def test_check_still_works_when_llm_is_down(make_client, exercises):
    client, _ = make_client(BrokenLLM())
    response = client.post(f"/exercises/{exercises[0].id}/check", json={"sql": exercises[0].solution})
    assert response.json()["correct"] is True


# --- page, schema and rate limit (step 9) ---

def test_home_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "<title>SQL Hint Tutor</title>" in response.text


def test_schema(client):
    response = client.get("/schema")
    assert response.status_code == 200
    assert response.json() == {"tables": [
        "customers(id, name, city)",
        "products(id, name, price)",
        "orders(id, customer_id, order_date)",
        "order_items(order_id, product_id, quantity)",
    ]}


def test_hint_limit_returns_429_and_costs_nothing(make_client):
    client, llm = make_client(limiter=RateLimiter(1, 3600))
    url = "/exercises/customers-without-orders/hint"
    assert client.post(url, json={"sql": WRONG_JOIN}).status_code == 200
    response = client.post(url, json={"sql": WRONG_JOIN})
    assert response.status_code == 429
    assert response.json() == {"detail": TOO_MANY}
    assert int(response.headers["retry-after"]) > 0
    assert len(llm.calls) == 1


def test_check_is_not_limited(make_client, exercises):
    client, _ = make_client(limiter=RateLimiter(1, 3600))
    url = f"/exercises/{exercises[0].id}/check"
    for _ in range(3):
        assert client.post(url, json={"sql": exercises[0].solution}).status_code == 200


def test_invalid_hint_request_does_not_use_the_limit(make_client):
    client, _ = make_client(limiter=RateLimiter(1, 3600))
    url = "/exercises/customers-without-orders/hint"
    assert client.post(url, json={"sql": WRONG_JOIN, "level": 9}).status_code == 422
    assert client.post("/exercises/nope/hint", json={"sql": WRONG_JOIN}).status_code == 404
    assert client.post(url, json={"sql": WRONG_JOIN}).status_code == 200