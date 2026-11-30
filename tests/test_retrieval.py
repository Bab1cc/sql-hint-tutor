import pytest

from tutor.retrieval import BM25Index, Chunk, load_chunks, split_lesson, tokenize

LESSON = """# Lesson 9: Example

Intro text before the first section is ignored.

## First section
Alpha beta.

## Empty section

## Third section
Gamma
delta.
"""


# ---------- tokenize ----------

def test_tokenize_lowercases_and_drops_stopwords():
    assert tokenize("Show the NAME of a customer") == ["customer"]


def test_tokenize_removes_simple_plurals():
    assert tokenize("orders rows class is") == ["order", "row", "class"]


def test_tokenize_splits_sql():
    assert tokenize("WHERE o.id IS NULL") == ["where", "o", "id", "null"]


# ---------- split_lesson ----------

def test_split_lesson_by_headings():
    chunks = split_lesson(LESSON, "09_example.md")
    assert [c.heading for c in chunks] == ["First section", "Third section"]
    assert chunks[0] == Chunk("09_example.md", "First section", "## First section\nAlpha beta.")
    assert chunks[1].text == "## Third section\nGamma\ndelta."


def test_load_real_lessons():
    chunks = load_chunks()
    assert len(chunks) == 16
    assert {c.lesson for c in chunks} == {"01_select_where.md", "02_joins.md", "03_group_by.md"}


# ---------- BM25Index ----------

@pytest.fixture
def index():
    return BM25Index([
        Chunk("a.md", "Joins", "## Joins\njoin tables join rows"),
        Chunk("a.md", "Sorting", "## Sorting\nsort rows with order by"),
        Chunk("b.md", "Grouping", "## Grouping\ngroup rows and count rows"),
    ])


def test_best_match_first(index):
    results = index.search("how do I join two tables", top_k=3)
    assert results[0][0].heading == "Joins"


def test_rare_word_beats_common_word(index):
    # 'row' appears in every chunk, 'sort' only in one
    results = index.search("rows sort", top_k=3)
    assert results[0][0].heading == "Sorting"


def test_chunks_without_query_words_are_left_out(index):
    results = index.search("group", top_k=3)
    assert [chunk.heading for chunk, _ in results] == ["Grouping"]


def test_top_k_limits_results(index):
    assert len(index.search("rows", top_k=2)) == 2


def test_lesson_filter(index):
    results = index.search("rows", top_k=3, lesson="b.md")
    assert [chunk.lesson for chunk, _ in results] == ["b.md"]


def test_no_match_returns_empty_list(index):
    assert index.search("window functions") == []


def test_long_chunk_does_not_win_by_size():
    short = Chunk("a.md", "Short", "## Short\nhaving filters groups")
    long_text = "## Long\nhaving " + " ".join(f"word{i}" for i in range(200))
    long = Chunk("a.md", "Long", long_text)
    index = BM25Index([long, short, Chunk("a.md", "Other", "## Other\nselect")])
    assert index.search("having")[0][0].heading == "Short"


# ---------- on the real course ----------

def test_real_course_left_join_question():
    index = BM25Index(load_chunks())
    query = ("List the names of customers who have never placed an order. "
             "SELECT c.name FROM customers c JOIN orders o ON o.customer_id = c.id "
             "WHERE o.id IS NULL")
    headings = [chunk.heading for chunk, _ in index.search(query, top_k=2, lesson="02_joins.md")]
    assert "LEFT JOIN" in headings


def test_real_course_revenue_question():
    index = BM25Index(load_chunks())
    query = "show each product and the total revenue (quantity times price)"
    assert index.search(query, lesson="03_group_by.md")[0][0].heading == "Calculations inside aggregates"
