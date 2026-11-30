"""Finds the lesson sections most relevant to a question, with BM25.

Each lesson is split into sections at its '## ' headings. BM25 is a classic
search ranking formula (used by search engines like Elasticsearch): a section
scores higher when it contains the query's words, especially rare words, and
long sections don't win just because they contain more words.
"""
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

LESSONS_DIR = Path("course/lessons")

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do", "for",
    "from", "has", "have", "how", "i", "if", "in", "into", "is", "it", "its", "me",
    "my", "of", "on", "or", "so", "that", "the", "their", "them", "then", "there",
    "these", "they", "this", "to", "was", "what", "when", "which", "who", "with",
    "you", "your", "all", "each", "every", "list", "show", "name",
}


@dataclass(frozen=True)
class Chunk:
    lesson: str     # file name, e.g. '02_joins.md'
    heading: str    # e.g. 'LEFT JOIN'
    text: str       # heading and body, as shown to the LLM


def tokenize(text):
    """'Show the ORDERS' -> ['order']: lowercase words and numbers, no stopwords,
    and a trailing 's' removed from words longer than 3 letters (but not 'ss')."""
    tokens = []
    for word in re.findall(r"[a-z0-9_]+", text.lower()):
        if word in STOPWORDS:
            continue
        if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        tokens.append(word)
    return tokens


def split_lesson(markdown, lesson):
    """Splits a lesson at its '## ' headings into Chunks. Text before the first
    '## ' heading is ignored, and so are sections with no body.
    Chunk text is '## <heading>\\n<body>', with the body stripped."""
    chunks = []
    heading = None
    lines = []

    def flush():
        body = "\n".join(lines).strip()
        if heading and body:
            chunks.append(Chunk(lesson, heading, f"## {heading}\n{body}"))

    for line in markdown.splitlines():
        if line.startswith("## "):
            flush()
            heading = line[3:].strip()
            lines = []
        elif heading is not None:
            lines.append(line)

    flush()
    return chunks


def load_chunks(lessons_dir=LESSONS_DIR):
    """All chunks from all .md files in lessons_dir, files in sorted order."""
    chunks = []
    for path in sorted(Path(lessons_dir).glob("*.md")):
        chunks.extend(split_lesson(path.read_text(encoding="utf-8"), path.name))
    return chunks


class BM25Index:
    def __init__(self, chunks, k1=1.5, b=0.75):
        """Precomputes everything search needs: term counts per chunk,
        chunk lengths, the average length and the idf of every term."""
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b

        self.term_counts = [Counter(tokenize(chunk.text)) for chunk in self.chunks]
        self.lengths = [sum(tc.values()) for tc in self.term_counts]
        self.avg_length = sum(self.lengths) / len(self.lengths) if self.lengths else 0.0

        doc_freq = Counter()
        for tc in self.term_counts:
            doc_freq.update(tc.keys())
        self.df = doc_freq

        n = len(self.chunks)
        self.idf = {
            term: math.log((n - df + 0.5) / (df + 0.5) + 1)
            for term, df in doc_freq.items()
        }

    def score(self, query_tokens, i):
        """BM25 score of chunk number i for a list of query tokens."""
        term_counts = self.term_counts[i]
        relative_length = self.lengths[i] / self.avg_length if self.avg_length else 0.0
        length_norm = self.k1 * (1 - self.b + self.b * relative_length)

        total = 0.0
        for term in query_tokens:
            tf = term_counts.get(term, 0)
            if tf > 0:
                total += self.idf[term] * tf * (self.k1 + 1) / (tf + length_norm)
        return total

    def search(self, query, top_k=2, lesson=None):
        """The top_k best (chunk, score) pairs for a query, best first.
        Chunks with score 0 are left out. lesson='02_joins.md' searches only that
        lesson. Scores are rounded to 3 decimals; ties keep the original order."""
        query_tokens = tokenize(query)
        candidates = [
            i for i, chunk in enumerate(self.chunks)
            if lesson is None or chunk.lesson == lesson
        ]

        scored = []
        for i in candidates:
            score = self.score(query_tokens, i)
            if score > 0:
                scored.append((score, i))

        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        return [(self.chunks[i], round(score, 3)) for score, i in scored[:top_k]]


if __name__ == "__main__":
    import sys

    index = BM25Index(load_chunks())
    query = " ".join(sys.argv[1:]) or "customers who never placed an order"
    print(f"Query: {query}\n")
    for chunk, score in index.search(query, top_k=3):
        print(f"{score:>6}  {chunk.lesson}  ## {chunk.heading}")
