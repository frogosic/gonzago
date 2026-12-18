import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

SNIPPET_CHARS = 200
TITLE_WEIGHT = 2
_K1 = 1.5
_B = 0.75
_WORD = re.compile(r"[a-z0-9]+")


class KnowledgeBaseError(ValueError):
    pass


def words(text: str) -> list[str]:
    """Lower-case words with common English suffixes removed, so "refunds" matches "refund"."""
    return [_stem(word) for word in _WORD.findall(text.lower())]


def _stem(word: str) -> str:
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    content: str

    @property
    def body_lines(self) -> list[str]:
        return [line.strip() for line in self.content.splitlines()[1:] if line.strip()]


@dataclass(frozen=True)
class Hit:
    doc_id: str
    title: str
    snippet: str


class KnowledgeBase:
    """Documents from one folder, searched with BM25 over their titles and text.

    A document's ID is its file name without ``.md`` and its title is its first
    heading. Title words count ``TITLE_WEIGHT`` times. Equal scores are ordered by
    document ID, so the same query always gives the same results.
    """

    def __init__(self, documents: list[Document]) -> None:
        self.documents = {document.doc_id: document for document in documents}
        self._terms = {
            document.doc_id: Counter(
                words(document.title) * TITLE_WEIGHT + words("\n".join(document.body_lines))
            )
            for document in documents
        }
        lengths = [sum(terms.values()) for terms in self._terms.values()]
        self._average_length = sum(lengths) / len(lengths) if lengths else 0.0
        self._document_frequency = Counter(term for terms in self._terms.values() for term in terms)

    @classmethod
    def load(cls, folder: Path) -> KnowledgeBase:
        documents: list[Document] = []
        for path in sorted(folder.glob("*.md")):
            content = path.read_text(encoding="utf-8")
            first_line = content.splitlines()[0] if content else ""
            if not first_line.startswith("# ") or not first_line[2:].strip():
                raise KnowledgeBaseError(f"{path.name} does not start with a '# ' title")
            documents.append(Document(path.stem, first_line[2:].strip(), content))
        return cls(documents)

    def get(self, doc_id: str) -> Document | None:
        return self.documents.get(doc_id)

    def search(self, query: str, limit: int = 5) -> list[Hit]:
        terms = set(words(query))
        scored = [
            (score, doc_id)
            for doc_id in self.documents
            if (score := self._score(doc_id, terms)) > 0
        ]
        ranked = sorted(scored, key=lambda item: (-item[0], item[1]))[:limit]
        return [self._hit(self.documents[doc_id], terms) for _, doc_id in ranked]

    def _score(self, doc_id: str, terms: set[str]) -> float:
        counts = self._terms[doc_id]
        length = sum(counts.values())
        total = len(self.documents)
        score = 0.0
        for term in terms:
            frequency = counts[term]
            if not frequency:
                continue
            documents_with_term = self._document_frequency[term]
            idf = math.log(1 + (total - documents_with_term + 0.5) / (documents_with_term + 0.5))
            norm = _K1 * (1 - _B + _B * length / self._average_length)
            score += idf * frequency * (_K1 + 1) / (frequency + norm)
        return score

    @staticmethod
    def _hit(document: Document, terms: set[str]) -> Hit:
        """The body line matching the most query words; the first such line on a tie."""
        lines = document.body_lines
        snippet = max(lines, key=lambda line: len(terms & set(words(line))), default="")
        return Hit(document.doc_id, document.title, snippet[:SNIPPET_CHARS])
