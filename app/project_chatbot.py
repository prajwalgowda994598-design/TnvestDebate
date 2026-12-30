"""
Project chatbot — answers questions about the InvestDebate codebase.

Retrieval-Augmented Generation with zero extra dependencies:
  1. Index source/doc files into overlapping line-based chunks.
  2. Rank chunks against the question with BM25 (pure Python).
  3. Send the top chunks + per-user conversation history to the project's
     existing LLM client (app.llm), which already handles rate limiting and
     429/503 backoff.
"""

from __future__ import annotations

import logging
import math
import re
import threading
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from app import llm

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent

_INDEX_EXTS = {".py", ".md", ".js", ".html", ".css", ".ps1", ".yml", ".yaml"}
_SKIP_DIRS = {
    ".venv", "venv", ".git", "__pycache__", "node_modules", ".pytest_cache",
    "data", ".github", "fern",
}
_MAX_FILE_BYTES = 200_000
_CHUNK_LINES = 40
_CHUNK_OVERLAP = 8
_CONTEXT_CHARS_PER_CHUNK = 1200
_MAX_HISTORY_MESSAGES = 6    # per user (3 exchanges) — smaller prompt = faster reply
_MAX_ANSWER_TOKENS = 400     # answers are asked to stay short; cap generation time
_MAX_CHUNKS_PER_FILE = 2     # so one file can't fill all the context slots

_STOPWORDS = frozenset(
    "a an and are as at be by do does for from how i in is it of on or the this "
    "that to what when where which who why with you your me my about can".split()
)

_SYSTEM_PROMPT = """You are an expert assistant for the InvestDebate project, a \
multi-agent AI investment analysis platform (Optimist/Skeptic/Judge debate, \
evidence verification, FastAPI backend, static frontend).

Answer ONLY from the PROJECT CONTEXT below. Be specific, concise (under 150 \
words unless asked for detail), and cite file paths. \
If the context does not contain the answer, say so instead of guessing. \
This project is educational software, not financial advice.

PROJECT CONTEXT:
{context}"""


@dataclass
class Document:
    """A chunk of a project file."""
    id: str
    path: str
    content: str
    type: str  # "code" | "doc"


@dataclass
class ChatMessage:
    role: str  # "user" | "assistant"
    content: str
    timestamp: Optional[datetime] = None


def _path_weight(path: str) -> float:
    """Ranking multiplier: favour implementation files, demote tests and the README."""
    p = path.lower()
    parts = p.split("/")
    name = parts[-1]
    if parts[0] == "tests" or name.startswith("test_"):
        return 0.5
    if p == "readme.md":
        return 0.6
    if p.endswith(".py") and parts[0] in ("app", "backend"):
        return 1.8
    if parts[0] == "frontend" and p.endswith((".js", ".html")):
        return 1.3
    return 1.0


def _tokenize(text: str) -> list[str]:
    # Split snake_case / camelCase so "debate_replay" matches "debate replay".
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS]


@dataclass
class ProjectChatbot:
    """RAG chatbot over the project's files. Conversation history is per user."""

    documents: list[Document] = field(default_factory=list)
    histories: dict[int, list[ChatMessage]] = field(
        default_factory=lambda: defaultdict(list)
    )

    def __post_init__(self) -> None:
        self._tf: list[Counter] = []
        self._doc_len: list[int] = []
        self._df: Counter = Counter()
        self._avg_len: float = 0.0
        self._lock = threading.Lock()

    # ── Indexing ──────────────────────────────────────────────────────────────

    def index_project(self, project_root: str | Path = PROJECT_ROOT) -> int:
        """Scan the project and (re)build the index. Returns the chunk count."""
        root = Path(project_root)
        docs: list[Document] = []
        for f in sorted(root.rglob("*")):
            if not f.is_file() or f.suffix.lower() not in _INDEX_EXTS:
                continue
            rel = f.relative_to(root)
            if any(part in _SKIP_DIRS for part in rel.parts[:-1]):
                continue
            try:
                if f.stat().st_size > _MAX_FILE_BYTES:
                    continue
                text = f.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError) as exc:
                log.warning("Chatbot: could not read %s: %s", rel, exc)
                continue
            kind = "doc" if f.suffix.lower() == ".md" else "code"
            for i, chunk in enumerate(self._chunk(text)):
                docs.append(Document(f"{rel.as_posix()}#{i}", rel.as_posix(), chunk, kind))
        self.set_documents(docs)
        log.info("Chatbot indexed %d chunks from %s", len(docs), root)
        return len(docs)

    @staticmethod
    def _chunk(text: str) -> list[str]:
        """Split into overlapping windows of lines."""
        lines = text.splitlines()
        if not lines:
            return []
        step = _CHUNK_LINES - _CHUNK_OVERLAP
        chunks = []
        for start in range(0, len(lines), step):
            piece = "\n".join(lines[start:start + _CHUNK_LINES]).strip()
            if piece:
                chunks.append(piece)
            if start + _CHUNK_LINES >= len(lines):
                break
        return chunks

    def set_documents(self, docs: list[Document]) -> None:
        """Install documents and build BM25 statistics."""
        tf, lens, df = [], [], Counter()
        for d in docs:
            # Path tokens are included so "debate replay" finds debate_replay.py.
            tokens = _tokenize(d.path) + _tokenize(d.content)
            c = Counter(tokens)
            tf.append(c)
            lens.append(len(tokens))
            df.update(c.keys())
        self.documents = docs
        self._tf, self._doc_len, self._df = tf, lens, df
        self._avg_len = (sum(lens) / len(lens)) if lens else 0.0

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def retrieve_relevant_docs(self, query: str, top_k: int = 5) -> list[Document]:
        """
        Top-k chunks by BM25 score x path weight (chunks with no term overlap are
        dropped). Implementation code outranks tests/README, and at most
        _MAX_CHUNKS_PER_FILE chunks come from any one file.
        """
        q_terms = set(_tokenize(query))
        if not q_terms or not self.documents:
            return []
        n = len(self.documents)
        k1, b = 1.5, 0.75
        scored: list[tuple[float, int]] = []
        for i, tf in enumerate(self._tf):
            score = 0.0
            for t in q_terms:
                f = tf.get(t)
                if not f:
                    continue
                idf = math.log(1 + (n - self._df[t] + 0.5) / (self._df[t] + 0.5))
                norm = f + k1 * (1 - b + b * self._doc_len[i] / (self._avg_len or 1))
                score += idf * f * (k1 + 1) / norm
            if score > 0:
                scored.append((score * _path_weight(self.documents[i].path), i))
        scored.sort(reverse=True)
        picked: list[Document] = []
        per_file: Counter = Counter()
        for _, i in scored:
            doc = self.documents[i]
            if per_file[doc.path] >= _MAX_CHUNKS_PER_FILE:
                continue
            per_file[doc.path] += 1
            picked.append(doc)
            if len(picked) == top_k:
                break
        return picked

    # ── Answering ─────────────────────────────────────────────────────────────

    def _ensure_indexed(self) -> None:
        with self._lock:
            if not self.documents:
                self.index_project()

    def answer(self, question: str, user_id: int = 0) -> dict:
        """
        Answer a question. Returns {"answer", "sources", "confidence"}.
        `confidence` is 0.0 when nothing relevant was found or the LLM failed;
        otherwise a coarse retrieval-based heuristic, not a calibrated probability.
        """
        self._ensure_indexed()

        client = llm.fast_client   # Q&A over retrieved text doesn't need the reasoning model
        if client is None:
            return {
                "answer": "LLM is not configured. Set LLM_API_KEY (or OPENROUTER_API_KEY).",
                "sources": [], "confidence": 0.0,
            }

        docs = self.retrieve_relevant_docs(question, top_k=5)
        if not docs:
            return {
                "answer": "I couldn't find relevant information about that in the project.",
                "sources": [], "confidence": 0.0,
            }

        context = "\n\n".join(
            f"File: {d.path}\n{d.content[:_CONTEXT_CHARS_PER_CHUNK]}" for d in docs
        )
        history = self.histories[user_id]
        messages = [{"role": "system", "content": _SYSTEM_PROMPT.format(context=context)}]
        messages += [{"role": m.role, "content": m.content} for m in history]
        messages.append({"role": "user", "content": question})

        try:
            t0 = time.monotonic()
            text = llm._call_once(
                client, llm.FAST_MODEL, messages, temperature=0.2, json_format=False,
                max_tokens=_MAX_ANSWER_TOKENS,
            )
            log.info("Chatbot LLM call took %.1fs (model=%s)", time.monotonic() - t0, llm.FAST_MODEL)
        except Exception as exc:  # noqa: BLE001 — surface any provider failure to the UI
            log.warning("Chatbot LLM call failed: %s", exc)
            return {
                "answer": "The language model request failed. Please try again.",
                "sources": [], "confidence": 0.0,
            }

        now = datetime.now(timezone.utc)
        history.append(ChatMessage("user", question, now))
        history.append(ChatMessage("assistant", text, now))
        del history[:-_MAX_HISTORY_MESSAGES]

        sources = list(dict.fromkeys(d.path for d in docs))
        return {"answer": text, "sources": sources, "confidence": 0.7}

    def get_history(self, user_id: int) -> list[ChatMessage]:
        return list(self.histories.get(user_id, []))

    def clear_history(self, user_id: int) -> None:
        self.histories.pop(user_id, None)


_chatbot: Optional[ProjectChatbot] = None
_chatbot_lock = threading.Lock()


def get_chatbot() -> ProjectChatbot:
    """Return the process-wide chatbot (indexed lazily on first question)."""
    global _chatbot
    with _chatbot_lock:
        if _chatbot is None:
            _chatbot = ProjectChatbot()
        return _chatbot
