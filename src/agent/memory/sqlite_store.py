"""SQLite-backed memo store with semantic similarity lookup.

Stores Q&A pairs with sentence-transformer embeddings so that
repeated or similar questions can be answered from cache without
re-running the full TAO cycle.

Designed for offline use: requires only `sentence-transformers`
(already cached in the HF cache for wikiRag) and Python's built-in
`sqlite3`. No network, no separate server, no Mem0 dependency.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from typing import Any

try:
    import numpy as np

    _NUMPY_AVAILABLE = True
except ImportError:  # pragma: no cover
    _NUMPY_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer

    _ST_AVAILABLE = True
except ImportError:  # pragma: no cover
    _ST_AVAILABLE = False

DEFAULT_DB_PATH = "memo.db"
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_SIMILARITY_THRESHOLD = 0.85
DEFAULT_MIN_EVAL_SCORE = 0.60


class MemoStore:
    """SQLite memo store with semantic similarity search.

    Each row stores one Q&A turn: the user question, its embedding,
    the agent's answer, the verified citations, the eval score, and
    the timestamp. Lookup encodes the incoming question and returns
    the best-matching cached entry when its similarity exceeds the
    threshold *and* its stored eval score clears the baseline.
    """

    def __init__(
        self,
        db_path: str = DEFAULT_DB_PATH,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    ) -> None:
        self.db_path = db_path
        self.embedding_model = embedding_model
        self._model: SentenceTransformer | None = None
        self._init_db()

    # ------------------------------------------------------------------
    # Database
    # ------------------------------------------------------------------

    def _init_db(self) -> None:
        """Create the memo table and indexes if they don't exist."""
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memo (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question TEXT NOT NULL,
                question_embedding BLOB NOT NULL,
                answer TEXT NOT NULL,
                citations TEXT,
                eval_score REAL,
                created_at TEXT NOT NULL,
                session_id TEXT
            )
        """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_memo_eval_score ON memo(eval_score)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_memo_created_at ON memo(created_at)"
        )
        conn.commit()
        conn.close()

    # ------------------------------------------------------------------
    # Embeddings
    # ------------------------------------------------------------------

    def _get_model(self) -> SentenceTransformer | None:
        """Lazy-load the sentence-transformers model."""
        if self._model is None and _ST_AVAILABLE:
            self._model = SentenceTransformer(self.embedding_model)
        return self._model

    def _embed(self, text: str) -> bytes:
        """Encode text into raw float32 bytes for SQLite storage."""
        model = self._get_model()
        if model is None or not _NUMPY_AVAILABLE:
            return b""
        emb = model.encode(text, convert_to_numpy=True)
        return emb.astype("float32").tobytes()

    @staticmethod
    def _bytes_to_embedding(data: bytes) -> list[float] | None:
        """Convert stored bytes back to a list of floats."""
        if not data or not _NUMPY_AVAILABLE:
            return None
        return np.frombuffer(data, dtype="float32").tolist()

    @staticmethod
    def _cosine_similarity(a: list[float], b: list[float]) -> float:
        """Compute cosine similarity between two embedding vectors."""
        if not _NUMPY_AVAILABLE:
            return 0.0
        a_arr = np.array(a, dtype="float32")
        b_arr = np.array(b, dtype="float32")
        dot = float(np.dot(a_arr, b_arr))
        norm_a = float(np.linalg.norm(a_arr))
        norm_b = float(np.linalg.norm(b_arr))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def lookup(
        self,
        question: str,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        min_eval_score: float = DEFAULT_MIN_EVAL_SCORE,
    ) -> dict[str, Any] | None:
        """Return the best matching cached answer, or None.

        Args:
            question: The user's current question.
            similarity_threshold: Minimum cosine similarity (0-1) to
                consider a stored question a match.
            min_eval_score: Minimum stored eval score required for a
                cached answer to be eligible.

        Returns:
            A dict with keys ``question``, ``answer``, ``citations``,
            ``eval_score``, ``similarity`` when a match is found;
            otherwise ``None``.
        """
        model = self._get_model()
        if model is None or not _NUMPY_AVAILABLE:
            return None

        query_emb = model.encode(question, convert_to_numpy=True).astype("float32")

        conn = sqlite3.connect(self.db_path)
        try:
            rows = conn.execute(
                """
                SELECT question, answer, citations, eval_score, question_embedding
                FROM memo
                WHERE eval_score >= ?
                """,
                (min_eval_score,),
            ).fetchall()
        finally:
            conn.close()

        best_match: dict[str, Any] | None = None
        best_sim = 0.0

        for row in rows:
            stored_emb = self._bytes_to_embedding(row[4])
            if stored_emb is None:
                continue
            sim = self._cosine_similarity(query_emb.tolist(), stored_emb)
            if sim > best_sim and sim >= similarity_threshold:
                best_sim = sim
                best_match = {
                    "question": row[0],
                    "answer": row[1],
                    "citations": json.loads(row[2]) if row[2] else [],
                    "eval_score": row[3],
                    "similarity": best_sim,
                }

        return best_match

    def store(
        self,
        question: str,
        answer: str,
        citations: list[dict[str, Any]],
        eval_score: float,
        session_id: str | None = None,
    ) -> None:
        """Persist a Q&A turn to the memo store.

        Args:
            question: The user's question.
            answer: The agent's final answer.
            citations: List of verified citation dicts.
            eval_score: Eval score for the retrieved evidence.
            session_id: Optional session identifier for grouping.
        """
        question_emb = self._embed(question)
        created_at = datetime.now(timezone.utc).isoformat()
        citations_json = json.dumps(citations) if citations else "[]"

        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute(
                """
                INSERT INTO memo
                    (question, question_embedding, answer, citations,
                     eval_score, created_at, session_id)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    question,
                    question_emb,
                    answer,
                    citations_json,
                    eval_score,
                    created_at,
                    session_id,
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def count(self) -> int:
        """Return the total number of memo entries."""
        conn = sqlite3.connect(self.db_path)
        try:
            row = conn.execute("SELECT COUNT(*) FROM memo").fetchone()
            return int(row[0]) if row else 0
        finally:
            conn.close()
