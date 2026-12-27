"""Multi-turn conversations: rewrite follow-up questions into standalone ones.

A follow-up such as "and where was he born?" means nothing to a retriever on its own.
Before the agent searches, a :class:`Rewriter` turns it into a standalone question using
the session's earlier turns ("Where was Count Orlok born?"). The agent itself stays
stateless: it only ever sees the standalone question, so answers, citations and the
response cache behave exactly as for one-off questions.

* :class:`LLMRewriter` asks a chat model; on a backend error or an unusable reply it
  falls back to the original question and records why.
* :class:`LexicalRewriter` needs no model: when a question looks like a follow-up
  (short, or leaning on pronouns) it appends the previous standalone question as
  context, which is enough for keyword search to find the right chunks.
* :class:`SessionStore` keeps conversations in memory (LRU + TTL, bounded turns) under
  random, server-generated ids.
"""

from __future__ import annotations

import re
import secrets
import threading
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from typing import Callable, List, Optional, Protocol

from .llm import LLM, Message

SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")

REWRITE_PROMPT = """You rewrite follow-up questions about a document into standalone questions.

Given the conversation so far and a new question, reply with ONE standalone question that
can be understood without the conversation: replace pronouns and vague references ("he",
"it", "that year", "the second one") with the names or things they refer to. Keep the
user's wording otherwise. If the question is already standalone, repeat it unchanged.
Reply with the question only: no quotes, no explanation."""

_PREFIX = re.compile(r"^\s*(?:standalone(?: question)?|rewritten(?: question)?|question)\s*:\s*", re.IGNORECASE)
_FOLLOW_UP_WORDS = frozenset(
    "he him his she her hers they them their theirs it its this that these those there then "
    "former latter one ones same also too".split())
_TOKEN = re.compile(r"[a-z0-9']+")


@dataclass
class Turn:
    """One answered question in a conversation."""

    question: str  # as the user asked it
    standalone: str  # what the agent actually answered
    answer: str
    citations: List[int] = field(default_factory=list)
    doc_id: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Rewrite:
    """Outcome of rewriting one question."""

    question: str
    standalone: str
    error: Optional[str] = None  # why the rewriter fell back to the original question

    @property
    def rewritten(self) -> bool:
        return self.standalone != self.question

    def to_dict(self) -> dict:
        out: dict = {"question": self.question, "standalone": self.standalone, "rewritten": self.rewritten}
        if self.error:
            out["error"] = self.error
        return out


class Rewriter(Protocol):
    def rewrite(self, question: str, history: List[Turn]) -> Rewrite: ...


def format_history(history: List[Turn], max_turns: int = 4, max_answer_chars: int = 300) -> str:
    """The last ``max_turns`` turns as ``Q: ... / A: ...`` lines (standalone questions, clipped answers)."""
    lines = []
    for t in history[-max_turns:] if max_turns > 0 else []:
        answer = t.answer if len(t.answer) <= max_answer_chars else t.answer[:max_answer_chars] + "…"
        lines += [f"Q: {t.standalone}", f"A: {answer}"]
    return "\n".join(lines)


def looks_like_follow_up(question: str, max_words: int = 4) -> bool:
    """Heuristic: very short, or uses a pronoun / back-reference such as "he" or "that"."""
    words = _TOKEN.findall(question.lower())
    return len(words) <= max_words or any(w in _FOLLOW_UP_WORDS for w in words)


def clean_rewrite(reply: str, question: str, max_ratio: float = 4.0) -> Optional[str]:
    """The standalone question in a model reply, or ``None`` if the reply is unusable.

    Takes the first non-empty line, drops labels like "Standalone question:" and wrapping
    quotes, and rejects replies far longer than the question (the model answered instead).
    """
    line = next((ln.strip() for ln in reply.strip().splitlines() if ln.strip()), "")
    line = _PREFIX.sub("", line).strip()
    if len(line) >= 2 and line[0] == line[-1] and line[0] in "\"'`":
        line = line[1:-1].strip()
    if not line or len(line) > max_ratio * len(question) + 200:
        return None
    return line


class LLMRewriter:
    """Rewrite follow-ups with a chat model; the first question of a session costs no call."""

    def __init__(self, llm: LLM, max_turns: int = 4, system_prompt: str = REWRITE_PROMPT):
        self.llm, self.max_turns, self.system_prompt = llm, max_turns, system_prompt

    def messages(self, question: str, history: List[Turn]) -> List[Message]:
        user = f"Conversation so far:\n{format_history(history, self.max_turns)}\n\nNew question: {question}"
        return [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": user}]

    def rewrite(self, question: str, history: List[Turn]) -> Rewrite:
        question = question.strip()
        if not history:
            return Rewrite(question, question)
        try:
            reply = self.llm.chat(self.messages(question, history))
        except Exception as e:  # noqa: BLE001 - a failed rewrite must not fail the question
            return Rewrite(question, question, error=f"{type(e).__name__}: {e}")
        standalone = clean_rewrite(reply, question)
        if standalone is None:
            return Rewrite(question, question, error="unusable rewrite reply")
        return Rewrite(question, standalone)


class LexicalRewriter:
    """Model-free fallback: append the previous standalone question to follow-ups.

    "where was he born?" after "Who founded the abbey?" becomes
    "where was he born? (follow-up to: Who founded the abbey?)", so a keyword retriever
    sees the entity names again. Questions that look standalone pass through unchanged.
    """

    MARK = " (follow-up to: "

    def __init__(self, max_words: int = 4):
        self.max_words = max_words

    def rewrite(self, question: str, history: List[Turn]) -> Rewrite:
        question = question.strip()
        if not history or not looks_like_follow_up(question, self.max_words):
            return Rewrite(question, question)
        previous = history[-1].standalone
        # chained follow-ups keep only the original root question, not a growing tail
        if self.MARK in previous and previous.endswith(")"):
            previous = previous.split(self.MARK, 1)[1][:-1]
        return Rewrite(question, f"{question}{self.MARK}{previous})")


@dataclass
class Conversation:
    session_id: str
    turns: List[Turn] = field(default_factory=list)
    created: float = 0.0
    updated: float = 0.0
    n_turns: int = 0  # all turns ever recorded, including ones dropped beyond max_turns

    def to_dict(self) -> dict:
        return {"session_id": self.session_id, "n_turns": self.n_turns, "turns": [t.to_dict() for t in self.turns]}


class SessionStore:
    """Thread-safe in-memory conversations: LRU over ``max_sessions``, optional idle ``ttl``.

    Ids are random and generated here (never chosen by clients), so one client cannot
    guess or join another's session. Each session keeps its last ``max_turns`` turns.
    """

    def __init__(self, max_sessions: int = 1024, max_turns: int = 20, ttl: Optional[float] = 3600.0,
                 clock: Callable[[], float] = time.monotonic):
        if max_sessions < 1 or max_turns < 1:
            raise ValueError("max_sessions and max_turns must be >= 1")
        if ttl is not None and ttl <= 0:
            raise ValueError("ttl must be > 0 seconds")
        self.max_sessions, self.max_turns, self.ttl, self._clock = max_sessions, max_turns, ttl, clock
        self._data: "OrderedDict[str, Conversation]" = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._data)

    def _expired(self, conv: Conversation) -> bool:
        return self.ttl is not None and self._clock() - conv.updated > self.ttl

    def create(self) -> Conversation:
        now = self._clock()
        conv = Conversation(secrets.token_urlsafe(16), created=now, updated=now)
        with self._lock:
            self._data[conv.session_id] = conv
            while len(self._data) > self.max_sessions:
                self._data.popitem(last=False)
        return conv

    def get(self, session_id: str) -> Optional[Conversation]:
        """The conversation, or ``None`` if the id is malformed, unknown or expired."""
        if not SESSION_ID_RE.match(session_id or ""):
            return None
        with self._lock:
            conv = self._data.get(session_id)
            if conv is not None and self._expired(conv):
                del self._data[session_id]
                conv = None
            if conv is not None:
                self._data.move_to_end(session_id)
            return conv

    def history(self, session_id: str) -> Optional[List[Turn]]:
        """A copy of the session's turns (safe to read while other requests append)."""
        conv = self.get(session_id)
        if conv is None:
            return None
        with self._lock:
            return list(conv.turns)

    def append(self, session_id: str, turn: Turn) -> Optional[int]:
        """Record a turn and return its 1-based number; ``None`` if the session vanished meanwhile."""
        with self._lock:
            conv = self._data.get(session_id)
            if conv is None:
                return None
            conv.turns.append(turn)
            del conv.turns[:-self.max_turns]
            conv.n_turns += 1
            conv.updated = self._clock()
            self._data.move_to_end(session_id)
            return conv.n_turns

    def delete(self, session_id: str) -> bool:
        with self._lock:
            return self._data.pop(session_id, None) is not None

    def stats(self) -> dict:
        with self._lock:
            return {"sessions": len(self._data), "max_sessions": self.max_sessions,
                    "max_turns": self.max_turns, "ttl": self.ttl}
