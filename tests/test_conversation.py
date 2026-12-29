"""Follow-up rewriting and session storage (ScriptedLLM, fake clock; no model or network)."""

import json
import threading

import pytest

from dolphinmind.agent import Document, ReActAgent, ScriptedLLM, Toolbox
from dolphinmind.agent.conversation import (
    LexicalRewriter,
    LLMRewriter,
    Rewrite,
    SessionStore,
    Turn,
    clean_rewrite,
    format_history,
    looks_like_follow_up,
)
from dolphinmind.agent.llm import LLMError
from dolphinmind.retrieval import BM25Retriever

HISTORY = [Turn("Who founded Brightwater Abbey?", "Who founded Brightwater Abbey?", "Abbot Elric", [3])]


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class FailingLLM:
    def chat(self, messages):
        raise LLMError("HTTP 503: overloaded")


def test_first_question_needs_no_model_call():
    llm = ScriptedLLM([])
    r = LLMRewriter(llm).rewrite("  Who founded the abbey? ", [])
    assert r == Rewrite("Who founded the abbey?", "Who founded the abbey?") and not r.rewritten
    assert llm.calls == []


def test_llm_rewriter_uses_history_and_cleans_reply():
    llm = ScriptedLLM(['Standalone question: "Where was Abbot Elric born?"\nI replaced "he".'])
    r = LLMRewriter(llm).rewrite("where was he born?", HISTORY)
    assert r.standalone == "Where was Abbot Elric born?" and r.rewritten and r.error is None
    assert r.to_dict() == {"question": "where was he born?", "standalone": "Where was Abbot Elric born?",
                           "rewritten": True}
    system, user = llm.calls[0]
    assert system["role"] == "system" and "standalone" in system["content"]
    assert "Q: Who founded Brightwater Abbey?\nA: Abbot Elric" in user["content"]
    assert user["content"].endswith("New question: where was he born?")


def test_llm_rewriter_falls_back_on_errors_and_bad_replies():
    r = LLMRewriter(FailingLLM()).rewrite("where was he born?", HISTORY)
    assert r.standalone == "where was he born?" and not r.rewritten and "overloaded" in r.error
    assert r.to_dict()["error"].startswith("LLMError")
    for reply in ["", "   \n  ", "x" * 1000]:  # empty, or an essay instead of a question
        r = LLMRewriter(ScriptedLLM([reply])).rewrite("where was he born?", HISTORY)
        assert r.standalone == "where was he born?" and r.error == "unusable rewrite reply"


def test_clean_rewrite():
    assert clean_rewrite("'When did it open?'", "when?") == "When did it open?"
    assert clean_rewrite("\n\nRewritten: When did the mill open?\n", "when?") == "When did the mill open?"
    assert clean_rewrite("`x`", "q") == "x"
    assert clean_rewrite('""', "q") is None


def test_history_window_and_clipping():
    turns = [Turn(f"q{i}", f"standalone {i}", "a" * 500) for i in range(6)]
    text = format_history(turns, max_turns=2, max_answer_chars=10)
    assert text.splitlines() == ["Q: standalone 4", "A: " + "a" * 10 + "…", "Q: standalone 5", "A: " + "a" * 10 + "…"]
    assert format_history(turns, max_turns=0) == ""


def test_follow_up_heuristic():
    assert looks_like_follow_up("and the year?")
    assert looks_like_follow_up("Where was he born exactly, according to the chronicle?")
    assert not looks_like_follow_up("Which river powers the mill at Brightwater Abbey?")


def test_lexical_rewriter():
    rw = LexicalRewriter()
    assert rw.rewrite("where was he born?", []).standalone == "where was he born?"
    standalone_q = "Which river powers the mill at Brightwater Abbey?"
    assert rw.rewrite(standalone_q, HISTORY).standalone == standalone_q
    r1 = rw.rewrite("where was he born?", HISTORY)
    assert r1.standalone == "where was he born? (follow-up to: Who founded Brightwater Abbey?)"
    # a chain of follow-ups points back at the root question instead of growing
    r2 = rw.rewrite("and when?", HISTORY + [Turn("where was he born?", r1.standalone, "Oakmere")])
    assert r2.standalone == "and when? (follow-up to: Who founded Brightwater Abbey?)"


def test_rewriting_resolves_the_follow_up_for_keyword_search():
    filler = lambda s: " ".join(f"{s}{i}" for i in range(200))  # noqa: E731
    text = (f"{filler('a')} Brightwater Abbey was founded by Abbot Elric in 1132. {filler('b')} "
            f"Abbot Elric was born in the village of Oakmere. {filler('c')} "
            f"The miller Tomas was born in Ashford. {filler('d')}")
    toolbox = Toolbox(Document(text, chunk_size=64, overlap=8), BM25Retriever())

    def top(query):
        return toolbox.call("search_doc", {"query": query, "k": 1})

    # on its own the follow-up finds the wrong person
    assert "Ashford" in top("where was he born?")
    llm_rewrite = LLMRewriter(ScriptedLLM(["Where was Abbot Elric born?"])).rewrite("where was he born?", HISTORY)
    assert "Oakmere" in top(llm_rewrite.standalone)
    # the model-free rewrite at least brings the entity from the previous turn back into view
    lexical = LexicalRewriter().rewrite("where was he born?", HISTORY)
    assert "Abbot Elric" in top(lexical.standalone)
    # the agent only ever sees the standalone question
    llm = ScriptedLLM([json.dumps({"thought": "t", "answer": "Oakmere", "citations": []})])
    ReActAgent(llm, toolbox).run(llm_rewrite.standalone)
    assert "Where was Abbot Elric born?" in llm.calls[0][-1]["content"]


def test_session_store_lifecycle():
    clock = Clock()
    store = SessionStore(max_sessions=2, max_turns=3, ttl=10, clock=clock)
    a = store.create()
    assert len(a.session_id) >= 16 and store.get(a.session_id) is a
    for i in range(5):
        assert store.append(a.session_id, Turn(f"q{i}", f"q{i}", f"a{i}")) == i + 1
    assert [t.question for t in store.history(a.session_id)] == ["q2", "q3", "q4"]
    assert a.to_dict()["n_turns"] == 5
    assert a.to_dict()["turns"][0] == {"question": "q2", "standalone": "q2", "answer": "a2",
                                       "citations": [], "doc_id": None}
    # idle sessions expire; appending refreshes the clock
    clock.t = 9
    assert store.append(a.session_id, Turn("q5", "q5", "a5"))
    clock.t = 18
    assert store.get(a.session_id) is not None
    clock.t = 29
    assert store.get(a.session_id) is None and store.history(a.session_id) is None
    assert store.append(a.session_id, Turn("q", "q", "a")) is None
    # LRU eviction beyond max_sessions
    b, c = store.create(), store.create()
    store.get(b.session_id)
    d = store.create()
    assert store.get(c.session_id) is None and store.get(b.session_id) and store.get(d.session_id)
    assert store.stats() == {"sessions": 2, "max_sessions": 2, "max_turns": 3, "ttl": 10}
    assert store.delete(b.session_id) and not store.delete(b.session_id)


def test_session_ids_are_validated_and_unique():
    store = SessionStore()
    ids = {store.create().session_id for _ in range(200)}
    assert len(ids) == 200
    for bad in ["", "short", "../../etc/passwd", "x" * 65, "has space inside!"]:
        assert store.get(bad) is None
    with pytest.raises(ValueError):
        SessionStore(max_sessions=0)
    with pytest.raises(ValueError):
        SessionStore(ttl=0)


def test_concurrent_appends_keep_every_turn():
    store = SessionStore(max_turns=1000)
    sid = store.create().session_id

    def add(n):
        for i in range(50):
            store.append(sid, Turn(f"{n}-{i}", "s", "a"))

    threads = [threading.Thread(target=add, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(store.history(sid)) == 400
