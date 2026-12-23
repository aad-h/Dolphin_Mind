"""Eval dataset schema, JSONL I/O and synthetic generator (offline, no downloads)."""

import json
import random
import re
from collections import Counter

import pytest

from dolphinmind.agent.tools import Document, Toolbox
from dolphinmind.eval import (DEFAULT_TYPES, QUESTION_TYPES, UNANSWERABLE, EvalItem, check_evidence, generate,
                              load_jsonl, plant_sentences, save_jsonl)
from dolphinmind.eval import cli
from dolphinmind.eval.generator import AGGREGATE_MENTIONS, DIFFICULTIES, difficulty_level
from dolphinmind.evaluation import make_haystack


def _item(**kw):
    base = dict(id="q1", question="Who?", answer="Ann", type="single_hop", evidence=["Ann did it."])
    base.update(kw)
    return EvalItem(**base)


# -- schema ----------------------------------------------------------------------

def test_item_roundtrip_dict():
    it = _item(doc_id="book", metadata={"depths": [0.5]})
    assert EvalItem.from_dict(it.to_dict()) == it


@pytest.mark.parametrize("kw, msg", [
    (dict(type="trivia"), "type must be"),
    (dict(question=" "), "'question'"),
    (dict(evidence=[]), "at least one evidence"),
    (dict(type="multi_hop"), "two evidence"),
    (dict(type="unanswerable", answer=UNANSWERABLE), "no evidence"),
    (dict(type="unanswerable", evidence=[]), "must have answer"),
    (dict(evidence=["ok", ""]), "non-empty strings"),
])
def test_item_validation(kw, msg):
    with pytest.raises(ValueError, match=msg):
        _item(**kw)


def test_unanswerable_item_ok():
    assert _item(type="unanswerable", answer=UNANSWERABLE, evidence=[]).evidence == []


def test_from_dict_rejects_missing_and_unknown_fields():
    with pytest.raises(ValueError, match="missing field"):
        EvalItem.from_dict({"id": "x", "question": "q"})
    with pytest.raises(ValueError, match="unknown field"):
        EvalItem.from_dict(dict(_item().to_dict(), extra=1))


def test_jsonl_roundtrip_and_errors(tmp_path):
    items = [_item(id="a"), _item(id="b", type="numeric", answer="3", evidence=["1 and 2."])]
    p = tmp_path / "sub" / "ds.jsonl"
    assert save_jsonl(items, p) == 2
    p.write_text(p.read_text() + "\n", encoding="utf-8")  # trailing blank line is fine
    assert load_jsonl(p) == items

    with pytest.raises(ValueError, match="duplicate id"):
        save_jsonl([_item(), _item()], tmp_path / "dup.jsonl")
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps(_item().to_dict()) + "\n{not json\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"bad.jsonl:2"):
        load_jsonl(bad)


def test_check_evidence():
    items = [_item(doc_id="d"), _item(id="q2", doc_id="nope"), _item(id="q3", doc_id="d", evidence=["Bob."])]
    problems = check_evidence(items, {"d": "Long text. Ann did it. More."})
    assert len(problems) == 2
    assert "unknown doc_id" in problems[0] and "q3" in problems[1]


# -- generator -------------------------------------------------------------------

def test_plant_sentences_preserves_text_and_whitespace():
    text = "One.\nTwo!  Three?\n\nFour."
    out, depths = plant_sentences(text, ["Fact A.", "Fact B."], random.Random(1))
    assert "Fact A." in out and "Fact B." in out
    assert re.sub(r" Fact [AB]\.", "", out) == text
    assert all(0 <= d <= 1 for d in depths)


def test_plant_sentences_without_boundaries_appends():
    out, depths = plant_sentences("no punctuation here", ["Fact."], random.Random(0))
    assert out == "no punctuation here Fact." and depths == [1.0]


def test_generate_balanced_valid_and_grounded():
    text = make_haystack(6_000)
    bench = generate(text, n_questions=40, seed=3, doc_id="hay")
    assert Counter(it.type for it in bench.items) == {t: 10 for t in DEFAULT_TYPES}
    assert check_evidence(bench.items, {"hay": bench.text}) == []
    assert len({it.id for it in bench.items}) == 40
    assert len({it.question for it in bench.items}) == 40
    for it in bench.items:
        it.validate()
        if it.type == "unanswerable":
            assert it.answer == UNANSWERABLE
            assert all(d in bench.text for d in it.metadata["distractors"])
        else:
            # the answer is stated in the planted evidence, never in the original text
            assert it.answer.lower() not in text.lower()
        if it.type == "multi_hop":
            assert len(it.evidence) == 2 and it.metadata["bridge"] in it.evidence[0]
        if it.type == "numeric":
            a, b = it.metadata["operands"]
            assert int(it.answer) == (a + b if it.metadata["op"] == "sum" else abs(a - b))
            assert all(str(x) in " ".join(it.evidence) for x in (a, b))


def test_unanswerable_entity_is_mentioned_but_fact_absent():
    bench = generate(make_haystack(3_000), n_questions=12, types=["unanswerable"], seed=5)
    for it in bench.items:
        distractor = it.metadata["distractors"][0]
        # the entity the question names appears in the document, via its distractor sentence
        assert any(w in it.question for w in re.findall(r"[A-Z][a-z]+", distractor) if w not in ("In", "The"))
        assert distractor in bench.text


def test_generate_is_deterministic_and_seed_sensitive():
    text = make_haystack(2_000)
    a, b = generate(text, 8, seed=7), generate(text, 8, seed=7)
    assert a.text == b.text and a.items == b.items
    assert generate(text, 8, seed=8).items != a.items


def test_generate_validates_arguments():
    with pytest.raises(ValueError):
        generate("Some text.", 0)
    with pytest.raises(ValueError):
        generate("Some text.", 4, types=["trivia"])
    with pytest.raises(ValueError):
        generate("   ", 4)


def test_planted_facts_are_findable_by_agent_tools():
    """End-to-end sanity: evidence survives chunking and grep on the bridge entity finds both hops."""
    bench = generate(make_haystack(5_000), n_questions=4, types=["multi_hop"], seed=2)
    tb = Toolbox(Document(bench.text))
    for it in bench.items:
        obs = tb.grep(it.metadata["bridge"], k=5)
        assert all(ev in obs for ev in it.evidence)


# -- harder questions ------------------------------------------------------------

def test_default_items_record_difficulty():
    bench = generate(make_haystack(4_000), n_questions=8, seed=1)
    want = {"single_hop": (1, "easy"), "multi_hop": (2, "medium"), "numeric": (2, "medium"),
            "unanswerable": (0, "medium")}
    for it in bench.items:
        assert (it.metadata["hops"], it.metadata["difficulty"]) == want[it.type]
        assert it.metadata["confusers"] == 0 and "bridges" not in it.metadata
        assert it.type == "unanswerable" or "distractors" not in it.metadata


@pytest.mark.parametrize("type_, hops, confusers, level", [
    ("single_hop", 1, 0, "easy"), ("single_hop", 1, 2, "medium"), ("multi_hop", 2, 0, "medium"),
    ("multi_hop", 3, 0, "hard"), ("multi_hop", 2, 1, "hard"), ("unanswerable", 0, 0, "medium"),
    ("unanswerable", 0, 3, "hard"), ("numeric", 2, 1, "hard"),
])
def test_difficulty_level(type_, hops, confusers, level):
    assert difficulty_level(type_, hops, confusers) == level and level in DIFFICULTIES


def test_three_hop_chains():
    text = make_haystack(6_000)
    bench = generate(text, n_questions=24, types=["multi_hop"], seed=4, max_hops=3)
    three = [it for it in bench.items if it.metadata["hops"] == 3]
    assert 0 < len(three) < 24  # a mix of 2- and 3-hop chains
    assert check_evidence(bench.items, {"doc": bench.text}) == []
    tb = Toolbox(Document(bench.text))
    for it in three:
        first, teacher = it.metadata["bridges"]
        assert len(it.evidence) == 3 and it.metadata["difficulty"] == "hard"
        assert "the teacher of the " in it.question
        assert first in it.evidence[0] and first in it.evidence[1] and teacher in it.evidence[1]
        assert teacher in it.evidence[2] and it.answer in it.evidence[2] and it.answer.lower() not in text.lower()
        # each hop is findable by grepping the entity the previous one revealed
        assert it.evidence[1] in tb.grep(first, k=5) and it.evidence[2] in tb.grep(teacher, k=5)


@pytest.mark.parametrize("seed", range(4))
def test_confusers_are_planted_near_misses_that_never_answer(seed):
    text = make_haystack(8_000)
    bench = generate(text, n_questions=16, seed=seed, max_hops=3, confusers=2)
    assert check_evidence(bench.items, {"doc": bench.text}) == []
    all_evidence = {e for it in bench.items for e in it.evidence}
    for it in bench.items:
        meta = it.metadata
        assert meta["confusers"] == 2 and meta["difficulty"] == "hard" or it.type == "single_hop"
        near = meta["distractors"][-2:]
        assert len(meta["distractors"]) == 2 + (it.type == "unanswerable")
        assert len(meta["depths"]) == len(it.evidence) + len(meta["distractors"])
        for c in near:
            assert c in bench.text and c not in all_evidence
            if it.type != "unanswerable":
                assert it.answer not in c  # a near miss never states the answer
        if it.type == "numeric":
            stated = re.findall(r"In (\w+), the [\w ]+ of (\w+) produced", " ".join(it.evidence + near))
            assert len(stated) == len(set(stated))  # no season gets two figures for one place
        if it.type == "unanswerable" and "produce in" in it.question:
            season = it.question.rsplit(" ", 1)[-1].rstrip("?")
            place = re.search(r"of (\w+) produce", it.question).group(1)
            assert f"In {season}, the" not in " ".join(d for d in meta["distractors"] if f"of {place} " in d)


def test_similar_place_shares_the_stem():
    bench = generate(make_haystack(6_000), n_questions=40, types=["single_hop"], seed=0, confusers=3)
    similar = 0
    for it in bench.items:
        if it.question.startswith("Who is the"):
            role, place = re.match(r"Who is the (.+) of (\w+)\?", it.question).groups()
            for c in it.metadata["distractors"]:
                m = re.match(r"The (.+) of (\w+) is", c)
                assert m and (m.group(1) != role) != (m.group(2) != place)  # exactly one of the two differs
                if m.group(2) != place:
                    similar += 1
                    assert m.group(2)[:2] == place[:2]
    assert similar > 0


def test_hard_knobs_validated_and_defaults_unchanged():
    text = make_haystack(2_000)
    with pytest.raises(ValueError):
        generate(text, 4, max_hops=4)
    with pytest.raises(ValueError):
        generate(text, 4, confusers=-1)
    a = generate(text, 8, seed=3)
    b = generate(text, 8, seed=3, max_hops=2, confusers=0)
    assert a.text == b.text and a.items == b.items


# -- CLI -------------------------------------------------------------------------

def test_cli_writes_doc_and_dataset(tmp_path, capsys):
    book = tmp_path / "moby.txt"
    book.write_text(make_haystack(3_000), encoding="utf-8")
    out = tmp_path / "data"
    assert cli.main([str(book), "--haystack", "2000", "--out", str(out), "-n", "6",
                     "--types", "single_hop,numeric"]) == 0
    items = load_jsonl(out / "moby.jsonl")
    assert len(items) == 6 and {it.type for it in items} == {"single_hop", "numeric"}
    assert check_evidence(items, {"moby": (out / "moby.txt").read_text(encoding="utf-8")}) == []
    assert (out / "haystack2000.jsonl").exists()
    assert "moby: 6 questions" in capsys.readouterr().out

    assert cli.main(["--haystack", "3000", "--out", str(out), "-n", "8", "--max-hops", "3",
                     "--confusers", "1"]) == 0
    items = load_jsonl(out / "haystack3000.jsonl")
    assert all(it.metadata["confusers"] == 1 for it in items)
    assert "hard=" in capsys.readouterr().out
    assert {it.type for it in items} == set(DEFAULT_TYPES)  # aggregate is opt-in

    assert cli.main(["--haystack", "4000", "--out", str(out), "-n", "4", "--types", "aggregate,numeric"]) == 0
    items = load_jsonl(out / "haystack4000.jsonl")
    assert [it.type for it in items] == ["aggregate", "numeric"] * 2
    assert "aggregate=2" in capsys.readouterr().out


@pytest.mark.parametrize("argv", [["--out", "x"], ["--haystack", "100", "--out", "x", "--types", "bogus"],
                                  ["missing.txt", "--out", "x"], ["--haystack", "100", "--out", "x", "-n", "0"],
                                  ["--haystack", "100", "--out", "x", "--confusers", "4"],
                                  ["--haystack", "100", "--out", "x", "--max-hops", "1"]])
def test_cli_bad_usage(argv, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as e:
        cli.main(argv)
    assert e.value.code == 2


# -- aggregate questions ---------------------------------------------------------

def test_aggregate_is_a_valid_opt_in_type():
    assert "aggregate" in QUESTION_TYPES and "aggregate" not in DEFAULT_TYPES
    assert _item(type="aggregate", answer="2", evidence=["a.", "b."]).type == "aggregate"
    with pytest.raises(ValueError, match="at least two evidence"):
        _item(type="aggregate", answer="1", evidence=["a."])


@pytest.mark.parametrize("seed", range(3))
def test_aggregate_questions_count_or_sum_scattered_mentions(seed):
    text = make_haystack(8_000)
    bench = generate(text, n_questions=12, types=["aggregate"], seed=seed)
    assert check_evidence(bench.items, {"doc": bench.text}) == []
    lo, hi = AGGREGATE_MENTIONS
    ops = set()
    for it in bench.items:
        meta = it.metadata
        k = meta["mentions"]
        ops.add(meta["op"])
        assert lo <= k <= hi and len(it.evidence) == k == len(set(it.evidence)) == meta["hops"]
        assert meta["difficulty"] == "hard" and len(meta["depths"]) == k
        if meta["op"] == "count":
            assert it.question.startswith("How many times did") and it.answer == str(k)
            person, town = re.match(r"How many times did (.+) travel to (\w+)\?", it.question).groups()
            assert all(f"{person} travelled to {town}." in e for e in it.evidence)
            assert bench.text.count(f"{person} travelled to {town}.") == k  # no other mention to over-count
        else:
            assert int(it.answer) == sum(meta["operands"]) and len(meta["operands"]) == k
            assert all(f" shipped {v} " in e for v, e in zip(meta["operands"], it.evidence))
    assert ops == {"count", "sum"}


def test_aggregate_confusers_are_distinct_and_not_counted():
    bench = generate(make_haystack(10_000), n_questions=16, types=["aggregate"], seed=2, confusers=3)
    assert check_evidence(bench.items, {"doc": bench.text}) == []
    for it in bench.items:
        near = it.metadata["distractors"]
        assert len(near) == 3 == len(set(near)) and not set(near) & set(it.evidence)
        assert all(c in bench.text for c in near)
        if it.metadata["op"] == "count":
            person, town = re.match(r"How many times did (.+) travel to (\w+)\?", it.question).groups()
            assert all(f"{person} travelled to {town}." not in c for c in near)
        else:
            place = re.search(r"of (\w+) ship", it.question).group(1)
            # a near miss is a similar place's shipment or a receipt, never another shipment from this place
            assert all(f"of {place} shipped" not in c for c in near)
            assert all(it.answer not in re.findall(r"\d+", c) for c in near)


def test_aggregate_in_a_mixed_benchmark():
    bench = generate(make_haystack(8_000), n_questions=10, types=QUESTION_TYPES, seed=1)
    assert Counter(it.type for it in bench.items) == {t: 2 for t in QUESTION_TYPES}
    assert check_evidence(bench.items, {"doc": bench.text}) == []
