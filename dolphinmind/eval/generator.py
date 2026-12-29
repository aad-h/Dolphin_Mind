"""Synthetic long-document QA generator.

Plants made-up facts about invented people and places into a long text (a real
public-domain book or the needle haystack) at random sentence boundaries and
writes questions whose answers depend on them:

* ``single_hop``   one planted sentence answers the question
* ``multi_hop``    two sentences linked by a bridge entity, planted independently
* ``numeric``      two quantities that must be added or subtracted
* ``unanswerable`` the entity is mentioned, but the asked-for fact never is
* ``aggregate``    3-6 scattered mentions that must all be found and counted or summed
  ("How many times did X travel to Y?"); opt-in, not part of the default mix

Every name is invented and checked against the source text, and every entity is
used by one question only, so no planted fact can answer a different question.

Two knobs make the questions harder (both off by default, which keeps earlier seeds' output):

* ``max_hops=3`` lets half of the ``multi_hop`` questions chain three facts through two
  bridge entities (role -> person -> teacher -> fact)
* ``confusers=k`` plants ``k`` near-miss facts per question: the same relation about a
  similar-looking entity (``Brenholm`` / ``Brengate``), a different role of the same place, a
  different animal of the same person, a relative's birthplace, another season's figure. They
  never answer the question, but a reader matching on surface overlap picks them up.

Every item's metadata records ``hops`` (facts to chain), ``confusers`` (near misses planted)
and ``difficulty`` (``easy`` / ``medium`` / ``hard``, see :func:`difficulty_level`).
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .dataset import DEFAULT_TYPES, DIFFICULTIES, QUESTION_TYPES, UNANSWERABLE, EvalItem

_BOUNDARY = re.compile(r"(?<=[.!?])\s+")

_ONSETS = ["b", "br", "d", "dr", "f", "g", "gr", "h", "k", "l", "m", "n", "p", "qu", "r", "s", "t", "th", "v", "w", "z"]
_VOWELS = ["a", "e", "i", "o", "u", "ae", "ei", "ou"]
_CODAS = ["", "n", "r", "l", "s", "th", "m", "nd", "rk", "x"]
_PLACE_SUFFIXES = ["holm", "gate", "ford", "mere", "wick", "dale", "stead", "moor"]

_ROLES = ["lighthouse keeper", "harbour master", "chief archivist", "head brewer", "bridge warden",
          "royal cartographer"]
_ANIMALS = ["raven", "mule", "tortoise", "falcon", "goat", "ferret"]
_GOODS = [("sacks of flour", "mill"), ("barrels of cider", "press"), ("bolts of cloth", "loom house"),
          ("crates of salt", "salt works")]
_SEASONS = ["spring", "summer", "autumn", "winter"]
_RELATIVES = ["sister", "brother", "mother", "cousin"]
_MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
           "November", "December"]
AGGREGATE_MENTIONS = (3, 6)  # inclusive range of mentions an aggregate question combines
MAX_CONFUSERS = 3


@dataclass
class _Plan:
    """A question plus the fact sentences to plant (evidence) and extra mentions (distractors)."""

    type: str
    question: str
    answer: str
    evidence: List[str]
    distractors: List[str] = field(default_factory=list)
    metadata: Dict[str, object] = field(default_factory=dict)
    hops: int = 1
    confuse: Optional[Callable[[], str]] = None  # makes one fresh near-miss fact for this question


@dataclass
class SyntheticBenchmark:
    """A document with planted facts and the questions about them."""

    doc_id: str
    text: str
    items: List[EvalItem]


class _Names:
    """Pronounceable invented names, unique within a benchmark and absent from the source text."""

    def __init__(self, rng: random.Random, source_text: str):
        self.rng = rng
        self.used: set[str] = set()  # every name and name part handed out so far
        self.source_words = set(re.findall(r"[a-z]+", source_text.lower()))

    def _syllables(self, n: int) -> str:
        return "".join(self.rng.choice(_ONSETS) + self.rng.choice(_VOWELS) + self.rng.choice(_CODAS)
                       for _ in range(n))

    def _fresh(self, make: Callable[[], str]) -> str:
        for _ in range(1000):
            name = make()
            parts = name.split()
            if (len(name) > 3 and name not in self.used and not any(p in self.used for p in parts)
                    and not any(p.lower() in self.source_words for p in parts)):
                self.used.update([name, *parts])
                return name
        raise RuntimeError("could not generate a fresh name")

    def word(self) -> str:
        return self._fresh(lambda: self._syllables(2).capitalize())

    def person(self) -> str:
        return self._fresh(lambda: f"{self._syllables(1).capitalize()}{self.rng.choice(['a', 'o', 'is'])} "
                                   f"{self._syllables(2).capitalize()}")

    def place(self) -> str:
        return self._fresh(lambda: self._syllables(1).capitalize() + self.rng.choice(_PLACE_SUFFIXES))

    def similar_place(self, place: str) -> str:
        """A fresh place with the same stem and another suffix (``Brenholm`` -> ``Brengate``), else any place."""
        suffix = next((x for x in _PLACE_SUFFIXES if place.endswith(x)), None)
        if suffix is not None:
            stem = place[: -len(suffix)]
            for other in self.rng.sample(_PLACE_SUFFIXES, len(_PLACE_SUFFIXES)):
                name = stem + other
                if name not in self.used and name.lower() not in self.source_words:
                    self.used.add(name)
                    return name
        return self.place()


# -- question templates ----------------------------------------------------------

def _role_elsewhere(rng: random.Random, n: _Names, role: str, place: str) -> str:
    """Near miss for "the <role> of <place>": the same role of a similar place, or another role of it."""
    if rng.random() < 0.5:
        return f"The {role} of {n.similar_place(place)} is {n.person()}."
    return f"The {rng.choice([r for r in _ROLES if r != role])} of {place} is {n.person()}."


def _born_elsewhere(rng: random.Random, n: _Names, person: str) -> str:
    return f"{person}'s {rng.choice(_RELATIVES)} was born in {n.place()}."


def _other_pet(rng: random.Random, n: _Names, person: str, animal: str) -> str:
    return f"{person} keeps a {rng.choice([a for a in _ANIMALS if a != animal])} named {n.word()}."


def _single_hop(rng: random.Random, n: _Names, max_hops: int = 2) -> _Plan:
    kind = rng.randrange(3)
    if kind == 0:
        role, place, person = rng.choice(_ROLES), n.place(), n.person()
        return _Plan("single_hop", f"Who is the {role} of {place}?", person,
                     [f"The {role} of {place} is {person}."], confuse=lambda: _role_elsewhere(rng, n, role, place))
    if kind == 1:
        person, animal, pet = n.person(), rng.choice(_ANIMALS), n.word()
        return _Plan("single_hop", f"What is the name of {person}'s {animal}?", pet,
                     [f"{person} keeps a {animal} named {pet}."], confuse=lambda: _other_pet(rng, n, person, animal))
    person, town = n.person(), n.place()
    return _Plan("single_hop", f"In which town was {person} born?", town, [f"{person} was born in {town}."],
                 confuse=lambda: _born_elsewhere(rng, n, person))


def _multi_hop(rng: random.Random, n: _Names, max_hops: int = 2) -> _Plan:
    role, place, person = rng.choice(_ROLES), n.place(), n.person()
    chain = [f"The {role} of {place} is {person}."]
    subject, bridges = f"the {role} of {place}", [person]
    if max_hops >= 3 and rng.random() < 0.5:  # no draw at the default, so earlier seeds are unchanged
        teacher = n.person()
        chain.append(f"{person} was trained by {teacher}.")
        subject, bridges = f"the teacher of {subject}", [person, teacher]
    last = bridges[-1]
    meta: Dict[str, object] = {"bridge": person}
    if len(bridges) > 1:
        meta["bridges"] = list(bridges)
    if rng.random() < 0.5:
        town = n.place()
        return _Plan("multi_hop", f"In which town was {subject} born?", town,
                     chain + [f"{last} was born in {town}."], metadata=meta, hops=len(chain) + 1,
                     confuse=lambda: _born_elsewhere(rng, n, last))
    animal, pet = rng.choice(_ANIMALS), n.word()
    return _Plan("multi_hop", f"What is the name of the {animal} kept by {subject}?", pet,
                 chain + [f"{last} keeps a {animal} named {pet}."], metadata=meta, hops=len(chain) + 1,
                 confuse=lambda: _other_pet(rng, n, last, animal))


def _figure_elsewhere(rng: random.Random, n: _Names, works: str, place: str, goods: str, asked: Sequence[str],
                      stated: set[str], avoid: Sequence[int]) -> str:
    """Near miss for a production figure: another season at the same place, or an asked season at a similar
    place. ``stated`` holds the seasons already given a figure for ``place`` (asked ones included, so an
    unanswerable question's season is never stated); it is updated, so no season gets two figures."""
    value = rng.randint(20, 900)
    while value in avoid:
        value = rng.randint(20, 900)
    free = [x for x in _SEASONS if x not in stated]
    if free and rng.random() < 0.5:
        season = rng.choice(free)
        stated.add(season)
        return f"In {season}, the {works} of {place} produced {value} {goods}."
    return f"In {rng.choice(list(asked))}, the {works} of {n.similar_place(place)} produced {value} {goods}."


def _numeric(rng: random.Random, n: _Names, max_hops: int = 2) -> _Plan:
    goods, works = rng.choice(_GOODS)
    place = n.place()
    s1, s2 = rng.sample(_SEASONS, 2)
    a, b = rng.randint(20, 900), rng.randint(20, 900)
    while b == a:
        b = rng.randint(20, 900)
    facts = [f"In {s1}, the {works} of {place} produced {a} {goods}.",
             f"In {s2}, the {works} of {place} produced {b} {goods}."]
    meta: Dict[str, object]
    if rng.random() < 0.5:
        q = f"How many {goods} did the {works} of {place} produce in {s1} and {s2} combined?"
        answer, meta = a + b, {"op": "sum", "operands": [a, b]}
    else:
        hi, lo = (s1, s2) if a > b else (s2, s1)
        q = f"How many more {goods} did the {works} of {place} produce in {hi} than in {lo}?"
        answer, meta = abs(a - b), {"op": "difference", "operands": [a, b]}
    stated = {s1, s2}
    return _Plan("numeric", q, str(answer), facts, metadata=meta, hops=2,
                 confuse=lambda: _figure_elsewhere(rng, n, works, place, goods, (s1, s2), stated, (a, b, answer)))


def _unanswerable(rng: random.Random, n: _Names, max_hops: int = 2) -> _Plan:
    """Mention the entity (so keyword search finds something) but never plant the asked-for fact."""
    if rng.random() < 0.5:
        person, town, animal = n.person(), n.place(), rng.choice(_ANIMALS)
        return _Plan("unanswerable", f"What is the name of {person}'s {animal}?", UNANSWERABLE, [],
                     distractors=[f"{person} was born in {town}."], hops=0,
                     confuse=lambda: _other_pet(rng, n, person, animal))
    goods, works = rng.choice(_GOODS)
    place = n.place()
    s1, s2 = rng.sample(_SEASONS, 2)
    stated = {s1, s2}  # s1 has the distractor's figure, s2 must never get one
    return _Plan("unanswerable", f"How many {goods} did the {works} of {place} produce in {s2}?", UNANSWERABLE, [],
                 distractors=[f"In {s1}, the {works} of {place} produced {rng.randint(20, 900)} {goods}."], hops=0,
                 confuse=lambda: _figure_elsewhere(rng, n, works, place, goods, (s2,), stated, ()))


def _distinct(make: Callable[[], str], seen: set[str]) -> str:
    """Call ``make`` until it returns a sentence not in ``seen`` (then record it), so near misses never repeat."""
    for _ in range(100):
        sentence = make()
        if sentence not in seen:
            seen.add(sentence)
            return sentence
    raise RuntimeError("could not make a distinct near miss")


def _aggregate(rng: random.Random, n: _Names, max_hops: int = 2) -> _Plan:
    """Several mentions scattered through the text that must all be found: a count of trips or a sum of shipments.

    Near misses: a relative's trip or a trip to a similar-named town; a shipment from a similar-named place, or
    goods the same place received rather than shipped.
    """
    k = rng.randint(*AGGREGATE_MENTIONS)
    months = rng.sample(_MONTHS, k)
    seen: set[str] = set()
    if rng.random() < 0.5:
        person, town = n.person(), n.place()
        facts = [f"In {m}, {person} travelled to {town}." for m in months]
        seen.update(facts)

        def trip_elsewhere() -> str:
            month = rng.choice(_MONTHS)
            if rng.random() < 0.5:
                return f"In {month}, {person}'s {rng.choice(_RELATIVES)} travelled to {town}."
            return f"In {month}, {person} travelled to {n.similar_place(town)}."

        return _Plan("aggregate", f"How many times did {person} travel to {town}?", str(k), facts,
                     metadata={"op": "count", "mentions": k}, hops=k, confuse=lambda: _distinct(trip_elsewhere, seen))
    goods, works = rng.choice(_GOODS)
    place = n.place()
    values = [rng.randint(5, 90) for _ in months]
    total = sum(values)
    facts = [f"In {m}, the {works} of {place} shipped {v} {goods}." for m, v in zip(months, values)]
    seen.update(facts)

    def shipment_elsewhere() -> str:
        value = rng.randint(5, 90)
        while value in values or value == total:
            value = rng.randint(5, 90)
        if rng.random() < 0.5:
            return f"In {rng.choice(_MONTHS)}, the {works} of {n.similar_place(place)} shipped {value} {goods}."
        return f"In {rng.choice(_MONTHS)}, the {works} of {place} received {value} {goods}."

    return _Plan("aggregate", f"How many {goods} did the {works} of {place} ship in total?", str(total), facts,
                 metadata={"op": "sum", "mentions": k, "operands": values}, hops=k,
                 confuse=lambda: _distinct(shipment_elsewhere, seen))


def difficulty_level(type_: str, hops: int, confusers: int) -> str:
    """``easy`` / ``medium`` / ``hard`` from how much has to be combined and whether near misses compete.

    One point per fact beyond the first that must be chained or combined (``hops - 1``), one for an
    unanswerable question (the reader must notice the fact is absent), one if near misses were planted:
    0 is easy, 1 medium, 2 or more hard.
    """
    points = max(hops - 1, 0) + (type_ == "unanswerable") + (confusers > 0)
    return DIFFICULTIES[min(points, 2)]


_TEMPLATES: Dict[str, Callable[[random.Random, _Names, int], _Plan]] = {
    "single_hop": _single_hop,
    "multi_hop": _multi_hop,
    "numeric": _numeric,
    "unanswerable": _unanswerable,
    "aggregate": _aggregate,
}


# -- planting ------------------------------------------------------------------

def plant_sentences(text: str, sentences: Sequence[str], rng: random.Random) -> Tuple[str, List[float]]:
    """Insert each sentence after a random sentence boundary of ``text``, keeping its original whitespace.

    Returns the new text and each sentence's depth (0..1, by character offset in the original text).
    Sentences are never inserted inside one another.
    """
    boundaries = [m.start() for m in _BOUNDARY.finditer(text)] or [len(text)]
    offsets = [rng.choice(boundaries) for _ in sentences]
    depths = [off / max(len(text), 1) for off in offsets]
    # insert from the back so earlier offsets stay valid; ties keep the given order
    out = text
    for off, sent in sorted(zip(offsets, sentences), key=lambda p: p[0], reverse=True):
        out = out[:off] + " " + sent + out[off:]
    return out, depths


def generate(
    text: str,
    n_questions: int = 40,
    types: Sequence[str] = DEFAULT_TYPES,
    seed: int = 0,
    doc_id: str = "doc",
    id_prefix: Optional[str] = None,
    max_hops: int = 2,
    confusers: int = 0,
) -> SyntheticBenchmark:
    """Plant facts into ``text`` and return the document plus ``n_questions`` items.

    Question types are assigned round-robin from ``types`` so the mix is balanced; the default
    :data:`~dolphinmind.eval.dataset.DEFAULT_TYPES` leaves out the opt-in ``aggregate`` type.
    ``max_hops`` (2 or 3) is the longest ``multi_hop`` chain; ``confusers`` (0 to
    :data:`MAX_CONFUSERS`) near-miss facts are planted per question.
    The same ``seed`` and inputs always produce the same benchmark.
    """
    if n_questions < 1:
        raise ValueError("n_questions must be >= 1")
    if max_hops not in (2, 3):
        raise ValueError("max_hops must be 2 or 3")
    if not 0 <= confusers <= MAX_CONFUSERS:
        raise ValueError(f"confusers must be between 0 and {MAX_CONFUSERS}")
    unknown = [t for t in types if t not in _TEMPLATES]
    if unknown or not types:
        raise ValueError(f"types must be a non-empty subset of {QUESTION_TYPES}, got {list(types)}")
    if not text.strip():
        raise ValueError("source text is empty")

    rng = random.Random(seed)
    names = _Names(rng, text)
    plans = [_TEMPLATES[types[i % len(types)]](rng, names, max_hops) for i in range(n_questions)]
    for p in plans:
        if p.confuse is not None:
            p.distractors += [p.confuse() for _ in range(confusers)]

    sentences = [s for p in plans for s in p.evidence + p.distractors]
    doc, depths = plant_sentences(text, sentences, rng)

    prefix = id_prefix if id_prefix is not None else f"{doc_id}-"
    items: List[EvalItem] = []
    pos = 0
    for i, p in enumerate(plans):
        k = len(p.evidence) + len(p.distractors)
        n_confusers = confusers if p.confuse is not None else 0
        meta = dict(p.metadata, depths=[round(d, 4) for d in depths[pos: pos + k]], hops=p.hops,
                    confusers=n_confusers)
        meta["difficulty"] = difficulty_level(p.type, p.hops, n_confusers)
        if p.distractors:
            meta["distractors"] = list(p.distractors)
        pos += k
        items.append(EvalItem(id=f"{prefix}{i:04d}", question=p.question, answer=p.answer, type=p.type,
                              evidence=list(p.evidence), doc_id=doc_id, metadata=meta))
    return SyntheticBenchmark(doc_id=doc_id, text=doc, items=items)
