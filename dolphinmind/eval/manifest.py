"""Run manifests: which backend and model produced a results CSV, recorded next to it.

A results CSV holds scores but not where they came from, so a table built from it cannot tell a
real-model run from a pipeline check with a scripted backend. ``run_agent_eval.py`` and
``run_ablation.py`` therefore write ``<results>.run.json`` beside their CSV::

    results/agent_eval.csv
    results/agent_eval.run.json   <- {"kind": "eval", "runs": [{"backend": "openai", "model": ..., "real": true}]}

Each invocation is one :class:`RunRecord`. An eval run replaces the manifest; an ablation run appends
to it (the CSV is resumed across invocations, possibly with different backends) unless ``--fresh``
starts over. :attr:`Manifest.real` is true only when every recorded run used a known real backend
(:data:`REAL_BACKENDS`) with a model name, which is what ``run_report.py`` checks before presenting
numbers as model results.

Each record also carries the run's :class:`TokenUsage`: LLM calls, prompt / completion tokens, how
many calls had their tokens estimated (~4 chars/token, because the backend reported no usage) and the
cost when ``--prices`` was given. Records written before usage was tracked have ``usage = None``.

No secrets are recorded: the base URL is reduced to its host, and API keys are never read here.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import urlsplit

FORMAT = 1
KINDS = ("eval", "ablation")
SUFFIX = ".run.json"
#: backend classes that call an actual language model -> the ``--backend`` name they come from
REAL_BACKENDS = {"OpenAICompatLLM": "openai", "HFChatLLM": "hf"}


def manifest_path(results: str | Path) -> Path:
    """``results/agent_eval.csv`` -> ``results/agent_eval.run.json``."""
    return Path(results).with_suffix(SUFFIX)


def _model_name(model: Any) -> str:
    """A model's name: the string itself, or a Hugging Face model's ``name_or_path``."""
    if isinstance(model, str):
        return model
    for obj in (model, getattr(model, "config", None)):
        for attr in ("name_or_path", "_name_or_path"):
            name = getattr(obj, attr, None)
            if isinstance(name, str) and name:
                return name
    return ""


def describe_llm(llm: Any) -> Tuple[str, str, bool]:
    """``(backend, model, real)`` for a chat backend object.

    ``backend`` is the ``--backend`` name for the known real classes and the class name otherwise
    (``ScriptedLLM``, a test double, a notebook's own wrapper); ``real`` is true only for a known real
    class with a model name. Wrappers exposing the wrapped backend as ``.llm`` are looked through once.
    """
    inner = getattr(llm, "llm", None)
    if inner is not None and type(llm).__name__ not in REAL_BACKENDS and hasattr(inner, "chat"):
        llm = inner
    cls = type(llm).__name__
    model = _model_name(getattr(llm, "model", ""))
    if cls in REAL_BACKENDS:
        return REAL_BACKENDS[cls], model, bool(model)
    return cls, model, False


def _host(url: Any) -> str:
    return urlsplit(url).hostname or "" if isinstance(url, str) and url else ""


@dataclass
class TokenUsage:
    """LLM spend of one run: calls, tokens, whether any were estimated, and cost if priced."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated: bool = False  # some token counts are ~4 chars/token estimates, not backend-reported
    estimated_calls: int = 0
    cost_usd: Optional[float] = None  # None when no prices were given

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @classmethod
    def from_meter(cls, meter: Any, prices: Optional[Tuple[float, float]] = None) -> "TokenUsage":
        """Totals of a :class:`~dolphinmind.eval.runner.MeteredLLM` (anything with its counters).

        ``prices`` is USD per 1M ``(input, output)`` tokens, as in ``--prices``.
        """
        p, c = int(meter.prompt_tokens), int(meter.completion_tokens)
        est_calls = int(getattr(meter, "estimated_calls", 0))
        cost = None if prices is None else round((p * prices[0] + c * prices[1]) / 1e6, 8)
        return cls(int(meter.calls), p, c, est_calls > 0 or (bool(meter.estimated) and p + c > 0), est_calls, cost)

    @classmethod
    def total(cls, usages: Iterable["TokenUsage"]) -> "TokenUsage":
        """The sum of ``usages``; the cost is ``None`` unless every part was priced."""
        parts = list(usages)
        costs = [u.cost_usd for u in parts]
        cost = None if not parts or any(c is None for c in costs) else round(sum(c for c in costs if c), 8)
        return cls(sum(u.calls for u in parts), sum(u.prompt_tokens for u in parts),
                   sum(u.completion_tokens for u in parts), any(u.estimated for u in parts),
                   sum(u.estimated_calls for u in parts), cost)

    @classmethod
    def from_dict(cls, d: Any) -> "TokenUsage":
        if not isinstance(d, dict):
            raise ValueError("usage must be an object")
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        try:
            out = cls(**known)
            for name in ("calls", "prompt_tokens", "completion_tokens", "estimated_calls"):
                setattr(out, name, int(getattr(out, name)))
            out.estimated = bool(out.estimated)
            out.cost_usd = None if out.cost_usd is None else float(out.cost_usd)
        except (TypeError, ValueError) as e:
            raise ValueError(f"bad usage: {e}") from e
        return out


@dataclass
class RunRecord:
    """One invocation of an eval or ablation runner."""

    backend: str  # "openai", "hf", or the class name of an injected backend (e.g. "ScriptedLLM")
    model: str = ""  # empty when the backend has no model name
    real: bool = False  # answers came from a known real backend with a model name
    host: str = ""  # OpenAI-compatible endpoint host, never the full URL
    started: str = ""  # ISO 8601, UTC
    command: str = ""
    datasets: List[str] = field(default_factory=list)
    questions: int = 0  # questions evaluated in this invocation (per system / cell)
    settings: Dict[str, Any] = field(default_factory=dict)
    version: str = ""
    usage: Optional[TokenUsage] = None  # None in records written before usage was tracked

    @classmethod
    def for_llm(cls, llm: Any, **kw: Any) -> "RunRecord":
        """A record for ``llm`` (see :func:`describe_llm`), stamped with the time and package version."""
        from .. import __version__

        backend, model, real = describe_llm(llm)
        kw.setdefault("started", datetime.now(timezone.utc).isoformat(timespec="seconds"))
        kw.setdefault("version", __version__)
        return cls(backend, model, real, _host(getattr(llm, "base_url", "")), **kw)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RunRecord":
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        if not isinstance(known.get("backend"), str):
            raise ValueError("run record lacks a backend")
        if known.get("usage") is not None:
            known["usage"] = TokenUsage.from_dict(known["usage"])
        return cls(**known)


@dataclass
class Manifest:
    """Everything recorded about the runs behind one results CSV."""

    kind: str  # "eval" or "ablation"
    runs: List[RunRecord] = field(default_factory=list)

    @property
    def real(self) -> bool:
        """Every run used a real backend with a model name (and there is at least one run)."""
        return bool(self.runs) and all(r.real for r in self.runs)

    @property
    def models(self) -> List[str]:
        """Distinct ``backend:model`` (or just the backend) labels, in order of first use."""
        return list(dict.fromkeys(f"{r.backend}:{r.model}" if r.model else r.backend for r in self.runs))

    @property
    def mixed(self) -> bool:
        """Rows in the CSV may come from more than one backend or model."""
        return len(self.models) > 1

    @property
    def usage(self) -> Optional[TokenUsage]:
        """Total spend of the runs that recorded it, ``None`` if none did (see :attr:`usage_complete`)."""
        recorded = [r.usage for r in self.runs if r.usage is not None]
        return TokenUsage.total(recorded) if recorded else None

    @property
    def usage_complete(self) -> bool:
        """Every run recorded its usage (older records did not)."""
        return bool(self.runs) and all(r.usage is not None for r in self.runs)

    def to_dict(self) -> Dict[str, Any]:
        return {"format": FORMAT, "kind": self.kind, "runs": [asdict(r) for r in self.runs]}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Manifest":
        if not isinstance(d, dict) or d.get("kind") not in KINDS or not isinstance(d.get("runs"), list):
            raise ValueError("not a run manifest")
        return cls(d["kind"], [RunRecord.from_dict(r) for r in d["runs"]])


def read_manifest(results: str | Path) -> Optional[Manifest]:
    """The manifest next to ``results`` (or at a ``.run.json`` path), ``None`` if there is none.

    Raises ``ValueError`` for a file that exists but is not a manifest.
    """
    path = Path(results)
    path = path if path.name.endswith(SUFFIX) else manifest_path(path)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return Manifest.from_dict(data)
    except (json.JSONDecodeError, TypeError, ValueError, UnicodeDecodeError) as e:
        raise ValueError(f"{path}: {e}") from e


def write_manifest(results: str | Path, kind: str, record: RunRecord, *, append: bool = False) -> Path:
    """Record ``record`` beside ``results``: replace the manifest, or with ``append`` add to it.

    Appending to a missing, unreadable or other-kind manifest starts a new one. Returns the path.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}")
    runs: List[RunRecord] = []
    if append:
        try:
            old = read_manifest(results)
        except ValueError:
            old = None
        if old is not None and old.kind == kind:
            runs = old.runs
    path = manifest_path(results)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(Manifest(kind, runs + [record]).to_dict(), indent=2) + "\n", encoding="utf-8")
    return path
