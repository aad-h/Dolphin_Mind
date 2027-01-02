"""Repeated runs: per-call sampling overrides, clustered CIs, run-to-run spread, averaged pairing."""

import contextvars
import json
import math
import threading

import httpx
import pytest

from dolphinmind.agent import OpenAICompatLLM, ScriptedLLM, current_sampling, sampling
from dolphinmind.eval import Spread, bootstrap_ci, cluster_bootstrap_ci, repeat_spread
from dolphinmind.eval.metrics import QuestionScore, clustered, summarize
from dolphinmind.eval.significance import compare_pair, mean_defined, values_by_system


# -- sampling overrides ----------------------------------------------------------------

def _recording_llm(bodies, temperature=0.2):
    def server(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}],
                                         "usage": {"prompt_tokens": 1, "completion_tokens": 1}})
    return OpenAICompatLLM(model="m", base_url="http://fake/v1", api_key="", temperature=temperature,
                           transport=httpx.MockTransport(server))


def test_sampling_overrides_temperature_and_adds_seed_only_inside_the_block():
    bodies = []
    llm = _recording_llm(bodies)
    msg = [{"role": "user", "content": "hi"}]
    llm.chat(msg)
    with sampling(temperature=0.9, seed=7) as s:
        assert s == current_sampling()
        llm.chat(msg)
    llm.chat(msg)
    assert "seed" not in bodies[0] and bodies[0]["temperature"] == 0.2
    assert bodies[1]["seed"] == 7 and bodies[1]["temperature"] == 0.9
    assert "seed" not in bodies[2] and bodies[2]["temperature"] == 0.2


def test_seed_alone_keeps_the_backend_temperature():
    bodies = []
    llm = _recording_llm(bodies, temperature=0.0)
    with sampling(seed=3):
        llm.chat([{"role": "user", "content": "x"}])
    assert bodies[0]["temperature"] == 0.0 and bodies[0]["seed"] == 3


def test_sampling_follows_copied_contexts_but_not_other_threads():
    seen = {}

    def read(name):
        seen[name] = current_sampling().seed

    with sampling(seed=11):
        ctx = contextvars.copy_context()
        plain = threading.Thread(target=read, args=("plain",))  # a new thread starts from the default context
        plain.start()
        plain.join()
    copied = threading.Thread(target=ctx.run, args=(read, "copied"))
    copied.start()
    copied.join()
    assert seen == {"plain": None, "copied": 11}
    assert current_sampling().seed is None


def test_sampling_is_ignored_by_scripted_backends_and_validates_temperature():
    llm = ScriptedLLM(["a"])
    with sampling(temperature=1.0, seed=1):
        assert llm.chat([{"role": "user", "content": "q"}]) == "a"
    with pytest.raises(ValueError):
        with sampling(temperature=-0.1):
            pass


# -- clustered bootstrap ---------------------------------------------------------------

def test_cluster_ci_counts_questions_and_weighs_them_equally():
    est = cluster_bootstrap_ci([[1, 1, 1], [0], [None, None]], n_boot=200)
    assert est.n == 2  # the all-undefined cluster is dropped
    assert est.mean == pytest.approx(0.5)  # mean of per-question means, not of the 4 runs
    assert est.lo <= est.mean <= est.hi


def test_cluster_ci_collapses_without_variation_and_handles_no_data():
    assert cluster_bootstrap_ci([[1, 1], [1, 1]]).lo == 1.0
    assert cluster_bootstrap_ci([]).n == 0 and math.isnan(cluster_bootstrap_ci([[None]]).mean)
    with pytest.raises(ValueError):
        cluster_bootstrap_ci([[1]], confidence=1.0)


def test_cluster_ci_covers_run_to_run_variance():
    # every question is right in half its runs: the per-question means are all 0.5, so resampling
    # questions alone would give a zero-width interval; resampling runs too does not
    flips = [[1.0, 0.0] for _ in range(30)]
    means_only = bootstrap_ci([sum(c) / len(c) for c in flips], n_boot=500)
    both = cluster_bootstrap_ci(flips, n_boot=500)
    assert means_only.hi - means_only.lo == 0
    assert both.hi - both.lo > 0.1
    assert both.mean == pytest.approx(0.5)


def test_cluster_ci_is_deterministic_and_handles_unequal_run_counts():
    data = [[1, 0, 1], [0, 0], [1], [1, 1, 0, 0]]
    a = cluster_bootstrap_ci(data, n_boot=300, seed=4)
    b = cluster_bootstrap_ci(data, n_boot=300, seed=4)
    assert (a.lo, a.hi) == (b.lo, b.hi) and a.n == 4 and 0 <= a.lo < a.hi <= 1


def test_clustered_groups_by_key_in_first_seen_order():
    assert clustered([1, 2, 3, 4], ["b", "a", "b", "a"]) == [[1, 3], [2, 4]]
    with pytest.raises(ValueError):
        clustered([1], [])


def test_summarize_with_clusters_reports_questions_not_runs():
    scores = [QuestionScore(id=q, type="single_hop", gold="g", prediction="p", exact=ok, fuzzy=ok, f1=float(ok),
                            evidence_recall=None, citation_precision=None)
              for q, ok in [("q1", True), ("q1", False), ("q2", True), ("q2", True)]]
    flat = summarize(scores, n_boot=100)
    rep = summarize(scores, n_boot=100, clusters=[s.id for s in scores])
    assert flat["all"]["fuzzy"].n == 4 and rep["all"]["fuzzy"].n == 2
    assert rep["all"]["fuzzy"].mean == pytest.approx(0.75) and rep["single_hop"]["fuzzy"].n == 2
    with pytest.raises(ValueError):
        summarize(scores, clusters=["q1"])


# -- spread ----------------------------------------------------------------------------

def test_repeat_spread_gives_per_run_means_sd_and_range():
    sp = repeat_spread({1: [1, 0, None], 0: [1, 1, 1], 2: [None]})
    assert sp.means == [1.0, 0.5]  # run order; the empty run is skipped
    assert sp.runs == 2 and sp.sd == pytest.approx(math.sqrt(0.125))
    assert sp.fmt(1, pct=True) == "35.4 (50.0-100.0)"
    assert Spread([0.5]).fmt() == "n/a" and math.isnan(Spread([]).sd)


# -- pairing repeated runs ---------------------------------------------------------------

def test_values_by_system_averages_repeated_runs():
    rows = [{"system": "a", "doc_id": "d", "id": "q", "fuzzy": v} for v in ("True", "False", True, "")]
    rows.append({"system": "a", "doc_id": "d", "id": "u", "fuzzy": ""})
    vals = values_by_system(rows, "fuzzy")
    assert vals == {"a": {("d", "q"): pytest.approx(2 / 3), ("d", "u"): None}}
    assert mean_defined([None, float("nan")]) is None


def test_mcnemar_is_skipped_once_values_are_run_averages():
    binary = compare_pair("a", {1: 1.0, 2: 0.0}, "b", {1: 0.0, 2: 0.0}, "fuzzy", n_boot=100)
    averaged = compare_pair("a", {1: 0.5, 2: 1.0}, "b", {1: 0.0, 2: 0.5}, "fuzzy", n_boot=100)
    assert binary.p_mcnemar is not None and binary.a_only == 1
    assert averaged.p_mcnemar is None and averaged.p == averaged.p_bootstrap
    assert averaged.diff == pytest.approx(0.5)
