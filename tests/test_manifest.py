"""Run manifests next to eval / ablation CSVs: backend detection, read/write, runner wiring (offline)."""

import io
import json

import httpx
import pytest

from dolphinmind.agent import ScriptedLLM
from dolphinmind.agent.llm import HFChatLLM, OpenAICompatLLM
from dolphinmind.eval import generate, save_jsonl
from dolphinmind.eval.manifest import (Manifest, RunRecord, TokenUsage, describe_llm, manifest_path, read_manifest,
                                       write_manifest)
from dolphinmind.evaluation import make_haystack


def _openai(**kw):
    return OpenAICompatLLM(transport=httpx.MockTransport(lambda r: httpx.Response(500)), api_key="", max_retries=0,
                           sleep=lambda s: None, **kw)


def test_describe_llm_tells_real_backends_from_scripted_ones(monkeypatch):
    monkeypatch.delenv("DOLPHIN_MODEL", raising=False)
    assert describe_llm(ScriptedLLM([])) == ("ScriptedLLM", "", False)
    assert describe_llm(_openai(model="qwen2.5-7b")) == ("openai", "qwen2.5-7b", True)
    assert describe_llm(_openai()) == ("openai", "gpt-4o-mini", True)  # the documented default

    class HFModel:
        name_or_path = "Qwen/Qwen2.5-1.5B-Instruct"

    assert describe_llm(HFChatLLM(HFModel(), tokenizer=None)) == ("hf", "Qwen/Qwen2.5-1.5B-Instruct", True)
    assert describe_llm(HFChatLLM(object(), tokenizer=None)) == ("hf", "", False)  # no name: not provable

    class Wrapper:  # e.g. a caching or metering wrapper
        def __init__(self, llm):
            self.llm = llm

        def chat(self, messages):
            return self.llm.chat(messages)

    assert describe_llm(Wrapper(ScriptedLLM([]))) == ("ScriptedLLM", "", False)
    assert describe_llm(Wrapper(_openai(model="m"))) == ("openai", "m", True)


def test_record_keeps_only_the_endpoint_host(monkeypatch):
    monkeypatch.setenv("DOLPHIN_API_KEY", "sk-secret-never-recorded")
    llm = OpenAICompatLLM(model="m", base_url="https://user:pw@api.example.com:8443/v1",
                          transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    rec = RunRecord.for_llm(llm, questions=3)
    assert rec.host == "api.example.com" and rec.real and rec.started.endswith("+00:00") and rec.version
    assert "secret" not in json.dumps(rec.__dict__) and "pw" not in rec.host


def test_write_read_append_and_replace(tmp_path):
    csv_path = tmp_path / "res" / "abl.csv"
    assert manifest_path(csv_path) == tmp_path / "res" / "abl.run.json"
    assert read_manifest(csv_path) is None
    write_manifest(csv_path, "ablation", RunRecord("openai", "m", True, questions=4))
    write_manifest(csv_path, "ablation", RunRecord("ScriptedLLM", questions=2), append=True)
    m = read_manifest(csv_path)
    assert m.kind == "ablation" and [r.backend for r in m.runs] == ["openai", "ScriptedLLM"]
    assert m.models == ["openai:m", "ScriptedLLM"] and m.mixed and not m.real
    assert read_manifest(manifest_path(csv_path)).runs == m.runs  # the .run.json path itself works too

    write_manifest(csv_path, "ablation", RunRecord("openai", "m", True))  # replace (eval runs, --fresh)
    m = read_manifest(csv_path)
    assert len(m.runs) == 1 and m.real and not m.mixed
    write_manifest(csv_path, "eval", RunRecord("hf", "q", True), append=True)  # other kind: start over
    assert read_manifest(csv_path).kind == "eval" and len(read_manifest(csv_path).runs) == 1
    assert not Manifest("eval").real  # no runs recorded proves nothing

    with pytest.raises(ValueError):
        write_manifest(csv_path, "bogus", RunRecord("x"))


def test_unreadable_manifests_raise_and_appending_recovers(tmp_path):
    csv_path = tmp_path / "r.csv"
    for bad in ("{not json", '{"kind": "eval"}', '{"kind": "eval", "runs": [{"model": "m"}]}', "[]"):
        manifest_path(csv_path).write_text(bad)
        with pytest.raises(ValueError):
            read_manifest(csv_path)
    write_manifest(csv_path, "eval", RunRecord("openai", "m", True), append=True)
    assert len(read_manifest(csv_path).runs) == 1
    data = json.loads(manifest_path(csv_path).read_text())
    data["runs"][0]["future_field"] = 1  # newer writers may add fields
    manifest_path(csv_path).write_text(json.dumps(data))
    assert read_manifest(csv_path).runs[0].model == "m"


def test_token_usage_from_meter_totals_and_round_trip(tmp_path):
    from dolphinmind.eval.runner import MeteredLLM

    meter = MeteredLLM(ScriptedLLM(["abcd", "abcdefgh"]))
    assert TokenUsage.from_meter(meter) == TokenUsage()  # nothing spent, nothing estimated
    meter.chat([{"role": "user", "content": "x" * 40}])
    meter.chat([{"role": "user", "content": "x" * 20}])
    u = TokenUsage.from_meter(meter, prices=(1.0, 2.0))
    assert (u.calls, u.prompt_tokens, u.completion_tokens, u.total_tokens) == (2, 15, 3, 18)
    assert u.estimated and u.estimated_calls == 2 and u.cost_usd == pytest.approx((15 + 6) / 1e6)
    assert TokenUsage.from_meter(meter).cost_usd is None  # no prices, no cost

    both = TokenUsage.total([u, TokenUsage(1, 10, 2, cost_usd=0.5)])
    assert (both.calls, both.total_tokens, both.estimated, both.estimated_calls) == (3, 30, True, 2)
    assert both.cost_usd == pytest.approx(0.5 + 21e-6)
    assert TokenUsage.total([u, TokenUsage(1, 10, 2)]).cost_usd is None  # one part unpriced: total unknown

    csv_path = tmp_path / "r.csv"
    write_manifest(csv_path, "ablation", RunRecord("ScriptedLLM", usage=u))
    write_manifest(csv_path, "ablation", RunRecord("openai", "m", True, usage=TokenUsage(1, 10, 2, cost_usd=0.5)),
                   append=True)
    m = read_manifest(csv_path)
    assert m.runs[0].usage == u and m.usage_complete
    assert m.usage == both and m.usage.estimated  # aggregated over the runs

    data = json.loads(manifest_path(csv_path).read_text())
    assert data["runs"][0]["usage"]["estimated"] is True and data["runs"][1]["usage"]["cost_usd"] == 0.5
    del data["runs"][1]["usage"]  # a record written before usage was tracked
    manifest_path(csv_path).write_text(json.dumps(data))
    m = read_manifest(csv_path)
    assert m.runs[1].usage is None and not m.usage_complete and m.usage == TokenUsage.total([u])
    assert Manifest("eval", [RunRecord("x")]).usage is None

    data["runs"][0]["usage"] = {"calls": "many"}
    manifest_path(csv_path).write_text(json.dumps(data))
    with pytest.raises(ValueError, match="usage"):
        read_manifest(csv_path)


# -- runner wiring -----------------------------------------------------------------------

@pytest.fixture(scope="module")
def bench():
    return generate(make_haystack(2_000), n_questions=4, seed=3, doc_id="hay")


@pytest.fixture
def dataset(tmp_path, bench):
    (tmp_path / "hay.txt").write_text(bench.text, encoding="utf-8")
    save_jsonl(bench.items, tmp_path / "hay.jsonl")
    return tmp_path / "hay.jsonl"


def test_eval_runner_records_a_scripted_backend(dataset, tmp_path):
    from dolphinmind.eval.runner import main

    out_csv = tmp_path / "res" / "eval.csv"
    err = io.StringIO()
    code = main([str(dataset), "--systems", "truncation,bm25", "--quiet", "--n-boot", "20", "--chunk-size", "64",
                 "--overlap", "16", "--out", str(out_csv)], llm=ScriptedLLM(["not found"] * 8),
                stdout=io.StringIO(), stderr=err)
    assert code == 0, err.getvalue()
    m = read_manifest(out_csv)
    assert m.kind == "eval" and not m.real and len(m.runs) == 1
    run = m.runs[0]
    assert run.backend == "ScriptedLLM" and run.questions == 4 and run.datasets == [str(dataset)]
    assert run.settings["systems"] == ["truncation", "bm25"] and run.settings["chunk_size"] == 64
    assert run.settings["embedder"] == "" and str(manifest_path(out_csv)) in err.getvalue()
    # truncation + bm25 answer with one call each per question; the scripted backend's tokens are estimates
    assert run.usage.calls == 8 and run.usage.estimated and run.usage.estimated_calls == 8
    assert run.usage.total_tokens > 0 and run.usage.cost_usd is None


def test_eval_runner_records_reported_usage_and_cost(dataset, tmp_path):
    from dolphinmind.eval.runner import main

    def handler(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": "not found"}}],
                                          "usage": {"prompt_tokens": 100, "completion_tokens": 5}})

    llm = OpenAICompatLLM(model="m", api_key="", transport=httpx.MockTransport(handler))
    out_csv = tmp_path / "eval.csv"
    code = main([str(dataset), "--systems", "truncation", "--quiet", "--n-boot", "20", "--prices", "1,10",
                 "--out", str(out_csv)], llm=llm, stdout=io.StringIO(), stderr=io.StringIO())
    assert code == 0
    usage = read_manifest(out_csv).runs[0].usage
    assert usage == TokenUsage(4, 400, 20, False, 0, pytest.approx((400 * 1 + 20 * 10) / 1e6))


def test_ablation_runner_appends_per_invocation_and_fresh_resets(dataset, tmp_path, bench):
    pytest.importorskip("faiss")
    from dolphinmind.eval.ablation import main

    out_csv = tmp_path / "abl.csv"
    argv = [str(dataset), "--systems", "truncation", "--chunk-sizes", "64", "--top-ks", "2", "--quiet",
            "--n-boot", "20", "--out", str(out_csv)]

    def run(extra, llm):
        return main(argv + extra, llm=llm, stdout=io.StringIO(), stderr=io.StringIO())

    assert run(["--limit", "2"], ScriptedLLM(["x"] * 2)) == 0
    assert run([], _openai(model="m")) == 0  # 2 more questions; the endpoint fails -> error rows, still recorded
    m = read_manifest(out_csv)
    assert [r.backend for r in m.runs] == ["ScriptedLLM", "openai"] and m.mixed and not m.real
    assert m.runs[0].settings["evaluated"] == 2 and m.runs[0].settings["chunk_sizes"] == [64]

    assert run([], ScriptedLLM(["x"] * 4)) == 0  # retries the failed rows: another record
    assert len(read_manifest(out_csv).runs) == 3
    m = read_manifest(out_csv)
    assert m.runs[0].usage.calls == 2 and m.runs[1].usage.calls == 0  # the failing endpoint answered nothing
    assert m.runs[2].usage.calls == 2 and m.usage.calls == 4 and m.usage_complete
    assert run(["--fresh"], ScriptedLLM(["x"] * 4)) == 0
    assert [r.backend for r in read_manifest(out_csv).runs] == ["ScriptedLLM"]


def test_aborted_ablation_still_records_its_rows_and_spend(dataset, tmp_path):
    pytest.importorskip("faiss")
    from dolphinmind.eval.ablation import main

    out_csv = tmp_path / "abl.csv"
    # two answers, then the endpoint fails permanently and --max-errors 0 aborts the run
    replies = [{"usage": {"prompt_tokens": 50, "completion_tokens": 2}}] * 2

    def handler(request):
        if replies:
            return httpx.Response(200, json={"choices": [{"message": {"content": "x"}}], **replies.pop()})
        return httpx.Response(400, text="bad request")

    llm = OpenAICompatLLM(model="m", api_key="", transport=httpx.MockTransport(handler), max_retries=0)
    code = main([str(dataset), "--systems", "truncation", "--chunk-sizes", "64", "--top-ks", "2", "--quiet",
                 "--max-errors", "0", "--n-boot", "20", "--out", str(out_csv)], llm=llm, stdout=io.StringIO(),
                stderr=io.StringIO())
    assert code == 1
    run = read_manifest(out_csv).runs[0]
    assert run.settings["evaluated"] == 2  # the failure that tripped the limit is not a row: it is retried
    assert run.usage == TokenUsage(2, 100, 4)
