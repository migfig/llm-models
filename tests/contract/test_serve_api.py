"""US8 T070 — contract conformance for POST /generate (contracts/serve-api.md).

Runs the real endpoint (FastAPI TestClient) against a tiny capstone-variant
model on CPU — contract behavior is model-agnostic (R11 path (a)).
"""
import json
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

PROMPT = "The capital of France is"


@pytest.fixture(scope="module")
def client():
    from instruments.mem import ModelConfig
    from llm.model import Model
    from tokenizer.tokenizer import Tokenizer
    from serve.server import Engine, build_app
    mc = ModelConfig(2, 128, 4, 4, 512, 50257, tie_weights=True)
    torch.manual_seed(0)
    model = Model(mc).float().cpu().eval()
    engine = Engine(model, "tiny", Tokenizer(), device="cpu", is_gpt2=False,
                    max_model_len=1024)
    import tempfile
    log = Path(tempfile.mkdtemp()) / "req.log"
    with TestClient(build_app(engine, "tiny", log)) as c:
        yield c


def _sse_events(resp):
    """Parse the SSE body into (events, done_lines) with the contract's line
    grammar: data: {...} lines, one per event."""
    assert resp.headers["content-type"].startswith("text/event-stream")
    lines = [ln for ln in resp.text.split("\n") if ln.startswith("data:")]
    assert lines[-1] == "data: [DONE]", f"last line is not data: [DONE]: {lines[-1]!r}"
    events = [json.loads(ln[len("data: "):]) for ln in lines[:-1]]
    return events


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model"] == "tiny"
    assert body["vocab"] == 50257


def test_streaming_sse_shape(client):
    r = client.post("/generate", json={"prompt": PROMPT, "max_tokens": 8,
                                      "stream": True})
    assert r.status_code == 200
    events = _sse_events(r)
    tokens = events[:-1]
    assert len(tokens) == 8
    for i, ev in enumerate(tokens):
        assert set(ev.keys()) == {"token", "index"}
        assert ev["index"] == i
        assert isinstance(ev["token"], str)
    done = events[-1]
    assert done["done"] is True
    assert done["n_tokens"] == 8
    assert done["tokens_per_s"] > 0


def test_non_stream_json(client):
    r = client.post("/generate", json={"prompt": PROMPT, "max_tokens": 8,
                                      "stream": False})
    assert r.status_code == 200
    body = r.json()
    assert set(body.keys()) == {"text", "n_tokens", "tokens_per_s"}
    assert isinstance(body["text"], str) and len(body["text"]) > 0
    assert body["n_tokens"] == 8
    assert body["tokens_per_s"] > 0


def test_defaults_apply(client):
    # no optional fields: defaults max_tokens=128, T=1.0, k=40, p=0.9,
    # stream=true (the contract default row)
    r = client.post("/generate", json={"prompt": PROMPT})
    assert r.status_code == 200
    events = _sse_events(r)
    assert events[-1]["n_tokens"] == 128


@pytest.mark.parametrize("bad,field", [
    ({}, "prompt"),
    ({"prompt": ""}, "prompt"),
    ({"prompt": PROMPT, "max_tokens": 0}, "max_tokens"),
    ({"prompt": PROMPT, "max_tokens": 2049}, "max_tokens"),
    ({"prompt": PROMPT, "temperature": 0.0}, "temperature"),
    ({"prompt": PROMPT, "temperature": -1}, "temperature"),
    ({"prompt": PROMPT, "top_k": 0}, "top_k"),
    ({"prompt": PROMPT, "top_p": 0.0}, "top_p"),
    ({"prompt": PROMPT, "top_p": 1.5}, "top_p"),
])
def test_bad_request_400(client, bad, field):
    r = client.post("/generate", json=bad)
    assert r.status_code == 400
    assert field in r.json()["detail"]


def test_503_model_not_loaded(tmp_path):
    from serve.server import build_app
    with TestClient(build_app(None, "tiny", tmp_path / "req.log")) as c:
        assert c.get("/health").status_code == 503
        r = c.post("/generate", json={"prompt": PROMPT})
        assert r.status_code == 503
        assert "detail" in r.json()


def test_per_request_log(tmp_path):
    from instruments.mem import ModelConfig
    from llm.model import Model
    from tokenizer.tokenizer import Tokenizer
    from serve.server import Engine, build_app
    log = tmp_path / "req.log"
    mc = ModelConfig(2, 128, 4, 4, 512, 50257, tie_weights=True)
    torch.manual_seed(0)
    model = Model(mc).float().cpu().eval()
    engine = Engine(model, "tiny", Tokenizer(), device="cpu", is_gpt2=False,
                    max_model_len=1024)
    with TestClient(build_app(engine, "tiny", log)) as c:
        r = c.post("/generate", json={"prompt": PROMPT, "max_tokens": 4,
                                     "stream": True})
        assert r.status_code == 200
    lines = [ln for ln in log.read_text().splitlines() if ln.strip()]
    assert len(lines) == 1
    rec = json.loads(lines[0])
    for key in ("prompt_len", "n_tokens", "ttft_s", "latency_s", "tok_s"):
        assert key in rec, f"missing log field {key}"
    from tokenizer.tokenizer import Tokenizer as _T
    assert rec["prompt_len"] == len(_T().encode(PROMPT))  # tokens, not chars
    assert rec["n_tokens"] == 4
    assert rec["ttft_s"] > 0 and rec["latency_s"] > rec["ttft_s"] * 0.5
    assert rec["tok_s"] > 0
