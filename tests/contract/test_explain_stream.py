"""US2/US4/US5 outside judges for the instrument (specs/002, research R11).

Every judge below recomputes from the model and the contract independently —
none trusts a value the server reported. Tiny CPU models follow the
tests/contract/test_serve_api.py pattern (R11 path (a)).
"""
import base64
import json
import tempfile
import time
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

PROMPT = "The capital of France is"
SEED = 20260212
MC = (2, 128, 4, 4, 512, 50257, True)  # ModelConfig args (tiny capstone)


# --- fixtures ---------------------------------------------------------------

@pytest.fixture(scope="module")
def mc():
    from instruments.mem import ModelConfig
    return ModelConfig(*MC)


def _app_client(model, name, is_gpt2, max_model_len=2048):
    from tokenizer.tokenizer import Tokenizer
    from serve.server import Engine, build_app
    engine = Engine(model, name, Tokenizer(), device="cpu", is_gpt2=is_gpt2,
                    max_model_len=max_model_len)
    log = Path(tempfile.mkdtemp()) / "req.log"
    return TestClient(build_app(engine, name, log))


@pytest.fixture(scope="module")
def client(mc):
    from llm.model import Model
    torch.manual_seed(0)
    model = Model(mc).float().cpu().eval()
    with _app_client(model, "tiny", is_gpt2=False) as c:
        yield c


@pytest.fixture(scope="module")
def judge_model(mc):
    """The judge's own copy of the weights (same construction as the engine
    fixture => bit-identical), so every forward it runs is an independent
    recomputation, not a read of the server's state."""
    from llm.model import Model
    torch.manual_seed(0)
    return Model(mc).float().cpu().eval()


@pytest.fixture(scope="module")
def gpt2_client():
    from llm.gpt2 import GPT2
    torch.manual_seed(0)
    model = GPT2(n_layers=2, dim=128, n_heads=4).float().cpu().eval()
    with _app_client(model, "tiny-gpt2", is_gpt2=True) as c:
        yield c


# --- helpers ------------------------------------------------------------------

def _events(resp):
    """Parse the SSE body into (events, raw_lines); last line must be [DONE]."""
    assert resp.headers["content-type"].startswith("text/event-stream")
    lines = [ln for ln in resp.text.split("\n") if ln.startswith("data:")]
    assert lines and lines[-1] == "data: [DONE]", lines[-3:]
    events = [json.loads(ln[len("data: "):]) for ln in lines[:-1]]
    return events, lines


def _debug_run(client, prompt, max_tokens, *, seed=SEED,
               temperature=1.0, top_k=40, top_p=0.9):
    torch.manual_seed(seed)
    r = client.post("/generate", json={
        "prompt": prompt, "max_tokens": max_tokens, "stream": True,
        "debug": True, "temperature": temperature, "top_k": top_k,
        "top_p": top_p})
    assert r.status_code == 200, r.text[:500]
    return _events(r)


def _tok_text(tok, i):
    from tokenizer.bpe import SPECIALS
    s = SPECIALS.get(i)
    return s if s is not None else tok.decode([i])


def _drain_judge(events, n_prompt, max_tokens):
    """R2 shape: prefill*N, then step/nucleus/token triples, then done;
    seq contiguous from 0; count exact (research R11-4)."""
    M = max_tokens
    kinds = []
    for ev in events:
        t = ev.get("type")
        if "token" in ev and t is None:
            kinds.append("token")
        elif "top" in ev:
            kinds.append("nucleus")
        elif "done" in ev:
            kinds.append("done")
        else:
            kinds.append(t)
    assert kinds == ["prefill"] * n_prompt + \
        (["step", "nucleus", "token"] * M) + ["done"], kinds[:20]
    assert [ev["seq"] for ev in events] == list(range(len(events)))
    assert len(events) == n_prompt + 3 * M + 1


def _kv_judge(events, n_prompt, max_tokens, engine_mc, max_len):
    """kv.bytes recomputed in the test, not read from the server
    (research R11-3): 2*(K+V)*layers*kv_heads*d_head*batch*max_len*dtype."""
    d_head = engine_mc.dim // engine_mc.n_heads
    expect_bytes = (2 * engine_mc.n_layers * engine_mc.n_kv_heads * d_head
                    * 1 * max_len * 4)  # fp32
    i, s = 0, 0
    for ev in events:
        t = ev.get("type")
        if t == "prefill":
            assert ev["kv"] == {"bytes": expect_bytes, "n": i + 1}
            i += 1
        elif t == "step":
            assert ev["kv"] == {"bytes": expect_bytes, "n": n_prompt + s}
            s += 1
    assert i == n_prompt and s == max_tokens


def _nucleus_judge(events, judge, mc, tok, prompt, T=1.0, k=40, p=0.9):
    """Re-run the SAME trajectory on the judge's own model+cache and compare
    every nucleus event against an independent T->k->p recomputation
    (research R11-2)."""
    from infer.kv_cache import KVCache
    from infer.sampling import probabilities
    ids = tok.encode(prompt)
    d_head = mc.dim // mc.n_heads
    cache = KVCache(mc.n_layers, mc.n_kv_heads, d_head, batch=1,
                    max_len=len(ids) + 64, device="cpu", dtype=torch.float32)
    with torch.no_grad():
        logits = judge(torch.tensor([ids]), cache=cache)[:, -1]
    texts = [ev["token"] for ev in events
             if "token" in ev and ev.get("type") is None]
    nuclei = [ev for ev in events if "top" in ev]
    for i, nuc in enumerate(nuclei):
        probs = probabilities(logits, temperature=T, top_k=k, top_p=p)[0]
        # top-24: ids, texts and probabilities (max diff < 1e-4)
        x = logits[0].float()
        order = torch.argsort(x, descending=True, stable=True)[:24]
        assert len(nuc["top"]) == 24
        for (cid, ctext, cprob), j in zip(nuc["top"], order.tolist()):
            assert cid == j and ctext == _tok_text(tok, j)
            assert abs(cprob - float(probs[j].item())) < 1e-4
        # cut values as applied
        assert nuc["cut"]["k"] == min(k, x.shape[0])
        if p < 1.0:
            y = x / T
            if k < x.shape[0]:
                cut = torch.topk(y, k).values[-1]
                y = torch.where(y >= cut, y, torch.full_like(y, float("-inf")))
            srt, _ = y.sort(descending=True)
            cum = srt.softmax(dim=0).cumsum(dim=0)
            expect_p = float(cum[cum >= p][0].item())
            assert nuc["cut"]["p"] is not None
            assert abs(nuc["cut"]["p"] - expect_p) < 1e-6
        else:
            assert nuc["cut"]["p"] is None
        # chosen: a live candidate, and the following token event agrees
        assert probs[nuc["chosen"]] > 0
        assert nuc["params"] == {"T": T, "k": k, "p": p}
        assert texts[i] == tok.decode([nuc["chosen"]], skip_specials=True)
        if i < len(nuclei) - 1:  # continue the judge's decode on the
            with torch.no_grad():  # SAME sampled tokens (the real
                logits = judge(torch.tensor([[nuc["chosen"]]]),   # trajectory)
                               cache=cache)[:, -1]
    return texts


def _layer_tap_judge(events, n_layers):
    """Every step carries all n_layers in order, each with a decodable
    attn row (<= 64 uint8) and a 3-decimal res."""
    steps = [ev for ev in events if ev.get("type") == "step"]
    assert steps
    for st in steps:
        assert [l["i"] for l in st["layers"]] == list(range(n_layers))
        for l in st["layers"]:
            a = l["attn"]
            assert 1 <= a["len"] <= 64
            assert len(base64.b64decode(a["data"])) == a["len"]
            assert 0 <= l["res"] < 1e4
        e = st["embed"]
        assert 1 <= e["len"] <= 64 and e["mn"] <= e["mx"]
        assert len(base64.b64decode(e["data"])) == e["len"]


# --- T008: the pinned byte-identity judge (SC-002) ---------------------------

def test_debug_off_stream_is_byte_identical(client):
    """stream=true, debug=false/omitted: each line is EXACTLY the
    pre-instrumentation serialization — same fields, same key order, same
    separators (re-serialization must reproduce the line byte for byte)."""
    M = 16
    t0 = time.perf_counter()
    r = client.post("/generate", json={"prompt": PROMPT, "max_tokens": M,
                                      "stream": True, "debug": False})
    wall = time.perf_counter() - t0
    assert r.status_code == 200
    lines = [ln for ln in r.text.split("\n") if ln.startswith("data:")]
    assert len(lines) == M + 2
    for i, ln in enumerate(lines[:M]):
        ev = json.loads(ln[len("data: "):])
        assert list(ev.keys()) == ["token", "index"]
        assert ev["index"] == i
        assert ln == "data: " + json.dumps(
            {"token": ev["token"], "index": ev["index"]})
    done = json.loads(lines[M][len("data: "):])
    assert list(done.keys()) == ["done", "n_tokens", "tokens_per_s"]
    assert lines[M] == "data: " + json.dumps(
        {"done": True, "n_tokens": done["n_tokens"],
         "tokens_per_s": done["tokens_per_s"]})
    assert lines[M + 1] == "data: [DONE]"
    print(f"\n[T008 wall] debug-off: {M} tokens in {wall:.2f}s "
          f"({M / wall:.1f} tok/s wall)")


def test_debug_omitted_equals_debug_false(client):
    M = 8
    torch.manual_seed(SEED)
    a = client.post("/generate", json={"prompt": PROMPT, "max_tokens": M,
                                      "stream": True, "debug": False})
    torch.manual_seed(SEED)
    b = client.post("/generate", json={"prompt": PROMPT, "max_tokens": M,
                                      "stream": True})
    la = [ln for ln in a.text.split("\n") if ln.startswith("data:")]
    lb = [ln for ln in b.text.split("\n") if ln.startswith("data:")]
    # same seed => identical token lines; done lines structurally equal
    # (tokens_per_s is wall-clock, so value-equal only in the same run)
    assert len(la) == M + 2 and la[:M] == lb[:M] and la[-1] == lb[-1]
    da = json.loads(la[M][len("data: "):])
    db = json.loads(lb[M][len("data: "):])
    assert list(da.keys()) == ["done", "n_tokens", "tokens_per_s"]
    assert da == db or (da["n_tokens"] == db["n_tokens"] == M
                        and da["done"] is True)


def test_debug_off_nonstream_unchanged(client):
    M = 8
    r = client.post("/generate", json={"prompt": PROMPT, "max_tokens": M,
                                      "stream": False, "debug": False})
    assert r.status_code == 200
    body = r.json()
    assert set(body.keys()) == {"text", "n_tokens", "tokens_per_s"}
    assert body["n_tokens"] == M and isinstance(body["text"], str)


def test_debug_flag_is_noop_when_stream_false(client):
    M = 8
    r = client.post("/generate", json={"prompt": PROMPT, "max_tokens": M,
                                      "stream": False, "debug": True})
    assert r.status_code == 200
    assert set(r.json().keys()) == {"text", "n_tokens", "tokens_per_s"}


# --- T024: the headless drain judge (SC-005) ---------------------------------

def test_headless_drain(client, mc, judge_model):
    from tokenizer.tokenizer import Tokenizer
    M = 16
    tok = Tokenizer()
    n_prompt = len(tok.encode(PROMPT))
    # greedy (the T->0 limit): deterministic sampling, so the debug stream
    # and a non-streaming run match token-for-token with no seed juggling
    events, _ = _debug_run(client, PROMPT, M, temperature=1e-9)
    _drain_judge(events, n_prompt, M)
    _layer_tap_judge(events, mc.n_layers)
    # the concatenated token texts equal the non-streaming result for the
    # same prompt/params
    r2 = client.post("/generate", json={"prompt": PROMPT, "max_tokens": M,
                                       "stream": False, "temperature": 1e-9})
    assert r2.status_code == 200, r2.text[:300]
    text = "".join(ev["token"] for ev in events
                   if "token" in ev and ev.get("type") is None)
    assert text == r2.json()["text"]


# --- T025: the nucleus truth judge (SC-003) ----------------------------------

def test_nucleus_truth(client, mc, judge_model):
    from tokenizer.tokenizer import Tokenizer
    M = 8
    events, _ = _debug_run(client, PROMPT, M)
    _nucleus_judge(events, judge_model, mc, Tokenizer(), PROMPT)


def test_nucleus_truth_low_temperature(client, mc, judge_model):
    """A second parameter point (T=0.3, k=10, p=0.5) so the cut logic is
    judged at a non-default operating point."""
    from tokenizer.tokenizer import Tokenizer
    M = 6
    events, _ = _debug_run(client, PROMPT, M, temperature=0.3, top_k=10,
                           top_p=0.5)
    _nucleus_judge(events, judge_model, mc, Tokenizer(), PROMPT,
                  T=0.3, k=10, p=0.5)


# --- T026: the KV truth judge (SC-004) ----------------------------------------

def test_kv_truth(client, mc):
    from tokenizer.tokenizer import Tokenizer
    M = 8
    n_prompt = len(Tokenizer().encode(PROMPT))
    events, _ = _debug_run(client, PROMPT, M)
    _kv_judge(events, n_prompt, M, mc, max_len=n_prompt + M)


# --- T027: the size judge (SC-008) -------------------------------------------

def test_stream_size_bound(client):
    M = 128
    torch.manual_seed(SEED)
    r = client.post("/generate", json={"prompt": PROMPT, "max_tokens": M,
                                      "stream": True, "debug": True})
    assert r.status_code == 200
    raw = len(r.content)
    assert raw < 1_000_000, f"hard limit breached: {raw} bytes"
    print(f"\n[T027 size] 128-token debug stream: {raw / 1024:.1f} KB "
          f"target <= 500 KB: {'OK' if raw <= 500 * 1024 else 'OVER'}")
    assert raw / M <= 8 * 1024  # proportional: never unbounded


# --- T028: the edge judges -----------------------------------------------------

def test_one_token_prompt_passes_judges(client, mc, judge_model):
    from tokenizer.tokenizer import Tokenizer
    tok = Tokenizer()
    prompt = "Hello"
    n_prompt = len(tok.encode(prompt))
    assert n_prompt == 1  # the edge case under test
    M = 8
    events, _ = _debug_run(client, prompt, M)
    _drain_judge(events, n_prompt, M)
    _kv_judge(events, n_prompt, M, mc, max_len=n_prompt + M)
    _nucleus_judge(events, judge_model, mc, tok, prompt)


def test_gpt2_variant_passes_judges(gpt2_client):
    from tokenizer.tokenizer import Tokenizer
    from llm.gpt2 import GPT2
    from infer.kv_cache import KVCache
    from infer.sampling import probabilities
    tok = Tokenizer()
    prompt, M = PROMPT, 6
    n_prompt = len(tok.encode(prompt))

    # byte identity (debug-off grammar)
    r = gpt2_client.post("/generate", json={"prompt": prompt, "max_tokens": M,
                                           "stream": True, "debug": False})
    lines = [ln for ln in r.text.split("\n") if ln.startswith("data:")]
    for i, ln in enumerate(lines[:M]):
        ev = json.loads(ln[len("data: "):])
        assert list(ev.keys()) == ["token", "index"]
        assert ln == "data: " + json.dumps(
            {"token": ev["token"], "index": ev["index"]})

    events, _ = _debug_run(gpt2_client, prompt, M)
    _drain_judge(events, n_prompt, M)

    from instruments.mem import ModelConfig  # tiny gpt2: same geometry
    gmc = ModelConfig(2, 128, 4, 4, 512, 50257, tie_weights=True)
    _kv_judge(events, n_prompt, M, gmc, max_len=n_prompt + M)

    # nucleus truth on the judge's own tiny gpt2
    torch.manual_seed(0)
    judge = GPT2(n_layers=2, dim=128, n_heads=4).float().cpu().eval()
    d_head = gmc.dim // gmc.n_heads
    ids = tok.encode(prompt)
    cache = KVCache(gmc.n_layers, gmc.n_kv_heads, d_head, batch=1,
                    max_len=len(ids) + 64, device="cpu", dtype=torch.float32)
    with torch.no_grad():
        logits = judge(torch.tensor([ids]), cache=cache)[:, -1]
    nuclei = [ev for ev in events if "top" in ev]
    for i, nuc in enumerate(nuclei):
        probs = probabilities(logits, temperature=1.0, top_k=40, top_p=0.9)[0]
        for (cid, ctext, cprob), j in zip(
                nuc["top"], torch.argsort(logits[0].float(), descending=True,
                                          stable=True)[:24].tolist()):
            assert cid == j and abs(cprob - float(probs[j].item())) < 1e-4
        if i < len(nuclei) - 1:
            with torch.no_grad():
                logits = judge(torch.tensor([[nuc["chosen"]]]),
                               cache=cache)[:, -1]


def test_max_tokens_2047_proportional_size(client, mc):
    """The engine's len(ids)+max_tokens <= max_model_len(2048) bound makes
    2048 unreachable with a >=1-token prompt: 2047 is the max real run."""
    from tokenizer.tokenizer import Tokenizer
    prompt, M = "Hi", 2047
    n_prompt = len(Tokenizer().encode(prompt))
    assert n_prompt + M <= 2048
    t0 = time.perf_counter()
    torch.manual_seed(SEED)
    r = client.post("/generate", json={"prompt": prompt, "max_tokens": M,
                                      "stream": True, "debug": True})
    wall = time.perf_counter() - t0
    assert r.status_code == 200
    events, _ = _events(r)
    _drain_judge(events, n_prompt, M)
    raw = len(r.content)
    per_step = raw / M / 1024
    print(f"\n[T028 size] 2047-token debug stream: {raw / 1024:.1f} KB "
          f"({per_step:.2f} KB/token-step), {wall:.1f}s wall")
    assert per_step <= 10  # proportional (contract: ~4.6 KB/token-step)


# --- T034: the static endpoint judges (SC-006, FR-003/FR-004) ----------------

def test_explain_weights_payload(client, mc):
    r = client.get("/explain/weights")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("application/json")
    raw = len(r.content)
    assert raw < 2 * 1024 * 1024, f"payload too big: {raw}"
    t0 = time.perf_counter()
    r = client.get("/explain/weights")
    serve = time.perf_counter() - t0
    assert serve < 1.0, f"slow serve: {serve:.2f}s"
    body = json.loads(r.content)
    # tiny capstone: 2 layers x 9 entries (7 weight matrices + 2 gamma strips)
    assert len(body["layers"]) == mc.n_layers
    names = [m["name"] for m in body["layers"][0]["matrices"]]
    assert names == ["attn.q", "attn.k", "attn.v", "attn.o",
                     "mlp.w1", "mlp.w2", "mlp.w3",
                     "a_norm.\u03b3", "f_norm.\u03b3"], names
    for lay in body["layers"]:
        for m in lay["matrices"]:
            _check_matrix(m)
    assert body["embedding"]["name"] == "transform"
    _check_matrix(body["embedding"])
    print(f"\n[T034] /explain/weights {raw / 1024:.1f} KB, served in "
          f"{serve * 1000:.0f} ms")


def _check_matrix(m):
    g = m["grid"]
    data = base64.b64decode(g["data"])
    assert len(data) == g["w"] * g["h"], (m["name"], len(data), g)
    assert g["w"] <= 96 and g["h"] <= 96
    assert g["mn"] <= g["mx"]


def test_gpt2_weights_inventory(gpt2_client):
    r = gpt2_client.get("/explain/weights")
    assert r.status_code == 200
    body = json.loads(r.content)
    names = [m["name"] for m in body["layers"][0]["matrices"]]
    assert names == ["attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj",
                     "ln_1.\u03b3", "ln_1.\u03b2", "ln_2.\u03b3",
                     "ln_2.\u03b2"], names
    for lay in body["layers"]:
        assert len(lay["matrices"]) == 8
        for m in lay["matrices"]:
            _check_matrix(m)
    assert body["embedding"]["name"] == "wte"
    _check_matrix(body["embedding"])


# --- T047: the merges judge (US5, research R6) -------------------------------

def _reduce_merges(tz, tid, merges):
    """Replay the history on the token's own base bytes; it must reduce to
    the token id under the merge table."""
    ids = list(tz.id2bytes[tid])
    assert len(merges) == len(ids) - 1, (tid, len(merges), len(ids))
    for a, b in merges:
        key = (a << 16) | b
        assert key in tz.token_of, (tid, (a, b))
        pos = None
        for i in range(len(ids) - 1):
            if ids[i] == a and ids[i + 1] == b:
                pos = i
                break
        assert pos is not None, (tid, (a, b), ids)
        ids = ids[:pos] + [tz.token_of[key]] + ids[pos + 2:]
    assert len(ids) == 1 and ids[0] == tid


def test_prefill_merges_reduce_to_token_ids(client):
    from tokenizer.tokenizer import Tokenizer
    tok = Tokenizer()
    prompt = PROMPT
    ids = tok.encode(prompt)
    events, _ = _debug_run(client, prompt, 6)
    prefill = [ev for ev in events if ev.get("type") == "prefill"]
    assert len(prefill) == len(ids)
    for ev, tid in zip(prefill, ids):
        if len(tok.id2bytes[tid]) == 1:
            assert "merges" not in ev, (tid, ev.get("merges"))
        else:
            _reduce_merges(tok, tid, ev["merges"])


def test_explain_model_facts(client, mc):
    from llm.model import Model
    r = client.get("/explain/model")
    assert r.status_code == 200
    b = r.json()
    got = {k: v for k, v in b.items() if k != "n_params"}
    assert got == {"name": "tiny", "variant": "capstone",
                   "n_layers": mc.n_layers, "dim": mc.dim,
                   "n_heads": mc.n_heads, "n_kv_heads": mc.n_kv_heads,
                   "d_head": mc.dim // mc.n_heads,
                   "mlp_dim": mc.mlp_width, "vocab_size": mc.vocab,
                   "tie_weights": True}, b
    torch.manual_seed(0)
    model = Model(mc)
    assert b["n_params"] == sum(p.numel() for p in model.parameters())
