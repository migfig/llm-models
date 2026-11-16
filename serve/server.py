"""Phase 8 serving endpoint (US8 T074) — implements contracts/serve-api.md.

Hand-rolled engine: KV-cache decode (infer/kv_cache.py) + fp32 sampling
(infer/sampling.py). One prefill + N decode steps per request, generated on
device, sampled in fp32 (T068).

Measurement (contract "Measurement hooks"): one JSON line per request to the
request log — {model, status, prompt_len, n_tokens, ttft_s, latency_s, tok_s}
— with the definitions pinned here for the T075 comparison (both stacks are
measured the same way):
    ttft_s    = first-token wall time - request start (includes prefill)
    latency_s = last-token wall time - request start
    tok_s     = n_tokens / latency_s
The server generates exactly max_tokens (no early EOS stop): the contract
defines no stop semantics, and a fixed n_tokens keeps the 20-prompt
comparison's tok/s numbers comparable across stacks.

Streaming is step-driven: the SSE generator holds the engine across
prefill/step/finish, so each token event is emitted the moment it is
sampled (true per-token streaming, not a buffered flush).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from infer.kv_cache import KVCache
from infer.sampling import sample_token
from serve.explain import (TapCollector, build_weights, done_event,
                           model_facts, nucleus_event, prefill_event,
                           step_event, token_text)

# contract: field constraints and defaults (contracts/serve-api.md)
DEFAULTS = {"max_tokens": 128, "temperature": 1.0, "top_k": 40, "top_p": 0.9,
            "stream": True}
MAX_TOKENS_LIMIT = 2048


class _Step:
    __slots__ = ("cache", "logits", "ids", "t0", "n", "ttft")

    def __init__(self):
        self.cache = None
        self.logits = None
        self.ids: list[int] = []
        self.t0 = 0.0
        self.n = 0
        self.ttft = 0.0


class Engine:
    """One model + tokenizer behind the contract. The engine is busy while a
    request is in flight (prefill..finish): single-user laptop scope
    (contract non-goal), so one request at a time keeps the KV cache and the
    sampling RNG from interleaving."""

    def __init__(self, model, model_name: str, tokenizer, device: str,
                 is_gpt2: bool, max_model_len: int = 2048):
        self.model = model
        self.model_name = model_name
        self.tok = tokenizer
        self.device = device
        self.is_gpt2 = is_gpt2
        self.max_model_len = max_model_len
        self.mc = model.mc
        self.weight_dtype = next(model.parameters()).dtype
        self._active: _Step | None = None
        self._lock = __import__("threading").Lock()

    def prefill(self, prompt: str, max_tokens: int, tap=None) -> _Step:
        """Encode + first forward. Acquires the engine (busy until finish).
        tap (serve.explain.TapCollector, specs/002): when not None, the
        prefill forward's layer taps are collected for the debug stream;
        None is exactly the old path."""
        self._lock.acquire()
        if self._active is not None:
            raise RuntimeError("engine busy")
        ids = self.tok.encode(prompt)
        if len(ids) + max_tokens > self.max_model_len:
            self._lock.release()
            raise ValueError(
                f"prompt too long: {len(ids)} + {max_tokens} > "
                f"{self.max_model_len}")
        dh = self.mc.dim // self.mc.n_heads
        cache = KVCache(self.mc.n_layers, self.mc.n_kv_heads, dh, batch=1,
                        max_len=len(ids) + max_tokens, device=self.device,
                        dtype=self.weight_dtype)
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            logits = self.model(x, cache=cache, tap=tap)[:, -1]
        st = _Step()
        st.cache, st.logits, st.ids, st.t0 = cache, logits, ids, t0
        st.ttft = time.perf_counter() - t0
        self._active = st
        return st

    def decide(self, st: _Step, temperature: float, top_k: int,
               top_p: float) -> tuple[int, str]:
        """Sample one token from st.logits (no forward) — the decision the
        debug stream reports as a `nucleus` event before the token."""
        tok = sample_token(st.logits, temperature=temperature,
                           top_k=top_k, top_p=top_p)
        return tok, token_text(self.tok, tok)  # safe on lone continuation tokens

    def decode(self, st: _Step, tok: int, tap=None) -> None:
        """One decode forward fed with tok; the new logits are on st."""
        x = torch.tensor([[tok]], dtype=torch.long, device=self.device)
        with torch.no_grad():
            st.logits = self.model(x, st.cache, tap=tap)[:, -1]
        st.n += 1

    def step(self, st: _Step, temperature: float, top_k: int,
             top_p: float, tap=None) -> tuple[int, str]:
        """Sample one token, decode one step, return (token_id, decoded_text).
        tap (specs/002): collected on the decode forward when not None."""
        tok, text = self.decide(st, temperature, top_k, top_p)
        self.decode(st, tok, tap=tap)
        return tok, text

    def input_reprs(self, ids) -> torch.Tensor:
        """The REAL input representation of each token (specs/002 FR-004):
        capstone = the embedding row; GPT-2 = embedding + learned positional
        row, exactly as the model sees it. (s, dim), fp32, on CPU."""
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        with torch.no_grad():
            if self.is_gpt2:
                pos = torch.arange(len(ids), device=self.device)
                h = self.model.wte(x) + self.model.wpe(pos)
            else:
                h = self.model.transform(x)
        return h[0].float().cpu()

    def finish(self, st: _Step) -> dict:
        """Metrics for a finished request; releases the engine."""
        latency = time.perf_counter() - st.t0
        m = {"prompt_len": len(st.ids),
             "n_tokens": st.n,
             "ttft_s": round(st.ttft, 6),
             "latency_s": round(latency, 6),
             "tok_s": round(st.n / latency, 3)}
        self._active = None
        self._lock.release()
        return m

    def abandon(self, st: _Step) -> None:
        """Release without metrics (error path mid-stream)."""
        self._active = None
        self._lock.release()


def _validate(body: dict) -> str | None:
    """Contract validation. Returns a field-message for a 400, or None."""
    prompt = body.get("prompt")
    if not isinstance(prompt, str) or not prompt:
        return "prompt: required, non-empty string"
    max_tokens = body.get("max_tokens", DEFAULTS["max_tokens"])
    if (not isinstance(max_tokens, int) or isinstance(max_tokens, bool)
            or not 1 <= max_tokens <= MAX_TOKENS_LIMIT):
        return f"max_tokens: int in 1..{MAX_TOKENS_LIMIT}"
    temperature = body.get("temperature", DEFAULTS["temperature"])
    if not isinstance(temperature, (int, float)) or not temperature > 0:
        return "temperature: must be a number > 0"
    top_k = body.get("top_k", DEFAULTS["top_k"])
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        return "top_k: int >= 1"
    top_p = body.get("top_p", DEFAULTS["top_p"])
    if not isinstance(top_p, (int, float)) or not 0 < top_p <= 1:
        return "top_p: number in (0, 1]"
    stream = body.get("stream", DEFAULTS["stream"])
    if not isinstance(stream, bool):
        return "stream: must be a boolean"
    return None


def build_app(engine: Engine | None, model_name: str,
              request_log: Path | None) -> FastAPI:
    """The contract's endpoints. `engine=None` is the 503 (not loaded) state."""
    app = FastAPI()
    vocab = engine.tok.vocab_size if engine is not None else 0
    # specs/002 (research R7): the static explain payloads are built ONCE at
    # load and served pre-serialized — the sub-second goal, not a lazy cache.
    weights_json = (json.dumps(build_weights(engine))
                    if engine is not None else None)
    model_facts_json = (json.dumps(model_facts(engine))
                        if engine is not None else None)

    def log_record(status: str, metrics: dict | None = None):
        if request_log is None:
            return
        rec = {"ts": time.time(), "model": model_name, "status": status}
        if metrics is not None:
            rec.update(metrics)
        with request_log.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    @app.get("/health")
    def health():
        if engine is None:
            return JSONResponse({"status": "loading"}, status_code=503)
        return {"status": "ok", "model": model_name, "vocab": vocab}

    @app.post("/generate")
    async def generate(req: Request):
        if engine is None:
            return JSONResponse({"detail": "model not loaded"}, status_code=503)
        try:
            body = await req.json()
        except Exception:
            return JSONResponse({"detail": "body: must be a JSON object"},
                                status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"detail": "body: must be a JSON object"},
                                status_code=400)
        err = _validate(body)
        if err is not None:
            return JSONResponse({"detail": err}, status_code=400)
        p = dict(prompt=body["prompt"],
                 max_tokens=body.get("max_tokens", DEFAULTS["max_tokens"]),
                 temperature=body.get("temperature", DEFAULTS["temperature"]),
                 top_k=body.get("top_k", DEFAULTS["top_k"]),
                 top_p=body.get("top_p", DEFAULTS["top_p"]),
                 stream=body.get("stream", DEFAULTS["stream"]))

        # specs/002 (research R2): `debug: false` in the body is the same as
        # omitting it (byte-identical old path); only `debug: true` enables
        # the instrument stream.
        debug = body.get("debug", False) is True

        if p["stream"]:
            if debug:
                def debug_stream():
                    st = None
                    seq = 0

                    def emit(ev):
                        nonlocal seq
                        ev["seq"] = seq
                        seq += 1
                        return f"data: {json.dumps(ev)}\n\n"

                    try:
                        ids = engine.tok.encode(p["prompt"])
                        n_prompt = len(ids)
                        texts = [token_text(engine.tok, i) for i in ids]
                        # per-token BPE build history (R6); omitted for
                        # single-byte tokens (empty history) and unavailable
                        hist = engine.tok.encode_with_history(p["prompt"])
                        merges = [h["merges"] or None for h in hist]
                        reprs = engine.input_reprs(ids)
                        tap = TapCollector(engine.mc.n_layers)
                        st = engine.prefill(p["prompt"], p["max_tokens"],
                                            tap=tap)
                        for j in range(n_prompt):
                            yield emit(prefill_event(
                                j, ids, texts, reprs[j], st.cache.nbytes,
                                merges[j]))
                        # the input token each step's forward is fed: token 0
                        # decides on the last prefill position, step i > 0
                        # decodes on generated token i-1
                        embed = reprs[-1]
                        for i in range(p["max_tokens"]):
                            yield emit(step_event(i, tap, embed,
                                                  st.cache.nbytes, n_prompt))
                            tok, text = engine.decide(
                                st, p["temperature"], p["top_k"], p["top_p"])
                            yield emit(nucleus_event(
                                st.logits, p["temperature"], p["top_k"],
                                p["top_p"],
                                lambda t: token_text(engine.tok, t), tok))
                            yield emit({"token": text, "index": i})
                            engine.decode(st, tok, tap=tap)
                            if i < p["max_tokens"] - 1:
                                embed = engine.input_reprs([tok])[0]
                        m = engine.finish(st)
                        yield emit(done_event(m))
                        yield "data: [DONE]\n\n"
                        log_record("ok", m)
                    except Exception as e:
                        if st is not None:
                            engine.abandon(st)
                        log_record("error", {"error": str(e)})
                        yield f"data: {json.dumps({'error': str(e)})}\n\n"
                return StreamingResponse(
                    debug_stream(), media_type="text/event-stream",
                    headers={"Cache-Control": "no-cache",
                             "X-Accel-Buffering": "no"})

            def stream():
                st = None
                try:
                    st = engine.prefill(p["prompt"], p["max_tokens"])
                    for i in range(p["max_tokens"]):
                        _, text = engine.step(st, p["temperature"], p["top_k"],
                                              p["top_p"])
                        ev = json.dumps({"token": text, "index": i})
                        yield f"data: {ev}\n\n"
                    m = engine.finish(st)
                    done = json.dumps({"done": True,
                                       "n_tokens": m["n_tokens"],
                                       "tokens_per_s": m["tok_s"]})
                    yield f"data: {done}\n\n"
                    yield "data: [DONE]\n\n"
                    log_record("ok", m)
                except Exception as e:
                    if st is not None:
                        engine.abandon(st)
                    log_record("error", {"error": str(e)})
                    yield f"data: {json.dumps({'error': str(e)})}\n\n"
            return StreamingResponse(
                stream(), media_type="text/event-stream",
                headers={"Cache-Control": "no-cache",
                         "X-Accel-Buffering": "no"})
        try:
            st = engine.prefill(p["prompt"], p["max_tokens"])
        except ValueError as e:
            return JSONResponse({"detail": str(e)}, status_code=400)
        pieces = []
        for _ in range(p["max_tokens"]):
            _, text = engine.step(st, p["temperature"], p["top_k"], p["top_p"])
            pieces.append(text)
        m = engine.finish(st)
        log_record("ok", m)
        return {"text": "".join(pieces), "n_tokens": m["n_tokens"],
                "tokens_per_s": m["tok_s"]}

    @app.get("/explain/model")
    def explain_model():
        if engine is None:
            return JSONResponse({"detail": "model not loaded"},
                                status_code=503)
        # pre-serialized on purpose: serve the bytes, don't re-encode
        return Response(content=model_facts_json, media_type="application/json")

    @app.get("/explain/weights")
    def explain_weights():
        if engine is None:
            return JSONResponse({"detail": "model not loaded"},
                                status_code=503)
        return Response(content=weights_json, media_type="application/json")

    return app


def load_engine(checkpoint: Path, variant: str, device: str,
                model_name: str | None = None, max_model_len: int = 2048) -> Engine:
    """Load a checkpoint for serving. `variant` selects the architecture:
    'capstone' (llm.model.Model) or 'gpt2' (llm.gpt2.GPT2)."""
    from tokenizer.tokenizer import Tokenizer
    if variant == "capstone":
        from llm.model import CAPSTONE, Model
        model = Model(CAPSTONE)
    elif variant == "gpt2":
        from llm.gpt2 import GPT2
        model = GPT2()
    else:
        raise ValueError(f"unknown variant {variant!r}")
    st = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(st["model"])
    model = model.to(device).eval()
    return Engine(model, model_name or variant, Tokenizer(), device,
                  is_gpt2=(variant == "gpt2"), max_model_len=max_model_len)


def main(argv=None):
    """CLI: python -m serve.server --checkpoint runs/.../final.pt
    --variant capstone [--name X] [--port 8100]"""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--variant", choices=["capstone", "gpt2"], required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--request-log", type=Path,
                    default=Path("runs/serve-requests.jsonl"))
    args = ap.parse_args(argv)
    engine = load_engine(args.checkpoint, args.variant, args.device,
                         args.name, args.max_model_len)
    app = build_app(engine, engine.model_name, args.request_log)
    print(f"server running on host {args.host}, listening on port {args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
