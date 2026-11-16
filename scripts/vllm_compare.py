"""US8 T075 — 20-prompt side-by-side: hand-rolled engine vs vLLM.

Both stacks serve the SAME GPT-2-compatible 124M reference checkpoint
(T074a, runs/<date>-gpt2compat) under the same contract (T070):
max_tokens=128, temperature=1.0, top_k=40, top_p=0.9, exact n_tokens
(our engine never stops on EOS by contract; vLLM is asked for the same
via ignore_eos=true). Inputs are identical token sequences: the prompt is
encoded ONCE with the project tokenizer, sent to our server as text
(re-encoded identically) and to vLLM as raw token ids (its export
tokenizer's text encoding is not id-identical — recorded deviation).

Each stack is run as a real server and measured by the same client:
    ttft_s   = first-token wall time - request send
    latency_s = last-token wall time - request send
    tok_s    = n_tokens / latency_s
p50 over the 20 prompts.

Usage:
    uv run python scripts/vllm_compare.py \
        --run-dir runs/<date>-gpt2compat [--steps 1526]
(both servers are spawned and killed by this script; needs free VRAM)
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MAX_TOKENS = 128
SAMPLING = {"temperature": 1.0, "top_k": 40, "top_p": 0.9}

# 20 fixed prompts, mixed genres — recorded to the run dir for reproducibility
PROMPTS = [
    "The quick brown fox jumps over the lazy dog.",
    "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):",
    "Once upon a time, in a kingdom far away,",
    "To be or not to be, that is the question.",
    "The capital of France is",
    "If you have a lemon and a lime, what can you make?",
    "Explain why the sky is blue in two sentences.",
    "import torch\n\ndef gelu(x):",
    "The train left the station at six in the morning.",
    "A recipe for tomato soup starts with",
    "Given x^2 + 2x + 1 = 0, the solution is",
    "In a quiet village at the edge of the forest,",
    "HTTP/1.1 200 OK\nContent-Type: text/html\n\n",
    "The mitochondria is the powerhouse of",
    "Why do birds migrate in the fall?",
    "class Solution:\n    def two_sum(self, nums, target):",
    "The best way to predict the future is",
    "Once the experiment was complete, the results showed",
    "A journey of a thousand miles begins",
    "SELECT * FROM users WHERE active = 1 ORDER BY",
]


def _tail(path: Path, n: int = 25) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-n:])
    except Exception:  # noqa: BLE001
        return "<no log>"


def wait_health(url: str, timeout_s: float, proc: subprocess.Popen, log: Path) -> None:
    deadline = time.time() + timeout_s
    last = None
    while time.time() < deadline:
        if proc.poll() is not None:
            raise SystemExit(
                f"server process died (exit {proc.returncode}) — tail of {log}:\n"
                f"{_tail(log)}")
        try:
            r = httpx.get(url, timeout=5)
            if r.status_code == 200:
                return
            last = f"{r.status_code} {r.text[:80]}"
        except Exception as e:  # noqa: BLE001
            last = f"{type(e).__name__}"
        time.sleep(3)
    raise SystemExit(f"{url} not healthy in {timeout_s:.0f}s (last: {last}) — "
                    f"tail of {log}:\n{_tail(log)}")


def time_ours(client: httpx.Client, base: str, prompt: str) -> dict:
    t0 = time.perf_counter()
    ttft, n, tok_s = None, 0, 0.0
    with client.stream("POST", f"{base}/generate",
                       json={"prompt": prompt, "max_tokens": MAX_TOKENS,
                             **SAMPLING, "stream": True}) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            d = json.loads(payload)
            if "token" in d:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                n = d["index"] + 1
            elif d.get("done"):
                n = d["n_tokens"]
    latency = time.perf_counter() - t0
    return {"ttft_s": round(ttft, 6), "latency_s": round(latency, 6),
            "n_tokens": n, "tok_s": round(n / latency, 3)}


def time_vllm(client: httpx.Client, base: str, ids: list[int]) -> dict:
    t0 = time.perf_counter()
    ttft, n, n_usage = None, 0, None
    with client.stream("POST", f"{base}/v1/completions",
                       json={"model": "gpt2compat", "prompt": ids,
                             "max_tokens": MAX_TOKENS, **SAMPLING,
                             "stream": True, "ignore_eos": True,
                             "stream_options": {"include_usage": True}}) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            d = json.loads(payload)
            if d.get("usage"):
                n_usage = d["usage"].get("completion_tokens")
            ch = d.get("choices") or [{}]
            txt = ch[0].get("text") or ""
            if txt:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                n += 1
    latency = time.perf_counter() - t0
    n = n_usage or n
    return {"ttft_s": round(ttft, 6), "latency_s": round(latency, 6),
            "n_tokens": n, "tok_s": round(n / latency, 3)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path,
                    default=ROOT / "runs" / f"{date.today():%Y%m%d}-gpt2compat")
    ap.add_argument("--out", type=Path, default=None,
                    help="results dir (default runs/<date>-serve)")
    ap.add_argument("--our-port", type=int, default=8100)
    ap.add_argument("--vllm-port", type=int, default=8101)
    a = ap.parse_args()

    finals = sorted(a.run_dir.glob("checkpoints/final-*.pt"))
    if not finals:
        raise SystemExit(f"no final checkpoint in {a.run_dir}/checkpoints")
    ckpt = finals[-1]
    hf = a.run_dir / "hf"
    if not (hf / "model.safetensors").exists():
        raise SystemExit(f"HF export missing: {hf} (run train/gpt2compat.py)")
    out = a.out or ROOT / "runs" / f"{date.today():%Y%m%d}-serve"
    out.mkdir(parents=True, exist_ok=True)
    (out / "prompts.json").write_text(json.dumps(PROMPTS, indent=2))

    import torch
    free_gib = torch.cuda.mem_get_info()[0] / 2**30
    if free_gib < 6.0:
        raise SystemExit(
            f"only {free_gib:.2f} GiB free (need >= 6) — stop llama-server "
            "(docs/notes/env.md) first")

    from tokenizer.tokenizer import Tokenizer
    tok = Tokenizer()
    ids_by_prompt = [tok.encode(p) for p in PROMPTS]

    venv_vllm = ROOT / ".venv/bin/vllm"
    our_log, vllm_log = out / "srv-ours.log", out / "srv-vllm.log"
    our = subprocess.Popen(
        [sys.executable, "-m", "serve.server",
         "--checkpoint", str(ckpt), "--variant", "gpt2",
         "--name", "gpt2compat", "--port", str(a.our_port),
         "--request-log", str(out / "requests-ours.jsonl")],
        cwd=ROOT, stdout=open(our_log, "wb"), stderr=subprocess.STDOUT)
    vllm = subprocess.Popen(
        [str(venv_vllm), "serve", str(hf),
         "--port", str(a.vllm_port),
         # 1024, not the contract's 2048: GPT-2 learned positions make 1024
         # a HARD limit (vLLM refuses max_model_len > max_position_embeddings;
         # our prompts+128 fit with room to spare)
         "--max-model-len", "1024",
         # 0.75, not the 0.92 default: our server runs concurrently and holds
         # ~1.6 GiB (CUDA context + bf16 weights); vLLM 0.92 wants 14.4 GiB
         # and dies on a 14.05 GiB free startup (measured). KV-cache size is
         # still far beyond 20 serial requests, so per-request speed is
         # unaffected — utilization only sizes the batching pool.
         "--gpu-memory-utilization", "0.75",
         "--served-model-name", "gpt2compat"],
        cwd=ROOT, stdout=open(vllm_log, "wb"), stderr=subprocess.STDOUT)
    try:
        print("waiting for hand-rolled server ...", flush=True)
        wait_health(f"http://127.0.0.1:{a.our_port}/health", 300, our, our_log)
        print("waiting for vLLM (first start compiles; can take minutes) ...",
              flush=True)
        wait_health(f"http://127.0.0.1:{a.vllm_port}/health", 900, vllm, vllm_log)

        client = httpx.Client(timeout=300)
        rows = []
        for i, p in enumerate(PROMPTS):
            ours = time_ours(client, f"http://127.0.0.1:{a.our_port}", p)
            v = time_vllm(client, f"http://127.0.0.1:{a.vllm_port}",
                          ids_by_prompt[i])
            rows.append({"prompt": p, "prompt_tokens": len(ids_by_prompt[i]),
                         "ours": ours, "vllm": v})
            print(f"{i + 1:2d}/20  ours {ours['tok_s']:7.2f} tok/s "
                  f"(ttft {ours['ttft_s'] * 1000:6.1f} ms) | "
                  f"vllm {v['tok_s']:7.2f} tok/s (ttft {v['ttft_s'] * 1000:6.1f} ms)",
                  flush=True)
    finally:
        for proc in (vllm, our):
            proc.terminate()
        for proc in (vllm, our):
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()

    def agg(side: str) -> dict:
        tt = [r[side]["ttft_s"] for r in rows]
        ts = [r[side]["tok_s"] for r in rows]
        lat = [r[side]["latency_s"] for r in rows]
        return {"p50_ttft_s": round(statistics.median(tt), 6),
                "mean_ttft_s": round(statistics.mean(tt), 6),
                "p50_tok_s": round(statistics.median(ts), 3),
                "mean_tok_s": round(statistics.mean(ts), 3),
                "mean_latency_s": round(statistics.mean(lat), 6)}

    result = {"max_tokens": MAX_TOKENS, "sampling": SAMPLING,
              "n_prompts": len(rows), "our_stack": "hand-rolled engine",
              "vllm_stack": "vllm serve (OpenAI completions)",
              "checkpoint": str(ckpt), "aggregates": {"ours": agg("ours"),
                                                      "vllm": agg("vllm")},
              "rows": rows}
    (out / "vllm-compare.json").write_text(json.dumps(result, indent=2))

    o, v = agg("ours"), agg("vllm")
    table = f"""# T075 — vLLM comparison (GPT-2-compatible 124M reference)

Both stacks: max_tokens={MAX_TOKENS}, temperature={SAMPLING['temperature']},
top_k={SAMPLING['top_k']}, top_p={SAMPLING['top_p']}, exact n_tokens (no EOS
stop). Identical token inputs (project tokenizer; vLLM fed raw ids).
p50 over {len(rows)} prompts, single-request-at-a-time.

| metric | hand-rolled engine | vLLM 0.32 |
|---|---|---|
| p50 TTFT (s) | {o['p50_ttft_s']:.4f} | {v['p50_ttft_s']:.4f} |
| mean TTFT (s) | {o['mean_ttft_s']:.4f} | {v['mean_ttft_s']:.4f} |
| p50 tok/s | {o['p50_tok_s']:.2f} | {v['p50_tok_s']:.2f} |
| mean tok/s | {o['mean_tok_s']:.2f} | {v['mean_tok_s']:.2f} |
| mean latency (s) | {o['mean_latency_s']:.3f} | {v['mean_latency_s']:.3f} |

vLLM / ours tok/s ratio (p50): {v['p50_tok_s'] / o['p50_tok_s']:.2f}x
"""
    (out / "table.md").write_text(table)
    print(table)
    print(f"results: {out}/vllm-compare.json", flush=True)


if __name__ == "__main__":
    main()
