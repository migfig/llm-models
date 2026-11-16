"""Instrumentation for "The Instrument" (specs/002-llm-visual-explainer).

Every value here is a REAL model value (FR-013): the TapCollector reads the
attention rows and residual norms where they are computed in the model
forwards (llm/attention.py, llm/block.py — the optional `tap` argument,
research R1); the encoders below only reduce them per
contracts/explain-stream.md (block-average pooling <= 64, uint8 + base64).
Nothing is invented: when a value cannot be supplied (e.g. merge history
unavailable, R6) the field is omitted, never faked.
"""
from __future__ import annotations

import base64

import torch

from infer.sampling import GREEDY_EPS, probabilities
from tokenizer.bpe import SPECIALS

POOLED_LIMIT = 64      # stream vectors (attention rows, embeds)
GRID_LIMIT = 96        # static weight-blueprint grids


# --- vector encoding (research R4, contracts/explain-stream.md) ------------

def pool_le(vals, limit: int = POOLED_LIMIT):
    """Block-average pool to <= `limit` contiguous bins; rows <= limit pass
    through unchanged (the declared "no data dropped" per-value reduction)."""
    n = len(vals)
    if n <= limit:
        return [float(v) for v in vals]
    out = []
    for b in range(limit):
        a, c = int(b * n / limit), max(int(b * n / limit) + 1,
                                      int((b + 1) * n / limit))
        out.append(sum(vals[a:c]) / (c - a))
    return out


def enc_prob_row(vals) -> dict:
    """Attention row (a probability row, 0..1): fixed scale u = round(p*255).
    Wire: {len, data} — the stream contract's `attn` field."""
    pooled = pool_le(vals)
    data = bytes(min(255, max(0, round(p * 255))) for p in pooled)
    return {"len": len(pooled),
            "data": base64.b64encode(data).decode()}


def enc_embed(vals) -> dict:
    """Embedding row: per-vector min-max u = round((v-mn)/(mx-mn)*255),
    mn/mx carried (6-decimal-rounded for wire size; the decoder display
    reconstructs within 5e-7). Flat rule: mx == mn -> zero vector with
    mn = mx = that value."""
    pooled = pool_le(vals)
    mn, mx = min(pooled), max(pooled)
    if mx == mn:
        data = bytes(len(pooled))
    else:
        span = mx - mn
        data = bytes(min(255, max(0, round((v - mn) / span * 255)))
                    for v in pooled)
    return {"len": len(pooled), "mn": round(mn, 6), "mx": round(mx, 6),
            "data": base64.b64encode(data).decode()}


# --- tap collection (research R1) ------------------------------------------

class TapCollector:
    """Per-layer taps of ONE debug forward (specs/002 R1).

    Hook sites, each guarded by `if tap is not None:` in the model forwards:
      - Attention.forward:  the last-head attention row z[0, -1, -1] right
        after the softmax (over every past token for decode steps, over the
        prompt for the prefill);
      - Block.forward:      the residual-stream L2 norm ||h||2 after the
        block's second residual add.
    Stored already in wire form (pooled <= 64, uint8+b64) so building the
    step event is a plain read."""

    def __init__(self, n_layers: int):
        self._attn: list[dict | None] = [None] * n_layers
        self._res: list[float] = [0.0] * n_layers

    def attn(self, layer: int, row: torch.Tensor) -> None:
        self._attn[layer] = enc_prob_row(row.float().cpu().tolist())

    def res(self, layer: int, h: torch.Tensor) -> None:
        self._res[layer] = round(float(h[0].norm().item()), 3)

    def layers(self) -> list[dict]:
        """The step event's `layers` field: all layers, in order."""
        return [{"i": i, "attn": self._attn[i], "res": self._res[i]}
                for i in range(len(self._res))]


# --- token texts -----------------------------------------------------------

def token_text(tok, i: int) -> str:
    """Display text of token id i: special tokens as their literal strings,
    everything else decoded. A lone continuation-byte token is not valid
    utf-8 on its own (the sequence only closes on the next token) — show
    it as surrogates rather than crash the stream."""
    s = SPECIALS.get(i)
    if s is not None:
        return s
    try:
        return tok.decode([i], skip_specials=True)
    except UnicodeDecodeError:
        # invalid lone continuation bytes: valid utf-8 placeholder (the
        # stream must stay JSON-encodable)
        return tok.id2bytes[i].decode("utf-8", "replace")


# --- nucleus (research R3, contracts/explain-stream.md) --------------------

def nucleus_event(logits: torch.Tensor, temperature: float, top_k: int,
                  top_p: float, decode, chosen: int) -> dict:
    """The sampling decision for one step, from the PRE-TEMPERATURE logits.

    `top`: 24 candidates ranked by pre-temperature logit (tie -> lower id
    first), each [id, text, prob] where prob is the post-filter renormalized
    probability (0.0 if the cut excluded it), 6 decimals. `cut`: exactly as
    applied by infer.sampling.probabilities (T -> k -> p, the same math, so
    the instrument cannot drift from the sampler). `chosen`: the sampled id
    — equals the following `token` event's id (SC-003)."""
    x = logits.reshape(1, -1).float()
    V = x.shape[1]
    p = probabilities(x, temperature=temperature, top_k=top_k,
                      top_p=top_p)[0]
    k = min(top_k, V)
    c = None
    if temperature >= GREEDY_EPS and top_p < 1.0:
        # re-derive the top-p crossing cumulative c* with the same
        # T -> k -> p steps as probabilities() (which returns it nowhere)
        y = x[0] / temperature
        if top_k < V:
            cut = torch.topk(y, top_k).values[-1]
            y = torch.where(y >= cut, y, torch.full_like(y, float("-inf")))
        s, _ = y.sort(descending=True)
        cum = s.softmax(dim=0).cumsum(dim=0)  # monotone, ends ~1
        c = round(float(cum[cum >= top_p][0].item()), 6)
    order = torch.argsort(x[0], descending=True, stable=True)[:24]
    top = [[int(i), decode(i), round(float(p[i].item()), 6)]
           for i in order.tolist()]
    return {"top": top,
            "cut": {"k": k, "p": c},
            "chosen": int(chosen),
            "params": {"T": temperature, "k": top_k, "p": top_p}}


# --- stream event builders (research R2, contracts/explain-stream.md) ------

def prefill_event(index: int, ids: list[int], texts: list[str],
                  embed: torch.Tensor, kv_bytes: int,
                  merges: list[list[int]] | None) -> dict:
    """One per prompt token. `tokens`/`token_ids` ride on index 0 only
    (R2 size rule); `merges` (R6) is omitted for single-byte tokens and
    whenever unavailable — the declared no-data state."""
    ev: dict = {"type": "prefill", "index": index,
                "embed": enc_embed(embed.tolist()),
                "kv": {"bytes": kv_bytes, "n": index + 1}}
    if index == 0:
        ev["tokens"] = texts
        ev["token_ids"] = ids
    if merges is not None:
        ev["merges"] = merges
    return ev


def step_event(step: int, collector: TapCollector, embed: torch.Tensor,
               kv_bytes: int, n_prompt: int) -> dict:
    """All n_layers taps of the forward that produced the logits being
    decided (prefill for step 0, decode fed with token i-1 for i > 0), in
    ONE event. `embed` = the current input token's real representation."""
    return {"type": "step", "step": step,
            "layers": collector.layers(),
            "embed": enc_embed(embed.tolist()),
            "kv": {"bytes": kv_bytes, "n": n_prompt + step}}


def done_event(metrics: dict) -> dict:
    """Pre-existing done fields, unchanged (key order included); the caller
    appends `seq` (debug only)."""
    return {"done": True,
            "n_tokens": metrics["n_tokens"],
            "tokens_per_s": metrics["tok_s"]}


# --- static endpoints (research R7, contracts/explain-endpoints.md) --------

def model_facts(engine) -> dict:
    """GET /explain/model — the served model's real configuration.
    n_params is counted from the actual parameter tensors, not a formula
    (GPT-2's biases and LayerNorm beta would make the capstone formula lie)."""
    mc = engine.mc
    return {"name": engine.model_name,
            "variant": "gpt2" if engine.is_gpt2 else "capstone",
            "n_layers": mc.n_layers,
            "dim": mc.dim,
            "n_heads": mc.n_heads,
            "n_kv_heads": mc.n_kv_heads,
            "d_head": mc.dim // mc.n_heads,
            "mlp_dim": mc.mlp_width,
            "vocab_size": mc.vocab,
            "tie_weights": bool(mc.tie_weights),
            "n_params": int(sum(p.numel()
                                for p in engine.model.parameters()))}


def _quant_grid(g: torch.Tensor) -> dict:
    """min-max uint8 + base64 of a 2-D (h, w) grid, row-major (R4/R7)."""
    mn, mx = float(g.min().item()), float(g.max().item())
    q = (torch.zeros_like(g, dtype=torch.uint8) if mn == mx
         else ((g - mn) / (mx - mn) * 255).round().clamp(0, 255)
               .to(torch.uint8))
    return {"w": int(g.shape[1]), "h": int(g.shape[0]),
            "mn": round(mn, 6), "mx": round(mx, 6),
            "data": base64.b64encode(q.flatten().numpy().tobytes()).decode()}


def _area(t2: torch.Tensor, oh: int, ow: int) -> torch.Tensor:
    """Block-average downsample (h, w) -> (oh, ow): area interpolation is a
    box average over contiguous blocks (the contract's pooling)."""
    x = t2[None, None]
    return torch.nn.functional.interpolate(
        x, size=(oh, ow), mode="area")[0, 0]


def _matrix_view(name: str, w: torch.Tensor) -> dict:
    """One matrix entry: real name + shape, grid downsampled <= 96x96
    keeping aspect (1-D vectors: <= 96 x 1 strips)."""
    t = w.detach().float().cpu()
    if t.dim() == 1:
        shape = int(t.shape[0])
        oh, ow = 1, min(GRID_LIMIT, t.shape[0])
        g = _area(t[None], oh, ow) if t.shape[0] > GRID_LIMIT else t
    else:
        shape = [int(t.shape[0]), int(t.shape[1])]
        r, c = t.shape
        if r <= GRID_LIMIT and c <= GRID_LIMIT:
            g = t
        else:
            scale = min(GRID_LIMIT / r, GRID_LIMIT / c)
            g = _area(t, max(1, round(r * scale)), max(1, round(c * scale)))
    return {"name": name, "shape": shape, "grid": _quant_grid(g)}


def _layer_entries(engine):
    """Per-variant matrix inventory (the mockup's MATS, FR-014)."""
    m = engine.model
    if engine.is_gpt2:
        blocks = list(m.h)

        def entries(blk):
            return [("attn.c_attn", blk.attn.c_attn.weight),
                    ("attn.c_proj", blk.attn.c_proj.weight),
                    ("mlp.c_fc", blk.mlp.c_fc.weight),
                    ("mlp.c_proj", blk.mlp.c_proj.weight),
                    ("ln_1.\u03b3", blk.ln_1.weight),
                    ("ln_1.\u03b2", blk.ln_1.bias),
                    ("ln_2.\u03b3", blk.ln_2.weight),
                    ("ln_2.\u03b2", blk.ln_2.bias)]
        emb_name, emb = "wte", m.wte.weight
    else:
        blocks = list(m.blocks)

        def entries(blk):
            return [("attn.q", blk.attn.q.weight),
                    ("attn.k", blk.attn.k.weight),
                    ("attn.v", blk.attn.v.weight),
                    ("attn.o", blk.attn.o.weight),
                    ("mlp.w1", blk.mlp.w1.weight),
                    ("mlp.w2", blk.mlp.w2.weight),
                    ("mlp.w3", blk.mlp.w3.weight),
                    ("a_norm.\u03b3", blk.a_norm.weight),
                    ("f_norm.\u03b3", blk.f_norm.weight)]
        emb_name, emb = "transform", m.transform.weight
    return blocks, entries, emb_name, emb


def build_weights(engine) -> dict:
    """GET /explain/weights payload (research R7). Computed ONCE at model
    load and served as pre-serialized JSON (the < 1 s goal, SC-006)."""
    blocks, entries, emb_name, emb = _layer_entries(engine)
    layers = [{"i": i,
               "matrices": [_matrix_view(n, w) for n, w in entries(blk)]}
              for i, blk in enumerate(blocks)]
    e = emb.detach().float().cpu()
    # the embedding is a token table, not a feature map: both axes pooled to
    # <= 96 independently (the contract's 50257x768 -> 96x96 example), so
    # the drawer renders it as a square heatmap
    oh, ow = min(GRID_LIMIT, int(e.shape[0])), min(GRID_LIMIT, int(e.shape[1]))
    g = _area(e, oh, ow) if (oh, ow) != (int(e.shape[0]), int(e.shape[1])) else e
    embedding = {"name": emb_name, "shape": [int(e.shape[0]), int(e.shape[1])],
                 "grid": _quant_grid(g)}
    return {"tie_weights": bool(engine.mc.tie_weights),
            "embedding": embedding,
            "layers": layers}
