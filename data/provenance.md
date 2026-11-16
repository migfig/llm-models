# Data Provenance

Every data source used by this project, with origin and license (spec FR-010).
Files are pinned by SHA-256.

| source | origin | subset | license | files | bytes | sha256 (first file) |
|---|---|---|---|---|---|---|
| RedPajama-1T CC | data.together.xyz (togethercomputer/RedPajama-Data-1T) | common_crawl, 14 files round-robin over 5 crawl dumps | Common Crawl WARC data, CC BY-NC 4.0 (Common Crawl data license); processed by RedPajama (togethercomputer/RedPajama-Data-1T v1.0.0, code Apache-2.0). Non-commercial use only. | 14 | 29.61 GB | c3aeb3c1b884eab80eb1ae477e409cb308a26c45e5192376f6d4cb9edca8e759 |
| FineWeb-Edu 100M | HuggingFaceFW/fineweb-edu | sample/100BT, 313M tokens | ODC-By 1.0 (per HuggingFaceFW/fineweb-edu dataset card) | 2 | 0.88 GB | 9c74754bd8b524c04a6d2a57f1654340f8deb1414846db3456b83fe0e321f591 |
| HellaSwag | HF `Rowan/hellaswag` (author's own mirror; official JSON is legally 451-blocked) | train 39,905 + val 10,042 rows (val is the scored split; test labels stripped in this mirror) | MIT (per dataset card; original rowanz/hellaswag) | 3 | 36 MB | val 899813071e1e95efafec90f856e1987d2150fa4d020fc005df6962c259f660cd |
| GPT-2 124M (anchor only, inference) | HF `gpt2` | weights + BPE tokenizer, vocab 50,257 | hub tag `mit`; model card openai/gpt-2 | 6 | 525 MB | pytorch_model.bin 7c5d3f4b8b76583b422fcb9189ad6c89d5d97a094541ce8932dce3ecabde1421 |
| UltraChat 200K (US7 SFT data) | HF `HuggingFaceH4/ultrachat_200k` | split `train_sft` only (207,865 conversations; `test_sft`/`train_gen`/`test_gen` unused) | MIT (per HF dataset card) | 1 | 721.3 MB | train_sft.parquet 2de92bb5bce0d86de9e9f25e1e802d8f84cbd62f8cc8c594b2eb6b078d3a73a0 |

## Derived artifacts

Everything derived from the raw data above (and from prior-run artifacts).
Every data path referenced by a committed config under `runs/` must appear
here with a source and a license — audited by `tests/test_provenance.py`
(US9 T078). `license` inherits the raw source's license unless noted.

| path | source | license | via |
|---|---|---|---|
| tokenizer | derived | MIT (this repo) | byte-BPE trained on a 1.9 GB FineWeb-Edu sample (`tokenizer/train.py`, vocab 50257) |
| data/train_tokens | derived from RedPajama-1T CC | CC BY-NC 4.0 (inherited) | tokenizer applied to the 30 GB cleaned shards (`scripts/tokenize_data.py`); ~37 GB, 32 shards |
| data/eval_tokens/eval.bin | derived from RedPajama-1T CC | CC BY-NC 4.0 (inherited) | 10M-token frozen eval split cut from `data/train/` before tokenizing (`eval/ppl.py` build step); sha256 `254185f9…` pinned in `eval/eval.py` |
| posttrain/data/ultrachat-200k | raw UltraChat 200K above | MIT (inherited) | converted from the pinned `train_sft.parquet` (US7 prep, 2026-11-08) |
| posttrain/data/sft_shards | derived from UltraChat 200K | MIT (inherited) | SFT chat shards with role-masked targets (US7 T058, `posttrain/sft.py`) |
| data/bench/hellaswag | raw HellaSwag above | MIT (inherited) | val/test converted to parquet for `eval/hellaswag.py` (US6) |
| data/bench/gpt2-hf | raw GPT-2 124M above | MIT (inherited) | HF `pytorch_model.bin` + BPE tokenizer; sha256 `7c5d3f4b…` pinned in `eval/eval.py`; external anchor for US6/US8 |

## Notes

- RedPajama CC files are zstd-compressed JSONL; records carry `text`, `pred_label`, `pred_label_prob`, `wiki_prob` (no per-doc URL in v1.0.0 CC files — split source units are defined per-file, see `data/split.py`).
- RedPajama SHA-256 cross-checked against the official `common_crawl_SHA256SUMS.txt` at `data.together.xyz` (see `python data/download.py --verify` output in report).
- FineWeb-Edu slice is used ONLY as a published-rate sanity check (research R3), never for training.
- HellaSwag: the official `rowanz/hellaswag` JSON is legally 451-blocked on GitHub; the HF `Rowan/hellaswag` parquet mirror (author's own repo) is used instead. Its `test` split has empty labels, so the scored split is `val` (10,042 rows) — the same split the reference repro (docs/notes/phase-6.md) used. `train` (39,905) is used only for the T055 harness self-test.
- GPT-2 124M is inference-only (T056 external anchor + report comparison); never trained on or served from. All bench files are pinned by SHA-256 in `docs/notes/phase-6.md` and stay out of git (`.gitignore`: `data/bench/`).
- UltraChat 200K is SFT-only (US7, T062/T063). Downloaded parquet stays local (`*.bin`/parquet under `posttrain/data/`); the cleaned shards (`posttrain/data/sft_shards/`) are rebuilt by `posttrain/prepare.py` from the pinned parquet (manifest + sha256 in `posttrain/data/ultrachat-200k/manifest.json` and `posttrain/data/sft_shards/manifest.json`). Day-0 budget and clean-pass stats: `docs/notes/phase-7.md`.
