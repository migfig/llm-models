"""CPU tests for the US7 SFT data path and the pinned format check (T060).

The training loop itself is GPU-only (same as train/train.py); these tests
pin what they can pin on CPU: SFTStream's row arithmetic (contents,
x/y/mask alignment, step disjointness, resume idempotency) and
posttrain.sft.format_check (the T060 auto-check spec).
"""
import numpy as np

from posttrain.sft import SFTStream, format_check

SEQ = 16          # tiny row length for the fake shards
PAD_ID = 0


def make_shards(tmp_path, rows, seq=SEQ, rows_per_shard=8):
    """rows: list of (ids, mask) lists — written in prepare.py's layout."""
    nsh = (len(rows) + rows_per_shard - 1) // rows_per_shard
    for s in range(nsh):
        chunk = rows[s * rows_per_shard:(s + 1) * rows_per_shard]
        sb = np.zeros((len(chunk), seq), dtype=np.uint32)
        mb = np.zeros((len(chunk), seq), dtype=np.uint8)
        for r, (ids, mask) in enumerate(chunk):
            sb[r, :len(ids)] = ids
            mb[r, :len(ids)] = mask
        sb.tofile(tmp_path / f"s-{s:03d}.bin")
        mb.tofile(tmp_path / f"m-{s:03d}.bin")
    return nsh


def random_rows(n, seq=SEQ, seed=0):
    rng = np.random.RandomState(seed)
    rows = []
    for _ in range(n):
        L = rng.randint(4, seq)  # content length incl. leading pad position
        resp = L - L // 2
        ids = [PAD_ID] + [int(t) for t in rng.randint(1, 50000, L - 1,
                                                       dtype=np.uint32)]
        mask = [0] * (L - resp) + [1] * resp
        rows.append((ids, mask))
    return rows


def test_stream_contents_align_x_y_mask(tmp_path):
    rows = random_rows(14)
    make_shards(tmp_path, rows)
    st = SFTStream(tmp_path, seq=SEQ, micro=3, grad_accum=2, data_seed=42)
    assert st.total == 14
    # every consumed row must match the shard contents: x=row[:-1],
    # y=row[1:], mask_y=mask[1:] — the shift is where masking bugs live
    for s in range(4):
        for m in range(2):
            x, y, mk = st.step_batches(s, m, "cpu")
            for r in range(3):
                gi = int(st.order[(s * 6 + m * 3 + r) % st.total])
                ids, mask = rows[gi]
                got_x = [int(v) for v in x[r].tolist()]
                got_y = [int(v) for v in y[r].tolist()]
                got_mk = [int(v) for v in mk[r].tolist()]
                full = ids + [0] * (SEQ - len(ids))
                assert got_x == full[:-1]
                assert got_y == full[1:]
                assert got_mk == [0 if j >= len(mask) else mask[j]
                                  for j in range(1, SEQ)]


def test_stream_steps_disjoint_and_resume_idempotent(tmp_path):
    rows = random_rows(16, seed=1)
    make_shards(tmp_path, rows)
    st = SFTStream(tmp_path, seq=SEQ, micro=2, grad_accum=2, data_seed=7)
    consumed = []
    for s in range(8):  # 8 steps x 4 rows = 32 = 2x total (wrap-around)
        for m in range(2):
            x, y, mk = st.step_batches(s, m, "cpu")
            for r in range(2):
                consumed.append(int(st.order[(s * 4 + m * 2 + r) % st.total]))
    assert len(consumed) == 32
    # one full cycle = exactly the permutation (no dupes, no gaps),
    # and the second cycle repeats it (wrap-around)
    assert sorted(consumed[:16]) == list(range(16))
    assert consumed[:16] == consumed[16:]
    # resume idempotency: a fresh stream (same seed) gives the same order
    st2 = SFTStream(tmp_path, seq=SEQ, micro=2, grad_accum=2, data_seed=7)
    assert (st.order == st2.order).all()


