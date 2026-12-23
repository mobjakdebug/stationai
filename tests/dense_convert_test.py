"""pc/dense_convert.py: a small dense GGUF (a looped transformer, as Nanbeige is) -> the app's file and PMDN index.

    python tests/dense_convert_test.py

No network and no real weights: the GGUF is written here, converted in a temporary directory, read back and
compared with the source row by row (the converter's own `check`).
"""

import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pc"))

import dense_convert as dc  # noqa: E402

LAYERS, HIDDEN, HEADS, KV, HEAD_DIM, INTER, VOCAB = 2, 256, 4, 2, 128, 256, 300


def s(text):
    b = text.encode()
    return struct.pack("<Q", len(b)) + b


def kv_str(k, v):
    return s(k) + struct.pack("<I", 8) + s(v)


def kv_u32(k, v):
    return s(k) + struct.pack("<II", 4, v)


def kv_f32(k, v):
    return s(k) + struct.pack("<If", 6, v)


def write(path):
    a = "nanbeige."
    meta = [kv_str("general.architecture", "nanbeige")]
    for k, v in (("block_count", LAYERS), ("embedding_length", HIDDEN), ("feed_forward_length", INTER),
                 ("attention.head_count", HEADS), ("attention.head_count_kv", KV),
                 ("attention.key_length", HEAD_DIM), ("attention.value_length", HEAD_DIM),
                 ("rope.dimension_count", HEAD_DIM), ("context_length", 8192), ("num_loops", 3),
                 ("skip_loop_final_norm", 0), ("vocab_size", VOCAB)):
        meta.append(kv_u32(a + k, v))
    meta += [kv_f32(a + "rope.freq_base", 1.2e8), kv_f32(a + "attention.layer_norm_rms_epsilon", 1e-5)]
    tokens = [f"t{i}" for i in range(VOCAB)]
    arr = struct.pack("<I", 8) + struct.pack("<Q", len(tokens)) + b"".join(s(t) for t in tokens)
    meta.append(s("tokenizer.ggml.tokens") + struct.pack("<I", 9) + arr)
    meta.append(s("tokenizer.ggml.bos_token_id") + struct.pack("<II", 4, 100))
    meta.append(s("tokenizer.ggml.eos_token_id") + struct.pack("<II", 4, 101))

    tensors = [("token_embd.weight", (VOCAB, HIDDEN)), ("output.weight", (VOCAB, HIDDEN)),
               ("output_norm.weight", (HIDDEN,))]
    for i in range(LAYERS):
        p = f"blk.{i}."
        tensors += [(p + "attn_norm.weight", (HIDDEN,)), (p + "ffn_norm.weight", (HIDDEN,)),
                    (p + "attn_q.weight", (HEADS * HEAD_DIM, HIDDEN)),
                    (p + "attn_k.weight", (KV * HEAD_DIM, HIDDEN)),
                    (p + "attn_v.weight", (KV * HEAD_DIM, HIDDEN)),
                    (p + "attn_output.weight", (HIDDEN, HEADS * HEAD_DIM)),
                    (p + "ffn_gate.weight", (INTER, HIDDEN)), (p + "ffn_up.weight", (INTER, HIDDEN)),
                    (p + "ffn_down.weight", (HIDDEN, INTER))]
    rng = np.random.default_rng(7)
    info, data, off = b"", b"", 0
    for name, dims in tensors:
        ne = tuple(reversed(dims)) if len(dims) == 2 else dims
        blob = (rng.standard_normal(dims).astype(np.float32) * 0.05).tobytes()
        data += b"\0" * ((-off) % 32) + blob
        off = len(data)
        info += s(name) + struct.pack("<I", len(ne))
        info += b"".join(struct.pack("<Q", d) for d in ne) + struct.pack("<I", 0) + struct.pack("<Q", off - len(blob))
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta)) + b"".join(meta) + info
    head += b"\0" * ((-len(head)) % 32)
    Path(path).write_bytes(head + data)
    return len(tensors)


def main():
    tmp = Path(tempfile.mkdtemp())
    gguf = tmp / "nanbeige-small.gguf"
    n = write(gguf)
    m = dc.Dense(gguf)
    c = m.conference()
    assert (c["num_hidden_layers"], c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"],
            c["head_dim"], c["n_loops"]) == (LAYERS, HIDDEN, HEADS, KV, HEAD_DIM, 3), c
    assert m.qkv(0).shape == ((HEADS + 2 * KV) * HEAD_DIM, HIDDEN), m.qkv(0).shape

    dc.MODELS = tmp                     # the converter writes here
    idx = tmp / "idx"
    dc.convert(gguf, "test-dense", idx, "q3s")
    bin_path, idx_path = tmp / "test-dense.bin", idx / "model.idx"
    assert bin_path.exists() and idx_path.exists(), (bin_path, idx_path)
    raw = idx_path.read_bytes()
    assert raw[:4] == b"PMDN", raw[:4]
    h = struct.unpack_from("<4s10I2f128sQI", raw, 0)
    assert h[1] == LAYERS and h[2] == HIDDEN and h[3] == INTER, h
    assert h[4] == HEADS and h[5] == KV and h[6] == HEAD_DIM and h[7] == VOCAB, h
    assert h[8] == 8192 and h[9] == 101 and h[10] == 100, h        # max_seq, eos, bos
    assert abs(h[11] - 1e-5) < 1e-9 and abs(h[12] - 1.2e8) < 1.0, h
    assert h[13].rstrip(b"\0") == b"/data/test-dense.bin", h[13]
    assert h[15] == 2 + 6 * LAYERS + 1, h[15]                      # embed, final_norm, 6 a layer, lm_head
    HDR, EXT, REC = struct.calcsize("<4s10I2f128sQI"), struct.calcsize("<8I"), struct.calcsize("<QQIIQI")
    ext = struct.unpack_from("<8I", raw, HDR)
    assert ext[0] == 3 and ext[1] == HEAD_DIM and ext[2] == 0, ext  # loops, rope dims, skip the loop norm
    assert ext[3] == (-VOCAB) % 128, ext                            # the head's padding to a tile
    assert ext[6] == 100 and ext[7] == 1 | 2, ext                  # bos, flags

    recs = [struct.unpack_from("<QQIIQI", raw, HDR + EXT + REC * i) for i in range(h[15])]
    names = ["embed", "final_norm"] + [f"{i}.{k}" for i in range(LAYERS)
                                       for k in ("attn_norm", "mlp_norm", "wqkv", "wo", "wgu", "wdown")] + ["lm_head"]
    by_name = dict(zip(names, recs))
    assert by_name["final_norm"][1] == HIDDEN * 4, "the norms are f32"
    for i in range(LAYERS):
        q = by_name[f"{i}.wqkv"]
        assert q[2] == (HEADS + 2 * KV) * HEAD_DIM and q[3] == HIDDEN and q[5] == dc.FMT["q4s"], q
        gu = by_name[f"{i}.wgu"]
        assert gu[2] == 2 * INTER and gu[5] == dc.FMT["q3s"], gu
    head_rec = by_name["lm_head"]
    assert head_rec[2] == VOCAB + (-VOCAB) % 128, head_rec        # padded rows
    assert by_name["embed"][5] == dc.FMT["q4row"], by_name["embed"]
    assert by_name["embed"][2] == VOCAB, by_name["embed"]
    assert by_name["embed"][0] >= h[14], "the embedding rows come after the GPU part (h[14] = its size)"

    bad = dc.check(gguf, "test-dense")
    assert bad == 0, f"check found {bad} wrong records"
    assert dc.verify(bin_path, idx_path) == 0, "verify: the file and its index disagree"
    print(f"dense_convert_test: ok ({n} source tensors, {h[15]} index records, "
          f"{bin_path.stat().st_size / 2**10:.0f} KiB)")


if __name__ == "__main__":
    main()
