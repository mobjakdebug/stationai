"""pc/probe_gguf.py against a file that looks like a small dense model: the facts and the verdict it prints.

    python tests/probe_gguf_test.py

No network: the GGUF here is written by the test (nothing but a header, which is all the probe reads).
"""

import io
import struct
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pc"))

from gguf import GGUF  # noqa: E402
from probe_gguf import report  # noqa: E402


def s(text):
    b = text.encode()
    return struct.pack("<Q", len(b)) + b


def kv_str(k, v):
    return s(k) + struct.pack("<I", 8) + s(v)


def kv_u32(k, v):
    return s(k) + struct.pack("<II", 4, v)


def kv_f32(k, v):
    return s(k) + struct.pack("<If", 6, v)


def write(path, arch="llama", layers=4, hidden=256, heads=8, kv=2, head_dim=128, qk_norm=False, tied=True):
    """A header of a dense GQA model, with the tensors of two layers (shape only, no data)."""
    meta = [kv_str("general.architecture", arch)]
    for k, v in (("block_count", layers), ("embedding_length", hidden), ("feed_forward_length", hidden * 2),
                 ("attention.head_count", heads), ("attention.head_count_kv", kv),
                 ("attention.key_length", head_dim), ("context_length", 131072)):
        meta.append(kv_u32(f"{arch}.{k}", v))
    meta += [kv_f32(f"{arch}.rope.freq_base", 500000.0), kv_f32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-5)]
    tokens = ["<s>", "</s>", "hello", "world"]
    arr = struct.pack("<I", 8) + struct.pack("<Q", len(tokens)) + b"".join(s(t) for t in tokens)
    meta.append(s("tokenizer.ggml.tokens") + struct.pack("<I", 9) + arr)
    meta.append(s("tokenizer.chat_template") + struct.pack("<I", 8) + s("{{ messages }}"))

    tensors = [("token_embd.weight", (hidden, len(tokens)))]
    for i in range(layers):
        p = f"blk.{i}."
        tensors += [(p + "attn_norm.weight", (hidden,)), (p + "ffn_norm.weight", (hidden,))]
        if qk_norm:
            tensors += [(p + "attn_q_norm.weight", (head_dim,)), (p + "attn_k_norm.weight", (head_dim,))]
        tensors += [(p + "attn_q.weight", (heads * head_dim, hidden)),
                    (p + "attn_k.weight", (kv * head_dim, hidden)),
                    (p + "attn_v.weight", (kv * head_dim, hidden)),
                    (p + "attn_output.weight", (hidden, heads * head_dim)),
                    (p + "ffn_gate.weight", (hidden * 2, hidden)),
                    (p + "ffn_up.weight", (hidden * 2, hidden)),
                    (p + "ffn_down.weight", (hidden, hidden * 2))]
    tensors.append(("output_norm.weight", (hidden,)))
    if not tied:
        tensors.append(("output.weight", (len(tokens), hidden)))

    info = b""
    for name, dims in tensors:      # (rows, cols) here; GGUF stores the fastest-changing dimension first
        ne = tuple(reversed(dims)) if len(dims) == 2 else dims
        info += s(name) + struct.pack("<I", len(ne))
        info += b"".join(struct.pack("<Q", d) for d in ne) + struct.pack("<I", 0) + struct.pack("<Q", 0)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta)) + b"".join(meta) + info
    Path(path).write_bytes(head + b"\0" * ((-len(head)) % 32))
    return len(tensors)


def main():
    d = Path(tempfile.mkdtemp())
    f = d / "llama3-3b.gguf"
    n = write(f)
    g = GGUF.open(f)
    assert len(g.tensors) == n, (len(g.tensors), n)
    buf = io.StringIO()
    with redirect_stdout(buf):
        report("someone/llama3-3b", f.name, f.stat().st_size, g)
    out = buf.getvalue()
    for want in ("architecture: llama", "vocab: 4", "llama.block_count = 4", "head_dim 128",
                 "GQA 8/2 = 4 (fits)", "dense (transformer)", "NO q/k norm",
                 "tied head", "llama.rope.freq_base = 500000"):
        assert want in out, f"{want!r} not in the report:\n{out}"
    print(f"probe_gguf_test: ok ({n} tensors, report {len(out)} bytes)")

    # a hybrid model with qk-norm, an untied head and a 4:1 ratio
    f2 = d / "hybrid.gguf"
    write(f2, arch="qwen35", head_dim=256, qk_norm=True, tied=False)
    buf = io.StringIO()
    with redirect_stdout(buf):
        report("someone/hybrid", f2.name, 0, GGUF.open(f2))
    out = buf.getvalue()
    for want in ("q_norm/k_norm present", "output head separate", "head_dim 256 -> shaders/qwen35.cl family"):
        assert want in out, f"{want!r} not in the report:\n{out}"

    # a model the kernels cannot take says so
    f3 = d / "wide.gguf"
    write(f3, head_dim=64, heads=16, kv=2)
    buf = io.StringIO()
    with redirect_stdout(buf):
        report("someone/wide", f3.name, 0, GGUF.open(f3))
    out = buf.getvalue()
    assert "no kernel set builds for it" in out, out
    assert "heads/kv = 16/2: chat/engine.c wants a whole ratio <= 4" in out, out
    assert "attn_q.weight " in out, out
    print("probe_gguf_test: ok (a model the kernels cannot take is reported as such)")


if __name__ == "__main__":
    main()
