"""A dense model for the PS4: GGUF -> the app's dense weight file + its index (PMDN).

The 9B (pc/ornith_convert.py) is Qwen3.5's hybrid: three Gated DeltaNet layers for every full-attention one, and
its own kernels. This converter is for the other kind -- a plain transformer with GQA, RoPE and SwiGLU, no q/k norm
-- which is what Nanbeige4.3-3B is (and most 2024-26 small models are):

  Nanbeige4.3-3B   22 layers x 2 loops, 3072 hidden, 48 heads / 8 kv of 128, ffn 10752, 166144 tokens,
                   RoPE over the whole head (theta 1.2e8), untied head. "Looped transformer": the same 22 blocks
                   run twice, each pass having its own KV cache, and (llama.cpp's src/models/nanbeige.cpp) the
                   output_norm is applied to the residual stream between the passes.

It writes, in one file:

  <name>.bin     [GPU part: final_norm, per layer (attn_norm, mlp_norm, wqkv, wo, wgu, wdown), lm_head]
                 [embedding rows, q4row: one record per token, the CPU reads them][nothing else]
  model.idx      PMDN: the PMDL header + "<8I" (n_loops, rope_dim, skip_loop_final_norm, head rows padded, 0, 0,
                 bos, flags); then per tensor "<QQIIQI" in the order: embed, final_norm, then per layer
                 attn_norm, mlp_norm, wqkv, wo, wgu, wdown; then lm_head.

Formats (shaders/spec.h): every matrix q4s, gate|up q3s (3.5 bits: the biggest matrices), norms f32 (as 1 + w,
which is what the kernels add), the embedding q4row, the head q4s with its rows padded to a multiple of 128.

  python dense_convert.py inspect [--gguf PATH|URL]
  python dense_convert.py convert [--gguf PATH|URL] [--name nanbeige-4.3-3b-dense] [--gate-up q4s|q3s]
  python dense_convert.py check   [--gguf ...]      compares rows of the written file with the source

The GGUF is read over HTTP by row ranges when it is a URL (pc/gguf.py), so a 7.8 GiB BF16 file needs no disk.
"""

import argparse
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from gguf import GGUF  # noqa: E402
from ornith_convert import pad128, q4_of, to_q3s, to_q4s  # noqa: E402
from q3 import quantize_q3  # noqa: E402
from q4 import quantize_q4  # noqa: E402

FMT = {"q4": 2, "q8": 1, "q4i": 3, "q4row": 4, "q3i": 5, "q4s": 6, "ids": 7, "q3s": 8}
DEFAULT_GGUF = "https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF/resolve/main/Nanbeige4.3-3B-BF16.gguf"
DEFAULT_NAME = "nanbeige-4.3-3b-dense"
IDX_OUT = ROOT / "chat" / "assets_3b"
MODELS = ROOT / "models"

# llama.cpp's names for a dense model, then Hugging Face's (for a future GGUF that keeps them)
ROLES = {
    "attn_norm": ["attn_norm.weight", "input_layernorm.weight"],
    "mlp_norm": ["ffn_norm.weight", "post_attention_layernorm.weight"],
    "q": ["attn_q.weight", "self_attn.q_proj.weight"],
    "k": ["attn_k.weight", "self_attn.k_proj.weight"],
    "v": ["attn_v.weight", "self_attn.v_proj.weight"],
    "qkv": ["attn_qkv.weight", "self_attn.qkv_proj.weight"],
    "o": ["attn_output.weight", "self_attn.o_proj.weight"],
    "gate": ["ffn_gate.weight", "mlp.gate_proj.weight"],
    "up": ["ffn_up.weight", "mlp.up_proj.weight"],
    "down": ["ffn_down.weight", "mlp.down_proj.weight"],
}
TOP = {"embed": ["token_embd.weight", "model.embed_tokens.weight"],
       "final_norm": ["output_norm.weight", "model.norm.weight"],
       "lm_head": ["output.weight", "lm_head.weight"]}
# the architecture's metadata keys: the file says which prefix it uses
ARCHS = ("nanbeige", "llama", "qwen3", "mistral", "starcoder2", "gemma3")


class Dense:
    """The GGUF read as a dense model: the shape, the loops, and the tensor behind every role."""

    def __init__(self, src):
        self.src = str(src)
        self.g = GGUF.open(self.src)
        m = self.g.meta
        self.arch = m.get("general.architecture") or ""
        if self.arch not in ARCHS:
            raise SystemExit(f"{self.src}: architecture {self.arch!r} is not one this converter knows "
                             f"({', '.join(ARCHS)})")
        a = self.arch + "."

        def mi(key, default=0):
            return int(m.get(a + key, default) or default)

        self.vocab = len(m.get("tokenizer.ggml.tokens") or [])
        self.layers = mi("block_count")
        self.hidden = mi("embedding_length")
        self.inter = mi("feed_forward_length")
        self.heads = mi("attention.head_count")
        self.kv = mi("attention.head_count_kv") or self.heads
        self.head_dim = mi("attention.key_length") or (self.hidden // max(1, self.heads))
        self.eps = float(m.get(a + "attention.layer_norm_rms_epsilon", 1e-5))
        self.theta = float(m.get(a + "rope.freq_base", 10000.0))
        self.rope_dim = mi("rope.dimension_count") or self.head_dim
        self.ctx = mi("context_length")
        self.loops = mi("num_loops") or 1
        self.skip_loop_norm = bool(mi("skip_loop_final_norm"))
        self.bos = int(m.get("tokenizer.ggml.bos_token_id") or 0)
        self.eos = int(m.get("tokenizer.ggml.eos_token_id") or 0)
        for k, v in (("block_count", self.layers), ("embedding_length", self.hidden),
                     ("attention.head_count", self.heads), ("attention.head_count_kv", self.kv),
                     ("attention.key_length", self.head_dim)):
            if not v:
                raise SystemExit(f"{self.src}: no {a}{k} in the metadata ({len(m)} keys)")
        self.roles = self._classify()

    def _classify(self):
        T = self.g.tensors
        roles = {}
        for key, cands in TOP.items():
            roles[key] = next((c for c in cands if c in T), None)
        if roles["embed"] is None or roles["final_norm"] is None:
            raise SystemExit(f"{self.src}: no embedding or final norm (has {sorted(T)[:6]})")
        if roles["lm_head"] is None:
            roles["lm_head"] = roles["embed"]          # tied: the same matrix is the head
        self.tied = roles["lm_head"] == roles["embed"]
        per = []
        for i in range(self.layers):
            pre = f"blk.{i}."
            sub = {n[len(pre):]: n for n in T if n.startswith(pre)}
            r = {k: next((sub[c] for c in cands if c in sub), None) for k, cands in ROLES.items()}
            missing = [k for k in ("attn_norm", "mlp_norm", "o", "gate", "up", "down") if not r[k]]
            if not (r["qkv"] or (r["q"] and r["k"] and r["v"])):
                missing.append("q/k/v (or qkv)")
            if missing:
                raise SystemExit(f"{self.src}: layer {i} has no {' '.join(missing)}; it has:\n    "
                                 + "\n    ".join(sorted(sub)))
            per.append(r)
        self.per = per
        return roles

    def shape(self, name):
        return self.g.tensors[name].shape

    def mat(self, name):
        t = self.g.tensors[name]
        return self.g.tensor(name) if len(t.shape) != 2 else self.g.rows(name, 0, t.shape[0])

    def qkv(self, i):
        """q | k | v, rows: what the app's wqkv holds (a dense model has no output gate)."""
        r, nh, hd, nkv = self.per[i], self.heads, self.head_dim, self.kv
        want = (nh + 2 * nkv) * hd
        if r["qkv"]:
            w = self.mat(r["qkv"])
            if w.shape[0] == want:
                return w
            if w.shape[0] == 2 * nh * hd + 2 * nkv * hd:      # query | gate | k | v: drop the gate
                return np.concatenate([w[:nh * hd], w[2 * nh * hd:]])
            raise SystemExit(f"layer {i}: {r['qkv']} has {w.shape[0]} rows, not {want} for "
                             f"{nh} heads of {hd} and {nkv} kv heads")
        return np.concatenate([self.mat(r["q"]), self.mat(r["k"]), self.mat(r["v"])])

    def special(self, names):
        """The ids of tokens by their text (`<|im_start|>` and the like; 0 when the model has none)."""
        toks = self.g.meta.get("tokenizer.ggml.tokens") or []
        out = {}
        for name in names:
            out[name] = next((i for i, t in enumerate(toks) if t == name), 0)
        return out

    def conference(self):
        return {"num_hidden_layers": self.layers, "hidden_size": self.hidden, "intermediate_size": self.inter,
                "num_attention_heads": self.heads, "num_key_value_heads": self.kv, "head_dim": self.head_dim,
                "vocab_size": self.vocab, "rms_norm_eps": self.eps, "rope_theta": self.theta,
                "rope_dim": self.rope_dim, "n_loops": self.loops, "skip_loop_final_norm": self.skip_loop_norm,
                "context_length": self.ctx, "bos": self.bos, "eos": self.eos, "tied_head": self.tied,
                **{"im_start": self.special(["<|im_start|>"])["<|im_start|>"],
                   "im_end": self.special(["<|im_end|>"])["<|im_end|>"]}}


def report(m):
    c = m.conference()
    print(f"== {m.src.rsplit('/', 1)[-1]} ==")
    print(f"architecture {m.arch}: {c['num_hidden_layers']} layers x {c['n_loops']} loop(s) "
          f"= {c['num_hidden_layers'] * c['n_loops']} passes, hidden {c['hidden_size']}, "
          f"{c['num_attention_heads']}/{c['num_key_value_heads']} heads of {c['head_dim']}, "
          f"ffn {c['intermediate_size']}, vocab {c['vocab_size']}")
    print(f"chat template: <|im_start|> {c['im_start']}, <|im_end|> {c['im_end']}")
    print(f"rope {m.rope_dim} of {m.head_dim} dims, theta {c['rope_theta']:g}; "
          f"context {c['context_length']}; head {'tied to the embedding' if c['tied_head'] else 'its own matrix'}")
    q = (c["num_attention_heads"] + 2 * c["num_key_value_heads"]) * c["head_dim"]
    print(f"per pass: wqkv {q} rows, wo {c['hidden_size']} rows of {q}, wgu {2 * c['intermediate_size']} rows, "
          f"wdown {c['hidden_size']} rows of {c['intermediate_size']}")
    gib = sum(m.shape(n)[0] * (m.shape(n)[1] if len(m.shape(n)) > 1 else 1) for n in m.g.tensors) / 1e9
    print(f"{gib:.2f} G parameters in the file")
    print("what the dense kernels need: no q/k norm, no output gate, heads % kv a whole number")


def convert(src, name, idx_out, gate_up="q3s"):
    t0 = time.time()
    m = Dense(src)
    c = m.conference()
    report(m)
    outdir = MODELS
    outdir.mkdir(parents=True, exist_ok=True)
    out = open(outdir / f"{name}.bin", "wb")
    tensors = {}
    step = 4096

    def put(key, wb, sb=b"", **meta):
        off = out.tell()
        out.write(wb)
        out.write(sb)
        tensors[key] = dict(offset=off, size=len(wb) + len(sb), **meta)
        out.write(b"\0" * ((-out.tell()) % 256))

    def f32(key, w):
        put(key, np.ascontiguousarray(w, np.float32).tobytes(), fmt="f32")
        return tensors[key]

    def put_q4s(key, w, **meta):
        q, d = pad128(*q4_of(w))
        wb, sb = to_q4s(q, d)
        put(key, wb, sb, rows=q.shape[0], cols=w.shape[1], scales=len(wb), fmt="q4s", **meta)

    def put_q3s(key, w, **meta):
        q, d = pad128(*quantize_q3(np.ascontiguousarray(w, np.float32)))
        wb, sb = to_q3s(q, d)
        put(key, wb, sb, rows=q.shape[0], cols=w.shape[1], scales=len(wb), fmt="q3s", **meta)

    # the norms are stored as 1 + w, which is what the kernels add (a GGUF already holds them so)
    f32("final_norm", m.mat(m.roles["final_norm"]).reshape(-1))
    tensors["final_norm"].update(rows=c["hidden_size"], cols=1)
    for i in range(m.layers):
        r = m.per[i]
        f32(f"{i}.attn_norm", m.mat(r["attn_norm"]).reshape(-1))
        f32(f"{i}.mlp_norm", m.mat(r["mlp_norm"]).reshape(-1))
        put_q4s(f"{i}.wqkv", m.qkv(i))
        put_q4s(f"{i}.wo", m.mat(r["o"]))
        gu = np.concatenate([m.mat(r["gate"]), m.mat(r["up"])])
        (put_q3s if gate_up == "q3s" else put_q4s)(f"{i}.wgu", gu)
        put_q4s(f"{i}.wdown", m.mat(r["down"]))
        print(f"  layer {i} done, {out.tell() / 2**20:.0f} MiB, {time.time() - t0:.0f} s", flush=True)

    # ---- lm_head: every row (a 3B can afford 166144 of them: 255 MiB in q4s), padded to a multiple of 128
    head = m.roles["lm_head"]
    hrows, cols = m.shape(head)
    qs, ds = [], []
    for r0 in range(0, hrows, step):
        r1 = min(r0 + step, hrows)
        pk, d16 = quantize_q4(m.g.rows(head, r0, r1))
        n = r1 - r0
        qs.append(np.concatenate([pk.reshape(n, -1, 16) & 15, pk.reshape(n, -1, 16) >> 4], axis=2)
                   .reshape(n, cols))
        ds.append(d16)
    q, d = pad128(np.concatenate(qs), np.concatenate(ds))
    del qs, ds
    wb, sb = to_q4s(q, d)
    put("lm_head", wb, sb, rows=q.shape[0], cols=cols, scales=len(wb), fmt="q4s",
        pad_rows=q.shape[0] - hrows, vocab=hrows, head="the whole vocabulary")
    del q, d, wb, sb
    print(f"  lm_head {hrows} rows done, GPU part {out.tell() / 2**20:.0f} MiB, {time.time() - t0:.0f} s",
          flush=True)

    # ---- the embedding: one record per token (nibbles then fp16 scales), every token keeps its row
    emb = m.roles["embed"]
    erows, ecols = m.shape(emb)
    rowbytes = ecols // 2 + ecols // 32 * 2
    start = out.tell()
    for r0 in range(0, erows, step):
        r1 = min(r0 + step, erows)
        pk, d16 = quantize_q4(m.g.rows(emb, r0, r1))
        out.write(np.concatenate([pk, d16.view(np.uint8)], axis=1).tobytes())
    tensors["embed"] = dict(offset=start, size=erows * rowbytes, rows=erows, cols=ecols, scales=ecols // 2,
                            rowbytes=rowbytes, fmt="q4row")
    out.write(b"\0" * ((-out.tell()) % 256))
    size = out.tell()
    out.close()
    print(f"  embedding {erows} rows, {size / 2**20:.0f} MiB, {time.time() - t0:.0f} s", flush=True)

    meta = {"config": c, "size": size, "gpu_size": start, "tensors": tensors,
            "source": str(src).rsplit("/", 1)[-1], "name": name, "gate_up": gate_up}
    (outdir / f"{name}.json").write_text(json.dumps(meta, indent=0))
    write_index(meta, idx_out)
    return 0


def write_index(meta, idx_out):
    """model.idx, PMDN: the PMDL header (as pc/export_chat.py), an "<8I" block for the loops, then the records."""
    c, t = meta["config"], meta["tensors"]
    order = ["embed", "final_norm"]
    for i in range(c["num_hidden_layers"]):
        order += [f"{i}.{k}" for k in ("attn_norm", "mlp_norm", "wqkv", "wo", "wgu", "wdown")]
    order.append("lm_head")
    missing = [k for k in order if k not in t]
    if missing:
        raise SystemExit(f"model.idx: no record for {missing}")
    flags = 1 | 2                     # bit 0: an lm_head of its own; bit 1: embedding rows in the file
    path = f"/data/{meta['name']}.bin".encode()
    head = struct.pack("<4s10I2f128sQI", b"PMDN", c["num_hidden_layers"], c["hidden_size"],
                       c["intermediate_size"], c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"],
                       c["vocab_size"], 8192, c["eos"], c["bos"], c["rms_norm_eps"], c["rope_theta"], path,
                       meta["gpu_size"], len(order))
    # [4], [5]: the chat template's own tokens, by name (an app that has no <|im_start|> gets 0 and 0)
    head += struct.pack("<8I", c["n_loops"], c["rope_dim"], 1 if c["skip_loop_final_norm"] else 0,
                        t["lm_head"].get("pad_rows", 0), c.get("im_start", 0), c.get("im_end", 0), c["bos"], flags)
    recs = [struct.pack("<QQIIQI", t[k]["offset"], t[k]["size"], t[k].get("rows", 0), t[k].get("cols", 0),
                        t[k].get("scales", 0), FMT.get(t[k].get("fmt"), 0)) for k in order]
    idx_out.mkdir(parents=True, exist_ok=True)
    (idx_out / "model.idx").write_bytes(head + b"".join(recs))
    print(f"  model.idx (PMDN): {len(order)} records, {c['n_loops']} loop(s), weights at {path.decode()}")
    print(f"  {idx_out / 'model.idx'}")


def _get(url, dest):
    """A small file from the hub (tokenizer.json: a few MiB), with a retry."""
    import urllib.request
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size:
        return dest
    for i in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                dest.write_bytes(r.read())
            return dest
        except Exception as err:                       # noqa: BLE001 (a 429 from the hub is the usual one)
            print(f"  {url}: {err} (try {i + 1})")
            time.sleep(5 * (i + 1))
    raise SystemExit(f"could not fetch {url}")


def tokenizer(src, idx_out, tj=""):
    """tokenizer.bin (PTOK): the model's own token list, in the lm_head's order.

    The app's file holds, for every token id, the bytes the token stands for, whether it is special, and the merges in
    rank order. Two sources: the GGUF's metadata (tokens, merges, types -- a byte-level BPE vocabulary, written in
    Qwen's byte-to-unicode alphabet), or the hub's tokenizer.json when the GGUF carries no merge table (`--tj`), which
    reads a GGUF written for a tokenizer that is not llama.cpp's own."""
    from tokenizer_bin import bytes_to_unicode, compare, read
    if tj:
        import tempfile
        import ptok
        d = Path(tj)
        if tj.startswith("http"):
            d = Path(tempfile.mkdtemp())
            _get(tj, d / "tokenizer.json")
        tjf = d / "tokenizer.json" if d.is_dir() else d
        out = Path(idx_out) / "tokenizer.bin"
        Path(idx_out).mkdir(parents=True, exist_ok=True)
        mode, n, n_merges, lines = ptok.build(tjf, out)
        for line in lines:
            print(line)
        g = GGUF.open(str(src))
        toks = g.meta.get("tokenizer.ggml.tokens") or []
        bad = 0
        if toks and n > len(toks):
            print(f"  the index's vocabulary is {len(toks)} tokens, the tokenizer {n}: the lm_head has no row for the "
                  f"last {n - len(toks)} tokens")
            bad = 1
        elif toks and n < len(toks):
            print(f"  the vocabulary is {n} tokens; the lm_head has {len(toks) - n} rows past it (padding: no token "
                  f"has those ids)")
        if toks:   # the GGUF's token list against the file: the same ids, the same bytes (the lm_head's order)
            t = ptok.read(out)
            raw = [x.encode("utf-8") for x in toks]
            span = min(len(raw), t["n_vocab"])
            diff = [i for i in range(span) if raw[i] != t["raw"][i]]
            print(f"  the GGUF's token list and the file: {span - len(diff)} of {span} the same" +
                  ("" if not diff else f", e.g. {[(i, toks[i], t['raw'][i]) for i in diff[:4]]}"))
            bad |= 1 if len(diff) > span // 100 else 0
        cl, ok = ptok.check(tjf, out)
        for line in cl:
            print(line)
        return bad or (0 if ok else 1)
    g = GGUF.open(str(src))
    toks = g.meta.get("tokenizer.ggml.tokens") or []
    merges = g.meta.get("tokenizer.ggml.merges") or []
    types = g.meta.get("tokenizer.ggml.token_type") or []
    pre = g.meta.get("tokenizer.ggml.pre")
    if not toks:
        raise SystemExit(f"{src}: no tokenizer.ggml.tokens in the metadata")
    print(f"tokenizer: {len(toks)} tokens, {len(merges)} merges, pre-tokenizer {pre!r}")
    print("  GGUF tokenizer keys: " + ", ".join(sorted(k for k in g.meta if k.startswith("tokenizer"))))
    print("  first tokens: " + ", ".join(repr(t) for t in toks[:8]))
    if not merges:
        print("  no merge table in the GGUF: --tj <the hub's tokenizer.json> builds it from there")
    enc, dec = bytes_to_unicode()
    vocab = {t: i for i, t in enumerate(toks)}

    def raw_of(s):
        try:
            return bytes(dec[c] for c in s)
        except KeyError:                    # a special token, written as itself
            return s.encode("utf-8")

    raw = [raw_of(t) for t in toks]
    special = [1 if (types[i] if i < len(types) else 1) in (3, 4) else 0 for i in range(len(toks))]
    by_bytes = {r: i for i, r in enumerate(raw) if len(r) == 1}
    missing = [b for b in range(256) if bytes([b]) not in by_bytes]
    if missing:
        raise SystemExit(f"{src}: the vocabulary has no token for bytes {missing[:8]} -- not a byte-level BPE "
                         f"(pass --tj with the hub's tokenizer.json)")
    byte_id = [by_bytes[bytes([b])] for b in range(256)]
    mrec = []
    for rank, mm in enumerate(merges):
        text = mm if isinstance(mm, str) else mm.decode("utf-8")
        a, b = text.split(" ")
        if a not in vocab or b not in vocab or a + b not in vocab:
            raise SystemExit(f"merge {rank} ({text!r}) names a token the vocabulary does not have")
        mrec.append(struct.pack("<III", vocab[a], vocab[b], vocab[a + b]))
    out = struct.pack("<4sII", b"PTOK", len(toks), len(mrec)) + struct.pack("<256I", *byte_id)
    out += b"".join(struct.pack("<BH", special[i], len(raw[i])) + raw[i] for i in range(len(toks)))
    out += b"".join(mrec)
    idx_out.mkdir(parents=True, exist_ok=True)
    path = idx_out / "tokenizer.bin"
    path.write_bytes(out)
    print(f"  {path}: {len(out)} bytes, {sum(special)} special tokens")
    print(compare(read(path), toks, merges, types).text())
    return 0


def verify(bin_path, idx_path):
    """The weight file against its index, without the GGUF: every record inside the file, the header sane.

    This is the cheap check a packaging job runs when the conversion is already done (the weights come out of a
    cache): it cannot re-derive the numbers, but it does catch a truncated, swapped or stale pair."""
    d = Path(idx_path).read_bytes()
    if d[:4] != b"PMDN":
        raise SystemExit(f"{idx_path}: not a PMDN index ({d[:4]!r})")
    n_layers, hidden, inter, heads, kv, hd, vocab, maxseq, eos, eos2 = struct.unpack_from("<10I", d, 4)
    eps, theta = struct.unpack_from("<2f", d, 44)
    wpath, gpu_size, n_rec = struct.unpack_from("<128sQI", d, 52)
    n_loops, rope_dim, skip, pad, im_start, im_end, bos, flags = struct.unpack_from("<8I", d, 192)
    size = Path(bin_path).stat().st_size
    stride = struct.calcsize("<QQIIQI")            # 36 bytes: as chat/engine.c reads them
    recs = [struct.unpack_from("<QQIIQI", d, 224 + stride * i) for i in range(n_rec)]
    order = ["embed", "final_norm"]
    for i in range(n_layers):
        order += [f"{i}.{k}" for k in ("attn_norm", "mlp_norm", "wqkv", "wo", "wgu", "wdown")]
    order.append("lm_head")
    print(f"== {bin_path} + {idx_path} ==")
    print(f"  {n_layers} layers x {n_loops} loop(s), hidden {hidden}, {heads}/{kv} heads of {hd}, ffn {inter}, "
          f"vocab {vocab}, rope {rope_dim}, theta {theta:g}")
    where = wpath.split(b"\0", 1)[0].decode()
    print(f"  <|im_start|> {im_start}, <|im_end|> {im_end}, bos {bos}, flags {flags}; weights at {where}")
    print(f"  the file is {size:,} B; the GPU part the index promises is {gpu_size:,} B; {n_rec} records")
    bad = 0
    if n_rec != len(order):
        print(f"  WRONG: {n_rec} records for a model of {len(order)} tensors")
        bad += 1
    if gpu_size > size:
        print(f"  WRONG: the GPU part ({gpu_size:,} B) is bigger than the file ({size:,} B)")
        bad += 1
    end = 0
    for name, (off, ln, rows, cols, scales, fmt) in zip(order, recs):
        if off % 256:
            print(f"  WRONG: {name} is not 256-byte aligned ({off})")
            bad += 1
        if ln == 0 or off + ln > size:
            print(f"  WRONG: {name} runs past the file ({off:,} + {ln:,} > {size:,})")
            bad += 1
        end = max(end, off + ln)
    if size - end > 4096:
        print(f"  note: {size - end:,} B past the last record (padding, or a file from another conversion)")
    print(f"  records: {len(recs)}, all inside the file" if not bad else f"  {bad} problem(s)")
    return 1 if bad else 0


def check(src, name):
    """Records against the source: the same rows, quantized the same way, byte for byte.

    A q4s record is [the words of every 128-row tile][the scales of every tile], so the first tile of a matrix is
    two ranges of the record, not one: that is what `tile` compares. The gate/up matrix is compared whole
    (it is in q3s, whose word layout differs).
    """
    m = Dense(src)
    meta = json.loads((MODELS / f"{name}.json").read_text())
    t = meta["tensors"]
    f = open(MODELS / f"{name}.bin", "rb")
    stats = {"ok": 0, "bad": 0}

    def whole(key, w, kind):
        if kind == "q4s":
            wb, sb = to_q4s(*pad128(*q4_of(w)))
        elif kind == "q3s":
            wb, sb = to_q3s(*pad128(*quantize_q3(np.ascontiguousarray(w, np.float32))))
        else:
            wb, sb = np.ascontiguousarray(w, np.float32).tobytes(), b""
        e = t[key]
        f.seek(e["offset"])
        got = f.read(len(wb) + len(sb))
        good = got == wb + sb
        stats["ok" if good else "bad"] += 1
        print(f"  {key}: {'ok' if good else 'MISMATCH'} ({e['size']} bytes)")
        return good

    def tile(key, w):                        # w: the first 128 rows of a q4s matrix
        e, cols, rows = t[key], t[key]["cols"], t[key]["rows"]
        wb, sb = to_q4s(*pad128(*q4_of(w)))
        words = rows * cols // 2
        f.seek(e["offset"])
        gw = f.read(len(wb))
        f.seek(e["offset"] + words)
        gs = f.read(len(sb))
        good = gw == wb and gs == sb
        stats["ok" if good else "bad"] += 1
        print(f"  {key}: {'ok' if good else 'MISMATCH'} (tile of 128 rows of {rows})")
        return good

    whole("final_norm", m.mat(m.roles["final_norm"]).reshape(-1), "f32")
    for i in (0, m.layers - 1):
        r = m.per[i]
        whole(f"{i}.attn_norm", m.mat(r["attn_norm"]).reshape(-1), "f32")
        whole(f"{i}.mlp_norm", m.mat(r["mlp_norm"]).reshape(-1), "f32")
        tile(f"{i}.wqkv", m.qkv(i)[:128])
        tile(f"{i}.wo", m.mat(r["o"])[:128])
        whole(f"{i}.wgu", np.concatenate([m.mat(r["gate"]), m.mat(r["up"])]), meta["gate_up"])
        tile(f"{i}.wdown", m.mat(r["down"])[:128])
    tile("lm_head", m.g.rows(m.roles["lm_head"], 0, 128))
    pk, d16 = quantize_q4(m.g.rows(m.roles["embed"], 0, 4))
    e = t["embed"]
    f.seek(e["offset"])
    good = f.read(4 * e["rowbytes"]) == np.concatenate([pk, d16.view(np.uint8)], axis=1).tobytes()
    stats["ok" if good else "bad"] += 1
    print(f"  embed: {'ok' if good else 'MISMATCH'} ({e['rowbytes']} bytes per token)")
    print(f"check: {stats['ok'] + stats['bad']} records compared, {stats['bad']} wrong")
    return 1 if stats["bad"] else 0


def main():
    ap = argparse.ArgumentParser(description="A dense GGUF -> the app's dense weight file and index (PMDN)")
    ap.add_argument("what", nargs="?", default="inspect",
                    choices=["inspect", "convert", "check", "tokenizer", "verify"])
    ap.add_argument("--gguf", default=DEFAULT_GGUF, help="a local GGUF or its URL")
    ap.add_argument("--name", default=DEFAULT_NAME)
    ap.add_argument("--idx", default=str(IDX_OUT), help="where model.idx goes (tokenizer: where tokenizer.bin goes)")
    ap.add_argument("--gate-up", default="q3s", choices=["q3s", "q4s"])
    ap.add_argument("--tj", default="", help="tokenizer: a tokenizer.json (URL or path) instead of the GGUF's list")
    ap.add_argument("--bin", default="", help="verify: the weight file the index describes")
    a = ap.parse_args()
    if a.what == "inspect":
        report(Dense(a.gguf))
        return 0
    if a.what == "convert":
        return convert(a.gguf, a.name, Path(a.idx), a.gate_up)
    if a.what == "tokenizer":
        return tokenizer(a.gguf, Path(a.idx), a.tj)
    if a.what == "verify":
        return verify(Path(a.bin), Path(a.idx))
    return check(a.gguf, a.name)


if __name__ == "__main__":
    sys.exit(main())
