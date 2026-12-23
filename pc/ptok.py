"""tokenizer.bin (PTOK) out of a Hugging Face tokenizer.json -- both kinds of vocabulary the app meets.

PTOK holds, for every token id, the bytes the token stands for, whether it is special, the merges in rank order, and
a byte -> id table. Two encoders read it (chat/tokenizer.c):

  byte level (Qwen, and every GPT-2 derived model): the text is split with the model's pre-tokenizer pattern and each
    piece's *bytes* are merged. The 256 byte tokens are the starting symbols; the table says which id each byte is.
  character level (Nanbeige: a SentencePiece/BPE vocabulary with the metaspace "▁", no byte tokens): spaces become
    "▁" and a piece starts with one; the starting symbols are the *characters*, each looked up by its bytes. The
    table is all 0xFFFFFFFF, which is how chat/tokenizer.c knows.

Which one is decided by the vocabulary itself (are all 256 single-byte tokens there?), not by a name. pc/ptok.py
also compares the file against the tokenizer.json with Hugging Face's own tokenizers library when it is installed,
which is the only real proof that the ids agree.
"""

import json
import struct
from pathlib import Path

SPM_NO_PREFIX = 0xFFFFFFFE        # character level, and no "▁" in front of the text
SPM_PREFIX = 0xFFFFFFFF           # character level, with it (SentencePiece's add_dummy_prefix)


def bytes_to_unicode():
    """GPT-2's / Qwen's byte -> unicode alphabet (a tokenizer.json's vocabulary is written in it)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs))), {v: k for k, v in zip(bs, map(chr, cs))}


def build(tj_path, out_path, prefix="auto"):
    """tokenizer.json -> tokenizer.bin. Returns (mode, n_vocab, n_merges, report lines)."""
    tj = json.loads(Path(tj_path).read_text(encoding="utf-8"))
    model = tj.get("model", {})
    vocab, merges = model.get("vocab", {}), model.get("merges", [])
    added = tj.get("added_tokens", [])
    enc, dec = bytes_to_unicode()
    ids = [i for i in vocab.values()] + [a["id"] for a in added]
    n = max(ids) + 1
    # 1. does the vocabulary hold every byte as a token of its own? (byte level) Or is it characters + "▁"?
    by_text = dict(vocab)
    have_bytes = all(enc[b] in by_text for b in range(256))
    if have_bytes:
        mode = "byte level"
        raw = [b""] * n
        for tok, i in vocab.items():
            raw[i] = bytes(dec[ch] for ch in tok)
        byte_id = [by_text[enc[b]] for b in range(256)]
        flag = 0
    else:
        if "▁" not in by_text and not any("▁" in t for t in vocab):
            raise SystemExit(f"{tj_path}: neither byte level nor a metaspace vocabulary -- not a tokenizer this build knows")
        mode = "character level (metaspace)"
        raw = [b""] * n
        for tok, i in vocab.items():
            raw[i] = tok.encode("utf-8")           # the token as it is: "▁" is part of it
        pre = tj.get("pre_tokenizer") or {}
        scheme = pre.get("prepend_scheme") or ("always" if pre.get("add_prefix_space", True) else "never")
        flag = SPM_NO_PREFIX if scheme == "never" else SPM_PREFIX
        if prefix == "never":
            flag = SPM_NO_PREFIX
        elif prefix == "always":
            flag = SPM_PREFIX
        byte_id = [flag] * 256
    special = [0] * n
    for a in added:
        i = a["id"]
        raw[i] = a["content"].encode("utf-8")
        special[i] = 1
    missing = [i for i, r in enumerate(raw) if not r]
    if missing:
        raise SystemExit(f"{tj_path}: {len(missing)} ids have no token (e.g. {missing[:5]}) -- the vocabulary is not dense")
    mrec = []
    for rank, m in enumerate(merges):
        a, b = m.split(" ") if isinstance(m, str) else m
        a, b = a if isinstance(a, str) else a.decode(), b if isinstance(b, str) else b.decode()
        if a not in by_text or b not in by_text or a + b not in by_text:
            raise SystemExit(f"merge {rank} ({a!r} {b!r}) names a token the vocabulary does not have")
        mrec.append(struct.pack("<III", by_text[a], by_text[b], by_text[a + b]))
    out = struct.pack("<4sII", b"PTOK", n, len(mrec)) + struct.pack("<256I", *byte_id)
    out += b"".join(struct.pack("<BH", special[i], len(raw[i])) + raw[i] for i in range(n))
    out += b"".join(mrec)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_bytes(out)
    lines = [f"  {out_path}: {len(out)} bytes, {n} tokens, {len(mrec)} merges, {sum(special)} special, {mode}"]
    # what the encoding depends on, so that a reader can see the rules the file was built by
    def brief(x):
        if not isinstance(x, dict):
            return repr(x)
        keep = {k: v for k, v in x.items() if not isinstance(v, (dict, list)) or k in ("type", "prepend_scheme")}
        return f"{x.get('type', '?')}{keep if keep else ''}"
    lines.append(f"  normalizer {brief(tj.get('normalizer'))}; pre_tokenizer {brief(tj.get('pre_tokenizer'))}; "
                 f"decoder {brief(tj.get('decoder'))}")
    lines.append(f"  model: type {model.get('type')}, unk {model.get('unk_token')!r}, byte_fallback "
                 f"{model.get('byte_fallback')}, ignore_merges {model.get('ignore_merges')}, "
                 f"fuse_unk {model.get('fuse_unk')}; the metaspace prefix is {'on' if flag == SPM_PREFIX else 'off'}")
    return mode, n, len(mrec), lines


BAR = "▁"


def is_byte_token(raw):
    """<0x61>: SentencePiece's byte fallback, one token a byte of a character the vocabulary lacks."""
    return len(raw) == 6 and raw[:3] == b"<0x" and raw[5:] == b">" and all(
        c in b"0123456789ABCDEFabcdef" for c in raw[3:5])


SAMPLES = ["Hello, world!", " The quick brown fox jumps over the lazy dog.",
           "users can ask about the weather", "\n\n", "<|im_start|>user\n", "a b  c", "1 2 3 100%"]


def check(tj_path, out_path):
    """The file against Hugging Face's tokenizers (when it is installed): do the ids agree?"""
    try:
        from tokenizers import Tokenizer
    except ImportError:
        return ["  (tokenizers is not installed here: the ids were not compared with Hugging Face's)"], True
    hf = Tokenizer.from_file(str(tj_path))
    t = read(out_path)
    lines, ok = [], True

    def encode_hf(text):
        if hasattr(hf, "encode"):
            return hf.encode(text).ids
        if hasattr(hf, "encode_batch"):
            return hf.encode_batch([text])[0].ids
        return None

    for s in SAMPLES:
        want = encode_hf(s)
        if want is None:
            return [f"  (this tokenizers build cannot encode: {type(hf).__name__}; the ids were not compared)"], True
        got = encode(t, s)
        same = want == got
        ok &= same
        lines.append(f"  {s!r}: " + ("the same" if same else f"HF {want} != file {got}"))
    return lines, ok


def read(path):
    d = Path(path).read_bytes()
    if not d.startswith(b"PTOK"):
        raise ValueError(f"{path}: not a PTOK file")
    n_vocab, n_merges = struct.unpack_from("<II", d, 4)
    byte_id = list(struct.unpack_from("<256I", d, 12))
    p = 12 + 1024
    raw, special = [], []
    for _ in range(n_vocab):
        special.append(d[p])
        ln = d[p + 1] | d[p + 2] << 8
        raw.append(d[p + 3:p + 3 + ln])
        p += 3 + ln
    merges = [struct.unpack_from("<III", d, p + 12 * r) for r in range(n_merges)]
    return dict(n_vocab=n_vocab, n_merges=n_merges, byte_id=byte_id, raw=raw, special=special, merges=merges)


def _byte_fallback(t):
    """The id of every byte's <0xNN> token (byte_fallback), or -1."""
    ids = [-1] * 256
    for i, r in enumerate(t["raw"]):
        if is_byte_token(r):
            ids[int(r[3:5], 16)] = i
    return ids


def encode(t, text):
    """The app's own encoder, in Python: exactly what chat/tokenizer.c does with this file."""
    rank = {(a, b): (r, m) for r, (a, b, m) in enumerate(t["merges"])}
    spm = t["byte_id"][0] >= SPM_NO_PREFIX
    by_bytes = {}
    for i, r in enumerate(t["raw"]):
        by_bytes.setdefault(r, i)

    def merge(ids):
        ids = list(ids)
        while True:
            best, at = None, -1
            for i in range(len(ids) - 1):
                r = rank.get((ids[i], ids[i + 1]))
                if r and (best is None or r[0] < best[0]):
                    best, at = r, i
            if best is None:
                return ids
            ids[at:at + 2] = [best[1]]

    if not spm:
        return merge(t["byte_id"][b] for b in text.encode())
    s = text.encode().replace(b" ", BAR.encode())
    if t["byte_id"][0] == SPM_PREFIX and not s.startswith(BAR.encode()):   # prepend_scheme "first"
        s = BAR.encode() + s
    fallback = _byte_fallback(t)
    unk = by_bytes.get(b"<unk>", 0)
    ids, i = [], 0
    while i < len(s):                       # one symbol a character
        n = 1 if s[i] < 0x80 else 2 if s[i] >> 5 == 6 else 3 if s[i] >> 4 == 14 else 4
        piece = s[i:i + n]
        found = by_bytes.get(piece)
        if found is not None:
            ids.append(found)
        elif fallback[piece[0]] >= 0:        # byte fallback: one token a byte
            ids.extend(fallback[b] if fallback[b] >= 0 else unk for b in piece)
        else:
            ids.append(unk)
        i += n
    return merge(ids)
