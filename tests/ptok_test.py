"""pc/ptok.py: the two kinds of tokenizer.bin it writes, and the encoder that reads them (no network, no HF).

cs  python tests/ptok_test.py
"""

import json
import struct
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pc"))

import ptok  # noqa: E402


def tmpjson(tj):
    d = Path(tempfile.mkdtemp()) / "tokenizer.json"
    d.write_text(json.dumps(tj), encoding="utf-8")
    return d


def spm():
    """A metaspace vocabulary ("▁", the letters, two merges, byte fallback) -- the shape of Nanbeige's."""
    vocab = {"▁": 0, "a": 1, "b": 2, "▁a": 3, "ab": 4, "<unk>": 5}
    for b in range(256):                              # <0xNN> of every byte (byte_fallback)
        vocab[f"<0x{b:02X}>"] = 7 + b
    tj = {"model": {"type": "BPE", "vocab": vocab, "merges": ["▁ a", "a b"], "byte_fallback": True,
                    "unk_token": "<unk>"},
          "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "first", "split": False},
          "added_tokens": [{"id": 6, "content": "<|im_start|>", "special": True}]}
    out = Path(tempfile.mkdtemp()) / "tokenizer.bin"
    mode, n, nm, lines = ptok.build(tmpjson(tj), out)
    t = ptok.read(out)
    assert mode.startswith("character"), mode
    assert n == 7 + 256 and nm == 2, (n, nm)
    assert t["special"][6] == 1 and t["raw"][6] == b"<|im_start|>", t["raw"][6]
    assert t["byte_id"][0] == ptok.SPM_PREFIX, hex(t["byte_id"][0])
    # "ab" -> "▁" "a" "b" -> (▁ a) = 3 -> (3 b) has no merge: [3, 2]
    assert ptok.encode(t, "ab") == [3, 2], ptok.encode(t, "ab")
    # " a" -> "▁a" (prepend_scheme "first": no second "▁") -> [3]
    assert ptok.encode(t, " a") == [3], ptok.encode(t, " a")
    # a character the vocabulary lacks: its bytes' <0xNN> tokens (byte fallback), é = C3 A9
    want = [0, 7 + 0xC3, 7 + 0xA9]          # (the "▁" in front, then the two bytes)
    assert ptok.encode(t, "é") == want, (ptok.encode(t, "é"), want)
    print("  character level (metaspace): ok", lines[0].strip())


def byte_level():
    """A GPT-2/Qwen vocabulary: every byte is a token of its own."""
    enc, _ = ptok.bytes_to_unicode()
    vocab = {enc[b]: b for b in range(256)}
    vocab["ab"] = 256
    tj = {"model": {"type": "BPE", "vocab": vocab, "merges": [f"{enc[97]} {enc[98]}"]}, "added_tokens": []}
    out = Path(tempfile.mkdtemp()) / "tokenizer.bin"
    mode, n, nm, lines = ptok.build(tmpjson(tj), out)
    t = ptok.read(out)
    assert mode == "byte level", mode
    assert n == 257 and nm == 1, (n, nm)
    assert t["byte_id"][97] == 97 and t["byte_id"][0] == 0, (t["byte_id"][97], t["byte_id"][0])
    assert ptok.encode(t, "ab") == [256], ptok.encode(t, "ab")
    assert ptok.encode(t, "a") == [97], ptok.encode(t, "a")
    print("  byte level (Qwen): ok", lines[0].strip())


def sparse():
    """A vocabulary that is neither (no byte tokens, no metaspace) is refused, not written wrong."""
    d = tmpjson({"model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": []}, "added_tokens": []})
    try:
        ptok.build(d, Path(tempfile.mkdtemp()) / "tokenizer.bin")
    except SystemExit as err:
        print("  sparse vocabulary refused: ok", str(err)[:60])
        return
    raise AssertionError("a vocabulary with no byte tokens and no metaspace was accepted")


def main():
    spm()
    byte_level()
    sparse()
    print("ptok_test: ok")


if __name__ == "__main__":
    main()
