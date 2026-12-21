"""What shape is a model on Hugging Face? Read the GGUF's header over HTTP range requests and say it.

    python pc/probe_gguf.py Nanbeige/Nanbeige4.3-3B HuggingFaceSwarms/SmolSwarm-9B
    python pc/probe_gguf.py owner/name --file Q4_K_M          # a particular quant
    python pc/probe_gguf.py owner/name --full                 # every tensor, not the summary
    python pc/probe_gguf.py --url https://huggingface.co/<repo>/resolve/main/<file>.gguf

Nothing is downloaded: the metadata lives at the front of the file (a few MiB, the vocabulary mostly), so the run
takes seconds and works for a 20 GB model. HF_TOKEN is used when it is set (gated repositories, rate limits).

The last section is the one that matters before a port: what the app's kernels require of a model
  head_dim 128 (qwen3.cl) or 256 (qwen35.cl)   -- shaders
  n_heads / n_kv <= 4                          -- chat/engine.c:456
  q_norm / k_norm per layer (PMDL)             -- the dense layout has them; a model without them needs a kernel set
  dense or hybrid (DeltaNet)                   -- a dense model runs the PMDL path, a hybrid one PMQ5
  tied embeddings                              -- no output.weight = the head is the embedding
and it prints a verdict, so a model that cannot run says so here rather than in a package.
"""

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from gguf import GGUF  # noqa: E402

API = "https://huggingface.co/api/models/{repo}/tree/main?recursive=true"
URL = "https://huggingface.co/{repo}/resolve/main/{path}"
SKIP = ("tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type", "tokenizer.ggml.scores")


def token():
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""


def api(url):
    h = {"User-Agent": "station-ai-probe"}
    if token():
        h["Authorization"] = f"Bearer {token()}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120) as r:
        return json.load(r)


def repo_files(repo):
    """The repository's files as (path, size), from the API (or the LFS pointers of the tree, if it is empty)."""
    try:
        tree = api(API.format(repo=repo))
        return [(e["path"], e.get("size") or 0) for e in tree if e.get("type") == "file"]
    except Exception as ex:      # noqa: BLE001
        raise SystemExit(f"{repo}: cannot list the repository ({ex})") from None


def pick(files, pattern):
    """The GGUF to read: one shard of a split file is no good, and any quant's metadata is the same, so the
    smallest file is the fastest to read."""
    cands = [(p, s) for p, s in files if p.lower().endswith(".gguf")]
    if not cands:
        raise SystemExit(f"no .gguf in the repository (it has {[p for p, _ in files][:8]})")
    whole = [(p, s) for p, s in cands if "-of-" not in p]
    if whole:
        cands = whole
    if pattern:
        hit = [(p, s) for p, s in cands if pattern.lower() in p.lower()]
        if not hit:
            raise SystemExit(f"no .gguf matches {pattern!r}; it has {[p for p, _ in cands]}")
        cands = hit
    return sorted(cands, key=lambda t: t[1] or 1 << 62)[0]


def fmt_num(v):
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, list):
        return f"[{len(v)} values]" + ("" if len(v) > 4 else f" {v}")
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)


def report(repo, path, size, g, full=False):
    m, T = g.meta, g.tensors
    arch = m.get("general.architecture", "?")
    print(f"== {repo} ==")
    print(f"file: {path} ({(size or 0) / 2**30:.2f} GiB as listed; {g.r.n_read / 2**20:.1f} MiB read)")
    print(f"architecture: {arch}   name: {m.get('general.name', '?')}   tensors: {len(T)}")
    toks = m.get("tokenizer.ggml.tokens") or []
    print(f"vocab: {len(toks)}   pre: {m.get('tokenizer.ggml.pre', '?')}   "
          f"chat template: {len(m.get('tokenizer.chat_template') or '')} chars   "
          f"bos {m.get('tokenizer.ggml.bos_token_id')} eos {m.get('tokenizer.ggml.eos_token_id')}")
    keys = sorted(k for k in m if not k.startswith(SKIP))
    if not full:
        keys = [k for k in keys if k.startswith(arch + ".") or k in
                ("general.file_type", "general.quantization_version")]
    print(f"-- metadata ({len(keys)} keys) --")
    for k in keys:
        print(f"  {k} = {fmt_num(m[k])}")

    # the tensors: every one, or the shape of each role (layer 0 and the last layer)
    def shape(n):
        return "x".join(fmt_num(x) for x in T[n].shape)

    if full:
        print(f"-- tensors ({len(T)}) --")
        for n in T:
            print(f"  {n}  [{shape(n)}] {T[n].type_name}")
    else:
        per = {}
        for n in T:
            role = n.split(".", 2)[2] if n.startswith("blk.") else n
            per.setdefault(role, []).append(n)
        print(f"-- tensors by role ({len(per)} roles, {len(T)} tensors) --")
        for role, names in sorted(per.items()):
            first = names[0]
            print(f"  {role:<34} {len(names):>3}x  [{shape(first)}] {T[first].type_name}")

    n_param = sum(int(_prod(T[n].shape)) for n in T)
    print(f"-- {n_param / 1e9:.2f} G parameters in the file --")

    # ---- what the app's kernels need --------------------------------------------------------------------------
    a = f"{arch}."
    def mi(key, default=0):
        return int(m.get(a + key, default) or default)
    layers, hidden = mi("block_count"), mi("embedding_length")
    heads, kv = mi("attention.head_count"), mi("attention.head_count_kv") or mi("attention.head_count")
    klen = mi("attention.key_length") or (hidden // max(1, heads))
    qi = [n for n in T if n.endswith("attn_q_norm.weight")]
    has_ssm = any(k.endswith(("ssm_out.weight", "linear_attn.out_proj.weight", "time_mix_conv.weight", "ssm_conv1d.weight"))
                  for k in T)
    print("-- what the app's kernels need --")
    print(f"  layers {layers}, hidden {hidden}, heads {heads}, kv {kv}, head_dim {klen}, "
          f"ffn {mi('feed_forward_length')}")
    print(f"  context_length {mi('context_length')}   rope base {m.get(a + 'rope.freq_base', '?')}   "
          f"rope scaling {m.get(a + 'rope.scaling.type', '(none)')} {m.get(a + 'rope.scaling.factor', '')}")
    print(f"  rms eps {m.get(a + 'attention.layer_norm_rms_epsilon', '?')}   "
          f"qkv bias {m.get(a + 'attention.qkv_bias', 'no such key')}")
    print(f"  experts: {mi('expert_count')} (used per token {mi('expert_used_count')})")
    verdict, notes = [], []
    verdict.append("hybrid (DeltaNet)" if has_ssm else "dense (transformer)")
    if klen not in (128, 256):
        notes.append(f"head_dim {klen}: no kernel set builds for it")
    else:
        notes.append(f"head_dim {klen} -> shaders/{'qwen3' if klen == 128 else 'qwen35'}.cl family")
    if not kv or heads % kv or heads // kv > 4:
        notes.append(f"heads/kv = {heads}/{kv}: chat/engine.c wants a whole ratio <= 4")
    else:
        notes.append(f"GQA {heads}/{kv} = {heads // kv} (fits)")
    notes.append("q_norm/k_norm present (PMDL wants them)" if qi else
                 "NO q/k norm: the dense layout must skip them or the kernels need a variant")
    notes.append("output.weight present (untied head)" if "output.weight" in T else
                 "no output.weight: tied head (the embedding is the head)")
    if m.get(a + "rope.scaling.type") in ("yarn", "linear", "longrope"):
        notes.append(f"rope scaling {m.get(a + 'rope.scaling.type')} -> long context needs it in the kernels")
    if mi("expert_count"):
        notes.append("MoE: the app's kernels have no expert routing")
    if m.get(a + "causal_attention") is False:
        notes.append("bidirectional: not a chat model")
    print("  " + verdict[0])
    for n in notes:
        print(f"  - {n}")
    return n_param


def _prod(shape):
    p = 1
    for x in shape:
        p *= int(x)
    return p


def main():
    ap = argparse.ArgumentParser(description="What shape is a GGUF on Hugging Face? (header only)")
    ap.add_argument("repos", nargs="*", help="owner/name, as on huggingface.co")
    ap.add_argument("--url", action="append", default=[], help="a GGUF's URL instead of a repository")
    ap.add_argument("--file", default="", help="only a .gguf whose name contains this (e.g. Q8_0)")
    ap.add_argument("--full", action="store_true", help="every tensor, not the shapes by role")
    args = ap.parse_args()
    if not args.repos and not args.url:
        ap.error("give a repository (owner/name) or --url")
    failed = 0
    for repo in args.repos:
        try:
            path, size = pick(repo_files(repo), args.file)
            print()
            report(repo, path, size, GGUF.open(URL.format(repo=repo, path=path)), args.full)
        except SystemExit:
            raise
        except Exception as ex:      # noqa: BLE001
            failed += 1
            print(f"\n== {repo} ==\nFAILED: {ex.__class__.__name__}: {ex}")
    for u in args.url:
        try:
            print()
            report(u, u.rsplit("/", 1)[-1], 0, GGUF.open(u), args.full)
        except Exception as ex:      # noqa: BLE001
            failed += 1
            print(f"\n== {u} ==\nFAILED: {ex.__class__.__name__}: {ex}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
