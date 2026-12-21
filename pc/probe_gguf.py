"""What shape is a model on Hugging Face? Say it without downloading it.

    python pc/probe_gguf.py Nanbeige/Nanbeige4.3-3B HuggingFaceSwarms/SmolSwarm-9B
    python pc/probe_gguf.py owner/name --file Q4_K_M          # a particular quant
    python pc/probe_gguf.py owner/name --full                 # every tensor, not the shapes by role
    python pc/probe_gguf.py --find Nanbeige                   # which repositories exist, and their GGUFs
    python pc/probe_gguf.py --url https://huggingface.co/<repo>/resolve/main/<file>.gguf

Two kinds of repository, and neither is downloaded:

  a GGUF      its metadata and tensor table live at the front of the file (a few MiB, the vocabulary mostly), read
              over HTTP range requests -- seconds, for a 20 GB model;
  safetensors the config.json (a few KiB) and, when it is there, the tensor index (a few hundred KiB), which gives
              the same facts: the shape, whether q_norm/k_norm are there, whether the head is tied.

HF_TOKEN is used when it is set (gated repositories, rate limits).

The last section of every report is the one that matters before a port -- what the app's kernels require:
  head_dim 128 (qwen3.cl) or 256 (qwen35.cl)   -- shaders
  n_heads / n_kv a whole number <= 4           -- chat/engine.c:456
  q_norm / k_norm per layer (PMDL)             -- the dense layout has them; a model without them needs a variant
  dense or hybrid (DeltaNet)                   -- a dense model runs the PMDL path, a hybrid one PMQ5
  tied embeddings                              -- no output.weight = the head is the embedding
  no experts                                   -- the kernels have no routing
so a model that cannot run says so here, in seconds, rather than in a package.
"""

import argparse
import json
import os
import struct
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from gguf import GGUF  # noqa: E402

API = "https://huggingface.co/api/models/{repo}/tree/main?recursive=true"
SEARCH = "https://huggingface.co/api/models?search={what}&limit=40&full=false"
URL = "https://huggingface.co/{repo}/resolve/main/{path}"
SKIP = ("tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type", "tokenizer.ggml.scores")
DIM_KEYS = ("architectures", "model_type", "num_hidden_layers", "hidden_size", "intermediate_size",
            "num_attention_heads", "num_key_value_heads", "head_dim", "vocab_size", "tie_word_embeddings",
            "rope_theta", "rope_scaling", "max_position_embeddings", "rms_norm_eps",
            "num_experts", "num_experts_per_tok", "n_routed_experts", "moe_intermediate_size",
            "num_nextn_predict_layers", "layer_types", "sliding_window", "attention_bias")


def token():
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""


def fetch(url, headers=None, timeout=120, tries=6):
    """One request, patient with the hub: a shared runner's address gets 429 (or a 5xx) often, and the answer
    is worth a few seconds of waiting."""
    h = {"User-Agent": "station-ai-probe"}
    if token():
        h["Authorization"] = f"Bearer {token()}"
    h.update(headers or {})
    wait = 3
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as ex:
            if ex.code not in (429, 500, 502, 503, 504) or attempt == tries - 1:
                raise
            hint = ex.headers.get("Retry-After") if ex.headers else None
            delay = int(hint) if hint and hint.isdigit() else wait
            print(f"  ({ex.code} from the hub, waiting {delay}s)", file=sys.stderr)
            time.sleep(delay)
            wait = min(wait * 2, 60)
    raise RuntimeError("unreachable")


def get(url, raw=False):
    body = fetch(url)
    return body if raw else json.loads(body)


def get_range(url, off, n):
    return fetch(url, {"Range": f"bytes={off}-{off + n - 1}"}, timeout=300)


def st_tensors(repo, path):
    """A .safetensors file's tensor table: {name: (dtype, shape, nbytes)}, read from its header only."""
    u = URL.format(repo=repo, path=path)
    n, = struct.unpack("<Q", get_range(u, 0, 8))
    js = json.loads(get_range(u, 8, n))
    out = {}
    for name, t in js.items():
        if name == "__metadata__":
            continue
        a, b = t["data_offsets"]
        out[name] = (t["dtype"], tuple(t["shape"]), b - a)
    return out


def repo_files(repo):
    """The repository's files as (path, size)."""
    try:
        tree = get(API.format(repo=repo))
    except Exception as ex:      # noqa: BLE001
        raise SystemExit(f"{repo}: cannot list the repository ({ex})") from None
    return [(e["path"], e.get("size") or 0) for e in tree if e.get("type") == "file"]


def pick(files, pattern):
    """The GGUF to read: one shard of a split file is no good, a vision projector is not the model, and any
    quant's metadata is the same, so the smallest file is the fastest to read."""
    def usable(p):
        low = p.lower()
        return low.endswith(".gguf") and "-of-" not in p and "mmproj" not in low
    cands = [(p, s) for p, s in files if usable(p)]
    if not cands:
        return None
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
        if len(v) > 6:
            return f"[{len(v)} values]"
        return f"{v}"
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)


def _prod(shape):
    p = 1
    for x in shape:
        p *= int(x)
    return p


def verdict(layers, hidden, heads, kv, head_dim, ffn, ctx, rope_scaling, has_qkn, tied, n_exp, quant=None,
            hybrid=False):
    """The app's requirements, line by line, plus what to do about each one."""
    print("-- what the app's kernels need --")
    print(f"  layers {layers}, hidden {hidden}, heads {heads}, kv {kv}, head_dim {head_dim}, ffn {ffn}"
          + (f", context {ctx}" if ctx else "") + (f", {quant}" if quant else ""))
    if rope_scaling:
        print(f"  rope scaling {rope_scaling}")
    print("  " + ("HYBRID (delta-rule layers): the 9B's qwen35 path" if hybrid else "dense (transformer)"))
    notes = []
    if head_dim not in (128, 256):
        notes.append(f"head_dim {head_dim}: no kernel set builds for it (128 = the dense family, 256 = qwen35)")
    else:
        notes.append(f"head_dim {head_dim} -> shaders/{'qwen3' if head_dim == 128 else 'qwen35'}.cl family")
    if not kv or not heads or heads % kv or heads // kv > 4:
        notes.append(f"heads/kv = {heads}/{kv}: chat/engine.c wants a whole ratio <= 4")
    else:
        notes.append(f"GQA {heads}/{kv} = {heads // kv} (fits)")
    notes.append("q_norm/k_norm present (the PMDL layout wants them)" if has_qkn else
                 "NO q/k norm: the dense layout must skip them, or the kernels need a variant")
    notes.append("output head separate (untied)" if not tied else "no output.weight: tied head (the embedding is the head)")
    if n_exp:
        notes.append(f"{n_exp} experts: the app's kernels have no routing")
    for n in notes:
        print(f"  - {n}")
    return notes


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

    a = f"{arch}."

    def mi(key, default=0):
        return int(m.get(a + key, default) or default)

    layers, hidden = mi("block_count"), mi("embedding_length")
    heads, kv = mi("attention.head_count"), mi("attention.head_count_kv") or mi("attention.head_count")
    klen = mi("attention.key_length") or (hidden // max(1, heads))
    has_ssm = any(k.endswith(("ssm_out.weight", "linear_attn.out_proj.weight", "time_mix_conv.weight",
                              "ssm_conv1d.weight")) for k in T)
    has_qkn = any(k.endswith(("attn_q_norm.weight", "attn_k_norm.weight")) for k in T)
    ropes = m.get(a + "rope.scaling.type")
    verdict(layers, hidden, heads, kv, klen, mi("feed_forward_length"), mi("context_length"),
            f"{ropes} x{m.get(a + 'rope.scaling.factor', '?')}" if ropes else "", has_qkn,
            "output.weight" not in T, mi("expert_count"), quant=T[next(iter(T))].type_name, hybrid=has_ssm)
    return n_param


def report_hf(repo, files):
    """A safetensors repository: config.json, and the tensor index when the weights are sharded."""
    cfg = get(URL.format(repo=repo, path="config.json"))
    print(f"== {repo} ==\n(no GGUF: config.json + the tensor index)")
    print("-- config.json --")
    for k, v in cfg.items():
        if k == "text_config" and isinstance(v, dict):
            print("  text_config:")
            for k2, v2 in v.items():
                print(f"    {k2} = {fmt_num(v2)}")
        elif k in DIM_KEYS or not isinstance(v, (dict, list)):
            print(f"  {k} = {fmt_num(v)}")
    c = cfg.get("text_config") or cfg
    names, total, dtypes = [], 0, {}
    shards = [p for p, _ in files if p.endswith(".safetensors")]
    for p in shards:
        if p.endswith(".index.json"):
            continue
        total += dict(files)[p]
    idx = [p for p, _ in files if p.endswith(".safetensors.index.json")]
    try:
        if idx:
            names = sorted(get(URL.format(repo=repo, path=idx[0]))["weight_map"])
            big = max(shards, key=lambda p: dict(files)[p]) if shards else None
        else:
            big = max(shards, key=lambda p: dict(files)[p]) if shards else None
        if big:
            st = st_tensors(repo, big)
            dtypes = {n: d for n, (d, _, _) in st.items()}
            if not names:
                names = sorted(st)
    except Exception as ex:      # noqa: BLE001
        print(f"  (tensor names not read: {ex.__class__.__name__}: {ex})")
    layers = int(c.get("num_hidden_layers") or 0)
    hidden = int(c.get("hidden_size") or 0)
    heads = int(c.get("num_attention_heads") or 0)
    kv = int(c.get("num_key_value_heads") or heads)
    klen = int(c.get("head_dim") or (hidden // heads if heads else 0))
    print(f"-- files -- {len(files)}: {', '.join(p for p, _ in files[:12])}"
          + (f", and {len(files) - 12} more" if len(files) > 12 else ""))
    print(f"-- weights: {len(shards)} file(s), {total / 2**30:.1f} GiB"
          + (f", dtypes {', '.join(sorted(set(dtypes.values())))}" if dtypes else "") + " --")
    if names:
        roles = {}
        for n in names:
            role = n.split(".", 3)[-1] if n.startswith("model.layers.") else n
            roles[role] = roles.get(role, 0) + 1
        print(f"-- tensors ({len(names)}) by role --")
        for role, n in sorted(roles.items()):
            print(f"  {role:<34} {n:>3}x  {dtypes.get(next(k for k in names if k.endswith(role)), '')}" )
        beyond = sorted({n.split(".")[2] for n in names
                         if n.startswith("model.layers.") and n.split(".")[2].isdigit()
                         and int(n.split(".")[2]) >= layers})
        if beyond:
            print(f"-- layers at or after {layers} (an MTP head or another stack): {beyond} --")
    tied = bool(c.get("tie_word_embeddings"))
    has_qkn = any("q_norm" in n for n in names) if names else bool(c.get("qk_norm"))
    n_exp = int(c.get("num_experts") or c.get("n_routed_experts") or 0)
    verdict(layers, hidden, heads, kv, klen, int(c.get("intermediate_size") or 0),
            int(c.get("max_position_embeddings") or 0),
            fmt_num(c.get("rope_scaling") or "") if c.get("rope_scaling") else "", has_qkn, tied, n_exp)


def find(what):
    hits = get(SEARCH.format(what=what))
    if not hits:
        print(f"-- nothing matches {what!r} --")
        return
    for h in hits:
        repo = h["modelId"]
        try:
            files = repo_files(repo)
        except SystemExit:
            continue
        ggufs = [(p, s) for p, s in files if p.lower().endswith(".gguf") and "mmproj" not in p.lower()]
        kind = (f"{len(ggufs)} gguf ({', '.join(f'{p} {s / 2**30:.1f}G' for p, s in ggufs[:6])})" if ggufs
                else "no gguf" + (" (safetensors)" if any(p.endswith(".safetensors") for p, _ in files) else ""))
        print(f"{repo:<52} {h.get('downloads', 0):>8} dl  {kind}")


def main():
    ap = argparse.ArgumentParser(description="What shape is a model on Hugging Face? (header and config only)")
    ap.add_argument("repos", nargs="*", help="owner/name, as on huggingface.co")
    ap.add_argument("--url", action="append", default=[], help="a GGUF's URL instead of a repository")
    ap.add_argument("--file", default="", help="only a .gguf whose name contains this (e.g. Q8_0)")
    ap.add_argument("--full", action="store_true", help="every tensor, not the shapes by role")
    ap.add_argument("--find", default="", help="search the model hub for this and list what it finds")
    ap.add_argument("--raw", nargs=2, action="append", default=[], metavar=("REPO", "PATH"),
                    help="print a small file of a repository as it is (a config script, a template)")
    args = ap.parse_args()
    for repo, path in args.raw:
        body = fetch(URL.format(repo=repo, path=path))
        print(f"== {repo}:{path} ({len(body)} bytes) ==")
        sys.stdout.write(body.decode("utf-8", "replace"))
        print()
    if args.find:
        find(args.find)
        return 0
    if not args.repos and not args.url:
        ap.error("give a repository (owner/name), --url or --find")
    failed = 0
    for repo in args.repos:
        try:
            files = repo_files(repo)
            hit = pick(files, args.file)
            print()
            if hit:
                path, size = hit
                report(repo, path, size, GGUF.open(URL.format(repo=repo, path=path)), args.full)
            elif any(p == "config.json" for p, _ in files):
                report_hf(repo, files)
            else:
                print(f"\n== {repo} ==\nFAILED: no GGUF and no config.json in {[p for p, _ in files]}")
                failed += 1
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
