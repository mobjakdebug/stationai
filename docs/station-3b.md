# Station 3B — Nanbeige4.3-3B, fast and long

A second model for the app: a 3B that is ~2.5x quicker per token than the 9B and, with the TurboQuant cache at 128
dimensions, a context of 32K in the same 4.6 GB of GPU memory. This note is the state of that work: the weights are
converted and verified; the kernels and the engine come next.

## The model (as its own files say)

| | |
| --- | --- |
| repository | `Nanbeige/Nanbeige4.3-3B` (BF16 safetensors) and `Nanbeige/Nanbeige4.3-3B-GGUF` (BF16 GGUF, 7.8 GiB) |
| shape | 22 layers **x 2 loops** = 44 passes, hidden 3072, 48 q heads / 8 kv heads of 128, ffn 10752 |
| rope | over the whole head (128 of 128), theta 1.2e8, no scaling |
| norms | RMS on the attention and the MLP input; **no q/k norm**; no output gate; SwiGLU |
| head | its own matrix, 166144 rows (untied) |
| tokens | 166144, bos 166100, eos 166101 |
| declared context | 524288 |
| loops | the same 22 blocks run twice, **each pass with its own KV cache**, and `output_norm` applied to the residual stream between the passes (`skip_loop_final_norm` 0). llama.cpp's `src/models/nanbeige.cpp` is the reference. |

Parameters: 4.17 G in the file (embeddings and head included).

## Done: the converter (`pc/dense_convert.py`)

The 9B's converter is Qwen3.5's hybrid (three Gated DeltaNet layers per full-attention one). This one is for the
other kind of model — dense GQA + RoPE + SwiGLU, which is what most 2024-26 small models are — and reads the GGUF by
HTTP row ranges, so the 7.8 GiB file is never downloaded.

It writes, in the app's formats (`shaders/spec.h`):

```
models/nanbeige-4.3-3b-dense.bin   2 164 322 304 B (2.02 GiB)
    [GPU 1 790 MiB: final_norm, 22 x (attn_norm, mlp_norm, wqkv, wo, wgu, wdown), the whole lm_head]
    [206 MiB: 166144 embedding rows, q4row — the CPU reads one per token]
chat/assets_3b/model.idx           5 084 B, PMDN, 135 records
```

* every matrix `q4s`, gate/up `q3s` (3.5 bits: the biggest matrices in the format that fits the memory);
* the head is the **whole** vocabulary (166144 rows, 255 MiB) — a 3B can afford it, and no frequency list is needed;
* the norms are f32 already as `1 + w`, which is what the kernels add.

Verified on the real file: `check` re-quantises a 128-row tile of every matrix (and the whole gate/up, and four
embedding rows) from the source and compares it byte for byte — **15 records, 0 wrong**. The conversion takes 4
minutes; the whole job (probe, convert, check) 12.

The index format, PMDN = the 9B's PMDL header plus:

```
"<8I" after the header: n_loops, rope_dim, skip_loop_final_norm, lm_head rows padded, 0, 0, bos, flags
records, "<QQIIQI" each:  embed, final_norm, then per (physical) layer
                          attn_norm, mlp_norm, wqkv, wo, wgu, wdown, then lm_head
```

`wqkv` is `q | k | v` (8192 rows), `wgu` is `gate | up` (21504 rows) — one product each, as the 9B's are.

## Next: the kernels and the engine

**1. A dense kernel set (`shaders/dense.cl`)** — `chat.cl`'s matvec/rmsnorm/silu/sample kernels with the attention
of `attn.h`, and:

* `ATTN_NO_QK_NORM` (that macro exists in `attn.h` already: "for models without RMS norm on q and k (Llama)");
* `HEAD_DIM 128`, `ROPE_DIM 128`, `MAX_SEQ 8192`;
* `GQ_MAX 8` (48/8 = 6 heads share a kv head; the kernels go up to 4 today);
* TurboQuant at **128 dims**: `TQ_D` becomes `HEAD_DIM` (16 words of nibbles instead of 32), the 128-point
  Walsh-Hadamard in 64 threads (two 32-strides instead of four), and a level table re-derived for d = 128
  (`pc/turboquant.py` has `D = 256`; the Lloyd-Max levels of a coordinate of a random unit vector depend on d, and
  so do the sign words: 4 of them, not 8).

**2. The engine (`chat/engine.c`)** — a dense engine, separate from the Qwen3.5 hybrid one:

* **roles by offset, not by magic numbers**: `wqkv` at `b+2`, `wo` at `b+3`, `wgu` at `b+4`, `wdown` at `b+5`
  (the hybrid has 6 or 8 records per layer; a dense PMDN layer has 6);
* **loops**: 44 passes over 22 weight sets, pass `p` reading layer `(p % 22)`'s weights and writing cache `p`;
  between passes, `output_norm` on the residual stream;
* **no output gate** (the hybrid multiplies attention by `sigmoid(gate)`; this model has none);
* the prefill path (`shaders/prefill.h`) for the dense case: it exists for the hybrid only today.

**3. The tokenizer** — `tokenizer.bin` from the GGUF's own `tokenizer.ggml.tokens` / `merges` (166144 tokens,
byte-level BPE, `pre` = default) instead of Qwen3.5's.

**4. The app** — a third build of `build_chat.py` (`--3b`): its own title id and content id, `chat/assets_3b`,
`/data/nanbeige-4.3-3b-dense.bin` in the downloader's file list, its own HF repository for the weights.

## Memory, and what it buys

TurboQuant at 128 dims, 4 bits, 8 kv heads: 1088 B per position per layer, 44 layers = **47.9 KB per token**.

| context | KV | weights | total | inside 4.6 GB |
| --- | --- | --- | --- | --- |
| 8K | 392 MB | 1.79 GiB | 2.2 GB | yes |
| 16K | 785 MB | 1.79 GiB | 2.6 GB | yes |
| 24K | 1.18 GB | 1.79 GiB | 3.0 GB | yes |
| **32K** | 1.57 GB | 1.79 GiB | **3.4 GB** | yes, ~1.2 GB left |
| 40K | 1.96 GB | 1.79 GiB | 3.7 GB | tight |

For comparison the 9B reads 4.3 GiB of weights per token; this one 1.79 GiB — at the same efficiency that is
**2.4x the tokens per second**, and the whole model stays resident (no streaming), so the 32K context does not slow
it down until the cache itself starts to cost traffic.

## Risks

* **6 heads per kv head**: `GQ_MAX` 8 costs registers in `attn_part`; if occupancy drops, split a group over two
  waves instead.
* **44 caches**: the engine's per-layer allocation table must carry 44 entries (the 9B has 32) — fine, but the
  "lend a block to S3Gen" logic has to leave the second pass alone.
* **The level table at d = 128** is new mathematics for this app: a regression test against `pc/turboquant.py`'s
  `quantize`/`dequantize` on real heads is the gate before a package.
* **Loops in prefill**: batching the prompt is where the loop bookkeeping is easiest to get wrong; the check is a
  prompt of one token repeated 200 times and the same prompt token by token.
