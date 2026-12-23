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

## Done: the kernels and the engine

**The kernel set** (`shaders/dense_decoder.cl`, built into `chat/assets_3b/kernels.bin` by
`pc/export_kernels_3b.py` from `shaders/chat3b.cl` = dense decoder + Parakeet + T3 + S3Gen, 123 kernels):

* `HEAD_DIM 128`, `ROPE_DIM 128`, `MAX_SEQ 8192`, `ATTN_NO_QK_NORM`, `GQ_MAX 8` (48 q heads / 8 kv = 6, the
  kernels hold up to 8);
* `attn.h`'s `GQ_MAX` is a default now (`#ifndef`), and `attn_tq.h` is written for any head size: `TQ_D` is
  `HEAD_DIM`, a thread holds `TQ_D / 64` dimensions of a head (2 at 128, 4 at 256), the rotation does one stride in
  the thread at 128 and two at 256, the value pass reads `TQ_D / 4` ushorts of a (position, kv head), and the two
  waves a head of 128 does not fill carry value positions only. The 9B's inclusion is arithmetic-identical;
* `SPEC_NO_DELTA`: the Gated DeltaNet row / state kernels of `prefill.h` and `spec.h` belong to the hybrid decoder
  (`DK`, `DV`) and are left out; the batched prompt kernels are in;
* `tq_stride_v2` is the marker the engine looks for before it allows more than 8192 positions.

**The engine** (`chat/engine.c`, index format **PMDN**):

* the index's `"<8I"` extension: `n_loops`, `rope_dim`, `skip_loop_final_norm`, the lm_head's padding rows,
  `<|im_start|>`, `<|im_end|>`, `bos`, flags (bit 0 an lm_head of its own, bit 1 embedding rows in the file);
* **roles by offset**: `attn_norm`, `mlp_norm`, `wqkv`, `wo`, `wgu`, `wdown` at `layer_base + 0..5`, and
  `layer_base[i] = 2 + 6 * (i % 22)`; 44 passes, each with its own cache, `output_norm` on the residual stream
  between the passes (llama.cpp's `nanbeige.cpp` does the same, and `skip_loop_final_norm` turns it off);
* `FULL(e, i)` is 1 for every dense pass, the decode step and the batched prompt both take their records from the
  roles above, and prefill is on (it needs the matrix / norm / silu row kernels, not the DeltaNet ones);
* **context**: `context_alloc` sizes blocks of 8192 positions per layer — 44 of them, 392 MB each.

**The tokenizer** (`pc/ptok.py`, `chat/tokenizer.c`): Nanbeige's vocabulary is **not** Qwen's. It is a
SentencePiece-style BPE: `tokenizer.json` says `model.type BPE`, `byte_fallback true`, `unk <unk>`, and a
**Metaspace** pre-tokenizer (`replacement ▁`, `prepend_scheme first`, `split false`) — 166 107 tokens, 296 888
merges, 10 special. A space is written `▁` and the text starts with one; the starting symbols are the *characters*,
each looked up by its bytes; a character the vocabulary lacks becomes its bytes' `<0xNN>` tokens. The app's encoder
has a second, character-level path for that (`tokenizer.bin`'s byte table holds `0xFFFFFFFF` instead of 256 ids,
which is how it is recognised), and decoding turns `▁` back into a space and `<0xNN>` into its byte.
`<|im_start|>` is 166100 and `<|im_end|>` 166101 — in the index, and found by name in the tokenizer if an index
does not say.

**The app**: `python build_chat.py --3b` — Station AI 3B, `STAI00002`,
`IV0000-STAI00002_00-STATIONAI0000003`, `chat/assets_3b`, weights `/data/nanbeige-4.3-3b-dense.bin`, downloader
repository `officialmobai/station-3b`. The 9B and the 3B install side by side.

## What is verified, and what is not

* the conversion, record by record (`pc/dense_convert.py check`: 15 records, 0 wrong) and the whole app compiles for
  both builds (kernels.bin 131 and 123 kernels) — CI `build.yml`;
* the tokenizer: `tests/ptok_test.py` and `tests/tok_encode_test.c` hold the same ids in Python and C for both kinds
  of vocabulary; the file's tokens are compared with the GGUF's own list, id by id, in the probe run;
* **not yet on a console**: tokens per second, the 128-dim TurboQuant against `pc/turboquant.py`'s numbers, and the
  loop bookkeeping of a batched prompt (the check: one token repeated 200 times, prompt in batches against prompt
  token by token).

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

* **6 heads per kv head**: `GQ_MAX` 8 costs registers in `attn_part_tq` (`qd` 4 KB, `acc` 16 KB of LDS at 128),
  which the 9B's 8-wave version did at 256; if occupancy drops, split a group over two waves instead.
* **44 caches**: the engine's per-layer allocation table must carry 44 entries (the 9B has 32) — fine, but the
  "lend a block to S3Gen" logic has to leave the second pass alone.
* **The level table at d = 128** is new mathematics for this app (36 words, MSE 0.00931 at 4 bits): a regression
  test against `pc/turboquant.py`'s `quantize`/`dequantize` on real heads is the gate before a package.
* **Loops in prefill**: batching the prompt is where the loop bookkeeping is easiest to get wrong; the check is a
  prompt of one token repeated 200 times and the same prompt token by token.
