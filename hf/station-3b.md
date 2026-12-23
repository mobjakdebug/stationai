---
license: other
language:
  - en
  - zh
tags:
  - ps4
  - homebrew
  - playstation
  - quantized
  - 4-bit
  - turboquant
  - nanbeige
base_model: Nanbeige/Nanbeige4.3-3B
pipeline_tag: text-generation
---

# Station 3B

**Nanbeige4.3-3B, re-cut for a PlayStation 4's GPU.** Three files here — `model.idx`, `tokenizer.bin` and
`nanbeige-4.3-3b-dense.bin` — are what [Station AI 3B](https://github.com/mobjakdebug/garlicornith) loads: 2.02 GiB of
quantized weights and the index that says where every tensor sits. The tokenizer is included so the vocabulary can be
read next to the weights; the app carries its own copy.

This is **not** a GGUF and **not** a `transformers` checkpoint. It is the console's own layout, written by
`pc/dense_convert.py` for the kernels that read it (`shaders/dense_decoder.cl`).

## What the model is

| | |
| --- | --- |
| base | [Nanbeige/Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) (BF16 GGUF as the source) |
| blocks | 22, run **twice** — 44 passes that share the weights and keep a cache each (`n_loops 2`) |
| hidden / heads | 3072, 48 q heads and 8 kv heads of 128 (6 q heads a kv head) |
| RoPE | all 128 dimensions, theta 1.2e8 |
| feed-forward | 10752, SwiGLU |
| vocabulary | 166 107 tokens (SentencePiece-style BPE, metaspace `▁`, byte fallback), `<|im_start|>` 166100 |
| norms | RMS norm; **no** q/k norm, **no** output gate, untied head |
| parameters | 4.17 G |

The loops are the model's own design: the residual stream passes through `output_norm` and goes back into the first
block, which is what makes a 3B cost 44 layers of compute while reading 22 layers of weights.

## What the console gets

| | |
| --- | --- |
| weights | `nanbeige-4.3-3b-dense.bin`, 2 164 322 304 B (2.02 GiB) |
| layouts | q4s (4.5 bits) for attention and down, q3s (3.5 bits) for gate/up, f32 norms, q4row embeddings |
| KV cache | **TurboQuant 4-bit** (arXiv 2504.19874): a random-sign Hadamard rotation, then the nearest of 16 Lloyd-Max levels fitted for a head of 128 — 1 088 B per position per pass, **47.9 KB per token** for all 44 |
| context | blocks of 8192 positions, as many as the memory leaves |
| measured speed | expected ~2.4x the app's 9B (1.79 GiB of weights a token against 4.3 GiB) — **not yet measured on hardware** |

Context, with the weights resident:

| context | KV cache | total |
| --- | --- | --- |
| 8K | 392 MB | 2.2 GB |
| 16K | 785 MB | 2.6 GB |
| 24K | 1.18 GB | 3.0 GB |
| **32K** | 1.57 GB | **3.4 GB** |

## How to run it on a PS4

1. Install **Station AI 3B** (`IV0000-STAI00002_00-STATIONAI0000003`) from the release in the
   [app's repository](https://github.com/mobjakdebug/garlicornith/releases) — either the package with the weights
   inside, or the ~55 MB one that downloads them on the console.
2. Or, for the app-only package: start it, choose **Download a model**, and let it take `model.idx` and the weights
   from this repository (that is its default).
3. The app finds the model in `/app0/models` first, then in `/data/models`.

The 9B, the 3B and the 9B Swarm are separate apps with separate title ids; they install side by side.

## What is verified, and what is not

**Verified** (in the app's CI, on real files):

* the conversion, record by record: `pc/dense_convert.py check` compares 15 records against the BF16 GGUF source and
  finds 0 wrong — offsets, row counts and quantized bytes;
* the tokenizer against the model's own token list: 166 107 of 166 107 tokens, the same id by id, the same bytes;
  `tests/ptok_test.py` and `tests/tok_encode_test.c` hold the same encodings in Python and C;
* the app builds for the PS4 toolchain — `chat/assets_3b/kernels.bin` (123 GPU kernels) and the executable.

**Not verified**: tokens per second on a console, the 128-dim codebook's effect on answer quality (the codebook is
fitted, not calibrated, MSE 0.00931 at 4 bits), and the loop bookkeeping of a batched prompt. Those need a PS4.

## Where it comes from

* weights: [Nanbeige/Nanbeige4.3-3B-GGUF](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF), BF16;
* the loop semantics follow llama.cpp's `nanbeige` implementation (shared weights, per-pass KV, `output_norm`
  between passes unless `skip_loop_final_norm`);
* quantizers, kernels, cache and app: [mobjakdebug/garlicornith](https://github.com/mobjakdebug/garlicornith).

## Licence

The base model's licence applies to the weights — see
[Nanbeige/Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B). The converter, the kernels and the app are
MIT (their own repository). This repository only re-quantizes and re-packs the base model; it grants nothing the base
model does not.
