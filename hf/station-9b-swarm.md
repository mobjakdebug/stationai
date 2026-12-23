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
  - qwen3.5
  - smolswarm
base_model: HuggingFaceSwarms/SmolSwarm-9B
pipeline_tag: text-generation
---

# Station 9B Swarm

**SmolSwarm-9B, re-cut for a PlayStation 4's GPU.** Three files here — `model.idx`, `tokenizer.bin` and
`smolswarm-9b-q4s.bin` — are what [Station AI 9B Swarm](https://github.com/mobjakdebug/garlicornith) loads: 4.3 GiB of
quantized weights and the index that says where every tensor sits. The tokenizer is the one SmolSwarm shares with the
app's other 9B (Qwen3.5's vocabulary, 248 320 tokens), included so it can be read next to the weights; the app carries
its own copy.

This is **not** a GGUF and **not** a `transformers` checkpoint. It is the console's own layout, written by
`pc/ornith_convert.py` for the kernels that read it (`shaders/qwen35.cl`).

## Why this one was cheap to take

SmolSwarm-9B is a `Qwen3_5ForConditionalGeneration` whose GGUF says `general.architecture qwen35` — the same
architecture the app's 9B (Ornith-1.5-9B) is. So no new GPU kernel was needed: the kernels, the TurboQuant cache and
the C code are the 9B's, and what changes is the model, its index, and the name of its weight file.

## What the model is

| | | 
| --- | --- |
| base | [HuggingFaceSwarms/SmolSwarm-9B](https://huggingface.co/HuggingFaceSwarms/SmolSwarm-9B) (BF16 GGUF as the source) |
| blocks | 32, of which **24 are Gated DeltaNet** (`ssm_*`); full attention on 0, 3, 7, 11, 15, 19, 23, 27, 31 |
| hidden / heads | 4096, 16 q heads and 4 kv heads of 256 |
| RoPE | 64 of those dimensions (`rope.dimension_sections` [11, 11, 10, 0]) |
| feed-forward | 12288, SwiGLU |
| vocabulary | 248 320 tokens (Qwen3.5's own: `chat/assets/tokenizer.bin` serves it as it is), 248 070 kept |
| specials | `<\|im_start\|>` 248045, `<\|im_end\|>` 248046 (end of turn), `<\|endoftext\|>` 248044 |
| head | untied `output.weight` — kept, so the model keeps its own logits |
| vision, MTP | none in the GGUF (the HF repository's `model.visual.*` is not part of the language model); **no MTP head published**, so the app runs without speculative decoding and says so |

## What the console gets

| | | 
| --- | --- |
| weights | `smolswarm-9b-q4s.bin`, 4 641 752 088 B (4.32 GiB): the GPU part (3880 MiB) plus the embedding rows and the id tables |
| layout | `PMQ5`, the hybrid format — q4s attention and DeltaNet, q3s feed-forward, f32 norms, q4row embeddings |
| index | `model.idx`, 11 312 B, 308 records, flags 7 (own head, embedding rows, vocabulary map) |
| KV cache | **TurboQuant 4-bit** (arXiv 2504.19874) on the full-attention blocks, unchanged from the shipped 9B: a random-sign Hadamard rotation, then the nearest of 16 Lloyd–Max levels fitted for a head of 256 |
| context | 8K blocks of positions today, as many as the console's memory leaves |

## How to run it on a PS4

1. Install **Station AI 9B Swarm** (`IV0000-STAI00003_00-STATIONAI0000004`) from the release in the
   [app's repository](https://github.com/mobjakdebug/garlicornith/releases) — the package comes with the weights
   inside (in parts, since GitHub stops at 2 GiB an asset) or as a small one that downloads them.
2. Or, for the app-only package: start it, choose **Download a model**, and let it take `model.idx` and the weights
   from this repository (that is its default).
3. The app finds the model in `/app0/models` first, then in `/data/models`.

Station AI (the 9B), Station AI 3B and Station AI 9B Swarm are three separate apps with three title ids; they install
side by side.

## What is verified, and what is not

**Verified**, on the real files:

* the conversion ran on the real 17 GiB BF16 GGUF (427 tensors) and wrote the sizes above, in the probe workflow;
* the tokenizer: the GGUF's own token list against `chat/assets/tokenizer.bin`, token by token — all 248 070 kept
  tokens and all 247 587 merges, the same rank order and the same ids; the check fails the job if they differ, and it
  did not;
* the app compiles for `--swarm` and packages for the console's toolchain.

**Not verified**: tokens per second on a console, and the 4-bit cache's effect on this model's answers. They are the
shipped 9B's kernels and cache at the same block size, so the numbers should be the shipped 9B's — which is the point
of taking a model of the same architecture — but nobody has run this one on hardware yet.

## Where it comes from

* weights: [HuggingFaceSwarms/SmolSwarm-9B-GGUF](https://huggingface.co/HuggingFaceSwarms/SmolSwarm-9B-GGUF), BF16;
* the layout follows `pc/ornith_convert.py`, the converter written for Ornith-1.5-9B (a qwen35 too);
* quantizers, kernels, cache and app: [mobjakdebug/garlicornith](https://github.com/mobjakdebug/garlicornith).

## Licence

The base model's licence applies to the weights — see
[HuggingFaceSwarms/SmolSwarm-9B](https://huggingface.co/HuggingFaceSwarms/SmolSwarm-9B). The converter, the kernels
and the app are MIT (their own repository). This repository only re-quantizes and re-packs the base model; it grants
nothing the base model does not.
