# Station 9B Swarm — SmolSwarm-9B

A second 9B for the same app, the same kernels and the same C code: SmolSwarm-9B is a `Qwen3_5ForConditionalGeneration`
whose GGUF says `general.architecture qwen35` — the architecture this app was built for (the shipped 9B is
Ornith-1.5-9B, a qwen35 too). So there is no new kernel here: what changes is the model, its index, and the name of
its weight file.

## The model, as its GGUF says

* 32 blocks, 24 of them Gated DeltaNet (`ssm_*` tensors) — full attention on 0, 3, 7, 11, 15, 19, 23, 27, 31,
  `full_mask` 0x88888888, the same layout as the shipped 9B;
* hidden 4096, 16 q heads and 4 kv heads of 256, RoPE on 64 of those dims (`rope.dimension_sections`
  [11, 11, 10, 0]), ffn 12288, vocab 248320 — Qwen3.5's own vocabulary, so `chat/assets/tokenizer.bin` and the
  lm_head's keep list are used as they are (the probe compares both: all 248070 kept tokens, all 247587 merges,
  the same rank order and the same ids as `chat/assets_9b/model.idx`);
* **no vision tower in the GGUF** (the HF repository has `model.visual.*` in its safetensors; the GGUF is the
  language model), and **no MTP head published** — so `--no-mtp`, no speculative decoding, and the app says so.

## Converted

`python pc/ornith_convert.py convert --file <SmolSwarm-9B-BF16.gguf> --name smolswarm-9b-q4s --mtp-name smolswarm-9b-mtp
--idx chat/assets_swarm --no-mtp` (the probe's `swarm` job does exactly this):

```
models/smolswarm-9b-q4s.bin   4 641 752 088 B   GPU part 3880 MiB + embedding rows + the ids
chat/assets_swarm/model.idx   11 312 B          PMQ5, 308 records, flags 7 (own head, embedding rows, vocab map)
```

| field | value |
| --- | --- |
| magic | `PMQ5` (the hybrid format: `chat/engine.c`, `shaders/qwen35.cl`) |
| layers / heads | 32, 16 q / 4 kv of 256, delta-net on 24 of them |
| vocab | 248320 rows, 248070 kept (the frequency-ordered keep list) |
| eos / eos2 | 248046 `<|im_end|>`, 248044 `<|endoftext|>` |
| extension | `n_kh 16, n_vh 32, dk 128, dv 128, rope_dim 64, full_mask 2290649224, im_start 248045, flags 7` |
| weights path | `/data/smolswarm-9b-q4s.bin` |

The TurboQuant cache (4-bit, 256-dim heads) is the 9B's, unchanged: ~64 KB per position per layer at 32 layers,
so the 8K block the 9B ships with costs the same 1.5 GiB and the context grows with the memory the same way.

## The app

`python build_chat.py --swarm` — **Station AI 9B Swarm**, `STAI00003`,
`IV0000-STAI00003_00-STATIONAI0000004`, assets = the 9B's kernels (`chat/assets_9b/kernels.bin`) + its own
`chat/assets_swarm/model.idx`; `-DGARLIC_SWARM` gives the downloader `officialmobai/station-9b-swarm` as its
repository. The 9B, the 3B and Swarm install side by side (three title ids, three content ids).

## What is verified

* the conversion ran on the real BF16 GGUF (17 GiB, 427 tensors) and wrote the sizes above — CI run in `probe.yml`,
  the `swarm` job;
* the tokenizer: the GGUF's own token list against `chat/assets/tokenizer.bin`, token by token (the job fails if they
  differ, and it did not);
* the app compiles for `--swarm` (`build.yml`, step "compile the 9B Swarm").

## What is not

* tokens per second, and the 4-bit cache's effect on this model's answers: they are the shipped 9B's kernels and
  cache, so the numbers should be the shipped 9B's — which is the point of taking a model of the same architecture;
* tokens per second, again: the package the release carries was built in CI but nobody has installed it on a PS4.

## The release

`build.yml` grew a job for it (`which=swarm`), so the package builds like the other two:

* `station-9b-swarm-2.0.0-slim.pkg` -- the app on its own (40 MiB): it downloads the weights from
  `officialmobai/station-9b-swarm`;
* `station-9b-swarm-2.0.0-full.pkg`, 4 687 265 792 B (4.37 GiB) -- the app with the weights inside. GitHub stops at
  2 GiB an asset, so it goes up as `part00`, `part01`, `part02` (1900 MiB each) and you join them back with
  `cat station-9b-swarm-2.0.0-full.pkg.part* > station-9b-swarm-2.0.0-full.pkg`; `ci/attach_pkg.sh` does the splitting
  and writes the lines for the release notes.

The built package, as the release has it: 4 687 265 792 B, sha256 `b1602ab84afd488f70ebf54e6dbea5f6885dec3b8395fb9230aef0e4a3a3e7f0`;
the slim one 42 270 720 B, sha256 `4779e4f4673175686093ca2c7a5ab7c2aa4480f80ba12e73ac9a0e63288b599c`; the weights
`481e28e211c8211a06f0b2d1edbdf17996f4fe56278aa2efc5ee343c61599939`.

Its Hugging Face target is `officialmobai/station-9b-swarm` (`python pc/push_to_hf.py --model swarm`): `model.idx`,
`tokenizer.bin` and `smolswarm-9b-q4s.bin`, with the card in `hf/station-9b-swarm.md`.
