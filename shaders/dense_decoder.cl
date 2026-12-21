// A dense decoder for the PS4 GPU (GCN gfx701): a plain transformer -- GQA, RoPE, RMS norms, SwiGLU -- with no
// q/k norm and no output gate. This is Nanbeige4.3-3B: 48 q heads and 8 kv heads of 128 (6 heads a kv head, so
// GQ_MAX 8), RoPE on all 128 dims, weights in q4s/q3s, and the TurboQuant 4-bit cache at 128 dims (attn_tq.h) in
// blocks of MAX_SEQ positions, so the context follows the console's memory.
//
// The loop the model runs (22 blocks x 2 passes, each pass with its own cache, output_norm between the passes) is
// the engine's business (chat/engine.c, PMDN): these kernels see one pass at a time.

#define HEAD_DIM 128
#define ROPE_DIM 128
#define MAX_SEQ 8192
#define GQ_MAX 8            // 48 q heads / 8 kv heads = 6; the kernels hold up to 8
#define ATTN_NO_QK_NORM     // attn.h: no RMS norm on q and k (the norm weights are still in the call, unused)

#include "common.h"
#include "attn.h"
#include "attn_tq.h"        // TurboQuant cache (chat/engine.c tq)
#define SPEC_NO_DELTA      // no Gated DeltaNet here: the DeltaNet row / state kernels (DK, DV) are left out
#include "prefill.h"        // the prompt in batches (mm_q4i_rows, mm_q3i_rows, rmsnorm_rows, silu_mul_rows)
#include "spec.h"           // SWAR q4s/q3s products (matvec), quant_x8, sum_split

// Capability marker (chat/engine.c looks for the name): attn_tq.h here addresses the cache's blocks by their stride,
// so the context can be more than 8192 positions (engine_context_init). Never dispatched.
kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void tq_stride_v2(global uint* x, uint n) {
    if (n == 0xFFFFFFFFu) x[0] = 1;
}
