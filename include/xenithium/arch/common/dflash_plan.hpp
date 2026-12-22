// Xenithium · host-side placement of a DFlash 2 / DSpine drafter's tensors (no SYCL).
// dflash_dense_plan is shared by the loader and the host tests: a bf16 `.weight` Linear keeps the
// existing path (int8 / bf16, or RTN int4 for q / o / gate | up / down at dense_bytes 4); a GPTQ
// int4 Linear (`.qweight` / `.scales` / `.qzeros`, sym, group 128, no act order: DFlashConfig::load checks the
// checkpoint's quantization_config) reuses the 27B body's layout (kept int4 where the drafter would RTN, otherwise
// dequantised to the dense precision).
#pragma once

#include <vector>

#include "xenithium/model/arch.hpp"
#include "xenithium/model/checkpoint.hpp"

namespace xenithium::arch {

// layers = DFlashConfig::layers; dspine = Kind::dspine (no convolution / selector).
// dense_bytes 1 = int8 per row, 2 = bf16, 4 = int4 by RTN (q, o, gate | up, down; the rest int8).
// kv_heads (DFlashConfig::kv_heads): with fewer kv heads than cards every card holds its kv head's K and V rows whole
// (dflash_card_kv_heads); 0 = the plain row split.
std::vector<model::DenseSpec> dflash_dense_plan(const model::Checkpoint &ck, int layers, int dense_bytes, bool dspine = false, int kv_heads = 0);

// The drafter's kv heads on a card: its share, or one that cards / kv_heads cards hold alike, each with its own q heads of
// it (Qwen4-35B-A3B's drafter on four cards: 16 q / 2 kv heads, 4 q heads and 1 kv head a card).
[[nodiscard]] constexpr int dflash_card_kv_heads(int kv_heads, int cards) { return kv_heads >= cards ? kv_heads / cards : 1; }
// The heads split so over `cards` cards: q heads evenly, whole kv heads per card or whole cards per kv head.
[[nodiscard]] constexpr bool dflash_heads_split(int q_heads, int kv_heads, int cards) {
  return q_heads % cards == 0 && (kv_heads % cards == 0 || (cards % kv_heads == 0 && q_heads / kv_heads % (cards / kv_heads) == 0));
}

// The first of the 128 special-token rows a draft vocabulary keeps: the target's first eos id rounded down to 64.
// Throws when the target names no eos.
[[nodiscard]] int64_t dflash_specials_row(const std::vector<int64_t> &eos);

// The target's lm_head rows a draft vocabulary keeps on the cards: ids [0, vocab) and the 128 rows from `specials`
// (the first eos rounded down to 64), split by rows; int4 rows from a GPTQ head (head_w4), an affine int4 head's own
// rows (arch flint), else int8 / bf16 by dense_bytes. Throws when the target has no such head.
model::DenseSpec dflash_head_spec(const model::Checkpoint &target, int64_t vocab, int64_t specials, bool head_w4, int dense_bytes);

// The rows of each drafter layer's KV ring per slot: the window plus a block's and a verify's rows (no slot read is
// rewritten in a pass), the target's widest step at least the 64-row shape's, in whole 128-row tiles.
[[nodiscard]] int dflash_ring_rows(int window, int step_rows);

}  // namespace xenithium::arch
