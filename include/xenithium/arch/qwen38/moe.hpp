// Xenithium · qwen38 MoE weights per (card, layer) for kernels::moe_decode.
//
// Router: mlp.gate (512 rows) with mlp.shared_expert_gate appended (bf16, 528 rows padded).
// Shared expert: gate_proj with up_proj appended (int8, 1280 rows) and down_proj (int8). All
// replicated (dense plan). The expert blob tables are set separately: they come from wherever
// the experts live (ExpertStore, or a probe's own single-layer upload).
#pragma once

#include <vector>

#include "xenithium/arch/qwen38/arch.hpp"
#include "xenithium/arch/qwen38/experts.hpp"
#include "xenithium/kernels/moe/moe.hpp"
#include "xenithium/load/dense_store.hpp"

namespace xenithium::arch::qwen38 {

kernels::MoeBlobLayout moe_blob_layout(const ExpertLayout &lay);
// Every card's span of the routed experts' intermediate columns under expert TP on `cards` cards: the equal split
// (kernels::moe_even_spans). The arch's one resolver: whoever builds a load's options calls it once and carries the
// table in ModelOptions::expert_spans (the serving backend's model_options; a tool beside its own options). No shape,
// layout or size function calls it: they read the table they are handed.
[[nodiscard]] util::CardSpans expert_spans(const Config &cfg, int cards);
// The routed experts' blob on the card `shape` is for (MoeSet::shape_of) and its stride: the TP blob of the card's span
// (int4: kernels::moe_tp_layout; FP8, Config::fp8_experts: kernels::fp8_expert_layout, TP only) or the EP owner's full
// int4 blob.
kernels::MoeBlobLayout expert_card_layout(const Config &cfg, const kernels::MoeShape &shape, size_t *stride = nullptr);
// Every card's blob stride ([card], shape.cards entries): the bytes between two of its blobs. The cards' strides
// differ when their spans do, so whatever allocates, addresses, copies or hashes a card's blob takes that card's entry:
// the expert store, the load's hot fit and set-aside, the memory plan.
[[nodiscard]] std::vector<size_t> expert_card_strides(const Config &cfg, const kernels::MoeShape &shape);

struct MoeSet {
  kernels::MoeShape shape;                            // card = 0; use shape_of(c)
  std::vector<std::vector<kernels::MoeWeights>> w;    // [card][layer], blobs null
  kernels::MoeShape shape_of(int card) const {
    kernels::MoeShape s = shape;
    s.card = card;
    return s;
  }
  // The weights of shape.cards cards; each card's blob layout is the one of its span (expert_card_layout).
  static MoeSet from(const load::DenseStore &dense, const Config &cfg, const kernels::MoeShape &shape);
};

// The MoE's shape before the load's options (model_moe_shape adds the options), and the router's rows on the card:
// mlp.gate with the shared gate row appended, padded to whole dense row tiles. Under tp the shape carries `spans`, the
// load's table (ModelOptions::expert_spans): one span per card, or the call is refused.
[[nodiscard]] kernels::MoeShape moe_shape(const Config &cfg, int cards, bool tp, const util::CardSpans &spans = {});
[[nodiscard]] int moe_router_n(const Config &cfg);

}  // namespace xenithium::arch::qwen38
