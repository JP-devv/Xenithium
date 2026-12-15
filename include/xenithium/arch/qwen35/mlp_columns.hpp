// Xenithium · the dense MLP's intermediate columns per card in the qwen35 runtime (it also runs arch llama and flint).
//
// The MLP is split between the cards by intermediate column: a card holds gate's and up's rows and down's k columns of
// its span. ONE table of spans, in columns, is fixed per load (ModelOptions::mlp_columns: the serving backend sets it,
// a load given none takes the equal split) and every reader takes its card's part from that table through
// util::card_range: the dense store's plan (stamp_mlp_columns), Mlp's widths and buffers, the LoRA placement, the
// model's scratch sizes and the memory plan. Nothing else divides the intermediate size by the card count.
// Host only (no SYCL): the placement code, the memory plan and the host tests read the same functions.
#pragma once

#include <string>
#include <vector>

#include "xenithium/arch/qwen35/arch.hpp"
#include "xenithium/model/arch.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/util/card_spans.hpp"

namespace xenithium::arch::qwen35 {

// A card's span is whole groups of this many columns: one scale group of down's k (kernels::kW4Group), which is also
// whole 16-row tiles of gate and of up.
inline constexpr int kMlpColumnGroup = 128;

// The equal split: card c holds columns [I c / cards, I (c + 1) / cards). Throws std::invalid_argument when the
// intermediate size is not whole groups on every card.
[[nodiscard]] util::CardSpans mlp_even_columns(const Config &cfg, int cards);

// Throws std::invalid_argument naming the table and the fix unless `columns` holds one span per card of `cards` and
// the spans tile [0, cfg.inter) in whole groups.
void check_mlp_columns(const Config &cfg, const util::CardSpans &columns, int cards);

// The table a load runs: `given` checked for `cards`, or the equal split when none was given (cards 0).
[[nodiscard]] util::CardSpans mlp_columns_of(const Config &cfg, const util::CardSpans &given, int cards);

// "8704:8704": the cards' column counts in card order, for refusals and logs.
[[nodiscard]] std::string mlp_columns_text(const util::CardSpans &columns);

// Gives the table to every dense-MLP matrix of a dense plan that is split over the cards: gate (with up appended) by
// rows, down by columns.
void stamp_mlp_columns(std::vector<model::DenseSpec> &plan, const util::CardSpans &columns);

// The load's guard against a gate, up or down slice that names other columns than its card's span (a shape check
// cannot see it: every slice would still have the right size). Throws std::runtime_error naming the tensor and the two
// ranges (load::check_slices_follow over the plan's dense-MLP matrices).
void check_mlp_slices(const model::Checkpoint &ck, const std::vector<model::DenseSpec> &plan, const Config &cfg, const util::CardSpans &columns);

}  // namespace xenithium::arch::qwen35
