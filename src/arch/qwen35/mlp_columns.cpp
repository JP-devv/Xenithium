// Xenithium · the dense MLP's intermediate columns per card (arch/qwen35/mlp_columns.hpp).
#include "xenithium/arch/qwen35/mlp_columns.hpp"

#include <cstddef>
#include <stdexcept>

#include "xenithium/kernels/pack.hpp"
#include "xenithium/load/dense_layout.hpp"

namespace xenithium::arch::qwen35 {

static_assert(kMlpColumnGroup == kernels::kW4Group, "a card's MLP columns are whole scale groups of down's k");

namespace {

bool split_mlp_matrix(const model::DenseSpec &sp) {
  return sp.comp == model::Component::dense_mlp && (sp.split == model::DenseSpec::Split::rows || sp.split == model::DenseSpec::Split::cols);
}

}  // namespace

util::CardSpans mlp_even_columns(const Config &cfg, int cards) {
  if (cards < 1 || cards > util::kCardSpansMax || cfg.inter < 1 || cfg.inter % (cards * kMlpColumnGroup))
    throw std::invalid_argument("qwen35 mlp: intermediate size " + std::to_string(cfg.inter) + " does not split over " + std::to_string(cards) +
                                " card(s) in whole " + std::to_string(kMlpColumnGroup) + "-column groups");
  return util::even_card_spans(cfg.inter, kMlpColumnGroup, cards);
}

std::string mlp_columns_text(const util::CardSpans &columns) {
  std::string text;
  for (int c = 0; c < columns.cards; ++c) text += (c ? ":" : "") + std::to_string(columns[c].len);
  return text.empty() ? "(none)" : text;
}

void check_mlp_columns(const Config &cfg, const util::CardSpans &columns, int cards) {
  if (columns.cards != cards)
    throw std::invalid_argument("qwen35 mlp: the MLP's columns " + mlp_columns_text(columns) + " name " + std::to_string(columns.cards) + " card(s), the load runs on " +
                                std::to_string(cards) + " (ModelOptions::mlp_columns: mlp_even_columns for the load's cards, or none for the equal split)");
  if (!util::card_spans_tile(columns, cfg.inter, kMlpColumnGroup))
    throw std::invalid_argument("qwen35 mlp: the MLP's columns " + mlp_columns_text(columns) + " do not tile the intermediate size " + std::to_string(cfg.inter) +
                                " in whole " + std::to_string(kMlpColumnGroup) + "-column groups from column 0 (take spans that add up to it, each a multiple of " +
                                std::to_string(kMlpColumnGroup) + ")");
}

util::CardSpans mlp_columns_of(const Config &cfg, const util::CardSpans &given, int cards) {
  if (given.cards == 0) return mlp_even_columns(cfg, cards);
  check_mlp_columns(cfg, given, cards);
  return given;
}

void stamp_mlp_columns(std::vector<model::DenseSpec> &plan, const util::CardSpans &columns) {
  for (model::DenseSpec &sp : plan)
    if (split_mlp_matrix(sp)) sp.spans = columns;
}

void check_mlp_slices(const model::Checkpoint &ck, const std::vector<model::DenseSpec> &plan, const Config &cfg, const util::CardSpans &columns) {
  std::vector<size_t> mlp_specs;
  for (size_t i = 0; i < plan.size(); ++i)
    if (split_mlp_matrix(plan[i])) mlp_specs.push_back(i);
  load::check_slices_follow(plan, load::dense_slices(ck, plan, columns.cards), mlp_specs, columns, cfg.inter, kMlpColumnGroup);
}

}  // namespace xenithium::arch::qwen35
