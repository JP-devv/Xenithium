// Xenithium · the muse_glimmer arch's settings profile. The dense qwen35 runtime with the Muse head
// and vision tower, plus a DFlash 2 block drafter (no MTP layer).
#include "xenithium/arch/muse_glimmer/settings.hpp"

#include <algorithm>
#include <string>
#include <string_view>
#include <vector>

#include "xenithium/arch/qwen35/settings.hpp"

namespace xenithium::arch::muse_glimmer {

namespace st = settings;

namespace {

// The page-selected prefill on Muse: the many-row fa body at group 16 / head_dim 128, the int8 KV and the exact
// numerics or int8-fast (int8 q.k with P hi only); the summary walk runs with the summary setting on. The other
// arches' refusals stay in qwen35::refuse_dense27_features.
std::string_view muse_select_numerics(const st::View &v) { return v.get("XEN_KV") == "bf16" ? "exact" : "int8-fast"; }
bool muse_select_off_numerics(const st::View &v) {
  const std::string_view sel = v.get("XEN_PREFILL_SELECT"), attn = v.get("XEN_PREFILL_ATTN");
  if (sel.empty() || sel == "0") return false;
  return attn != "auto" && attn != "exact" && attn != muse_select_numerics(v);
}
std::string muse_select_text(const st::View &v) {
  return "page-selected prefill on Muse runs with XEN_PREFILL_ATTN auto, exact or " + std::string(muse_select_numerics(v)) + " on this KV (not " +
         std::string(v.get("XEN_PREFILL_ATTN")) + ")";
}
bool muse_select_kv(const st::View &v) {
  const std::string_view sel = v.get("XEN_PREFILL_SELECT");
  return !sel.empty() && sel != "0" && v.get("XEN_KV") != "int8" && v.get("XEN_KV") != "bf16";
}
bool muse_select_tp4(const st::View &v) {
  const std::string_view sel = v.get("XEN_PREFILL_SELECT");
  return !sel.empty() && sel != "0" && v.get("XEN_TP") == "4";
}
bool muse_select_body(const st::View &v) {
  const std::string_view sel = v.get("XEN_PREFILL_SELECT");
  return !sel.empty() && sel != "0" && v.get("XEN_PREFILL_ATTN") == "onednn";
}
bool muse_select_summary(const st::View &v) {
  const std::string_view sel = v.get("XEN_PREFILL_SELECT"), sum = v.get("XEN_PREFILL_SUMMARY");
  return !sel.empty() && sel != "0" && sum == "page" && v.get("XEN_KV") == "bf16";
}

}  // namespace

st::Profile settings_profile(const model::ModelConfig *) {
  st::Profile p = qwen35::runtime_profile({.arch = "muse_glimmer", .drafts = true});
  using C = st::Capability;
  p.has = {C::dense_runtime_cards, C::lm_head_formats, C::two_stage_head, C::dense_step, C::gqa_prefill, C::adapters, C::yarn,
           C::vision, C::block_drafter, C::drafter_switch, C::segment_rows, C::draft_scheduling, C::draft_trees,
           C::decode_numerics, C::int4_prefill_gemm, C::int4_prefill_numerics, C::onednn_prefill, C::page_select};
  p.reads.push_back("XEN_DRAFTER_INT4");  // the DFlash matrices run int4 on the W4A16 decode GEMMs
  qwen35::refuse_dense27_features(p);
  // one, two or four cards (TP4: each pair of cards holds one of the 2 kv heads whole)
  std::erase_if(p.narrow, [](const auto &n) { return n.key == "XEN_TP"; });
  // four cards replay the decode step graphs unless XEN_STEP_GRAPHS is 0 (qwen35 Model::step_graphs_wanted): their cap
  // and room apply there with it unset too
  for (st::Rule &r : p.rules)
    if (r.id == "step-graphs.needs-switch") {
      r.when = st::any_of({st::is("XEN_STEP_GRAPHS", "1"), st::is("XEN_GRAPHS", "0"), st::all_of({st::empty("XEN_STEP_GRAPHS"), st::is("XEN_TP", "4")})});
      r.why = "needs XEN_STEP_GRAPHS 1 (four cards: unless 0)";
    }
  // 32-row steps hold 16 streams, as on the 27B (llama and flint stop at 8: their steps hold 8 rows)
  std::erase_if(p.narrow, [](const auto &n) { return n.key == "XEN_SLOTS"; });
  p.narrow.push_back({.key = "XEN_SLOTS", .lo = 1, .hi = 16});
  // the decode attention numerics run on Muse's own group-16 head_dim 128 decode kernel (gqa.cpp attn_seg128)
  std::erase_if(p.refuses_unread, [](const st::Unread &r) { return r.key == "XEN_DECODE_ATTN"; });
  // XEN_PREFILL_SELECT now has a Muse full-layer implementation. Keep
  // XEN_ATTN_SELECT refused explicitly: page_select also makes the decode
  // setting readable, while decode still runs the dense Muse kernels.
  std::erase_if(p.refuses_unread, [](const st::Unread &r) { return r.key == "XEN_PREFILL_SELECT"; });
  // the int8 wire is shape-generic (the pair sums group 32 columns; hidden 6656 is a multiple)
  std::erase_if(p.narrow, [](const st::Narrow &n) { return n.key == "XEN_WIRE"; });
  // the W4A8 prefill GEMMs (oneDNN, wide or every matrix) are shape-generic: Muse's projections are aligned too
  std::erase_if(p.refuses_unread, [](const st::Unread &r) { return r.key == "XEN_PREFILL_GEMM"; });
  const st::Rule page_select_rules[] = {
      {.id = "page-select.muse-numerics", .kind = st::RuleKind::refuses, .keys = {"XEN_PREFILL_SELECT", "XEN_PREFILL_ATTN"},
       .custom = muse_select_off_numerics, .message = muse_select_text},
      {.id = "page-select.muse-kv", .kind = st::RuleKind::refuses, .keys = {"XEN_PREFILL_SELECT", "XEN_KV"}, .custom = muse_select_kv,
       .why = "page-selected prefill on Muse runs the int8 or bf16 KV"},
      {.id = "page-select.muse-tp4", .kind = st::RuleKind::refuses, .keys = {"XEN_PREFILL_SELECT", "XEN_TP"}, .custom = muse_select_tp4,
       .why = "page-selected prefill on Muse is built for two cards (group 16 per card); four cards read every page"},
      {.id = "page-select.muse-body", .kind = st::RuleKind::refuses, .keys = {"XEN_PREFILL_SELECT", "XEN_PREFILL_ATTN"},
       .custom = muse_select_body, .why = "page-selected prefill on Muse runs the many-row fa attention body (not oneDNN)"},
      {.id = "page-select.muse-summary", .kind = st::RuleKind::refuses, .keys = {"XEN_PREFILL_SUMMARY", "XEN_KV"}, .custom = muse_select_summary,
       .why = "page summaries run on the int8 KV with page-selected prefill"},
  };
  p.rules.insert(p.rules.begin(), std::begin(page_select_rules), std::end(page_select_rules));
  const st::Rule own[] = {
      {.id = "drafter.needs-block-drafter", .keys = {"XEN_DRAFTER"}, .when = st::set("XEN_DRAFTER_MODEL"),
       .why = "muse_glimmer has no MTP layer: needs a DFlash drafter (XEN_DRAFTER_MODEL)"},
      {.id = "mtp-depth.no-mtp-layer", .keys = {"XEN_MTP_DEPTH"}, .when = st::never(), .why = "no MTP layer"},
      {.id = "decode-select.dense-muse", .kind = st::RuleKind::refuses, .keys = {"XEN_ATTN_SELECT"},
       .when = st::all_of({st::set("XEN_ATTN_SELECT"), st::is_not("XEN_ATTN_SELECT", "0")}),
       .why = "page-selected decode attention is built for head_dim 256; Muse runs dense decode attention"},
  };
  p.rules.insert(p.rules.begin(), std::begin(own), std::end(own));
  return p;
}

}  // namespace xenithium::arch::muse_glimmer
