// Xenithium · a QSA layer's KV pages between two card layouts (qwen38's pipelined prefill, arch/qwen38/pipeline.cpp).
//
// A card that ran a layer whole holds both kv heads and every token of a page; with the KV split by tokens an attention
// card holds one kv head's every other token (qsa.hpp, QsaKvSplit::tokens). kv_stage_gather packs what one such card
// stores of `pages` pages into one buffer, a copy takes it across, and kv_stage_scatter puts it on the card's own pages.
// Plain word copies: the stored codes and scales are the same in both layouts, row for row.
#pragma once

#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>

#include "xenithium/kernels/attention/qsa.hpp"

namespace xenithium::kernels {

// The buffer's bytes for `pages` pages of card layout `to` (kv_ways() 2): K | V | V scales | K scales | index keys.
size_t kv_stage_bytes(const QsaShape &to, int pages);
// from: the whole layout (kv_ways() 1, both kv heads), its pages [page0, page0 + pages) at the same physical numbers.
sycl::event kv_stage_gather(sycl::queue &q, const QsaShape &from, const QsaCache &src, const QsaShape &to, int page0, int pages, void *buf);
// The buffer's pages onto logical pages [page0, page0 + pages) of `slot` (dst.pages, the card's page table).
sycl::event kv_stage_scatter(sycl::queue &q, const QsaShape &to, const QsaCache &dst, int slot, int page0, int pages, const void *buf);

}  // namespace xenithium::kernels
