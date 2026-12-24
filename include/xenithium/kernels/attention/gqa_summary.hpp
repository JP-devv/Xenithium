// Xenithium · page summaries for the page-selected prefill (gqa.hpp's page selection, design section 5).
//
// A page-selected prefill drops ~2/3 of the visible pages. To keep the information those pages carry, each
// *physical* KV page (per attention layer, per KV head) gets one int8 K summary and one int8 V summary: the
// fp32 mean of the page's dequantized stored K / V over its valid tokens, quantized with the per-summary
// amax / 127 scale. The summary is a page mean (not a learned projection) and the selector emits it as one
// synthetic token with score q . Kbar / sqrt(D) + log(count), value Vbar (gqa_sel.cpp / gqa_fa.cpp). Stored K
// is already post-norm / post-RoPE, so a summary K gets no further RoPE.
//
// Layout (keyed by physical page, beside the cache's bounds: shared pages and COW forks inherit a summary's
// lifetime; the page table maps logical page -> physical page). A physical page's row in each array is
// rounded up to 16 bytes (kv_copy_pages' item), so every array is a KvPageBuf set the model copies with the
// page (gqa_summary_page_bufs):
//
//   k, v       int8_t   [max_pages][hkv][D]      one page's K / V summary codes (D = head_dim), a page's row = hkv * D bytes
//   ks, vs     float    [max_pages][page_stride] per-summary fp32 scale (amax / 127; 0 if all zero), page_stride = round16(hkv * 4) / 4
//   count      uint32_t [max_pages][page_stride] valid tokens the summary averages (64 for a full page)
//   valid      uint32_t [max_pages][4]           bit mask over the page's hkv heads (bit h = valid), 16-byte rows
//
// Every array's row per physical page is rounded up to 16 bytes (kv_copy_pages' item): k / v rows are hkv * D
// (D = 128 -> 128 bytes, a multiple of 16), ks / vs / count rows are round16(hkv * 4) bytes (4 floats at
// hkv = 1), valid rows are 16 bytes (4 words). Entry index of a (page, kv head) in k / v / ks / vs / count =
// page * hkv + kvh (page_stride == hkv when hkv * 4 is already a multiple of 16; at hkv = 1 the float arrays'
// stride is 4 and their entry index is page * 4 + kvh).
//
// Bytes per physical page (all kv heads): 2 * round16(hkv * D) + 3 * round16(hkv * 4) + 16. At D = 128,
// hkv = 1 (Muse at TP2): 256 + 48 + 16 = 320 bytes per page; the 32,768-page pool of one card is 10,485,760
// bytes (10.0 MiB) per layer: 13 full layers 136,314,880 B (130.0 MiB), all 52 layers 545,259,520 B (520.0 MiB).
// gqa_summary_bytes is the exact total; gqa_summary_bind carves the arrays from one 16-byte-aligned base.
//
// Lifecycle (lazy, valid-bit / epoch): a K / V write marks a page's summaries invalid (gqa_summary_invalidate,
// called after prep_kv); gqa_summary_range recomputes only the invalid, *complete* pages (count == 64) of the
// token range [t0, t1) it is given and sets their valid bits. A partial page is not summarized until it is
// complete. Decode writes need no eager summary (the next selected prefill recomputes). A COW copy copies the
// summaries and valid bits with the page (gqa_summary_page_bufs feeds kv_page_bufs); a destination page
// without a valid summary is marked invalid and recomputed before use. A ring overwrite invalidates the
// page's summary with its bounds.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#if __has_include(<sycl/sycl.hpp>)
#include <sycl/sycl.hpp>
#include "xenithium/kernels/attention/gqa.hpp"
#else
#include <cstring>

#include "xenithium/kernels/attention/qsa_ref.hpp"

namespace xenithium::kernels {

enum class QsaKv : uint8_t { bf16, i8, i8v4 };
inline bool qsa_kv_scaled(QsaKv kv) { return kv != QsaKv::bf16; }

// Host-only BF16 storage with the same two-byte representation as the device type.
struct gqa_bf16 {
  uint16_t bits = 0;
  gqa_bf16() = default;
  gqa_bf16(float v) {
    uint32_t u;
    std::memcpy(&u, &v, sizeof(u));
    u += 0x7fffu + ((u >> 16) & 1u);
    bits = static_cast<uint16_t>(u >> 16);
  }
  operator float() const {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    float v;
    std::memcpy(&v, &u, sizeof(v));
    return v;
  }
};

// Keep this prefix identical to gqa.hpp's GqaShape: gqa_summary_ref.cpp is
// compiled by the host reference library, while its callers use the SYCL header.
struct GqaShape {
  int hidden = 0, q_heads = 0, kv_heads = 0;
  int cards = 1, card = 0;
  float eps = 1e-6f;
  QsaKv kv = QsaKv::i8;
  int head_dim = kQsaDim;
  int hq() const { return q_heads / cards; }
  int hkv() const { return kv_heads / cards; }
  int grp() const { return q_heads / kv_heads; }
};
struct GqaCache;

}  // namespace xenithium::kernels
#endif

#include "xenithium/kernels/attention/gqa_summary_types.hpp"
#include "xenithium/kernels/attention/kv_copy.hpp"

namespace xenithium::kernels {

// The 16-byte-rounded row bytes of one array for one physical page (kv_copy_pages' item).
inline size_t gqa_summary_kv_row(const GqaShape &s) { return static_cast<size_t>(s.hkv()) * s.head_dim; }  // k / v codes per page
inline size_t gqa_summary_sc_row(const GqaShape &s) { return static_cast<size_t>(s.hkv()) * 4; }           // one ks / vs / count row
inline size_t gqa_summary_round16(size_t b) { return (b + 15) / 16 * 16; }
// Entries (floats) per physical page in ks / vs / count: round16(hkv * 4) / 4. k / v: s.hkv() entries of D bytes.
inline int gqa_summary_page_stride(const GqaShape &s) { return static_cast<int>(gqa_summary_round16(gqa_summary_sc_row(s)) / 4); }
// The summary of one (physical page, kv head): its index into k / v (codes) and into ks / vs / count.
inline size_t gqa_summary_code_entry(const GqaSummaryCache &sum, int page, int kvh) {
  return static_cast<size_t>(page) * sum.hkv + kvh;
}
inline size_t gqa_summary_sc_entry(const GqaSummaryCache &sum, int page, int kvh) {
  return static_cast<size_t>(page) * sum.page_stride + kvh;
}
// A page's valid bit for one kv head: valid[page * 4] bit kvh (the valid array's page stride is 4 words = 16 B).
inline bool gqa_summary_valid_at(const GqaSummaryCache &sum, int page, int kvh) {
  return (sum.valid[static_cast<size_t>(page) * 4] >> kvh) & 1u;
}
// The per-array page strides (bytes per physical page), 16-byte multiples: k / v = hkv * D, ks / vs / count =
// round16(hkv * 4), valid = 16.
inline size_t gqa_summary_kv_page_bytes(const GqaShape &s) { return gqa_summary_round16(gqa_summary_kv_row(s)); }
inline size_t gqa_summary_sc_page_bytes(const GqaShape &s) { return gqa_summary_round16(gqa_summary_sc_row(s)); }
inline size_t gqa_summary_valid_page_bytes() { return 16; }
// Bytes per physical page (all kv heads): 2 * round16(hkv * D) + 3 * round16(hkv * 4) + 16.
inline size_t gqa_summary_page_bytes(const GqaShape &s) {
  return 2 * gqa_summary_kv_page_bytes(s) + 3 * gqa_summary_sc_page_bytes(s) + gqa_summary_valid_page_bytes();
}
// Total bytes of a cache of max_pages physical pages (one attention layer): max_pages * gqa_summary_page_bytes.
inline size_t gqa_summary_bytes(const GqaShape &s, int max_pages) {
  return static_cast<size_t>(max_pages) * gqa_summary_page_bytes(s);
}

// Carve a summary cache for `max_pages` physical pages from `base` (16-byte aligned, gqa_summary_bytes(s,
// max_pages) bytes, zeroed by the caller: no page valid). `out` holds the layout and the device pointers.
void gqa_summary_bind(const GqaShape &s, int max_pages, void *base, GqaSummaryCache &out);

// The summary buffers as KvPageBufs for kv_copy_pages (the COW / fork page copy), one buffer per array with
// its 16-byte page stride: k, v, ks, vs, count, valid. Empty when sum is not ok.
void gqa_summary_page_bufs(const GqaShape &s, const GqaSummaryCache &sum, std::vector<KvPageBuf> &out);

// Recompute the summaries of the invalid, complete pages intersecting the token range [t0, t1) (one
// sequence's positions; the page table is c.pages, logical page -> physical page; ring_pages maps logical
// page % ring_pages, a ring page summarizes the tokens of the logical page currently in it). One work-group
// per (page, kv head): fp32 mean of the dequantized stored K / V over the page's 64 tokens, then amax / 127
// int8 quantization; sets count = 64 and the page's valid bit. Only the complete pages of the range are
// touched (a page is complete in the range when t0 <= p*64 and (p+1)*64 <= t1); a page already valid is
// skipped. Returns the launch's event.
sycl::event gqa_summary_range(sycl::queue &q, const GqaShape &s, const GqaCache &c, const GqaSummaryCache &sum, int t0, int t1);

// Invalidate the summaries of the physical pages that logical pages [page0, page1) of the cache's page table
// (c.pages, the slot's table; a ring maps logical page % ring_pages) map to: one launch, clears the pages'
// valid mask words. Called after a K / V write (prep_kv), e.g. in gqa_rows: page0 = pos0 / 64, page1 =
// (pos0 + m - 1) / 64 + 1. A COW fork copies the valid bits instead and does not invalidate. A page that later
// gets K / V is recomputed by gqa_summary_range.
sycl::event gqa_summary_invalidate(sycl::queue &q, const GqaShape &s, const GqaCache &c, const GqaSummaryCache &sum, int page0, int page1);

// Invalidate one physical page's summary (all its kv heads): the ring-overwrite helper, or a caller that
// knows the physical page directly (not a logical page of a slot).
sycl::event gqa_summary_invalidate_phys(sycl::queue &q, const GqaShape &s, const GqaSummaryCache &sum, int phys_page);

// gqa_summary_range's recomputation of one physical page, regardless of its valid bit (tests / a caller that
// knows the page changed): the same kernel, forced. page = physical page; its 64 tokens must be written.
sycl::event gqa_summary_page(sycl::queue &q, const GqaShape &s, const GqaCache &c, const GqaSummaryCache &sum, int phys_page);

// Host reference of a summary (tests, gqa_summary_ref.cpp): the fp32 mean of the dequantized stored K / V of a
// page's tokens [0, n) (int8 codes x scale, or bf16), quantized to int8 with the amax / 127 rule. k_bar / v_bar:
// fp32 means (D floats), k_code / v_code: int8 codes (null: not needed), k_scale / v_scale: the scales. The
// stored K / V are as gqa.cpp's prep writes them (bf16: n * D values; int8: codes + a per-token scale), starting
// at the kv head's token (phys * hkv + kvh) * 64.
void gqa_summary_ref(const GqaShape &s, const uint8_t *k, const float *ks, const uint8_t *v, const float *vs, int n,
                     float *k_bar, float *v_bar, int8_t *k_code, int8_t *v_code, float &k_scale, float &v_scale);

}  // namespace xenithium::kernels
