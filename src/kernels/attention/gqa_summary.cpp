// Xenithium · page summaries for the page-selected prefill (gqa_summary.hpp; design section 5).
//
// One summary per (physical page, kv head): the fp32 mean of the page's dequantized stored K / V over its 64
// tokens, quantized to int8 with an amax / 127 scale. The launch is one work-group per (physical page, kv
// head) of the requested token range; only invalid, complete pages are recomputed (a valid page is skipped;
// a page whose 64 tokens are not all inside the range is left for later). The ring's logical page maps through
// c.ring_pages (logical page % ring_pages), as the K / V writes do. Invalidation clears the page's valid mask
// word (one launch over the logical pages [page0, page1) of the slot's page table, mapped to physical pages).
#include "xenithium/kernels/attention/gqa_summary.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace xenithium::kernels {
namespace {

constexpr int kPage = kQsaPage;  // 64 tokens per KV page
using bf16 = gqa_bf16;

class GqaSummaryRangeK;
class GqaSummaryPageK;
class GqaSummaryInvalidateK;
class GqaSummaryInvalidatePhysK;

// One token's stored value of one kv head at dim d: int8 code x the token's scale, or bf16.
inline float stored(const uint8_t *kp, const float *ksp, bool i8, size_t tok, int d, int D) {
  if (i8) return static_cast<float>(reinterpret_cast<const int8_t *>(kp)[tok * D + d]) * ksp[tok];
  return static_cast<float>(reinterpret_cast<const bf16 *>(kp)[tok * D + d]);
}

// The per-launch values every summary kernel needs, by value.
struct SummaryJob {
  const uint8_t *k = nullptr, *v = nullptr;
  const float *ks = nullptr, *vs = nullptr;
  int hkv = 0, D = 0, page_stride = 0;
  bool i8 = true;  // qsa_kv_scaled(s.kv): int8 codes + scales (else bf16)
  int8_t *sk = nullptr, *sv = nullptr;
  float *sks = nullptr, *svs = nullptr;
  uint32_t *count = nullptr, *valid = nullptr;
};

// One physical page's summary of one kv head: the fp32 mean of its 64 stored tokens (a complete page),
// quantized to int8. One work-group of D items (item = dim).
inline void summarize_phys(const SummaryJob &j, int phys, int kvh, int d, sycl::group<1> grp) {
  const size_t ce = static_cast<size_t>(phys) * j.hkv + kvh;          // code entry
  const size_t se = static_cast<size_t>(phys) * j.page_stride + kvh;  // scale / count entry
  int8_t *kc = j.sk + ce * j.D, *vc = j.sv + ce * j.D;
  float sk = 0.f, sv = 0.f;
  for (int t = 0; t < kPage; ++t) {
    const size_t tok = (static_cast<size_t>(phys) * j.hkv + kvh) * kPage + static_cast<size_t>(t);
    sk += stored(j.k, j.ks, j.i8, tok, d, j.D);
    sv += stored(j.v, j.vs, j.i8, tok, d, j.D);
  }
  const float mk = sk / static_cast<float>(kPage), mv = sv / static_cast<float>(kPage);
  // amax over the D dims: a work-group reduction (D = 128 at Muse; D = 256 at the dense 27B)
  const float ak = sycl::reduce_over_group(grp, sycl::fabs(mk), sycl::maximum<float>());
  const float av = sycl::reduce_over_group(grp, sycl::fabs(mv), sycl::maximum<float>());
  const bool kz = !(ak > 0.f), vz = !(av > 0.f);
  const float ki = kz ? 0.f : 127.f / ak, vi = vz ? 0.f : 127.f / av;
  const float tk = sycl::rint(mk * ki), tv = sycl::rint(mv * vi);
  kc[d] = static_cast<int8_t>(kz ? 0.f : sycl::fmin(127.f, sycl::fmax(-127.f, tk)));
  vc[d] = static_cast<int8_t>(vz ? 0.f : sycl::fmin(127.f, sycl::fmax(-127.f, tv)));
  if (d == 0) {
    j.sks[se] = kz ? 0.f : ak / 127.f;
    j.svs[se] = vz ? 0.f : av / 127.f;
    j.count[se] = kPage;
  }
}

inline SummaryJob make_job(const GqaShape &s, const GqaCache &c, const GqaSummaryCache &sum) {
  return SummaryJob{.k = c.k, .v = c.v, .ks = c.ks, .vs = c.vs, .hkv = s.hkv(), .D = s.head_dim, .page_stride = sum.page_stride,
                    .i8 = qsa_kv_scaled(s.kv), .sk = sum.k, .sv = sum.v, .sks = sum.ks, .svs = sum.vs, .count = sum.count, .valid = sum.valid};
}

inline void mark_valid(uint32_t *valid, int phys, int kvh) {
  sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device>(valid[static_cast<size_t>(phys) * 4]).fetch_or(1u << kvh);
}

}  // namespace

sycl::event gqa_summary_range(sycl::queue &q, const GqaShape &s, const GqaCache &c, const GqaSummaryCache &sum, int t0, int t1) {
  if (!sum.ok()) throw std::invalid_argument("gqa_summary_range: the cache has no summary storage");
  if (t0 < 0 || t1 <= t0) throw std::invalid_argument("gqa_summary_range: token range");
  if (t1 > c.max_tokens) throw std::invalid_argument("gqa_summary_range: the range runs past the cache");
  if (!c.pages || c.slot_pages < 1) throw std::invalid_argument("gqa_summary_range: the cache has no page table");
  // complete pages inside [t0, t1): logical page p with p * 64 >= t0 and (p + 1) * 64 <= t1
  const int p_lo = (t0 + kPage - 1) / kPage, p_hi = t1 / kPage;  // [p_lo, p_hi)
  if (p_lo >= p_hi) return sycl::event{};
  const SummaryJob j = make_job(s, c, sum);
  const int D = j.D, hkv = j.hkv, ring = c.ring_pages;
  const int32_t *pages = c.pages;  // one sequence's table (slot 0)
  return q.parallel_for<GqaSummaryRangeK>(sycl::nd_range<1>(static_cast<size_t>(p_hi - p_lo) * hkv * D, D), [=](sycl::nd_item<1> it) {
    const int g = static_cast<int>(it.get_group(0)), d = static_cast<int>(it.get_local_id(0));
    const int kvh = g % hkv, lp = p_lo + g / hkv;
    const int page = ring ? (lp % ring) : lp;
    const int phys = pages[page];
    // invalid, complete page only: a valid bit already set skips the recompute
    if ((j.valid[static_cast<size_t>(phys) * 4] >> kvh) & 1u) return;
    summarize_phys(j, phys, kvh, d, it.get_group());
    sycl::group_barrier(it.get_group());
    if (d == 0) mark_valid(j.valid, phys, kvh);
  });
}

sycl::event gqa_summary_page(sycl::queue &q, const GqaShape &s, const GqaCache &c, const GqaSummaryCache &sum, int phys_page) {
  if (!sum.ok()) throw std::invalid_argument("gqa_summary_page: the cache has no summary storage");
  if (phys_page < 0 || phys_page >= sum.max_pages) throw std::invalid_argument("gqa_summary_page: physical page");
  const SummaryJob j = make_job(s, c, sum);
  const int D = j.D, hkv = j.hkv;
  return q.parallel_for<GqaSummaryPageK>(sycl::nd_range<1>(static_cast<size_t>(hkv) * D, D), [=](sycl::nd_item<1> it) {
    const int g = static_cast<int>(it.get_group(0)), d = static_cast<int>(it.get_local_id(0));
    summarize_phys(j, phys_page, g, d, it.get_group());
    sycl::group_barrier(it.get_group());
    if (d == 0) mark_valid(j.valid, phys_page, g);
  });
}

sycl::event gqa_summary_invalidate(sycl::queue &q, const GqaShape &s, const GqaCache &c, const GqaSummaryCache &sum, int page0, int page1) {
  if (!sum.ok()) throw std::invalid_argument("gqa_summary_invalidate: the cache has no summary storage");
  if (page0 < 0 || page1 <= page0) throw std::invalid_argument("gqa_summary_invalidate: page range");
  if (!c.pages || c.slot_pages < 1) throw std::invalid_argument("gqa_summary_invalidate: the cache has no page table");
  // A ring's logical pages wrap, so an overwrite can be one past the physical table.
  if (c.ring_pages <= 0 && page1 > c.slot_pages && page1 > c.max_tokens / kPage)
    throw std::invalid_argument("gqa_summary_invalidate: logical page past the table");
  (void)s;
  const int ring = c.ring_pages, n = page1 - page0;
  const int32_t *pages = c.pages;
  uint32_t *valid = sum.valid;
  return q.parallel_for<GqaSummaryInvalidateK>(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> id) {
    const int lp = page0 + static_cast<int>(id[0]);
    const int phys = pages[ring ? (lp % ring) : lp];
    valid[static_cast<size_t>(phys) * 4] = 0u;
  });
}

sycl::event gqa_summary_invalidate_phys(sycl::queue &q, const GqaShape &s, const GqaSummaryCache &sum, int phys_page) {
  (void)s;
  if (!sum.ok()) throw std::invalid_argument("gqa_summary_invalidate_phys: the cache has no summary storage");
  if (phys_page < 0 || phys_page >= sum.max_pages) throw std::invalid_argument("gqa_summary_invalidate_phys: physical page");
  uint32_t *valid = sum.valid;
  return q.parallel_for<GqaSummaryInvalidatePhysK>(sycl::range<1>(1), [=](sycl::id<1>) { valid[static_cast<size_t>(phys_page) * 4] = 0u; });
}

}  // namespace xenithium::kernels
