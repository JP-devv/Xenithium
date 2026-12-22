// Xenithium · a QSA layer's KV pages between two card layouts (kv_stage.hpp)
#include "xenithium/kernels/attention/kv_stage.hpp"

#include <stdexcept>

namespace xenithium::kernels {

class KvStageGatherK;
class KvStageScatterK;

namespace {
using u32 = uint32_t;
// One page's words per part on a card of layout `s`
struct Words {
  size_t k = 0, v = 0, vs = 0, ks = 0, kc = 0;  // per page
  size_t kr = 0, vr = 0, vsr = 0;               // per token row (K scales: one)
  size_t total() const { return k + v + vs + ks + kc; }
};
Words words_of(const QsaShape &s) {
  Words w;
  w.k = qsa_page_kv_bytes(s) / 4, w.v = qsa_page_v_bytes(s) / 4;
  w.vs = qsa_page_vscale_floats(s), w.ks = qsa_page_scale_floats(s);
  w.kc = qsa_page_kc_elems() / 2;
  w.kr = static_cast<size_t>(kQsaDim) * s.kv_elem() / 4, w.vr = s.v_row_bytes() / 4, w.vsr = s.v_scale_bytes() / 4;
  return w;
}
void check(const QsaShape &to) {
  if (to.kv_ways() != 2 || to.hkv() != 1) throw std::invalid_argument("kv_stage: the attention cards hold one kv head's every other token (the KV split by tokens)");
}
template <int N>
inline void copy_words(u32 *dst, const u32 *src, size_t n) {
  size_t i = 0;
  for (; i + N <= n; i += N) *reinterpret_cast<sycl::vec<u32, N> *>(dst + i) = *reinterpret_cast<const sycl::vec<u32, N> *>(src + i);
  for (; i < n; ++i) dst[i] = src[i];
}
}  // namespace

size_t kv_stage_bytes(const QsaShape &to, int pages) { return words_of(to).total() * 4 * static_cast<size_t>(pages); }

sycl::event kv_stage_gather(sycl::queue &q, const QsaShape &from, const QsaCache &src, const QsaShape &to, int page0, int pages, void *buf) {
  check(to);
  if (from.kv_ways() != 1) throw std::invalid_argument("kv_stage_gather: the source holds whole pages");
  const Words w = words_of(to);
  const size_t P = static_cast<size_t>(pages), rows = static_cast<size_t>(to.page_tokens());
  auto *b = static_cast<u32 *>(buf);
  u32 *bk = b, *bv = bk + P * w.k, *bvs = bv + P * w.v, *bks = bvs + P * w.vs, *bkc = bks + P * w.ks;
  const auto *k = reinterpret_cast<const u32 *>(src.k), *v = reinterpret_cast<const u32 *>(src.v), *ks = reinterpret_cast<const u32 *>(src.ks),
             *vs = reinterpret_cast<const u32 *>(src.vs), *kc = reinterpret_cast<const u32 *>(src.kc);
  const size_t hkv = static_cast<size_t>(from.hkv()), ptok = static_cast<size_t>(from.page_tokens());
  const size_t head = static_cast<size_t>(to.kv0() - from.kv0()), side = static_cast<size_t>(to.kv_side()), p0 = static_cast<size_t>(page0);
  const size_t kcr = w.kc / rows;  // a page's index keys in as many pieces as it has rows
  return q.parallel_for<KvStageGatherK>(sycl::nd_range<1>(P * rows, rows), [=](sycl::nd_item<1> it) {
    const size_t g = it.get_global_id(0), p = g / rows, j = g % rows;
    const size_t from_row = ((p0 + p) * hkv + head) * ptok + 2 * j + side;
    copy_words<8>(bk + g * w.kr, k + from_row * w.kr, w.kr);
    copy_words<8>(bv + g * w.vr, v + from_row * w.vr, w.vr);
    copy_words<4>(bvs + g * w.vsr, vs + from_row * w.vsr, w.vsr);
    bks[g] = ks[from_row];
    copy_words<8>(bkc + p * w.kc + j * kcr, kc + (p0 + p) * w.kc + j * kcr, kcr);
  });
}

sycl::event kv_stage_scatter(sycl::queue &q, const QsaShape &to, const QsaCache &dst, int slot, int page0, int pages, const void *buf) {
  check(to);
  const Words w = words_of(to);
  const size_t P = static_cast<size_t>(pages), rows = static_cast<size_t>(to.page_tokens());
  const auto *b = static_cast<const u32 *>(buf);
  const u32 *bk = b, *bv = bk + P * w.k, *bvs = bv + P * w.v, *bks = bvs + P * w.vs, *bkc = bks + P * w.ks;
  auto *k = reinterpret_cast<u32 *>(dst.k), *v = reinterpret_cast<u32 *>(dst.v), *ks = reinterpret_cast<u32 *>(dst.ks), *vs = reinterpret_cast<u32 *>(dst.vs),
       *kc = reinterpret_cast<u32 *>(dst.kc);
  const int32_t *table = dst.pages + static_cast<size_t>(slot) * static_cast<size_t>(dst.slot_pages) + page0;
  const size_t kcr = w.kc / rows;
  return q.parallel_for<KvStageScatterK>(sycl::nd_range<1>(P * rows, rows), [=](sycl::nd_item<1> it) {
    const size_t g = it.get_global_id(0), p = g / rows, j = g % rows;
    const size_t phys = static_cast<size_t>(table[p]), row = phys * rows + j;
    copy_words<8>(k + row * w.kr, bk + g * w.kr, w.kr);
    copy_words<8>(v + row * w.vr, bv + g * w.vr, w.vr);
    copy_words<4>(vs + row * w.vsr, bvs + g * w.vsr, w.vsr);
    ks[row] = bks[g];
    copy_words<8>(kc + phys * w.kc + j * kcr, bkc + p * w.kc + j * kcr, kcr);
  });
}

}  // namespace xenithium::kernels
