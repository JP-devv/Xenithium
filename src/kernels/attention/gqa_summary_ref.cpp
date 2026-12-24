// Xenithium · host reference of the page summaries (gqa_summary.hpp): the layout bytes and the fp32 page mean
// + int8 quantization, without SYCL (host-only, precise floating point; the host gate links it through
// xenithium_pack). The device kernels are gqa_summary.cpp.
#include "xenithium/kernels/attention/gqa_summary.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace xenithium::kernels {
namespace {
using bf16 = gqa_bf16;

inline float stored(const uint8_t *kp, const float *ksp, bool i8, size_t tok, int d, int D) {
  if (i8) return static_cast<float>(reinterpret_cast<const int8_t *>(kp)[tok * D + d]) * ksp[tok];
  return static_cast<float>(reinterpret_cast<const bf16 *>(kp)[tok * D + d]);
}

inline void quantize(const float *mean, int D, int8_t *codes, float &scale) {
  float amax = 0.f;
  for (int d = 0; d < D; ++d) amax = std::max(amax, std::fabs(mean[d]));
  if (!(amax > 0.f)) {
    scale = 0.f;
    for (int d = 0; d < D; ++d) codes[d] = 0;
    return;
  }
  scale = amax / 127.f;
  const float inv = 127.f / amax;
  for (int d = 0; d < D; ++d) {
    const float t = std::rint(mean[d] * inv);
    codes[d] = static_cast<int8_t>(t > 127.f ? 127.f : (t < -127.f ? -127.f : t));
  }
}
}  // namespace


void gqa_summary_bind(const GqaShape &s, int max_pages, void *base, GqaSummaryCache &out) {
  if (!base || max_pages < 1 || s.head_dim < 1 || s.hkv() < 1) throw std::invalid_argument("gqa_summary_bind: base, pages and shape");
  if (reinterpret_cast<uintptr_t>(base) % 16) throw std::invalid_argument("gqa_summary_bind: the base must be 16-byte aligned");
  GqaSummaryCache c;
  c.hkv = s.hkv();
  c.dim = s.head_dim;
  c.max_pages = max_pages;
  c.page_stride = gqa_summary_page_stride(s);
  const size_t kv_page = gqa_summary_kv_page_bytes(s), sc_page = gqa_summary_sc_page_bytes(s), vd_page = gqa_summary_valid_page_bytes();
  uint8_t *p = static_cast<uint8_t *>(base);
  c.k = reinterpret_cast<int8_t *>(p);
  p += kv_page * static_cast<size_t>(max_pages);
  c.v = reinterpret_cast<int8_t *>(p);
  p += kv_page * static_cast<size_t>(max_pages);
  c.ks = reinterpret_cast<float *>(p);
  p += sc_page * static_cast<size_t>(max_pages);
  c.vs = reinterpret_cast<float *>(p);
  p += sc_page * static_cast<size_t>(max_pages);
  c.count = reinterpret_cast<uint32_t *>(p);
  p += sc_page * static_cast<size_t>(max_pages);
  c.valid = reinterpret_cast<uint32_t *>(p);
  p += vd_page * static_cast<size_t>(max_pages);
  if (static_cast<size_t>(p - static_cast<uint8_t *>(base)) != gqa_summary_bytes(s, max_pages))
    throw std::logic_error("gqa_summary_bind: the layout does not add up to gqa_summary_bytes");
  out = c;
}

void gqa_summary_page_bufs(const GqaShape &s, const GqaSummaryCache &sum, std::vector<KvPageBuf> &out) {
  if (!sum.ok()) return;
  const size_t kv = gqa_summary_kv_page_bytes(s), sc = gqa_summary_sc_page_bytes(s), vd = gqa_summary_valid_page_bytes();
  out.push_back({sum.k, kv});
  out.push_back({sum.v, kv});
  out.push_back({sum.ks, sc});
  out.push_back({sum.vs, sc});
  out.push_back({sum.count, sc});
  out.push_back({sum.valid, vd});
}

void gqa_summary_ref(const GqaShape &s, const uint8_t *k, const float *ks, const uint8_t *v, const float *vs, int n,
                     float *k_bar, float *v_bar, int8_t *k_code, int8_t *v_code, float &k_scale, float &v_scale) {
  const int D = s.head_dim;
  const bool i8 = qsa_kv_scaled(s.kv);
  if (n < 1 || n > kQsaPage) throw std::invalid_argument("gqa_summary_ref: n");
  for (int d = 0; d < D; ++d) k_bar[d] = v_bar[d] = 0.f;
  for (int t = 0; t < n; ++t)
    for (int d = 0; d < D; ++d) {
      k_bar[d] += stored(k, ks, i8, static_cast<size_t>(t), d, D);
      v_bar[d] += stored(v, vs, i8, static_cast<size_t>(t), d, D);
    }
  for (int d = 0; d < D; ++d) k_bar[d] /= static_cast<float>(n), v_bar[d] /= static_cast<float>(n);
  if (k_code) quantize(k_bar, D, k_code, k_scale);
  if (v_code) quantize(v_bar, D, v_code, v_scale);
}

}  // namespace xenithium::kernels
