#include "xenithium/kernels/drafter/mtp.hpp"

#include <functional>
#include <stdexcept>

#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/util/env.hpp"

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
constexpr int kFrontItems = 256;
// The low-level norm: kNormParts one-thread items per (row, input), each kNormCols values a load
constexpr int kNormParts = 40;
constexpr int kNormCols = 64;
constexpr int kNormSlots = 64;  // SLM sum slots (>= kNormParts)
class MtpFrontNorm;
class MtpFrontNormParts;
class MtpFrontAdd;

}  // namespace

sycl::event mtp_front_norm(sycl::queue &q, int H, int S, int rows, const mtp_bf16 *e, const mtp_bf16 *h, const mtp_bf16 *norm_e,
                           const mtp_bf16 *norm_h, float eps, mtp_bf16 *en, mtp_bf16 *hn) {
  if (rows < 1 || H <= 0 || S <= 0) throw std::invalid_argument("mtp_front_norm: shape");
  static const bool reg = util::env_int_or("XEN_MTP_NORM_REG", 1) != 0;  // 0: the SIMT norm below
  if (reg && H % (kNormParts * kNormCols) == 0) {
    // work-group 2 r: the embedding of row r; 2 r + 1: its hidden (all S * H values). Item i holds values
    // [i n / kNormParts, (i + 1) n / kNormParts): its sum of squares to SLM, a barrier, then the scaled values.
    const int pe = H / kNormParts, ph = S * H / kNormParts;
    const float inv_e = 1.f / static_cast<float>(H), inv_h = 1.f / static_cast<float>(S * H);
    return q.parallel_for<MtpFrontNormParts>(sycl::nd_range<1>(static_cast<size_t>(rows) * 2 * kNormParts, kNormParts), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      esimd::slm_init<kNormSlots * 4>();
      const int g = static_cast<int>(it.get_group(0)), row = g / 2, i = static_cast<int>(it.get_local_id(0));
      const bool hid = g & 1;
      const int per = hid ? ph : pe;
      const size_t off = (hid ? static_cast<size_t>(row) * S * H : static_cast<size_t>(row) * H) + static_cast<size_t>(i) * per;
      const mtp_bf16 *x = (hid ? h : e) + off;
      const mtp_bf16 *w = (hid ? norm_h : norm_e) + static_cast<size_t>(i) * per;
      mtp_bf16 *out = (hid ? hn : en) + off;
      esimd::simd<float, kNormCols> acc(0.f);
      for (int j = 0; j < per; j += kNormCols) {
        const esimd::simd<float, kNormCols> v = esimd::block_load<mtp_bf16, kNormCols>(x + j);
        acc += v * v;
      }
      esimd::slm_scalar_store<float>(static_cast<uint32_t>(i) * 4, esimd::reduce<float>(acc, std::plus<>()));
      if (i == 0)
        for (int z = kNormParts; z < kNormSlots; ++z) esimd::slm_scalar_store<float>(static_cast<uint32_t>(z) * 4, 0.f);
      esimd::barrier();
      const esimd::simd<float, kNormSlots> ss = esimd::slm_block_load<float, kNormSlots>(0);
      const float m = esimd::reduce<float>(ss, std::plus<>()) * (hid ? inv_h : inv_e) + eps;
      const float rr = esimd::div_ieee(esimd::simd<float, 1>(1.f), esimd::sqrt_ieee(esimd::simd<float, 1>(m)))[0];
      for (int j = 0; j < per; j += kNormCols) {
        const esimd::simd<float, kNormCols> v = esimd::block_load<mtp_bf16, kNormCols>(x + j);
        const esimd::simd<float, kNormCols> wv = esimd::block_load<mtp_bf16, kNormCols>(w + j);
        const esimd::simd<float, kNormCols> y = v * rr;
        const esimd::simd<mtp_bf16, kNormCols> o = y * wv + y;  // (1 + w)
        esimd::block_store<mtp_bf16, kNormCols>(out + j, o);
      }
    });
  }
  // work-group 2 r: the embedding of row r; 2 r + 1: the hidden of row r (all S * H values).
  return q.parallel_for<MtpFrontNorm>(sycl::nd_range<1>(static_cast<size_t>(rows) * 2 * kFrontItems, kFrontItems), [=](sycl::nd_item<1> it) {
    const int g = static_cast<int>(it.get_group(0)), row = g / 2, lid = static_cast<int>(it.get_local_id(0));
    const bool hid = g & 1;
    const int n = hid ? S * H : H;
    const mtp_bf16 *x = hid ? h + static_cast<size_t>(row) * S * H : e + static_cast<size_t>(row) * H;
    const mtp_bf16 *w = hid ? norm_h : norm_e;
    mtp_bf16 *out = hid ? hn + static_cast<size_t>(row) * S * H : en + static_cast<size_t>(row) * H;
    float ss = 0.f;
    for (int i = lid; i < n; i += kFrontItems) {
      const float v = static_cast<float>(x[i]);
      ss += v * v;
    }
    ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
    const float rr = 1.f / sycl::sqrt(ss / static_cast<float>(n) + eps);
    for (int i = lid; i < n; i += kFrontItems) {
      const float y = static_cast<float>(x[i]) * rr;
      out[i] = mtp_bf16(sycl::fma(y, static_cast<float>(w[i]), y));
    }
  });
}

sycl::event mtp_front_add(sycl::queue &q, int H, int S, int rows, const float *fe, const float *fh, mtp_bf16 *res) {
  if (rows < 1) throw std::invalid_argument("mtp_front_add: rows");
  return q.parallel_for<MtpFrontAdd>(sycl::range<1>(static_cast<size_t>(rows) * S * H), [=](sycl::id<1> id) {
    const size_t i = id[0];
    const int c = static_cast<int>(i % H), row = static_cast<int>(i / (static_cast<size_t>(S) * H));
    const float a = static_cast<float>(mtp_bf16(fe[static_cast<size_t>(row) * H + c]));
    const float b = static_cast<float>(mtp_bf16(fh[i]));
    res[i] = mtp_bf16(a + b);
  });
}

}  // namespace xenithium::kernels
