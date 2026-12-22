// Xenithium · the QSA prefill attention on integer XMX for the KV split by tokens as one launch over a call's rows
// (qsa_pf_xmx.hpp qsa_attn_pf_xmx_whole): two cards per kv head, int8 K and int8 or int4 V, 12 q heads per kv head
// (Flash-Next on four or five cards) or 8 (Qwen4-35B-A3B there).
//
// qsa_pf_xmx.cpp's qsa_attn_pf_xmx takes the same shape by batches of rows (QsaPfXmxSplit). This form runs every row of
// the call in one launch after every select (qsa.cpp qsa_rows' whole path), makes q's codes in the work-group (no q
// codes' launch or buffer), and codes P in 16 bits on int8-v4 (see below). At five cards with 8K chunks it reads a
// prompt about 2% faster than the batched form at any rows per launch (the attention phase of a chunk 120.5 against
// 131.1 ms on the cards; docs/qwen38-flash-next/five-cards.md, "After the merge with upstream"). XEN_QSA_XMX_WHOLE=0
// takes the batched form.
//
// Phases A (scores on s8 x s8 DPAS against q's 24-bit codes) and B (softmax) are qsa_pf_xmx.cpp's; phase C (P V) as
// below.

#include "attention/qsa_pf_xmx.hpp"

#include <cmath>
#include <functional>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/kernels/attention/vrot.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/kernels/comm/wire.hpp"
#include "comm/mailbox_esimd.hpp"

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;

constexpr int kD = kQsaDim;                          // 256
constexpr int kGrp = 32;                             // dims per DPAS K step / V scale
constexpr int kNGrp = kD / kGrp;                     // 8
constexpr int kDQ = 4;                               // items per work-group
constexpr int kDims = kD / kDQ;                      // 64 dims of o per item
constexpr int kNT = kDims / 16;                      // 16-dim P V tiles per item
constexpr int kStep = 16 * kDQ;                      // tokens per step
constexpr int kKDw = kD / 4;                         // 64 dwords of a token's K
constexpr int kVRow = kD / 2;                        // V code bytes per token
constexpr int kVDw = kDims / 8;                      // 8 dwords of an item's V quarter
constexpr int kScDw = kQsaV4Scales / 2;              // 4 dwords of bf16 V scale pairs per token
static_assert(kNGrp == kQsaV4Scales && kGrp == kQsaV4Group && kGrp == kVRotBlock, "a bf16 V scale and a rotated block per 32 dims");

// the bf16 scale of group g (two per dword: the even group in the low half) of each lane's dword, as fp32
template <int N>
inline esimd::simd<float, N> scale_of(esimd::simd<uint32_t, N> dw, int g) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, N> b = (g & 1) ? (dw & 0xFFFF0000u) : (dw << 16);
  return b.template bit_cast_view<float>();
}

// the 8 x 8 nibble transpose, lane-wise over 32 lanes: r(i) = t[32 i, 32 i + 32); r(i) nibble j -> r(j) nibble i
inline void nib_transpose8(esimd::simd<uint32_t, 256> &t) SYCL_ESIMD_FUNCTION {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const esimd::simd<uint32_t, 32> a = t.template select<32, 1>(32 * i), b = t.template select<32, 1>(32 * (i + 4));
    const esimd::simd<uint32_t, 32> x = ((a >> 16) ^ b) & 0x0000FFFFu;
    t.template select<32, 1>(32 * (i + 4)) = b ^ x;
    t.template select<32, 1>(32 * i) = a ^ (x << 16);
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = (k & 1) + (k & 2) * 2;  // 0, 1, 4, 5
    const esimd::simd<uint32_t, 32> a = t.template select<32, 1>(32 * i), b = t.template select<32, 1>(32 * (i + 2));
    const esimd::simd<uint32_t, 32> x = ((a >> 8) ^ b) & 0x00FF00FFu;
    t.template select<32, 1>(32 * (i + 2)) = b ^ x;
    t.template select<32, 1>(32 * i) = a ^ (x << 8);
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = 2 * k;  // 0, 2, 4, 6
    const esimd::simd<uint32_t, 32> a = t.template select<32, 1>(32 * i), b = t.template select<32, 1>(32 * (i + 1));
    const esimd::simd<uint32_t, 32> x = ((a >> 4) ^ b) & 0x0F0F0F0Fu;
    t.template select<32, 1>(32 * (i + 1)) = b ^ x;
    t.template select<32, 1>(32 * i) = a ^ (x << 4);
  }
}

// ---- the split by tokens (QsaShape::kv_ways() 2: two cards per kv head), int8 K, int8 or int4 V, 12 or 8 q heads ----
// A work-group = one row (the card's one kv head), four items over the card's half of the row's selection: the positions
// t with t % 2 == side in attn's SPLIT order (two of each selected block's four tokens, then the open block's), from the
// half pages. The 12 q heads (the pair's 6 + 6) run as 8 + 4 DPAS rows, 8 (4 + 4) as one 8-row call. q's codes are made in the work-group (one
// work-group per (row, kv head): the same as once per (row, kv head)). The row's final states go to the pair as attn's
// kWhole sends them: an own head's (o, max, sum) to pend, a partner's head's to its inbox slot (o unnormalized over this
// half; pair_combine follows).
//  int8 V (V4 false): one scale per token, so P' = P x the token's V scale is one 24-bit code per (head, token) for all
//   256 dims, made by the head's softmax item and staged in SLM; V's int8 codes become the s8 B operand by a 4 x 4 byte
//   transpose of four tokens' dwords.
//  int8-v4 (V4 true: V rotated per 32-dim block, int4 codes, a bf16 scale per (token, 32 dims)): P' = P x the V scale
//   differs per 32-dim group, so its codes are made per (head, group) by the item that owns the group. To keep that
//   cheap the softmax item stages each head's P already normalised per 32-token half (P 65535 / the half's largest P)
//   and the item scales a group's 32 V scales by their largest once: a code is rne(the two's product), 16 bits (bytes
//   hi | lo) against the half's largest P x the group's largest scale. 16 bits are what int4 V can use: a token's
//   rounding is <= 2^-17 of the half's bound, far under bf16's step of the output and under V's own 4-bit codes, and
//   (hi . v << 8) + lo . v fits int32 exactly (< 2^24: one fp32 conversion). V's nibbles are the s4 operand of u8 x s4
//   DPAS (the 8-head form's nibble transpose): four DPAS per 16-dim tile and 32 tokens where int8 V takes six, on half
//   the V bytes. o stays in the rotated basis: pair_combine rotates the pair's sum back (qsa.cpp, VROT), as after
//   attn's kWhole.

template <bool V4, int G>
class QsaPfXmxWholeK;

// the pair's mailbox slot of (parity, row, own head h of hq), words (qsa.cpp's pair_slot)
inline size_t sp_pair_slot(int parity, int rows_max, int row, int hq, int h) {
  return ((static_cast<size_t>(parity) * rows_max + row) * hq + h) * kQsaPairWords;
}

template <bool V4, int G>
sycl::event attend_split(sycl::queue &q, int rows, int side, const QsaCache &c, const int32_t *rec, int rstride, int seg_rows, const int32_t *sel,
                         const int32_t *sel_n, const qsa_bf16 *qrows, float *pend, uint32_t *peer_inbox, int pair_rows, int pair_parity) {
  // (these shadow the 8-head form's names)
  constexpr int kG = G;
  constexpr bool kRows4 = kG > 8;                   // heads 8 .. 11: a second, 4-row DPAS
  static_assert(kG == 12 || kG == 8, "8 + 4 DPAS rows, or 8");
  constexpr int kOwn = kG / 2;
  constexpr int kHPI = kG / kDQ;                    // 3 (2) heads per item (q codes, softmax, P codes)
  constexpr int kQcPart = kNGrp * kG * kGrp;        // 3,072: one digit of q's codes [group 8][head 12][32] int8
  constexpr int kTsOff = 0;                         // token slots [2 parities][64]
  constexpr int kVsOff = kTsOff + 2 * kStep * 4;    // int8 V: the tokens' V scales [2 parities][64]
  constexpr int kScOff = kVsOff + (V4 ? 0 : 2 * kStep * 4);  // scores [12][64]
  constexpr int kAlOff = kScOff + kG * kStep * 4;   // o's rescale [16]
  constexpr int kShOff = kAlOff + 16 * 4;           // the P codes' unit [2 halves][16]: int8 V S / 2^24, int8-v4 the half's largest P / 65535
  constexpr int kDgPart = kG * 32;                  // 384: one digit of a half's P codes [head 12][32 tokens]
  constexpr int kDgOff = kShOff + 2 * 16 * 4;       // int8 V: P codes [2 halves][3 digits][384] u8
  constexpr int kPOff = kDgOff;                     // int8-v4: P [12][64] fp32 instead, normalised per 32-token half
  constexpr int kQcOff = kDgOff + (V4 ? kG * kStep * 4 : 2 * 3 * kDgPart);  // q's codes [3 digits][3,072]
  constexpr int kQsOff = kQcOff + 3 * kQcPart;      // q scales [16]
  constexpr int kSlm = kQsOff + 16 * 4;
  static_assert(kDgOff % 16 == 0 && kQcOff % 16 == 0 && kQsOff % 16 == 0 && kSlm <= 65536, "SLM blocks on 16-byte bounds");
  static_assert(kG == kDQ * kHPI && kNT == 4, "whole heads per item, four 16-dim tiles per item");
  [[maybe_unused]] constexpr float kV4Code = 65535.f;  // int8-v4: the largest P code
  const uint32_t *kp = reinterpret_cast<const uint32_t *>(c.k);
  const uint8_t *vp = c.v;
  const float *ksp = c.ks, *vsp = c.vs;
  [[maybe_unused]] const uint32_t *vsp4 = reinterpret_cast<const uint32_t *>(c.vs);  // int8-v4: bf16 scale pairs, kScDw dwords per token
  const int32_t *pages0 = c.pages;
  const int slot_pages = c.slot_pages;
  return q.parallel_for<QsaPfXmxWholeK<V4, G>>(
      sycl::nd_range<1>(static_cast<size_t>(rows) * kDQ, kDQ), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlm>();
        const int r = static_cast<int>(it.get_group(0)), dq = static_cast<int>(it.get_local_id(0)), d0 = dq * kDims;
        const SegRow srw = seg_row(rec, rstride, seg_rows, r);
        const int32_t *pages = pages0 + static_cast<size_t>(srw.slot) * slot_pages;
        const int p = srw.pos, nblk = (p + 1) / kQsaCompress;
        const bool every = nblk <= kQsaTopBlocks;
        const int nsel = every ? nblk : sel_n[r];
        const int tail = p + 1 - nblk * kQsaCompress;
        const int ntok = 2 * nsel + (tail - side + 1) / 2;  // 0: position 0 on side 1 (its empty states still go)
        const esimd::simd<int32_t, 16> lane(0, 1);
        float mrun[kHPI], lrun[kHPI];
#pragma unroll
        for (int hh = 0; hh < kHPI; ++hh) {
          mrun[hh] = -INFINITY;
          lrun[hh] = 0.f;
        }
        // [dim tile][head][16 columns]. int8 V: column 4 b + w = the tile's dim 4 w + b; int8-v4: tile 2 gg + tt's column
        // 4 jj + w = dim 32 gg + 8 w + 4 tt + jj of the item's (the 8-head form's phase C order)
        esimd::simd<float, kNT * kG * 16> o(0.f);
        if (ntok > 0) {
          // ---- q's codes of this item's three heads -> SLM (q_code_head's 24-bit codes) ----
#pragma unroll 1
          for (int hh = 0; hh < kHPI; ++hh) {
            const int h = kHPI * dq + hh;
            const esimd::simd<float, kD> qf = esimd::block_load<qsa_bf16, kD>(qrows + (static_cast<size_t>(r) * kG + h) * kD);
            const float am = esimd::hmax<float>(esimd::abs<float>(qf));
            const float s0 = am > 1e-30f ? am / 127.f : 1.f;
            const float s = sycl::bit_cast<float>((sycl::bit_cast<uint32_t>(s0) + 0x007FFFFFu) & 0x7F800000u);
            const esimd::simd<int32_t, kD> Q = esimd::rnde<float>(qf * (65536.f / s));
            const esimd::simd<int32_t, kD> lo = ((Q + 128) & 255) - 128;
            const esimd::simd<int32_t, kD> q1 = (Q - lo) >> 8;
            const esimd::simd<int32_t, kD> mid = ((q1 + 128) & 255) - 128;
            const esimd::simd<int32_t, kD> hi = (q1 - mid) >> 8;
            esimd::simd<int8_t, kD> digit[3];
            digit[0] = hi;
            digit[1] = mid;
            digit[2] = lo;
#pragma unroll
            for (int pt = 0; pt < 3; ++pt)
#pragma unroll
              for (int g = 0; g < kNGrp; ++g) {
                esimd::simd<int8_t, kGrp> cg = digit[pt].template select<kGrp, 1>(g * kGrp);
                esimd::slm_block_store<uint32_t, kGrp / 4>(kQcOff + pt * kQcPart + (g * kG + h) * kGrp, cg.template bit_cast_view<uint32_t>().read());
              }
            esimd::slm_scalar_store<float>(kQsOff + h * 4, s * (1.f / 1048576.f));  // s / 65536 / 16
          }
          // this item's 16 tokens of the step at t0: their slots in the half pages (tokens past ntok repeat the last)
          auto slots_at = [&](int t0) SYCL_ESIMD_FUNCTION {
            esimd::simd<int32_t, 16> lt = lane + (t0 + 16 * dq);
            lt.merge(esimd::simd<int32_t, 16>(ntok - 1), lt >= ntok);
            const esimd::simd<int32_t, 16> bi = lt >> 1;
            esimd::simd<int32_t, 16> blk;
            if (every) {
              blk = bi;
            } else {
              esimd::simd<int32_t, 16> bc = bi;
              bc.merge(esimd::simd<int32_t, 16>(nsel - 1 > 0 ? nsel - 1 : 0), bi >= nsel);
              blk = esimd::gather<int32_t, 16>(sel + static_cast<size_t>(r) * kQsaTopBlocks, esimd::simd<uint32_t, 16>(bc) * 4u);
            }
            esimd::simd<int32_t, 16> tok = blk * kQsaCompress + side + 2 * (lt & 1);
            tok.merge(nblk * kQsaCompress + side + 2 * (lt - 2 * nsel), lt >= 2 * nsel);
            const esimd::simd<uint32_t, 16> po = esimd::simd<uint32_t, 16>(tok / kQsaPage) * 4u;
            const esimd::simd<int32_t, 16> pg = esimd::gather<int32_t, 16>(pages, po);
            return esimd::simd<int32_t, 16>(pg * (kQsaPage / 2) + (tok % kQsaPage) / 2);
          };

          // ---- prologue: the first step's slots and V scales ----
          esimd::simd<int32_t, 16> slot = slots_at(0);
          esimd::simd<float, 16> kst = esimd::gather<float, 16>(ksp, esimd::simd<uint32_t, 16>(slot) * 4u);
          esimd::slm_block_store<int32_t, 16>(kTsOff + (16 * dq) * 4, slot);
          if constexpr (!V4) esimd::slm_block_store<float, 16>(kVsOff + (16 * dq) * 4, esimd::gather<float, 16>(vsp, esimd::simd<uint32_t, 16>(slot) * 4u));
          esimd::barrier();
          const esimd::simd<float, 16> qsc = esimd::slm_block_load<float, 16>(kQsOff);

#pragma unroll 1
          for (int t0 = 0, st = 0; t0 < ntok; t0 += kStep, ++st) {
            const int b = st & 1;
            esimd::simd<int32_t, 16> nslot;
            esimd::simd<float, 16> nkst;
            [[maybe_unused]] esimd::simd<float, 16> nvst;
            const bool more = t0 + kStep < ntok;
            if (more) {
              nslot = slots_at(t0 + kStep);
              const esimd::simd<uint32_t, 16> no = esimd::simd<uint32_t, 16>(nslot) * 4u;
              nkst = esimd::gather<float, 16>(ksp, no);
              if constexpr (!V4) nvst = esimd::gather<float, 16>(vsp, no);
            }

            // ---- A: scores of this item's 16 tokens, every head (8 + 4 rows) ----
            const int my0 = t0 + 16 * dq;
            esimd::simd<float, kG * 16> sc(-INFINITY);  // [head][token]
            if (my0 < ntok) {
              esimd::simd<int32_t, 128> ah(0), amd(0), alo(0);
              esimd::simd<int32_t, 64> bh(0), bmd(0), blo(0);
              const esimd::simd<uint32_t, 16> kofs = esimd::simd<uint32_t, 16>(slot) * static_cast<uint32_t>(kKDw * 4);
#pragma unroll
              for (int g = 0; g < kNGrp; ++g) {
                esimd::simd<uint32_t, 128> bd = esimd::gather<uint32_t, 128, 8>(kp + g * (kGrp / 4), kofs);
                const esimd::simd<int8_t, 512> bb = bd.template bit_cast_view<int8_t>();
                const int qo = kQcOff + g * kG * kGrp;
                esimd::simd<uint32_t, 64> a0 = esimd::slm_block_load<uint32_t, 64>(qo);
                esimd::simd<uint32_t, 64> a1 = esimd::slm_block_load<uint32_t, 64>(qo + kQcPart);
                esimd::simd<uint32_t, 64> a2 = esimd::slm_block_load<uint32_t, 64>(qo + 2 * kQcPart);
                ah = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, 128, 512, 256>(
                    ah, bb, esimd::simd<int8_t, 256>(a0.template bit_cast_view<int8_t>()));
                amd = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, 128, 512, 256>(
                    amd, bb, esimd::simd<int8_t, 256>(a1.template bit_cast_view<int8_t>()));
                alo = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, 128, 512, 256>(
                    alo, bb, esimd::simd<int8_t, 256>(a2.template bit_cast_view<int8_t>()));
                if constexpr (kRows4) {
                  esimd::simd<uint32_t, 32> c0 = esimd::slm_block_load<uint32_t, 32>(qo + 8 * kGrp);
                  esimd::simd<uint32_t, 32> c1 = esimd::slm_block_load<uint32_t, 32>(qo + kQcPart + 8 * kGrp);
                  esimd::simd<uint32_t, 32> c2 = esimd::slm_block_load<uint32_t, 32>(qo + 2 * kQcPart + 8 * kGrp);
                  bh = xmx::dpas<8, 4, int32_t, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, 64, 512, 128>(
                      bh, bb, esimd::simd<int8_t, 128>(c0.template bit_cast_view<int8_t>()));
                  bmd = xmx::dpas<8, 4, int32_t, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, 64, 512, 128>(
                      bmd, bb, esimd::simd<int8_t, 128>(c1.template bit_cast_view<int8_t>()));
                  blo = xmx::dpas<8, 4, int32_t, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, 64, 512, 128>(
                      blo, bb, esimd::simd<int8_t, 128>(c2.template bit_cast_view<int8_t>()));
                }
              }
              const esimd::simd<int32_t, 128> hm8 = (ah << 8) + amd;
              const esimd::simd<int32_t, 64> hm4 = (bh << 8) + bmd;
              esimd::simd<float, 128> f8 = esimd::simd<float, 128>(hm8) * 256.f + esimd::simd<float, 128>(alo);
              esimd::simd<float, 64> f4 = esimd::simd<float, 64>(hm4) * 256.f + esimd::simd<float, 64>(blo);
              const esimd::simd_mask<16> dead = (lane + my0) >= ntok;
#pragma unroll
              for (int h = 0; h < kG; ++h) {
                esimd::simd<float, 16> v;
                if (h < 8)
                  v = f8.template select<16, 1>(h * 16);
                else
                  v = f4.template select<16, 1>((h - 8) * 16);
                v = v * (kst * static_cast<float>(qsc[h]));
                v.merge(esimd::simd<float, 16>(-INFINITY), dead);
                sc.template select<16, 1>(h * 16) = v;
              }
            }
#pragma unroll
            for (int h = 0; h < kG; ++h) esimd::slm_block_store<float, 16>(kScOff + (h * kStep + 16 * dq) * 4, sc.template select<16, 1>(h * 16).read());
            esimd::barrier();
            // the next step's slots / V scales into parity b ^ 1 only now (another item may still have been in the previous
            // step's C, which read that parity, until this barrier)
            if (more) {
              esimd::slm_block_store<int32_t, 16>(kTsOff + ((b ^ 1) * kStep + 16 * dq) * 4, nslot);
              if constexpr (!V4) esimd::slm_block_store<float, 16>(kVsOff + ((b ^ 1) * kStep + 16 * dq) * 4, nvst);
            }

            // ---- B: this item's three heads over the step's 64 scores ----
            if constexpr (V4) {  // P normalised per 32-token half to SLM: the items make its codes per 32-dim group in C
#pragma unroll
              for (int hh = 0; hh < kHPI; ++hh) {
                const int h = kHPI * dq + hh;
                const esimd::simd<float, kStep> sv = esimd::slm_block_load<float, kStep>(kScOff + h * kStep * 4);
                const float mx = esimd::hmax<float>(sv), mo = mrun[hh];
                const float mn = mo > mx ? mo : mx;
                esimd::simd<float, 2> d2;
                d2[0] = mo - mn;
                d2[1] = 0.f;
                const esimd::simd<float, 2> e2 = esimd::exp(d2);
                esimd::simd<float, kStep> pv = esimd::exp(sv - mn);  // (dead tokens: exp(-inf) = 0)
                lrun[hh] = lrun[hh] * e2[0] + esimd::reduce<float>(pv, std::plus<>());
                mrun[hh] = mn;
                esimd::slm_scalar_store<float>(kAlOff + h * 4, e2[0]);
#pragma unroll
                for (int hf = 0; hf < 2; ++hf) {  // (a half without a P above 1e-30: codes 0)
                  esimd::simd<float, 32> ph = pv.template select<32, 1>(32 * hf);
                  const float mh = esimd::hmax<float>(ph);
                  const float mp = mh > 1e-30f ? mh : 1e-30f;
                  ph *= kV4Code / mp;
                  pv.template select<32, 1>(32 * hf) = ph;
                  esimd::slm_scalar_store<float>(kShOff + (hf * 16 + h) * 4, mp * (1.f / kV4Code));
                }
                esimd::slm_block_store<float, kStep>(kPOff + h * kStep * 4, pv);
              }
            } else {
              // int8 V: P' = P x the token's V scale as 24-bit codes per 32-token half (S = the power of two >= the half's
              // largest P')
              const esimd::simd<float, kStep> vs = esimd::slm_block_load<float, kStep>(kVsOff + b * kStep * 4);
#pragma unroll
              for (int hh = 0; hh < kHPI; ++hh) {
                const int h = kHPI * dq + hh;
                const esimd::simd<float, kStep> sv = esimd::slm_block_load<float, kStep>(kScOff + h * kStep * 4);
                const float mx = esimd::hmax<float>(sv), mo = mrun[hh];
                const float mn = mo > mx ? mo : mx;
                esimd::simd<float, 2> d2;
                d2[0] = mo - mn;
                d2[1] = 0.f;
                const esimd::simd<float, 2> e2 = esimd::exp(d2);
                const esimd::simd<float, kStep> pv = esimd::exp(sv - mn);  // (dead tokens: exp(-inf) = 0)
                lrun[hh] = lrun[hh] * e2[0] + esimd::reduce<float>(pv, std::plus<>());
                mrun[hh] = mn;
                esimd::slm_scalar_store<float>(kAlOff + h * 4, e2[0]);
                esimd::simd<float, kStep> pw = pv * vs;
#pragma unroll
                for (int hf = 0; hf < 2; ++hf) {
                  const esimd::simd<float, 32> ph = pw.template select<32, 1>(32 * hf);
                  const float mp = esimd::hmax<float>(ph);
                  uint32_t se = (sycl::bit_cast<uint32_t>(mp) + 0x007FFFFFu) & 0x7F800000u;
                  se = se < (27u << 23) ? (27u << 23) : se;
                  const float inv = sycl::bit_cast<float>((278u << 23) - se), shv = sycl::bit_cast<float>(se - (24u << 23));
                  esimd::simd<int32_t, 32> Q = esimd::rnde<float>(ph * inv);
                  Q = esimd::min<int32_t>(Q, esimd::simd<int32_t, 32>(16777215));
                  const esimd::simd<uint8_t, 32> dh = Q >> 16, dm = (Q >> 8) & 255, dl = Q & 255;
                  const int dg = kDgOff + hf * 3 * kDgPart + h * 32;
                  esimd::simd<uint8_t, 32> t_h = dh, t_m = dm, t_l = dl;
                  esimd::slm_block_store<uint32_t, 8>(dg, t_h.template bit_cast_view<uint32_t>().read());
                  esimd::slm_block_store<uint32_t, 8>(dg + kDgPart, t_m.template bit_cast_view<uint32_t>().read());
                  esimd::slm_block_store<uint32_t, 8>(dg + 2 * kDgPart, t_l.template bit_cast_view<uint32_t>().read());
                  esimd::slm_scalar_store<float>(kShOff + (hf * 16 + h) * 4, shv);
                }
              }
            }
            esimd::barrier();

            // ---- C: P V over this item's 64 dims, 32 tokens at a time ----
            const esimd::simd<float, 16> al = esimd::slm_block_load<float, 16>(kAlOff);
#pragma unroll
            for (int nt = 0; nt < kNT; ++nt)
#pragma unroll
              for (int h = 0; h < kG; ++h) o.template select<16, 1>((nt * kG + h) * 16) *= static_cast<float>(al[h]);
            if constexpr (V4) {
              // int8-v4: u8 P codes x s4 V codes. Per 32 tokens: the tokens' V scale pairs of this item's two 32-dim groups
              // (dword dq of a token's kScDw), V's 8 dwords of the item's 64 dims per token, nibble-transposed (r(j) lane
              // tq 8 + w = tokens 8 tq .. 8 tq + 7's nibbles of dim d0 + 8 w + j), then per group the heads' codes
#pragma unroll 1
              for (int c2 = 0; c2 < 2; ++c2) {
                if (t0 + 32 * c2 >= ntok) break;
                const esimd::simd<int32_t, 32> sl = esimd::slm_block_load<int32_t, 32>(kTsOff + (b * kStep + 32 * c2) * 4);
                const esimd::simd<uint32_t, 32> vsd =
                    esimd::gather<uint32_t, 32>(vsp4, (esimd::simd<uint32_t, 32>(sl) * static_cast<uint32_t>(kScDw) + static_cast<uint32_t>(dq)) * 4u);
                esimd::simd<uint32_t, 256> tv;
#pragma unroll
                for (int t = 0; t < 32; ++t)
                  tv.template select<kVDw, 1>(32 * (t % 8) + 8 * (t / 8)) =
                      esimd::block_load<uint32_t, kVDw>(reinterpret_cast<const uint32_t *>(vp + static_cast<size_t>(sl[t]) * kVRow + d0 / 2));
                nib_transpose8(tv);
#pragma unroll
                for (int gg = 0; gg < 2; ++gg) {
                  // the group's V scales against their largest (a group of zero scales: codes 0), then per head the 16-bit
                  // code of normalised P x scale, bytes hi | lo [head][token]
                  esimd::simd<float, 32> vsg = scale_of<32>(vsd, 2 * dq + gg);
                  const float mg = esimd::hmax<float>(vsg);
                  const float ms = mg > 1e-30f ? mg : 1e-30f;
                  vsg *= 1.f / ms;
                  const esimd::simd<float, 16> sh = esimd::slm_block_load<float, 16>(kShOff + c2 * 16 * 4) * ms;  // a code's unit per head
                  esimd::simd<uint8_t, kG * 32> ahi, alo;
#pragma unroll
                  for (int h = 0; h < kG; ++h) {
                    // normalised P <= 65535 and scale <= 1: the product rounds to <= 65535 (no clamp); its two bytes by
                    // strided moves of the 16-bit code
                    esimd::simd<uint16_t, 32> Q = esimd::rnde<float>(esimd::slm_block_load<float, 32>(kPOff + (h * kStep + 32 * c2) * 4) * vsg);
                    auto qb = Q.template bit_cast_view<uint8_t>();
                    ahi.template select<32, 1>(h * 32) = qb.template select<32, 2>(1);
                    alo.template select<32, 1>(h * 32) = qb.template select<32, 2>(0);
                  }
                  const esimd::simd<uint8_t, 256> a8h = ahi.template select<256, 1>(0), a8l = alo.template select<256, 1>(0);
                  esimd::simd<uint8_t, 128> a4h, a4l;
                  if constexpr (kRows4) {
                    a4h = ahi.template select<128, 1>(256);
                    a4l = alo.template select<128, 1>(256);
                  }
#pragma unroll
                  for (int tt = 0; tt < 2; ++tt) {
                    const int nt = 2 * gg + tt;
                    // tile nt's column 4 jj + w is dim d0 + 32 gg + 8 w + 4 tt + jj: B dword (tq, 4 jj + w) = r(4 tt + jj) lane
                    // tq 8 + 4 gg + w (the 8-head form's operand)
                    esimd::simd<uint32_t, 64> bd;
#pragma unroll
                    for (int tq = 0; tq < 4; ++tq)
#pragma unroll
                      for (int jj = 0; jj < 4; ++jj) bd.template select<4, 1>(tq * 16 + jj * 4) = tv.template select<4, 1>(32 * (4 * tt + jj) + tq * 8 + 4 * gg);
                    const esimd::simd<uint8_t, 256> bb = bd.template bit_cast_view<uint8_t>();
                    // |hi . v| <= 32 x 255 x 7: (hi . v << 8) + lo . v < 2^24, exact in int32 and in its fp32 value
                    esimd::simd<int32_t, 128> acc(0);
                    acc = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, uint8_t, xmx::dpas_argument_type::s4, xmx::dpas_argument_type::u8, 128, 256, 256>(acc, bb, a8h);
                    acc = acc << 8;
                    acc = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, uint8_t, xmx::dpas_argument_type::s4, xmx::dpas_argument_type::u8, 128, 256, 256>(acc, bb, a8l);
                    esimd::simd<int32_t, 64> bcc(0);
                    if constexpr (kRows4) {
                      bcc = xmx::dpas<8, 4, int32_t, int32_t, uint8_t, uint8_t, xmx::dpas_argument_type::s4, xmx::dpas_argument_type::u8, 64, 256, 128>(bcc, bb, a4h);
                      bcc = bcc << 8;
                      bcc = xmx::dpas<8, 4, int32_t, int32_t, uint8_t, uint8_t, xmx::dpas_argument_type::s4, xmx::dpas_argument_type::u8, 64, 256, 128>(bcc, bb, a4l);
                    }
                    esimd::simd<float, 128> f8 = acc;
                    esimd::simd<float, 64> f4 = bcc;
#pragma unroll
                    for (int h = 0; h < 8; ++h) o.template select<16, 1>((nt * kG + h) * 16) += f8.template select<16, 1>(h * 16) * static_cast<float>(sh[h]);
#pragma unroll
                    for (int h = 8; h < kG; ++h) o.template select<16, 1>((nt * kG + h) * 16) += f4.template select<16, 1>((h - 8) * 16) * static_cast<float>(sh[h]);
                  }
                }
              }
            } else {
              // int8 V: u8 P codes x s8 V codes
#pragma unroll 1
              for (int hf = 0; hf < 2; ++hf) {
                if (t0 + 32 * hf >= ntok) break;
                const esimd::simd<int32_t, 32> sl = esimd::slm_block_load<int32_t, 32>(kTsOff + (b * kStep + 32 * hf) * 4);
                // T[j] [kk][w] = token 4 kk + j's dword w of this item's 64 dims
                esimd::simd<uint32_t, 128> T0, T1, T2, T3;
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                  T0.template select<16, 1>(kk * 16) = esimd::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t *>(vp + static_cast<size_t>(sl[4 * kk]) * kD + d0));
                  T1.template select<16, 1>(kk * 16) = esimd::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t *>(vp + static_cast<size_t>(sl[4 * kk + 1]) * kD + d0));
                  T2.template select<16, 1>(kk * 16) = esimd::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t *>(vp + static_cast<size_t>(sl[4 * kk + 2]) * kD + d0));
                  T3.template select<16, 1>(kk * 16) = esimd::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t *>(vp + static_cast<size_t>(sl[4 * kk + 3]) * kD + d0));
                }
                // the 4 x 4 byte transpose: after it T{b} [kk][w] byte j = token 4 kk + j's dim 4 w + b (of the item's)
                {
                  esimd::simd<uint32_t, 128> x = ((T0 >> 16) ^ T2) & 0x0000FFFFu;
                  T2 ^= x;
                  T0 ^= x << 16;
                  x = ((T1 >> 16) ^ T3) & 0x0000FFFFu;
                  T3 ^= x;
                  T1 ^= x << 16;
                  x = ((T0 >> 8) ^ T1) & 0x00FF00FFu;
                  T1 ^= x;
                  T0 ^= x << 8;
                  x = ((T2 >> 8) ^ T3) & 0x00FF00FFu;
                  T3 ^= x;
                  T2 ^= x << 8;
                }
                const int dg = kDgOff + hf * 3 * kDgPart;
                esimd::simd<uint32_t, 64> a0 = esimd::slm_block_load<uint32_t, 64>(dg);
                esimd::simd<uint32_t, 64> a1 = esimd::slm_block_load<uint32_t, 64>(dg + kDgPart);
                esimd::simd<uint32_t, 64> a2 = esimd::slm_block_load<uint32_t, 64>(dg + 2 * kDgPart);
                esimd::simd<uint32_t, 32> c0(0), c1(0), c2(0);
                if constexpr (kRows4) {
                  c0 = esimd::slm_block_load<uint32_t, 32>(dg + 8 * 32);
                  c1 = esimd::slm_block_load<uint32_t, 32>(dg + kDgPart + 8 * 32);
                  c2 = esimd::slm_block_load<uint32_t, 32>(dg + 2 * kDgPart + 8 * 32);
                }
                const esimd::simd<uint8_t, 256> ua0 = a0.template bit_cast_view<uint8_t>(), ua1 = a1.template bit_cast_view<uint8_t>(),
                                                ua2 = a2.template bit_cast_view<uint8_t>();
                const esimd::simd<uint8_t, 128> uc0 = c0.template bit_cast_view<uint8_t>(), uc1 = c1.template bit_cast_view<uint8_t>(),
                                                uc2 = c2.template bit_cast_view<uint8_t>();
                const esimd::simd<float, 16> sh = esimd::slm_block_load<float, 16>(kShOff + hf * 16 * 4);
#pragma unroll
                for (int nt = 0; nt < kNT; ++nt) {
                  // B dword (kk, n = 4 b + w) = T{b} [kk][4 nt + w]: tokens 4 kk .. 4 kk + 3 of the tile's dim 4 w + b
                  esimd::simd<uint32_t, 128> bd;
                  auto bm = bd.template bit_cast_view<uint32_t, 8, 16>();
                  auto m0 = T0.template bit_cast_view<uint32_t, 8, 16>();
                  auto m1 = T1.template bit_cast_view<uint32_t, 8, 16>();
                  auto m2 = T2.template bit_cast_view<uint32_t, 8, 16>();
                  auto m3 = T3.template bit_cast_view<uint32_t, 8, 16>();
                  bm.template select<8, 1, 4, 1>(0, 0) = m0.template select<8, 1, 4, 1>(0, 4 * nt).read();
                  bm.template select<8, 1, 4, 1>(0, 4) = m1.template select<8, 1, 4, 1>(0, 4 * nt).read();
                  bm.template select<8, 1, 4, 1>(0, 8) = m2.template select<8, 1, 4, 1>(0, 4 * nt).read();
                  bm.template select<8, 1, 4, 1>(0, 12) = m3.template select<8, 1, 4, 1>(0, 4 * nt).read();
                  const esimd::simd<int8_t, 512> bv = bd.template bit_cast_view<int8_t>();
                  esimd::simd<int32_t, 128> acc(0), acl(0);
                  acc = xmx::dpas<8, 8, int32_t, int32_t, int8_t, uint8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::u8, 128, 512, 256>(acc, bv, ua0);
                  acc = acc << 8;
                  acc = xmx::dpas<8, 8, int32_t, int32_t, int8_t, uint8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::u8, 128, 512, 256>(acc, bv, ua1);
                  acl = xmx::dpas<8, 8, int32_t, int32_t, int8_t, uint8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::u8, 128, 512, 256>(acl, bv, ua2);
                  esimd::simd<int32_t, 64> bcc(0), bcl(0);
                  if constexpr (kRows4) {
                    bcc = xmx::dpas<8, 4, int32_t, int32_t, int8_t, uint8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::u8, 64, 512, 128>(bcc, bv, uc0);
                    bcc = bcc << 8;
                    bcc = xmx::dpas<8, 4, int32_t, int32_t, int8_t, uint8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::u8, 64, 512, 128>(bcc, bv, uc1);
                    bcl = xmx::dpas<8, 4, int32_t, int32_t, int8_t, uint8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::u8, 64, 512, 128>(bcl, bv, uc2);
                  }
                  esimd::simd<float, 128> f8 = esimd::simd<float, 128>(acc) * 256.f + esimd::simd<float, 128>(acl);
                  esimd::simd<float, 64> f4 = esimd::simd<float, 64>(bcc) * 256.f + esimd::simd<float, 64>(bcl);
#pragma unroll
                  for (int h = 0; h < 8; ++h) o.template select<16, 1>((nt * kG + h) * 16) += f8.template select<16, 1>(h * 16) * static_cast<float>(sh[h]);
#pragma unroll
                  for (int h = 8; h < kG; ++h) o.template select<16, 1>((nt * kG + h) * 16) += f4.template select<16, 1>((h - 8) * 16) * static_cast<float>(sh[h]);
                }
              }
            }
            if (more) {
              slot = nslot;
              kst = nkst;
            }
          }
        }

        // ---- the row's states to the pair (attn's kWhole layout): this item's 64 dims of every head's o (in dim order),
        // its three heads' max | sum ----
#pragma unroll
        for (int h = 0; h < kG; ++h) {
          esimd::simd<float, kDims> x;
#pragma unroll
          for (int nt = 0; nt < kNT; ++nt) {
            esimd::simd<float, 16> oh = o.template select<16, 1>((nt * kG + h) * 16);
            if constexpr (V4) {  // tile 2 gg + tt's column 4 jj + w = dim 32 gg + 8 w + 4 tt + jj (the rotated basis)
#pragma unroll
              for (int jj = 0; jj < 4; ++jj) x.template select<4, 8>(32 * (nt / 2) + 4 * (nt % 2) + jj) = oh.template select<4, 1>(4 * jj);
            } else {
#pragma unroll
              for (int bb = 0; bb < 4; ++bb) x.template select<4, 4>(16 * nt + bb) = oh.template select<4, 1>(4 * bb);
            }
          }
          if (h / kOwn == side) {
            esimd::block_store<float, kDims>(pend + (static_cast<size_t>(r) * kOwn + h % kOwn) * kQsaPairWords + d0, x);
          } else {
            uint32_t *slot = peer_inbox + sp_pair_slot(pair_parity, pair_rows, r, kOwn, h % kOwn);
            mail::mail_send<kDims>(slot + d0, x.template bit_cast_view<uint32_t>().read(), kPairMailEmpty, mail::kNanWord);
          }
        }
#pragma unroll
        for (int hh = 0; hh < kHPI; ++hh) {
          const int h = kHPI * dq + hh;
          esimd::simd<float, 16> ml(0.f);
          ml[0] = mrun[hh];
          ml[1] = lrun[hh];
          if (h / kOwn == side) {
            esimd::block_store<float, 16>(pend + (static_cast<size_t>(r) * kOwn + h % kOwn) * kQsaPairWords + kD, ml);
          } else {
            uint32_t *slot = peer_inbox + sp_pair_slot(pair_parity, pair_rows, r, kOwn, h % kOwn);
            mail::mail_send<16>(slot + kD, ml.template bit_cast_view<uint32_t>().read(), kPairMailEmpty, mail::kNanWord);
          }
        }
      });
}

}  // namespace

sycl::event qsa_attn_pf_xmx_whole(sycl::queue &q, int rows, int group, int side, QsaKv kv, const QsaCache &c, const int32_t *rec, int rstride, int seg_rows,
                                  const qsa_bf16 *qrows, const int32_t *sel, const int32_t *sel_n, float *pend, const QsaPairMail &pair, int pair_parity) {
  if (rows < 1 || side < 0 || side > 1 || !qsa_kv_scaled(kv) || !c.k || !c.v || !c.ks || !c.vs || !c.pages || !qrows || !pend || !pair.peer_inbox || pair.rows_max < 1)
    throw std::invalid_argument("qsa_attn_pf_xmx_whole: rows, the int8 or int8-v4 cache with its scales, q, the pair's states and its mailbox");
  auto attend = [&]<int G>(std::integral_constant<int, G>) {
    return qsa_kv_v4(kv) ? attend_split<true, G>(q, rows, side, c, rec, rstride, seg_rows, sel, sel_n, qrows, pend, pair.peer_inbox, pair.rows_max, pair_parity)
                         : attend_split<false, G>(q, rows, side, c, rec, rstride, seg_rows, sel, sel_n, qrows, pend, pair.peer_inbox, pair.rows_max, pair_parity);
  };
  if (group == 12) return attend(std::integral_constant<int, 12>{});
  if (group == 8) return attend(std::integral_constant<int, 8>{});
  throw std::invalid_argument("qsa_attn_pf_xmx_whole: 8 or 12 q heads per kv head, got " + std::to_string(group));
}

}  // namespace xenithium::kernels
