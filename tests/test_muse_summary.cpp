// Host-only gate for the page summaries (kernels/attention/gqa_summary.hpp; design section 5): the layout /
// byte count / bind carving, the host reference of a page mean + int8 quantization, and the lifecycle rules
// (invalidate / recompute / partial pages / ring mapping / COW copy) as the host sees them. The device
// kernels (gqa_summary_range / gqa_summary_page / gqa_summary_invalidate) are exercised by the GPU gate
// (test_gqa_summary_gpu); this gate runs on the host without a card.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "xenithium/kernels/attention/gqa_summary.hpp"
#include "xenithium/kernels/attention/kv_copy.hpp"
#include "xenithium/kernels/pack.hpp"

namespace {
namespace k = xenithium::kernels;

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}
int8_t i8(float v, float inv) {
  const float t = std::rint(v * inv);
  return static_cast<int8_t>(t > 127.f ? 127.f : (t < -127.f ? -127.f : t));
}
}  // namespace

int main() {
  // ---- shape: Muse at TP2: head_dim 128, hkv 1, 2 kv heads total over 2 cards
  k::GqaShape muse;
  muse.head_dim = 128, muse.kv_heads = 2, muse.cards = 2, muse.q_heads = 32;
  const size_t page = k::gqa_summary_page_bytes(muse);
  expect(k::gqa_summary_page_stride(muse) == 4, "Muse TP2 page stride: round16(1 * 4) / 4 = 4");
  expect(k::gqa_summary_kv_page_bytes(muse) == 128 && k::gqa_summary_sc_page_bytes(muse) == 16 && k::gqa_summary_valid_page_bytes() == 16,
         "Muse TP2 per-array page bytes: k / v 128, ks / vs / count 16, valid 16");
  expect(page == 2 * 128 + 3 * 16 + 16 && page == 320, "Muse TP2: 320 bytes per physical page");
  {
    const size_t per_layer = k::gqa_summary_bytes(muse, 32768);
    expect(per_layer == 32768u * 320u && per_layer == 10'485'760u, "32,768-page pool: 10,485,760 B per layer (10.0 MiB)");
    expect(per_layer * 13 == 136'314'880u, "13 full layers: 136,314,880 B (130.0 MiB)");
    expect(per_layer * 52 == 545'259'520u, "all 52 layers: 545,259,520 B (520.0 MiB)");
  }
  // ---- dense 27B shape: head_dim 256, hkv 4 (24 q / 4 kv, 1 card)
  {
    k::GqaShape d;
    d.head_dim = 256, d.q_heads = 24, d.kv_heads = 4, d.cards = 1;
    expect(k::gqa_summary_page_stride(d) == 4, "dense 27B: round16(4 * 4) / 4 = 4");
    expect(k::gqa_summary_kv_page_bytes(d) == 1024 && k::gqa_summary_sc_page_bytes(d) == 16,
           "dense 27B per-array page bytes: k / v 1024, ks / vs / count 16, valid 16");
    expect(k::gqa_summary_page_bytes(d) == 2 * 1024 + 3 * 16 + 16 && k::gqa_summary_page_bytes(d) == 2112,
           "dense 27B: 2112 bytes per physical page");
  }
  // ---- shape with hkv 3 (the float arrays' stride is round16(12) / 4 = 4, the entries of page 1 start at 4)
  {
    k::GqaShape t;
    t.head_dim = 128, t.q_heads = 6, t.kv_heads = 3, t.cards = 1;
    expect(k::gqa_summary_page_stride(t) == 4, "hkv 3: stride round16(12) / 4 = 4");
    expect(k::gqa_summary_kv_page_bytes(t) == 384 && k::gqa_summary_sc_page_bytes(t) == 16, "hkv 3: k / v 384, sc 16");
  }
  // ---- bind: carve the arrays from one 16-byte-aligned base; every array 16-byte aligned; entries do not overlap
  {
    const int P = 4;
    std::vector<uint8_t> buf(k::gqa_summary_bytes(muse, P) + 32, 0);
    uint8_t *base = buf.data();
    while (reinterpret_cast<uintptr_t>(base) % 16) ++base;
    k::GqaSummaryCache sum;
    k::gqa_summary_bind(muse, P, base, sum);
    expect(sum.ok() && sum.hkv == 1 && sum.dim == 128 && sum.page_stride == 4 && sum.max_pages == P, "bind: layout fields");
    auto al = [&](const void *p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; };
    expect(al(sum.k) && al(sum.v) && al(sum.ks) && al(sum.vs) && al(sum.count) && al(sum.valid), "bind: every array 16-byte aligned");
    // the arrays lie inside the carved bytes, in order k, v, ks, vs, count, valid
    const uint8_t *end = base + k::gqa_summary_bytes(muse, P);
    expect(reinterpret_cast<const uint8_t *>(sum.k) == base && reinterpret_cast<const uint8_t *>(sum.k) + P * 128 == reinterpret_cast<const uint8_t *>(sum.v),
           "bind: k then v, P * 128 bytes each");
    expect(reinterpret_cast<const uint8_t *>(sum.valid) + P * 16 == end, "bind: valid ends at gqa_summary_bytes");
    // entries of a page and the next page do not overlap
    expect(k::gqa_summary_code_entry(sum, 0, 0) == 0 && k::gqa_summary_code_entry(sum, 1, 0) == 1, "bind: code entry = page * hkv + kvh");
    expect(k::gqa_summary_sc_entry(sum, 0, 0) == 0 && k::gqa_summary_sc_entry(sum, 1, 0) == 4, "bind: scale entry = page * page_stride + kvh");
    // the page buffers: 6 KvPageBufs with 16-byte page strides, covering the carved bytes
    std::vector<k::KvPageBuf> bufs;
    k::gqa_summary_page_bufs(muse, sum, bufs);
    expect(bufs.size() == 6, "page bufs: k, v, ks, vs, count, valid");
    size_t total = 0;
    bool strides_ok = true;
    for (const auto &x : bufs) {
      total += x.page_bytes * static_cast<size_t>(P);
      strides_ok &= x.page_bytes % 16 == 0;
    }
    expect(strides_ok, "page bufs: every page stride is a 16-byte multiple (kv_copy_pages' item)");
    expect(total == k::gqa_summary_bytes(muse, P), "page bufs: the buffers cover exactly gqa_summary_bytes");
    expect(bufs[0].base == sum.k && bufs[0].page_bytes == 128 && bufs[2].page_bytes == 16 && bufs[5].page_bytes == 16,
           "page bufs: k stride 128, scale stride 16, valid stride 16");
    // a bind at a misaligned base refuses
    bool threw = false;
    try {
      k::GqaSummaryCache bad;
      k::gqa_summary_bind(muse, P, base + 1, bad);
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    expect(threw, "bind: a base that is not 16-byte aligned is refused");
    // ok() is false with any pointer missing
    k::GqaSummaryCache partial = sum;
    partial.valid = nullptr;
    expect(!partial.ok(), "ok(): a missing array is not ok");
  }
  // ---- host reference: the mean of the dequantized stored K / V and its amax / 127 quantization
  {
    const int D = 128, n = 64;
    k::GqaShape s;
    s.head_dim = D, s.q_heads = 16, s.kv_heads = 1, s.cards = 1, s.kv = k::QsaKv::i8;
    // int8 stored: codes x per-token scale; a random-looking deterministic pattern
    std::vector<int8_t> kc(static_cast<size_t>(n) * D), vc(static_cast<size_t>(n) * D);
    std::vector<float> ks(n), vs(n);
    uint32_t rng = 12345;
    auto next = [&]() { rng = rng * 1664525u + 1013904223u; return static_cast<int32_t>(rng >> 8) % 255 - 127; };
    for (int t = 0; t < n; ++t) {
      ks[t] = 0.01f * (1 + (t % 7));
      vs[t] = 0.02f * (1 + (t % 5));
      for (int d = 0; d < D; ++d) {
        kc[static_cast<size_t>(t) * D + d] = static_cast<int8_t>(next());
        vc[static_cast<size_t>(t) * D + d] = static_cast<int8_t>(next());
      }
    }
    std::vector<float> kb(D), vb(D);
    std::vector<int8_t> kcode(D), vcode(D);
    float kscale = 0.f, vscale = 0.f;
    k::gqa_summary_ref(s, reinterpret_cast<const uint8_t *>(kc.data()), ks.data(), reinterpret_cast<const uint8_t *>(vc.data()),
                       vs.data(), n, kb.data(), vb.data(), kcode.data(), vcode.data(), kscale, vscale);
    // independent mean: the fp32 sum over the tokens in token order (the device reduces in the work-group's
    // order; the reference here is the host order; the codes match within the quantization rounding)
    bool mean_ok = true;
    for (int d = 0; d < D; ++d) {
      float sk = 0.f, sv = 0.f;
      for (int t = 0; t < n; ++t) {
        sk += static_cast<float>(kc[static_cast<size_t>(t) * D + d]) * ks[t];
        sv += static_cast<float>(vc[static_cast<size_t>(t) * D + d]) * vs[t];
      }
      mean_ok &= std::fabs(kb[d] - sk / n) < 1e-5f && std::fabs(vb[d] - sv / n) < 1e-5f;
    }
    expect(mean_ok, "ref: k_bar / v_bar are the fp32 means of the dequantized stored tokens");
    // the quantization: s = amax / 127, code = rint(mean * (127 / amax)), clamped; round-trip the codes
    float ak = 0.f, av = 0.f;
    for (int d = 0; d < D; ++d) ak = std::max(ak, std::fabs(kb[d])), av = std::max(av, std::fabs(vb[d]));
    bool q_ok = std::fabs(kscale - ak / 127.f) < 1e-7f && std::fabs(vscale - av / 127.f) < 1e-7f;
    for (int d = 0; d < D; ++d) {
      q_ok &= kcode[d] == i8(kb[d], 127.f / ak) && vcode[d] == i8(vb[d], 127.f / av);
      // round trip: code x scale within amax / 254 (half a code) of the mean
      q_ok &= std::fabs(static_cast<float>(kcode[d]) * kscale - kb[d]) <= ak / 254.f + 1e-6f;
      q_ok &= std::fabs(static_cast<float>(vcode[d]) * vscale - vb[d]) <= av / 254.f + 1e-6f;
    }
    expect(q_ok, "ref: int8 quantization amax / 127 round-trip (codes, scales, half-code error bound)");
    // an all-zero page (zero codes x any scale): scale 0, codes 0
    std::vector<int8_t> zk(static_cast<size_t>(n) * D, 0), zv(static_cast<size_t>(n) * D, 0);
    std::vector<int8_t> zkc(D, 7), zvc(D, 7);
    float zks = 1.f, zvs = 1.f;
    k::gqa_summary_ref(s, reinterpret_cast<const uint8_t *>(zk.data()), ks.data(), reinterpret_cast<const uint8_t *>(zv.data()),
                       vs.data(), n, kb.data(), vb.data(), zkc.data(), zvc.data(), zks, zvs);
    bool zero_ok = zks == 0.f && zvs == 0.f;
    for (int d = 0; d < D; ++d) zero_ok &= zkc[d] == 0 && zvc[d] == 0;
    expect(zero_ok, "ref: an all-zero page keeps scale 0 and zero codes");
  }
  // ---- bf16 stored KV: the mean of the bf16 values
  {
    const int D = 128, n = 64;
    k::GqaShape s;
    s.head_dim = D, s.q_heads = 16, s.kv_heads = 1, s.cards = 1, s.kv = k::QsaKv::bf16;
    std::vector<k::gqa_bf16> kc(static_cast<size_t>(n) * D), vc(static_cast<size_t>(n) * D);
    for (int t = 0; t < n; ++t)
      for (int d = 0; d < D; ++d) {
        kc[static_cast<size_t>(t) * D + d] = k::gqa_bf16(static_cast<float>((t % 5) - 2) * 0.25f + static_cast<float>(d % 3) * 0.5f);
        vc[static_cast<size_t>(t) * D + d] = k::gqa_bf16(static_cast<float>((d % 7) - 3) * 0.125f);
      }
    std::vector<float> kb(D), vb(D);
    std::vector<int8_t> kcode(D), vcode(D);
    float kscale = 0.f, vscale = 0.f;
    k::gqa_summary_ref(s, reinterpret_cast<const uint8_t *>(kc.data()), nullptr, reinterpret_cast<const uint8_t *>(vc.data()), nullptr, n,
                       kb.data(), vb.data(), kcode.data(), vcode.data(), kscale, vscale);
    bool ok = true;
    for (int d = 0; d < D; ++d) {
      float sk = 0.f;
      for (int t = 0; t < n; ++t) sk += static_cast<float>(kc[static_cast<size_t>(t) * D + d]);
      ok &= std::fabs(kb[d] - sk / n) < 1e-5f;
    }
    expect(ok, "ref: bf16 stored KV mean");
  }
  // ---- lifecycle on the host: valid bit per (page, kv head); a partial page is not summarized; a COW copy
  //      copies the summary + valid bit; a ring overwrite invalidates the physical page it maps to.
  {
    const int P = 8;
    std::vector<uint8_t> buf(k::gqa_summary_bytes(muse, P) + 16, 0);
    uint8_t *base = buf.data();
    while (reinterpret_cast<uintptr_t>(base) % 16) ++base;
    k::GqaSummaryCache sum;
    k::gqa_summary_bind(muse, P, base, sum);
    // bind leaves the memory as the caller zeroed it: no page valid
    bool none = true;
    for (int p = 0; p < P; ++p) none &= !k::gqa_summary_valid_at(sum, p, 0);
    expect(none, "lifecycle: a freshly bound (zeroed) cache has no valid summary");
    // mark pages 0 and 1 valid (the host writes the bits as the kernel would)
    sum.valid[0 * 4] |= 1u;
    sum.valid[1 * 4] |= 1u;
    sum.count[k::gqa_summary_sc_entry(sum, 0, 0)] = 64;
    expect(k::gqa_summary_valid_at(sum, 0, 0) && k::gqa_summary_valid_at(sum, 1, 0) && !k::gqa_summary_valid_at(sum, 2, 0),
           "lifecycle: valid bits per physical page");
    // COW copy: the summary + valid bit of page 0 -> page 5 (a KvPageBuf copy is byte equality)
    std::memcpy(sum.k + k::gqa_summary_code_entry(sum, 5, 0) * 128, sum.k + k::gqa_summary_code_entry(sum, 0, 0) * 128, 128);
    sum.valid[5 * 4] = sum.valid[0 * 4];
    sum.count[k::gqa_summary_sc_entry(sum, 5, 0)] = sum.count[k::gqa_summary_sc_entry(sum, 0, 0)];
    expect(k::gqa_summary_valid_at(sum, 5, 0) && sum.count[k::gqa_summary_sc_entry(sum, 5, 0)] == 64,
           "lifecycle: a COW copy carries the valid bit and count with the page");
    // invalidate page 0 (a K / V write): the valid bit clears, the other page stays valid
    sum.valid[0 * 4] = 0u;
    expect(!k::gqa_summary_valid_at(sum, 0, 0) && k::gqa_summary_valid_at(sum, 5, 0), "lifecycle: invalidation clears only the written page");
  }
  // ---- the ring mapping: logical page p lives at physical page table[p % ring_pages]
  {
    const int ring = 4;
    const int table[ring] = {2, 3, 1, 0};
    auto phys_of = [&](int lp) { return table[lp % ring]; };
    expect(phys_of(0) == 2 && phys_of(4) == 2 && phys_of(5) == 3 && phys_of(9) == 3, "ring: logical page % ring_pages maps to the ring's physical page");
  }
  std::printf("%s\n", g_failures ? "FAILED" : "ALL PASS");
  return g_failures ? 1 : 0;
}
