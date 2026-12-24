// GPU gate for the page summaries (kernels/attention/gqa_summary.hpp; design section 5): the device kernels
// gqa_summary_range / gqa_summary_page / gqa_summary_invalidate / gqa_summary_invalidate_phys against the host
// reference gqa_summary_ref, and the lifecycle they implement:
//   - a bound cache has no valid summary until gqa_summary_range runs; range [t0, t1) summarizes only the
//     complete pages inside it (a partial page is left invalid) and sets their valid bits + count = 64;
//   - the codes / scales match the host reference of the dequantized stored page mean (<= 1 code; the device
//     reduces the mean in its work-group order, the reference in dim / token order);
//   - a page already valid is skipped (a second range leaves its bytes alone); invalidate clears the valid
//     bits of the logical pages' physical pages, and the next range recomputes them (the changed bytes);
//   - a ring cache maps logical page % ring_pages; a ring overwrite invalidates the physical page it maps to;
//   - a COW copy (kv_copy_pages over gqa_summary_page_bufs) copies the summary and its valid bit;
//   - TP2: each card's hkv = 1 head (kv_heads 2 / cards 2), the summaries per card are that card's head.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "xenithium/kernels/attention/gqa.hpp"
#include "xenithium/kernels/attention/gqa_summary.hpp"
#include "xenithium/kernels/attention/kv_copy.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/rt/device.hpp"

namespace {
namespace k = xenithium::kernels;
using bf16 = sycl::ext::oneapi::bfloat16;
using MK = xenithium::l0::MemKind;

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

struct Ctx {
  xenithium::Device &dev;
  sycl::queue &q;
  std::vector<void *> mem;
  template <class T>
  T *alloc(size_t n) {
    T *p = dev.alloc<T>(std::max<size_t>(n, 4096 / sizeof(T)), MK::Device);
    mem.push_back(p);
    return p;
  }
  ~Ctx() {
    for (void *p : mem) dev.release(p);
  }
};

// A cache of `pages` physical pages, hkv heads of this card, D = 128, int8 KV, with a page table (a
// permutation of the physical pages) and random stored K / V (codes + per-token scales).
struct Rig {
  k::GqaShape s;
  k::GqaCache c;
  k::GqaSummaryCache sum;
  int pages = 0;
  std::vector<int32_t> table;
  std::vector<uint8_t> hk, hv;
  std::vector<float> hks, hvs;
};

Rig make_rig(Ctx &cx, int cards, int card, int pages, bool ring, bool permute, uint32_t seed) {
  Rig r;
  r.s.head_dim = 128, r.s.q_heads = 32, r.s.kv_heads = 2, r.s.cards = cards, r.s.card = card;
  r.s.kv = k::QsaKv::i8;
  const int hkv = r.s.hkv(), D = 128;
  r.pages = pages;
  std::mt19937 rng(seed);
  r.table.resize(static_cast<size_t>(pages));
  for (int i = 0; i < pages; ++i) r.table[static_cast<size_t>(i)] = i;
  if (permute)
    for (int i = pages - 1; i > 0; --i) std::swap(r.table[static_cast<size_t>(i)], r.table[static_cast<size_t>(rng() % (i + 1))]);
  r.c.max_tokens = pages * 64;
  r.c.slot_pages = pages;
  r.c.ring_pages = ring ? pages : 0;
  auto *pt = cx.alloc<int32_t>(static_cast<size_t>(pages));
  cx.q.memcpy(pt, r.table.data(), static_cast<size_t>(pages) * 4).wait();
  r.c.pages = pt;
  const size_t elems = static_cast<size_t>(pages) * hkv * 64 * D;
  const size_t ns = static_cast<size_t>(pages) * hkv * 64;
  r.hk.resize(elems), r.hv.resize(elems), r.hks.resize(ns), r.hvs.resize(ns);
  for (size_t i = 0; i < elems; ++i) {
    r.hk[i] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int32_t>(rng() % 255) - 127));
    r.hv[i] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int32_t>(rng() % 255) - 127));
  }
  for (size_t i = 0; i < ns; ++i) {
    r.hks[i] = (rng() % 200 + 1) * 0.0001f;
    r.hvs[i] = (rng() % 200 + 1) * 0.0001f;
  }
  r.c.k = cx.alloc<uint8_t>(elems);
  r.c.v = cx.alloc<uint8_t>(elems);
  r.c.ks = cx.alloc<float>(ns);
  r.c.vs = cx.alloc<float>(ns);
  cx.q.memcpy(r.c.k, r.hk.data(), elems);
  cx.q.memcpy(r.c.v, r.hv.data(), elems);
  cx.q.memcpy(r.c.ks, r.hks.data(), ns * 4);
  cx.q.memcpy(r.c.vs, r.hvs.data(), ns * 4).wait();
  // the summary storage: one 16-byte-aligned device block, zeroed (no valid summary)
  void *base = cx.alloc<uint8_t>(k::gqa_summary_bytes(r.s, pages) + 32);
  uintptr_t a = reinterpret_cast<uintptr_t>(base);
  while (a % 16) ++a;
  cx.q.memset(reinterpret_cast<void *>(a), 0, k::gqa_summary_bytes(r.s, pages)).wait();
  k::gqa_summary_bind(r.s, pages, reinterpret_cast<void *>(a), r.sum);
  return r;
}

// Read the device summary of (physical page, kv head) back to host.
struct HostSummary {
  std::vector<int8_t> k, v;
  std::vector<float> ks, vs;
  std::vector<uint32_t> count, valid;
};
HostSummary read_sum(Ctx &cx, const Rig &r) {
  const size_t n = k::gqa_summary_bytes(r.s, r.pages);
  std::vector<uint8_t> buf(n);
  cx.q.memcpy(buf.data(), reinterpret_cast<const uint8_t *>(r.sum.k), n).wait();
  // the arrays are contiguous in bind's order: k, v, ks, vs, count, valid
  HostSummary h;
  const size_t kv = k::gqa_summary_kv_page_bytes(r.s) * static_cast<size_t>(r.pages);
  const size_t sc = k::gqa_summary_sc_page_bytes(r.s) * static_cast<size_t>(r.pages);
  h.k.assign(reinterpret_cast<const int8_t *>(buf.data()), reinterpret_cast<const int8_t *>(buf.data()) + kv);
  h.v.assign(reinterpret_cast<const int8_t *>(buf.data() + kv), reinterpret_cast<const int8_t *>(buf.data() + 2 * kv));
  h.ks.resize(sc / 4), h.vs.resize(sc / 4), h.count.resize(sc / 4);
  std::memcpy(h.ks.data(), buf.data() + 2 * kv, sc);
  std::memcpy(h.vs.data(), buf.data() + 2 * kv + sc, sc);
  std::memcpy(h.count.data(), buf.data() + 2 * kv + 2 * sc, sc);
  h.valid.resize(k::gqa_summary_valid_page_bytes() / 4 * static_cast<size_t>(r.pages));
  std::memcpy(h.valid.data(), buf.data() + 2 * kv + 3 * sc, k::gqa_summary_valid_page_bytes() * static_cast<size_t>(r.pages));
  return h;
}

// The host reference of one (physical page, kv head): the mean of the page's 64 stored tokens, int8 coded.
void ref_page(const Rig &r, int phys, int kvh, std::vector<int8_t> &kc, std::vector<int8_t> &vc, float &ks, float &vs) {
  const int D = r.s.head_dim, hkv = r.s.hkv();
  const size_t tok0 = (static_cast<size_t>(phys) * hkv + kvh) * 64;
  kc.resize(D), vc.resize(D);
  std::vector<float> kb(D), vb(D);
  k::gqa_summary_ref(r.s, r.hk.data() + tok0 * D, r.hks.data() + tok0, r.hv.data() + tok0 * D, r.hvs.data() + tok0, 64, kb.data(), vb.data(),
                     kc.data(), vc.data(), ks, vs);
}

void test_range(Ctx &cx, int cards, int card, const std::string &tag) {
  Rig r = make_rig(cx, cards, card, 8, false, false, 7 + card);
  const int hkv = r.s.hkv(), D = r.s.head_dim;
  // nothing valid before the range
  {
    HostSummary h = read_sum(cx, r);
    bool none = true;
    for (int p = 0; p < r.pages; ++p) none &= (h.valid[static_cast<size_t>(p) * 4] == 0);
    expect(none, tag + ": a bound cache has no valid summary before a range");
  }
  // range [0, 200): pages 0, 1, 2 are complete (page 3 starts at 192 and is partial), pages 4.. are outside
  k::gqa_summary_range(cx.q, r.s, r.c, r.sum, 0, 200).wait_and_throw();
  HostSummary h = read_sum(cx, r);
  bool bits = true;
  for (int p = 0; p < r.pages; ++p) bits &= h.valid[static_cast<size_t>(p) * 4] == (p < 3 ? (1u << hkv) - 1u : 0u);
  expect(bits, tag + ": range [0, 200) sets the valid bits of pages 0..2 only (page 3 partial, pages 4.. outside)");
  bool counts = true, codes = true;
  for (int p = 0; p < 3; ++p)
    for (int kvh = 0; kvh < hkv; ++kvh) {
      const size_t se = k::gqa_summary_sc_entry(r.sum, p, kvh), ce = k::gqa_summary_code_entry(r.sum, p, kvh);
      counts &= h.count[se] == 64;
      std::vector<int8_t> kc, vc;
      float ks = 0.f, vs = 0.f;
      ref_page(r, p, kvh, kc, vc, ks, vs);
      codes &= std::fabs(h.ks[se] - ks) <= 1e-6f * std::fabs(ks) + 1e-9f && std::fabs(h.vs[se] - vs) <= 1e-6f * std::fabs(vs) + 1e-9f;
      int bad = 0;
      for (int d = 0; d < D; ++d)
        bad += std::abs(static_cast<int>(h.k[ce * D + d]) - kc[d]) > 1 || std::abs(static_cast<int>(h.v[ce * D + d]) - vc[d]) > 1;
      codes &= bad == 0;
    }
  expect(counts, tag + ": count = 64 for the summarized pages");
  expect(codes, tag + ": codes / scales match the host reference of the page mean (<= 1 code)");
  // a second range over the same pages leaves the bytes alone (a valid page is skipped): poison page 0's
  // summary, re-run the range, and check the poison is still there
  const size_t ce0 = k::gqa_summary_code_entry(r.sum, 0, 0);
  const int8_t sentinel = static_cast<int8_t>(h.k[ce0 * D] == 7 ? 8 : 7);
  cx.q.memset(r.sum.k + ce0 * D, sentinel, D).wait();
  k::gqa_summary_range(cx.q, r.s, r.c, r.sum, 0, 200).wait_and_throw();
  HostSummary h2 = read_sum(cx, r);
  expect(h2.k[ce0 * D] == sentinel, tag + ": a second range skips the pages already valid");
  // invalidate logical pages 0..1: their valid bits clear; page 2 stays; the next range recomputes page 0
  // (the poisoned byte is overwritten again)
  k::gqa_summary_invalidate(cx.q, r.s, r.c, r.sum, 0, 2).wait_and_throw();
  HostSummary h3 = read_sum(cx, r);
  bool inv = true;
  for (int p = 0; p < r.pages; ++p) {
    const uint32_t want = p < 2 ? 0u : (p == 2 ? (1u << hkv) - 1u : 0u);
    inv &= h3.valid[static_cast<size_t>(p) * 4] == want;
  }
  expect(inv, tag + ": invalidate clears the valid bits of logical pages 0..1 only");
  k::gqa_summary_range(cx.q, r.s, r.c, r.sum, 0, 200).wait_and_throw();
  HostSummary h4 = read_sum(cx, r);
  bool re = true;
  for (int kvh = 0; kvh < hkv; ++kvh) {
    std::vector<int8_t> kc, vc;
    float ks = 0.f, vs = 0.f;
    ref_page(r, 0, kvh, kc, vc, ks, vs);
    const size_t ce = k::gqa_summary_code_entry(r.sum, 0, kvh);
    for (int d = 0; d < D; ++d) re &= std::abs(static_cast<int>(h4.k[ce * D + d]) - kc[d]) <= 1;
  }
  expect(re && (h4.valid[0] == (1u << hkv) - 1u), tag + ": the next range recomputes the invalidated page");
  // the forced single-page recompute of a physical page (regardless of its valid bit)
  const int phys = 5;
  k::gqa_summary_page(cx.q, r.s, r.c, r.sum, phys).wait_and_throw();
  HostSummary h5 = read_sum(cx, r);
  bool forced = h5.valid[static_cast<size_t>(phys) * 4] == (1u << hkv) - 1u;
  for (int kvh = 0; kvh < hkv; ++kvh) {
    std::vector<int8_t> kc, vc;
    float ks = 0.f, vs = 0.f;
    ref_page(r, phys, kvh, kc, vc, ks, vs);
    const size_t ce = k::gqa_summary_code_entry(r.sum, phys, kvh);
    for (int d = 0; d < D; ++d) forced &= std::abs(static_cast<int>(h5.k[ce * D + d]) - kc[d]) <= 1;
  }
  expect(forced, tag + ": gqa_summary_page recomputes one physical page");
}

void test_permuted_and_ring(Ctx &cx) {
  // permuted page table: logical pages map to physical pages out of order
  Rig r = make_rig(cx, 1, 0, 8, false, true, 21);
  const int hkv = r.s.hkv(), D = r.s.head_dim;
  k::gqa_summary_range(cx.q, r.s, r.c, r.sum, 0, 3 * 64).wait_and_throw();
  HostSummary h = read_sum(cx, r);
  bool ok = true;
  for (int lp = 0; lp < 3; ++lp) {
    const int phys = r.table[static_cast<size_t>(lp)];
    ok &= h.valid[static_cast<size_t>(phys) * 4] == (1u << hkv) - 1u;
    for (int kvh = 0; kvh < hkv; ++kvh) {
      std::vector<int8_t> kc, vc;
      float ks = 0.f, vs = 0.f;
      ref_page(r, phys, kvh, kc, vc, ks, vs);
      const size_t ce = k::gqa_summary_code_entry(r.sum, phys, kvh);
      for (int d = 0; d < D; ++d) ok &= std::abs(static_cast<int>(h.k[ce * D + d]) - kc[d]) <= 1;
    }
  }
  expect(ok, "permuted table: the summary is keyed by the physical page the table maps to");
  // ring: logical pages wrap; the ring holds 4 pages
  Rig g = make_rig(cx, 1, 0, 4, true, false, 22);
  k::gqa_summary_range(cx.q, g.s, g.c, g.sum, 0, 4 * 64).wait_and_throw();
  HostSummary hg = read_sum(cx, g);
  bool all = true;
  for (int p = 0; p < 4; ++p) all &= hg.valid[static_cast<size_t>(p) * 4] == (1u << g.s.hkv()) - 1u;
  expect(all, "ring: a range over the ring summarizes the ring's physical pages");
  // a ring overwrite: invalidate logical page 4 (maps to ring page 0), the physical page's valid bit clears
  k::gqa_summary_invalidate(cx.q, g.s, g.c, g.sum, 4, 5).wait_and_throw();
  HostSummary hg2 = read_sum(cx, g);
  expect(hg2.valid[0] == 0u && hg2.valid[4] == (1u << g.s.hkv()) - 1u, "ring: a ring overwrite invalidates the physical page it maps to");
}

void test_cow(Ctx &cx) {
  // COW: copy page 1's summary to page 6 with kv_copy_pages over gqa_summary_page_bufs; the destination's
  // valid bit + summary bytes equal the source's
  Rig r = make_rig(cx, 1, 0, 8, false, false, 31);
  k::gqa_summary_range(cx.q, r.s, r.c, r.sum, 0, 2 * 64).wait_and_throw();
  HostSummary before = read_sum(cx, r);
  std::vector<k::KvPageBuf> bufs;
  k::gqa_summary_page_bufs(r.s, r.sum, bufs);
  auto *src = cx.alloc<int32_t>(1), *dst = cx.alloc<int32_t>(1);
  const int32_t s1 = 1, d1 = 6;
  cx.q.memcpy(src, &s1, 4);
  cx.q.memcpy(dst, &d1, 4).wait();
  k::kv_copy_pages(cx.q, bufs, src, dst, 1).wait_and_throw();
  HostSummary after = read_sum(cx, r);
  bool ok = after.valid[6 * 4] == before.valid[1 * 4] && after.valid[1 * 4] == (1u << r.s.hkv()) - 1u;
  for (int kvh = 0; kvh < r.s.hkv(); ++kvh) {
    const size_t cs = k::gqa_summary_code_entry(r.sum, 1, kvh), cd = k::gqa_summary_code_entry(r.sum, 6, kvh);
    ok &= std::memcmp(&after.k[cs * 128], &after.k[cd * 128], 128) == 0 && std::memcmp(&after.v[cs * 128], &after.v[cd * 128], 128) == 0;
    const size_t ss = k::gqa_summary_sc_entry(r.sum, 1, kvh), sd = k::gqa_summary_sc_entry(r.sum, 6, kvh);
    ok &= after.ks[ss] == after.ks[sd] && after.vs[ss] == after.vs[sd] && after.count[ss] == after.count[sd] && after.count[ss] == 64;
  }
  expect(ok, "COW: kv_copy_pages copies the summary, scales, count and valid bit with the page");
}

}  // namespace

int main() {
  const auto loader = xenithium::l0::Loader::open();
  auto devs = xenithium::Device::open_all(loader);
  if (devs.empty()) throw std::runtime_error("xenithium-test-gqa-summary-gpu: no device");
  xenithium::Device &dev = devs[0];
  sycl::queue &q = dev.compute();
  Ctx cx{dev, q, {}};
  test_range(cx, 1, 0, "one card (hkv 2)");
  test_range(cx, 2, 0, "TP2 card 0 (hkv 1)");
  test_range(cx, 2, 1, "TP2 card 1 (hkv 1)");
  test_permuted_and_ring(cx);
  test_cow(cx);
  std::printf("%s\n", g_failures ? "FAILED" : "ALL PASS");
  return g_failures ? 1 : 0;
}
