// L2Pf's device side (comm/wire.hpp): item i of `items` prefetches every items-th 256-byte line of each range.
#pragma once
#include <cstdint>
#include <sycl/ext/intel/esimd.hpp>
#include "xenithium/kernels/comm/wire.hpp"

namespace xenithium::kernels {
inline void l2pf_lines(const L2Pf &pf, uint32_t i, uint32_t items) SYCL_ESIMD_FUNCTION {
  namespace esimd = sycl::ext::intel::esimd;
  if (pf.delay) {
    const uint64_t t0 = esimd::rdtsc();
    while (esimd::rdtsc() - t0 < pf.delay) {
    }
  }
#pragma unroll
  for (int k = 0; k < kL2PfRanges; ++k) {
    const uint8_t *b = static_cast<const uint8_t *>(pf.p[k]);
    for (uint32_t j = i; j < pf.lines[k]; j += items)
      esimd::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t *>(b + static_cast<size_t>(j) * 256),
                                    esimd::properties{esimd::alignment<256>, esimd::cache_hint_L1<esimd::cache_hint::uncached>, esimd::cache_hint_L2<esimd::cache_hint::cached>});
  }
}
// the extra rows of a (rows, chunks) launch grid that carry kL2PfItems prefetch items (0 when pf is off)
inline int l2pf_rows(const L2Pf &pf, int chunks) { return pf.on() ? static_cast<int>((pf.items + chunks - 1) / chunks) : 0; }
}  // namespace xenithium::kernels
