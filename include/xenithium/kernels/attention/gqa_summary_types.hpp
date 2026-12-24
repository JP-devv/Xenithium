// Xenithium · array-based physical-page summary cache view.
// The layout and lifecycle APIs are in gqa_summary.hpp; this type is shared by gqa.hpp's GqaCache.
#pragma once

#include <cstddef>
#include <cstdint>

namespace xenithium::kernels {

// Every pointer is a device pointer; all are null when no summary storage is bound. Code entry =
// physical page * hkv + kv head; scale / count entry = physical page * page_stride + kv head.
struct GqaSummaryCache {
  int8_t *k = nullptr, *v = nullptr;
  float *ks = nullptr, *vs = nullptr;
  uint32_t *count = nullptr;
  uint32_t *valid = nullptr;
  int hkv = 0;
  int dim = 0;
  int page_stride = 0;
  int max_pages = 0;
  bool ok() const {
    return k && v && ks && vs && count && valid && hkv > 0 && dim > 0 && page_stride >= hkv && max_pages > 0;
  }
};

}  // namespace xenithium::kernels
