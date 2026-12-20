// Xenithium · the fence of a cross-card wait loop (private to src/kernels).
//
// A kernel that waits for another card's words (a mailbox slot, a flag line) polls them with uncached loads, which
// read what the peer's store left in memory, and puts one fence between two polls. The fence flushes nothing
// (fence_flush_op::none): it only keeps one poll's load apart from the next. Its scope is the work-group's, the
// narrowest the message has; every wait loop of the engine uses this one function.
// -DXENITHIUM_POLL_FENCE_SYSTEM=ON builds them with the system-scope fence instead.
#pragma once

#include <sycl/ext/intel/esimd.hpp>

namespace xenithium::kernels {

inline void poll_fence() SYCL_ESIMD_FUNCTION {
  namespace esimd = sycl::ext::intel::esimd;
#ifdef XENITHIUM_POLL_FENCE_SYSTEM
  esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
#else
  esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::group>();
#endif
}

}  // namespace xenithium::kernels
