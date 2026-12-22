// Xenithium · one Level Zero context over several cards.
// The all-reduce needs this and nothing else does: Level Zero only permits a
// peer copy between devices that share a context, and the design's wire is a peer
// write into the other card's mailbox plus a reduce fused into the local kernel.
#pragma once

#include <level_zero/ze_api.h>
#include <sycl/sycl.hpp>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <memory>
#include <span>
#include <unordered_map>
#include <vector>

#include "xenithium/rt/l0.hpp"
#include "xenithium/rt/pair_rows.hpp"

namespace xenithium {

class Fabric {
 public:
  // profiling: the compute queues record event timestamps (probes and tests read them). Servers pass false unless a
  // profile is requested: every submit to a profiling queue costs extra host time.
  Fabric(const l0::Loader &loader, std::vector<size_t> ranks, bool profiling = true);
  // Card r of `parent` as a one-card fabric: the same native context, SYCL context and compute queue, so either one's
  // memory and events serve the other's launches. The parent outlives it.
  Fabric(Fabric &parent, size_t r);
  ~Fabric();
  // Waits, at most `limit`, for what the compute and copy queues of every live Fabric still run; true if they all
  // finished. For a process about to exit without unwinding (the server ends an uncaught load error with _Exit): a
  // card left with a running copy has its copy engine reset by the kernel when the process goes (xe logs
  // "Engine reset: engine_class=bcs"). The waits run on a helper thread, because a queue's own wait has no limit and a
  // lost device may never answer.
  static bool drain_all(std::chrono::milliseconds limit);
  bool profiling() const { return profiling_; }
  // the property list of a compute queue (in order, plus profiling when on); side queues of a model take the same
  static sycl::property_list queue_props(bool profiling);

  size_t size() const { return ranks_.size(); }
  // Two cards: how a call's rows divide between them (rt/pair_rows.hpp: the halves for cards that are alike, by
  // compute weight for unlike ones, or the form XEN_LAUNCH_FORMS forces); the halves for any other card count. A model
  // whose row split moves no bit copies it into its split sums (kernels::PairSplit::rows).
  const rt::PairRows &pair_rows() const { return pair_rows_; }
  size_t rank_index(size_t r) const { return ranks_.at(r); }
  ze_device_handle_t ze_device(size_t r) const { return devs_.at(r); }
  ze_context_handle_t ze_context() const { return ctx_.handle(); }
  // The SYCL context over every card: Level Zero borrows its native handle (allocations, peer residency). Queues do not
  // use it: they take card_context(r).
  sycl::context &sycl_context() { return *sctx_; }
  // The SYCL context of card r's queues: made from the same native Level Zero context (so USM and peer-resident mailboxes
  // are shared), holding only card r. With one SYCL context over both cards the oneAPI 2026.1 / 2026.2 runtime's fast
  // kernel cache misses on every launch of a kernel that runs on both cards, and every miss appends an entry it never
  // frees (KernelProgramCache:saveKernel), so the host RAM grows without bound. Every queue of card r (compute, side,
  // snapshot, graphs) must use this context: a queue on sycl_context brings the leak back and its events would cross
  // contexts.
  sycl::context &card_context(size_t r) { return cctx_.at(r); }
  sycl::device &device(size_t r) { return sdevs_.at(r); }
  sycl::queue &compute(size_t r) { return compute_.at(r); }
  l0::Queue &copy(size_t r) { return copy_.at(r); }

  // Device memory on rank r, resident at once: the free-VRAM query (l0::vram_state) counts a buffer only once it is
  // resident, and the driver may leave that to the first kernel or copy that reads it. A load that sized the hot
  // experts or a KV pool by the free VRAM would hand out the memory of the buffers no kernel had touched yet.
  // (Diagnostic: each rank's total so far, allocated(); XEN_VRAM_TRACE's per-card totals.)
  void *alloc(size_t r, size_t bytes);
  static constexpr size_t kAllocTally = 8;
  size_t allocated(size_t r) const { return r < kAllocTally ? alloc_bytes_[r].load(std::memory_order_relaxed) : 0; }
  void *alloc_host(size_t bytes, l0::MemKind kind = l0::MemKind::Host) { return ctx_.alloc(bytes, kind, nullptr); }
  // Device memory on rank r that kernels on the other ranks may also store to / load
  // from: made resident on every rank, then exported (an IPC handle, kept until release). Without the residency a
  // peer kernel access faults and the device is lost; without the export some of a peer's stores land wrong (whole
  // 64-byte pieces read back as zeros or stale words, no timeout: a two-card exchange of 20,000 rounds x 64 slots
  // got 68-4,000 wrong slots per run, 0 once exported). Mailboxes only: peer residency may mirror the buffer
  // into host RAM (compute-runtime #968), so keep these small.
  void *alloc_mailbox(size_t r, size_t bytes);
  // Readies device memory of rank r (from alloc, at least kPeerCopyReadyBytes) for copies that the other ranks' queues
  // make into it (the four-card copy path, kernels/comm/wire.hpp). The first copy a card makes into another card's
  // plain allocation has the runtime export it, import and bind it on the copying card, and the host blocks until the
  // owner card's queue is idle; in a step the owner is then spinning on that copy's own flag, so the exchange waits out
  // its spin limit and reports a timeout (measured: a 1,000 ms submit, the owner's wait limit, on the first copy of
  // each buffer). Here every other card copies kPeerCopyReadyBytes out of p and back while the queues are idle, so the
  // step's copies find p mapped (one 64-byte copy each way took 0.2-1.2 ms). p keeps its contents; it must have no
  // write pending on another queue than rank r's compute queue (that one is waited).
  void ready_for_peer_copies(size_t r, void *p) { ready_for_peer_copies(r, std::span<void *const>(&p, 1)); }
  // The same for several buffers of rank r: one wait for its queue, one line and one wait per other rank.
  void ready_for_peer_copies(size_t r, std::span<void *const> ps);
  static constexpr size_t kPeerCopyReadyBytes = 64;  // one cache line
  void release(void *ptr);

  // Driver's answer, not a promise: a peer copy across VMM blocks can still hang
  // (compute-runtime #995), which is exactly what the probe is for.
  bool can_access(size_t from, size_t to) const;
  uint32_t p2p_flags(size_t from, size_t to) const;

 private:
  std::atomic<size_t> alloc_bytes_[kAllocTally] = {};
  std::vector<size_t> ranks_;
  bool profiling_ = true;
  rt::PairRows pair_rows_;
  std::vector<ze_device_handle_t> devs_;
  std::vector<sycl::device> sdevs_;
  std::unique_ptr<sycl::context> sctx_;
  std::vector<sycl::context> cctx_;  // [rank]: card_context
  l0::Context ctx_;
  std::vector<sycl::queue> compute_;
  std::vector<l0::Queue> copy_;
  std::unordered_map<void *, ze_ipc_mem_handle_t> exported_;  // alloc_mailbox's exports, put back on release
};

}  // namespace xenithium
