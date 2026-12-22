#include "xenithium/rt/fabric.hpp"

#include <algorithm>
#include <cstdio>
#include <future>
#include <mutex>
#include <stdexcept>
#include <thread>

#include <sycl/ext/oneapi/backend/level_zero.hpp>

#include "xenithium/rt/card.hpp"
#include "xenithium/rt/device.hpp"
#include "xenithium/util/env.hpp"

namespace xenithium {

namespace {
// Every constructed Fabric, for drain_all. Never destroyed: it is read when the process is about to exit.
struct Live {
  std::mutex mu;
  std::vector<Fabric *> all;
};
Live &live() {
  static Live *const l = new Live;
  return *l;
}
}  // namespace

Fabric::Fabric(Fabric &parent, size_t r) : ranks_{parent.ranks_.at(r)}, profiling_(parent.profiling_) {
  devs_.push_back(parent.devs_[r]);
  sdevs_.push_back(parent.sdevs_[r]);
  sctx_ = std::make_unique<sycl::context>(parent.cctx_[r]);
  ctx_ = l0::Context::borrow(sycl::get_native<sycl::backend::ext_oneapi_level_zero>(*sctx_));
  cctx_.push_back(*sctx_);
  compute_.push_back(parent.compute_[r]);
  const l0::QueueFamily fam = l0::query_queue_families(devs_[0]);
  copy_.emplace_back(ctx_.handle(), devs_[0], static_cast<uint32_t>(fam.copy), "copy");
  Live &l = live();
  const std::lock_guard lk(l.mu);
  l.all.push_back(this);
}

Fabric::~Fabric() {
  Live &l = live();
  const std::lock_guard lk(l.mu);
  std::erase(l.all, this);
}

bool Fabric::drain_all(std::chrono::milliseconds limit) {
  auto done = std::make_shared<std::promise<void>>();
  std::future<void> waited = done->get_future();
  std::thread([done] {
    Live &l = live();
    const std::lock_guard lk(l.mu);  // (a Fabric cannot go while its queues are waited)
    for (Fabric *f : l.all)
      for (size_t r = 0; r < f->size(); ++r) {
        try {
          f->copy_[r].wait();
        } catch (...) {  // (a queue that cannot be waited: nothing to wait for)
        }
        try {
          f->compute_[r].wait();
        } catch (...) {
        }
      }
    done->set_value();
  }).detach();
  return waited.wait_for(limit) == std::future_status::ready;
}

sycl::property_list Fabric::queue_props(bool profiling) {
  if (profiling) return sycl::property_list{sycl::property::queue::in_order(), sycl::property::queue::enable_profiling()};
  return sycl::property_list{sycl::property::queue::in_order()};
}

Fabric::Fabric(const l0::Loader &loader, std::vector<size_t> ranks, bool profiling) : ranks_(std::move(ranks)), profiling_(profiling) {
  // one device = a single-card deployment (no peer link: alloc_mailbox makes nothing resident elsewhere)
  if (ranks_.empty()) throw std::runtime_error("fabric: no device");
  for (size_t r : ranks_)  // e.g. TP2 on a one-card host: name it, not an out_of_range from the device table
    if (r >= loader.size())
      throw std::runtime_error("fabric: device " + std::to_string(r) + " requested, " + std::to_string(loader.size()) + " visible (" +
                               std::to_string(ranks_.size()) + " card(s) needed)");

  // name every card (and refuse a bad XEN_EMU_CARD / XEN_LAUNCH_PROFILE) before anything is allocated on it
  std::vector<l0::DeviceInfo> infos;
  for (size_t r : ranks_) {
    rt::log_card(r, loader.info(r));
    infos.push_back(loader.info(r));
  }
  const rt::FabricProfile profile = rt::resolve_fabric(infos);
  pair_rows_ = profile.pair_rows;

  for (size_t r : ranks_) {
    devs_.push_back(loader.device(r));
    sdevs_.push_back(find_sycl_device(loader.device(r)));
  }
  for (size_t i = 0; i < sdevs_.size(); ++i) rt::install_launch_profile(sdevs_[i], profile.per_card[i]);

  // One SYCL context over all ranks (the only way a kernel may later touch a
  // peer-written buffer); Level Zero borrows its native handle.
  sctx_ = std::make_unique<sycl::context>(sdevs_);
  ctx_ = l0::Context::borrow(sycl::get_native<sycl::backend::ext_oneapi_level_zero>(*sctx_));

  // One SYCL context per card over that same native context (see card_context in the header: the runtime's fast kernel
  // cache leaks host RAM on every launch when one SYCL context holds both cards). A one-card fabric keeps sctx_.
  const auto native = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(*sctx_);
  cctx_.reserve(sdevs_.size());
  for (size_t i = 0; i < sdevs_.size(); ++i) {
    if (sdevs_.size() == 1) {
      cctx_.push_back(*sctx_);
    } else {
      cctx_.push_back(sycl::make_context<sycl::backend::ext_oneapi_level_zero>(
          {native, {sdevs_[i]}, sycl::ext::oneapi::level_zero::ownership::keep}));
    }
  }

  const sycl::property_list props = queue_props(profiling_);
  compute_.reserve(sdevs_.size());
  copy_.reserve(sdevs_.size());
  for (size_t i = 0; i < sdevs_.size(); ++i) {
    compute_.emplace_back(cctx_[i], sdevs_[i], props);
    const l0::QueueFamily fam = l0::query_queue_families(devs_[i]);
    copy_.emplace_back(ctx_.handle(), devs_[i], static_cast<uint32_t>(fam.copy), "copy");
  }
  Live &l = live();
  const std::lock_guard lk(l.mu);
  l.all.push_back(this);
}

void *Fabric::alloc(size_t r, size_t bytes) {
  if (r < kAllocTally) alloc_bytes_[r].fetch_add(bytes, std::memory_order_relaxed);
  void *p = ctx_.alloc(bytes, l0::MemKind::Device, devs_.at(r));
  // a refusal is no error here: the buffer then becomes resident at its first use, as it would without the call
  (void)zeContextMakeMemoryResident(ctx_.handle(), devs_[r], p, bytes);
  return p;
}

void *Fabric::alloc_mailbox(size_t r, size_t bytes) {
  static const bool trace = util::env_int_or("XEN_VRAM_TRACE", 0) >= 2;
  if (trace && r == 0 && bytes >= (1u << 20)) std::fprintf(stderr, "alloc-trace card 0: %8.1f MiB mailbox\n", static_cast<double>(bytes) / 1048576.0);
  void *p = alloc(r, bytes);
  for (size_t o = 0; o < devs_.size(); ++o) {
    if (o == r) continue;
    if (zeContextMakeMemoryResident(ctx_.handle(), devs_[o], p, bytes) != ZE_RESULT_SUCCESS) {
      release(p);
      throw std::runtime_error("fabric: zeContextMakeMemoryResident failed for a mailbox");
    }
  }
  if (devs_.size() > 1) {  // the export (header): after the residency, as measured
    ze_ipc_mem_handle_t h{};
    if (zeMemGetIpcHandle(ctx_.handle(), p, &h) != ZE_RESULT_SUCCESS) {
      release(p);
      throw std::runtime_error("fabric: zeMemGetIpcHandle failed for a mailbox");
    }
    exported_.emplace(p, h);
  }
  return p;
}

void Fabric::ready_for_peer_copies(size_t r, std::span<void *const> ps) {
  compute(r).wait();
  const auto free_line = [this](void *line) { release(line); };
  for (size_t o = 0; o < devs_.size(); ++o) {
    if (o == r) continue;
    // a line on the copying card: each p's first bytes go there and come back unchanged (in order on q)
    const std::unique_ptr<void, decltype(free_line)> line(alloc(o, kPeerCopyReadyBytes), free_line);
    sycl::queue &q = compute(o);
    for (void *p : ps) {
      q.memcpy(line.get(), p, kPeerCopyReadyBytes);
      q.memcpy(p, line.get(), kPeerCopyReadyBytes);
    }
    q.wait();
  }
}

void Fabric::release(void *ptr) {
  if (auto it = exported_.find(ptr); it != exported_.end()) {
    (void)zeMemPutIpcHandle(ctx_.handle(), it->second);
    exported_.erase(it);
  }
  ctx_.free(ptr);
}

bool Fabric::can_access(size_t from, size_t to) const {
  ze_bool_t can = 0;
  if (zeDeviceCanAccessPeer(ze_device(from), ze_device(to), &can) != ZE_RESULT_SUCCESS) return false;
  return can != 0;
}

uint32_t Fabric::p2p_flags(size_t from, size_t to) const {
  ze_device_p2p_properties_t props{};
  props.stype = ZE_STRUCTURE_TYPE_DEVICE_P2P_PROPERTIES;
  if (zeDeviceGetP2PProperties(ze_device(from), ze_device(to), &props) != ZE_RESULT_SUCCESS) return 0;
  return props.flags;
}

}  // namespace xenithium
