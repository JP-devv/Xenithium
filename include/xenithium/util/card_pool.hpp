// Copyright (c) Xenithium contributors.
// A pool that runs fn(i) for every i in [0, n) at once: i = 0 on the calling thread, the others on n - 1 threads of
// their own. Between calls the threads spin for a short while (a prompt call's phases come every few hundred
// microseconds), then sleep on an atomic wait. Used to submit each card's launches from its own host thread: one
// thread submitting every card's launches of a five-card prompt call is busy the whole call.
#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <thread>
#include <utility>
#include <type_traits>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace xenithium::util {

class CardPool {
 public:
  explicit CardPool(int n) : n_(n < 1 ? 1 : n), err_(static_cast<size_t>(n_)) {
    for (int i = 1; i < n_; ++i) th_.emplace_back([this, i] { loop(i); });
  }
  ~CardPool() {
    stop_.store(true, std::memory_order_release);
    gen_.fetch_add(1, std::memory_order_acq_rel);
    gen_.notify_all();
    for (auto &t : th_) t.join();
  }
  CardPool(const CardPool &) = delete;
  CardPool &operator=(const CardPool &) = delete;

  [[nodiscard]] int size() const { return n_; }

  // fn(i) for every i at once; returns once every call has; rethrows the first exception (by index).
  template <class F>
  void run(F &&fn) {
    if (n_ == 1) {
      fn(0);
      return;
    }
    using Fn = std::remove_reference_t<F>;
    ctx_ = const_cast<void *>(static_cast<const void *>(&fn));
    call_ = [](void *c, int i) { (*static_cast<Fn *>(c))(i); };
    left_.store(n_ - 1, std::memory_order_relaxed);
    gen_.fetch_add(1, std::memory_order_acq_rel);
    gen_.notify_all();
    try {
      fn(0);
    } catch (...) {
      err_[0] = std::current_exception();
    }
    for (int spins = 0; left_.load(std::memory_order_acquire) != 0; ++spins) {
      if (spins < kSpinPolls) pause();
      else std::this_thread::yield();
    }
    for (auto &e : err_)
      if (e) {
        const std::exception_ptr x = std::move(e);  // (the slots are cleared for the next call before it is rethrown)
        for (auto &f : err_) f = nullptr;
        std::rethrow_exception(x);
      }
  }

 private:
  static constexpr int kSpinPolls = 1 << 14;
  static constexpr auto kSpinFor = std::chrono::microseconds(1500);  // a worker's spin before it sleeps
  static void pause() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
  }
  void loop(int i) {
    uint64_t seen = gen_.load(std::memory_order_acquire);
    for (;;) {
      uint64_t g = gen_.load(std::memory_order_acquire);
      if (g == seen) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int k = 0; (g = gen_.load(std::memory_order_acquire)) == seen; ++k) {
          pause();
          if ((k & 63) == 63 && std::chrono::steady_clock::now() - t0 > kSpinFor) {
            gen_.wait(seen, std::memory_order_acquire);
          }
        }
      }
      seen = g;
      if (stop_.load(std::memory_order_acquire)) return;
      try {
        call_(ctx_, i);
      } catch (...) {
        err_[static_cast<size_t>(i)] = std::current_exception();
      }
      left_.fetch_sub(1, std::memory_order_acq_rel);
    }
  }

  int n_;
  std::vector<std::thread> th_;
  std::vector<std::exception_ptr> err_;
  std::atomic<uint64_t> gen_{0};
  std::atomic<int> left_{0};
  std::atomic<bool> stop_{false};
  void *ctx_ = nullptr;
  void (*call_)(void *, int) = nullptr;
};

}  // namespace xenithium::util
