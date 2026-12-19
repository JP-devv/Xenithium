// Xenithium · device side of the two-card mailbox (private to src/kernels).
//
// Every 32-bit word of a slot is its own flag: `empty` until the peer's (uncached) store lands. A
// receiver spins on its own inbox until no word is empty (time-bounded: on timeout it sets *error
// and returns NaN words), then empties the slot for the next call on this parity.
//
// The many-row sums use it as a reduce-scatter + all-gather. Per (row, 64-column chunk)
// one card owns the chunk (mail_owner): the other card sends its fp32 partial, the owner adds it to
// its own, finishes the row piece and sends the bf16 result back (32 words of bf16 pairs). fp32 addition
// commutes, so the result does not depend on which card owns a chunk; each card sends 64 + 32 words per 2 chunks.
#pragma once

#include <algorithm>
#include <cstdint>

#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/kernels/comm/wire.hpp"  // WireQuad
#include "xenithium/util/env.hpp"

namespace xenithium::kernels::mail {

namespace esimd = sycl::ext::intel::esimd;

inline constexpr uint32_t kNanWord = 0x7fc00000u;      // fp32 quiet NaN: never the empty pattern
inline constexpr uint32_t kNanPairWord = 0x7fc07fc0u;  // two bf16 quiet NaNs

inline constexpr auto kUc = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>, esimd::cache_hint_L2<esimd::cache_hint::uncached>,
                                              esimd::alignment<128>};

// The card that finishes chunk `chunk` (both cards agree; alternate chunks balance the work).
inline bool mail_owner(int chunk, int card) SYCL_ESIMD_FUNCTION { return (chunk & 1) == (card & 1); }

template <int N>
inline void mail_send(uint32_t *peer_slot, esimd::simd<uint32_t, N> words, uint32_t empty, uint32_t nan_word) SYCL_ESIMD_FUNCTION {
  words.merge(esimd::simd<uint32_t, N>(nan_word), words == empty);
  esimd::block_store<uint32_t, N>(peer_slot, words, kUc);
}

template <int N>
inline esimd::simd<uint32_t, N> mail_take(uint32_t *slot, uint32_t empty, uint64_t wait_cycles, uint32_t *error, uint32_t nan_word) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, N> got = esimd::block_load<uint32_t, N>(slot, kUc);
  bool ok = !(got == empty).any();
  if (!ok) {
    const uint64_t t0 = esimd::rdtsc();
    while (!ok) {
      esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::group>();  // (poll: group scope)
      got = esimd::block_load<uint32_t, N>(slot, kUc);
      ok = !(got == empty).any();
      if (!ok && esimd::rdtsc() - t0 > wait_cycles) break;
    }
  }
  if (!ok) {
    error[0] = 1u;
    got = nan_word;
  }
  esimd::block_store<uint32_t, N>(slot, esimd::simd<uint32_t, N>(empty), kUc);
  return got;
}

// bf16 values packed two per word (element 2i in the low half), and back.
template <int N>
inline esimd::simd<uint32_t, N / 2> pack_bf16(esimd::simd<sycl::ext::oneapi::bfloat16, N> v) SYCL_ESIMD_FUNCTION {
  return v.template bit_cast_view<uint32_t>().read();
}
template <int N>
inline esimd::simd<sycl::ext::oneapi::bfloat16, N> unpack_bf16(esimd::simd<uint32_t, N / 2> w) SYCL_ESIMD_FUNCTION {
  return w.template bit_cast_view<sycl::ext::oneapi::bfloat16>().read();
}

// N words of a slot, sent / taken in messages of at most 128 words (the LSC block limit).
inline constexpr int kMailMsgWords = 128;
template <int N>
inline void mail_send_words(uint32_t *peer_slot, esimd::simd<uint32_t, N> words, uint32_t empty, uint32_t nan_word) SYCL_ESIMD_FUNCTION {
  constexpr int P = N < kMailMsgWords ? N : kMailMsgWords;
#pragma unroll
  for (int p = 0; p < N / P; ++p) mail_send<P>(peer_slot + p * P, esimd::simd<uint32_t, P>(words.template select<P, 1>(p * P)), empty, nan_word);
}
template <int N>
inline esimd::simd<uint32_t, N> mail_take_words(uint32_t *slot, uint32_t empty, uint64_t wait_cycles, uint32_t *error, uint32_t nan_word) SYCL_ESIMD_FUNCTION {
  constexpr int P = N < kMailMsgWords ? N : kMailMsgWords;
  esimd::simd<uint32_t, N> got;
#pragma unroll
  for (int p = 0; p < N / P; ++p) got.template select<P, 1>(p * P) = mail_take<P>(slot + p * P, empty, wait_cycles, error, nan_word);
  return got;
}

// One hop of the four-card sum (TP4; comm/wire.hpp, WireQuad): this card's fp32 values to the peer's
// slot, the peer's from this card's slot, and their sum. fp32 addition commutes, so both cards of the hop hold the same
// bits; two hops (partner card ^ 1, then the other pair card ^ 2) give (p0 + p1) + (p2 + p3) on every card.
template <int N>
inline esimd::simd<float, N> quad_hop(esimd::simd<float, N> mine, uint32_t *peer_slot, uint32_t *slot, uint32_t empty, uint64_t wait_cycles,
                                      uint32_t *error) SYCL_ESIMD_FUNCTION {
  mail_send_words<N>(peer_slot, mine.template bit_cast_view<uint32_t>().read(), empty, kNanWord);
  esimd::simd<uint32_t, N> got = mail_take_words<N>(slot, empty, wait_cycles, error, kNanWord);  // (bit_cast_view needs a non-const lvalue)
  return mine + esimd::simd<float, N>(got.template bit_cast_view<float>().read());
}

// The three inboxes one card of a four-card wire touches, resolved on the host (a kernel indexes no array by its card).
// A five-card wire (the penta, comm/wire.hpp WireQuad) adds card 4's inbox for cards 0..3 (sat), and for card 4 itself
// (own = its inbox) cards 0 and 1's (q0, q1).
struct QuadPeers {
  uint32_t *own = nullptr, *partner = nullptr, *other = nullptr;  // card, card ^ 1, card ^ 2
  uint32_t *sat = nullptr, *q0 = nullptr, *q1 = nullptr;
  int card = 0;
  bool penta = false;
  bool silent = false;  // (penta) card 4's partial is zeros: it sends none (WireQuad::silent)
};
inline QuadPeers quad_peers(const WireQuad &qd) {
  QuadPeers p;
  p.card = qd.card;
  p.penta = qd.cards == kCardsMax;
  p.silent = p.penta && qd.silent == kCardsMax - 1;
  if (qd.card < kWireCardsMax) {
    p.own = qd.inbox[static_cast<size_t>(qd.card)], p.partner = qd.inbox[static_cast<size_t>(qd.card ^ 1)], p.other = qd.inbox[static_cast<size_t>(qd.card ^ 2)];
    if (p.penta) p.sat = qd.inbox[4];
  } else {
    p.own = qd.inbox[4], p.q0 = qd.inbox[0], p.q1 = qd.inbox[1];
  }
  return p;
}
// Hop 2 of the fp32 four-card sum: the pair's sum `pair` with the other pair (slot region at + hop_words).
template <int N>
inline esimd::simd<float, N> quad_hop2(esimd::simd<float, N> pair, QuadPeers p, size_t at, size_t hop_words, uint32_t empty, uint64_t wait_cycles,
                                       uint32_t *error) SYCL_ESIMD_FUNCTION {
  return quad_hop<N>(pair, p.other + at + hop_words, p.own + at + hop_words, empty, wait_cycles, error);
}
// v unchanged, but opaque to the compiler's floating-point rewrites: an XOR of its bits with zero,
// a runtime zero the caller passes in as a kernel argument. The build's fast floating point may reassociate a
// four-operand sum and fold a later add into it; with this the four-card sums keep the mailbox's
// (p0 + p1) + (p2 + p3), then + the shared term, exactly, in every kernel that writes them.
template <int N>
inline esimd::simd<float, N> opaque(esimd::simd<float, N> v, uint32_t zero) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, N> b = v.template bit_cast_view<uint32_t>();
  b ^= zero;
  return b.template bit_cast_view<float>();
}

// The five-card sum (comm/wire.hpp, the penta): ((p0 + p1) + p4) + (p2 + p3) on every card. Slot regions at `at` +
// k x hop_words: k = 0, 1 the quad's hops, 2 = p4 (on cards 0 and 1), 3 = pair01 / 4 = pair23 (on card 4).
// zero: a runtime 0 (opaque).
template <int N>
inline esimd::simd<float, N> penta_sum(esimd::simd<float, N> v, QuadPeers p, size_t at, size_t hop_words, uint32_t empty, uint64_t wait_cycles,
                                       uint32_t *error, uint32_t zero) SYCL_ESIMD_FUNCTION {
  if (p.card == 4) {
    const esimd::simd<uint32_t, N> mine = v.template bit_cast_view<uint32_t>().read();
    if (!p.silent) {
      mail_send_words<N>(p.q0 + at + 2 * hop_words, mine, empty, kNanWord);
      mail_send_words<N>(p.q1 + at + 2 * hop_words, mine, empty, kNanWord);
    }
    esimd::simd<uint32_t, N> g0 = mail_take_words<N>(p.own + at + 3 * hop_words, empty, wait_cycles, error, kNanWord);
    esimd::simd<uint32_t, N> g1 = mail_take_words<N>(p.own + at + 4 * hop_words, empty, wait_cycles, error, kNanWord);
    const esimd::simd<float, N> pair01 = g0.template bit_cast_view<float>().read(), pair23 = g1.template bit_cast_view<float>().read();
    return opaque<N>(pair01 + v, zero) + pair23;
  }
  esimd::simd<float, N> pair = quad_hop<N>(v, p.partner + at, p.own + at, empty, wait_cycles, error);
  // the pair's sum to card 4: chunk by chunk (at / N, the item's index) from one card of the pair or the other
  if ((p.card & 1) == static_cast<int>((at / N) & 1))
    mail_send_words<N>(p.sat + at + (p.card < 2 ? 3 : 4) * hop_words, pair.template bit_cast_view<uint32_t>().read(), empty, kNanWord);
  if (p.card < 2) {
    esimd::simd<float, N> p4;
    if (p.silent) {
      p4 = opaque<N>(esimd::simd<float, N>(0.f), zero);  // card 4's zeros, unknown to the compiler: the add stays
    } else {
      esimd::simd<uint32_t, N> g = mail_take_words<N>(p.own + at + 2 * hop_words, empty, wait_cycles, error, kNanWord);
      p4 = g.template bit_cast_view<float>().read();
    }
    pair = opaque<N>(pair + p4, zero);
  }
  return quad_hop2<N>(pair, p, at, hop_words, empty, wait_cycles, error);
}

// The whole fp32 four-card sum of this card's values v: (p0 + p1) + (p2 + p3); a five-card wire: the penta's
// ((p0 + p1) + p4) + (p2 + p3) (its runtime zero from the wait bound, a kernel argument far below 2^63).
template <int N>
inline esimd::simd<float, N> quad_sum(esimd::simd<float, N> v, QuadPeers p, size_t at, size_t hop_words, uint32_t empty, uint64_t wait_cycles,
                                      uint32_t *error) SYCL_ESIMD_FUNCTION {
  if (p.penta) return penta_sum<N>(v, p, at, hop_words, empty, wait_cycles, error, static_cast<uint32_t>(wait_cycles >> 63));
  const esimd::simd<float, N> pair = quad_hop<N>(v, p.partner + at, p.own + at, empty, wait_cycles, error);
  return quad_hop2<N>(pair, p, at, hop_words, empty, wait_cycles, error);
}

// ---- a decode step's rows by owner (comm/wire.hpp) --------------------------------------------------------------------
// Every card's inbox of one use and this card's index, resolved on the host.
struct OwnerBoxes {
  uint32_t *of[kCardsMax] = {};
  int card = 0;
  int cards = kWireCardsMax;
};
inline OwnerBoxes owner_boxes(const OwnerMail &m) {
  OwnerBoxes b;
  for (int c = 0; c < kCardsMax; ++c) b.of[c] = m.inbox[static_cast<size_t>(c)];
  b.card = m.card;
  b.cards = m.cards;
  return b;
}
// The owner sum's slot of (source card, the owner's row `own_row`) in the owner's inbox; n = the sum's columns.
inline size_t owner_sum_at(int parity, int src, int own_row, int n) SYCL_ESIMD_FUNCTION {
  return ((static_cast<size_t>(parity) * kCardsMax + src) * kOwnerRowsMax + own_row) * static_cast<size_t>(n);
}
// N words of each of the five sources' slots but `skip`'s, taken together: one load of every slot, then a spin over the
// incomplete ones (one fence a round, not one wait per source), as mail_take does for one. N % 128 == 0 or N < 128.
template <int N>
inline void take_five(esimd::simd<uint32_t, N> (&g)[kCardsMax], uint32_t *const (&slot)[kCardsMax], int skip, uint32_t empty, uint64_t wait_cycles,
                      uint32_t *error, uint32_t nan_word) SYCL_ESIMD_FUNCTION {
  constexpr int P = N < kMailMsgWords ? N : kMailMsgWords;
  auto load = [&](int s) SYCL_ESIMD_FUNCTION {
#pragma unroll
    for (int m = 0; m < N / P; ++m) g[s].template select<P, 1>(m * P) = esimd::block_load<uint32_t, P>(slot[s] + m * P, kUc);
  };
  auto missing = [&](int s) SYCL_ESIMD_FUNCTION { return s != skip && (g[s] == empty).any(); };
#pragma unroll
  for (int s = 0; s < kCardsMax; ++s)
    if (s != skip) load(s);
  bool wait = false;
#pragma unroll
  for (int s = 0; s < kCardsMax; ++s) wait = wait || missing(s);
  if (wait) {
    const uint64_t t0 = esimd::rdtsc();
    while (wait) {
      esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::group>();  // (poll: group scope)
      wait = false;
#pragma unroll
      for (int s = 0; s < kCardsMax; ++s)
        if (missing(s)) {
          load(s);
          wait = wait || missing(s);
        }
      if (wait && esimd::rdtsc() - t0 > wait_cycles) {
        error[0] = 1u;
#pragma unroll
        for (int s = 0; s < kCardsMax; ++s)
          if (missing(s)) g[s] = nan_word;
        break;
      }
    }
  }
#pragma unroll
  for (int s = 0; s < kCardsMax; ++s)
    if (s != skip)
#pragma unroll
      for (int m = 0; m < N / P; ++m) esimd::block_store<uint32_t, P>(slot[s] + m * P, esimd::simd<uint32_t, P>(empty), kUc);
}
// The five-card order of p[0..4] (the penta's): ((p0 + p1) + p4) + (p2 + p3), each partial sum opaque.
template <int N>
inline esimd::simd<float, N> five_sum(const esimd::simd<float, N> (&p)[kCardsMax], uint32_t zero) SYCL_ESIMD_FUNCTION {
  return opaque<N>(opaque<N>(p[0] + p[1], zero) + p[4], zero) + opaque<N>(p[2] + p[3], zero);
}
// The decode sums' 16-bit operands (PairWire::half16): the IEEE half of a partial, clamped to the half range (as the
// prompt wire's, split::to_half_wire at scale 1), and the value every card adds for it.
inline constexpr float kHalfMax = 65504.f;
inline constexpr uint32_t kNanHalfPair = 0x7e007e00u;  // two half quiet NaNs: never the empty pattern
template <int N>
inline esimd::simd<sycl::half, N> to_half(esimd::simd<float, N> v) SYCL_ESIMD_FUNCTION {
  const esimd::simd<float, N> hi(kHalfMax), lo(-kHalfMax);
  const esimd::simd<float, N> sc = esimd::max(esimd::min(v, hi), lo);
  const esimd::simd<sycl::half, N> hv = sc;
  return hv;
}
template <int N>
inline esimd::simd<float, N> half_value(esimd::simd<float, N> v) SYCL_ESIMD_FUNCTION {
  return esimd::simd<float, N>(to_half<N>(v));
}
// One item of an owner sum: this card's fp32 partial `acc` of row r, columns [c0, c0 + N) of n. A card that does not
// own the row sends it to the owner and returns false. The owner takes the three other cards' partials, leaves
// (p0 + p1) + (p2 + p3) in acc - the four-card mailbox's order, operands by card index, each pair's sum opaque so the
// build's fast floating point cannot reassociate the four - and returns true. zero: a runtime 0 (see opaque).
template <int N>
inline bool owner_sum(esimd::simd<float, N> &acc, const OwnerBoxes &b, int r, int rows, int n, int c0, int parity, uint32_t empty, uint64_t wait_cycles,
                      uint32_t *error, uint32_t zero, bool half = false) SYCL_ESIMD_FUNCTION {
  const int C = b.cards;
  const int owner = row_owner(r, rows, C), own_row = r - rows * owner / C;
  if (half) {  // (PairWire::half16) the halves packed two per word in the first half of the item's slot words
    esimd::simd<sycl::half, N> hv = to_half<N>(acc);
    if (owner != b.card) {
      mail_send_words<N / 2>(b.of[owner] + owner_sum_at(parity, b.card, own_row, n) + c0 / 2, hv.template bit_cast_view<uint32_t>().read(), empty, kNanHalfPair);
      return false;
    }
    uint32_t *slot[kCardsMax];
#pragma unroll
    for (int s = 0; s < kCardsMax; ++s) slot[s] = b.of[b.card] + owner_sum_at(parity, s < C ? s : b.card, own_row, n) + c0 / 2;
    esimd::simd<uint32_t, N / 2> g[kCardsMax];
    if (C == kCardsMax) {
      take_five<N / 2>(g, slot, b.card, empty, wait_cycles, error, kNanHalfPair);
    } else {
#pragma unroll
      for (int s = 0; s < kWireCardsMax; ++s)
        if (s != b.card) g[s] = mail_take_words<N / 2>(slot[s], empty, wait_cycles, error, kNanHalfPair);
    }
    esimd::simd<float, N> p5[kCardsMax];
#pragma unroll
    for (int s = 0; s < kCardsMax; ++s) {
      if (s == b.card) {
        p5[s] = esimd::simd<float, N>(hv);
      } else if (s < C) {
        const esimd::simd<sycl::half, N> gh = g[s].template bit_cast_view<sycl::half>().read();
        p5[s] = esimd::simd<float, N>(gh);
      }
    }
    acc = C == kCardsMax ? five_sum<N>(p5, zero) : opaque<N>(p5[0] + p5[1], zero) + opaque<N>(p5[2] + p5[3], zero);
    return true;
  }
  if (owner != b.card) {
    mail_send_words<N>(b.of[owner] + owner_sum_at(parity, b.card, own_row, n) + c0, acc.template bit_cast_view<uint32_t>().read(), empty, kNanWord);
    return false;
  }
  if (C == kCardsMax) {  // five cards: the four other partials taken together, the penta's order
    uint32_t *slot[kCardsMax];
#pragma unroll
    for (int s = 0; s < kCardsMax; ++s) slot[s] = b.of[b.card] + owner_sum_at(parity, s, own_row, n) + c0;
    esimd::simd<uint32_t, N> g[kCardsMax];
    take_five<N>(g, slot, b.card, empty, wait_cycles, error, kNanWord);
    esimd::simd<float, N> p5[kCardsMax];
#pragma unroll
    for (int s = 0; s < kCardsMax; ++s) p5[s] = s == b.card ? acc : esimd::simd<float, N>(g[s].template bit_cast_view<float>().read());
    acc = five_sum<N>(p5, zero);
    return true;
  }
  esimd::simd<float, N> p[kWireCardsMax];
#pragma unroll
  for (int s = 0; s < kWireCardsMax; ++s) {
    if (s == b.card) {
      p[s] = acc;
    } else {
      esimd::simd<uint32_t, N> got = mail_take_words<N>(b.of[b.card] + owner_sum_at(parity, s, own_row, n) + c0, empty, wait_cycles, error, kNanWord);
      p[s] = got.template bit_cast_view<float>().read();
    }
  }
  acc = opaque<N>(p[0] + p[1], zero) + opaque<N>(p[2] + p[3], zero);
  return true;
}

// ---- the five-card sum of 16-bit operands in one hop (decode steps of 1-5 rows) --------------------------------------
// The rows up to which a five-card sum of 16-bit operands (PairWire::half16) runs in one hop (XEN_PENTA1_ROWS, at
// most 5: the tree's 64 / 128-column items; 0 = never, the three-hop tree).
inline int penta_one_rows() {
  static const int v = std::clamp(util::env_int_or("XEN_PENTA1_ROWS", 5), 0, 5);
  return v;
}
inline bool penta_one_on(const WireQuad &qd, int rows) { return qd.cards == kCardsMax && rows >= 1 && rows <= penta_one_rows(); }
// One card's view of the one-hop sum, resolved on the host. An inbox's slot regions 0..3 (at + region x hop_words,
// the penta's first four) hold the four other cards' halves, the sources in card order with the receiver skipped.
struct OnePeers {
  uint32_t *own = nullptr;             // this card's inbox
  uint32_t *peer[kCardsMax - 1] = {};  // the other cards' inboxes: card (card + 1 + k) % 5
  int peer_rg[kCardsMax - 1] = {};     // this card's region in each
  int src_rg[kCardsMax] = {};          // source s's region in this card's inbox (its own: unused)
  unsigned take = 0;                   // the sources taken: bit s (not this card, not a silent card 4)
  int card = 0;
  bool send = true;                    // false: the silent card 4 (WireQuad::silent: its partial is zeros)
};
inline OnePeers one_peers(const WireQuad &qd) {
  OnePeers p;
  const int C = kCardsMax;
  const bool silent = qd.silent == C - 1;
  p.card = qd.card;
  p.own = qd.inbox[static_cast<size_t>(qd.card)];
  for (int k = 0; k < C - 1; ++k) {
    const int d = (qd.card + 1 + k) % C;
    p.peer[k] = qd.inbox[static_cast<size_t>(d)];
    p.peer_rg[k] = qd.card < d ? qd.card : qd.card - 1;
  }
  for (int s = 0; s < C; ++s) p.src_rg[s] = s < qd.card ? s : (s > qd.card ? s - 1 : 0);
  p.take = 0x1fu & ~(1u << qd.card);
  if (silent) p.take &= ~(1u << (C - 1));
  p.send = !(silent && qd.card == C - 1);
  return p;
}
// take_five over the sources of `mask` (bit s = source s): N words of each slot, taken together.
template <int N>
inline void take_mask(esimd::simd<uint32_t, N> (&g)[kCardsMax], uint32_t *const (&slot)[kCardsMax], unsigned mask, uint32_t empty, uint64_t wait_cycles,
                      uint32_t *error, uint32_t nan_word) SYCL_ESIMD_FUNCTION {
  constexpr int P = N < kMailMsgWords ? N : kMailMsgWords;
  auto load = [&](int s) SYCL_ESIMD_FUNCTION {
#pragma unroll
    for (int m = 0; m < N / P; ++m) g[s].template select<P, 1>(m * P) = esimd::block_load<uint32_t, P>(slot[s] + m * P, kUc);
  };
  auto missing = [&](int s) SYCL_ESIMD_FUNCTION { return ((mask >> s) & 1u) != 0 && (g[s] == empty).any(); };
#pragma unroll
  for (int s = 0; s < kCardsMax; ++s)
    if ((mask >> s) & 1u) load(s);
  bool wait = false;
#pragma unroll
  for (int s = 0; s < kCardsMax; ++s) wait = wait || missing(s);
  if (wait) {
    const uint64_t t0 = esimd::rdtsc();
    while (wait) {
      esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::group>();  // (poll: group scope)
      wait = false;
#pragma unroll
      for (int s = 0; s < kCardsMax; ++s)
        if (missing(s)) {
          load(s);
          wait = wait || missing(s);
        }
      if (wait && esimd::rdtsc() - t0 > wait_cycles) {
        error[0] = 1u;
#pragma unroll
        for (int s = 0; s < kCardsMax; ++s)
          if (missing(s)) g[s] = nan_word;
        break;
      }
    }
  }
#pragma unroll
  for (int s = 0; s < kCardsMax; ++s)
    if ((mask >> s) & 1u)
#pragma unroll
      for (int m = 0; m < N / P; ++m) esimd::block_store<uint32_t, P>(slot[s] + m * P, esimd::simd<uint32_t, P>(empty), kUc);
}
// The sum. v: this card's fp32 partial. Its halves (to_half) go to this card's region of each other card's inbox (the
// first N / 2 words of the item's slot); the others' are taken together and the five summed at their halves' values in
// the tree's order (five_sum): the bits of the three-hop tree on half-valued operands (quad_sum of half_value). A silent
// card 4 sends none and none is taken from it (its operand: zeros). zero: a runtime 0 (opaque). N <= 128.
template <int N>
inline esimd::simd<float, N> penta_one_sum(esimd::simd<float, N> v, OnePeers p, size_t at, size_t hop_words, uint32_t empty, uint64_t wait_cycles,
                                           uint32_t *error, uint32_t zero) SYCL_ESIMD_FUNCTION {
  static_assert(N <= 128 && N % 2 == 0, "the one-hop sum's items are the 1-5-row tree's");
  esimd::simd<sycl::half, N> hv = to_half<N>(v);
  if (p.send) {
    const esimd::simd<uint32_t, N / 2> mine = hv.template bit_cast_view<uint32_t>().read();
#pragma unroll
    for (int k = 0; k < kCardsMax - 1; ++k) mail_send_words<N / 2>(p.peer[k] + at + static_cast<size_t>(p.peer_rg[k]) * hop_words, mine, empty, kNanHalfPair);
  }
  uint32_t *slot[kCardsMax];
#pragma unroll
  for (int s = 0; s < kCardsMax; ++s) slot[s] = p.own + at + static_cast<size_t>(p.src_rg[s]) * hop_words;
  const unsigned mask = p.take;
  esimd::simd<uint32_t, N / 2> g[kCardsMax];
  take_mask<N / 2>(g, slot, mask, empty, wait_cycles, error, kNanHalfPair);
  esimd::simd<float, N> f[kCardsMax];
#pragma unroll
  for (int s = 0; s < kCardsMax; ++s) {
    if (s == p.card) {
      f[s] = esimd::simd<float, N>(hv);
    } else if ((mask >> s) & 1u) {
      const esimd::simd<sycl::half, N> gh = g[s].template bit_cast_view<sycl::half>().read();
      f[s] = esimd::simd<float, N>(gh);
    } else {
      f[s] = opaque<N>(esimd::simd<float, N>(0.f), zero);  // the silent card's zeros, unknown to the compiler: the add stays
    }
  }
  return five_sum<N>(f, zero);
}

}  // namespace xenithium::kernels::mail
