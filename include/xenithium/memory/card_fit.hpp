// Xenithium · how many pieces a setup's cards hold when every card keeps its own part of each piece: a routed
// expert under expert TP is one blob per card, and the cards' blobs differ in bytes once their column spans do. One
// rule for the load (qwen38 Model: the hot experts, the expert cache's slots) and its plan (memory::fit), so --plan
// counts the pieces the load places.
#pragma once

#include <algorithm>
#include <cstdint>
#include <span>

namespace xenithium::memory {

// One card's room for the pieces and the bytes its part of one piece takes.
struct CardRoom {
  double room_bytes = 0;
  double bytes_each = 0;
};

// The pieces every card holds: the least over the cards of (the card's room / its bytes of one piece), from 0 to
// `most`. A piece is whole only when every card holds its part, so the card with the least count bounds them all;
// cards whose parts are one size are bounded by the card with the least room. No cards (no reading): `most`.
[[nodiscard]] constexpr int64_t pieces_every_card_holds(std::span<const CardRoom> cards, int64_t most) {
  int64_t pieces = most;
  for (const CardRoom &c : cards) pieces = std::min(pieces, std::clamp<int64_t>(static_cast<int64_t>(std::max(0.0, c.room_bytes) / c.bytes_each), 0, most));
  return pieces;
}

}  // namespace xenithium::memory
