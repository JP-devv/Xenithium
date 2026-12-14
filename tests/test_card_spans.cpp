// Xenithium · gate card-spans: the one function that divides something between a setup's cards (util/card_spans.hpp)
// and the two-card row rule built on it (rt/pair_rows.hpp).
// Written for this engine. Host only. The header's static_asserts pin single values at compile time; here every size is
// swept: spans are contiguous, cover the size, hold the piece and the minimum, sit within one piece of the weights'
// exact shares, and equal weights reproduce the equal split the engine always ran ([size c / cards, size (c + 1) /
// cards)). For a pair's rows: every pair of the card table, every call of up to 8,192 rows - the halves for like
// cards, no card under a quarter of the rows, and a card's rows never shrink when the call grows (what sizes its
// buffers from the largest call).
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <stdexcept>
#include <vector>

#include "xenithium/rt/pair_rows.hpp"
#include "xenithium/util/card_spans.hpp"
#include "xenithium/util/cards.hpp"

namespace {

namespace u = xenithium::util;
namespace rt = xenithium::rt;

int g_checks = 0, g_failures = 0;
#define CHECK(cond, ...)                                \
  do {                                                  \
    ++g_checks;                                         \
    if (!(cond)) {                                      \
      ++g_failures;                                     \
      std::printf("[FAIL] %s:%d: ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                         \
      std::printf("\n");                                \
    }                                                   \
  } while (0)

constexpr int kRowsSwept = 8192;  // twice the largest shipped prompt chunk

// Contiguous spans of whole pieces that cover `size`, each at least the minimum.
bool well_formed(const u::CardSpans &s, int size, int piece, int minimum) {
  int at = 0;
  for (int c = 0; c < s.cards; ++c) {
    if (s[c].start != at || s[c].len < minimum || s[c].len % piece != 0) return false;
    at = s[c].end();
  }
  return at == size;
}

bool refused(int size, int piece, int minimum, std::span<const uint32_t> weights) {
  try {
    (void)u::card_spans(size, piece, minimum, weights);
  } catch (const std::invalid_argument &) {
    return true;
  }
  return false;
}

}  // namespace

int main() {
  {
    // equal weights: the equal split of every size, for one to four cards
    int wrong = 0;
    for (int cards = 1; cards <= u::kCardSpansMax; ++cards) {
      const std::vector<uint32_t> weights(static_cast<size_t>(cards), 48000u);
      for (int size = 0; size <= kRowsSwept; ++size) {
        const u::CardSpans s = u::card_spans(size, 1, 0, weights);
        for (int c = 0; c < cards; ++c) wrong += s[c].start != size * c / cards || s[c].end() != size * (c + 1) / cards;
      }
    }
    CHECK(wrong == 0, "equal weights: card c takes [size c / cards, size (c + 1) / cards) at every size and card count (%d differ)", wrong);
  }
  {
    // unequal weights: well formed, and every boundary within half a piece of its exact place
    int malformed = 0, far = 0;
    const std::vector<std::vector<uint32_t>> sets = {{89600, 48000}, {48000, 89600}, {3, 2}, {1, 7}, {5, 3, 2}, {89600, 48000, 48000, 41600}};
    for (const auto &weights : sets) {
      uint64_t whole = 0;
      for (const uint32_t w : weights) whole += w;
      for (const int piece : {1, 64}) {
        for (int units = 0; units <= 1024; ++units) {
          const int size = units * piece;
          const u::CardSpans s = u::card_spans(size, piece, 0, weights);
          malformed += !well_formed(s, size, piece, 0);
          uint64_t before = 0;
          for (int c = 1; c < s.cards; ++c) {
            before += weights[static_cast<size_t>(c - 1)];
            // |start / piece - units x before / whole| <= 1 / 2, in units of 1 / (2 whole)
            const int64_t twice_off = 2 * static_cast<int64_t>(s[c].start / piece) * static_cast<int64_t>(whole) - 2 * static_cast<int64_t>(units) * static_cast<int64_t>(before);
            far += std::llabs(twice_off) > static_cast<int64_t>(whole);
          }
        }
      }
    }
    CHECK(malformed == 0 && far == 0, "unequal weights: contiguous whole pieces covering the size, every boundary the nearest piece (%d malformed, %d far)",
          malformed, far);
  }
  {
    const uint32_t nine_to_one[] = {9, 1}, with_zero[] = {3, 0};
    const std::vector<uint32_t> five(5, 1u);
    int short_of_minimum = 0;
    for (int size = 64; size <= kRowsSwept; ++size) short_of_minimum += !well_formed(u::card_spans(size, 1, size / 4, nine_to_one), size, 1, size / 4);
    CHECK(short_of_minimum == 0, "a minimum holds against the weights at every size (%d short)", short_of_minimum);
    CHECK(refused(100, 64, 0, nine_to_one) && refused(63, 1, 32, nine_to_one) && refused(64, 1, 0, with_zero) && refused(64, 1, 0, five) &&
              refused(64, 1, 0, std::span<const uint32_t>{}) && refused(-1, 1, 0, nine_to_one),
          "refused: a size that is not whole pieces, a size under the cards' minimum, a weight of 0, five cards, no card, a negative size");
  }
  {
    // the rows of a pair: every pair of the card table
    int not_halves = 0, uncovered = 0, under_quarter = 0, shrinks = 0, pairs = 0;
    for (const u::CardSpec &a : u::kCards)
      for (const u::CardSpec &b : u::kCards) {
        ++pairs;
        const rt::PairRows rows = rt::pair_rows(rt::LaunchForms{}, u::compute_weight(a), u::compute_weight(b));
        const bool alike = u::compute_weight(a) == u::compute_weight(b);
        int most[2] = {0, 0};
        for (int m = 0; m <= kRowsSwept; ++m) {
          const u::CardSpan r0 = rows.of(0, m), r1 = rows.of(1, m);
          uncovered += r0.start != 0 || r0.end() != r1.start || r1.end() != m;
          not_halves += alike && (r0.len != m / 2 || !rows.even());
          under_quarter += r0.len < m / rt::kPairRowsLeastPart || r1.len < m / rt::kPairRowsLeastPart;
          shrinks += r0.len < most[0] || r1.len < most[1];
          most[0] = r0.len, most[1] = r1.len;
          shrinks += rows.most(0, m) != most[0] || rows.most(1, m) != most[1];
        }
      }
    CHECK(uncovered == 0 && not_halves == 0 && under_quarter == 0 && shrinks == 0,
          "a pair's rows, %d pairs of the card table x calls of 0..%d rows: the two spans cover the call, like cards halve it, no card under a quarter, "
          "a card's rows never shrink as the call grows (%d / %d / %d / %d)",
          pairs, kRowsSwept, uncovered, not_halves, under_quarter, shrinks);
  }
  {
    const uint32_t b70 = u::compute_weight(*u::card_by_key("b70")), b60 = u::compute_weight(*u::card_by_key("b60")),
                   b65 = u::compute_weight(*u::card_by_key("b65"));
    CHECK(b70 == 32u * 2800u && b60 == 20u * 2400u && b65 == b60, "compute weights: Xe cores x MHz (B70 89,600, B60 = B65 48,000)");
    const rt::LaunchForms even = rt::parse_launch_forms("pair-rows=even"), by_card = rt::parse_launch_forms("pair-rows=by-card");
    const rt::LaunchForms none;
    CHECK(rt::pair_rows_form(none, b70, b70) == rt::PairRowsForm::even && rt::pair_rows_form(none, b70, b60) == rt::PairRowsForm::by_card &&
              rt::pair_rows_form(none, b60, b65) == rt::PairRowsForm::even,
          "the rule: even for cards of one compute weight (a B60 beside a B65 too), by-card for a B70 beside a B60");
    const rt::PairRows halves, rows = rt::pair_rows(none, b70, b60);
    CHECK(rt::pair_rows(even, b70, b60) == halves && rt::pair_rows(by_card, b70, b70) == halves && rt::pair_rows(by_card, b70, b60) == rows &&
              rt::pair_rows(none, b70, 0) == halves,
          "forced even halves an unlike pair; forced by-card leaves like cards their halves; a card of unknown weight halves");
    constexpr u::CardSpan of_4096[] = {{0, 2667}, {2667, 1429}}, card0_of_128{0, 83}, card1_of_24{16, 8};
    CHECK(rows.of(0, 4096) == of_4096[0] && rows.of(1, 4096) == of_4096[1] && rows.of(0, 128) == card0_of_128 && rows.of(1, 24) == card1_of_24,
          "B70 + B60: 2,667 + 1,429 rows of 4,096, 83 + 45 of 128, 16 + 8 of 24");
    CHECK(rows.describe() == "by-card, card 0 65.1 % and card 1 34.9 % of a call's rows (compute weights 89600 : 48000, Xe cores x MHz)" &&
              halves.describe() == "even",
          "the load log's text: %s", rows.describe().c_str());
  }
  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
