#include "xenithium/arch/common/head_cands.hpp"

#include <stdexcept>

#include "xenithium/kernels/head/head.hpp"
#include "xenithium/kernels/pack.hpp"

namespace xenithium::arch {

namespace k = kernels;

namespace {

// The candidate buffers of one card: the select kernel's scratch and the tile ids on the card; vals: the tiles' 16
// values per row, which the gather stores straight into pinned host memory (queue()).
struct CandBytes {
  size_t scratch = 0, tiles = 0, vals = 0;
};

CandBytes cand_bytes(int vocab_per_card, int max_rows) {
  // tiles per row and card: kHeadTilesMax per part (a row past 8,192 tiles - TP1's whole vocabulary - selects per part)
  const size_t T = static_cast<size_t>(k::kHeadTilesMax * k::head_select_parts(vocab_per_card)), R = static_cast<size_t>(max_rows);
  return {.scratch = k::head_select_scratch_bytes(vocab_per_card), .tiles = R * T * 4, .vals = R * T * 16 * 4};
}

}  // namespace

size_t HeadCands::card_bytes(int vocab_per_card, int max_rows) {
  const CandBytes b = cand_bytes(vocab_per_card, max_rows);
  return b.scratch + b.tiles;  // (vals: host memory)
}

HeadCands::HeadCands(Fabric &fab, int vocab_per_card, int max_rows) : fab_(fab), vpc_(vocab_per_card), rows_(max_rows) {
  const size_t C = fab_.size();
  const CandBytes b = cand_bytes(vpc_, rows_);
  for (size_t c = 0; c < C; ++c) {
    scratch_.push_back(fab_.alloc(c, b.scratch));
    tiles_.push_back(static_cast<int32_t *>(fab_.alloc(c, b.tiles)));
  }
  host_tiles_ = static_cast<int32_t *>(fab_.alloc_host(C * b.tiles));
  host_vals_ = static_cast<float *>(fab_.alloc_host(C * b.vals));
}

HeadCands::~HeadCands() {
  for (void *p : scratch_) fab_.release(p);
  for (void *p : tiles_) fab_.release(p);
  if (host_tiles_) fab_.release(host_tiles_);
  if (host_vals_) fab_.release(host_vals_);
}

int HeadCands::max_tiles() { return k::kHeadTilesMax; }

void HeadCands::queue(const std::vector<const float *> &logits, int rows, int T) {
  const size_t C = fab_.size();
  if (logits.size() != C || rows < 1 || rows > rows_ || T < 1 || T > k::kHeadTilesMax) throw std::invalid_argument("HeadCands::run: shape");
  queued_ = false;
  // Each card's selection; its gather stores the values and the tiles' ids straight into the pinned host buffers (card
  // c's rows at [c][rows_][tiles]), so nothing is copied back: a copy to host memory waits for its queue to drain.
  const size_t TM = static_cast<size_t>(k::kHeadTilesMax) * static_cast<size_t>(k::head_select_parts(vpc_)), R = static_cast<size_t>(rows_);
  q_ev_.assign(C, sycl::event{});
  for (size_t c = 0; c < C; ++c)
    q_ev_[c] = k::head_cand_tiles(fab_.compute(c), logits[c], vpc_, rows, vpc_, T, scratch_[c], tiles_[c], host_vals_ + c * R * TM * 16, nullptr,
                                  host_tiles_ + c * R * TM);
  q_rows_ = rows, q_T_ = T;
  queued_ = true;
}

int HeadCands::run(const std::vector<const float *> &logits, int rows, int T, std::vector<int32_t> &ids, std::vector<float> &vals) {
  if (!queued_ || q_rows_ != rows || q_T_ != T) queue(logits, rows, T);
  queued_ = false;
  const size_t C = fab_.size();
  const int PT = k::head_select_parts(vpc_) * T;  // tiles per row and card
  const size_t TM = static_cast<size_t>(k::kHeadTilesMax * k::head_select_parts(vpc_)), R = static_cast<size_t>(rows_);
  std::vector<sycl::event> &ev = q_ev_;  // the gathers
  const int n = static_cast<int>(C) * PT * 16;
  ids.resize(static_cast<size_t>(rows) * n);
  vals.resize(ids.size());
  for (size_t c = 0; c < C; ++c) {
    ev[c].wait();
    const int32_t *ht = host_tiles_ + c * R * TM;
    const float *hv = host_vals_ + c * R * TM * 16;
    for (int r = 0; r < rows; ++r) {
      const size_t o = static_cast<size_t>(r) * n + c * static_cast<size_t>(PT) * 16;
      k::bf16_round_floats(hv + static_cast<size_t>(r) * PT * 16, vals.data() + o, static_cast<size_t>(PT) * 16);
      for (int i = 0; i < PT; ++i) {
        const int32_t base = static_cast<int32_t>(c) * vpc_ + ht[static_cast<size_t>(r) * PT + i] * 16;
        for (int j = 0; j < 16; ++j) ids[o + static_cast<size_t>(i) * 16 + j] = base + j;
      }
    }
  }
  return n;
}

}  // namespace xenithium::arch
