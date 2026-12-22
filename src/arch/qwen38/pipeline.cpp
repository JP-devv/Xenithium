// Xenithium · qwen38 pipelined prefill (ModelOptions::prefill_pipeline): a long cold prompt layer by layer over the cards.
//
// The tensor-parallel prompt path (prefill.cpp) meets on every module's sum and shares every mixer's rows: four cards
// read a prompt about twice as fast as one. Here each card also holds a run of whole layers (a stage: a one-card Model
// over them, ModelOptions::stage_layers) and the prompt goes through the stages chunk after chunk: only the residual
// streams cross, once per chunk and card boundary, while both cards compute. When a stage has read its last chunk, its
// thread hands what the decode cards need to them: the KV rows and index keys each holds (kernels::kv_stage_*), the GDN
// states and windows of its heads, the index-key and PLE rings. The slot is then as after a prefill call that ended
// there, and ordinary calls read the prompt's rest: the drafter's window and the first token.
//
// Buffers: a chunk's residual lives in one of two buffer pairs by the chunk's parity (the stage's inbox and the
// prefill's own second state), so a stage computes chunk i while chunk i - 1's output leaves and chunk i + 1 arrives.
#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "model_internal.hpp"
#include "xenithium/arch/qwen38/moe.hpp"
#include "xenithium/arch/qwen38/runtime_vram.hpp"
#include "xenithium/kernels/attention/kv_stage.hpp"

namespace xenithium::arch::qwen38 {

namespace k = xenithium::kernels;
using bf16 = sycl::ext::oneapi::bfloat16;

namespace {
constexpr int kPipeChunk = 1024;             // rows of a stage's call (2,048: 3% faster at 128K, 6% slower at 32K, more scratch)
constexpr int kPipeResume = 4 * kPipeChunk;  // the fewest rows a stopped read goes on for (the stages fill and hand over again)
constexpr int kPipeTail = 2176;              // rows left to the ordinary calls: the block drafter's window of 2,048 and a lane cut
constexpr int kPipeKvPages = 128;            // pages of one KV hand-over
constexpr double kPipePoolKeepGib = 4.0;     // refused when a card would keep less than this (or one context) for a KV pool that takes what is left

// A stage's load options: one slot of the stages' context, no drafter, no cache, whole experts, all of them in VRAM.
ModelOptions stage_options(const ModelOptions &opt, const Config &cfg, int64_t cap) {
  ModelOptions o = opt;
  o.prefill_pipeline = false;
  o.slots = 1;
  o.step_rows_cap = 0;
  o.context = std::min<int64_t>({cap, opt.prefill_pipeline_context, cfg.max_positions > 0 ? cfg.max_positions : cap});
  o.kv_split = k::QsaKvSplit::heads;
  o.kv_pool_tokens = 0, o.kv_pool_fill = false, o.kv_lend = false;
  o.dflash_dir.clear(), o.mtp_dir.clear();
  o.mtp_from = 0;
  o.snap_gib = 0;
  o.prefill_chunk = kPipeChunk;
  o.prefill_graphs = false, o.prefill_owner_rows_tp2 = false, o.graphs = false;
  o.head_rescore = 0;
  o.hot = -1;
  o.hot_rank.clear(), o.rank_file.clear();
  o.exchange = false, o.expert_cache = 0;
  o.expert_spans = expert_spans(cfg, 1);
  o.moe_cpu.mode = "off";
  o.ple_ram = false, o.ple_read_ahead = false;
  return o;
}

// The first layer of stage c (c == cards: past the last): even runs, the first ones a layer longer when they do not divide.
int stage_first(int layers, int cards, int c) { return layers / cards * c + std::min(c, layers % cards); }

// Why a load with these options runs without the pipelined prefill, whatever room its cards have (nullopt: it may have
// it). The plan (prefill_stage_gib) books no stages where the load builds none.
std::optional<std::string> pipe_refusal(const Config &cfg, const ModelOptions &opt, int cards) {
  if (cards < kAttnCardsMax || opt.kv_split != k::QsaKvSplit::tokens) return "it needs four or five cards and the KV split by tokens (--kv-split tokens)";
  if (!opt.mtp_dir.empty()) return "the MTP drafter reads every prompt row of the ordinary calls (a block drafter reads its window)";
  if (!opt.steering.empty()) return "activation steering runs in the ordinary calls";
  if (cfg.ple_layer < 0 || cfg.ple_layer >= stage_first(cfg.layers, cards, 1)) return "the n-gram layer is not in the first stage";
  return std::nullopt;
}

// The largest state one stage hands to one decode card: its GDN states, index-key rings and the n-gram ring.
size_t stage_state_bytes(const k::GdnShape &gdn, size_t ple_elems, int layers) {
  const size_t L = static_cast<size_t>(layers);
  return 4096 + (k::gdn_S_elems(gdn) * 4 + k::gdn_win_elems(gdn) * 2 + 64 + static_cast<size_t>(k::kQsaRing) * k::kQsaIdxDim * 2) * L + ple_elems * 2;
}
}  // namespace

Config stage_config(Config cfg, int first, int layers) {
  const auto from = cfg.full_attention.begin() + first;
  cfg.full_attention = std::vector<bool>(from, from + layers);
  cfg.layers = layers;
  cfg.layer0 = first;
  const int ple = cfg.ple_layer - first;
  cfg.ple_layer = ple >= 0 && ple < layers ? ple : -1;
  return cfg;
}

double prefill_stage_gib(const model::Checkpoint &ck, const model::Arch &arch, const Config &cfg, const ModelOptions &opt, int cards, int stage) {
  if (!opt.prefill_pipeline || pipe_refusal(cfg, opt, cards)) return 0;
  if (stage < 0) {  // the largest: a run of layers may hold one attention layer more than the others
    double most = 0;
    for (int c = 0; c < cards; ++c) most = std::max(most, prefill_stage_gib(ck, arch, cfg, opt, cards, c));
    return most;
  }
  ModelOptions o = stage_options(opt, cfg, slot_capacity(opt));
  o.stage_first = stage_first(cfg.layers, cards, stage);
  o.stage_layers = stage_first(cfg.layers, cards, stage + 1) - o.stage_first;
  const Config c = stage_config(cfg, o.stage_first, o.stage_layers);
  const ModelVram mv = model_vram(c, o, 1);
  const k::QsaShape s = qsa_shape(c, 1, o.kv, o.kv_split);
  const size_t page = k::qsa_page_kv_bytes(s) + k::qsa_page_v_bytes(s) + (k::qsa_page_scale_floats(s) + k::qsa_page_vscale_floats(s)) * 4 + k::qsa_page_kc_elems() * 2;
  const auto kv_layers = static_cast<size_t>(std::count(c.full_attention.begin(), c.full_attention.end(), true));
  const size_t kv = static_cast<size_t>((o.context + k::kQsaPage - 1) / k::kQsaPage) * page * kv_layers;
  const size_t experts = expert_card_strides(c, model_moe_shape(c, o, 1))[0] * static_cast<size_t>(c.layers) * static_cast<size_t>(c.experts);
  const size_t dense = std::ranges::max(load::dense_card_bytes(ck, dense_plan_of(ck, arch, o, 1).specs, 1));
  // the chunks' inboxes, and a hand-over buffer to and from every card (the KV's pages are the larger part)
  k::QsaShape to = s;
  to.cards = kAttnCardsMax, to.split = k::QsaKvSplit::tokens;
  const size_t wires = 2 * static_cast<size_t>(kPipeChunk + 4) * static_cast<size_t>(c.hc) * static_cast<size_t>(c.hidden) * sizeof(bf16) +
                       2 * static_cast<size_t>(cards) * k::kv_stage_bytes(to, kPipeKvPages);
  return static_cast<double>(dense + mv.state_bytes + mv.scratch_bytes + kv + experts + wires) / kGiB;
}

struct Model::Pipe {
  struct Stage {
    int first = 0, layers = 0;
    std::unique_ptr<Fabric> fab;
    std::unique_ptr<Model> model;
    std::array<bf16 *, 2> inbox{};             // [chunk + 4][streams x hidden]: a chunk's residual by its parity
    std::array<uint8_t *, kMaxCards> send{};   // on the stage's card, one hand-over per decode card
    std::array<uint8_t *, kMaxCards> recv{};   // on the decode card
    // the handshake of inbox[p] (Pipe::mu): full = the chunk in it (-1: free to write), ev = the copy that fills it
    std::array<int64_t, 2> full{-1, -1};
    std::array<sycl::event, 2> ev{};
    double read_ms = 0, wait_ms = 0, hand_ms = 0;  // the read (of it, waiting for its rows) and the hand-over
  };
  explicit Pipe(Fabric &f) : fab(f) {}
  ~Pipe() {
    for (auto &s : stages) s.model.reset();
    for (void *p : mem) fab.release(p);
  }
  Fabric &fab;
  std::vector<Stage> stages;
  std::vector<void *> mem;
  std::array<uint16_t *, 2> ple{};  // pinned: a chunk's PLE rows by its parity
  std::array<int64_t, 2> ple_full{-1, -1};
  size_t blob = 0;
  int64_t cap = 0;
  bool means = false;  // the stages hold the V means
  uint64_t read = 0;   // the read whose state the stages hold (Seq::bulk), and the position it is at
  int64_t at = 0;
  int64_t limit = 0;   // the chunks of the running read (mu): fewer than planned once it is stopped
  std::mutex mu;
  std::condition_variable cv;
  std::exception_ptr error;  // the first thread's

  template <class Ready>
  void wait(Ready ready) {
    std::unique_lock lk(mu);
    cv.wait(lk, [&] { return error || ready(); });
    if (error) throw std::runtime_error("qwen38 model: a prefill stage stopped");
  }
  template <class Set>
  void post(Set set) {
    {
      const std::lock_guard lk(mu);
      set();
    }
    cv.notify_all();
  }
  void fail() {
    post([&] {
      if (!error) error = std::current_exception();
    });
  }
};

void Model::pipe_init(double onednn_gib) {
  if (!opt_.prefill_pipeline || opt_.stage_layers > 0 || opt_.calib) return;
  auto off = [](const std::string &why) { std::fprintf(stderr, "qwen38: pipelined prefill off: %s\n", why.c_str()); };
  if (const auto why = pipe_refusal(cfg_, opt_, nc_)) return off(*why);
  const auto t0 = std::chrono::steady_clock::now();
  const int L = cfg_.layers;
  ModelOptions o = stage_options(opt_, cfg_, cap_);
  o.stage_embed = head_->embed_table(0);

  // each card's room for its whole stage (prefill_stage_gib, the plan's figure) beside what the load places after it:
  // the model's own experts, the KV pool asked for and what the pool's sizing sets aside (kv_pool_pages_for)
  if (const std::vector<double> vram_free = vram_free_per_card(*loader_, fab_, nc_); !vram_free.empty()) {
    const auto arch = model::open_arch(model::ModelConfig::load(ck_.dir()));
    const auto own = expert_card_strides(cfg_, ms_.shape);
    const bool fill = opt_.kv_pool_fill && kvp_.shared();
    const double aside = opt_.reserve_gib + onednn_gib + (fill ? pool_fill_keep_gib(cap_) + drafter_warm_up_gib(opt_) : 0);
    for (int c = 0; c < nc_; ++c) {
      const double mine = static_cast<double>(own[static_cast<size_t>(c)]) * L * cfg_.experts / kGiB;
      const double stage = prefill_stage_gib(ck_, *arch, cfg_, opt_, nc_, c);
      // a pool that takes what is left may end under its least down to one context (kv_pool_pages_for); a set one may not
      const double pages = static_cast<double>(fill ? cap_ / k::kQsaPage : kvp_.pool_pages()) * static_cast<double>(kv_page_bytes(c)) / kGiB;
      const double pool = c >= na_ ? 0 : fill ? std::max(pages, kPipePoolKeepGib) : pages;
      if (vram_free[static_cast<size_t>(c)] / kGiB < mine + stage + pool + aside) {
        char m[240];
        std::snprintf(m, sizeof m, "card %d has %.1f GiB free, too little for its stage (%.1f GiB) beside the model's experts (%.1f), the KV pool (%.1f) and the reserve (%.1f)",
                      c, vram_free[static_cast<size_t>(c)] / kGiB, stage, mine, pool, aside);
        return off(m);
      }
    }
  }
  auto pipe = std::make_shared<Pipe>(fab_);
  pipe->cap = o.context / kPipeChunk * kPipeChunk;
  pipe->stages.resize(static_cast<size_t>(nc_));
  for (int c = 0; c < nc_; ++c) {
    Pipe::Stage &s = pipe->stages[static_cast<size_t>(c)];
    s.first = stage_first(L, nc_, c);
    s.layers = stage_first(L, nc_, c + 1) - s.first;
    s.fab = std::make_unique<Fabric>(fab_, static_cast<size_t>(c));
    o.stage_first = s.first, o.stage_layers = s.layers;
    s.model = std::make_unique<Model>(*loader_, *s.fab, ck_.dir(), o);
    if (s.model->experts_->hot_total(0) != static_cast<int64_t>(s.layers) * cfg_.experts)
      return off("card " + std::to_string(c) + " could not hold every expert of its stage in VRAM");  // (the stages built so far are released)
  }
  // the hand-overs: the larger of a stage's state for one card and kPipeKvPages pages of a QSA layer
  const size_t state = stage_state_bytes(gs_.shape_of(0), cards_[0]->ple_st.slot_elems, L / nc_ + 1);
  pipe->blob = floored(std::max(state, k::kv_stage_bytes(qs_.shape_of(0), kPipeKvPages)), kPageFloorBytes);
  const size_t res = static_cast<size_t>(kPipeChunk + 4) * static_cast<size_t>(hs_.shape.width()) * sizeof(bf16);
  auto dev = [&](int c, size_t bytes) {
    void *p = fab_.alloc(static_cast<size_t>(c), bytes);
    fab_.compute(static_cast<size_t>(c)).memset(p, 0, bytes).wait();
    pipe->mem.push_back(p);
    return p;
  };
  std::vector<std::vector<void *>> peers(static_cast<size_t>(nc_));  // [card] what other cards' queues write
  for (int c = 0; c < nc_; ++c) {
    Pipe::Stage &s = pipe->stages[static_cast<size_t>(c)];
    for (auto &b : s.inbox) {
      b = static_cast<bf16 *>(dev(c, res));
      if (c > 0) peers[static_cast<size_t>(c)].push_back(b);
    }
    for (int d = 0; d < nc_; ++d) {
      s.send[static_cast<size_t>(d)] = static_cast<uint8_t *>(dev(c, pipe->blob));
      s.recv[static_cast<size_t>(d)] = static_cast<uint8_t *>(dev(d, pipe->blob));
      peers[static_cast<size_t>(d)].push_back(s.recv[static_cast<size_t>(d)]);
    }
  }
  for (int c = 0; c < nc_; ++c)
    if (!peers[static_cast<size_t>(c)].empty()) fab_.ready_for_peer_copies(static_cast<size_t>(c), std::span<void *const>(peers[static_cast<size_t>(c)]));
  for (auto &p : pipe->ple) {
    const size_t bytes = static_cast<size_t>(kPipeChunk + 4) * static_cast<size_t>(ps_.shape.emb) * 2;
    p = static_cast<uint16_t *>(fab_.alloc_host(bytes));
    std::memset(p, 0, bytes);
    pipe->mem.push_back(p);
  }
  pipe_ = std::move(pipe);
  std::fprintf(stderr, "qwen38: pipelined prefill: %d stages of %d layers, chunks of %d tokens, cold prompts from %d tokens, the first %lld of each; loaded in %.1f s\n", nc_, L / nc_, kPipeChunk,
               std::max(opt_.prefill_pipeline_from, kPipeTail + kPipeChunk), static_cast<long long>(pipe_->cap), since_s(t0));
}

int64_t Model::prefill_bulk_end(const int32_t *tokens, int64_t n) const {
  if (!pipe_ || n < std::max<int64_t>(opt_.prefill_pipeline_from, kPipeTail + kPipeChunk)) return 0;
  const Seq &sq = seqs_[static_cast<size_t>(slot_)];
  const int64_t end = std::min<int64_t>((n - kPipeTail) / 64 * 64, pipe_->cap);
  if (sq.pos != 0 && (sq.bulk == 0 || sq.bulk != pipe_->read || sq.pos != pipe_->at || sq.pos % kPipeChunk != 0 || end - sq.pos < kPipeResume)) return 0;
  for (size_t t = 0; t < tier_base_.size(); ++t)
    if (tier_base_[t] == sq.rope_delta && tier_factor_[t] != 1.0) return 0;  // its positions are scaled: the stages' are the trained ones
  if (std::any_of(tokens, tokens + n, [this](int32_t t) { return t >= cfg_.vocab; })) return 0;  // image rows
  return end;
}

int64_t Model::prefill_bulk_stop(int64_t pos, int64_t end) const {
  const int64_t at = pos / kPipeChunk * kPipeChunk;
  return pipe_ && at >= opt_.prefill_pipeline_from && end - at >= kPipeResume ? at : 0;
}

// Measured on five / four cards: the read takes 0.16 / 0.14 s + 25 / 31 us a token, ordinary calls 43 / 46 us a token;
// it wins while the cached prefix is under 0.42 / 0.34 of the prompt less 3,700 / 3,000 tokens.
bool Model::prefill_bulk_restart(const int32_t *tokens, int64_t n, int64_t cached, int tier) const {
  if (!pipe_ || n < std::max<int64_t>(opt_.prefill_pipeline_from, kPipeTail + kPipeChunk)) return false;
  if (static_cast<size_t>(tier) < tier_factor_.size() && tier_factor_[static_cast<size_t>(tier)] != 1.0) return false;
  if (cached >= std::min<int64_t>(n, pipe_->cap) / 3 - 4 * kPipeChunk) return false;
  return std::none_of(tokens, tokens + n, [this](int32_t t) { return t >= cfg_.vocab; });  // (image rows)
}

void Model::prefill_bulk_warm_up(std::span<const int32_t> tokens) {
  if (!pipe_ || tokens.empty()) return;
  constexpr int kRows = 3 * kPipeChunk;  // both parities of every buffer
  std::vector<int32_t> t(static_cast<size_t>(std::min<int64_t>(kRows, pipe_->cap)));
  for (size_t i = 0; i < t.size(); ++i) t[i] = tokens[i % tokens.size()];
  const int keep = slot_;
  use_slot(0);
  begin_sequence();
  prefill_bulk(t.data(), static_cast<int64_t>(t.size()));
  begin_sequence();
  use_slot(keep);
}

void Model::stage_begin() {
  use_slot(0);
  begin_sequence();
}

int64_t Model::prefill_bulk(const int32_t *tokens, int64_t n, const std::function<bool()> &stop) {
  if (!pipe_) throw std::logic_error("qwen38 model: no pipelined prefill (ModelOptions::prefill_pipeline)");
  if (pf_run_) throw std::logic_error("qwen38 model: a pipelined prefill while a split prefill call is pending");
  Seq &sq = seqs_[static_cast<size_t>(slot_)];
  Pipe &P = *pipe_;
  const int64_t from = sq.pos;
  if (sq.pending || sq.mrope.delta != 0 || (from != 0 && (sq.bulk == 0 || sq.bulk != P.read || from != P.at || from % kPipeChunk != 0)))
    throw std::logic_error("qwen38 model: the pipelined prefill reads a fresh sequence from its first token, or goes on with its own read");
  if (n <= from || n % 64 || n > P.cap) throw std::invalid_argument("qwen38 model: the pipelined prefill ends at a multiple of 64 tokens up to " + std::to_string(P.cap));
  const auto t0 = std::chrono::steady_clock::now();
  const int R = static_cast<int>(P.stages.size()), W = hs_.shape.width(), slot = slot_;
  const int64_t i0 = from / kPipeChunk, chunks = (n + kPipeChunk - 1) / kPipeChunk;  // chunk i: rows [i, i + 1) x kPipeChunk
  auto chunk_rows = [n](int64_t i) { return static_cast<int>(std::min<int64_t>(kPipeChunk, n - i * kPipeChunk)); };
  kv_need(slot, n);
  if (dflash_) dflash_->settle(slot, 0);
  // the V means of the calibration, once: a kv head's from the lowest attention card that holds it (set_v_means)
  if (!P.means && opt_.kv_v_mean && v_means_set_) {
    const size_t D = static_cast<size_t>(k::kQsaDim);
    for (auto &s : P.stages) {
      Model &m = *s.model;
      const int hkv = m.qs_.shape_of(0).hkv();
      std::vector<float> mean(m.qs_.layers.size() * static_cast<size_t>(hkv) * D);
      for (size_t li = 0; li < m.qs_.layers.size(); ++li) {
        const size_t at = static_cast<size_t>(qsa_ord_[static_cast<size_t>(s.first + m.qs_.layers[li])]);
        for (int h = 0; h < hkv; ++h) {
          int c = 0;
          while (qs_.shape_of(c).kv0() != h) ++c;  // (one kv head per attention card)
          fab_.compute(static_cast<size_t>(c)).memcpy(mean.data() + (li * static_cast<size_t>(hkv) + static_cast<size_t>(h)) * D, cards_[static_cast<size_t>(c)]->v_mean + at * D, D * 4).wait();
        }
        m.qs_.w[0][static_cast<size_t>(m.qs_.layers[li])].v_mean = m.cards_[0]->v_mean + li * static_cast<size_t>(hkv) * D;
      }
      if (!mean.empty()) m.fab_.compute(0).memcpy(m.cards_[0]->v_mean, mean.data(), mean.size() * 4).wait();
      m.v_means_set_ = true;
    }
    P.means = true;
  }
  for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait();
  P.error = nullptr;
  P.ple_full = {-1, -1};
  P.limit = chunks;
  for (auto &s : P.stages) {
    s.full = {-1, -1};
    s.wait_ms = 0;
    if (from == 0) s.model->stage_begin();
  }
  if (from == 0) ++P.read;
  const uint64_t read = P.read;
  P.at = -1;  // (until the hand-over: a read that failed goes on from nowhere)
  auto end_of = [n](int64_t limit) { return std::min<int64_t>(n, limit * kPipeChunk); };

  auto run_stage = [&](int r) {
    Pipe::Stage &s = P.stages[static_cast<size_t>(r)];
    Model &m = *s.model;
    Card &K = *m.cards_[0];
    auto &q = m.fab_.compute(0);
    std::array<sycl::event, 2> done;
    std::array<std::vector<int32_t>, 2> words;
    const auto ts = std::chrono::steady_clock::now();
    int64_t i = i0;
    for (; i < chunks; ++i) {
      const size_t p = static_cast<size_t>(i & 1);
      const int rows = chunk_rows(i);
      if (i >= i0 + 2) {  // chunk i - 2 has left the buffers of this parity
        done[p].wait_and_throw();
        P.post([&] {
          s.full[p] = -1;
          if (m.ps_.layer >= 0) P.ple_full[p] = -1;
        });
      }
      const auto tw = std::chrono::steady_clock::now();
      bool last = false;
      P.wait([&] { return (last = i >= P.limit) || (r > 0 ? s.full[p] : P.ple_full[p]) == i; });
      if (last) break;  // the read was stopped before this chunk
      if (r > 0) s.ev[p].wait_and_throw();
      s.wait_ms += since_ms(tw);
      m.pf_run_ = std::make_unique<PfRun>();
      PfRun &run = *m.pf_run_;
      run.m = rows;
      run.pos0 = i * kPipeChunk;
      run.slices = (rows + 3) / 4;
      auto &w = words[p];
      w.assign(static_cast<size_t>(run.slices) * k::kSegRec, 0);
      for (int j = 0; j < run.slices; ++j) {
        int32_t *rec = w.data() + static_cast<size_t>(j) * k::kSegRec;
        rec[k::kSegPos] = static_cast<int32_t>(run.pos0 + 4 * j);
        rec[k::kSegAccept] = j == 0 ? 0 : 4;
        rec[k::kSegParity] = static_cast<int32_t>(p);
      }
      q.memcpy(K.pf.words, w.data(), w.size() * 4);
      run.cs.assign(1, m.head_->state(0));
      k::HcState &st = run.cs[0];
      st.cur = 0;
      st.res[0] = s.inbox[p], st.res[1] = K.pf.res[p];
      for (int b = 0; b < 2; ++b) st.lora[b] = K.pf.lora[b];
      if (r == 0) {
        q.memcpy(K.pf.ids, tokens + run.pos0, static_cast<size_t>(rows) * 4);
        m.embed_rows(q, 0, K.pf.ids, rows, m.hs_.shape.streams, st.residual());
      }
      if (m.ps_.layer >= 0) m.pf_ple_ = P.ple[p];
      m.pf_card_layers(0, 0, s.layers);
      sycl::event ev = k::hc_combine(q, m.hs_.shape, rows, st, K.pf.ym);
      if (r + 1 < R) {
        Pipe::Stage &to = P.stages[static_cast<size_t>(r) + 1];
        P.wait([&] { return to.full[p] == -1; });
        ev = K.pf.side->memcpy(to.inbox[p], st.residual(), static_cast<size_t>(rows) * static_cast<size_t>(W) * sizeof(bf16), ev);
        P.post([&] { to.full[p] = i, to.ev[p] = ev; });
      }
      done[p] = ev;
    }
    for (auto &e : done) e.wait_and_throw();
    m.pf_run_.reset();
    q.wait_and_throw();
    s.read_ms = since_ms(ts);
    const auto th = std::chrono::steady_clock::now();
    pipe_hand_over(r, slot, from, end_of(i), static_cast<int>((i - 1) & 1));
    s.hand_ms = since_ms(th);
  };
  std::vector<std::thread> threads;
  std::array<uint16_t *, kMaxCards> own_ple{};
  for (int r = 0; r < R; ++r) own_ple[static_cast<size_t>(r)] = P.stages[static_cast<size_t>(r)].model->pf_ple_;
  for (int r = 0; r < R; ++r)
    threads.emplace_back([&, r] {
      try {
        run_stage(r);
      } catch (...) {
        P.fail();
      }
    });
  // the prompt's PLE rows, a chunk ahead of the stage that adds them
  kernels::PleContext ctx = sq.ple_ctx;
  try {
    std::vector<uint8_t> codes;
    for (int64_t i = i0; i < chunks; ++i) {
      if (i > i0 && stop && stop()) {
        P.post([&] { P.limit = i; });
        break;
      }
      const int rows = chunk_rows(i);
      const std::vector<int64_t> ids = ple_row_ids(tokens + i * kPipeChunk, rows, ctx);
      codes.resize(ids.size() * ple_tab_->row_bytes());
      (void)ple_tab_->read(ids.data(), rows, codes.data());
      const size_t p = static_cast<size_t>(i & 1);
      P.wait([&] { return P.ple_full[p] == -1; });
      ple_tab_->dequant(codes.data(), rows, P.ple[p]);
      P.post([&] { P.ple_full[p] = i; });
    }
  } catch (...) {
    P.fail();
  }
  for (auto &t : threads) t.join();
  for (int r = 0; r < R; ++r) P.stages[static_cast<size_t>(r)].model->pf_ple_ = own_ple[static_cast<size_t>(r)];
  if (P.error) {
    for (auto &s : P.stages) s.model->pf_run_.reset();
    for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait();
    sq.broken = true;
    std::rethrow_exception(P.error);
  }
  // as after a prefill call that ended at n (snap_restore's fields)
  const int64_t rope_delta = sq.rope_delta, at = end_of(P.limit);
  sq = Seq{};
  sq.pos = at;
  sq.bulk = read;
  sq.df_from = at;  // no drafter rows below: its window starts here until the ordinary calls have filled it
  P.at = at;
  sq.rope_delta = rope_delta;
  sq.gdn_par = 0;
  sq.ple_ctx = ctx;
  sq.pf_committed = true;
  std::erase(batch_slots_, slot);
  static const bool log = util::env_flag("XEN_PF_LOG");
  if (log) {
    const double ms = since_ms(t0);
    std::string per;
    for (const auto &s : P.stages) {
      char b[96];
      std::snprintf(b, sizeof b, " %.0f (%.0f) + %.1f", s.read_ms, s.wait_ms, s.hand_ms);
      per += b;
    }
    std::fprintf(stderr, "pf-pipe: tokens %lld to %lld%s in %.1f ms (%.0f tok/s); per stage read (waited) + hand over:%s ms\n", static_cast<long long>(from),
                 static_cast<long long>(at), at < n ? " (stopped)" : "", ms, static_cast<double>(at - from) / ms * 1e3, per.c_str());
  }
  return at;
}

// Stage r's state after the prompt's first n tokens, onto the decode cards' slot, which has the KV before `from`. par:
// the GDN parity of its last call.
void Model::pipe_hand_over(int r, int slot, int64_t from_pos, int64_t n, int par) {
  Pipe &P = *pipe_;
  Pipe::Stage &s = P.stages[static_cast<size_t>(r)];
  Model &m = *s.model;
  const Card &S = *m.cards_[0];
  auto &q = m.fab_.compute(0);
  const size_t sl = static_cast<size_t>(slot), ring = static_cast<size_t>(k::kQsaRing) * k::kQsaIdxDim;
  // copies of `bytes` between the stage's card and card d's hand-over buffer, then the pieces to their places
  struct Piece {
    const void *from;
    void *to;
    size_t bytes, at;
  };
  auto side = [&](int d) -> sycl::queue & { return *cards_[static_cast<size_t>(d)]->pf.side; };
  // ---- the KV: every QSA layer's pages, kPipeKvPages at a time ----
  constexpr int64_t kP = static_cast<int64_t>(k::kQsaPage);
  const int page0 = static_cast<int>(from_pos / kP), pages = static_cast<int>((n + kP - 1) / kP);
  const k::QsaShape from = m.qs_.shape_of(0);
  std::array<sycl::event, kMaxCards> placed;
  for (const int l : m.qs_.layers)
    for (int p0 = page0; p0 < pages; p0 += kPipeKvPages) {
      const int np = std::min(kPipeKvPages, pages - p0);
      std::array<sycl::event, kMaxCards> sent;
      for (int d = 0; d < na_; ++d) {
        const size_t dd = static_cast<size_t>(d);
        placed[dd].wait_and_throw();  // card d has taken the last hand-over out of its buffer
        const sycl::event packed = k::kv_stage_gather(q, from, S.qc[static_cast<size_t>(l)], qs_.shape_of(d), p0, np, s.send[dd]);
        sent[dd] = q.memcpy(s.recv[dd], s.send[dd], k::kv_stage_bytes(qs_.shape_of(d), np), packed);
      }
      for (int d = 0; d < na_; ++d) {
        const size_t dd = static_cast<size_t>(d);
        sent[dd].wait_and_throw();
        placed[dd] = k::kv_stage_scatter(side(d), qs_.shape_of(d), cards_[dd]->qc[static_cast<size_t>(s.first + l)], slot, p0, np, s.recv[dd]);
      }
    }
  for (auto &e : placed) e.wait_and_throw();
  // ---- the sequence state ----
  for (int d = 0; d < nc_; ++d) {
    const size_t dd = static_cast<size_t>(d);
    Card &D = *cards_[dd];
    std::vector<Piece> v;
    size_t at = 0;
    auto add = [&](const void *src, void *dst, size_t bytes) {
      v.push_back({src, dst, bytes, at});
      at += (bytes + 63) / 64 * 64;
    };
    if (d < na_) {
      const k::GdnShape whole = m.gs_.shape_of(0), part = gs_.shape_of(d);
      for (const int l : m.gs_.layers) {
        const k::GdnState &a = S.gst[static_cast<size_t>(l)];
        k::GdnState &b = D.gst[static_cast<size_t>(s.first + l)];
        const size_t part_S = k::gdn_S_elems(part);
        add(a.S + static_cast<size_t>(d) * part_S, b.S + sl * b.slot_S, part_S * sizeof(float));
        // the window [3][q | k | v]: this card's heads of each section. The next call reads win[gdn_par ^ 1], gdn_par 0.
        const size_t kw = static_cast<size_t>(part.key_w()), vw = static_cast<size_t>(part.val_w()), KW = static_cast<size_t>(whole.key_w());
        for (size_t t = 0; t < 3; ++t) {
          const bf16 *src = a.win[par] + t * static_cast<size_t>(whole.conv_ch());
          bf16 *dst = b.win[1] + sl * b.slot_win + t * static_cast<size_t>(part.conv_ch());
          add(src + dd * kw, dst, kw * 2);
          add(src + KW + dd * kw, dst + kw, kw * 2);
          add(src + 2 * KW + dd * vw, dst + 2 * kw, vw * 2);
        }
      }
      for (const int l : m.qs_.layers) add(S.qc[static_cast<size_t>(l)].ring, D.qc[static_cast<size_t>(s.first + l)].ring + sl * ring, ring * 2);
    }
    if (m.ps_.layer >= 0) add(S.ple_st.ring, D.ple_st.ring + sl * D.ple_st.slot_elems, D.ple_st.slot_elems * 2);
    if (v.empty()) continue;
    if (at > P.blob) throw std::logic_error("qwen38 model: a prefill stage's state outgrew its hand-over buffer");
    std::vector<sycl::event> packed;
    for (const Piece &x : v) packed.push_back(k::copy_by_kernel(q, s.send[dd] + x.at, x.from, x.bytes));
    q.memcpy(s.recv[dd], s.send[dd], at, packed).wait_and_throw();
    for (const Piece &x : v) k::copy_by_kernel(side(d), x.to, s.recv[dd] + x.at, x.bytes);
    side(d).wait_and_throw();
  }
}

}  // namespace xenithium::arch::qwen38
