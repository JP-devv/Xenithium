// Muse Glimmer image rows: virtual token ids, a pool on every card, leases and prompt preparation. Mirrors the
// interface the qwen35 runtime consumes from arch::VisionStore (pool / cards / prepare / image token / pad token)
// without touching the Qwen store. Encoding is synchronous on the first prepare() that names an image; the
// encode-ahead hooks are deliberately no-ops (see the delivery notes).
#include "xenithium/arch/muse_glimmer/vision_device.hpp"

#include <algorithm>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace xenithium::arch::muse_glimmer {

MuseVisionStore::Lease::~Lease() {
  if (store && key) store->release(key);
}

MuseVisionStore::MuseVisionStore(Fabric &fab, std::unique_ptr<MuseVisionTower> tower, const MuseVisionConfig &vc,
                                 int64_t vocab, int64_t rows)
    : fab_(fab), tower_(std::move(tower)), vc_(vc), vocab_(vocab), rows_(rows) {
  if (rows <= 0) throw std::invalid_argument("muse vision store: no image rows");
  if (tower_->out_dim() != kMuseVisionProjectionOut)
    throw std::runtime_error("muse vision store: projection width " + std::to_string(tower_->out_dim()) + " != " +
                             std::to_string(kMuseVisionProjectionOut));
  const size_t bytes = pool_bytes(vc_, rows_, tower_->out_dim());
  for (size_t c = 0; c < fab_.size(); ++c) {
    void *p = fab_.alloc(c, bytes);
    if (!p) throw std::runtime_error("muse vision store: out of device memory on card " + std::to_string(c));
    pool_.push_back(p);
  }
  next_base_ = vocab;
}

MuseVisionStore::~MuseVisionStore() {
  for (size_t c = 0; c < pool_.size(); ++c) fab_.compute(c).wait();
  for (void *p : pool_) fab_.release(p);
}

int64_t MuseVisionStore::alloc_rows(int tokens) {
  if (tokens <= 0 || tokens > rows_) return -1;
  // Reuse only a free entry of exactly the same size, so a reused row range can never overlap a live one.
  uint64_t reuse = 0;
  for (const auto &kv : by_key_) {
    const Entry &e = kv.second;
    if (e.refs || e.row < 0 || e.tokens != tokens) continue;
    if (!reuse || e.used < by_key_.at(reuse).used) reuse = kv.first;
  }
  if (reuse) {
    const int64_t row = by_key_.at(reuse).row;
    by_base_.erase(by_key_.at(reuse).base);
    by_key_.erase(reuse);
    return row;
  }
  if (rows_allocated_ + tokens > rows_) return -1;
  const int64_t row = rows_allocated_;
  rows_allocated_ += tokens;
  return row;
}

void MuseVisionStore::release(uint64_t key) {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = by_key_.find(key);
  if (it == by_key_.end()) return;
  Entry &e = it->second;
  if (e.refs > 0) --e.refs;
}

std::vector<void *> MuseVisionStore::rows_of(int64_t row) const {
  std::vector<void *> out;
  const size_t stride = static_cast<size_t>(kMuseVisionProjectionOut) * 2;
  for (const void *p : pool_) out.push_back(static_cast<char *>(const_cast<void *>(p)) + static_cast<size_t>(row) * stride);
  return out;
}

std::shared_ptr<MuseVisionStore::Lease> MuseVisionStore::add(MuseVisionInput &&in, std::string &err) {
  const int per = in.gh * in.gw;
  if (in.frames <= 0 || per <= 0 || (in.gh % vc_.merge) || (in.gw % vc_.merge)) {
    err = "muse vision: invalid image grid";
    return nullptr;
  }
  const int tokens = per * in.frames / (vc_.merge * vc_.merge), patches = per * in.frames;
  if (patches > tower_->max_patches()) {
    err = "the image needs " + std::to_string(patches) + " patches, more than the server's image rows";
    return nullptr;
  }
  std::lock_guard<std::mutex> lk(mu_);
  const int64_t row = alloc_rows(tokens);
  if (row < 0) {
    err = "no room for the image in the vision pool now (retry)";
    return nullptr;
  }
  const uint64_t key = ++tick_;
  Entry &e = by_key_[key];
  e.base = next_base_;
  e.row = row;
  e.tokens = tokens;
  e.video = in.video;
  e.refs = 1;
  e.used = tick_;
  e.input = std::make_unique<MuseVisionInput>(std::move(in));
  by_base_[e.base] = key;
  next_base_ += tokens;
  auto lease = std::shared_ptr<Lease>(new Lease{.base = e.base, .tokens = tokens, .store = this, .key = key});
  return lease;
}

int32_t MuseVisionStore::pad_token(int64_t id) const {
  auto it = by_base_.upper_bound(id);
  if (it == by_base_.begin()) return vc_.image_token;
  --it;
  auto e = by_key_.find(it->second);
  if (e == by_key_.end() || id >= e->second.base + e->second.tokens) return vc_.image_token;
  return e->second.video ? vc_.video_token : vc_.image_token;
}

void MuseVisionStore::prepare(const int32_t *tokens, int m, int32_t *out) {
  std::lock_guard<std::mutex> lk(mu_);
  for (int i = 0; i < m; ++i) {
    const int64_t id = tokens[i];
    if (id < vocab_) {
      out[i] = static_cast<int32_t>(id);
      continue;
    }
    auto it = by_base_.upper_bound(id);
    if (it == by_base_.begin()) {
      out[i] = vc_.image_token;
      continue;
    }
    --it;
    auto e = by_key_.find(it->second);
    if (e == by_key_.end() || id >= e->second.base + e->second.tokens) {
      out[i] = vc_.image_token;
      continue;
    }
    Entry &en = e->second;
    if (!en.encoded) {
      if (!en.input) throw std::logic_error("muse vision store: an image lost its input before encoding");
      std::lock_guard<std::mutex> enc(encode_mu_);
      tower_->encode(*en.input, rows_of(en.row));
      en.input.reset();
      en.encoded = true;
    }
    out[i] = static_cast<int32_t>(vocab_ + en.row + (id - en.base));
  }
}

}  // namespace xenithium::arch::muse_glimmer
