#include "xenithium/model/ocast.hpp"

#include <algorithm>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>

#include "xenithium/util/json.hpp"
#include "xenithium/util/sha256.hpp"

namespace xenithium::model {

namespace k = kernels;
using json::Value;

namespace {

constexpr size_t kHeader = 64, kEntry = 64, kDigest = 32;
constexpr uint64_t kMaxFile = 1ull << 30, kMaxPolicy = 16ull << 20;
constexpr int64_t kFullSteps = 65536, kFadedSteps = 196608;  // the steering fades over a very long reply
constexpr float kFaded = 0.25f;
constexpr float kLoopState = 2.5f;       // the controller state a loop leaves: above any think-exit threshold
constexpr float kHardClose = 10000.f;    // the close token's bias when only the reserved output is left
constexpr size_t kParkedMax = 64;

template <class T>
T rd(const char *p) {
  static_assert(std::endian::native == std::endian::little);
  T v;
  std::memcpy(&v, p, sizeof v);
  return v;
}

std::string lower(std::string s) {
  for (char &c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

float half_value(uint16_t h) {
  const int e = (h >> 10) & 31, m = h & 1023;
  const float s = h & 0x8000 ? -1.f : 1.f;
  if (e == 31) return m ? std::nanf("") : s * INFINITY;
  return s * (e == 0 ? std::ldexp(static_cast<float>(m), -24) : std::ldexp(static_cast<float>(m + 1024), e - 25));
}
float bf16_value(uint16_t b) { return std::bit_cast<float>(static_cast<uint32_t>(b) << 16); }

struct Policy {
  std::string file;
  [[noreturn]] void bad(const std::string &why) const { throw std::runtime_error("ocast: " + file + ": " + why); }
  double num(const Value &o, const char *key, double dflt, double lo, double hi) const {
    const Value *v = o.get(key);
    if (!v || v->is_null()) return dflt;
    if (!v->is_number() || !(v->num >= lo && v->num <= hi))
      bad(std::string(key) + " must be a number in " + std::to_string(lo) + " .. " + std::to_string(hi));
    return v->num;
  }
  float real(const Value &o, const char *key, float dflt) const { return static_cast<float>(num(o, key, dflt, -1e9, 1e9)); }
  int integer(const Value &o, const char *key, int dflt, int lo, int hi) const { return static_cast<int>(num(o, key, dflt, lo, hi)); }
  bool flag(const Value &o, const char *key, bool dflt) const {
    const Value *v = o.get(key);
    return v && v->is_bool() ? v->b : dflt;
  }
  void range(const Value &o, const char *key, int &first, int &last) const {
    const Value *v = o.get(key);
    if (!v || v->is_null()) return;
    if (!v->is_array() || v->arr.size() != 2 || !v->arr[0].is_number() || !v->arr[1].is_number()) bad(std::string(key) + " must be [first, last]");
    first = static_cast<int>(v->arr[0].num), last = static_cast<int>(v->arr[1].num);
  }
  k::SteerMode mode(const std::string &s) const {
    if (s == "additive" || s == "add") return k::SteerMode::additive;
    if (s == "norm_preserving") return k::SteerMode::norm_preserving;
    if (s == "clamped_norm_preserving" || s == "cosine_clamp") return k::SteerMode::clamped;
    if (s == "geodesic_cosine_clamp") return k::SteerMode::geodesic;
    if (s == "lowrank_geodesic") return k::SteerMode::low_rank;
    bad("unknown inject mode '" + s + "'");
  }
  std::vector<float> reals(const Value &o, const char *key) const {
    std::vector<float> out;
    if (const Value *v = o.get_array(key))
      for (const Value &x : v->arr) {
        if (!x.is_number() || !std::isfinite(static_cast<float>(x.num))) bad(std::string(key) + " must hold finite numbers");
        out.push_back(static_cast<float>(x.num));
      }
    return out;
  }
  OcastThinkExit think_exit(const Value &o, OcastThinkExit t) const {
    auto first_of = [&](const char *a, const char *b) { return o.get(a) ? a : b; };
    t.enabled = flag(o, "enabled", t.enabled);
    t.close_token = integer(o, first_of("think_close_token", "think_close_token_id"), t.close_token, -1, 1 << 30);
    t.min_think = integer(o, "min_think_tokens", t.min_think, 0, 1 << 30);
    t.gate = integer(o, "pid_gate_index", t.gate, -1, k::kSteerMaxGates - 1);
    t.threshold = std::max(0.f, real(o, first_of("pid_threshold", "pid_u_threshold"), t.threshold));
    t.full = real(o, "pid_full", t.full);
    if (t.full <= t.threshold) t.full = t.threshold + 1.f;
    t.max_think = integer(o, first_of("max_think_tokens", "soft_think_budget"), t.max_think, 0, 1 << 30);
    if (t.max_think > 0) t.min_think = std::min(t.min_think, t.max_think);  // else the budget would wait for the minimum
    t.reserve_output = integer(o, "reserve_output_tokens", t.reserve_output, 0, 1 << 30);
    t.ramp = std::max(1, integer(o, "ramp_tokens", t.ramp, 0, 1 << 30));
    t.bias_start = std::max(0.f, real(o, first_of("bias_start", "base_boost"), t.bias_start));
    t.bias_max = std::max(t.bias_start, real(o, first_of("bias_max", "max_boost"), t.bias_max));
    return t;
  }
};

void read_policy(const Value &root, const Policy &p, Ocast &o) {
  if (const auto *m = root.get_string("mode"); m && *m != "cast") p.bad("policy mode '" + *m + "' (this build runs cast)");
  o.streams = p.integer(root, "hc", 1, 1, 64);
  o.scale = p.real(root, "scale", 1.f);
  p.range(root, "layer_range", o.first, o.last);
  if (const Value *c = root.get_object("cast")) {
    o.router_layer = p.integer(*c, "router_layer", -1, -1, 4096);
    o.routes = p.integer(*c, "n_routes", 0, 0, 16);
    o.experts = p.integer(*c, "n_experts", 0, 0, 16);
    o.think_after = p.integer(*c, "think_after", 24, 0, 1 << 30);
    o.min_margin = p.real(*c, "min_margin", 0.f);
    o.ood_rank = p.integer(*c, "ood_rank", 0, 0, 256);
    o.ood_max = p.real(*c, "ood_max_dist", 0.f);
    o.ood_whiten = -1;
    if (const auto *w = c->get_string("ood_whiten_mode")) {
      o.ood_whiten = *w == "none" ? 0 : *w == "diag_inv_std" ? 1 : *w == "diag_mahalanobis" ? 2 : -1;
      if (o.ood_whiten < 0) p.bad("unknown ood_whiten_mode '" + *w + "'");
    }
    o.skip_answer_on_tools = p.flag(*c, "skip_answer_on_tools", false);
    o.rank = p.integer(*c, "low_rank_rank", 0, 0, k::kSteerMaxRank);
    o.router_bias = p.reals(*c, "router_bias");
    o.router_bias.resize(static_cast<size_t>(o.routes), 0.f);
    o.expert_alpha = p.reals(*c, c->get("expert_alpha") ? "expert_alpha" : "expert_lowrank_alpha");
    o.expert_alpha.resize(static_cast<size_t>(o.experts), 0.06f);
    if (const Value *n = c->get_array("route_names"))
      for (const Value &x : n->arr) o.route_names.push_back(x.str);
    o.route_names.resize(static_cast<size_t>(o.routes));
    if (const Value *m = c->get_array("route_map"))
      for (const Value &row : m->arr) {
        if (!row.is_array() || row.arr.size() != 3) p.bad("route_map rows are [first, thinking, answer]");
        for (const Value &x : row.arr) {
          const int e = x.is_number() ? static_cast<int>(x.num) : -1;
          if (e >= o.experts) p.bad("route_map names expert " + std::to_string(e) + " of " + std::to_string(o.experts));
          o.route_map.push_back(e);
        }
      }
    if (o.route_map.size() != static_cast<size_t>(o.routes) * 3) p.bad("route_map must have n_routes rows");
    if (const Value *m = c->get_array("expert_inject_mode"))
      for (const Value &x : m->arr) o.expert_mode.push_back(p.mode(x.str));
    o.expert_mode.resize(static_cast<size_t>(o.experts), k::SteerMode::additive);
    if (const Value *t = c->get_array("expert_target_cos"))
      for (const Value &x : t->arr) {
        std::vector<float> row;
        if (x.is_number()) row.push_back(static_cast<float>(x.num));
        else
          for (const Value &y : x.arr) row.push_back(static_cast<float>(y.num));
        o.expert_target.push_back(std::move(row));
      }
    o.expert_target.resize(static_cast<size_t>(o.experts));
    if (const Value *t = c->get_object("think_exit")) o.think_exit = p.think_exit(*t, {});
    if (const Value *t = c->get_object("think_exit_by_effort"))
      for (const auto &[name, v] : t->obj)
        if (v.is_object()) o.think_exit_by_effort[lower(name)] = p.think_exit(v, o.think_exit);
    if (const Value *t = c->get_object("think_exit_by_route"))
      for (const auto &[name, v] : t->obj)
        if (v.is_object()) o.think_exit_by_route[lower(name)] = p.think_exit(v, o.think_exit);
  }
  if (const Value *t = root.get_object("token_gates")) {
    o.protos = p.integer(*t, "k_protos", 1, 1, k::kSteerMaxProtos);
    o.stream_mean = p.flag(*t, "use_stream_mean_cos", false) || o.protos > 1;
    o.gate_scale = p.real(*t, "scale", 1.f);
    if (o.routes == 0) o.think_after = p.integer(*t, "think_after", o.think_after, 0, 1 << 30);
    const int layer = p.integer(*t, "gate_layer", 0, 0, 4096);
    int first = 0, last = -1;
    p.range(*t, "layer_range", first, last);
    if (last < first) first = o.first, last = o.last;
    if (const Value *gs = t->get_array("gates"))
      for (const Value &g : gs->arr) {
        if (!g.is_object()) p.bad("a token gate must be an object");
        OcastGate x;
        if (const auto *n = g.get_string("name")) x.name = *n;
        x.layer = p.integer(g, "gate_layer", 0, 0, 4096);
        if (x.layer == 0) x.layer = layer;
        p.range(g, "layer_range", x.first, x.last);
        if (x.last < x.first) x.first = first, x.last = last;
        x.cfg.tau_lo = p.real(g, "tau_lo", x.cfg.tau_lo);
        x.cfg.tau_hi = p.real(g, "tau_hi", x.cfg.tau_hi);
        x.cfg.scale = p.real(g, "scale", 1.f);
        x.cfg.sign = p.real(g, "sign", 1.f);
        x.cfg.phase_mask = p.integer(g, "phase_mask", 7, 0, 7);
        const std::string *m = g.get_string("inject_mode");
        x.move.mode = m ? p.mode(*m) : k::SteerMode::geodesic;
        if (x.move.mode == k::SteerMode::low_rank) p.bad("gate '" + x.name + "': a gate has no low-rank map");
        const bool clamps = x.move.mode == k::SteerMode::clamped || x.move.mode == k::SteerMode::geodesic;
        x.move.is_cos = clamps && (g.get("target_cos") || !g.get("target_proj"));
        x.move.target = x.move.is_cos ? p.real(g, "target_cos", 0.15f) : p.real(g, "target_proj", 0.f);
        x.move.active = 1;
        if (const Value *c = g.get_object("pid")) {
          x.cfg.kp = static_cast<float>(p.num(*c, "kp", 1, 0, 1e6));
          x.cfg.ki = static_cast<float>(p.num(*c, "ki", 0, 0, 1e6));
          x.cfg.kd = static_cast<float>(p.num(*c, "kd", 0, 0, 1e6));
          x.cfg.gamma = static_cast<float>(p.num(*c, "gamma", 0, 0, 1));
          x.cfg.i_max = static_cast<float>(p.num(*c, "i_max", 0, 0, 1e6));
        }
        o.gates.push_back(std::move(x));
      }
    if (o.gates.size() > static_cast<size_t>(k::kSteerMaxGates)) p.bad("more than " + std::to_string(k::kSteerMaxGates) + " token gates");
  }
  if (const auto *d = root.get_string("default_profile")) o.default_profile = lower(*d);
  if (const Value *a = root.get_object("auto_select")) {
    if (const auto *s = a->get_string("tools")) o.tools_profile = lower(*s);
    if (const auto *s = a->get_string("low_effort")) o.low_effort_profile = lower(*s);
    if (const auto *s = a->get_string("default")) o.default_profile = lower(*s);
  }
  if (const Value *ps = root.get_object("profiles"))
    for (const auto &[name, v] : ps->obj) {
      if (!v.is_object()) continue;
      OcastProfile x;
      x.skip_answer = p.flag(v, "skip_answer", false);
      if (const Value *s = v.get("answer_steering"); s && s->is_bool()) x.skip_answer = !s->b;
      x.skip_think = p.flag(v, "skip_think_steering", false);
      if (p.flag(v, "safety_only", false)) x.skip_answer = x.skip_think = true;
      x.alpha_scale = p.real(v, v.get("alpha_scale") ? "alpha_scale" : "scale", 1.f);
      x.think_after = p.integer(v, "think_after", -1, -1, 1 << 30);
      if (const Value *te = v.get_object("think_exit")) x.has_exit = true, x.exit = p.think_exit(*te, o.think_exit);
      o.profiles[lower(name)] = x;
    }
}

// The tensors the policy names, at their shapes.
void check_tensors(const Policy &p, Ocast &o) {
  const int64_t S = o.streams;
  auto need = [&](const std::string &name, int64_t elems) {
    const OcastTensor *t = o.find(name);
    if (!t) p.bad("tensor " + name + " is missing");
    if (static_cast<int64_t>(t->data.size()) != elems)
      p.bad("tensor " + name + " has " + std::to_string(t->data.size()) + " values, not " + std::to_string(elems));
  };
  for (const char *name : {"router.mu", "tgate.mu"})
    if (const OcastTensor *t = o.find(name); t && o.hidden == 0) o.hidden = static_cast<int>(t->dims.back());
  if (o.hidden < 1) p.bad("no router.mu or tgate.mu");
  const int64_t H = o.hidden, W = S * H, X = o.experts, G = static_cast<int64_t>(o.gates.size()), R = o.rank;
  if (o.routes > 0) {
    if (o.router_layer < 0) p.bad("routes without a router_layer");
    need("router.mu", W);
    need("router.w", o.routes * W);
    if (o.find("router.ood_inv_std")) need("router.ood_inv_std", W);
    if (o.ood_rank > 0) need("router.ood_basis", o.ood_rank * W);
  }
  if (o.ood_whiten < 0) o.ood_whiten = o.find("router.ood_inv_std") ? 1 : 0;
  if (X > 0 && o.last >= o.first) {
    bool low = false, dir = false;
    for (const auto m : o.expert_mode) (m == k::SteerMode::low_rank ? low : dir) = true;
    if (low && R < 1) p.bad("low-rank experts without low_rank_rank");
    for (int l = o.first; l <= o.last; ++l) {
      const std::string n = std::to_string(l);
      if (dir) need("direction." + n, X * W);
      if (low) need("lowrank.u." + n, X * R * W), need("lowrank.v." + n, X * R * W), need("lowrank.b." + n, X * R * S);
    }
    for (const char *name : {"exp.rho", "exp.stream_scale"})
      if (const OcastTensor *t = o.find(name)) {
        const auto n = static_cast<int64_t>(t->data.size());
        if (n != X * S && (t->dims.size() != 3 || n != t->dims[0] * X * S || (t->dims[0] != o.last - o.first + 1 && t->dims[0] <= o.last)))
          p.bad(std::string("tensor ") + name + " fits neither the experts nor their layers");
      }
  }
  if (G > 0) {
    const OcastTensor *mu = o.find("tgate.mu");
    if (!mu || (static_cast<int64_t>(mu->data.size()) != W && static_cast<int64_t>(mu->data.size()) != G * W)) p.bad("tensor tgate.mu is missing or of another shape");
    need(o.find("tgate.c_mp") ? "tgate.c_mp" : "tgate.c", G * o.protos * W);
    for (const char *name : {"gate.rho", "gate.stream_scale"})
      if (o.find(name)) need(name, G * S);
    for (int g = 0; g < G; ++g)
      for (int l = o.gates[static_cast<size_t>(g)].first; l <= o.gates[static_cast<size_t>(g)].last; ++l) {
        const std::string name = "tgate.dir.g" + std::to_string(g) + "." + std::to_string(l);
        if (o.find(name)) need(name, W);
        if (l < o.gates[static_cast<size_t>(g)].layer) p.bad("gate " + std::to_string(g) + " steers layer " + std::to_string(l) + " before it is read");
      }
  }
  if (X > 0 && o.routes > 0 && o.first <= 0) p.bad("the experts' layers start at 1 or later");
}

}  // namespace

Ocast Ocast::load(const std::string &path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("ocast: cannot read " + path);
  const auto size = static_cast<uint64_t>(f.tellg());
  if (size > kMaxFile) throw std::runtime_error("ocast: " + path + ": larger than any steering bundle");
  std::string bytes(size, '\0');
  f.seekg(0);
  if (!f.read(bytes.data(), static_cast<std::streamsize>(size))) throw std::runtime_error("ocast: cannot read " + path);
  return parse(bytes, path);
}

Ocast Ocast::parse(std::string_view b, const std::string &name) {
  const Policy p{name};
  const uint64_t size = b.size();
  if (size < kHeader + kDigest || b.substr(0, 8) != std::string_view("OCAST\0\0\0", 8)) p.bad("not an .ocast file");
  util::Sha256 sha;
  sha.update(b.substr(0, size - kDigest));
  if (std::memcmp(sha.finish().data(), b.data() + size - kDigest, kDigest) != 0) p.bad("SHA-256 mismatch: the file is damaged or incomplete");
  const char *h = b.data();
  const auto version = rd<uint32_t>(h + 8);
  if (version != 1 && version != 2) p.bad("format version " + std::to_string(version) + " (this build reads 1 and 2)");
  const auto pol_at = rd<uint64_t>(h + 16), pol_n = rd<uint64_t>(h + 24), dir_at = rd<uint64_t>(h + 32);
  const auto data_at = rd<uint64_t>(h + 48), data_n = rd<uint64_t>(h + 56);
  const uint64_t count = rd<uint32_t>(h + 40), end = size - kDigest;
  auto inside = [&](uint64_t at, uint64_t n) { return at <= end && n <= end - at; };
  if (pol_n > kMaxPolicy || !inside(pol_at, pol_n) || count > 4096 || !inside(dir_at, count * kEntry) || !inside(data_at, data_n))
    p.bad("a section lies outside the file");
  // every tensor in the payload and apart from the others, so the values read stay within the file's size
  auto in_payload = [&](uint64_t at, uint64_t n) { return at >= data_at && at - data_at <= data_n && n <= data_n - (at - data_at); };
  std::vector<std::pair<uint64_t, uint64_t>> spans;
  Value root;
  std::string err;
  if (!json::parse(b.substr(pol_at, pol_n), root, &err, 32) || !root.is_object()) p.bad("policy JSON: " + (err.empty() ? "not an object" : err));
  Ocast o;
  o.path = name;
  read_policy(root, p, o);
  for (uint64_t i = 0; i < count; ++i) {
    const char *e = h + dir_at + i * kEntry;
    const auto at = rd<uint64_t>(e + 48), n = rd<uint64_t>(e + 56);
    if (!in_payload(at, n)) p.bad("tensor entry " + std::to_string(i) + " lies outside the payload");
    spans.emplace_back(at, n);
  }
  std::ranges::sort(spans);
  for (size_t i = 1; i < spans.size(); ++i)
    if (spans[i].first - spans[i - 1].first < spans[i - 1].second) p.bad("two tensors share bytes of the payload");
  for (uint64_t i = 0; i < count; ++i) {
    const char *e = h + dir_at + i * kEntry;
    const std::string tn(e, strnlen(e, 28));
    const auto dtype = static_cast<uint8_t>(e[28]), nd = static_cast<uint8_t>(e[29]);
    const auto at = rd<uint64_t>(e + 48), n = rd<uint64_t>(e + 56);
    if (tn.empty() || dtype > 2 || nd < 1 || nd > 4 || !inside(at, n)) p.bad("tensor entry " + std::to_string(i) + " is malformed");
    OcastTensor t;
    uint64_t elems = 1;
    for (int d = 0; d < nd; ++d) {
      const auto dim = rd<uint32_t>(e + 32 + d * 4);
      t.dims.push_back(dim);
      elems = dim == 0 || elems > kMaxFile / dim ? 0 : elems * dim;
    }
    if (elems == 0 || n != elems * (dtype == 0 ? 4 : 2)) p.bad("tensor " + tn + ": its size does not match its shape");
    t.data.resize(elems);
    for (uint64_t j = 0; j < elems; ++j) {
      const char *v = h + at + j * (dtype == 0 ? 4 : 2);
      t.data[j] = dtype == 0 ? rd<float>(v) : dtype == 1 ? half_value(rd<uint16_t>(v)) : bf16_value(rd<uint16_t>(v));
      if (!std::isfinite(t.data[j])) p.bad("tensor " + tn + " holds a value that is not finite");
    }
    if (!o.tensors.emplace(tn, std::move(t)).second) p.bad("tensor " + tn + " appears twice");
  }
  check_tensors(p, o);
  return o;
}

const OcastTensor *Ocast::find(const std::string &name) const {
  const auto it = tensors.find(name);
  return it == tensors.end() ? nullptr : &it->second;
}

bool Ocast::gate_steers(int g, int l) const {
  const OcastGate &x = gates[static_cast<size_t>(g)];
  return l >= x.first && l <= x.last && find("tgate.dir.g" + std::to_string(g) + "." + std::to_string(l)) != nullptr;
}
bool Ocast::gates_read(int l) const {
  return std::ranges::any_of(gates, [&](const OcastGate &g) { return g.layer == l; });
}
bool Ocast::steers(int l) const {
  if (expert_layer(l)) return true;
  for (int g = 0; g < static_cast<int>(gates.size()); ++g)
    if (gate_steers(g, l)) return true;
  return false;
}
int Ocast::last_layer() const {
  int l = std::max(router_layer, experts > 0 ? last : -1);
  for (const OcastGate &g : gates) l = std::max({l, g.layer, g.last});
  return l;
}

k::SteerMove Ocast::expert_move(int e, int l) const {
  const auto x = static_cast<size_t>(e);
  k::SteerMove m;
  m.mode = expert_mode[x];
  m.active = 1;
  if (m.mode == k::SteerMode::low_rank) {
    m.target = expert_alpha[x];
  } else if (m.mode == k::SteerMode::clamped || m.mode == k::SteerMode::geodesic) {
    const auto &t = expert_target[x];
    const auto i = static_cast<size_t>(l - first);
    m.is_cos = 1;
    m.target = t.empty() ? 0.f : i < t.size() ? t[i] : t[0];
  }
  return m;
}

const OcastThinkExit &Ocast::exit_for(const std::string &effort) const {
  const std::string e = lower(effort);
  for (const std::string &name : {e, std::string(e == "xhigh" || e == "max" ? "high" : e == "minimal" ? "low" : "")})
    if (const auto it = think_exit_by_effort.find(name); !name.empty() && it != think_exit_by_effort.end()) return it->second;
  return think_exit;
}

int Ocast::loop_gate() const { return think_exit.gate >= 0 && think_exit.gate < static_cast<int>(gates.size()) ? think_exit.gate : 0; }

const OcastProfile *Ocast::profile(const std::string &name, bool tools, const std::string &effort) const {
  static const OcastProfile plain;
  if (!name.empty()) {
    const auto it = profiles.find(lower(name));
    return it == profiles.end() ? nullptr : &it->second;
  }
  const std::string e = lower(effort);
  const std::string &pick = tools ? tools_profile : e == "low" || e == "minimal" ? low_effort_profile : default_profile;
  for (const std::string *n : {&pick, &default_profile})
    if (const auto it = profiles.find(*n); it != profiles.end()) return &it->second;
  return &plain;
}

Ocast::Route Ocast::route(std::span<const float> h) const {
  Route out;
  const auto W = static_cast<size_t>(width());
  if (routes < 1) return out;
  if (h.size() != W) throw std::invalid_argument("ocast: route takes one row of every stream");
  const float *mu = find("router.mu")->data.data(), *w = find("router.w")->data.data();
  const OcastTensor *inv = ood_whiten > 0 ? find("router.ood_inv_std") : nullptr, *basis = ood_rank > 0 ? find("router.ood_basis") : nullptr;
  std::vector<double> d(W);
  double ss = 0, ssw = 0;
  for (size_t j = 0; j < W; ++j) {
    d[j] = static_cast<double>(h[j]) - mu[j];
    ss += d[j] * d[j];
    if (inv) ssw += d[j] * inv->data[j] * d[j] * inv->data[j];
  }
  const double norm = 1 / std::sqrt(ss + 1e-12);
  double best = -1e30, second = -1e30;
  for (int r = 0; r < routes; ++r) {
    double a = 0;
    for (size_t j = 0; j < W; ++j) a += d[j] * w[static_cast<size_t>(r) * W + j];
    const double s = router_bias[static_cast<size_t>(r)] + a * norm;
    if (s > best) second = best, best = s, out.route = r;
    else second = std::max(second, s);
  }
  if (routes > 1) {
    out.margin = static_cast<float>(best - second);
    if (best - second < min_margin) out.route = -1;
  }
  if (inv || basis) {
    const double n2 = inv ? ssw : ss;
    const double s = ood_whiten == 2 ? 1 : 1 / std::sqrt(n2 + 1e-12);
    double in = 0;
    for (int b = 0; basis && b < ood_rank; ++b) {
      double a = 0;
      for (size_t j = 0; j < W; ++j) a += d[j] * (inv ? inv->data[j] : 1.0) * basis->data[static_cast<size_t>(b) * W + j];
      in += a * s * a * s;
    }
    const double dist = std::sqrt(std::max(0.0, n2 * s * s - in));
    out.ood = static_cast<float>(dist);
    if (ood_max > 0 && dist > ood_max) {
      out.route = -1;
      out.strength = static_cast<float>(std::max<double>(kFaded, 1 - (1 - kFaded) * (dist - ood_max) / (0.4 * ood_max)));
    }
  }
  return out;
}

float OcastThinkExit::bias(int64_t think, int64_t generated, int64_t max_tokens, float u) const {
  if (!enabled || bias_max <= 0) return 0.f;
  const int64_t keep = reserve_output > 0 && max_tokens > 1 ? std::min<int64_t>(reserve_output, std::max<int64_t>(1, max_tokens / 2)) : 0;
  if (keep > 0 && generated >= max_tokens - keep) return std::max(bias_max, kHardClose);
  if (think < min_think) return 0.f;
  float at = -1.f;  // how far along the ramp, < 0: not triggered
  if (gate >= 0 && u >= threshold) at = std::max(at, std::clamp((u - threshold) / std::max(1e-6f, full - threshold), 0.f, 1.f));
  if (max_think > 0 && think >= max_think) at = std::max(at, std::clamp(static_cast<float>(think - max_think) / static_cast<float>(ramp), 0.f, 1.f));
  if (keep > 0)
    if (const int64_t from = std::max<int64_t>(0, max_tokens - keep - ramp); generated >= from)
      at = std::max(at, std::clamp(static_cast<float>(generated - from) / static_cast<float>(ramp), 0.f, 1.f));
  return at < 0 ? 0.f : bias_start + at * (bias_max - bias_start);
}

// ---- the tracker -----------------------------------------------------------------------------------------------------

SteerTracker::SteerTracker(const Ocast &o, int slots, int max_rows) : o_(o), max_rows_(max_rows), seqs_(static_cast<size_t>(slots)) {}

void SteerTracker::begin(int slot, uint64_t id, const SteerRequest &r, std::span<const int32_t> replied) {
  Seq &q = seqs_[static_cast<size_t>(slot)];
  q = Seq{};
  if (const auto it = parked_.find(id); it != parked_.end()) {
    q = std::move(it->second);
    parked_.erase(it);
    q.rows.clear();
  }
  q.id = id;
  q.req = r;
  if (!r.on) return;
  q.prof = o_.profile(r.profile, r.tools, r.effort);
  if (!q.prof) throw std::invalid_argument("ocast: no profile '" + r.profile + "' in the steering bundle");
  q.exit = &exit_cfg(q);
  q.pos = {r.think_close < 0 ? Think::done : r.in_think ? Think::inside : Think::lead, 0, 0};
  for (const int32_t t : replied) q.pos = after(q, q.pos, t);
}

void SteerTracker::end(int slot, bool keep) {
  Seq &q = seqs_[static_cast<size_t>(slot)];
  if (keep && q.req.on) {
    if (parked_.size() >= kParkedMax) parked_.erase(parked_.begin());  // (cancelled while preempted: nobody asks for them again)
    const uint64_t id = q.id;
    parked_[id] = std::move(q);
  }
  q = Seq{};
}

void SteerTracker::prompt_row(int slot, std::span<const uint16_t> h) {
  Seq &q = seqs_[static_cast<size_t>(slot)];
  if (!q.req.on || q.routed) return;
  std::vector<float> f(h.size());
  std::ranges::transform(h, f.begin(), bf16_value);
  q.route = o_.route(f);
  q.routed = true;
  q.exit = &exit_cfg(q);
}

const OcastThinkExit &SteerTracker::exit_cfg(const Seq &q) const {
  if (q.prof->has_exit && (q.req.tools || !q.req.profile.empty())) return q.prof->exit;
  const std::string e = lower(q.req.effort);
  if (!q.req.tools && (e.empty() || e == "medium") && q.route.route >= 0)
    if (const auto it = o_.think_exit_by_route.find(lower(o_.route_names[static_cast<size_t>(q.route.route)])); it != o_.think_exit_by_route.end()) return it->second;
  return o_.exit_for(q.req.effort);
}

SteerTracker::Pos SteerTracker::after(const Seq &q, Pos p, int32_t token) const {
  ++p.out;
  if (p.st == Think::lead) p.st = q.req.think_open >= 0 && token == q.req.think_open ? Think::inside : Think::done;
  else if (p.st == Think::inside) {
    if (token == q.req.think_close) p.st = Think::done;
    else ++p.body;
  }
  return p;
}

int SteerTracker::phase(const Seq &q, const Pos &p) const {
  if (p.st == Think::done) return o_.skip_answer_on_tools && q.req.tools ? 0 : 4;
  return p.body < (q.prof->think_after >= 0 ? q.prof->think_after : o_.think_after) ? 2 : 3;
}

void SteerTracker::plan(int slot, const int32_t *tokens, int rows, const int *parent, int row0, k::SteerRow *out) {
  Seq &q = seqs_[static_cast<size_t>(slot)];
  if (rows > max_rows_) throw std::invalid_argument("ocast: a segment of more rows than the tracker was made for");
  q.row0 = row0;
  q.rows.clear();
  for (int r = 0; r < rows; ++r) {
    k::SteerRow &w = out[r];
    w = {};
    if (!q.req.on) continue;
    const int up = parent ? parent[r] : r - 1;
    const Pos p = after(q, up < 0 ? q.pos : q.rows[static_cast<size_t>(up)], tokens[r]);
    q.rows.push_back(p);
    w.parent = up < 0 ? -1 : row0 + up;
    if (up < 0) {
      std::ranges::copy(q.I, w.I);
      std::ranges::copy(q.e, w.e);
    }
    w.phase = phase(q, p);
    if (w.phase == 0) continue;
    const float faded = std::clamp(static_cast<float>(p.out - 1 - kFullSteps) / static_cast<float>(kFadedSteps - kFullSteps), 0.f, 1.f);
    const float s = q.prof->alpha_scale * q.route.strength * (1.f - (1.f - kFaded) * faded);
    w.gate_scale = o_.gate_scale * s;
    if (w.phase == 4 ? q.prof->skip_answer : q.prof->skip_think) continue;  // the experts only: the gates keep guarding
    if (q.route.route >= 0) w.expert = o_.route_map[static_cast<size_t>(q.route.route) * 3 + static_cast<size_t>(w.phase - 2)];
    w.exp_scale = w.expert >= 0 ? o_.scale * s : 0.f;
  }
}

void SteerTracker::commit(int slot, const k::SteerGateOut *gate_out, int n, const int *kept) {
  Seq &q = seqs_[static_cast<size_t>(slot)];
  if (!q.req.on) return;
  const auto G = o_.gates.size();
  const int exit_gate = q.exit->gate;
  for (int x = 0; x < n; ++x) {
    const auto r = static_cast<size_t>(kept ? kept[x] : x);
    q.pos = q.rows.at(r);
    const int ph = phase(q, q.pos);
    const k::SteerGateOut *g = gate_out + (static_cast<size_t>(q.row0) + r) * k::kSteerMaxGates;
    for (size_t i = 0; i < G; ++i) {
      const float before = q.e[i];
      q.I[i] = std::isfinite(g[i].I) ? g[i].I : 0.f;
      q.e[i] = std::isfinite(g[i].e) ? g[i].e : 0.f;
      if (static_cast<int>(i) != exit_gate) continue;
      const k::SteerGateCfg &c = o_.gates[i].cfg;
      const bool sees = ph >= 2 && ((c.phase_mask >> (ph - 2)) & 1);
      q.u = sees ? std::max(0.f, c.kp * q.e[i] + c.ki * q.I[i] + c.kd * (q.e[i] - before)) : 0.f;
    }
    // the loop detector: the loop gate's reading of each thinking token, a run that repeats itself
    q.looped = false;
    if (G == 0) continue;
    if (ph != 2 && ph != 3) {
      q.ring_n = 0;
      continue;
    }
    const int lg = o_.loop_gate();
    const auto li = static_cast<size_t>(lg);
    const k::SteerGateCfg &c = o_.gates[li].cfg;
    if (!((c.phase_mask >> (ph - 2)) & 1)) continue;
    q.ring[static_cast<size_t>(q.ring_n++ % kRing)] = g[li].score * 1000.f + 0.01f * std::sqrt(std::max(0.f, g[li].energy0));
    if (q.ring_n >= 2 * kRing) q.ring_n -= kRing;
    if (steer_loop(q.ring, q.ring_n)) {
      q.looped = true;
      if (exit_gate == lg) q.u = c.kp * kLoopState + c.ki * std::max(c.i_max, kLoopState);
      q.I[li] = c.i_max, q.e[li] = 1.f;  // the brake itself goes to its limit
    }
  }
}

SteerTracker::Bias SteerTracker::bias(int slot, int r) const {
  const Seq &q = seqs_[static_cast<size_t>(slot)];
  if (!q.req.on || static_cast<size_t>(r) >= q.rows.size() || q.rows[static_cast<size_t>(r)].st != Think::inside) return {};
  const OcastThinkExit &t = *q.exit;
  const Pos &p = q.rows[static_cast<size_t>(r)];
  const float b = t.bias(p.body, p.out, q.req.max_tokens, q.u);
  return b > 0 ? Bias{t.close_token >= 0 ? t.close_token : q.req.think_close, b} : Bias{};
}

SteerTracker::View SteerTracker::view(int slot) const {
  const Seq &q = seqs_[static_cast<size_t>(slot)];
  return {q.route.route, q.route.strength, q.pos.body, q.pos.out, q.pos.st == Think::inside, q.looped, q.u,
          q.exit ? q.exit->min_think : 0, q.exit ? q.exit->max_think : 0};
}

bool steer_loop(std::span<const float, 128> ring, int n) {
  if (n < 20) return false;
  const int have = std::min(n, 128);
  auto at = [&](int back) { return ring[static_cast<size_t>((n - 1 - back) % 128)]; };
  for (int p = 1; p <= 20; ++p) {
    const int reps = p == 1 ? 20 : p == 2 ? 12 : p <= 4 ? 8 : 6;
    if (have < p * reps) continue;
    bool same = true;
    for (int i = 0; i < p * (reps - 1) && same; ++i) same = std::fabs(at(i) - at(i + p)) <= 6.f + 0.015f * std::fabs(at(i));
    if (same) return true;
  }
  return false;
}

}  // namespace xenithium::model
