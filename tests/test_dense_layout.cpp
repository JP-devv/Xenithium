// Xenithium · gate dense-layout: how a dense plan's slices lie on the cards (load/dense_layout.hpp) and the dense MLP's
// columns per card on top of it (arch/qwen35/mlp_columns.hpp).
// Written for this engine. Host only, on a synthetic checkpoint: an MLP's gate, up and down as GPTQ int4 tensors of
// the dense 27B's intermediate size (17,408 columns = 136 groups of 128) over a 256-wide hidden state; only the
// tensor headers are read, the file's data is a hole.
//   - the equal split: the rows, column offsets and bytes every load has had, pinned as numbers; a span table of equal
//     parts gives the same slices field by field (one card and two).
//   - uneven tables (84:52 and 78:58 groups): gate, up and down of a card name the same columns, the cards tile the
//     range, and the cards' payload adds up to the unsplit tensors'.
//   - refusals: tables that do not tile, are not whole pieces or name another card count; spans beside sections; an
//     appended tensor with other rows.
//   - the guard (check_slices_follow, check_mlp_slices): a slice cut at other columns than its card's span is refused
//     naming the tensor and both ranges - down at the equal offset, up at other rows than gate, two tables in one plan.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

#include "xenithium/arch/qwen35/mlp_columns.hpp"
#include "xenithium/load/dense_layout.hpp"
#include "xenithium/model/arch.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/util/card_spans.hpp"

namespace fs = std::filesystem;
namespace m = xenithium::model;
namespace ld = xenithium::load;
namespace u = xenithium::util;
namespace q35 = xenithium::arch::qwen35;

namespace {

int g_fail = 0, g_pass = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  ok ? ++g_pass : ++g_fail;
}
// Whether f throws; its text in *msg.
bool throws(const std::function<void()> &f, std::string *msg = nullptr) {
  try {
    f();
  } catch (const std::exception &e) {
    if (msg) *msg = e.what();
    return true;
  }
  return false;
}
bool names(const std::string &text, std::initializer_list<const char *> parts) {
  for (const char *p : parts)
    if (text.find(p) == std::string::npos) return false;
  return true;
}

constexpr int kHidden = 256, kInter = 17408, kGroup = 128;  // the dense 27B's intermediate size, a small hidden size
constexpr int kGroups = kInter / kGroup;                     // 136
const std::string kGate = "m.gate_proj.qweight", kUp = "m.up_proj.qweight", kDown = "m.down_proj.qweight", kHalf = "m.half_proj.qweight";

// A GPTQ int4 Linear [n][k] as its three tensors' headers: qweight I32 [k/8][n], scales F16 [k/128][n], qzeros I32
// [k/128][n/8]; `at` is the running data offset.
std::string gptq_headers(const std::string &module, int n, int k, uint64_t &at) {
  auto tensor = [&](const char *part, const char *dtype, int64_t d0, int64_t d1, int esize) {
    const uint64_t bytes = static_cast<uint64_t>(d0) * static_cast<uint64_t>(d1) * static_cast<uint64_t>(esize);
    const std::string t = "\"" + module + part + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[" + std::to_string(d0) + "," + std::to_string(d1) +
                          "],\"data_offsets\":[" + std::to_string(at) + "," + std::to_string(at + bytes) + "]}";
    at += bytes;
    return t;
  };
  return tensor(".qweight", "I32", k / 8, n, 4) + "," + tensor(".scales", "F16", k / kGroup, n, 2) + "," + tensor(".qzeros", "I32", k / kGroup, n / 8, 4);
}

// gate and up [I][H], down [H][I], and a Linear of half the rows [I / 2][H] (an append that cannot follow gate's rows).
void write_checkpoint(const fs::path &dir) {
  uint64_t data = 0;
  const std::string header = "{" + gptq_headers("m.gate_proj", kInter, kHidden, data) + "," + gptq_headers("m.up_proj", kInter, kHidden, data) + "," +
                             gptq_headers("m.down_proj", kHidden, kInter, data) + "," + gptq_headers("m.half_proj", kInter / 2, kHidden, data) + "}";
  const fs::path file = dir / "model.safetensors";
  {
    std::ofstream o(file, std::ios::binary);
    const uint64_t n = header.size();
    for (int i = 0; i < 8; ++i) o.put(static_cast<char>((n >> (8 * i)) & 0xff));
    o << header;
  }
  fs::resize_file(file, 8 + header.size() + data);  // the tensors' bytes are never read: a hole
}

m::DenseSpec w4_spec(const std::string &name, m::DenseSpec::Split split, const u::CardSpans &spans = {}) {
  m::DenseSpec sp;
  sp.name = name, sp.split = split, sp.store = m::DenseSpec::Store::w4, sp.w4_layout = m::DenseSpec::W4Layout::gptq;
  sp.comp = m::Component::dense_mlp, sp.layer = 0, sp.spans = spans;
  return sp;
}
// The MLP's plan as the dense archs write it: gate by rows with up appended, down by columns.
std::vector<m::DenseSpec> mlp_plan(const u::CardSpans &spans = {}) {
  std::vector<m::DenseSpec> plan = {w4_spec(kGate, m::DenseSpec::Split::rows, spans), w4_spec(kDown, m::DenseSpec::Split::cols, spans)};
  plan[0].append = {kUp};
  return plan;
}
constexpr size_t kGateSpec = 0, kDownSpec = 1;
const std::vector<size_t> kMlpSpecs = {kGateSpec, kDownSpec};

u::CardSpans groups(int card0, int card1) {
  return {.of = {{{0, card0 * kGroup}, {card0 * kGroup, card1 * kGroup}}}, .cards = 2};
}

const ld::DenseSlice &slice_of(const std::vector<ld::DenseSlice> &slices, size_t spec, int card) {
  for (const ld::DenseSlice &s : slices)
    if (s.spec == spec && s.card == card) return s;
  throw std::logic_error("no such slice");
}

bool same_slice(const ld::DenseSlice &a, const ld::DenseSlice &b) {
  return a.spec == b.spec && a.card == b.card && a.src_rows == b.src_rows && a.src_t == b.src_t && a.src_s == b.src_s && a.src_z == b.src_z && a.G == b.G &&
         a.zero_off == b.zero_off && a.col0 == b.col0 && a.rows == b.rows && a.cols == b.cols && a.rows_pad == b.rows_pad && a.esize == b.esize &&
         a.bytes == b.bytes && a.scale_off == b.scale_off && a.payload == b.payload;
}
bool same_slices(const std::vector<ld::DenseSlice> &a, const std::vector<ld::DenseSlice> &b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i)
    if (!same_slice(a[i], b[i])) return false;
  return true;
}

// An int4 slice's bytes on a card from the layout's definition: rows x cols / 2 of codes, then 2 bytes per (group, row)
// of scales, each part rounded up to the store's 4,096-byte boundary.
size_t w4_slice_bytes(int64_t rows, int64_t cols) {
  return ld::dense_align_up(static_cast<size_t>(rows * cols / 2)) + ld::dense_align_up(static_cast<size_t>(rows * (cols / kGroup) * 2));
}
size_t w4_payload(int64_t rows, int64_t cols) { return static_cast<size_t>(rows * cols / 2 + rows * (cols / kGroup) * 2); }

using Rows = std::vector<std::pair<int64_t, int64_t>>;

void equal_split(const m::Checkpoint &ck) {
  const std::vector<ld::DenseSlice> two = ld::dense_slices(ck, mlp_plan(), 2);
  bool rows_ok = two.size() == 4, bytes_ok = two.size() == 4;
  for (int c = 0; c < 2 && two.size() == 4; ++c) {
    const ld::DenseSlice &gate = slice_of(two, kGateSpec, c), &down = slice_of(two, kDownSpec, c);
    const Rows half = {{8704 * c, 8704 * (c + 1)}, {8704 * c, 8704 * (c + 1)}}, all = {{0, kHidden}};
    rows_ok = rows_ok && gate.src_rows == half && gate.rows == 17408 && gate.rows_pad == 17408 && gate.cols == kHidden && gate.col0 == 0 &&
              down.src_rows == all && down.rows == kHidden && down.cols == 8704 && down.col0 == 8704 * c;
    bytes_ok = bytes_ok && gate.bytes == 2297856 && gate.scale_off == 2228224 && gate.payload == 2297856 && down.bytes == 1150976 && down.scale_off == 1114112 &&
               down.payload == 1148928;
  }
  expect(rows_ok, "equal split, two cards: gate | up rows [8704 c, 8704 (c + 1)) of each tensor, down's columns from 8704 c");
  expect(bytes_ok, "equal split, two cards: gate | up 2,297,856 B (scales at 2,228,224), down 1,150,976 B (scales at 1,114,112) per card");
  const std::vector<size_t> card_bytes = ld::dense_card_bytes(ck, mlp_plan(), 2);
  expect(card_bytes == std::vector<size_t>{3448832, 3448832}, "equal split, two cards: 3,448,832 B of MLP per card");
  for (const int cards : {1, 2}) {
    const u::CardSpans even = u::even_card_spans(kInter, kGroup, cards);
    expect(same_slices(ld::dense_slices(ck, mlp_plan(even), cards), ld::dense_slices(ck, mlp_plan(), cards)) &&
               ld::dense_card_bytes(ck, mlp_plan(even), cards) == ld::dense_card_bytes(ck, mlp_plan(), cards),
           "equal spans on " + std::to_string(cards) + " card(s): every slice field and the card bytes equal the plan without spans");
  }
}

void uneven_tables(const m::Checkpoint &ck) {
  const std::vector<ld::DenseSlice> one = ld::dense_slices(ck, mlp_plan(), 1);
  for (const auto &[g0, g1] : {std::pair{84, 52}, std::pair{78, 58}, std::pair{52, 84}}) {
    const u::CardSpans table = groups(g0, g1);
    const std::string on = " at " + std::to_string(g0) + ":" + std::to_string(g1) + " groups";
    const std::vector<ld::DenseSlice> two = ld::dense_slices(ck, mlp_plan(table), 2);
    bool same_columns = true, sizes = true;
    int64_t next = 0;
    size_t gate_payload = 0, down_payload = 0;
    for (int c = 0; c < 2; ++c) {
      const ld::DenseSlice &gate = slice_of(two, kGateSpec, c), &down = slice_of(two, kDownSpec, c);
      const int64_t begin = table[c].start, end = table[c].end(), len = table[c].len;
      const Rows want = {{begin, end}, {begin, end}};
      same_columns = same_columns && gate.src_rows == want && down.col0 == begin && down.cols == len && begin == next;
      next = end;
      sizes = sizes && gate.rows == 2 * len && gate.rows_pad == 2 * len && gate.bytes == w4_slice_bytes(2 * len, kHidden) && down.rows == kHidden &&
              down.bytes == w4_slice_bytes(kHidden, len) && gate.payload == w4_payload(2 * len, kHidden) && down.payload == w4_payload(kHidden, len);
      gate_payload += gate.payload, down_payload += down.payload;
    }
    expect(same_columns && next == kInter, "uneven spans" + on + ": gate, up and down of a card name the same columns, and the cards tile all 17,408");
    expect(sizes, "uneven spans" + on + ": each slice's rows, columns and bytes follow its card's span");
    expect(gate_payload == slice_of(one, kGateSpec, 0).payload && down_payload == slice_of(one, kDownSpec, 0).payload,
           "uneven spans" + on + ": the cards' payload adds up to the unsplit tensors'");
    expect(!throws([&] { ld::check_slices_follow(mlp_plan(table), two, kMlpSpecs, table, kInter, kGroup); }), "uneven spans" + on + ": the guard passes the plan's own slices");
    const std::vector<size_t> card_bytes = ld::dense_card_bytes(ck, mlp_plan(table), 2);
    expect(card_bytes[0] == w4_slice_bytes(2 * table[0].len, kHidden) + w4_slice_bytes(kHidden, table[0].len) &&
               card_bytes[1] == w4_slice_bytes(2 * table[1].len, kHidden) + w4_slice_bytes(kHidden, table[1].len),
           "uneven spans" + on + ": each card is charged its own slices' bytes");
  }
}

void refusals(const m::Checkpoint &ck) {
  std::string msg;
  const u::CardSpans table = groups(84, 52);
  expect(throws([&] { (void)ld::dense_slices(ck, mlp_plan(table), 1); }, &msg) && names(msg, {kGate.c_str(), "[0, 10752) [10752, 17408)"}),
         "refused: a two-card table on one card, naming the tensor and the spans (" + msg + ")");
  const u::CardSpans overlap{.of = {{{0, 84 * kGroup}, {68 * kGroup, 52 * kGroup}}}, .cards = 2};
  expect(throws([&] { (void)ld::dense_slices(ck, mlp_plan(overlap), 2); }, &msg) && names(msg, {kGate.c_str(), "[8704, 15360)"}),
         "refused: spans that overlap and stop short of the last row (" + msg + ")");
  // whole 16-row tiles but not whole 128-k groups: gate | up could be cut there, down cannot
  const u::CardSpans tiles{.of = {{{0, 8720}, {8720, 8688}}}, .cards = 2};
  expect(!throws([&] { (void)ld::dense_slices(ck, {mlp_plan(tiles)[kGateSpec]}, 2); }) &&
             throws([&] { (void)ld::dense_slices(ck, {mlp_plan(tiles)[kDownSpec]}, 2); }, &msg) && names(msg, {kDown.c_str(), "128"}),
         "refused: a column split of an int4 matrix off its 128-k groups; a row split takes 16-row tiles (" + msg + ")");
  const u::CardSpans ragged{.of = {{{0, 8700}, {8700, 8708}}}, .cards = 2};
  expect(throws([&] { (void)ld::dense_slices(ck, {mlp_plan(ragged)[kGateSpec]}, 2); }, &msg) && names(msg, {kGate.c_str(), "16"}),
         "refused: a row split off the 16-row tiles (" + msg + ")");
  m::DenseSpec sectioned = mlp_plan(table)[kGateSpec];
  sectioned.sections = {kInter / 2, kInter / 2};
  expect(throws([&] { (void)ld::dense_slices(ck, {sectioned}, 2); }, &msg) && names(msg, {kGate.c_str(), "sections"}),
         "refused: spans beside sections (" + msg + ")");
  m::DenseSpec short_append = mlp_plan(table)[kGateSpec];
  short_append.append = {kHalf};
  expect(throws([&] { (void)ld::dense_slices(ck, {short_append}, 2); }, &msg) && names(msg, {kHalf.c_str(), kGate.c_str(), "8704", "17408"}),
         "refused: an appended tensor with other rows than the first, naming both (" + msg + ")");
  const m::DenseSpec whole = w4_spec(kGate, m::DenseSpec::Split::replicate, table);
  expect(throws([&] { (void)ld::dense_slices(ck, {whole}, 2); }, &msg) && names(msg, {kGate.c_str(), "rows or cols"}),
         "refused: spans on a tensor that is not split (" + msg + ")");
}

void guard(const m::Checkpoint &ck) {
  std::string msg;
  const u::CardSpans table = groups(84, 52), other = groups(78, 58), even = u::even_card_spans(kInter, kGroup, 2);
  const std::vector<m::DenseSpec> plan = mlp_plan(table);
  const std::vector<ld::DenseSlice> good = ld::dense_slices(ck, plan, 2);
  expect(!throws([&] { ld::check_slices_follow(mlp_plan(), ld::dense_slices(ck, mlp_plan(), 2), kMlpSpecs, even, kInter, kGroup); }),
         "guard: the equal split's slices follow the equal spans");
  // down cut at the equal split's offset while gate | up follow the table: every shape still fits
  std::vector<ld::DenseSlice> down_off = good;
  for (ld::DenseSlice &s : down_off)
    if (s.spec == kDownSpec && s.card == 1) s.col0 = even[1].start;
  expect(throws([&] { ld::check_slices_follow(plan, down_off, kMlpSpecs, table, kInter, kGroup); }, &msg) &&
             names(msg, {kDown.c_str(), "card 1", "[8704, 15360)", "[10752, 17408)"}),
         "guard: down cut at the equal offset is refused, naming the tensor and both ranges (" + msg + ")");
  // up cut at other rows than gate: gate column j would meet up column j'
  std::vector<ld::DenseSlice> up_off = good;
  for (ld::DenseSlice &s : up_off)
    if (s.spec == kGateSpec && s.card == 1) s.src_rows[1] = {even[1].start, even[1].start + table[1].len};
  expect(throws([&] { ld::check_slices_follow(plan, up_off, kMlpSpecs, table, kInter, kGroup); }, &msg) &&
             names(msg, {kUp.c_str(), "card 1", "[8704, 15360)", "[10752, 17408)"}),
         "guard: up cut at other rows than gate is refused, naming up (" + msg + ")");
  // one plan, two tables: each spec's own cut is legal
  std::vector<m::DenseSpec> mixed = plan;
  mixed[kDownSpec].spans = other;
  expect(throws([&] { ld::check_slices_follow(mixed, ld::dense_slices(ck, mixed, 2), kMlpSpecs, table, kInter, kGroup); }, &msg) &&
             names(msg, {kDown.c_str(), "card 0", "[0, 9984)", "[0, 10752)"}),
         "guard: down cut by another table than gate | up is refused (" + msg + ")");
  expect(throws([&] { ld::check_slices_follow(mlp_plan(), ld::dense_slices(ck, mlp_plan(), 2), kMlpSpecs, table, kInter, kGroup); }, &msg) &&
             names(msg, {kGate.c_str(), "[0, 8704)", "[0, 10752)"}),
         "guard: the equal split's slices under an uneven table are refused (" + msg + ")");
  const u::CardSpans gap{.of = {{{0, 84 * kGroup}, {85 * kGroup, 51 * kGroup}}}, .cards = 2};
  expect(throws([&] { ld::check_slices_follow(plan, good, kMlpSpecs, gap, kInter, kGroup); }, &msg) && names(msg, {"[10880, 17408)", "tile"}),
         "guard: spans with a gap are refused (" + msg + ")");
}

void mlp_columns(const m::Checkpoint &ck) {
  std::string msg;
  q35::Config cfg;
  cfg.hidden = kHidden, cfg.inter = kInter;
  const u::CardSpans even = q35::mlp_even_columns(cfg, 2), table = groups(84, 52);
  expect(even == groups(kGroups / 2, kGroups / 2) && q35::mlp_even_columns(cfg, 1) == u::even_card_spans(kInter, kGroup, 1) &&
             q35::mlp_columns_of(cfg, {}, 2) == even && q35::mlp_columns_of(cfg, table, 2) == table,
         "mlp columns: the equal split is 68 groups a card; a load without a table takes it, a load with one keeps it");
  expect(q35::mlp_columns_text(table) == "10752:6656" && q35::mlp_columns_text(even) == "8704:8704", "mlp columns: the text names the cards' column counts");
  q35::Config odd = cfg;
  odd.inter = 135 * kGroup;
  expect(throws([&] { (void)q35::mlp_even_columns(odd, 2); }, &msg) && names(msg, {"17280", "2 card"}) && !throws([&] { (void)q35::mlp_even_columns(odd, 1); }),
         "mlp columns: an intermediate size that is not whole groups on every card has no equal split (" + msg + ")");
  expect(throws([&] { q35::check_mlp_columns(cfg, table, 1); }, &msg) && names(msg, {"10752:6656", "2 card(s)", "1"}),
         "mlp columns: a table for another card count is refused (" + msg + ")");
  const u::CardSpans off_group{.of = {{{0, 8720}, {8720, 8688}}}, .cards = 2}, short_end = groups(84, 51);
  expect(throws([&] { q35::check_mlp_columns(cfg, off_group, 2); }, &msg) && names(msg, {"8720:8688", "128"}) &&
             throws([&] { q35::check_mlp_columns(cfg, short_end, 2); }, &msg) && names(msg, {"10752:6528", "17408"}),
         "mlp columns: a table off the 128-column groups or short of the intermediate size is refused (" + msg + ")");
  std::vector<m::DenseSpec> plan = mlp_plan();
  m::DenseSpec norm;
  norm.name = "m.norm", norm.comp = m::Component::norm;
  plan.push_back(norm);
  q35::stamp_mlp_columns(plan, table);
  expect(plan[kGateSpec].spans == table && plan[kDownSpec].spans == table && plan[2].spans.cards == 0, "mlp columns: the table lands on the split MLP matrices only");
  plan.pop_back();
  expect(!throws([&] { q35::check_mlp_slices(ck, plan, cfg, table); }), "mlp columns: the load's guard passes a plan cut by the load's table");
  expect(throws([&] { q35::check_mlp_slices(ck, plan, cfg, even); }, &msg) && names(msg, {kGate.c_str(), "[0, 10752)", "[0, 8704)"}) &&
             throws([&] { q35::check_mlp_slices(ck, mlp_plan(), cfg, table); }, &msg) && names(msg, {kGate.c_str(), "[0, 8704)", "[0, 10752)"}),
         "mlp columns: the load's guard refuses a plan cut by another table than the Mlp reads (" + msg + ")");
}

}  // namespace

int main() {
  const char *tmp = std::getenv("TMPDIR");
  const fs::path dir = fs::path(tmp ? tmp : "/tmp") / ("xen-test-dense-layout-" + std::to_string(::getpid()));
  fs::remove_all(dir);
  fs::create_directories(dir);
  try {
    write_checkpoint(dir);
    const m::Checkpoint ck = m::Checkpoint::open(dir.string());
    equal_split(ck);
    uneven_tables(ck);
    refusals(ck);
    guard(ck);
    mlp_columns(ck);
  } catch (const std::exception &e) {
    expect(false, std::string("unexpected exception: ") + e.what());
  }
  fs::remove_all(dir);
  std::printf("dense-layout: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
