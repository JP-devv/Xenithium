// xenithium-server: the OpenAI-compatible HTTP server over the serving engine.
// xenithium-server --model DIR [options] (options: tools/server/options.cpp, docs/server-env.md; --help)
// xenithium-server --stub --model DIR... GPU-less: a scripted engine behind the real server
// Arch-agnostic: the checkpoint's config.json picks the arch (model:open_arch), the arch picks its chat format
// (text:open_chat_format) and its serving backend (serve:open_backend: loads the model, owns it, warms it up). The
// model dir supplies the weights, tokenizer.json, the chat template and generation_config.json (sampling defaults and
// EOS ids).
#include <execinfo.h>
#include <sys/prctl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "options.hpp"
#include "xenithium/core/batch_engine.hpp"
#include "xenithium/core/stub_engine.hpp"
#include "xenithium/memory/plan.hpp"
#include "xenithium/model/arch.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/model/weights_id.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/serve/backend.hpp"
#include "xenithium/server/server.hpp"
#include "xenithium/text/chat.hpp"
#include "xenithium/text/tokenizer.hpp"
#include "xenithium/text/xgrammar_constraint.hpp"
#include "xenithium/util/cards.hpp"
#include "xenithium/util/env.hpp"
#include "xenithium/util/host_mem.hpp"
#include "xenithium/util/json.hpp"
#include "xenithium/util/tls.hpp"

namespace core = xenithium::core;
namespace memory = xenithium::memory;
namespace serve = xenithium::serve;
namespace settings = xenithium::settings;
namespace text = xenithium::text;
namespace json = xenithium::json;

extern char **environ;

namespace xenithium {
const char *build_rev();  // `git describe --always --dirty` at build time (cmake/BuildRev.cmake)
}  // namespace xenithium

namespace {

xenithium::server::Server *g_server = nullptr;

// The oneAPI compiler this server was built with ("2025.3.0" from __INTEL_LLVM_COMPILER = 20250300), else the
// compiler's own version string.
std::string oneapi_version() {
#ifdef __INTEL_LLVM_COMPILER
  char v[32];
  std::snprintf(v, sizeof v, "%d.%d.%d", __INTEL_LLVM_COMPILER / 10000, __INTEL_LLVM_COMPILER / 100 % 100, __INTEL_LLVM_COMPILER % 100);
  return v;
#else
  return std::string("not oneAPI: ") + __VERSION__;
#endif
}

// The XEN_ variables as the server was started with them, taken first thing in main: the server sets some of its own
// later (XEN_EMU_CARD), which are not part of how it was started.
std::vector<std::string> g_start_env;

void on_signal(int) {
  if (g_server) g_server->stop();
}

// A crash (segfault, abort, bus error, illegal instruction, FP trap) says so in the log with a backtrace before the
// process dies, instead of only an exit status in the launcher. Async-signal-safe calls only (write, backtrace*), then
// the default action re-raised (core dump / status 128 + N as before). SIGKILL cannot be caught: the host-RAM watchdog
// below warns before the kernel's OOM killer sends it.
void on_fatal(int sig) {
  char msg[160];
  const char *name = sig == SIGSEGV ? "SIGSEGV (segmentation fault)" : sig == SIGABRT ? "SIGABRT (abort)" : sig == SIGBUS ? "SIGBUS (bus error)"
                     : sig == SIGILL ? "SIGILL (illegal instruction)" : sig == SIGFPE ? "SIGFPE (arithmetic trap)" : "fatal signal";
  const int n = std::snprintf(msg, sizeof msg, "\nserver: crashed on %s (signal %d, exit status %d); backtrace:\n", name, sig, 128 + sig);
  if (n > 0) (void)!write(STDERR_FILENO, msg, static_cast<size_t>(n));
  void *frames[64];
  const int depth = backtrace(frames, 64);
  backtrace_symbols_fd(frames, depth, STDERR_FILENO);
  std::signal(sig, SIG_DFL);
  std::raise(sig);
}

void install_crash_handlers() {
  void *warm[1];
  (void)backtrace(warm, 1);  // loads libgcc now: the first backtrace may allocate, not allowed inside the handler
  for (int sig : {SIGSEGV, SIGABRT, SIGBUS, SIGILL, SIGFPE}) std::signal(sig, on_fatal);
}

// Host RAM watchdog: every 5 s; when MemAvailable falls under util:host_mem_low's floor it logs this process's RSS and
// what is left, so a server the kernel later OOM-kills (SIGKILL: exit 137 and no message of its own) leaves the reason in
// its log. It warns once, not repeatedly: a recovery is logged once and the next fall below the floor warns again.
class MemWatch {
 public:
  MemWatch() : th_([this] { run(); }) {}
  ~MemWatch() {
    {
      std::lock_guard<std::mutex> g(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    th_.join();
  }

 private:
  void run() {
    bool warned = false;
    std::unique_lock<std::mutex> lk(mu_);
    while (!cv_.wait_for(lk, std::chrono::seconds(5), [this] { return stop_; })) {
      const xenithium::util::HostMem m = xenithium::util::host_mem();
      if (!m.ok) continue;
      const double gib = 1073741824.0, rss = static_cast<double>(xenithium::util::self_rss()) / gib;
      const double avail = static_cast<double>(m.available) / gib, total = static_cast<double>(m.total) / gib;
      if (xenithium::util::host_mem_low(m)) {
        if (!warned) {
          std::fprintf(stderr,
                       "server: WARNING host RAM low: this server holds %.1f GiB (RSS), %.1f of %.1f GiB left on the host; at 0 the kernel's OOM "
                       "killer ends the server (exit status 137, nothing more in this log)\n",
                       rss, avail, total);
          warned = true;
        }
      } else if (warned) {
        std::fprintf(stderr, "server: host RAM back to %.1f of %.1f GiB free (this server holds %.1f GiB)\n", avail, total, rss);
        warned = false;
      }
    }
  }
  std::mutex mu_;
  std::condition_variable cv_;
  bool stop_ = false;
  std::thread th_;
};

// EOS ids from generation_config.json (an int or a list), else the tokenizer's <|im_end|> / <|endoftext|>.
std::vector<int32_t> eos_ids(const std::string &dir, const text::Tokenizer &tok) {
  std::vector<int32_t> out;
  std::ifstream f(dir + "/generation_config.json");
  if (f) {
    std::stringstream ss;
    ss << f.rdbuf();
    json::Value g;
    if (json::parse(ss.str(), g) && g.is_object())
      if (const json::Value *e = g.get("eos_token_id")) {
        if (e->is_int()) out.push_back(static_cast<int32_t>(e->num));
        else if (e->is_array())
          for (const auto &x : e->arr)
            if (x.is_int()) out.push_back(static_cast<int32_t>(x.num));
      }
  }
  if (out.empty())
    for (const char *t : {"<|im_end|>", "<|endoftext|>", "</s>"})
      if (int32_t id = tok.token_id(t); id >= 0) out.push_back(id);
  return out;
}

core::BatchConfig batch_config(const serve::Options &o, const core::ModelInfo &info, const std::vector<int32_t> &eos, const core::AdmissionConfig &adm,
                               double arch_part_ms) {
  core::BatchConfig bc;
  bc.model = info;
  bc.eos_ids = eos;
  bc.admission = adm;
  bc.log_interval_s = o.log_interval_s;
  bc.prefill_stall_ms = o.prefill_stall_ms;
  bc.prefill_part_ms = o.prefill_part_ms >= 0 ? o.prefill_part_ms : arch_part_ms;
  bc.prefill_merge = o.prefill_merge;  // (a model whose calls take one sequence runs as with 1)
  bc.sample_threads = std::max(1, o.sample_threads);
  bc.prefix_cache = o.prefix_cache != 0;  // (a model without snapshots runs without it)
  bc.prefix_mark_min = o.prefix_mark_min;
  bc.prefix_live = o.prefix_live != 0;
  bc.prefix_mark_last = o.pc_mark_last != 0;  // the snapshot store's policy (on by default; 0 / 0 = the plain LRU store)
  bc.prefix_slot_reserve = o.pc_slot_reserve != 0;
  bc.prefix_mark_head = o.pc_mark_head != 0;  // the shared head's snapshot (system message + tools)
  bc.prefix_fork_unshared = xenithium::util::env_flag("XEN_PC_FORK_UNSHARED");  // a switch the server reads (unset = off)
  bc.lend_park_s = o.kv_lend_park_s;  // KV lending vs the prefix cache (qwen38; other archs report no lent pages)
  bc.lend_pressure = o.kv_lend_pressure;
  bc.lend_grace_s = o.kv_lend_grace_s;
  bc.adaptive_depth = o.adaptive_depth != 0;
  bc.unequal_segments = o.unequal_segments != 0;
  bc.lookup = o.lookup;
  bc.lookup_deep = o.lookup_deep != 0;
  bc.jump_forward = o.jump_forward != 0;
  bc.grammar_draft_pick = o.grammar_draft_pick != 0;
  bc.conf_rows = o.conf_rows != 0;
  return bc;
}

// --thinking as the server's default for chat requests that choose none: auto = the chat format's own (nullopt), else
// on / off (the catalog's choices, checked at parse).
std::optional<bool> thinking_default(const std::string &setting) {
  if (setting == "auto") return std::nullopt;
  return setting == "on";
}

// What the console's endpoints report and check: the model's identity (its files' weights id: none behind --stub, whose
// engine serves no weights), how the server was configured, and who may call the admin endpoints.
void console_report(xenithium::server::Config &cfg, const serve::Options &o, const xenithium::server_cli::Provenance &provenance, std::string_view arch_id) {
  cfg.arch = arch_id;
  if (!o.stub) {
    std::string err;
    cfg.weights_id = xenithium::model::weights_id(o.model_dir, err);
    if (!cfg.weights_id) std::fprintf(stderr, "server: warning: no weights id (%s); GET /v1/models reports null\n", err.c_str());
  }
  cfg.settings = xenithium::server_cli::setting_reports(o, provenance);
  cfg.settings_file = provenance.settings_file;
  cfg.preset = o.preset_name;
  cfg.inexact_settings = xenithium::server_cli::inexact_settings(o);
  cfg.admin_token = o.admin_token;
  cfg.loopback_admin = o.loopback_admin;
  cfg.api_keys_file = o.api_keys_file;
}

// The memory plan of this start as --plan computes it (the cards' free VRAM read before the load takes it): nullopt
// for a runtime without a plan or options its plan refuses (the load then says why), or a checkpoint it cannot read.
std::optional<memory::Plan> start_plan(const serve::Options &o, const xenithium::model::ModelConfig &cfg, std::string_view arch_id) {
  try {
    return serve::plan_backend(o, cfg, arch_id, memory::CardFigures::measured);
  } catch (const serve::OptionError &) {  // options the load refuses too (it says why next)
    return std::nullopt;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "server: warning: no memory plan for GET /xenithium/v1/config and no decode floor (%s)\n", e.what());
    return std::nullopt;
  }
}

// What the console's endpoints report of the start's plan: the plan by card, and the decode floor (the lightest step's
// reads over the card table's read bandwidth for the card the plan budgets for).
void plan_report(xenithium::server::Config &cfg, const memory::Plan &plan) {
  namespace srv = xenithium::server;
  cfg.plan = memory::by_card_json(plan);
  if (plan.demand.decode_step_bytes)
    cfg.decode_floor = srv::decode_floor_of(*plan.demand.decode_step_bytes, xenithium::util::plan_card().floor_gbs, srv::BandwidthSource::spec);
}

}  // namespace

// The terminate handler's view of the start (main): the main thread, and whether the model is open (until then an
// uncaught error is a refused load).
static std::thread::id g_main_thread;
static std::atomic<bool> g_load_done{false};

// XEN_NO_DUMP empty (the default): the process stops being dumpable where its own exit begins, before it frees its
// VRAM. GPU monitors of the same user (nvtop, intel_gpu_top) can then no longer open its /proc/PID/fdinfo, and the
// pause lets a read that was already in the kernel finish (one fdinfo file: milliseconds). The guard against an xe
// kernel driver stall: a monitor that reads a server's DRM fdinfo (its GPU memory statistics) while the server exits
// and frees tens of GiB of VRAM stalled a host here once until a restart (RCU stall in xe_drm_client_fdinfo ->
// show_meminfo -> ttm_bo_release, kernel 7.0.14). Not for a server that is killed or crashes: XEN_NO_DUMP=1 is.
// Async-signal-safe calls only (prctl, nanosleep).
static std::atomic<bool> g_hide_at_exit{false};
static void hide_for_exit() {
  if (!g_hide_at_exit.load()) return;
  prctl(PR_SET_DUMPABLE, 0);
  const timespec pause{0, 200'000'000};
  nanosleep(&pause, nullptr);
}

int server_main(int argc, char **argv) {
  serve::Options o;
  std::vector<std::string> command_line;
  xenithium::server_cli::Provenance provenance;
  if (const int rc = xenithium::server_cli::parse(argc, argv, o, command_line, provenance); rc >= 0) return rc;
  if (const int rc = xenithium::server_cli::check_settings(o, command_line); rc >= 0) return rc;
  // --emu-card reaches the device layer and the kernels (one in a shared library) through the environment, before any
  // device is opened or plan computed (rt/card.hpp); the flag wins over an inherited XEN_EMU_CARD
  setenv("XEN_EMU_CARD", o.emu_card.c_str(), 1);
  setenv("XEN_LAUNCH_PROFILE", o.launch_profile.c_str(), 1);  // the same way (rt/launch_profile.hpp)
  // The driver's command buffer size (compute-runtime's OverrideCmdListCmdBufferSizeInKb, read with NEOReadDebugKeys):
  // a recorded graph is a command list per card, and the default first buffer (1 MiB) made every step or drafter graph
  // hold ~1.2 MiB of VRAM whatever it carried. With 64 KiB buffers (a drafter pass fits one, a step graph chains them)
  // the same graphs take about 40 % of that, measured with no change in step time: more graphs stay recorded in the
  // room the KV pool leaves. Set before any device is opened. XEN_L0_CMDBUF_KB=0: the driver's default.
  std::string driver_keys;  // the driver settings this start applied, for its log
  if (const int kb = xenithium::util::env_int_or("XEN_L0_CMDBUF_KB", 64); kb > 0 && !xenithium::util::env_set("OverrideCmdListCmdBufferSizeInKb")) {
    setenv("NEOReadDebugKeys", "1", 0);
    setenv("OverrideCmdListCmdBufferSizeInKb", std::to_string(kb).c_str(), 1);
    driver_keys += "OverrideCmdListCmdBufferSizeInKb=" + std::to_string(kb) + " (XEN_L0_CMDBUF_KB)";
  }
  // The driver's post-sync write per kernel launch (compute-runtime's EnableWalkerPostSyncSkip): with it a launch that
  // signals no event programs none. A recorded step is ~780 such launches a card: on qwen38 with five cards a 4-row
  // verify went 7.42 -> 7.29 ms and a 64-row one 25.9 -> 25.8, with the same bits. Set before any device is opened.
  // XEN_L0_POSTSYNC_SKIP=0: the driver's default.
  if (xenithium::util::env_int_or("XEN_L0_POSTSYNC_SKIP", 1) > 0 && !xenithium::util::env_set("EnableWalkerPostSyncSkip")) {
    setenv("NEOReadDebugKeys", "1", 0);
    setenv("EnableWalkerPostSyncSkip", "1", 1);
    driver_keys += std::string(driver_keys.empty() ? "" : ", ") + "EnableWalkerPostSyncSkip=1 (XEN_L0_POSTSYNC_SKIP)";
  }
  // XEN_NO_DUMP: when the process stops being dumpable, which hides its /proc/PID/fdinfo, fd and io from other
  // processes of the same user (hide_for_exit above has the reason). Empty: where its own exit begins; 1: from here on,
  // which also covers a server that is killed or crashes; 0: never.
  const std::string no_dump_text(xenithium::util::env_text("XEN_NO_DUMP").value_or(""));
  if (!no_dump_text.empty() && no_dump_text != "1" && no_dump_text != "0") {
    std::fprintf(stderr, "server: XEN_NO_DUMP %s: empty (not dumpable from the start of the exit), 1 (from the start) or 0 (never)\n", no_dump_text.c_str());
    return 2;
  }
  const bool no_dump = no_dump_text == "1";
  g_hide_at_exit.store(no_dump_text.empty());
  if (no_dump && prctl(PR_SET_DUMPABLE, 0) != 0) {
    std::fprintf(stderr, "server: XEN_NO_DUMP: prctl(PR_SET_DUMPABLE, 0) failed (%s)\n", std::strerror(errno));
    return 1;
  }
  core::AdmissionConfig adm;
  core::parse_queue_policy(o.queue_policy, adm.policy);  // one of the catalog's choices (checked at parse)
  adm.aging_s = o.queue_aging_s;
  adm.timeout_s = o.queue_timeout_s;
  if (o.plan != serve::Options::Plan::off) {  // the load's memory plan only: no tokenizer, no model load
    try {
      const auto pcfg = xenithium::model::ModelConfig::load(o.model_dir);
      const auto figures = o.plan == serve::Options::Plan::idle ? memory::CardFigures::idle : memory::CardFigures::measured;
      const memory::Plan plan = serve::plan_backend(o, pcfg, xenithium::model::open_arch(pcfg)->id(), figures);
      std::printf("%s\n", memory::to_json(plan).c_str());
      if (const settings::Finding *f = plan.first_error()) {
        std::fprintf(stderr, "%s\n", memory::refusal_text(*f).c_str());
        return 2;
      }
      return 0;
    } catch (const serve::OptionError &e) {
      std::fprintf(stderr, "%s\n", e.what());
      return 2;
    }
  }

  if (!driver_keys.empty()) std::fprintf(stderr, "server: GPU driver settings applied: %s; 0 turns one off\n", driver_keys.c_str());
  if (no_dump) std::fprintf(stderr, "server: not dumpable (XEN_NO_DUMP 1): this user's GPU monitors do not see the process, and it writes no core file\n");
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(o.model_dir, err)) {
    std::fprintf(stderr, "tokenizer: %s\n", err.c_str());
    return 1;
  }
  const auto mcfg = xenithium::model::ModelConfig::load(o.model_dir);
  const auto arch = xenithium::model::open_arch(mcfg);
  std::string chat_note;
  const auto chat = text::open_chat_format(arch->chat_format(), o.model_dir, o.chat_template, &chat_note);
  if (!chat && o.chat_template != "auto" && o.chat_template != "builtin") {
    std::fprintf(stderr, "--chat-template %s: %s\n", o.chat_template.c_str(), chat_note.c_str());
    return 1;
  }
  std::fprintf(stderr, "server: chat: %s\n", chat_note.c_str());
  core::ModelInfo info;
  info.name = o.served_name;
  if (!core::load_generation_defaults(o.model_dir, info.default_sampling, err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 1;
  }
  {  // The launch's sampling defaults over generation_config.json (each value in its catalog range, checked at parse)
    auto &sp = info.default_sampling;
    auto take = [](const std::string &v, float &out) {
      if (!v.empty()) out = static_cast<float>(std::strtod(v.c_str(), nullptr));
    };
    take(o.temperature, sp.temperature);
    take(o.top_p, sp.top_p);
    take(o.min_p, sp.min_p);
    take(o.presence_penalty, sp.presence_penalty);
    take(o.repetition_penalty, sp.repetition_penalty);
    if (!o.top_k.empty()) {  // -1 or 0 = off
      const long k = std::strtol(o.top_k.c_str(), nullptr, 10);
      sp.top_k = k <= 0 ? 0 : static_cast<int32_t>(std::min<long>(k, 1L << 30));
    }
    std::fprintf(stderr, "server: sampling defaults (a request's own values win): temperature %g, top_p %g, top_k %d, min_p %g, presence_penalty %g, repetition_penalty %g%s\n",
                 sp.temperature, sp.top_p, sp.top_k, sp.min_p, sp.presence_penalty, sp.repetition_penalty,
                 o.temperature.empty() && o.top_p.empty() && o.top_k.empty() && o.min_p.empty() && o.presence_penalty.empty() && o.repetition_penalty.empty()
                     ? " (generation_config.json)"
                     : " (launch settings over generation_config.json)");
  }
  const auto eos = eos_ids(o.model_dir, tok);

  std::unique_ptr<serve::Backend> backend;  // owns the model the engine steps (declared first: destroyed last)
  std::unique_ptr<core::Engine> engine;
  std::optional<memory::Plan> plan;  // what --plan prints for this start (none behind --stub: no weights to place)
  int64_t vocab = 0;
  if (o.stub) {
    core::StubConfig sc;
    info.max_model_len = static_cast<int32_t>(o.context);
    sc.model = info;
    sc.script = tok.encode("The quick brown fox jumps over the lazy dog. ");
    sc.eos_ids = eos;
    sc.step_ms = o.stub_step_ms;
    sc.tokens_per_step = o.stub_tokens_per_step;
    sc.slots = o.slots;
    sc.admission = adm;
    engine = std::make_unique<core::StubEngine>(sc);
  } else {
    plan = start_plan(o, mcfg, arch->id());  // before the load: the cards' free VRAM as a start finds it
    try {
      backend = serve::open_backend(o, mcfg, arch->id());
    } catch (const serve::OptionError &e) {
      std::fprintf(stderr, "%s\n", e.what());
      return 2;
    }
    vocab = backend->vocab();
    core::BatchConfig bc = batch_config(o, info, eos, adm, backend->prefill_part_ms());
    if (xenithium::server::MediaHook *mh = backend->media()) {  // Image ids -> the image token
      bc.media_token = mh->image_token();
      bc.media_token_of = [mh](int32_t id) { return mh->pad_token(id); };
    }
    auto be = std::make_unique<core::BatchEngine>(backend->step_model(), bc);
    backend->start(*be, tok, o.warmup);
    engine = std::move(be);
  }
  g_load_done.store(true);

  xenithium::server::Config scfg;
  scfg.host = o.host;
  scfg.port = o.port;
  scfg.idle_timeout_s = o.idle_timeout_s;
  scfg.sse_keepalive_ms = o.sse_keepalive_ms;
  scfg.cors_origin = o.cors_origin;
  scfg.max_queue = o.max_queue;
  scfg.thinking = thinking_default(o.thinking);
  if (scfg.thinking)
    std::fprintf(stderr, "server: thinking %s for chat requests without enable_thinking / reasoning_effort (--thinking)\n",
                 *scfg.thinking ? "on" : "off");
  scfg.constraint_in_prompt = o.constraint_in_prompt != 0;
  scfg.tool_grammar = o.tool_grammar == "off" ? 0 : o.tool_grammar == "strict" ? 2 : 1;
  scfg.eos_ids = eos;
  if (text::xgrammar_available()) {
    std::error_code ec;
    const auto self = std::filesystem::read_symlink("/proc/self/exe", ec);
    scfg.grammar_check = {(self.parent_path() / "xenithium-grammar-check").string(), "--model", o.model_dir};
  }
  scfg.vocab = vocab;  // token masks cover the logits row (structured output); 0 with the stub
  scfg.media = backend ? backend->media() : nullptr;  // Image input (--vision 1)
  if (backend) {  // What the model runs on (GET /v1/models): its cards, their count the TP width
    scfg.devices = backend->devices();
    scfg.tensor_parallel = static_cast<int>(scfg.devices.size());
  }
  scfg.build = xenithium::build_rev();  // what it runs
  scfg.oneapi = oneapi_version();
  scfg.machine = xenithium::util::this_machine();
  if (backend) scfg.drafter = backend->drafter();
  if (o.report_launch) fill_launch(scfg, std::vector<std::string>(argv + 1, argv + argc), g_start_env);  // and how it was started (opt-in: it shows local paths)
  console_report(scfg, o, provenance, arch->id());
  if (plan) plan_report(scfg, *plan);
  scfg.fetch.enabled = o.media_urls != 0;  // Http(s) media URLs
  scfg.fetch.allowed_domains = xenithium::util::split_domains(o.media_domains);
  scfg.fetch.timeout_s = o.media_timeout_s;
  if (scfg.media) {
    std::string why;
    const bool https = xenithium::util::tls::available(&why);
    if (!scfg.fetch.enabled) std::fprintf(stderr, "server: media URLs: data: only (--media-urls 0)\n");
    else
      std::fprintf(stderr, "server: media URLs: data:, http://%s (timeout %.0f s per request, %s)\n", https ? ", https://" : "", scfg.fetch.timeout_s,
                   o.media_domains.empty() ? "any public host" : ("hosts " + o.media_domains).c_str());
    if (scfg.fetch.enabled && !https) std::fprintf(stderr, "server: %s\n", why.c_str());
  }
  xenithium::server::Server server(scfg, *engine, tok, chat.get());
  if (!server.listen(err)) {
    std::fprintf(stderr, "server: %s\n", err.c_str());
    return 1;
  }
  g_server = &server;
  MemWatch mem_watch;
  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);
  std::signal(SIGPIPE, SIG_IGN);
  engine->start(server.sink());
  std::fprintf(stderr, "server: %s on http://%s:%d (model %s, max_model_len %d)%s\n", o.stub ? "stub engine" : "serving", o.host.c_str(), server.port(),
               o.served_name.c_str(), engine->model().max_model_len, chat ? "" : "; no chat format for this arch");
  server.run();
  hide_for_exit();  // before anything is freed
  g_server = nullptr;  // qwen38-27b: a second SIGINT during shutdown hit the destroyed server (segfault after "stopped")
  engine->stop();
  std::fprintf(stderr, "server: stopped\n");
  return 0;
}

// An exception that escapes (a bad option found while the model loads, e.g. a --prefill-a8-keep item or --lm-head int4
// on a directory without lm_head.qweight) ends the server with its message and exit 1, without an abort's core dump. No
// unwinding: catching it in main hung in the destructors of the half-built devices and threads.
int main(int argc, char **argv) {
  g_main_thread = std::this_thread::get_id();
  for (char **e = environ; e && *e; ++e)  // the settings bridge's guard is no setting of the launch
    if (const std::string_view kv = *e; kv.starts_with("XEN_") && !kv.starts_with(std::string(xenithium::server_cli::kSettingsApplied) + "="))
      g_start_env.emplace_back(*e);
  install_crash_handlers();
  std::set_terminate([] {
    if (const std::exception_ptr e = std::current_exception()) {
      try {
        std::rethrow_exception(e);
      } catch (const std::exception &x) {
        std::fprintf(stderr, "server: %s\n", x.what());
      } catch (...) {
        std::fprintf(stderr, "server: unknown exception\n");
      }
    }
    hide_for_exit();  // before the process and its VRAM go
    // A refused load (an uncaught error on the main thread before the model is open) ends as a normal exit, still
    // without unwinding: the GPU driver stops its submission threads in its own teardown. The driver keeps a card's
    // copy engine running for a few seconds after the last upload, and ending the process with _Exit inside that
    // window leaves the kernel a running context to reset (xe logs a page fault and "Engine reset: engine_class=bcs"
    // per card; measured: 1-4 a refused load with _Exit, none with exit, none with _Exit after 8 idle seconds).
    // Only when the cards answer and are idle, and with a limit, so that a refusal always ends.
    if (!g_load_done.load() && std::this_thread::get_id() == g_main_thread && xenithium::Fabric::drain_all(std::chrono::seconds(5))) {
      std::thread([] {
        std::this_thread::sleep_for(std::chrono::seconds(10));
        std::_Exit(1);
      }).detach();
      std::exit(1);
    }
    std::_Exit(1);
  });
  return server_main(argc, argv);
}
