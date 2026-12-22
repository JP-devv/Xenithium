// Xenithium · the catalog's "Runtime" settings: the server process.
// One entry per setting: the field it fills, its bounds and its description (the help panel and the docs row of
// docs/server-env.md); the default is the field's initialiser.
#include "entries.hpp"

namespace xenithium::settings::entries {

namespace {

constexpr Choice kLogIntervalNames[] = {{"0", "off"}};
constexpr Choice kWarmStreamsChoices[] = {{"", "auto (on with four and five cards)"}, {"1", "on"}, {"0", "off"}};
constexpr Choice kNoDumpChoices[] = {{"", "at its exit (the default)"}, {"1", "from its start"}, {"0", "never"}};
constexpr Choice kDecPfNames[] = {{"", "auto (6 on four and five cards, 0 below)"}};

constexpr Setting kEntries[] = {
    {.key = "XEN_SAMPLE_THREADS", .flag = "--sample-threads", .label = "Sampler threads", .group = Group::runtime, .kind = Kind::integer,
     .bounds = {.lo = 1, .hi = 256}, .bind = bind<&serve::Options::sample_threads>(), .unit = "threads", .value_hint = "N",
     .brief = "CPU threads that pick the next tokens (temperature, penalties, JSON output rules) for the streams of a step.\n"
         "\n"
         "`1`  one stream at a time"},
    {.key = "XEN_WARMUP", .flag = "--warmup", .label = "Warm-up", .group = Group::runtime, .kind = Kind::toggle, .bind = bind<&serve::Options::warmup>(),
     .value_hint = "0|1", .moves_memory = true,
     .brief = "Runs a few scratch requests after loading, before accepting traffic, so the first real request is not slower.\n"
         "\n"
         "Gives: + time to first token of the first real request.\n"
         "Takes: - the server is ready a moment later. Leaves no trace in the stats.\n"
         "KV context (qwen35 / llama / flint): without it the auto pool keeps 1.5 GiB more per card free for the kernels' first use, so it holds "
         "fewer tokens."},
    {.key = "XEN_LOG_INTERVAL", .flag = "--log-interval", .label = "Status log interval", .group = Group::runtime, .kind = Kind::real,
     .bounds = {.lo = 0}, .names = kLogIntervalNames, .bind = bind<&serve::Options::log_interval_s>(), .unit = "s", .value_hint = "S",
     .brief = "Seconds between the server's status lines in the log while it is busy: step time, prefill speed, KV pool, prefix cache, host RAM.\n"
         "\n"
         "`0`  off\n"
         "\n"
         "Note: the host-RAM warning and the crash report are written either way."},
    {.key = "XEN_STUB", .flag = "--stub", .label = "Stub engine (no GPU)", .group = Group::runtime, .kind = Kind::toggle,
     .bind = bind<&serve::Options::stub>(), .presence_flag = true, .stub_reads = true,
     .brief = "A fake engine without GPU behind the real server, for testing clients and the API.\n"
         "\n"
         "Note: model settings do not apply."},
    {.key = "XEN_THREADS", .flag = "--threads", .label = "Load threads", .group = Group::runtime, .kind = Kind::integer, .bounds = {.lo = 1, .hi = 256},
     .bind = bind<&serve::Options::threads>(), .value_hint = "N",
     .brief = "The threads that read and convert the checkpoint while the model loads.\n"
         "\n"
         "Gives: + load speed, up to the drive's speed."},
    {.key = "", .flag = "--stub-step-ms", .label = "Stub step time", .group = Group::runtime, .kind = Kind::real, .bounds = {.lo = 0},
     .bind = bind<&serve::Options::stub_step_ms>(), .unit = "ms", .value_hint = "MS", .hidden = true,
     .brief = "The stub engine's time per decode step (with `XEN_STUB` 1): how long each scripted step takes."},
    {.key = "", .flag = "--stub-tokens-per-step", .label = "Stub tokens per step", .group = Group::runtime, .kind = Kind::integer, .bounds = {.lo = 1},
     .bind = bind<&serve::Options::stub_tokens_per_step>(), .value_hint = "N", .hidden = true,
     .brief = "The tokens the stub engine emits per decode step (with `XEN_STUB` 1)."},
    {.key = "XEN_L0_POSTSYNC_SKIP", .label = "Driver: no post-sync without an event", .group = Group::runtime, .kind = Kind::toggle, .bounds = {.empty_ok = true},
     .delivery = Delivery::environment,
     .default_text = "1",
     .brief = "Sets the GPU driver's `EnableWalkerPostSyncSkip` (with `NEOReadDebugKeys`) before any card is opened: a kernel launch that signals "
         "no event programs no post-sync write. Empty or `1`: on; `0`: the driver's default. A value of that driver key already in the "
         "environment is kept.\n"
         "\n"
         "Gives: + generation speed: a recorded step is several hundred such launches a card.\n"
         "Output: identical."},
    {.key = "XEN_NO_DUMP", .label = "Hide the server from GPU monitors", .group = Group::runtime, .kind = Kind::choice,
     .bounds = {.choices = kNoDumpChoices, .empty_ok = true}, .delivery = Delivery::environment,
     .brief = "When the server process stops being dumpable (`prctl(PR_SET_DUMPABLE, 0)`). From then on other processes of the same user cannot "
         "read its `/proc/PID/fdinfo`, `fd` and `io`, so GPU monitors run by that user (nvtop, intel_gpu_top) show nothing for it. A guard for "
         "hosts whose `xe` kernel driver stalls when a monitor reads a server's GPU memory statistics while the server exits and frees its VRAM "
         "(seen once, on kernel 7.0.14 with five cards: the host stopped answering until a restart). A monitor run as root still reads them.\n"
         "\n"
         "Empty  from the start of the server's own exit (a stop once it serves, a refused load), 0.2 s before it frees anything: the default\n"
         "`1`  from the start of the process: also covers a server that is killed or that crashes\n"
         "`0`  never\n"
         "\n"
         "Takes (1): - the server's per-process figures in this user's GPU monitors, core files, attaching a debugger or profiler as this user, "
         "the load bar of the launcher's console; with an admin token set, the console calls the server without it (it cannot see that the "
         "server holds the port).\n"
         "Output: identical."},
    {.key = "XEN_L0_CMDBUF_KB", .label = "Driver: command buffer size", .group = Group::runtime, .kind = Kind::integer, .bounds = {.lo = 0, .empty_ok = true},
     .unit = "KiB", .delivery = Delivery::environment,
     .default_text = "64",
     .brief = "Sets the GPU driver's command buffer size (`OverrideCmdListCmdBufferSizeInKb`, with `NEOReadDebugKeys`) before any card is opened. "
         "Empty: 64; `0`: the driver's default of 1 MiB. A value of that driver key already in the environment is kept.\n"
         "\n"
         "Gives (64): + VRAM: a recorded graph holds less than half of what it holds with 1 MiB buffers, at the same step time, so every "
         "stream count's step graphs fit at warm-up (XEN_WARM_STREAMS).\n"
         "Output: identical."},
    {.key = "XEN_WARM_STREAMS", .label = "Warm-up records every stream count", .group = Group::runtime, .kind = Kind::choice, .bounds = {.choices = kWarmStreamsChoices, .empty_ok = true},
     .delivery = Delivery::environment, .needs = {Capability::layer_pipeline},
     .brief = "qwen38 with a drafter: the warm-up also records the full-depth step graphs of every stream count. Empty: on with four and "
         "five cards, off below; `1`: on; `0`: off (those graphs record on first use).\n"
         "\n"
         "Gives: + the same generation speed from the first request at every stream count (no recordings in the first steps).\n"
         "Takes: - a longer start, - the VRAM those graphs hold (see XEN_L0_CMDBUF_KB).\n"
         "Output: identical."},
    {.key = "XEN_C4_ROUTE", .label = "Fifth card routes first (five cards)", .group = Group::runtime, .kind = Kind::toggle, .bounds = {.empty_ok = true},
     .delivery = Delivery::environment, .needs = {Capability::layer_pipeline},
     .default_text = "1",
     .brief = "qwen38 on five cards, steps of up to 5 rows (one stream's MTP or DFlash verify, or two streams at draft depth 1; from 6 rows a "
         "step runs by owner, where the router's input exists only after the mixer's share): the fifth card runs no attention, so while the "
         "four others attend it stages the layer's MLP mixer and router weights in its L2 cache, computes the expert router first and sends "
         "its logits to the four attention cards, which skip their own router GEMM. Empty or `1`: on; `0`: every card computes its own.\n"
         "\n"
         "Gives: + generation speed at one and two streams.\n"
         "Needs: five cards (XEN_Q38_TP 5), bf16 expert activations, no CPU expert path.\n"
         "Output: identical (the same logits bits every card would have computed)."},
    {.key = "XEN_PENTA1_ROWS", .label = "One-hop five-card sum up to rows", .group = Group::runtime, .kind = Kind::integer, .bounds = {.lo = 0, .hi = 8, .empty_ok = true},
     .unit = "rows", .delivery = Delivery::environment, .needs = {Capability::layer_pipeline}, .output = Output::numerics,
     .default_text = "8",
     .brief = "qwen38 on five cards with the 16-bit decode sums (XEN_DEC_WIRE16): steps of up to this many rows sum each layer's partials in one "
         "hop (every card sends its operand to every other) instead of the three-hop tree, and steps of 6 rows up to it run every row's mixers "
         "on every card instead of by owner. Empty: 8 (the most: one stream's DFlash verify); `0`: always the tree.\n"
         "\n"
         "Gives: + single-stream generation speed (DFlash 2: about 3%).\n"
         "Output: the sum's order is not the tree's (a numerics setting); the checks gave the same text on and off."},
    {.key = "XEN_DEC_PF", .label = "Decode L2 prefetch", .group = Group::runtime, .kind = Kind::integer, .bounds = {.lo = 0, .hi = 15, .empty_ok = true}, .names = kDecPfNames,
     .delivery = Delivery::environment, .needs = {Capability::layer_pipeline}, .hidden = true,
     .brief = "qwen38: which weights a decode step prefetches into the cards' L2 cache from inside launches that mostly wait (the sums between the "
         "cards, the expert combine). A sum of the bits below; empty: 6 on four and five cards, 0 below.\n"
         "\n"
         "`2`  the MLP mixer's up weights beside the attention sum\n"
         "`4`  the next layer's attention mixer's up weights beside the expert combine\n"
         "`8`  with 4: the head of the next layer's first projection (XEN_DEC_PF_HEAD_MB)\n"
         "`1`  the GDN out projection beside the GDN core\n"
         "\n"
         "Gives (6): + single-stream generation speed.\n"
         "Output: identical."},
    {.key = "XEN_DEC_PF_ITEMS", .label = "Decode L2 prefetch work-items", .group = Group::runtime, .kind = Kind::integer, .bounds = {.lo = 1, .empty_ok = true},
     .delivery = Delivery::environment, .needs = {Capability::layer_pipeline}, .hidden = true,
     .default_text = "32",
     .brief = "qwen38: the work-items one L2 prefetch uses (XEN_DEC_PF; default 32). Many more make the hosting sums slower.\n"
         "\n"
         "Output: identical."},
    {.key = "XEN_DEC_PF_HEAD_MB", .label = "Decode L2 prefetch: projection head", .group = Group::runtime, .kind = Kind::integer, .bounds = {.lo = 0, .empty_ok = true},
     .unit = "MiB", .delivery = Delivery::environment, .needs = {Capability::layer_pipeline}, .hidden = true,
     .default_text = "3",
     .brief = "qwen38: how much of the next layer's first projection XEN_DEC_PF's bit 8 prefetches (default 3).\n"
         "\n"
         "Output: identical."},
    {.key = "XEN_DEC_SILENT4", .label = "Fifth card silent in attention sums", .group = Group::runtime, .kind = Kind::toggle, .bounds = {.empty_ok = true},
     .delivery = Delivery::environment, .needs = {Capability::layer_pipeline}, .hidden = true,
     .default_text = "1",
     .brief = "qwen38 on five cards: the fifth card, which adds zeros to every attention sum, sends nothing on that wire. Empty or `1`: on; `0`: it"
         " sends its zeros.\n"
         "\n"
         "Gives: + single-stream generation speed.\n"
         "Output: identical."},
    {.key = "XEN_MOE_DOWN_PAIR5", .label = "Expert down GEMM in tile pairs from rows", .group = Group::runtime, .kind = Kind::integer, .bounds = {.lo = 0, .empty_ok = true},
     .unit = "rows", .delivery = Delivery::environment, .needs = {Capability::layer_pipeline}, .hidden = true,
     .default_text = "9",
     .brief = "qwen38 where a card holds 128 expert columns (Qwen3.8-Flash-Next on five cards, Qwen4-35B-A3B on four): from how many rows the "
         "experts' down GEMM runs them as tile pairs in 64-k halves. Empty: 9; `0`: "
         "never.\n"
         "\n"
         "Gives: + generation speed with 8 and 16 streams.\n"
         "Output: identical."},
    {.key = "XEN_GRAPH_FINALIZE_PAR", .label = "Step graphs finalized in parallel", .group = Group::runtime, .kind = Kind::toggle, .bounds = {.empty_ok = true},
     .delivery = Delivery::environment, .needs = {Capability::layer_pipeline}, .hidden = true,
     .default_text = "1",
     .brief = "qwen38: the cards' recorded graphs of one step are finalized by a thread per card. Empty or `1`: on; `0`: one after another.\n"
         "\n"
         "Gives: + shorter graph recordings (the warm-up and a step shape's first use).\n"
         "Output: identical."},
};

}  // namespace

std::span<const Setting> runtime() { return kEntries; }

}  // namespace xenithium::settings::entries
