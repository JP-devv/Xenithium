# Qwen3.8 Flash-Next on five cards (TP5): state and plan

Branch `tp5`. This page says what the five-card setup is, what it measures against the four-card baseline, which
switches it added and how to turn each off, what it changes for other card counts, other cards and other models, what
was tried and lost, and what to do next. Numbers are from five Arc Pro B70 behind a PEX88096 switch (card 0 alone on an
uplink, cards 1+2 and 3+4 each sharing an x16 Gen4 uplink), the W4A16 checkpoint with the MTP drafter at depth 3,
`xenithium-bench` standard suite.

## The setup

`XEN_Q38_TP=5` (`--tp 5`; preset `models/presets/qwen38-flash-next.tp5.env`):

- Attention (GDN and QSA) runs on cards 0-3 exactly as on four cards. The model's head counts divide by four and not
  by five (16 K heads shared by 48 V heads, 24 Q heads on 2 KV heads), and a five-way split leaves the busiest card with
  14/16 of today's projection work, so it was not built.
- Experts, mixers, the router and the heads run in fifths on all five cards.
- Card 4 holds no KV and no attention state: KV is read only by attention, and KV on card 4 would cross the switch on
  every attention step. The KV pool is what cards 0-3 have left once a fifth of every expert moved off them: about
  3.0M tokens against 2.25M on four cards with the same settings. Card 4 keeps about 13 GiB free (see "Next actions").
- Refused at five cards: a block drafter (DFlash), W4A8 decode experts, the CPU expert path, steering, calibration, the
  KV split by heads. The launcher and `scripts/launch.sh --check` say so before a load (the rules
  `five-cards.kv-split-tokens`, `five-cards.no-block-drafter`, `decode-moe.w4a8-not-five-cards`, `steering.one-card`);
  the load itself names the one option it refuses. int8-v4 KV runs with the simd prompt attention
  (`XEN_QSA_PREFILL=simd`); with `xmx` the server says so and does not start.

Start it with `XEN_Q38_TP=5 XEN_MODEL_ENV=qwen38-flash-next scripts/start-server.sh`, or pick five cards in the
launcher (`scripts/launch.sh`). The preset names the checkpoint and its MTP drafter under `~/models/qwen38-w4a16`; for
a copy elsewhere set `XEN_MODEL` and `XEN_MTP` in your own settings file (`models/qwen38-flash-next.env`).

## Results

Tokens per second; KV in tokens. "Four cards, this build" is the same binary with `XEN_Q38_TP=4`: it separates what the
fifth card gives from what the engine work gives every card count.

| | Baseline (4 cards, `dev/rc`) | Four cards, this build | Five cards, run a | Five cards, run b | Five against the baseline |
|---|---|---|---|---|---|
| Single stream (decode mix) | 280 | 313 | 350 | 347 | +24 to +25% |
| Prefill 2K | 8,048 | 10,455 | 11,156 | 11,665 | +39 to +45% |
| Prefill 8K | 10,172 | 13,678 | 13,854 | 14,647 | +36 to +44% |
| Prefill 32K | 11,016 | 13,492 | 14,255 | 14,529 | +29 to +32% |
| Prefill 64K | 11,004 | 13,515 | 14,517 | 14,523 | +32% |
| Prefill 128K | 10,948 | 13,517 | 14,505 | 14,513 | +32 to +33% |
| 2 streams | 343 | 378 | 419 | 420 | +22% |
| 4 streams | 610 | 674 | 713 | 712 | +17% |
| 8 streams | 737 | 809 | 883 | 900 | +20 to +22% |
| 16 streams | 1,025 | 1,108 | 1,216 | 1,241 | +19 to +21% |
| Decode at a 32K context | 256 | 227 | 299 | 266 | +4 to +17% |
| Decode at a 109K context | 229 | 248 | 283 | 308 | +24 to +34% |
| First token, 8K prompt (ms) | 761 | 565 | 559 | 528 | -27 to -31% |
| KV pool (tokens) | 2,506,944 | 2,247,552 | 3,028,736 | 3,028,736 | +21% |
| Tokens per joule (best level) | 1.16 | 1.21 | 1.13 | 1.14 | -2 to -3% |

The five-card columns are two runs of one build. Two runs of one configuration differ by up to 3-4% on a level
(sampling changes the tokens a step accepts); the single-stream headline is a weighted mix of per-category medians of
14 samples and moves 3% between runs. Quality 100% and no failed request in every run. Bench runs: `tp5-v20a`,
`tp5-v20b` and `tp4-v20` of 2026-12-20; baseline `20261217-173000-qwen38-flash-next-standard`. The cards ran at their
275 W caps.

The four-card build's KV is below the baseline's because the baseline ran 4K prefill chunks and this profile 8K
(larger prompt scratch); the five-card profile pays the same and still ends 21% above.

Read with these in mind:

- **The single-stream mix moves between runs.** Two runs of the same engine code taken before the review's cleanup read
  361 and 353; a single-stream step measures 6.99 ms on both builds (verify) plus 0.97 ms (accept). Four runs: 347 to
  361, +24 to +29% over the baseline, mean +26%.
- **What the fifth card itself gives** (five cards over four on this build, means of the runs): single stream +12%,
  prefill +4 to +9%, 2-16 streams +6 to +11%, KV +35%. The rest of the gain over the baseline is engine work that
  every card count gets (next sections).
- **What it costs:** energy per token (five cards draw more than they return at the best level: -2 to -3% against the
  baseline, -6% against four cards on this build), and the options listed as refused above.

## What was built

Each line names its switch. All are settings in the catalog, so the launcher lists them (see "The switches").

Decode:

- 16-bit (IEEE half) operands for the sums between the cards, `XEN_DEC_WIRE16`: a 64-row step 27.1 -> 25.9 ms.
- A one-hop five-card sum for steps of up to 5 rows, `XEN_PENTA1_ROWS`: a 4-row step 7.61 -> 7.41 ms.
- The fifth card silent in attention sums (it adds zeros), `XEN_DEC_SILENT4`.
- L2 prefetch of the next weights from inside launches that mostly wait, `XEN_DEC_PF`: +3.7% single stream.
- The fifth card routes first, `XEN_C4_ROUTE`: while cards 0-3 attend, card 4 stages its MLP mixer and router weights
  in L2, computes the router and sends the logits; cards 0-3 skip their router GEMM on steps of up to 4 rows. A 4-row
  step 7.3 -> 7.1 ms (one stream 300 -> 307-310 tokens/s, two streams 409 -> 415-424), identical output.
- The sparse attention's key / value prep as a low-level kernel, `XEN_QSA_PREP_REG`: the plain-SYCL prep was a chain
  of work-group reductions and barriers per unit (11.9 us a launch at any row count, 13 launches in a one-stream
  step). `prep_reg` (int8 and int8-v4 KV; the other KV kinds keep the plain kernel) runs one thread per (row, unit), a
  unit being a q head, K or V of a kv head, an indexer query head, or the raw index key with the block's compressed
  key: 5.3 us a launch. The values are the plain kernel's except the order of the sum of squares and the reciprocal
  root, so stored KV bits can differ from the plain kernel's; decode steps and prompt calls both go through `prep_kv`,
  so a cache hit still equals a miss.
- The driver's post-sync skip for launches without an event, `XEN_L0_POSTSYNC_SKIP`: a 4-row step 7.42 -> 7.29 ms.
- 64 KiB driver command buffers, `XEN_L0_CMDBUF_KB`, so that every stream count's step graphs are recorded at warm-up,
  `XEN_WARM_STREAMS`: first-use recordings were ~5% of a 16-stream run. Graphs are finalized by a thread per card
  (`XEN_GRAPH_FINALIZE_PAR`).
- Expert kernels: k splits for the fifths, the down GEMM in tile pairs from 9 rows (`XEN_MOE_DOWN_PAIR5`).
- Sampling candidates are queued behind the verify and gathered straight into pinned host memory (every model).

Drafter (MTP):

- The norm of a pass's inputs as a low-level kernel, `XEN_MTP_NORM_REG`: 28 -> 4 us a pass, three passes a step.
- Pass 1's back half for the chain rows only, `XEN_MTP_BACK_ROWS`: the MLP mixer, experts, final mixer, head and pick
  of pass 1 ran for every verify row, and only each stream's chain row is read. One stream: the pass's graph takes the
  chain's row. Several streams: pass 1 is two graphs (front, attention mixer and attention for every row; the rest for
  one row per drafting segment) with one gather launch a card between them. Chains' wait at 16 streams 2.18 -> 1.79 ms.
- Chain records sent ahead (`XEN_CHAIN_AHEAD`), the front GEMM in 16-row launches (`XEN_MTP_FH_ROWS`), a draft
  vocabulary that splits five ways (`XEN_DRAFT_VOCAB=98432`, in the preset).

Prefill:

- The 16-bit prompt wire in IEEE half at five cards (`XEN_PF_WIRE16`), the expert sums on it too
  (`XEN_PF_MOE_BF16`): a 32K prompt 12.8K -> 14.3K tokens/s. Half keeps the fp32 wire's answers in the needle checks
  where bf16 lost one case of 18. A short call's expert sum (under 24 rows: the mailbox) rounds its operands the same
  way (`MoeRowsWire::w16`), so a row's bits do not depend on the size of the call that reads it; the `moe` GPU gate
  checks it at four and five cards.
- XMX prompt attention with the KV split by tokens and 8K chunks (`XEN_QSA_PREFILL=xmx`, in the preset).
- The drafter's prompt pass by owner (`XEN_PF_STATE_LIGHT`) and queued early (`XEN_PF_EARLY_DRAFT`), embeddings of a
  card's own rows only (`XEN_PF_EMBED_OWN`), a submit thread per card (`XEN_PF_THREADS`), calls by owner rows from 80
  rows at five cards (`XEN_PF_OWNER_MIN`).
- The prefix snapshot taken inside the call that spans the cut (`XEN_SNAP_INSIDE`): one ~45 ms call less.

Memory:

- Card 4 allocates no KV pages or attention states (it allocated ~14 GiB it never read).
- The five-card plan counts the zeros the attention sums read for the silent fifth card (84 MiB a card at 8K chunks)
  and the logits inboxes.
- Prompt scratch sized by a launch's rows (`XEN_PF_HC_FULL`, `XEN_PF_ROWS_WIRE_FULL` restore the old sizes).

Every model:

- A refused load ends cleanly. The server ends an uncaught load error without unwinding, and the GPU driver keeps a
  card's copy engine running for a few seconds after the last upload, so the kernel was left a running context to
  reset: a page fault and `Engine reset: engine_class=bcs` per card in its log, on the upstream build too. Such a load
  now ends as a normal exit once the cards' queues are idle (`Fabric::drain_all`), 0.3 s after its message. 1-4 resets
  a refused load before, none after, at five, four and two cards.
- A server leaves the view of GPU monitors where its own exit begins (`XEN_NO_DUMP`, see "Rules"): the guard against
  a kernel stall that froze this host once.
- The start log names the driver settings the server applied.

Off by default and the operator's call: `XEN_TWO_DEEP=1` drafts to the full depth at two streams (about +13% there).

## The switches

Every switch is a setting: `scripts/launch.sh` lists it with its description (`/` finds one by name, `H` shows the
hidden ones), `scripts/launch.sh --check --env FILE` checks a file, a settings file or the environment sets it, and
`docs/server-env.md` documents it. The launcher shows a switch as it runs: `on` for one that is on unless set to `0`,
`auto (...)` for one that follows the card count, `n/a` for a five-card switch below five cards.

"Same output" below means the same bits: the server checks' hashes are equal with the switch on and off (see
"Checks"). "Same picks" means every token is still the model's own pick, while a draft or a step's shape, and with it
a rounding, can differ. "Numerics" means the values change in their last bits.

| Switch | Default | Reads it | Off / previous path | Output |
|---|---|---|---|---|
| `XEN_DEC_WIRE16` | on | five cards | `0`: fp32 sums | numerics |
| `XEN_PENTA1_ROWS` | 5 | five cards | `0`: the three-hop tree | numerics (the sum's order) |
| `XEN_C4_ROUTE` | on | five cards | `0` | same output |
| `XEN_DEC_SILENT4` (hidden) | on | five cards | `0` | same output |
| `XEN_MOE_DOWN_PAIR5` (hidden) | 9 | five cards | `0` | same output |
| `XEN_DEC_PF` (hidden) | 6 on four and five cards, 0 below | qwen38 | `0` | same output |
| `XEN_DEC_PF_ITEMS`, `XEN_DEC_PF_HEAD_MB` (hidden) | 32, 3 | with `XEN_DEC_PF` | | same output |
| `XEN_WARM_STREAMS` | on with four and five cards | qwen38 with a drafter | `0` | same output |
| `XEN_GRAPH_FINALIZE_PAR` (hidden) | on | qwen38 | `0` | same output |
| `XEN_L0_POSTSYNC_SKIP` | on | every model | `0`: the driver's default | same output |
| `XEN_L0_CMDBUF_KB` | 64 | every model | `0`: the driver's 1 MiB | same output |
| `XEN_QSA_PREP_REG` | on | qwen38 runtime, int8 / int8-v4 KV | `0`: the plain kernel | numerics (the stored KV's last bits) |
| `XEN_MTP_BACK_ROWS` | on | qwen38 with MTP | `0`: every row | same picks |
| `XEN_MTP_NORM_REG` (hidden) | on | qwen38 with MTP | `0`: the plain kernel | same picks |
| `XEN_CHAIN_AHEAD` (hidden) | on | qwen38 with MTP | `0` | same output |
| `XEN_MTP_FH_ROWS` (hidden) | 16 | qwen38 with MTP | `1` | same output |
| `XEN_TWO_DEEP` | off | qwen38 with MTP | | same picks |
| `XEN_PF_WIRE16` | half on five cards, bf16 below | the 16-bit prompt wire | `bf16` | numerics |
| `XEN_PF_MOE_BF16` (hidden) | 16 bits with the 16-bit prompt wire on five cards | qwen38 | `0`: fp32 | numerics |
| `XEN_SNAP_INSIDE` | on | prompt calls by owner rows (four, five cards) | `0` | same output |
| `XEN_PF_OWNER_MIN` (hidden) | 80 on five cards, 128 on four | four, five cards | `128` | same answers |
| `XEN_PF_THREADS` (hidden) | on | four, five cards | `0` | same output |
| `XEN_PF_STATE_LIGHT`, `XEN_PF_EMBED_OWN`, `XEN_PF_EARLY_DRAFT` (hidden) | on | prompt calls by owner rows | `0` | same output |
| `XEN_PF_HC_FULL`, `XEN_PF_ROWS_WIRE_FULL` (hidden) | off | qwen38 | `1`: scratch for a whole chunk | same output |
| `XEN_NO_DUMP` | at the exit | every model | `0`: never hidden; `1`: hidden from the start | same output |

Diagnostics (hidden, off): `XEN_STEP_TRACE`, `XEN_STEP_HOST`, `XEN_STEP_DRAIN`, `XEN_DRAFT_TIME`, `XEN_GRAPH_LOG`,
`XEN_VRAM_TRACE`, `XEN_PF_WALL`, `XEN_PF_PHASES`, `XEN_PF_WIRE_STATS`, `XEN_MTP_PF_SUM`.

One build option: `-DXENITHIUM_POLL_FENCE_SYSTEM=ON` builds the kernels' cross-card wait loops with system-scope
fences, as before this branch; the default is a work-group-scope fence between two polls
(`src/kernels/comm/poll_fence.hpp`). It reaches every setup of more than one card, on every model.

## Other card counts, other cards, other models

The branch is checked not to take anything from a setup that is not five B70s. Each line below compares this build
with the upstream build it branched from (`dev/rc` at `ef4d8a6`) on the same host, the same settings and the same
requests (`scripts/server-checks.py`, the bench client's concurrency scenario).

| Setup | Checks on this build | This build, tokens/s | Upstream build | Difference |
|---|---|---|---|---|
| Flash-Next, four B70 (`.tp4.env`) | needles 18/18, cache 6/6, sampling 8/8, logprobs | 283 / 601 / 1,100 at 1 / 4 / 16 streams | 250 / 563 / 993 | +13 / +7 / +11% |
| Flash-Next, two B70 (`.tp2.env`) | the same | 159 / 246 / 330 at 1 / 4 / 16 | 142 / 233 / 307 | +12 / +6 / +8% |
| Flash-Next, one B70 (2 slots of 65K) | needles 18/18, sampling 8/8 | 61 / 66 at 1 / 2 | 61 / 66 | equal |
| Qwen4-35B-A3B, two B70 (`.tp2.env`, DFlash 2) | needles 18/18, cache 6/6, sampling 8/8, logprobs | 398 / 802 / 1,298 at 1 / 4 / 16 | 371 / 765 / 1,222 | +7 / +5 / +6% |
| Dense 27B (Swift-1.5, arch `qwen35`), two B70 | the same | 168 / 455 at 1 / 4 | 166 / 453 | equal |
| Flash-Next as four B60 | the same | 285 / 1,067 at 1 / 16 | 251 / 945 | +14 / +13% |
| Flash-Next as two B65 | the same | 159 / 250 at 1 / 4 | 142 / 225 | +12 / +11% |
| Qwen4-35B-A3B as two B50 | the same | 396 / 798 at 1 / 4 | 363 / 729 | +9 / +10% |
| Qwen4-35B-A3B as one B60 | cache 6/6, sampling 8/8 | 219 / 322 at 1 / 2 | 207 / 311 | +6 / +4% |
| Flash-Next as five B60 (`.tp5.env`) | needles 18/18, cache 6/6, sampling 8/8, logprobs | 313 / 1,158 at 1 / 16; KV 1.24M | (four cards at most) | |

One short run a cell: read differences under 3% as equal. "As" a smaller card is `XEN_EMU_CARD` on the B70s: that
card's Xe cores and memory, not its memory bandwidth. The log of every run was free of errors.

The two driver settings, on against off, on the models that are not Flash-Next: Qwen4-35B-A3B 398 / 802 / 1,298
against 394 / 790 / 1,275 and the dense 27B 168 / 455 against 170 / 453, with the same hash in each of 70 compared
cases on both. They stay on for every model.

Small hosts: the server pinned to a few logical CPUs of the same machine (`taskset`), the shipped presets, tokens/s
at 1 / 4 / 16 streams:

| Setup | This build | Upstream build | Difference | This build, all 24 CPUs |
|---|---|---|---|---|
| Two B70, 4 logical CPUs (two cores) | 104 / 191 / 265 | 82 / 163 / 223 | +27 / +17 / +19% | 159 / 246 / 330 |
| Four B70, 8 logical CPUs (four cores) | 282 / 608 / 1,090 | 251 / 564 / 998 | +12 / +8 / +9% | 283 / 601 / 1,100 |
| Five B70, 8 logical CPUs (four cores) | 310 / 664 / 1,201 | | | 311 / 663 / 1,197 |
| Two B70, 4 efficiency cores | 163 / 243 / - | | | 159 / 246 / 330 |

Four cores carry four or five cards at full speed. Two cores cost two cards a third of their speed, on the upstream
build more. The needle and sampling checks pass on each of these servers.

What this does not show. Every run here is on Arc Pro B70 cards behind one switch, with one kernel (7.0.14), one
compute runtime (26.35) and oneAPI 2026.2. A smaller card is emulated in its Xe cores and its memory, not in its
memory bandwidth, its link or its timing, and nobody has run this branch on a real B60, B65 or B50. What speaks for
them: the waits between the cards are bounded by the cards' clocks and not by iteration counts, the added host code
takes a card's cores and memory from the device and its plan, and the tuning constants that were measured on B70s
(the L2 prefetch amounts, the k splits of the fifths, the one-hop sum's row limit) are switches. To check a setup of
your own, start the server and run `scripts/server-checks.py --url ... all`, then `soak` (see "Checks").

What reaches those setups, and how to take it back:

- **Every model, every card count:** the two driver settings (`XEN_L0_POSTSYNC_SKIP=0`, `XEN_L0_CMDBUF_KB=0` restore
  the driver's defaults; a value of those driver keys already in the environment is kept), the sampling candidates'
  path (no switch; the `sampling` check compares it with whole rows), the exit guard (`XEN_NO_DUMP=0`: never; it
  costs a stop 0.2 s), a refused load's normal exit (no switch), and with more than one card the poll fence's scope
  (the build option above).
- **qwen38 on any card count:** `XEN_QSA_PREP_REG`, the MTP drafter's `XEN_MTP_NORM_REG`, `XEN_MTP_BACK_ROWS`,
  `XEN_CHAIN_AHEAD` and `XEN_MTP_FH_ROWS`, parallel graph finalizes, and the prompt scratch sized by a launch's rows
  (less scratch, so more KV or more hot experts: see the plan column).
- **qwen38 on four cards:** `XEN_WARM_STREAMS` (a longer start for graphs that are then never recorded mid-run),
  `XEN_DEC_PF` 6, a submit thread per card in prompt calls, the drafter's prompt pass by owner, the snapshot inside
  the call. Each has its switch.
- **Memory plans** (`--plan idle`, no load) are equal or better on every setup tried, also as smaller cards
  (`XEN_EMU_CARD`): Flash-Next on two cards keeps 17,493 experts in VRAM against 17,128 (the prompt scratch
  shrank from 3.62 to 3.20 GiB a card), on four cards the scratch goes from 3.48 to 2.80 GiB; Qwen4-35B-A3B on two
  cards gets a KV pool of 3,997,696 tokens against 3,971,200, as two B50 6,305 hot experts against 6,152. Five B65
  plan a KV pool of 3.26M tokens and five B60 hold every expert with 1.24M.

## Where a step's time goes now

Single stream, five cards, ms per step (verify 7.0, accept 0.97, host sample 0.05):

| Stage | ms | Notes |
|---|---|---|
| Mixers (96) | 1.5 | down 8.6 us, up 5.1 us each; weights replicated on every card |
| GDN (36 layers) | 2.0 | qkvz 0.72, core 0.56, out 0.34, sum 0.40; cards 0-3 only |
| QSA (12 layers) | 0.9 | projections 0.40, attention 0.22, o_proj + sum 0.23; cards 0-3 only |
| Experts (48 layers) | 2.6 | router 0.41, route 0.27, gate_up 0.94, down 0.52, combine + sum 0.47 |
| Head + pick, PLE | 0.4 | |
| Accept | 1.0 | three drafter passes, all card time |

Each card reads about 2.5 GB a step: 4.1 ms at 608 GB/s. The other half is latency: a cold kernel has a floor of
about 4 us and an exchange between the cards costs 2.2 us one way, 5.3 us all-to-all. A step is ~780 launches a card.

GPU timestamps at the stages of a decode drafter pass (five cards, card 0, microseconds a pass):

| | front | attn mixer | attention + sum | mlp mixer | MoE | final mixer | head | pick | total |
|---|---|---|---|---|---|---|---|---|---|
| 1 stream, pass 1 (4 rows), plain norm | 63 | 19 | 87 | 16 | 62 | 15 | 91 | 19 | 380 |
| 1 stream, chain pass (1 row), plain norm | 63 | 18 | 75 | 16 | 38 | 15 | 88 | 13 | 331 |
| 1 stream, pass 1, the low-level norm | 41 | 19 | 88 | 16 | 61 | 15 | 91 | 18 | 355 |
| 16 streams, pass 1 (64 rows), every row | 170 | 80 | 253 | 79 | 350 | 77 | 266 (with pick) | | 1,280 |

The draft head is at the read floor: its rows are int8, 50.5 MB a card (98,560 x 2,560 / 5) in 88-91 us, about 93% of
the cards' read rate. Other plain-SYCL kernels on the decode path: `route` 6.9 us x 40 (already a latency-tuned chain;
a rewrite is worth at most 0.9% at one stream), the pick's chunk scan (about 0.1%), the PLE gate and conv (once a
step, 0.18 ms: every card computes the whole [12,800][2,560] int8 key | value projection).

Sixteen streams: a 64-row verify is 25.7 ms (experts 14 of it, at ~500 GB/s of a 604 GB/s read floor; attention 8,
which the fifth card cannot touch) and the accept 2.0 ms. Prompt calls of new requests take 12-14% of wall time: a
call costs 37-50 ms whatever its rows from 15 to 270, and every stream waits while it runs.

### Why several streams stop near +20%

- **The verify reads at the cards' memory rate.** The experts are half of it: 202 distinct experts a layer, 0.49 MB
  each on every card, at about 83% of the 604 GB/s read rate. The GDN state, the mixers and the sums are traffic too.
  The fifth card took a fifth of the expert bytes off every card; attention (30% of the step) cannot use it.
- **A prompt call of about 100 rows is 34-36 ms and the cards need 30 of them** (experts 11.3 ms: a hundred rows
  touch nearly every expert of every layer; GDN 6.6, mixers 7.8, QSA 2.5). Lifting the host's share
  (`ForceDefaultHeapSize`) gains 2 ms and costs the VRAM the step graphs need. Only calls under 80 rows are
  host-bound (45 ms against 26-30 ms as recorded graphs): time to first token, under 1% of throughput.
- **Card 4 as the router for by-owner steps does not pay:** the router's input exists only after the mlp mixer's
  share, and shipping 64 rows of logits costs what the GEMM does.

What would move these levels changes the drafter (`XEN_TWO_DEEP`: +13% at two streams) or the numerics (8-bit
activations in the decode experts, which have no five-card kernels today), or adds a card.

## Next actions

Ordered by expected gain per frontier. Estimates are from the measurements above, not promises.

### The fifth card

1. **`XEN_C4_ROUTE` for steps of 5-8 rows** (two streams; `XEN_TWO_DEEP`). The logits exchange is by 4-row shape
   today. Expected: the same ~3% of a step at two streams. Small.
2. **Card 4 owns no prompt rows.** In a prompt call card 4 takes a fifth of the rows although it does no attention,
   which lengthens every attention exchange by about 10 ms a chunk. With no rows of its own it would only compute its
   expert and mixer fifths. Expected +4-6% prefill. It rewrites the owner exchange (real risk of hangs: test with
   thousands of short prompts).
3. **More KV through card 4's free 13 GiB.** Card 4 cannot hold KV itself (attention reads it), so the room is used
   by moving weights onto it. Two routes:
   - an uneven expert split (card 4 holds more than a fifth of every expert's columns). Quarters to fifths moved 5
     points of every expert off each attention card and gave +0.78M tokens, so about +5% KV per point; card 4's free
     room holds about 19 points more (4.75 off each attention card: up to about +0.7M tokens, a 3.7M pool). It is
     paid in expert time on card 4, which bounds the layer. At one stream card 4 has ~7 us of slack a layer once it
     routes first, so a few points are free there; with many streams they are not. It needs expert kernel shapes for
     the uneven slices (today 128 columns a card) and the plan's per-card weights;
   - the QSA KV split five ways by tokens: about +25% KV, but every card then projects all 24 Q heads (QSA
     projections double: about -5% single stream). A capacity setting, not a speed one.
4. **The router off cards 0-3** once card 4 routes for every row count: 130 MB a card back to the KV pool (+1%).

What does not work, so it is not on the list: giving card 4 attention heads (the shared K heads), splitting a mixer's
GEMM across cards (two exchanges a mixer cost more than the GEMM), shipping card 4's finished route instead of its
logits (the chain is the same length), hot-expert copies on card 4 for prefill (card 4 is as busy as the others in the
expert phase), a second replica of the model (60 GB of experts: no room), by-owner drafter passes (0.8% at 16
streams), an int4 draft head (flat at one and four streams, slower at 16).

### Single stream

1. **A faster route kernel** (5.7 us a layer: ten serial max passes, a softmax, the slot lists). A one-pass top-10
   would save about 0.1 ms a step (+1.2%), at every card and stream count.
2. **A two-stage head** (a coarse int4 pass, then a rescore of the candidates) for the lm head and the draft head:
   about 0.2 ms a step (+2.7%) for ~3% of the KV pool. The existing `int4-rescore` head is not it (twice slower here,
   32 rows at most).
3. **gate_up and down in one launch** per expert layer: one launch floor a layer, about 0.1-0.2 ms a step.
4. **DFlash 2 on five cards.** Refused today. Its 32 heads and 8 KV heads divide by four: run it on cards 0-3 with
   card 4 silent, as the target's attention does. Untuned at four cards on this build it reads 302 / 598 / 1,063
   tokens/s at 1 / 4 / 16 streams against MTP's 276 / 655 / 1,110, so it is a single-stream lever first. Several
   days: feature capture at five cards, 8-row verify steps, trees, its prompt pass, the memory plan.

### Several streams

1. **Expert kernels to the read floor at 32-64 rows.** They read 5.6 GB a card a step in 11.2 ms; the floor is 9.3.
   Candidates: 8-bit activations from 32 rows (a numerics change; the prompt path has the kernels, the decode path
   has none for five cards), wider tiles a launch. Up to +6% at 16 streams.
2. **Prompt calls that do not stop the streams.** A call is 37-50 ms during which nobody decodes: 12-14% of a
   16-stream run. The cards need about 30 ms of a 100-row call (above), so the host's share of it is worth about +3%
   and the rest needs the prompt's rows to share work with the decode steps. Parts:
   - calls under 80 rows are host-bound (44-51 ms against 26-30 ms as recorded graphs, and against 38 ms for calls of
     80-159 rows, which run by owner; the PLE tail rule sets the floor of 80). Lift the floor, or send short tails
     through recorded step graphs: time to first token first, under 1% of throughput;
   - prompt rows inside a verify step: a 64-row verify is 26 ms and a 100-row call 36 ms, and one step of both would
     read each expert once. It needs step graphs that take prompt rows (KV writes for every row, the drafter's prompt
     pass, the PLE). Unmeasured; the largest item left for 8-16 streams;
   - one call for the prompts of several requests that arrive together (the engine reads one sequence a call).
3. **The driver's launch lock.** Every kernel launch takes a process-wide rwlock in write mode inside the Level Zero
   driver, so five submit threads get ~1.9x, not 5x. A shared-lock fast path in the driver (loaded through
   `ZE_ENABLE_ALT_DRIVERS`) would cut the host share of every unrecorded call.

Attention is 30% of a 16-stream step and does not use card 4: perfect 5/4 scaling of everything else caps the fifth
card's own gain at about +16% there.

### Prefill

1. Card 4 without rows (above): +4-6%.
2. **The expert partials.** Every card writes and re-reads a full-width partial for every routed token whatever the
   card count, which is why the expert phase is only 6% faster on five cards with 20% less work a card. Summing in the
   down GEMM's launch (or keeping a row tile's partial in registers) is the largest single item: +5-8%.
3. **16K chunks at today's KV**: 16K chunks are +2-3% but cost a third of the KV pool in scratch (the drafter's
   every-row pass, `moe_y` / `moe_h`). Size those by a launch's rows as the mixer scratch now is.

### Time to first token

Median 40.7 ms at one stream on a cache hit: one prompt call plus the first step. The items under "prompt calls that
do not stop the streams" are the TTFT items too: a 16-row tail through a recorded step would be ~12 ms instead of ~50.

### KV

Items 3 and 4 under "The fifth card", and 16K-chunk scratch sizing (prefill item 3) returns its scratch to the pool at
8K chunks as well.

## Rules learned the hard way

- Another card's kernel may store only into `Fabric::alloc_mailbox` memory. A flag written from another card's kernel
  can land long after later flags: put the flag in the data (every word its own flag, an "empty" pattern) and let one
  observer poll from the start.
- Do not add code to `mail::quad_sum`: its 256-column instantiations are fragile (a never-taken branch corrupted
  6-23-row prompt calls). New sums go in new kernels.
- A vector kernel with a scalar `llvm.usub.sat.i32` fails in ocloc ("more than one module with an entry point"):
  compute such indices on the host.
- Greedy text changes from build to build (fast-math code generation). Compare hashes only within one build, with
  `XEN_ADAPTIVE_DEPTH=0`.
- Never set the driver keys `DisableIndirectAccess=1`, `ForceSystemMemoryPlacement=1024`,
  `DisablePipeControlPrecedingPostSyncCommand=1` or `EnablePassInlineData=0`: device loss or engine resets.
- Do not build the kernels library while a server runs.
- A process that ends with `_Exit` within a few seconds of its last upload leaves the kernel a copy engine to reset
  (`Engine reset: engine_class=bcs` after a page fault, per card): the driver's submission thread for that engine is
  still running, although every queue is idle. A normal `exit` lets the driver stop it. This is what a refused load
  did (the cold experts' host-memory check, for one) until the server ended it with `exit`; a server killed in the
  middle of a load still does it. The cards are fine afterwards.
- Kernel 7.0.14 / xe: a process that reads DRM fdinfo (nvtop, intel_gpu_top) while a server with large VRAM use exits
  can stall the whole host (an RCU stall in `xe_drm_client_fdinfo` -> `show_meminfo` -> `ttm_bo_release`; ssh stops
  answering and only a restart helps). It happened once here. A server now stops being dumpable
  (`prctl(PR_SET_DUMPABLE, 0)`) where its own exit begins, 0.2 s before it frees anything: from then on other
  processes of the same user cannot open its `/proc/PID/fdinfo`. Measured on five cards: listed until the SIGTERM,
  denied 10 ms after it and for the 7.5 s the teardown takes; a refused load the same. `XEN_NO_DUMP=1` hides the
  server from its start, which also covers one that is killed or crashes and costs the monitors' view, core files and
  the load bar of the launcher's console; `0` never hides it. The stall cannot be provoked on purpose, so what the
  guard does to it is reasoned and not measured; every test server here ran hidden from its start (several hundred
  starts and stops, no stall). The kernel bug itself is not fixed, and a monitor run as root still reads everything.
- The server's host memory grows under load to a plateau, and that is glibc: its per-thread arenas keep the
  high-water marks of the requests' transient buffers. Five cards go from 8.1 to 16.2 GiB in the first 35 minutes of
  16 clients and stay there (in five minutes: 68 new arena mappings holding 5.4 GiB, the main heap unchanged). Not
  the recorded graphs (their cap is reached in the first 30 s), not the prefix cache (the same curve with it off),
  and the upstream build does the same.
- A prompt call's sums must give a row the same bits whatever the call's size (the prefix cache and prompts read in
  parts depend on it). Whoever changes a sum's rounding changes it on the split sum and on the mailbox sum, and
  checks the whole-call path with `XEN_PF_PROFILE=1` (it is the only everyday way into the 128+ rows whole call).
- A switch that is on unless set to `0` carries the default `1` in the catalog (`.default_text`), and one that follows
  the card count is a choice with an `auto` entry for the empty value: the launcher draws an empty toggle as off.
- Did nothing, all measured: CPU governor, ASPM off, GPU minimum frequency, 22 more driver keys (thread arbitration,
  dispatch, fences, preemption, heaps), prompt-call graphs on the bench, eager first steps, a bf16 or shrunken
  attention partial exchange in prompt calls, kernel exchanges in place of copies for one-lane prompt calls, switch
  multicast (every card still receives the same bytes), more prompt lanes or a delayed L2 prefetch, the router and the
  mixers' down weights in the L2 prefetch.

## Checks

`scripts/server-checks.py` runs against a live server (any model, any card count; standard library only, the filler
text is the bench corpus):

```
scripts/server-checks.py --url http://127.0.0.1:8080/v1 all
scripts/server-checks.py --url ... --save a.json needles cache sampling paths logprobs    # one setup
scripts/server-checks.py --url ... --against a.json needles cache sampling paths logprobs # the same build, a switch off
```

| Check | What it sends | Fails when |
|---|---|---|
| `needles` | 18 prompts of 30K-120K characters with a code to find | a needle is missed |
| `needles-long` | 64 more, to 144K characters, two phrasings | a needle is missed |
| `cache` | prompts of six lengths, each asked twice and continued twice | a prefix-cache hit answers other bits than its miss |
| `share` | requests with one long common prefix sent together, one set beside a decode | a request gets no answer |
| `sampling` | seeded sampled requests, plain and with a zero `logit_bias` | the candidate tiles and the whole rows sample different text |
| `paths` | 16 greedy replies to prompts of 80-530 tokens | (hashes only) |
| `logprobs` | the first token's top-5 log-probabilities of those prompts, three passes | a pass does not repeat the first |
| `soak` (by name, not in `all`) | 16 clients for 10 minutes (`--soak-streams`, `--soak-seconds`): short and long prompts, greedy and sampled, second turns on a cached prefix, a fifth dropped by the client before or inside the reply, needles among them | a request ends in an error, a client hangs, a needle is missed under load and found when asked alone, no answer after the load |

`--save` writes every case's hash and `--against` compares with a saved run: two servers of one build with
`XEN_ADAPTIVE_DEPTH=0` that compute the same bits give the same hashes, which is how "same output" in the switch
table was checked.

What ran on this branch's head (oneAPI DPC++ 2026.2.0, compute runtime 26.35.39758, kernel 7.0.14, 2026-12-20):

- **Gates:** host 40/40 and GPU 23/23 (`ctest -L host`, `-L gpu`). Five-card cases: `wire` (the sums of fp32, bf16
  and half operands against the host's `((p0 + p1) + p4) + (p2 + p3)`, the silent fifth card, the rows sums, the owner
  sums and shares, the queues' drain), `moe` (a short call's expert sum rounds as a long call's), `qwen38-vram` (the
  plan's five-card rules), `settings` (the five-card refusals). The compiler's `-Wall -Wextra` is clean on every
  changed file.
- **Static analysis:** clang-tidy's bugprone, performance and analyzer checks over the 49 changed translation units
  give 108 findings on lines this branch added, none of them a defect: 95 are the signed-shift and pass-by-value
  notes that upstream's own lines carry 340 of, one is an analyzer false positive (a loop over a span that is empty
  when its pointer is null), and the host-side ones worth a line were tidied.
- **Settings:** `scripts/launch.sh --check` on the one-, two-, four- and five-card presets (225 settings, no problem
  each), `xenithium-settings docs --check` and `snapshot --check`.
- **Random settings:** 600 settings files drawn from the catalog over the presets at one, two, four and five cards (a
  third as smaller cards): 431 end as a memory plan and 169 as a refusal with its message, none as a crash or another
  exit code. Twelve of the accepted ones were loaded at two, four and five cards: each passes the needle and sampling
  checks. A refusal comes from the server; the launcher's own check sees about one in eight of them beforehand.
- **Load with clients that go away** (`soak`): five cards for 45 minutes (11,798 replies, 2,502 requests dropped or
  abandoned by the client) and for 20, with 24 clients on the 16 slots and with the prefix cache off; four cards
  (2,380 replies in 10 minutes) and two cards. No request error, no error in a server log, no kernel event; the
  needle, cache and sampling checks pass on each server afterwards. Every needle missed under load was missed alone
  too (the model declines some of those prompts). The same eight minutes on four cards: 1,771 replies against the
  upstream build's 1,602.
- **Exits:** a load refused for host memory at five, four and two cards and two refused options end with exit code 1
  or 2 and their message, with nothing in the kernel log. A stop, a refused load and the three values of
  `XEN_NO_DUMP` hide the server when the switch says.
- **The bench profile on five cards:** every check of `server-checks.py all` passes (needles 18/18 and 64/64, cache
  6/6, sampling 8/8, 0 of 32 logprobs differ). A second server repeats every hash. With the 17 same-output switches
  off the 70 hashed cases are equal; with the numerics switches off every check passes with the same needle answers.
  **On four cards:** every check passes, and the same-output switches off give equal hashes. The build with the
  exit guard repeats all 144 hashes of the build before it, at five cards and at four.
- **The shipped presets** at one, two, four and five cards, Qwen4-35B-A3B and the dense 27B, each beside the upstream
  build, and the emulated smaller cards (the table under "Other card counts, other cards, other models").
- **Five-card variants,** needles 18/18 on each: W4A16 prompt experts, graphs off, the fp32 prompt wire, 32 slots, no
  prefix cache, no drafter, 2K and 16K chunks, a fixed KV pool, 128-row steps, vision off, 20,000 hot experts, int8-v4
  KV with the simd prompt attention; `XEN_TWO_DEEP` with the sampling and paths checks. Refused with the option named:
  W4A8 decode experts, the KV split by heads, a DFlash drafter, the CPU expert path, int8-v4 KV with XMX.
- **Bench:** two five-card runs and a four-card run of the standard suite, quality 100%, no failed request.

The half conversion in the `wire` gate's host reference is written out (ties to even, subnormals): this host library's
`sycl::half(float)` is off by one step for about 3 values in 100,000, and the cards' kernels match IEEE.
