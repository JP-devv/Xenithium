# Qwen3.8 Flash-Next on five cards (TP5): state and plan

Branch `tp5`. This page says what the five-card setup is, what it measures against the four-card baseline, which
switches it added, what was tried and lost, and what to do next. Numbers are from five Arc Pro B70 behind a PEX88096
switch (card 0 alone on an uplink, cards 1+2 and 3+4 each sharing an x16 Gen4 uplink), the W4A16 checkpoint with the
MTP drafter at depth 3, `xenithium-bench` standard suite.

## The setup

`XEN_Q38_TP=5` (`--tp 5`; preset `models/presets/qwen38-flash-next.tp5.env`):

- Attention (GDN and QSA) runs on cards 0-3 exactly as on four cards. The model's head counts divide by four and not
  by five (16 K heads shared by 48 V heads, 24 Q heads on 2 KV heads), and a five-way split leaves the busiest card with
  14/16 of today's projection work, so it was not built.
- Experts, mixers, the router and the heads run in fifths on all five cards.
- Card 4 holds no KV and no attention state: KV is read only by attention, and KV on card 4 would cross the switch on
  every attention step. The KV pool is what cards 0-3 have left once a fifth of every expert moved off them: about
  3.0M tokens against 2.25M on four cards with the same settings. Card 4 keeps about 13 GiB free (see "Next actions").
- Refused at five cards: a block drafter (DFlash), the CPU expert path, steering, calibration, the KV split by heads.

## Results

Tokens per second; KV in tokens. "Four cards, this build" is the same binary with `XEN_Q38_TP=4`: it separates what the
fifth card gives from what the engine work gives every card count.

| | Baseline (4 cards, dev/rc) | Four cards, this build | Five cards, this build | Five vs baseline |
|---|---|---|---|---|
| Single stream (decode mix) | 280 | 311 | 333-344 | +19-23% |
| Prefill 2K | 8,048 | 10,536 | 11,165-11,553 | +39-44% |
| Prefill 8K | 10,172 | 13,476 | 13,975-14,608 | +37-44% |
| Prefill 32K | 11,016 | 13,352 | 14,041-14,415 | +27-31% |
| Prefill 64K | 11,004 | 13,416 | 14,401 | +31% |
| Prefill 128K | 10,948 | 13,422 | 14,375 | +31% |
| 2 streams | 343 | 378 | 414-419 | +21-22% |
| 4 streams | 610 | 654 | 700-713 | +15-17% |
| 8 streams | 737 | 783 | 844-853 | +15-16% |
| 16 streams | 1,025 | 1,111 | 1,200-1,208 | +17-18% |
| KV pool | 2,506,944 | 2,247,488 | 3,028,672 | +21% |

The five-card column is two runs of the checkpoint build. Two runs of one configuration differ by up to 3-4% on a
level (sampling changes the tokens a step accepts). The fifth card itself (five against four cards on this build) is
worth +7-11% single stream, +4-10% prefill, +7-11% with several streams and +35% KV; the rest is engine work that
four cards get too. Quality 100% and no failed request in every run. Bench runs: `20261219-171046-tp5-v15` and
`20261219-171823-tp5-v15b` (five cards), `20261219-173929-tp4-v15` (four cards, this build), baseline
`20261217-173000-qwen38-flash-next-standard`.

The four-card build's KV is below the baseline's because the baseline ran 4K prefill chunks and this profile 8K
(larger prompt scratch); the five-card profile pays the same and still ends 21% above.

## What was built

Each line names its switch; all are in the settings catalog (the launcher's hidden list holds the fallbacks).

Decode:

- 16-bit (IEEE half) operands for the sums between the cards, `XEN_DEC_WIRE16`: a 64-row step 27.1 -> 25.9 ms.
- A one-hop five-card sum for steps of up to 5 rows, `XEN_PENTA1_ROWS`: a 4-row step 7.61 -> 7.41 ms.
- The fifth card silent in attention sums (it adds zeros), `XEN_DEC_SILENT4`.
- L2 prefetch of the next weights from inside launches that mostly wait, `XEN_DEC_PF`: +3.7% single stream.
- The fifth card routes first, `XEN_C4_ROUTE` (on by default at five cards): while cards 0-3 attend, card 4 stages
  its MLP mixer and router weights in L2, computes the router and sends the logits; cards 0-3 skip their router GEMM
  on steps of up to 4 rows. A 4-row step 7.3 -> 7.1 ms (one stream 300 -> 307-310 tokens/s, two streams 409 ->
  415-424), identical output.
- The driver's post-sync skip for launches without an event, `XEN_L0_POSTSYNC_SKIP`: a 4-row step 7.42 -> 7.29 ms.
- 64 KiB driver command buffers, `XEN_L0_CMDBUF_KB`, so that every stream count's step graphs are recorded at warm-up,
  `XEN_WARM_STREAMS`: first-use recordings were ~5% of a 16-stream run.
- Drafter: chain records sent ahead (`XEN_CHAIN_AHEAD`), the front GEMM in 16-row launches (`XEN_MTP_FH_ROWS`), a
  draft vocabulary that splits five ways (`XEN_DRAFT_VOCAB=98432`, in the preset), sampling candidates queued behind
  the verify, graphs finalized in parallel (`XEN_GRAPH_FINALIZE_PAR`).
- Expert kernels: k splits for the fifths, the down GEMM in tile pairs from 9 rows (`XEN_MOE_DOWN_PAIR5`).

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

Off by default and the operator's call: `XEN_TWO_DEEP=1` drafts to the full depth at two streams (about +13% there).

## Where a step's time goes now

Single stream, five cards, ms per step (verify 7.0-7.3, accept 1.09, host sample 0.06):

| Stage | ms | Notes |
|---|---|---|
| Mixers (96) | 1.5 | down 8.6 us, up 5.1 us each; weights replicated on every card |
| GDN (36 layers) | 2.0 | qkvz 0.72, core 0.56, out 0.34, sum 0.40; cards 0-3 only |
| QSA (12 layers) | 1.0 | projections 0.40, attention 0.22, o_proj + sum 0.23; cards 0-3 only |
| Experts (48 layers) | 2.6 | router 0.41, route 0.27, gate_up 0.94, down 0.52, combine + sum 0.47 |
| Head + pick, PLE | 0.4 | |
| Accept | 1.1 | three drafter passes of ~0.33 ms, all card time |

Each card reads about 2.5 GB a step: 4.1 ms at 608 GB/s. The other half is latency: a cold kernel has a floor of
about 4 us and an exchange between the cards costs 2.2 us one way, 5.3 us all-to-all. A step is ~780 launches a card.

Sixteen streams: a 64-row verify is 25.8 ms (experts 14 of it, at ~500 GB/s of a 604 GB/s read floor; attention 8,
which the fifth card cannot touch) and the accept 2.45 ms. Prompt calls of new requests take 13.6% of wall time: a call
costs 37-50 ms whatever its rows from 15 to 270, and every stream waits while it runs.

## Next actions

Ordered by expected gain per frontier. Estimates are from the measurements above, not promises.

### The fifth card

1. **`XEN_C4_ROUTE` for steps of 5-8 rows** (two streams; `XEN_TWO_DEEP`). The logits exchange is by 4-row shape
   today. Expected: the same ~3% of a step at two streams. Small.
2. **Card 4 owns no prompt rows.** In a prompt call card 4 takes a fifth of the rows although it does no attention,
   which lengthens every attention exchange by about 10 ms a chunk. With no rows of its own it would only compute its
   expert and mixer fifths. Expected +4-6% prefill. It rewrites the owner exchange (real risk of hangs: test with
   `lp_loop.py` over thousands of prompts).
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
expert phase), a second replica of the model (60 GB of experts: no room).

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

Single stream needs 350 tokens/s for +25% over the baseline: about 0.2-0.4 ms more off an 8.2 ms step. Items 1-3
sum to about 0.4-0.5 ms.

### Several streams

1. **Expert kernels to the read floor at 32-64 rows.** They read 5.6 GB a card a step in 11.2 ms; the floor is 9.3.
   Candidates: 8-bit activations from 32 rows (a numerics change; the prompt path has the kernels), wider tiles a
   launch. Up to +6% at 16 streams.
2. **Prompt calls that do not stop the streams.** A call is 37-50 ms of card time during which nobody decodes: 13.6%
   of a 16-stream run. Three parts:
   - calls under 80 rows are slower than calls of 80-159 rows (44-51 ms against 38) because they do not run by owner;
     the PLE tail rule sets the floor of 80. Lift it;
   - a 16-row decode step takes 12 ms and a 64-row one 26 ms, a prompt call of 16-64 rows 44-51 ms. Find out what the
     prompt path pays that a step does not (launch count: a call is ~15K launches and copies; a recorded step replays)
     and send short tails through recorded step graphs;
   - one call for the prompts of several requests that arrive together (the engine reads one sequence a call).
   Removing every prompt stall would be worth +12% at 16 streams; half of it is realistic.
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
- Kernel 7.0.14 / xe: a process that reads DRM fdinfo (nvtop, intel_gpu_top) while a server with large VRAM use exits
  can stall the whole host (an RCU stall in `xe_drm_client_fdinfo` -> `show_meminfo` -> `ttm_bo_release`; ssh stops
  answering and only a restart helps). It happened once here. Test servers were then started not dumpable
  (`prctl(PR_SET_DUMPABLE, 0)` from an `LD_PRELOAD` shim), which hides their fdinfo from other processes of the same
  user; the monitor shows nothing for them. Worth a `--no-dump` server flag or a kernel fix.
- A prompt call's sums must give a row the same bits whatever the call's size (the prefix cache and prompts read in
  parts depend on it). Whoever changes a sum's rounding changes it on the split sum and on the mailbox sum, and
  checks the whole-call path with `XEN_PF_PROFILE=1` (it is the only everyday way into the 128+ rows whole call).
- Did nothing, all measured: CPU governor, ASPM off, GPU minimum frequency, 22 more driver keys (thread arbitration,
  dispatch, fences, preemption, heaps), prompt-call graphs on the bench, eager first steps, a bf16 or shrunken
  attention partial exchange in prompt calls, kernel exchanges in place of copies for one-lane prompt calls, switch
  multicast (every card still receives the same bytes).

## Checks used

The repository's host gates (40) and GPU gates (23, with the five-card case of the `moe` gate). Beside them:
`needle_multi` (18 prompts), `needle_ext` (64), `snap_check` (a cache hit answers as the miss), `share_check`,
`cand_check` (sampling candidates), `path_check` (16 greedy replies), `lp_loop` (first-token log-probabilities of 16
prompts, looped against a reference), at five and four cards, and `needle_multi` with `XEN_PF_PROFILE=1`. They are
scripts outside the repository (kept with the bench runs on the bench host); moving them under `tests/` or `tools/`
is open, as is a five-card case in the `wire` and `qwen38-vram` gates.
