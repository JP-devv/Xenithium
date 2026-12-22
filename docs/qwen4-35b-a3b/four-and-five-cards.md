# Qwen4-35B-A3B on four and five cards

Presets: `models/presets/qwen4-35b-a3b.tp4.env` and `qwen4-35b-a3b.tp5.env`. Start one with
`XEN_Q38_TP=4 XEN_MODEL_ENV=qwen4-35b-a3b scripts/start-server.sh` (5 for five cards), or pick the card count in the
launcher. Both serve 64 slots on one KV pool, one request up to 1,048,576 tokens (the checkpoint's trained positions: no
YaRN), int8-v4 KV split by tokens, the DFlash 2 drafter, steps of up to 128 rows, 8,192-token prompt chunks and long
prompts layer by layer over the cards.

The layout is Qwen3.8-Flash-Next's ([five cards](../qwen38-flash-next/five-cards.md)): attention and KV on cards 0-3; on
five cards the experts, mixers and heads also run on the fifth, with 96, 96, 96, 96 and 128 of the 512 expert columns.
Five cards take the int4 checkpoint only: the FP8 one's experts are cut in whole 128-column blocks, which 96 columns split
(four cards run it, a block each).

## What it measures

Five Arc Pro B70 behind one PEX88096 switch (four of them for the four-card column), nothing else on the cards,
`xenithium-bench` standard suite with the shipped presets, one run each; single stream is the median of four runs. The
two-card column is its preset on the same host, measured earlier.

| | two cards | four cards | five cards |
|---|---|---|---|
| Single stream, benchmark / agentic mix, tok/s | 464 / 451 | 596 / 571 | 618 / 601 |
| Total at 4 streams, tok/s | 887 | 1,164 | 1,190 |
| Total at 8 streams | 1,077 | 1,506 | 1,503 |
| Total at 16 streams | 1,313 | 2,018 | 2,071 |
| Total at 32 streams | - | 2,168 | 2,245 |
| Total at 64 streams (while decoding) | - | 2,564 (3,129) | 2,579 (3,186) |
| Prompt of 8K / 32K / 128K tokens, tok/s | 15,528 / 15,943 / 15,511 | 21,673 / 28,989 / 31,359 | 23,236 / 33,460 / 37,972 |
| First token of a 128K prompt, s | 8.0 | 3.9 | 3.3 |
| Decode after a 32K / 109K prompt, tok/s | 318 / 336 | 433 / 443 | 415 / 422 |
| Agent session, first token of turns 2 and later, ms | 102 | 85 | 80 |
| KV pool, tokens | 3,712,384 (16 slots) | 4,499,328 (64 slots) | 5,474,944 (64 slots) |

- **First token of a short prompt** (exact token counts, median of 7): 32 tokens 18.0 ms on four cards and 19.0 ms on
  five, 64 tokens 20.7 and 22.8 ms, 1,000 tokens 61 and 65 ms. For about 40 s after a start the server still pins the
  prefix cache's host memory, and a short prompt then takes about 6 ms longer.
- **Long context:** a fact stated once is found in prompts of 121,707, 248,959, 498,843 and 1,006,367 tokens on
  both. The first token of an exactly 500,000-token prompt comes after 18.3 s on four cards and 14.7 s on five, of a
  1,000,000-token one after 50.8 and 38.8 s.
- **Answers:** 33 of 34 checkable questions, the same miss as on two cards (a word spelt backwards).
  `scripts/server-checks.py all` passes on both.
- Read differences under about 5% between two runs as equal. The document-depth rows are one question each.

## Long prompts layer by layer (`XEN_PREFILL_PIPELINE=1`, on in the presets)

Every card also holds a run of whole layers: the 40 layers divide evenly, ten a card on four cards and eight on five. A
long prompt goes through the cards in chunks of 1,024 tokens: only the residual streams cross, once per chunk and card,
instead of every module's sums. Each card then hands its KV and states to the cards that decode, and ordinary calls read
the prompt's last 2,176 tokens or more. It costs the KV pool a third on five cards and two fifths on four, a trade for
speed; without the two `XEN_PREFILL_PIPELINE` lines the pool is the larger one below.

First token of a fresh prompt of an exact length on otherwise the same settings, as tokens per second:

| Prompt tokens | four cards without | with | five cards without | with |
|---|---|---|---|---|
| 7,700 (under the pipeline's 8,192) | 21,663 | 21,751 | 23,540 | 23,238 |
| 16,384 | 21,423 | 27,895 | 23,161 | 31,267 |
| 32,768 | 21,921 | 32,129 | 23,473 | 37,192 |
| 65,536 | 22,105 | 34,305 | 23,485 | 40,380 |
| 131,072 | 21,952 | 34,389 | 23,434 | 41,046 |
| KV pool, tokens | 7,633,472 | 4,499,328 | 8,016,896 | 5,474,944 |

- It reads while no other request is generating; beside a decode, prompts are read as without it. A new request or a
  cancel ends the read within about 0.1 to 0.2 s, and it goes on afterwards from where it stopped.
- **System prompts.** The snapshot of a shared head (`XEN_PC_MARK_HEAD`) is taken on the way when the head has at least
  8,192 tokens; a shorter one gets none from this read, which reads it again in less than 0.3 s. Two chats with one system
  prompt of 600 tokens and new texts of 30K read at 36,500 tok/s on five cards; with 12,000 + 60,000 tokens at 38,300.
- **A short cached prefix.** When a prompt continues from a prefix under about a third of it and nothing is generating, the
  whole prompt goes through the pipeline instead: that is the shorter way.
- The prefix cache gets a snapshot where the read ends and at the prompt's cut, so another question about the same
  document continues from there. Ordinary calls also leave some in the middle: a prompt edited far before its end is
  read again from its start here, and from the last snapshot before the edit there.
- `XEN_PREFILL_PIPELINE_FROM` (8,192 tokens): shorter prompts are as fast in one or two ordinary calls.
- `XEN_PREFILL_PIPELINE_CONTEXT` (the presets: 1,048,576, the whole context): how much of one prompt goes this way. The
  rest is read as without it. 262144 gives the pool about 0.5M tokens back on five cards.
- The answers are other last bits, as between two card counts. Over 16 texts of 15K to 211K tokens the top tokens'
  logprobs differ from the ordinary path's by 0.25 on average on five cards and 0.24 on four; four cards differ from
  five by 0.24. Every stated fact was found, and the quality score is the same.
- It needs the KV split by tokens and no MTP drafter, and room for the second copy of the weights (about 5 GiB a card
  here). Qwen3.8-Flash-Next has no such room; the server then says so and starts without it.

## One stream: the draft fit and the two-stage head

- **`XEN_DRAFTER_FIT=1` with `XEN_DRAFTER_CUT=0.16`.** The DFlash 2 drafter scores 16 candidates per place with its own
  logits, a pair term and, when the request samples, the target's own random draw. A small logistic model fitted on 40,000
  served steps weighs the three as the target's accepted tokens do, and gives each guess a true chance of being accepted.
  The step then verifies guesses while that chance is worth their rows. It changes which guesses are verified, never a
  token: the hashes of `server-checks.py paths` are the same with and without it.
- **`XEN_LM_HEAD=int4-rescore`.** An int4 copy of the output head scores the vocabulary and the int8 rows rescore the
  best candidates, for steps of up to 32 rows. Tokens outside the rescored ones keep their int4 scores. Over 480 greedy
  tokens it picked what the int8 head picks, with the same top five in the same order and logprobs at most 0.0034 apart
  (0.00006 on average). A sampled text can still come out differently: at temperature 1.0 at least one of 24 did, at 0.7
  none. It takes 0.27 GiB a card.

Benchmark mix in pairs on one day, tok/s (the first five-card pair is from a slightly earlier build):

| | neither | the fit | both |
|---|---|---|---|
| Five cards, round 1 / 2 / 3 | 609 / 571 / 579 | 613 / 590 / 597 | - / 606 / 605 |
| Four cards, round 1 / 2 | 567 / 565 | 570 / 575 | - |

The gain is a few percent, about the size of the difference between two runs. The fit was also made from this benchmark's
own decode prompts, so it was checked on 24 prompts that are not in it (250 tokens each, five cards, two rounds, the
two-stage head on both sides):

| Temperature | without the fit | with | |
|---|---|---|---|
| 0 | 483 / 480 | 497 / 486 | +2% |
| 0.7 | 512 / 511 | 536 / 528 | +4% |
| 1.0 | 495 / 499 | 522 / 518 | +5% |

The texts are the same with and without it.

## Why 64 streams give little more than 32

Traced step by step on five cards (`XEN_STEP_TRACE=1`):

| | 32 streams | 64 streams |
|---|---|---|
| Rows of a full step (per stream) | 64 (2) | 128 (2) |
| Its time: verify + accept and draft, ms | 15.9 + 1.4 | 26.9 + 2.4 |
| Tokens per stream and step | 1.84 | 1.82 |
| Prompts, read one at a time: calls, s | 132, 3.4 | 260, 6.6 |

- Twice the streams take 1.7 times as long a step at the same tokens per stream, so decoding gains 17%. The
  weights read hardly grow (with even routing 64 rows read 87% of a layer's experts, 128 rows 98%): what doubles is each
  row's own work, its expert products, mixers and recurrent states.
- A step carries at most 128 rows, one guess per stream at 64 streams. Three or more per stream would need a wider step.
- The benchmark's 64 clients send four short requests each. Reading those prompts one after another takes about a sixth of
  the run, and the last requests decode in half-empty steps. That is why the total (2,579) is under the rate while
  decoding (3,186).

Reading several short prompts in one call is the next thing to build for this case.

## Choices

- **Slots and the prefix cache.** A snapshot of this model is 87.5 MiB of host memory, so `XEN_PREFIX_CACHE_GIB=8` holds
  93: more than the 64 slots. A store with fewer snapshots than slots still works (the least recently used parked slot
  gives its own up), it only forgets sooner: with 11 snapshots for 64 slots, 20 of 20 new conversations asked twice in a
  row continued from the cache.
- **Slots and the pool.** Each slot takes 22 MiB a card of sequence state: 16 slots instead of 64 give the pool about
  0.5M tokens.
- **Steps.** 32 rows from 6 streams, 64 from 9, 128 from 48. These limits came from Flash-Next; for this model the
  measured optimum is flat around them.
- **Prompt graphs stay off** (`XEN_PREFILL_GRAPHS=0`): replays save 1-5 ms, but only for prompt lengths seen before, and
  recording one costs up to 86 ms.
