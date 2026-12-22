# Qwen4-35B-A3B on four and five cards

Presets: `models/presets/qwen4-35b-a3b.tp4.env` and `qwen4-35b-a3b.tp5.env`. Start one with
`XEN_Q38_TP=4 XEN_MODEL_ENV=qwen4-35b-a3b scripts/start-server.sh` (5 for five cards), or pick the card count in the
launcher. Both serve 64 slots on one KV pool, one request up to 1,048,576 tokens (the checkpoint's trained positions: no
YaRN), int8-v4 KV split by tokens, the DFlash 2 drafter, steps of up to 128 rows and 8,192-token prompt chunks.

The layout is Qwen3.8-Flash-Next's ([five cards](../qwen38-flash-next/five-cards.md)): attention and KV on cards 0-3; on
five cards the experts, mixers and heads also run on the fifth, with 96, 96, 96, 96 and 128 of the 512 expert columns.

## What it measures

Five Arc Pro B70 behind one PEX88096 switch (four of them for the four-card column), `xenithium-bench` standard suite
with the shipped presets, one run each. The two-card column is its preset on the same build and host. Other programs of
the host held 0.9 GiB of the first card and a few GiB of the fifth. The tightest attention card sizes the KV pool, so
with the first card empty the pools would be about 5% larger.

| | two cards | four cards | five cards |
|---|---|---|---|
| Single stream, benchmark / agentic mix, tok/s | 464 / 451 | 558 / 544 | 595 / 556 |
| Total at 4 streams, tok/s | 887 | 1,143 | 1,151 |
| Total at 8 streams | 1,077 | 1,441 | 1,474 |
| Total at 16 streams | 1,313 | 1,950 | 2,048 |
| Total at 32 streams | - | 2,174 | 2,227 |
| Total at 64 streams (while decoding) | - | 2,507 (3,057) | 2,586 (3,185) |
| Prompt of 8K / 32K / 128K tokens, tok/s | 15,528 / 15,943 / 15,511 | 20,694 / 21,532 / 21,637 | 23,304 / 23,235 / 23,179 |
| First token of a 128K prompt, s | 8.0 | 5.7 | 5.3 |
| Decode after a 32K / 109K prompt, tok/s | 318 / 336 | 394 / 361 | 422 / 369 |
| Agent session, first token of turns 2 and later, ms | 102 | 88 | 81 |
| KV pool, tokens | 3,712,384 (16 slots) | 7,134,336 (64 slots) | 7,542,912 (64 slots) |

- **First token of a short prompt** (exact token counts, median): 32 tokens 17.6 ms on four cards and 18.7 ms on five,
  64 tokens 21.0 and 22.9 ms. Before the calls were launched card by card (`XEN_PF_BY_CARD`) they took about 31 and 39 ms.
- **Long context:** a fact stated once is found in prompts of 121,707, 248,959, 498,843 and 1,006,367 tokens on both. The
  longest reads in 63.9 s on four cards (15,755 tok/s) and 60.9 s on five (16,533 tok/s).
- **Answers:** 33 of 34 checkable questions, the same miss as on two cards (a word spelt backwards).
  `scripts/server-checks.py all` passes on both.
- Read differences under about 5% between two runs as equal: the sampled single-stream mix moved between 543 and 564
  tok/s on one four-card build.

## Long prompts layer by layer (`XEN_PREFILL_PIPELINE=1`)

Off in the presets. With it every card also holds a run of whole layers (ten on four cards, eight on five), and a long
prompt that nothing is cached of goes through the cards in chunks of 1,024 tokens: only the residual streams cross, once
per chunk and card, instead of every module's sums. Each card then hands its KV and states to the cards that decode, and
ordinary calls read the prompt's last 2,176 tokens or more. Set `XEN_PREFILL_CHUNK=4096` with it: while nothing decodes,
ordinary calls then read only short prompts and tails, and the smaller chunk gives 0.5M tokens back to the KV pool.

Standard suite with the presets and these two settings, one run each:

| | four cards | with it | five cards | with it |
|---|---|---|---|---|
| Prompt of 8K tokens (7,730 counted), tok/s | 20,694 | 19,791 | 23,304 | 21,281 |
| Prompt of 32K tokens | 21,532 | 28,680 | 23,235 | 33,359 |
| Prompt of 64K tokens | 21,703 | 31,091 | 23,119 | 36,728 |
| Prompt of 128K tokens | 21,637 | 31,539 | 23,179 | 37,952 |
| First token of a 128K prompt, s | 5.7 | 3.9 | 5.3 | 3.3 |
| Single stream, benchmark mix, tok/s | 558 | 552 | 595 | 594 |
| Total at 64 streams | 2,507 | 2,528 | 2,586 | 2,568 |
| KV pool, tokens | 7,134,336 | 5,387,648 | 7,542,912 | 6,123,328 |

- It reads while no other request is generating; beside a decode, prompts are read as without it. A new request or a
  cancel ends the read within about 0.1 to 0.2 s, and it goes on afterwards from where it stopped.
- The prefix cache gets a snapshot where the read ends and at the prompt's cut, so another question about the same
  document continues from there. Ordinary calls also leave some in the middle: a prompt edited far before its end is
  read again from its start here, and from the last snapshot before the edit there.
- `XEN_PREFILL_PIPELINE_FROM` (8,192 tokens): shorter prompts are as fast in one or two ordinary calls.
- `XEN_PREFILL_PIPELINE_CONTEXT` (262,144 tokens): how much of one prompt goes this way. The rest is read as without it.
  With 1048576 on five cards a 498,934-token prompt's first token comes after 15.4 s (24.2 s without the pipeline) and a
  1,006,490-token one's after 40.7 s (60.9 s); the KV pool is then 5,587,456 tokens.
- The answers are other last bits, as between two card counts. Over 16 texts of 15K to 211K tokens the top tokens'
  logprobs differ from the ordinary path's by 0.25 on average on five cards and 0.24 on four; four cards differ from
  five by 0.24. Every stated fact was found, `scripts/server-checks.py all` passes, and the quality score is the same.
- It needs the KV split by tokens and no MTP drafter, and room for the second copy of the weights (about 5 GiB a card
  here). Qwen3.8-Flash-Next has no such room; the server then says so and starts without it.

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
