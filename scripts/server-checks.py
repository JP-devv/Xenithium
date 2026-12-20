#!/usr/bin/env python3
"""Checks of a running xenithium-server through its OpenAI endpoint: what a change to the engine, a setting or a card
count must not break. Standard library only; the filler text is the bench corpus (tools/bench/corpus), so two runs send
the same requests.

  scripts/server-checks.py [--url URL] [--model ID] [--max-chars N] [--save FILE] [--against FILE] CHECK...
  scripts/server-checks.py [--url URL] --soak-seconds 1200 soak

CHECK (or `all`):
  needles       18 prompts of 30K-120K characters with a code to find (code and word fillers, three depths)
  needles-long  64 more (four sizes to 144K characters, four depths, two phrasings)
  cache         prompts of six lengths, each asked twice and continued twice: a prefix-cache hit must answer as the miss
  share         requests with one long common prefix sent together (in-flight prefix sharing), one set beside a decode
  sampling      seeded sampled requests, plain and with a zero logit_bias (the sampler then reads whole rows, not the
                candidate tiles): the two texts must match
  paths         16 greedy replies to prompts of 80-530 tokens (the short prompt paths)
  logprobs      the first token's top-5 log-probabilities of those prompts, three passes: every pass must repeat the first
  soak          not part of `all`: --soak-streams clients (default 16) send mixed requests for --soak-seconds (default
                600): short and long prompts, greedy and sampled, streamed, second turns on a cached prefix, a fifth of
                them dropped by the client before or in the middle of the reply, and needles among them. It fails on a
                request the server answers with an error or not at all, on a needle that is missed under load and
                found when asked again alone, and when the server does not answer a needle after the load

A check fails on its own rule (a missed needle past --needle-misses, a hit that differs from its miss, a sampled pair
that differs, a pass that does not repeat). share and paths have no rule of their own: they print hashes. --save FILE
writes every case's hash, --against FILE compares with a saved run and fails on a difference. Hashes are comparable
between two servers of ONE build with XEN_ADAPTIVE_DEPTH=0 (greedy text changes from build to build); use them to show
that a switch or a card count leaves the output alone. --max-chars skips the cases a short context cannot hold.
Exit status: 0 every check passed, 1 a check failed, 2 the server did not answer.
"""
import argparse
import glob
import hashlib
import json
import os
import random
import sys
import threading
import time
import urllib.request

WORDS = ("the of and a to in is was he for it with as his on be at by had are but from or have an they which one you were all her "
         "she there would their we him been has when who will no more if out so said what up its about than into them can only "
         "other new some could time these two may then do first any my now such like our over man me even most made after also "
         "did many before must through back years where much your way well down should because each just those people how too "
         "little state good very make world still own see men work long get here between both life being under never day same "
         "another know while last might us great old year off come since against go came right used take three").split()
CODES = ["AMBER-FALCON-2093", "BLUE-HERON-4471", "CEDAR-LYNX-7310", "DUSK-OTTER-5582", "EMBER-WREN-1946", "FROST-IBIS-8027",
         "GRANITE-MOTH-3358", "HAZEL-CRANE-6604"]
PHRASINGS = [("access code for the archive room", "What is the access code for the archive room? Answer with the code only."),
             ("reference label of the blue binder", "What is the reference label of the blue binder? Answer with the label only.")]
REFUSALS = ("cannot", "can't", "unable", "sorry", "not able")


class Server:
    def __init__(self, url, model, timeout):
        self.url, self.timeout = url.rstrip("/"), timeout
        self.model = model or json.load(urllib.request.urlopen(self.url + "/models", timeout=30))["data"][0]["id"]

    def chat(self, messages, max_tokens, **extra):
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        body = {"model": self.model, "messages": messages, "temperature": 0, "max_tokens": max_tokens,
                "chat_template_kwargs": {"enable_thinking": False}, **extra}
        req = urllib.request.Request(self.url + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(req, timeout=self.timeout))

    def stream(self, messages, max_tokens, drop_after=None, **extra):
        """A streamed chat request. drop_after: the client closes the connection after that many chunks (0: as soon as
        the reply's headers are in). Returns (text so far, seconds to the first chunk or None, whether it ran to its end)."""
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        body = {"model": self.model, "messages": messages, "temperature": 0, "max_tokens": max_tokens, "stream": True,
                "chat_template_kwargs": {"enable_thinking": False}, **extra}
        req = urllib.request.Request(self.url + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        t0, first, text, chunks = time.time(), None, [], 0
        with urllib.request.urlopen(req, timeout=self.timeout) as reply:
            if drop_after == 0:
                return "", None, False
            for raw in reply:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    return "".join(text), first, True
                event = json.loads(data)
                if "error" in event:
                    raise OSError(f"the stream carried an error: {str(event['error'])[:200]}")
                for choice in event.get("choices", []):
                    piece = (choice.get("delta") or {}).get("content")
                    if piece:
                        text.append(piece)
                        first = first if first is not None else time.time() - t0
                chunks += 1
                if drop_after is not None and chunks >= drop_after:
                    return "".join(text), first, False
        raise OSError("the stream ended without [DONE]")


def text_of(reply):
    return reply["choices"][0]["message"]["content"]


def md5(*parts):  # a short fingerprint of a reply, not a security hash
    return hashlib.md5("".join(parts).encode(), usedforsecurity=False).hexdigest()[:10]


def bits_of(reply):  # the text and its log-probabilities
    choice = reply["choices"][0]
    return md5(choice["message"]["content"], json.dumps(choice.get("logprobs"), sort_keys=True))


def load_corpus(directory):
    text = ""
    for path in sorted(glob.glob(os.path.join(directory, "*"))):
        with open(path, encoding="utf-8", errors="replace") as f:
            text += f.read()
        if len(text) > 600000:
            break
    if len(text) < 200000:
        sys.exit(f"server-checks: {directory} holds {len(text)} characters of filler; 200,000 are needed (--corpus)")
    return text


class Run:
    def __init__(self, server, corpus, max_chars, needle_misses):
        self.s, self.src, self.max_chars, self.needle_misses = server, corpus, max_chars, needle_misses
        self.values = {}  # case -> hash, for --save / --against
        self.failed = []

    def fits(self, chars):
        return self.max_chars <= 0 or chars <= self.max_chars

    def verdict(self, check, ok, line):
        print(f"{check}: {'ok' if ok else 'FAILED'} - {line}", flush=True)
        if not ok:
            self.failed.append(check)

    def needle(self, kind, size, depth, what, question, code, seed, offset):
        if kind == "code":
            doc = self.src[offset:offset + size]
            at = int(len(doc) * depth)
            doc = doc[:at] + f"\n// NOTE: the {what} is {code}.\n" + doc[at:]
        else:
            rng = random.Random(seed)
            words = [rng.choice(WORDS) for _ in range(size // 6)]
            at = int(len(words) * depth)
            doc = " ".join(words[:at]) + f". The {what} is {code}. " + " ".join(words[at:])
        return text_of(self.s.chat(doc + "\n\n" + question, 24))

    def needles(self, check, sizes, depths, phrasings):
        hits = total = 0
        refusals, misses = [], []
        for size in sizes:
            if not self.fits(size):
                continue
            for depth in depths:
                for kind in ("code", "words"):
                    for what, question in phrasings:
                        code = CODES[total % len(CODES)]
                        answer = self.needle(kind, size, depth, what, question, code, 1000 + total, 1000 * (total % 7))
                        self.values[f"{check}.{size}.{depth}.{kind}.{what[:6]}"] = md5(answer)
                        total += 1
                        if code in answer:
                            hits += 1
                        elif any(w in answer.lower() for w in REFUSALS):
                            refusals.append((size, depth, kind, answer[:40]))
                        else:
                            misses.append((size, depth, kind, answer[:40]))
        self.verdict(check, total > 0 and total - hits <= self.needle_misses,
                     f"{hits} / {total} found; refusals {refusals}; other misses {misses}; answers {md5(*[self.values[k] for k in self.values if k.startswith(check + '.')])}")

    def check_needles(self):
        self.needles("needles", (30000, 60000, 120000), (0.2, 0.5, 0.8), PHRASINGS[:1])

    def check_needles_long(self):
        self.needles("needles-long", (24000, 48000, 96000, 144000), (0.1, 0.35, 0.6, 0.85), PHRASINGS)

    def check_cache(self):
        bad = cases = 0
        for i, chars in enumerate((5000, 7000, 10000, 20000, 30000, 66000)):
            if not self.fits(chars):
                continue
            first = [{"role": "user", "content": f"[case {i} / {chars}]\n" + self.src[i * 1777:i * 1777 + chars] + "\n\nSummarise what this code does in two sentences."}]
            extra = {"logprobs": True, "top_logprobs": 3}
            t = time.time()
            miss = self.s.chat(first, 48, **extra)
            t_miss = time.time() - t
            t = time.time()
            hit = self.s.chat(first, 48, **extra)
            t_hit = time.time() - t
            turn = first + [{"role": "assistant", "content": text_of(miss)}, {"role": "user", "content": "Now name one function from it and say what it returns."}]
            second, again = self.s.chat(turn, 48, **extra), self.s.chat(turn, 48, **extra)
            same = bits_of(miss) == bits_of(hit) and bits_of(second) == bits_of(again)
            cases += 1
            bad += not same
            self.values[f"cache.{chars}.miss"], self.values[f"cache.{chars}.turn2"] = bits_of(miss), bits_of(second)
            print(f"  cache {chars}: {miss['usage']['prompt_tokens']} tokens, miss {bits_of(miss)} {t_miss:.2f} s, hit {bits_of(hit)} {t_hit:.2f} s, "
                  f"turn 2 {bits_of(second)} / {bits_of(again)}{'' if same else '  <- DIFFERENT'}", flush=True)
        self.verdict("cache", cases > 0 and bad == 0, f"{cases - bad} / {cases} cases answer a hit as the miss")

    def check_share(self):
        questions = ["What does the first function do?", "List two constants defined above.", "Which header files are included?"]
        for i, (chars, count, beside_decode) in enumerate([(9000, 2, False), (30000, 3, False), (60000, 2, False), (20000, 3, True)]):
            if not self.fits(chars):
                continue
            doc = f"[share {i}]\n" + self.src[40000 + i * 911:40000 + i * 911 + chars]
            out = [None] * count
            stop = threading.Event()

            def ask(j):
                out[j] = bits_of(self.s.chat(doc + "\n\n" + questions[j], 40, logprobs=True, top_logprobs=3))

            def decode():
                while not stop.is_set():
                    self.s.chat(f"Write a long essay about rivers, part {i}.", 200)

            background = threading.Thread(target=decode) if beside_decode else None
            if background:
                background.start()
                time.sleep(1.0)
            threads = [threading.Thread(target=ask, args=(j,)) for j in range(count)]
            for th in threads:
                th.start()
            for th in threads:
                th.join()
            stop.set()
            if background:
                background.join()
            for j in range(count):
                self.values[f"share.{i}.{j}"] = out[j] or "no answer"
            print(f"  share {i}: {count} requests on {chars} characters{' beside a decode' if beside_decode else ''}: {' '.join(str(o) for o in out)}", flush=True)
        self.verdict("share", all(v != "no answer" for k, v in self.values.items() if k.startswith("share.")), "every request answered (hashes: compare with --against)")

    def check_sampling(self):
        prompts = ["Write a short story about a lighthouse keeper who finds a map.", "Explain how a hash table handles collisions, with an example.",
                   "List ten unusual uses for a paperclip and explain each briefly.", "Write a Python function that merges overlapping intervals, with comments.",
                   "Describe the water cycle to a ten-year-old.", "Give a detailed recipe for a vegetable curry.", "What are the trade-offs between TCP and UDP?",
                   "Write a limerick about each of the four seasons."]
        same = 0
        for i, prompt in enumerate(prompts):
            sampled = {"temperature": 0.7, "top_p": 0.95, "top_k": 20, "seed": 1000 + i}
            tiles = text_of(self.s.chat(prompt, 220, **sampled))
            rows = text_of(self.s.chat(prompt, 220, logit_bias={"1234": 0}, **sampled))
            again = text_of(self.s.chat(prompt, 220, **sampled))
            same += tiles == rows
            self.values[f"sampling.{i}"] = md5(tiles)
            print(f"  sampling {i}: tiles {md5(tiles)} rows {md5(rows)}{'' if tiles == rows else '  <- DIFFERENT'}; repeats {tiles == again}", flush=True)
        self.verdict("sampling", same == len(prompts), f"{same} / {len(prompts)} sampled texts match between the candidate tiles and the whole rows")

    def short_prompts(self):
        rng = random.Random(5)
        for i in range(16):
            chars = [200, 240, 280, 320, 360, 420, 700, 1500][i % 8]
            offset = rng.randrange(0, 300000 - 4000)
            yield self.src[offset:offset + chars] + "\n\nWhat does this code do? Answer in two sentences."

    def check_paths(self):
        rows = []
        for i, prompt in enumerate(self.short_prompts()):
            reply = self.s.chat(prompt, 64)
            self.values[f"paths.{i}"] = md5(text_of(reply))
            rows.append(f"{reply['usage']['prompt_tokens']}:{self.values[f'paths.{i}']}")
        print("  paths (prompt tokens:hash): " + " ".join(rows), flush=True)
        self.verdict("paths", True, f"16 replies, together {md5(*[self.values[f'paths.{i}'] for i in range(16)])} (compare with --against)")

    def check_logprobs(self, passes=3):
        first, differing = None, 0
        for _ in range(passes):
            current = []
            for prompt in self.short_prompts():
                top = self.s.chat(prompt, 1, logprobs=True, top_logprobs=5)["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
                current.append([[x["token"], repr(x["logprob"])] for x in top])
            if first is None:
                first = current
            differing += sum(a != b for a, b in zip(current, first))
        for i, row in enumerate(first):
            self.values[f"logprobs.{i}"] = md5(json.dumps(row))
        self.verdict("logprobs", differing == 0, f"{differing} of {16 * (passes - 1)} repeated prompts differ from the first pass")

    def check_soak(self):
        seconds, streams = self.soak_seconds, self.soak_streams
        long_chars = [c for c in (20000, 40000, 60000) if self.fits(c)]
        lock = threading.Lock()
        n = {"done": 0, "dropped": 0, "abandoned": 0, "second turns": 0, "needles": 0, "needle hits": 0}
        errors, missed, slowest = [], [], [0.0]
        deadline = time.time() + seconds

        def count(**add):
            with lock:
                for k, v in add.items():
                    n[k.replace("_", " ")] += v

        def worker(w):
            rng = random.Random(7000 + w)
            i = 0
            while time.time() < deadline:
                i += 1
                kind = rng.random()
                sampled = {"temperature": 0.7, "top_p": 0.95, "top_k": 20, "seed": rng.randrange(1 << 30)} if rng.random() < 0.5 else {}
                offset = rng.randrange(0, 300000 - 4000)
                ask = f"[soak {w}.{i}]\n" + self.src[offset:offset + rng.choice((200, 400, 900, 2000, 6000))] + "\n\nWhat does this code do? Answer in a few sentences."
                try:
                    if kind < 0.10 and long_chars:  # a needle in a long prompt, under load
                        code = CODES[(w + i) % len(CODES)]
                        size, depth = rng.choice(long_chars), rng.choice((0.2, 0.5, 0.8))
                        doc = self.src[offset:offset + size]
                        at = int(len(doc) * depth)
                        what, question = PHRASINGS[1]  # (the model declines to give out an "access code" in about 1 prompt of 12)
                        prompt = doc[:at] + f"\n// NOTE: the {what} is {code}.\n" + doc[at:] + "\n\n" + question
                        answer, _, _ = self.s.stream(prompt, 24)
                        count(needles=1, needle_hits=code in answer, done=1)
                        if code not in answer:
                            with lock:
                                missed.append((w, i, size, depth, answer[:40], prompt, code))
                    elif kind < 0.25:  # the client goes away in the middle of the reply
                        self.s.stream(ask, rng.randrange(60, 300), drop_after=rng.randrange(1, 40), **sampled)
                        count(dropped=1)
                    elif kind < 0.30:  # ... or before its first token
                        self.s.stream(ask, 100, drop_after=0, **sampled)
                        count(abandoned=1)
                    elif kind < 0.45:  # two turns: the second continues on the first one's cached prefix
                        first, _, _ = self.s.stream(ask, 60)
                        turn = [{"role": "user", "content": ask}, {"role": "assistant", "content": first}, {"role": "user", "content": "Name one identifier from it."}]
                        self.s.stream(turn, 40, **sampled)
                        count(done=2, second_turns=1)
                    elif kind < 0.55:  # not streamed, with log-probabilities
                        self.s.chat(ask, rng.randrange(16, 120), logprobs=True, top_logprobs=3)
                        count(done=1)
                    else:
                        _, first_s, _ = self.s.stream(ask, rng.randrange(16, 300), **sampled)
                        count(done=1)
                        with lock:
                            slowest[0] = max(slowest[0], first_s or 0.0)
                except (OSError, ValueError, KeyError) as e:
                    with lock:
                        errors.append(f"client {w} request {i}: {type(e).__name__}: {str(e)[:160]}")
                    time.sleep(1.0)

        threads = [threading.Thread(target=worker, args=(w,), daemon=True) for w in range(streams)]
        for th in threads:
            th.start()
        while any(th.is_alive() for th in threads) and time.time() < deadline + self.s.timeout:
            left = deadline - time.time()
            time.sleep(min(30.0, left) if left > 1 else 2.0)  # (past the deadline: the requests in flight end)
            if left > 1:
                with lock:
                    print(f"  soak: {max(0, int(deadline - time.time()))} s left; {n}; errors {len(errors)}", flush=True)
        stuck = sum(th.is_alive() for th in threads)
        after = ""
        try:  # the server still answers, and reads a long prompt right
            size = long_chars[0] if long_chars else 2000
            after = self.needle("code", size, 0.5, *PHRASINGS[0], CODES[0], 1, 0)
        except OSError as e:
            errors.append(f"after the load: {type(e).__name__}: {str(e)[:160]}")
        for e in errors[:10]:
            print(f"  soak error: {e}", flush=True)
        # a needle missed under load is asked again alone: missed again, the prompt is hard for the model (random filler,
        # a cut in the middle of a token); found, the load changed the answer, which is the server's fault
        by_load = []
        for w, i, size, depth, answer, prompt, code in missed:
            try:
                alone = text_of(self.s.chat(prompt, 24))
            except OSError as e:
                alone = f"({type(e).__name__})"
            print(f"  soak needle {w}.{i} ({size} characters, depth {depth}): under load {answer!r}; alone {alone[:40]!r}", flush=True)
            if code in alone:
                by_load.append(f"{w}.{i}")
        ok = not errors and not stuck and len(by_load) <= self.needle_misses and CODES[0] in after and n["done"] > 0
        self.verdict("soak", ok, f"{seconds} s, {streams} clients: {n['done']} replies ({n['second turns']} second turns), {n['dropped']} dropped mid-reply, "
                     f"{n['abandoned']} abandoned, needles {n['needle hits']} / {n['needles']} under load ({len(missed) - len(by_load)} missed alone too, "
                     f"{len(by_load)} missed only under load{' ' + ' '.join(by_load[:8]) if by_load else ''}), slowest first token {slowest[0]:.1f} s, "
                     f"{len(errors)} errors, {stuck} clients stuck, a needle after the load {'found' if CODES[0] in after else 'MISSED'}")


CHECKS = {"needles": Run.check_needles, "needles-long": Run.check_needles_long, "cache": Run.check_cache, "share": Run.check_share,
          "sampling": Run.check_sampling, "paths": Run.check_paths, "logprobs": Run.check_logprobs}
LONG_CHECKS = {"soak": Run.check_soak}  # asked for by name: not part of `all`


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="Checks of a running xenithium-server (see the file's head).")
    ap.add_argument("checks", nargs="+", choices=[*CHECKS, *LONG_CHECKS, "all"], metavar="CHECK", help=" | ".join([*CHECKS, "all", *LONG_CHECKS]))
    ap.add_argument("--url", default="http://127.0.0.1:8080/v1", help="the server's OpenAI base URL (default %(default)s)")
    ap.add_argument("--model", default="", help="the served model id (default: the server's first)")
    ap.add_argument("--corpus", default=os.path.join(here, "..", "tools", "bench", "corpus", "engine", "code"), help="directory of filler text files")
    ap.add_argument("--max-chars", type=int, default=0, help="skip cases with more filler than this (a short context)")
    ap.add_argument("--needle-misses", type=int, default=0, help="missed needles a needle check tolerates (default 0)")
    ap.add_argument("--timeout", type=float, default=900, help="seconds a request may take (default %(default)s)")
    ap.add_argument("--soak-seconds", type=int, default=600, help="how long soak sends requests (default %(default)s)")
    ap.add_argument("--soak-streams", type=int, default=16, help="how many clients soak runs (default %(default)s)")
    ap.add_argument("--save", default="", help="write every case's hash to this JSON file")
    ap.add_argument("--against", default="", help="compare every case's hash with this saved run")
    a = ap.parse_args()
    names = list(dict.fromkeys(name for c in a.checks for name in (CHECKS if c == "all" else [c])))
    try:
        server = Server(a.url, a.model, a.timeout)
    except OSError as e:
        print(f"server-checks: {a.url} does not answer: {e}", file=sys.stderr)
        return 2
    run = Run(server, load_corpus(a.corpus), a.max_chars, a.needle_misses)
    run.soak_seconds, run.soak_streams = a.soak_seconds, a.soak_streams
    print(f"server-checks: {server.model} at {a.url}: {' '.join(names)}", flush=True)
    try:
        for name in names:
            {**CHECKS, **LONG_CHECKS}[name](run)
    except OSError as e:
        print(f"server-checks: a request failed: {e}", file=sys.stderr)
        return 2
    if a.save:
        with open(a.save, "w", encoding="utf-8") as f:
            json.dump({"model": server.model, "values": run.values}, f, indent=1, sort_keys=True)
    if a.against:
        with open(a.against, encoding="utf-8") as f:
            saved = json.load(f)["values"]
        shared = sorted(set(saved) & set(run.values))
        differ = [k for k in shared if saved[k] != run.values[k]]
        run.verdict("against", bool(shared) and not differ, f"{len(shared) - len(differ)} / {len(shared)} cases equal {a.against}" + (f"; different: {' '.join(differ[:12])}" if differ else ""))
    print(f"server-checks: {len(names)} check(s), {len(set(run.failed))} failed" + (f" ({' '.join(dict.fromkeys(run.failed))})" if run.failed else ""), flush=True)
    return 1 if run.failed else 0


if __name__ == "__main__":
    sys.exit(main())
