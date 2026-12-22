// The draft fit (DFlashOptions::fit, --drafter-fit): how likely the target draws each of a block row's 16 candidates, as
// a logistic model of what the drafter knows, fitted on served passes whose every draft was verified. For candidate b of
// a row, with the logit l_b, the selector's pair term t_b and the request's temperature T (0 = greedy):
//   u_b    = joint x log softmax(l + t)_b + alone x log softmax(l)_b + draw x T x g_b          (g: util/gumbel.hpp)
//   u_none = one + place x j + entropy x H + peak x max log softmax(l + t) + first x (j == 0)
// and P(b) = softmax(u_0 .. u_15, u_none)_b, where j counts the drafts from 0, H is the entropy of softmax(l + t) and
// "none" is a token outside the 16. In logit units one set of weights holds from greedy to T 1. The drafter's own
// probability says little about a match once the target samples (it knows neither the target's top-p set nor the draw),
// and the likeliest candidate is not the argmax of (l + t) / T + g: the pair term and the draw count for less.
// pick() turns that argmax into df_select's record (one scale, one weight); probability() is the chance of a pick given
// that the drafts before it hold, whose running product says what a verified row is worth. Only which rows are
// verified changes, never a token.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "xenithium/kernels/head/head.hpp"  // DraftNoiseRec
#include "xenithium/util/gumbel.hpp"

namespace xenithium::arch {

struct DraftFit {
  float joint, alone, draw;                // the candidates' weights
  float one, place, entropy, peak, first;  // none's

  static constexpr int kCands = 16;

  // df_select's record of a request whose own is rec (key, pos, 1 / T; inv_t 0 = greedy): its argmax is u's.
  kernels::DraftNoiseRec pick(kernels::DraftNoiseRec rec) const {
    rec.pair = joint / (joint + alone);
    rec.inv_t *= (joint + alone) / draw;
    return rec;
  }

  // P(the target draws candidate `at` | the drafts before it hold). logit[16]: l; score[16]: l + t; tok[16]: the token
  // ids; j: the draft's place from 0; rec: the request's own record (not pick()'s).
  float probability(const float *logit, const float *score, const int32_t *tok, int j, const kernels::DraftNoiseRec &rec, int at) const {
    float ms = score[0], ml = logit[0];
    for (int b = 1; b < kCands; ++b) ms = std::max(ms, score[b]), ml = std::max(ml, logit[b]);
    float ss = 0, sl = 0, ent = 0;
    for (int b = 0; b < kCands; ++b) {
      const float d = score[b] - ms, e = std::exp(d);
      ss += e, ent -= e * d;
      sl += std::exp(logit[b] - ml);
    }
    const float ls = std::log(ss), ll = std::log(sl);  // log softmax(l + t)_b = score[b] - ms - ls
    const float none = one + place * static_cast<float>(j) + entropy * (ent / ss + ls) - peak * ls + (j == 0 ? first : 0.f);
    const float g = rec.inv_t > 0 ? draw / rec.inv_t : 0.f;
    float u[kCands], top = none;
    for (int b = 0; b < kCands; ++b) {
      u[b] = joint * (score[b] - ms - ls) + alone * (logit[b] - ml - ll);
      if (g > 0) u[b] += g * util::gumbel(rec.key, rec.pos + static_cast<uint64_t>(j), tok[b]);
      top = std::max(top, u[b]);
    }
    float sum = std::exp(none - top);
    for (int b = 0; b < kCands; ++b) sum += std::exp(u[b] - top);
    return std::exp(u[at] - top) / sum;
  }
};

// Qwen4-35B-A3B-DFlash2: 40,000 passes of the bench's decode prompts at T 0, 0.3, 0.7 and 1 (top-p 0.95, top-k 20). On
// as many held-out passes a lone stream's tokens per ms rise by 2.1 / 2.7 / 3.4 / 5.1 % with a cut of 0.16.
inline constexpr DraftFit kDraftFitQwen4 = {
    .joint = 0.731f, .alone = 0.252f, .draw = 0.451f, .one = -4.49f, .place = 0.039f, .entropy = 2.421f, .peak = 1.087f, .first = -0.506f};

// the fit known for a target's DFlash 2 drafter (null: none was made)
inline const DraftFit *draft_fit_for(int target_hidden, int target_layers) {
  return target_hidden == 2048 && target_layers == 40 ? &kDraftFitQwen4 : nullptr;
}

}  // namespace xenithium::arch
