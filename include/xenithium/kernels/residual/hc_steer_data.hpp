// Xenithium · the plain records the activation-steering kernels (hc_steer.hpp) and the host that fills them
// (model/ocast.hpp) share. No SYCL.
#pragma once

#include <cstdint>

namespace xenithium::kernels {

inline constexpr int kSteerMaxGates = 8, kSteerMaxProtos = 8, kSteerMaxRank = 8;

// How a direction moves a stream h (d = scale * direction).
enum class SteerMode : int32_t {
  additive = 0,         // h + d
  norm_preserving = 1,  // h + d, back to |h|
  clamped = 2,          // the part of d that brings the projection on d up to a target, back to |h|
  geodesic = 3,         // h rotated towards d until cos(h, d) = the target, |d| < 1 = that share of the angle
  low_rank = 4,         // sum of r output directions, each gated by tanh(cos(h, its input direction) + bias), back to |h|
};

// One decode row's steering, written by the host per step. expert < 0 and gate_scale 0: the row is left as it is.
struct SteerRow {
  int32_t expert = -1;
  float exp_scale = 0.f;
  float gate_scale = 0.f;
  int32_t phase = 0;    // 2 the first thinking tokens, 3 thinking, 4 the answer; 0 = not steered
  int32_t parent = -1;  // the step row this one follows; -1: the sequence's committed state, in I / e
  float I[kSteerMaxGates] = {}, e[kSteerMaxGates] = {};
};

// A gate's constants (SteerGates::cfg).
struct SteerGateCfg {
  float tau_lo = 0.5f, tau_hi = 0.8f, scale = 1.f, sign = 1.f;
  int32_t phase_mask = 7;  // bit p - 2 = phase p
  float kp = 1.f, ki = 0.f, kd = 0.f, gamma = 0.f, i_max = 0.f;
};

// What a gate read on a row: for the host's committed state and its loop detector.
struct SteerGateOut {
  float score = 0.f;    // the gate's cosine before its ramp
  float energy0 = 0.f;  // |h - mu|^2 of stream 0
  float I = 0.f, e = 0.f;  // the controller's state after the row
};

// Added to one token's logit on a row before the pick; token < 0: nothing.
struct SteerRowBias {
  int32_t token = -1;
  float add = 0.f;
};

// How an expert or a gate moves the streams of one layer.
struct SteerMove {
  SteerMode mode = SteerMode::additive;
  float target = 0.f;   // low_rank: the step size; clamped / geodesic: the target cosine or projection
  int32_t is_cos = 0;
  int32_t active = 0;
};

}  // namespace xenithium::kernels
