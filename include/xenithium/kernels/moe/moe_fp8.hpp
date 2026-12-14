// Xenithium · the routed experts as FP8 E4M3 with 128 x 128 block scales (MoeShape::fp8), W8A16: every code is widened to
// bf16 exactly inside the DPAS tile (tile/fp8_tile.hpp, which yields w x 2^-8), each 128-k group's fp32 sum takes its
// block's scale x 2^8, and the gate / up / h / y rounding points are the int4 path's (moe.hpp): g, u, h bf16, y fp32
// (decode, bf16 under MoeShape::down_bf16) or bf16 (moe_rows). The blob is fp8_experts.hpp's per-card TP layout.
//
// moe_decode and moe_rows call these for the routed slots when MoeShape::fp8; routing, the shared expert, the combine
// and the wires are the int4 path's launches. 8-row DPAS blocks (a slot's / segment's / block's rows packed in ascending
// order, the tail repeating the last row, never stored), no row tiers, no W4A8, no rotation. moe_rows runs the block
// kernels when the caller gives the block list, else the segment ones. Host reference: fp8_gate_up_ref / fp8_down_ref
// (fp8_experts.hpp).
#pragma once

#include <cstddef>
#include <sycl/sycl.hpp>

#include "xenithium/kernels/moe/fp8_experts.hpp"
#include "xenithium/kernels/moe/moe.hpp"
#include "xenithium/kernels/moe/moe_rows.hpp"

namespace xenithium::kernels {

// fp8_expert_layout's sections for a card's span as the MoeWeights::blob offsets (stride: its blob stride, optional).
MoeBlobLayout moe_fp8_blob(int hidden, int inter, util::CardSpan span, size_t *stride = nullptr);

// Decode: gate_up of routed slots [0, live) of the route record -> sc.h ([slot x shape + row][max(inter, shared_inter)]),
// h = bf16(silu(bf16 g) bf16 u); ksplit work-items per tile share k (1, 2, 4 or 8; parts summed in order).
sycl::event moe_fp8_gate_up(sycl::queue &q, const MoeShape &s, int shape, int live, const moe_bf16 *x, const MoeWeights &w, const MoeScratch &sc,
                            int ksplit = 8);
// Decode: down of routed slots [0, live) -> sc.partial ([slot x shape + row][hidden] fp32: this card's k part of y_e).
sycl::event moe_fp8_down(sycl::queue &q, const MoeShape &s, int shape, int live, const MoeWeights &w, const MoeScratch &sc);

// moe_rows: gate_up of the segments -> sc.h ([list row][inter_local]); down -> sc.y ([list row][hidden], bf16).
sycl::event moe_rows_fp8_gate_up(sycl::queue &q, const MoeShape &s, int max_segs, const moe_bf16 *x, const MoeWeights &w, const MoeRowsScratch &sc);
sycl::event moe_rows_fp8_down(sycl::queue &q, const MoeShape &s, int max_segs, const MoeWeights &w, const MoeRowsScratch &sc);

// moe_rows with the block list (MoeRowsScratch::blk): the same outputs with the same bits, a work-group per block of
// <= kMoeBlkRows list rows of one expert, each FP8 tile loaded and widened once per block (moe_rows_fp8_blk.cpp).
// moe_rows_fp8_blk_shape: this card's columns are 16 or 32 tiles in whole 128-k scale groups, hidden a multiple of 256.
[[nodiscard]] bool moe_rows_fp8_blk_shape(const MoeShape &s);
sycl::event moe_rows_fp8_gate_up_blk(sycl::queue &q, const MoeShape &s, int max_blks, const moe_bf16 *x, const MoeWeights &w, const MoeRowsScratch &sc);
sycl::event moe_rows_fp8_down_blk(sycl::queue &q, const MoeShape &s, int max_blks, const MoeWeights &w, const MoeRowsScratch &sc);

}  // namespace xenithium::kernels
