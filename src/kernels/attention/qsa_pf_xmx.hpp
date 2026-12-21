// Xenithium · the QSA prefill attention on integer XMX (qsa_pf_xmx.cpp): int8-v4 KV at 8 q heads per kv head, and the
// split by tokens (int8 or int8-v4 KV, 12 q heads per kv head).
// qsa.cpp's qsa_rows routes the prefill's tiling here (kQsaPfTiles, no tree) when
// QsaRowsScratch::prefill_attn is xmx; the decode keeps its own instance and bits. A work-group walks a row's whole
// selection and ends it as the SIMD form's merge does (o / l rotated back, bf16, gated): no partials, no merge launch.
#pragma once

#include <cstdint>

#include <sycl/sycl.hpp>

#include "xenithium/kernels/attention/qsa.hpp"

namespace xenithium::kernels {

// rows: the batch's rows; hkv: kv heads on this card; aq: q heads on this card (q rows' stride, hkv x 8); rec / rstride /
// seg_rows: the rows' positions and slots (rows.hpp seg_row); qrows: [rows][aq][256] (rotated, as the K codes); sel /
// sel_n: the rows' selected blocks; qcodes: [rows][hkv][kQsaPfXmxQcodeBytes] scratch (QsaRowsScratch::xmx_qcodes); y / ldy:
// the rows' qkv projection (fp32, head h's gate at y[r ldy + 512 h + 256 ..]); out: [rows][aq][256] the gated attention
// (o_proj's input). Launches q's codes, then the attention, in order on q.
sycl::event qsa_attn_pf_xmx(sycl::queue &q, int rows, int hkv, int aq, const QsaCache &c, const int32_t *rec, int rstride, int seg_rows,
                            const qsa_bf16 *qrows, const int32_t *sel, const int32_t *sel_n, uint8_t *qcodes, const float *y, int ldy, qsa_bf16 *out);

// The split by tokens (two cards per kv head, QsaShape::kv_ways() 2), int8 K and int8 or int4 V (kv: int8 or int8-v4),
// 12 q heads per kv head (qsa_pf_xmx_split_fits): a work-group per row over this card's half (side) of the row's
// selection; qrows [rows][12][256] (the pair's 6 + 6 q heads); the row's final states (o, max, sum) to pend (own heads)
// and the partner's inbox (pair, pair_parity), as attn's kWhole sends them (int8-v4: o in the rotated basis);
// pair_combine follows. No q codes' buffer (made in the work-group).
sycl::event qsa_attn_pf_xmx_split(sycl::queue &q, int rows, int side, QsaKv kv, const QsaCache &c, const int32_t *rec, int rstride, int seg_rows,
                                  const qsa_bf16 *qrows, const int32_t *sel, const int32_t *sel_n, float *pend, const QsaPairMail &pair, int pair_parity);

}  // namespace xenithium::kernels
