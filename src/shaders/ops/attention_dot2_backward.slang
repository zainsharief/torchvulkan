module attention_dot2_backward;

__exported import core.dtype;
import helpers.attention;
import helpers.dot2;

// float16 attention backward on packed dot products (v_dot2_f32_f16 on AMD), head size 64 or 128, no bias, optionally
// causal, from the forward's logsumexp and delta = rowsum(dO O). MODE 1 (dK, dV): a workgroup owns 32 keys of a key head
// and streams the rows of its query heads 16 at a time. MODE 2 (dQ): a workgroup owns 32 query rows and streams the keys
// 16 at a time. For each streamed block: S = own . stream and dP = own' . stream' over D pairs (KV: K Qᵀ and V dOᵀ;
// Q: Q Kᵀ and dO Vᵀ), P = exp(S scale - lse), dS = P (dP - delta), then P and dS, rounded to float16 pairs along the
// streamed axis, times the streamed block in pairs along it: dV += Pᵀ dO, dK += dSᵀ Q (KV) or dQ += dS K (Q).
//
// Thread t = 8 ty + tx owns items 2 ty, 2 ty + 1 of the 32 and streamed items 2 tx, 2 tx + 1 of a block's scores, and
// output columns tx * 4 + 32 (j / 4) + j % 4 (j < D / 8). Shared memory: the own items as rows of D pairs (fixed), the
// streamed block as rows of D pairs for the scores, so a thread reads 4 D pairs of an item at once, and then, in the
// same space, as [item pair][D] for the products; P and dS as [item pair][own item]. The inputs are contiguous
// [B, H, rows, D]; rows past the end read the last row and get no weight. Arrays and loops are sized for D_MAX with the
// head size as a guard (see attention_dot2.slang).

[[vk::constant_id(0)]] const uint GROUP = 1;
[[vk::constant_id(1)]] const uint HEAD = 128;
[[vk::constant_id(2)]] const uint MODE = 1;
// keys past the row get no weight (top-left aligned, as the other kernels); blocks no own item sees are skipped
[[vk::constant_id(3)]] const uint CAUSAL = 0;

static const uint D_MAX = 128;
static const uint D = HEAD;
static const uint DP = D / 2;
static const uint OWN = 32;
static const uint BLK = 16; // streamed items per block
static const uint WGT = 128;
static const uint OC_MAX = D_MAX / 8; // output columns per thread
static const uint OWN_ITEMS_MAX = OWN * (D_MAX / 8) / WGT; // 8-half runs per thread
static const uint OWN_ITEMS = OWN * (D / 8) / WGT;
static const uint RUNS = D / 8; // 8-half runs per row
// rows padded by 4 words: 16-byte aligned, and rows read together land on different banks
static const uint ROW_DP = DP + 4;
static const uint ROW_OWN = OWN + 4;
static const uint ROW_D = D + 4;
static const uint OWN_WORDS = OWN * (D_MAX / 2 + 4);
static const uint BLK_WORDS = BLK * (D_MAX / 2 + 4) > (BLK / 2) * (D_MAX + 4) ? BLK * (D_MAX / 2 + 4) : (BLK / 2) * (D_MAX + 4);
static const uint PS_WORDS = (BLK / 2) * ROW_OWN;

static groupshared uint4 sOwnA[OWN_WORDS / 4]; // KV: K, Q: Q
static groupshared uint4 sOwnB[OWN_WORDS / 4]; // KV: V, Q: dO
static groupshared uint4 sBlkA[BLK_WORDS / 4]; // KV: Q, Q: K (rows, then item pairs)
static groupshared uint4 sBlkB[BLK_WORDS / 4]; // KV: dO, Q: V (rows; KV: then item pairs)
static groupshared uint4 sP[PS_WORDS / 4];
static groupshared uint4 sDS[PS_WORDS / 4];

uint4 packPairs(uint2 r0, uint2 r1)
{
    return uint4((r0.x & 0xffffu) | (r1.x << 16), (r0.x >> 16) | (r1.x & 0xffff0000u),
                 (r0.y & 0xffffu) | (r1.y << 16), (r0.y >> 16) | (r1.y & 0xffff0000u));
}

uint packHalf2(float a, float b)
{
    return halfBitsFromFloat(a) | (halfBitsFromFloat(b) << 16);
}

// 8 halves of a row, as 4 D pairs
uint4 loadRun(uint64_t base, uint row, uint run)
{
    return loadAligned<16>((uint4*)(base + (uint64_t(row) * D + run * 8) * 2));
}

// a run of 4 D pairs into its row
void stashRow(bool own, bool a, uint item, uint run, uint4 x)
{
    uint i = item * (ROW_DP / 4) + run;
    if (own) { if (a) sOwnA[i] = x; else sOwnB[i] = x; }
    else { if (a) sBlkA[i] = x; else sBlkB[i] = x; }
}

uint2 readPS(bool ds, uint index)
{
    uint4 x = ds ? sDS[index / 4] : sP[index / 4];
    return (index % 4) == 0 ? x.xy : x.zw;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void attention_dot2_backward_main<T : ITorchVulkan>( // built for float16 only
    uint3 li : SV_GroupThreadID,
    uint3 wg : SV_GroupID,
    uniform AttentionBackwardPushConstants pcs)
{
    attentionDot2Backward<Dot2Valve>(li, wg, pcs);
}

// without VK_VALVE_shader_mixed_float_dot_product: the same kernel, its pair products in plain float math
[shader("compute")]
[numthreads(128, 1, 1)]
void attention_dot2_plain_backward_main<T : ITorchVulkan>(
    uint3 li : SV_GroupThreadID,
    uint3 wg : SV_GroupID,
    uniform AttentionBackwardPushConstants pcs)
{
    attentionDot2Backward<Dot2Plain>(li, wg, pcs);
}

void attentionDot2Backward<P : IDot2>(uint3 li, uint3 wg, AttentionBackwardPushConstants pcs)
{
    const bool KV = MODE == 1;
    uint t = li.x;
    uint tx = t % 8;
    uint ty = t / 8;
    uint b = wg.z;
    uint L = pcs.L;
    uint S = pcs.S;
    uint hq = pcs.heads;
    uint hk = hq / GROUP;
    // KV: wg.y is the key head and the query heads kvh * GROUP .. + GROUP - 1 are streamed; Q: wg.y is the query head
    uint head = wg.y;
    uint own0 = wg.x * OWN;
    uint own_len = KV ? S : L;
    uint blk_len = KV ? L : S;
    const float LOG2E = 1.4426950408889634;
    float scale_log2 = pcs.scale * LOG2E;

    uint64_t k_base = pcs.k + uint64_t((b * hk + (KV ? head : head / GROUP)) * S) * D * 2;
    uint64_t v_base = pcs.v + uint64_t((b * hk + (KV ? head : head / GROUP)) * S) * D * 2;

    // the own items, fixed: KV K and V, Q Q and dO
    {
        uint64_t a_base = KV ? k_base : pcs.q + uint64_t((b * hq + head) * L) * D * 2;
        uint64_t b_base = KV ? v_base : pcs.grad_out + uint64_t((b * hq + head) * L) * D * 2;
        [ForceUnroll] for (uint p = 0; p < OWN_ITEMS_MAX; p++)
        {
            uint item = t + p * WGT;
            if (p < OWN_ITEMS)
            {
                uint row = min(own0 + item % OWN, own_len - 1);
                stashRow(true, true, item % OWN, item / OWN, loadRun(a_base, row, item / OWN));
                stashRow(true, false, item % OWN, item / OWN, loadRun(b_base, row, item / OWN));
            }
        }
    }

    float acc1[2][OC_MAX]; // KV: dV, Q: dQ
    float acc2[2][OC_MAX]; // KV: dK
    [ForceUnroll] for (uint o = 0; o < 2; o++)
    {
        [ForceUnroll] for (uint j = 0; j < OC_MAX; j++) { acc1[o][j] = 0.0; acc2[o][j] = 0.0; }
    }

    // Q mode: lse and delta of the own rows, fixed
    float own_lse[2], own_delta[2];
    if (!KV)
    {
        [ForceUnroll] for (uint o = 0; o < 2; o++)
        {
            uint row = min(own0 + 2 * ty + o, L - 1);
            own_lse[o] = ((float*)pcs.lse)[(b * hq + head) * L + row] * LOG2E;
            own_delta[o] = ((float*)pcs.delta)[(b * hq + head) * L + row];
        }
    }

    // a block's loads: item i < BLK / 2 * RUNS covers item pair i / RUNS, run i % RUNS, as its two rows
    bool loader = t < (BLK / 2) * RUNS;
    uint lp = t / RUNS;
    uint lrun = t % RUNS;
    // with CAUSAL, rows before the first own key see none of them (KV), and keys past the last own row are seen by none
    // of them (Q)
    uint first_blk = (CAUSAL == 1 && KV) ? own0 / BLK : 0;
    uint stream_end = (CAUSAL == 1 && !KV) ? min(blk_len, own0 + OWN) : blk_len;
    uint blocks = (stream_end + BLK - 1) / BLK;
    uint passes = KV ? GROUP : 1;
    for (uint g = 0; g < passes; g++)
    {
        uint qh = KV ? head * GROUP + g : head;
        uint64_t q_base = pcs.q + uint64_t((b * hq + qh) * L) * D * 2;
        uint64_t o_base = pcs.grad_out + uint64_t((b * hq + qh) * L) * D * 2;
        uint64_t blk_a = KV ? q_base : k_base;
        uint64_t blk_b = KV ? o_base : v_base;
        uint stats = (b * hq + qh) * L;

        uint4 ra0 = uint4(0), ra1 = uint4(0), rb0 = uint4(0), rb1 = uint4(0);
        if (loader)
        {
            uint f0 = first_blk * BLK;
            ra0 = loadRun(blk_a, min(f0 + 2 * lp, blk_len - 1), lrun);
            ra1 = loadRun(blk_a, min(f0 + 2 * lp + 1, blk_len - 1), lrun);
            rb0 = loadRun(blk_b, min(f0 + 2 * lp, blk_len - 1), lrun);
            rb1 = loadRun(blk_b, min(f0 + 2 * lp + 1, blk_len - 1), lrun);
        }

        for (uint blk = first_blk; blk < blocks; blk++)
        {
            uint c0 = blk * BLK;
            GroupMemoryBarrierWithGroupSync(); // the previous block's item pairs are no longer read
            if (loader)
            {
                stashRow(false, true, 2 * lp, lrun, ra0);
                stashRow(false, true, 2 * lp + 1, lrun, ra1);
                stashRow(false, false, 2 * lp, lrun, rb0);
                stashRow(false, false, 2 * lp + 1, lrun, rb1);
            }
            GroupMemoryBarrierWithGroupSync();

            // S and dP for own items 2 ty + o and streamed items 2 tx + e
            float s[2][2], dp[2][2];
            [ForceUnroll] for (uint o = 0; o < 2; o++)
            {
                [ForceUnroll] for (uint e = 0; e < 2; e++) { s[o][e] = 0.0; dp[o][e] = 0.0; }
            }
            // 4 D pairs of each item per read; as indices a base plus a run, so one running address per row
            uint own_row = (2 * ty) * (ROW_DP / 4);
            uint blk_row = (2 * tx) * (ROW_DP / 4);
            [loop] for (uint r = 0; r < DP / 4; r++)
            {
                uint4 oa[2], ob[2], ba[2], bb[2];
                [ForceUnroll] for (uint u = 0; u < 2; u++)
                {
                    oa[u] = sOwnA[own_row + u * (ROW_DP / 4) + r];
                    ob[u] = sOwnB[own_row + u * (ROW_DP / 4) + r];
                    ba[u] = sBlkA[blk_row + u * (ROW_DP / 4) + r];
                    bb[u] = sBlkB[blk_row + u * (ROW_DP / 4) + r];
                }
                [ForceUnroll] for (uint q = 0; q < 4; q++)
                {
                    [ForceUnroll] for (uint o = 0; o < 2; o++)
                    {
                        [ForceUnroll] for (uint e = 0; e < 2; e++)
                        {
                            s[o][e] = P.acc(oa[o][q], ba[e][q], s[o][e]);
                            dp[o][e] = P.acc(ob[o][q], bb[e][q], dp[o][e]);
                        }
                    }
                }
            }

            // P and dS; the row's lse and delta are the streamed item's (KV) or the own item's (Q)
            float blk_lse[2], blk_delta[2];
            if (KV)
            {
                [ForceUnroll] for (uint e = 0; e < 2; e++)
                {
                    uint row = min(c0 + 2 * tx + e, L - 1);
                    blk_lse[e] = ((float*)pcs.lse)[stats + row] * LOG2E;
                    blk_delta[e] = ((float*)pcs.delta)[stats + row];
                }
            }
            uint pw[2], dsw[2];
            [ForceUnroll] for (uint o = 0; o < 2; o++)
            {
                float pv[2], dv[2];
                [ForceUnroll] for (uint e = 0; e < 2; e++)
                {
                    uint item = c0 + 2 * tx + e;
                    float lse = KV ? blk_lse[e] : own_lse[o];
                    float delta = KV ? blk_delta[e] : own_delta[o];
                    uint key = KV ? own0 + 2 * ty + o : item;
                    uint row = KV ? item : own0 + 2 * ty + o;
                    bool seen = item < blk_len && (CAUSAL == 0 || key <= row);
                    pv[e] = seen ? exp2(s[o][e] * scale_log2 - lse) : 0.0;
                    dv[e] = pv[e] * (dp[o][e] - delta);
                }
                pw[o] = packHalf2(pv[0], pv[1]);
                dsw[o] = packHalf2(dv[0], dv[1]);
            }
            GroupMemoryBarrierWithGroupSync(); // the D-pair block is no longer read

            // P and dS as [streamed pair][own item]; the block as [item pair][D]
            {
                uint word = tx * ROW_OWN + 2 * ty;
                sP[word / 4][word % 4] = pw[0];
                sP[(word + 1) / 4][(word + 1) % 4] = pw[1];
                sDS[word / 4][word % 4] = dsw[0];
                sDS[(word + 1) / 4][(word + 1) % 4] = dsw[1];
            }
            if (loader)
            {
                uint base = (lp * ROW_D + lrun * 8) / 4;
                if (KV)
                {
                    // KV: Q (for dK) and dO (for dV); Q mode: K (for dQ)
                    sBlkA[base] = packPairs(ra0.xy, ra1.xy);
                    sBlkA[base + 1] = packPairs(ra0.zw, ra1.zw);
                    sBlkB[base] = packPairs(rb0.xy, rb1.xy);
                    sBlkB[base + 1] = packPairs(rb0.zw, rb1.zw);
                }
                else
                {
                    sBlkA[base] = packPairs(ra0.xy, ra1.xy);
                    sBlkA[base + 1] = packPairs(ra0.zw, ra1.zw);
                }
            }
            GroupMemoryBarrierWithGroupSync();

            // the next block into registers while this one is multiplied
            if (loader && blk + 1 < blocks)
            {
                uint n0 = c0 + BLK;
                ra0 = loadRun(blk_a, min(n0 + 2 * lp, blk_len - 1), lrun);
                ra1 = loadRun(blk_a, min(n0 + 2 * lp + 1, blk_len - 1), lrun);
                rb0 = loadRun(blk_b, min(n0 + 2 * lp, blk_len - 1), lrun);
                rb1 = loadRun(blk_b, min(n0 + 2 * lp + 1, blk_len - 1), lrun);
            }

            [loop] for (uint sp = 0; sp < BLK / 2; sp++)
            {
                uint2 p2 = readPS(false, sp * ROW_OWN + 2 * ty);
                uint2 d2 = readPS(true, sp * ROW_OWN + 2 * ty);
                uint ya[OC_MAX], yb[OC_MAX];
                [ForceUnroll] for (uint jj = 0; jj < OC_MAX / 4; jj++)
                {
                    if (jj < D / 32)
                    {
                        uint4 xa = sBlkA[sp * (ROW_D / 4) + tx + 8 * jj];
                        ya[4 * jj] = xa.x; ya[4 * jj + 1] = xa.y; ya[4 * jj + 2] = xa.z; ya[4 * jj + 3] = xa.w;
                        if (KV)
                        {
                            uint4 xb = sBlkB[sp * (ROW_D / 4) + tx + 8 * jj];
                            yb[4 * jj] = xb.x; yb[4 * jj + 1] = xb.y; yb[4 * jj + 2] = xb.z; yb[4 * jj + 3] = xb.w;
                        }
                    }
                }
                [ForceUnroll] for (uint o = 0; o < 2; o++)
                {
                    [ForceUnroll] for (uint j = 0; j < OC_MAX; j++)
                    {
                        if (j < D / 8)
                        {
                            if (KV)
                            {
                                acc1[o][j] = P.acc(p2[o], yb[j], acc1[o][j]); // dV += Pᵀ dO
                                acc2[o][j] = P.acc(d2[o], ya[j], acc2[o][j]); // dK += dSᵀ Q
                            }
                            else
                            {
                                acc1[o][j] = P.acc(d2[o], ya[j], acc1[o][j]); // dQ += dS K
                            }
                        }
                    }
                }
            }
        }
    }

    // KV: grad_a = dK (scaled), grad_b = dV; Q: grad_a = dQ (scaled)
    uint out_head = KV ? (b * hk + head) : (b * hq + head);
    [ForceUnroll] for (uint o = 0; o < 2; o++)
    {
        uint row = own0 + 2 * ty + o;
        if (row >= own_len) continue;
        uint64_t row_off = (uint64_t(out_head) * own_len + row) * D * 2;
        [ForceUnroll] for (uint jj = 0; jj < OC_MAX / 4; jj++)
        {
            if (jj >= D / 32) continue;
            uint64_t col = uint64_t(tx * 4 + 32 * jj) * 2;
            if (KV)
            {
                *(uint2*)(pcs.grad_a + row_off + col) = uint2(
                    packHalf2(acc2[o][4 * jj] * pcs.scale, acc2[o][4 * jj + 1] * pcs.scale),
                    packHalf2(acc2[o][4 * jj + 2] * pcs.scale, acc2[o][4 * jj + 3] * pcs.scale));
                *(uint2*)(pcs.grad_b + row_off + col) = uint2(
                    packHalf2(acc1[o][4 * jj], acc1[o][4 * jj + 1]), packHalf2(acc1[o][4 * jj + 2], acc1[o][4 * jj + 3]));
            }
            else
            {
                *(uint2*)(pcs.grad_a + row_off + col) = uint2(
                    packHalf2(acc1[o][4 * jj] * pcs.scale, acc1[o][4 * jj + 1] * pcs.scale),
                    packHalf2(acc1[o][4 * jj + 2] * pcs.scale, acc1[o][4 * jj + 3] * pcs.scale));
            }
        }
    }
}
