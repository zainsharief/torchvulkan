module attention_dot2;

__exported import core.dtype;
import helpers.attention;
import helpers.dot2;

// float16 attention forward on packed dot products (v_dot2_f32_f16 on AMD), head size 64 or 128 (HEAD), no bias,
// optionally causal. One workgroup of 128 threads takes 64 query rows of one head and walks the keys in blocks of BC:
// S = Q Kᵀ over D / 2 pairs of D, an online softmax in the exp2 domain, O += P V over BC / 2 pairs of keys.
//
// Thread t = 8 ty + tx owns query rows 4 ty .. 4 ty + 3, key columns tx * 4 + 32 (j / 4) + j % 4 (j < SC) of S and
// output columns tx * 4 + 32 (j / 4) + j % 4 (j < D / 8) of O: a row's 8 owners are adjacent lanes of one subgroup, and
// the rescale of O stays in the thread. Shared memory holds half pairs: Q and K as [D pair][row | key], V as
// [key pair][dim], P as [key pair][row]. V is loaded into registers while S is computed and the next K block while P V
// is; V then replaces K in shared memory. Rows and keys past L and S read the last one; keys past S get no weight, nor
// with CAUSAL keys past the row (top-left aligned, as the other kernels), and key blocks past the workgroup's last row
// are skipped. The host checks that q, k and v rows are 16-byte aligned with a contiguous last dim, and allocates out.
// Arrays and shared memory are sized for D_MAX and loops bounded by it, with the head size as a guard: indexed under a
// spec-constant bound, AMD's Windows compiler keeps arrays in scratch memory.

[[vk::constant_id(0)]] const uint GROUP = 1;
[[vk::constant_id(1)]] const uint HEAD = 128;
[[vk::constant_id(2)]] const uint CAUSAL = 0;
[[vk::constant_id(3)]] const uint MODE = 0; // backward: 1 for dK and dV, 2 for dQ

static const uint D_MAX = 128;
static const uint D = HEAD;
static const uint DP = D / 2;
static const uint BR = 64;
static const uint BC = 32; // keys per block: 64 would need more than the 32 KB of shared memory AMD's drivers allow
static const uint KP = BC / 2;
static const uint SC = BC / 8; // keys per thread
static const uint WGT = 128;
static const uint OC_MAX = D_MAX / 8; // output columns per thread
static const uint Q_ITEMS_MAX = BR * (D_MAX / 8) / WGT; // 8-half runs per thread
static const uint K_ITEMS_MAX = BC * (D_MAX / 8) / WGT;
static const uint V_ITEMS_MAX = KP * (D_MAX / 4) / WGT; // 4 dims of a key pair per item
static const uint Q_ITEMS = BR * (D / 8) / WGT;
static const uint K_ITEMS = BC * (D / 8) / WGT;
static const uint V_ITEMS = KP * (D / 4) / WGT;
static const uint V_RUNS = D / 4; // V items per key pair
// pair rows padded by 4 words: 16-byte aligned, and the transposing stores spread over the banks
static const uint ROWQ = BR + 4;
static const uint ROWK = BC + 4;
static const uint ROWV = D + 4;
static const uint ROWP = BR + 4;
static const uint KV_WORDS = (D_MAX / 2) * ROWK > KP * (D_MAX + 4) ? (D_MAX / 2) * ROWK : KP * (D_MAX + 4);

static groupshared uint4 sQ[(D_MAX / 2) * ROWQ / 4];
static groupshared uint4 sKV[KV_WORDS / 4]; // K, then V
static groupshared uint4 sP[KP * ROWP / 4];

// AMD truncates to float16: with the significand already rounded to 11 bits, its conversion is exact down to float16's
// subnormals, for less than halfFromFloat
half roundedHalf(float x) { return half(asfloat((asuint(x) + 0x1000) & 0xffffe000)); }

// two halves rounded to nearest, as every float16 store is (the conversion's own rounding is the driver's)
uint packHalf2(float a, float b)
{
    return halfBitsFromFloat(a) | (halfBitsFromFloat(b) << 16);
}

uint4 packPairs(uint2 r0, uint2 r1)
{
    return uint4((r0.x & 0xffffu) | (r1.x << 16), (r0.x >> 16) | (r1.x & 0xffff0000u),
                 (r0.y & 0xffffu) | (r1.y << 16), (r0.y >> 16) | (r1.y & 0xffff0000u));
}

// halves 8 run .. 8 run + 7 of a row, as 4 D pairs
uint4 loadRun(uint64_t base, uint row_stride, uint row, uint run)
{
    return loadAligned<16>((uint4*)(base + (uint64_t(row) * row_stride + run * 8) * 2));
}

void stashQ(uint row, uint run, uint4 x)
{
    [ForceUnroll] for (uint q = 0; q < 4; q++)
    {
        uint word = (run * 4 + q) * ROWQ + row;
        sQ[word / 4][word % 4] = x[q];
    }
}

void stashK(uint key, uint run, uint4 x)
{
    [ForceUnroll] for (uint q = 0; q < 4; q++)
    {
        uint word = (run * 4 + q) * ROWK + key;
        sKV[word / 4][word % 4] = x[q];
    }
}

// a constant xor mask lets the compiler move lanes within the subgroup's rows instead of through shared memory
float shuffleXor(float x, uint mask)
{
    return spirv_asm {
        OpCapability GroupNonUniformShuffle;
        result:$$float = OpGroupNonUniformShuffleXor Subgroup $x $mask;
    };
}

float rowMax8(float x)
{
    x = max(x, shuffleXor(x, 1));
    x = max(x, shuffleXor(x, 2));
    return max(x, shuffleXor(x, 4));
}

float rowSum8(float x)
{
    x += shuffleXor(x, 1);
    x += shuffleXor(x, 2);
    return x + shuffleXor(x, 4);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void attention_dot2_main<T : ITorchVulkan>( // built for float16 only
    uint3 li : SV_GroupThreadID,
    uint3 wg : SV_GroupID,
    uniform AttentionPushConstants pcs)
{
    attentionDot2<Dot2Valve>(li, wg, pcs);
}

// without VK_VALVE_shader_mixed_float_dot_product: the same kernel, its pair products in plain float math
[shader("compute")]
[numthreads(128, 1, 1)]
void attention_dot2_plain_main<T : ITorchVulkan>(
    uint3 li : SV_GroupThreadID,
    uint3 wg : SV_GroupID,
    uniform AttentionPushConstants pcs)
{
    attentionDot2<Dot2Plain>(li, wg, pcs);
}

void attentionDot2<P : IDot2>(uint3 li, uint3 wg, AttentionPushConstants pcs)
{
    uint t = li.x;
    uint tx = t % 8;
    uint ty = t / 8;
    uint h = wg.y;
    uint b = wg.z;
    uint kvh = h / GROUP;
    uint L = pcs.L;
    uint row0 = firstRow(wg.x, BR, L, CAUSAL == 1);
    uint S = pcs.S;
    uint64_t q_base = pcs.q + uint64_t(b * pcs.q_batch + h * pcs.q_head) * 2;
    uint64_t k_base = pcs.k + uint64_t(b * pcs.k_batch + kvh * pcs.k_head) * 2;
    uint64_t v_base = pcs.v + uint64_t(b * pcs.v_batch + kvh * pcs.v_head) * 2;
    const float LOG2E = 1.4426950408889634;
    float scale_log2 = pcs.scale * LOG2E;

    // item i: row (or key) i % rows, run i / rows, so a subgroup's stores go to consecutive words
    [ForceUnroll] for (uint p = 0; p < Q_ITEMS_MAX; p++)
    {
        uint item = t + p * WGT;
        if (p < Q_ITEMS) stashQ(item % BR, item / BR, loadRun(q_base, pcs.q_row, min(row0 + item % BR, L - 1), item / BR));
    }
    [ForceUnroll] for (uint p = 0; p < K_ITEMS_MAX; p++)
    {
        uint item = t + p * WGT;
        if (p < K_ITEMS) stashK(item % BC, item / BC, loadRun(k_base, pcs.k_row, min(item % BC, S - 1), item / BC));
    }
    GroupMemoryBarrierWithGroupSync();

    float o[4][OC_MAX];
    float m[4], l[4];
    [ForceUnroll] for (uint i = 0; i < 4; i++)
    {
        [ForceUnroll] for (uint j = 0; j < OC_MAX; j++) o[i][j] = 0.0;
        m[i] = -1.0e30;
        l[i] = 0.0;
    }
    uint2 vr[2 * V_ITEMS_MAX];
    uint4 kr[K_ITEMS_MAX];
    [ForceUnroll] for (uint p = 0; p < K_ITEMS_MAX; p++) kr[p] = uint4(0);
    [ForceUnroll] for (uint p = 0; p < 2 * V_ITEMS_MAX; p++) vr[p] = uint2(0);

    uint kv_end = CAUSAL == 1 ? min(S, row0 + BR) : S;
    for (uint c0 = 0; c0 < kv_end; c0 += BC)
    {
        // V of this block into registers while the scores are computed: item i is key pair i / V_RUNS, dims
        // 4 (i % V_RUNS) .. +4
        [ForceUnroll] for (uint p = 0; p < V_ITEMS_MAX; p++)
        {
            uint item = t + p * WGT;
            uint key = c0 + 2 * (item / V_RUNS);
            uint64_t col = uint64_t((item % V_RUNS) * 4) * 2;
            if (p < V_ITEMS)
            {
                vr[2 * p] = loadAligned<8>((uint2*)(v_base + uint64_t(min(key, S - 1)) * pcs.v_row * 2 + col));
                vr[2 * p + 1] = loadAligned<8>((uint2*)(v_base + uint64_t(min(key + 1, S - 1)) * pcs.v_row * 2 + col));
            }
        }

        float s[4][SC];
        [ForceUnroll] for (uint i = 0; i < 4; i++)
        {
            [ForceUnroll] for (uint j = 0; j < SC; j++) s[i][j] = 0.0;
        }
        // two D pairs per iteration: their reads go out together
        [loop] for (uint dp = 0; dp < DP; dp += 2)
        {
            uint4 qa[2];
            uint kb[2][SC];
            [ForceUnroll] for (uint u = 0; u < 2; u++)
            {
                qa[u] = sQ[(dp + u) * (ROWQ / 4) + ty];
                [ForceUnroll] for (uint r = 0; r < SC / 4; r++)
                {
                    uint4 x = sKV[(dp + u) * (ROWK / 4) + tx + 8 * r];
                    kb[u][4 * r] = x.x; kb[u][4 * r + 1] = x.y; kb[u][4 * r + 2] = x.z; kb[u][4 * r + 3] = x.w;
                }
            }
            [ForceUnroll] for (uint u = 0; u < 2; u++)
            {
                [ForceUnroll] for (uint i = 0; i < 4; i++)
                {
                    [ForceUnroll] for (uint j = 0; j < SC; j++) s[i][j] = P.acc(qa[u][i], kb[u][j], s[i][j]);
                }
            }
        }

        // keys past S get no weight, nor with CAUSAL keys past the row
        [ForceUnroll] for (uint j = 0; j < SC; j++)
        {
            uint key = c0 + tx * 4 + 32 * (j / 4) + j % 4;
            [ForceUnroll] for (uint i = 0; i < 4; i++)
            {
                if (key >= S || (CAUSAL == 1 && key > row0 + 4 * ty + i)) s[i][j] = -1.0e30;
            }
        }

        // online softmax in the exp2 domain; this thread's keys come in pairs (0,1) (2,3) ...
        uint pw[4][SC / 2];
        [ForceUnroll] for (uint i = 0; i < 4; i++)
        {
            float mx = s[i][0];
            [ForceUnroll] for (uint j = 1; j < SC; j++) mx = max(mx, s[i][j]);
            float m_new = max(m[i], rowMax8(mx) * scale_log2);
            float alpha = exp2(m[i] - m_new);
            float pv[SC];
            // a masked key's -1e30 times a tiny scale is not far below the scores: its weight is 0 outright
            [ForceUnroll] for (uint j = 0; j < SC; j++) pv[j] = s[i][j] == -1.0e30 ? 0.0 : exp2(s[i][j] * scale_log2 - m_new);
            // the row sum adds P as rounded for P V
            float sum = 0.0;
            [ForceUnroll] for (uint q = 0; q < SC / 2; q++)
            {
                pw[i][q] = bit_cast<uint>(half2(roundedHalf(pv[2 * q]), roundedHalf(pv[2 * q + 1])));
                float2 r = float2(bit_cast<half2>(pw[i][q]));
                sum += r.x + r.y;
            }
            l[i] = l[i] * alpha + sum;
            m[i] = m_new;
            // once a row's maximum settles, alpha is 1: skip the rescale when no row of the subgroup moved
            if (WaveActiveAnyTrue(alpha != 1.0))
            {
                [ForceUnroll] for (uint j = 0; j < OC_MAX; j++)
                {
                    if (j < D / 8) o[i][j] *= alpha;
                }
            }
        }
        // key pair of this thread's pair q: keys tx * 4 + 32 (q / 2) + 2 (q % 2)
        [ForceUnroll] for (uint q = 0; q < SC / 2; q++)
        {
            uint kp = (q / 2) * 16 + 2 * tx + q % 2;
            sP[kp * (ROWP / 4) + ty] = uint4(pw[0][q], pw[1][q], pw[2][q], pw[3][q]);
        }
        GroupMemoryBarrierWithGroupSync(); // K is no longer read, P is written

        [ForceUnroll] for (uint p = 0; p < V_ITEMS_MAX; p++)
        {
            uint item = t + p * WGT;
            if (p < V_ITEMS) sKV[(item / V_RUNS) * (ROWV / 4) + item % V_RUNS] = packPairs(vr[2 * p], vr[2 * p + 1]);
        }
        GroupMemoryBarrierWithGroupSync();

        // the next K block into registers while P V is computed
        bool more = c0 + BC < kv_end;
        if (more)
        {
            [ForceUnroll] for (uint p = 0; p < K_ITEMS_MAX; p++)
            {
                uint item = t + p * WGT;
                if (p < K_ITEMS) kr[p] = loadRun(k_base, pcs.k_row, min(c0 + BC + item % BC, S - 1), item / BC);
            }
        }

        [loop] for (uint kp = 0; kp < KP; kp++)
        {
            uint4 pa = sP[kp * (ROWP / 4) + ty];
            uint vb[OC_MAX];
            [ForceUnroll] for (uint jj = 0; jj < OC_MAX / 4; jj++)
            {
                if (jj < D / 32)
                {
                    uint4 x = sKV[kp * (ROWV / 4) + tx + 8 * jj];
                    vb[4 * jj] = x.x; vb[4 * jj + 1] = x.y; vb[4 * jj + 2] = x.z; vb[4 * jj + 3] = x.w;
                }
            }
            [ForceUnroll] for (uint i = 0; i < 4; i++)
            {
                [ForceUnroll] for (uint j = 0; j < OC_MAX; j++)
                {
                    if (j < D / 8) o[i][j] = P.acc(pa[i], vb[j], o[i][j]);
                }
            }
        }
        GroupMemoryBarrierWithGroupSync(); // V and P are no longer read

        if (more)
        {
            [ForceUnroll] for (uint p = 0; p < K_ITEMS_MAX; p++)
            {
                uint item = t + p * WGT;
                if (p < K_ITEMS) stashK(item % BC, item / BC, kr[p]);
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }

    const float LN2 = 0.6931471805599453;
    [ForceUnroll] for (uint i = 0; i < 4; i++)
    {
        float total = rowSum8(l[i]);
        uint row = row0 + 4 * ty + i;
        if (row < L)
        {
            float inv = 1.0 / total;
            uint64_t out = pcs.out + (uint64_t(b * pcs.out_batch + h * pcs.out_head) + uint64_t(row) * pcs.out_row) * 2;
            [ForceUnroll] for (uint jj = 0; jj < OC_MAX / 4; jj++)
            {
                if (jj >= D / 32) continue;
                uint col = tx * 4 + 32 * jj;
                *(uint2*)(out + uint64_t(col) * 2) = uint2(
                    packHalf2(o[i][4 * jj] * inv, o[i][4 * jj + 1] * inv), packHalf2(o[i][4 * jj + 2] * inv, o[i][4 * jj + 3] * inv));
            }
            // natural-log logsumexp of the scaled scores, as the other attention kernels write it
            if (tx == 0) ((float*)pcs.lse)[(b * pcs.heads + h) * L + row] = (m[i] + log2(total)) * LN2;
        }
    }
}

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
// same space, as [item pair][D] for the products; P and dS as [item pair][own item]. Rows past the end read the last row
// and get no weight. Arrays and loops are sized for D_MAX with the head size as a guard (see the forward).

static const uint OWN = 32;
static const uint BLK = 16; // streamed items per block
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
static groupshared uint4 sBlkP[PS_WORDS / 4];
static groupshared uint4 sBlkDS[PS_WORDS / 4];

// a run of 4 D pairs into its row
void stashRow(bool own, bool a, uint item, uint run, uint4 x)
{
    uint i = item * (ROW_DP / 4) + run;
    if (own) { if (a) sOwnA[i] = x; else sOwnB[i] = x; }
    else { if (a) sBlkA[i] = x; else sBlkB[i] = x; }
}

uint2 readPS(bool ds, uint index)
{
    uint4 x = ds ? sBlkDS[index / 4] : sBlkP[index / 4];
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
    BackwardStrides st = backwardStrides(pcs.metadata);
    // KV: wg.y is the key head and the query heads kvh * GROUP .. + GROUP - 1 are streamed; Q: wg.y is the query head
    uint head = wg.y;
    uint own0 = wg.x * OWN;
    uint own_len = KV ? S : L;
    uint blk_len = KV ? L : S;
    const float LOG2E = 1.4426950408889634;
    float scale_log2 = pcs.scale * LOG2E;

    uint kvh = KV ? head : head / GROUP;
    uint64_t k_base = pcs.k + uint64_t(b * st.k.x + kvh * st.k.y) * 2;
    uint64_t v_base = pcs.v + uint64_t(b * st.v.x + kvh * st.v.y) * 2;

    // the own items, fixed: KV K and V, Q Q and dO
    {
        uint64_t a_base = KV ? k_base : pcs.q + uint64_t(b * st.q.x + head * st.q.y) * 2;
        uint64_t b_base = KV ? v_base : pcs.grad_out + uint64_t(b * st.grad_out.x + head * st.grad_out.y) * 2;
        [ForceUnroll] for (uint p = 0; p < OWN_ITEMS_MAX; p++)
        {
            uint item = t + p * WGT;
            if (p < OWN_ITEMS)
            {
                uint row = min(own0 + item % OWN, own_len - 1);
                stashRow(true, true, item % OWN, item / OWN, loadRun(a_base, KV ? st.k.z : st.q.z, row, item / OWN));
                stashRow(true, false, item % OWN, item / OWN, loadRun(b_base, KV ? st.v.z : st.grad_out.z, row, item / OWN));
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
        uint64_t q_base = pcs.q + uint64_t(b * st.q.x + qh * st.q.y) * 2;
        uint64_t o_base = pcs.grad_out + uint64_t(b * st.grad_out.x + qh * st.grad_out.y) * 2;
        uint64_t blk_a = KV ? q_base : k_base;
        uint64_t blk_b = KV ? o_base : v_base;
        uint stride_a = KV ? st.q.z : st.k.z;
        uint stride_b = KV ? st.grad_out.z : st.v.z;
        uint stats = (b * hq + qh) * L;

        uint4 ra0 = uint4(0), ra1 = uint4(0), rb0 = uint4(0), rb1 = uint4(0);
        if (loader)
        {
            uint f0 = first_blk * BLK;
            ra0 = loadRun(blk_a, stride_a, min(f0 + 2 * lp, blk_len - 1), lrun);
            ra1 = loadRun(blk_a, stride_a, min(f0 + 2 * lp + 1, blk_len - 1), lrun);
            rb0 = loadRun(blk_b, stride_b, min(f0 + 2 * lp, blk_len - 1), lrun);
            rb1 = loadRun(blk_b, stride_b, min(f0 + 2 * lp + 1, blk_len - 1), lrun);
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
                sBlkP[word / 4][word % 4] = pw[0];
                sBlkP[(word + 1) / 4][(word + 1) % 4] = pw[1];
                sBlkDS[word / 4][word % 4] = dsw[0];
                sBlkDS[(word + 1) / 4][(word + 1) % 4] = dsw[1];
            }
            if (loader)
            {
                uint base = (lp * ROW_D + lrun * 8) / 4;
                // KV: Q (for dK) and dO (for dV); Q: K (for dQ)
                sBlkA[base] = packPairs(ra0.xy, ra1.xy);
                sBlkA[base + 1] = packPairs(ra0.zw, ra1.zw);
                if (KV)
                {
                    sBlkB[base] = packPairs(rb0.xy, rb1.xy);
                    sBlkB[base + 1] = packPairs(rb0.zw, rb1.zw);
                }
            }
            GroupMemoryBarrierWithGroupSync();

            // the next block into registers while this one is multiplied
            if (loader && blk + 1 < blocks)
            {
                uint n0 = c0 + BLK;
                ra0 = loadRun(blk_a, stride_a, min(n0 + 2 * lp, blk_len - 1), lrun);
                ra1 = loadRun(blk_a, stride_a, min(n0 + 2 * lp + 1, blk_len - 1), lrun);
                rb0 = loadRun(blk_b, stride_b, min(n0 + 2 * lp, blk_len - 1), lrun);
                rb1 = loadRun(blk_b, stride_b, min(n0 + 2 * lp + 1, blk_len - 1), lrun);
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
    uint64_t grad_a = pcs.grad_a + uint64_t(b * st.grad_a.x + head * st.grad_a.y) * 2;
    uint64_t grad_b = pcs.grad_b + uint64_t(b * st.grad_b.x + head * st.grad_b.y) * 2;
    [ForceUnroll] for (uint o = 0; o < 2; o++)
    {
        uint row = own0 + 2 * ty + o;
        if (row >= own_len) continue;
        [ForceUnroll] for (uint jj = 0; jj < OC_MAX / 4; jj++)
        {
            if (jj >= D / 32) continue;
            uint64_t col = uint64_t(tx * 4 + 32 * jj) * 2;
            if (KV)
            {
                *(uint2*)(grad_a + uint64_t(row) * st.grad_a.z * 2 + col) = uint2(
                    packHalf2(acc2[o][4 * jj] * pcs.scale, acc2[o][4 * jj + 1] * pcs.scale),
                    packHalf2(acc2[o][4 * jj + 2] * pcs.scale, acc2[o][4 * jj + 3] * pcs.scale));
                *(uint2*)(grad_b + uint64_t(row) * st.grad_b.z * 2 + col) = uint2(
                    packHalf2(acc1[o][4 * jj], acc1[o][4 * jj + 1]), packHalf2(acc1[o][4 * jj + 2], acc1[o][4 * jj + 3]));
            }
            else
            {
                *(uint2*)(grad_a + uint64_t(row) * st.grad_a.z * 2 + col) = uint2(
                    packHalf2(acc1[o][4 * jj] * pcs.scale, acc1[o][4 * jj + 1] * pcs.scale),
                    packHalf2(acc1[o][4 * jj + 2] * pcs.scale, acc1[o][4 * jj + 3] * pcs.scale));
            }
        }
    }
}
