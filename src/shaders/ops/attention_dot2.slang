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

uint packHalf2(float a, float b)
{
    return bit_cast<uint>(half2(half(a), half(b)));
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
    uint row0 = wg.x * BR;
    uint L = pcs.L;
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
            // the row sum adds P as rounded for P V: AMD's conversion rounds toward zero, and dividing by the sum of
            // the same rounded weights keeps that from biasing the output low
            float sum = 0.0;
            [ForceUnroll] for (uint q = 0; q < SC / 2; q++)
            {
                pw[i][q] = packHalf2(pv[2 * q], pv[2 * q + 1]);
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
                // rounded to nearest, as every float16 store is (the conversion's own rounding is the driver's)
                uint2 w = uint2(halfBitsFromFloat(o[i][4 * jj] * inv) | (halfBitsFromFloat(o[i][4 * jj + 1] * inv) << 16),
                                halfBitsFromFloat(o[i][4 * jj + 2] * inv) | (halfBitsFromFloat(o[i][4 * jj + 3] * inv) << 16));
                *(uint2*)(out + uint64_t(col) * 2) = w;
            }
            // natural-log logsumexp of the scaled scores, as the other attention kernels write it
            if (tx == 0) ((float*)pcs.lse)[(b * pcs.heads + h) * L + row] = (m[i] + log2(total)) * LN2;
        }
    }
}
