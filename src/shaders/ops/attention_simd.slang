module attention_simd;

__exported import core.dtype;
import helpers.attention;

[[vk::constant_id(0)]] public const uint MODE = 0;
[[vk::constant_id(1)]] public const uint WG = 128;
[[vk::constant_id(2)]] public const uint BR = 16;
[[vk::constant_id(3)]] public const uint BC = 32;
[[vk::constant_id(4)]] public const uint D = 64;
[[vk::constant_id(5)]] public const uint DV = 64;
[[vk::constant_id(6)]] public const uint GROUP = 1;
[[vk::constant_id(7)]] public const uint HAS_BIAS = 0;
[[vk::constant_id(8)]] public const uint CAUSAL = 0;
[[vk::constant_id(9)]] public const uint SMEM_SIZE = 1;
[[vk::constant_id(10)]] public const uint ACC_A = 1;
[[vk::constant_id(11)]] public const uint ACC_B = 1;
[[vk::constant_id(12)]] public const uint SPLITS = 1;
[[vk::constant_id(13)]] public const uint SPLIT_KEYS = 0;
[[vk::constant_id(14)]] public const uint DP = 64;
[[vk::constant_id(15)]] public const uint LANES = 4;
[[vk::constant_id(16)]] public const uint S_ROWS = 1;
[[vk::constant_id(17)]] public const uint S_COLS = 1;
[[vk::constant_id(18)]] public const uint O_THREADS = 64;
[[vk::constant_id(19)]] public const uint O_ROWS = 1;
[[vk::constant_id(20)]] public const uint O_COLS = 1;
[[vk::constant_id(21)]] public const uint SMEM_T = 1;
[[vk::constant_id(22)]] public const uint SMEM_P = 1;

public struct Shared<A>
{
    public static groupshared A smem[SMEM_SIZE];
}

public struct SharedT<T>
{
    public static groupshared vector<T, 4> smem[SMEM_T];
}

public struct SharedP<A>
{
    public static groupshared vector<A, 4> smem[SMEM_P];
}

// one group of 4 past each row, so threads reading down a column hit different banks
static const uint PAD = 1;

bool isMasked(uint row, uint key, uint L, uint S)
{
    return key >= S || row >= L || (CAUSAL == 1 && key > row);
}

void attentionForward<T : ITorchVulkan>(uint3 wg, uint t, AttentionPushConstants pcs)
{
    typealias A = T.Accum;
    typealias T4 = vector<T, 4>;
    T* q = (T*)pcs.q;
    T* k = (T*)pcs.k;
    T* v = (T*)pcs.v;

    uint row0 = wg.x * BR;
    uint h = wg.y;
    uint z = wg.z;
    uint b = z / SPLITS;
    uint kvh = h / GROUP;
    uint q_base = b * pcs.q_batch + h * pcs.q_head;
    uint k_base = b * pcs.k_batch + kvh * pcs.k_head;
    uint v_base = b * pcs.v_batch + kvh * pcs.v_head;
    uint4 bias_strides = uint4(pcs.bias_batch, pcs.bias_head, pcs.bias_row, pcs.bias_col);

    // shared, in groups of 4: T q[BR][DP / 4 + PAD], kv[BC][max(DP / 4, DV4) + PAD]; Accum p[BR][BC / 4 + PAD]
    // shared Accum: red[BR][LANES], stat[BR]
    const uint DP4 = DP / 4;
    const uint DV4 = (DV + 3) / 4;
    const uint QW = DP4 + PAD;
    const uint KVW = (DP4 > DV4 ? DP4 : DV4) + PAD;
    const uint PW = BC / 4 + PAD;
    uint kv_off = BR * QW;
    uint stat_off = BR * LANES;

    for (uint i = t; i < BR * DP4; i += WG)
    {
        uint r = i / DP4;
        uint src = q_base + min(row0 + r, pcs.L - 1) * pcs.q_row;
        T4 value;
        [unroll] for (uint e = 0; e < 4; e++)
        {
            uint d = (i % DP4) * 4 + e;
            T x = q[src + min(d, D - 1)];
            value[e] = d < D ? x : T.ext_zero();
        }
        SharedT<T>.smem[r * QW + i % DP4] = value;
    }

    // scores: LANES threads share a row, each holding S_COLS keys of S_ROWS rows
    const uint SRG = WG / LANES;
    uint sc = t % LANES;
    uint sr = t / LANES;
    // output: O_THREADS threads share a row, each holding O_COLS groups of 4 columns of O_ROWS rows
    const uint ORG = WG / O_THREADS;
    uint oc = t % O_THREADS;
    uint orow = t / O_THREADS;

    A o[O_ROWS * O_COLS * 4];
    [unroll] for (uint e = 0; e < O_ROWS * O_COLS * 4; e++) o[e] = A.ext_zero();
    A lowest = maskedScore<A>();
    A scale = A.castFromF32(pcs.scale);
    A m[S_ROWS];
    A l[S_ROWS];
    [unroll] for (uint i = 0; i < S_ROWS; i++)
    {
        m[i] = lowest;
        l[i] = A.ext_zero();
    }

    uint kv_begin = 0;
    uint kv_end = pcs.S;
    if (SPLITS > 1)
    {
        kv_begin = (z % SPLITS) * SPLIT_KEYS;
        kv_end = min(pcs.S, kv_begin + SPLIT_KEYS);
    }
    if (CAUSAL == 1) kv_end = min(kv_end, row0 + BR);

    for (uint c0 = kv_begin; c0 < kv_end; c0 += BC)
    {
        GroupMemoryBarrierWithGroupSync();
        for (uint i = t; i < BC * DP4; i += WG)
        {
            uint c = i / DP4;
            uint src = k_base + min(c0 + c, pcs.S - 1) * pcs.k_row;
            T4 value;
            [unroll] for (uint e = 0; e < 4; e++)
            {
                uint d = (i % DP4) * 4 + e;
                T x = k[src + min(d, D - 1)];
                value[e] = d < D ? x : T.ext_zero();
            }
            SharedT<T>.smem[kv_off + c * KVW + i % DP4] = value;
        }
        GroupMemoryBarrierWithGroupSync();

        A s[S_ROWS * S_COLS];
        [unroll] for (uint e = 0; e < S_ROWS * S_COLS; e++) s[e] = A.ext_zero();
        for (uint g = 0; g < DP4; g++)
        {
            A kd[S_COLS * 4];
            [unroll] for (uint j = 0; j < S_COLS; j++)
            {
                T4 x = SharedT<T>.smem[kv_off + (sc + j * LANES) * KVW + g];
                [unroll] for (uint e = 0; e < 4; e++) kd[j * 4 + e] = x[e].toAccum();
            }
            [unroll] for (uint i = 0; i < S_ROWS; i++)
            {
                T4 x = SharedT<T>.smem[(sr + i * SRG) * QW + g];
                [unroll] for (uint e = 0; e < 4; e++)
                {
                    A qd = x[e].toAccum();
                    [unroll] for (uint j = 0; j < S_COLS; j++) s[i * S_COLS + j] = s[i * S_COLS + j] + qd * kd[j * 4 + e];
                }
            }
        }

        [unroll] for (uint i = 0; i < S_ROWS; i++)
        {
            uint r = sr + i * SRG;
            uint row = row0 + r;
            A local_max = lowest;
            [unroll] for (uint j = 0; j < S_COLS; j++)
            {
                uint key = c0 + sc + j * LANES;
                A bias = A.ext_zero();
                if (HAS_BIAS == 1) bias = biasAt<T>(pcs.bias, b, h, row, key, pcs.L, pcs.S, bias_strides);
                A value = score<T>(s[i * S_COLS + j], scale, HAS_BIAS == 1, bias);
                s[i * S_COLS + j] = isMasked(row, key, pcs.L, pcs.S) ? lowest : value;
                local_max = A.ext_max(local_max, s[i * S_COLS + j]);
            }
            Shared<A>.smem[r * LANES + sc] = local_max;
        }
        GroupMemoryBarrierWithGroupSync();

        [unroll] for (uint i = 0; i < S_ROWS; i++)
        {
            uint r = sr + i * SRG;
            A block_max = lowest;
            for (uint u = 0; u < LANES; u++) block_max = A.ext_max(block_max, Shared<A>.smem[r * LANES + u]);
            A m_new = A.ext_max(m[i], block_max);
            bool empty = A.ext_eq(m_new, lowest);
            A alpha = empty ? A.ext_one() : A.ext_exp(m[i] - m_new);
            A sum = A.ext_zero();
            [unroll] for (uint j = 0; j < S_COLS; j++)
            {
                A sv = s[i * S_COLS + j];
                A p = (empty || A.ext_eq(sv, lowest)) ? A.ext_zero() : A.ext_exp(sv - m_new);
                uint c = sc + j * LANES;
                SharedP<A>.smem[r * PW + c / 4][c % 4] = p;
                sum = sum + p;
            }
            l[i] = l[i] * alpha + sum;
            m[i] = m_new;
            if (sc == 0) Shared<A>.smem[stat_off + r] = alpha;
        }

        // every thread is past its scores, so the values replace the keys
        for (uint i = t; i < BC * DV4; i += WG)
        {
            uint c = i / DV4;
            uint src = v_base + min(c0 + c, pcs.S - 1) * pcs.v_row;
            T4 value;
            [unroll] for (uint e = 0; e < 4; e++)
            {
                uint d = (i % DV4) * 4 + e;
                T x = v[src + min(d, DV - 1)];
                value[e] = (d < DV && c0 + c < pcs.S) ? x : T.ext_zero();
            }
            SharedT<T>.smem[kv_off + c * KVW + i % DV4] = value;
        }
        GroupMemoryBarrierWithGroupSync();

        [unroll] for (uint i = 0; i < O_ROWS; i++)
        {
            A alpha = Shared<A>.smem[stat_off + orow + i * ORG];
            [unroll] for (uint e = 0; e < O_COLS * 4; e++) o[i * O_COLS * 4 + e] = o[i * O_COLS * 4 + e] * alpha;
        }
        for (uint c4 = 0; c4 < BC / 4; c4++)
        {
            vector<A, 4> pc[O_ROWS];
            [unroll] for (uint i = 0; i < O_ROWS; i++) pc[i] = SharedP<A>.smem[(orow + i * ORG) * PW + c4];
            [unroll] for (uint u = 0; u < 4; u++)
            {
                A vc[O_COLS * 4];
                [unroll] for (uint j = 0; j < O_COLS; j++)
                {
                    T4 x = SharedT<T>.smem[kv_off + (c4 * 4 + u) * KVW + min(oc + j * O_THREADS, DV4 - 1)];
                    [unroll] for (uint e = 0; e < 4; e++) vc[j * 4 + e] = x[e].toAccum();
                }
                [unroll] for (uint i = 0; i < O_ROWS; i++)
                {
                    [unroll] for (uint e = 0; e < O_COLS * 4; e++) o[i * O_COLS * 4 + e] = o[i * O_COLS * 4 + e] + pc[i][u] * vc[e];
                }
            }
        }
    }

    // each lane summed its own keys; the row's total is theirs combined
    GroupMemoryBarrierWithGroupSync();
    [unroll] for (uint i = 0; i < S_ROWS; i++) Shared<A>.smem[(sr + i * SRG) * LANES + sc] = l[i];
    GroupMemoryBarrierWithGroupSync();
    if (sc == 0)
    {
        [unroll] for (uint i = 0; i < S_ROWS; i++)
        {
            uint r = sr + i * SRG;
            A total = A.ext_zero();
            for (uint u = 0; u < LANES; u++) total = total + Shared<A>.smem[r * LANES + u];
            Shared<A>.smem[stat_off + r] = total;
            uint row = row0 + r;
            // a row that attends to nothing gets a logsumexp of +inf
            A lse = A.ext_gt(total, A.ext_zero()) ? m[i] + A.ext_log(total) : positiveInfinity<A>();
            if (row < pcs.L) ((A*)pcs.lse)[(z * pcs.heads + h) * pcs.L + row] = lse;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    uint out_base = z * pcs.out_batch + h * pcs.out_head;
    [unroll] for (uint i = 0; i < O_ROWS; i++)
    {
        uint r = orow + i * ORG;
        uint row = row0 + r;
        A total = Shared<A>.smem[stat_off + r];
        [unroll] for (uint e = 0; e < O_COLS * 4; e++)
        {
            uint d = (oc + (e / 4) * O_THREADS) * 4 + e % 4;
            A value = A.ext_gt(total, A.ext_zero()) ? o[i * O_COLS * 4 + e] / total : A.ext_zero();
            if (row < pcs.L && d < DV)
            {
                uint index = out_base + row * pcs.out_row + d;
                if (SPLITS > 1) ((A*)pcs.out)[index] = value;
                else ((T*)pcs.out)[index] = T.fromAccum(value);
            }
        }
    }
}

void loadRows<T : ITorchVulkan>(uint t, T* src, uint base, uint r0, uint rows, uint width, uint off, uint count)
{
    typealias A = T.Accum;
    for (uint i = t; i < count * width; i += WG)
    {
        uint r = i / width;
        uint d = i % width;
        uint row = min(r0 + r, rows - 1);
        A value = src[base + row * width + d].toAccum();
        Shared<A>.smem[off + r * (width + 1) + d] = r0 + r < rows ? value : A.ext_zero();
    }
}

void probabilityGradients<T : ITorchVulkan>(
    uint t, uint b, uint h, uint r0, uint c0, AttentionBackwardPushConstants pcs,
    uint q_off, uint do_off, uint k_off, uint v_off, uint lse_off, uint delta_off, uint p_off, uint ds_off, bool keep_p)
{
    typealias A = T.Accum;
    uint sc = t % BC;
    A scale = A.castFromF32(pcs.scale);
    A lowest = maskedScore<A>();
    uint4 bias_strides = uint4(pcs.bias_batch, pcs.bias_head, pcs.bias_row, pcs.bias_col);

    for (uint r = t / BC; r < BR; r += WG / BC)
    {
        A dot = A.ext_zero();
        for (uint d = 0; d < D; d++) dot = dot + Shared<A>.smem[q_off + r * (D + 1) + d] * Shared<A>.smem[k_off + sc * (D + 1) + d];
        A dp = A.ext_zero();
        for (uint d = 0; d < DV; d++) dp = dp + Shared<A>.smem[do_off + r * (DV + 1) + d] * Shared<A>.smem[v_off + sc * (DV + 1) + d];

        uint row = r0 + r;
        uint key = c0 + sc;
        A bias = A.ext_zero();
        if (HAS_BIAS == 1) bias = biasAt<T>(pcs.bias, b, h, row, key, pcs.L, pcs.S, bias_strides);
        A s = score<T>(dot, scale, HAS_BIAS == 1, bias);
        A lse = Shared<A>.smem[lse_off + r];
        // a row that attends to nothing has every score masked
        bool masked = isMasked(row, key, pcs.L, pcs.S) || A.ext_eq(s, lowest) || A.ext_eq(lse, positiveInfinity<A>());
        A p = masked ? A.ext_zero() : A.ext_exp(s - lse);
        if (keep_p) Shared<A>.smem[p_off + r * (BC + 1) + sc] = p;
        Shared<A>.smem[ds_off + r * (BC + 1) + sc] = p * (dp - Shared<A>.smem[delta_off + r]);
    }
}

void loadRowStats<T : ITorchVulkan>(uint t, uint base, uint r0, AttentionBackwardPushConstants pcs, uint lse_off, uint delta_off)
{
    typealias A = T.Accum;
    if (t < BR)
    {
        uint row = min(r0 + t, pcs.L - 1);
        Shared<A>.smem[lse_off + t] = ((A*)pcs.lse)[base + row];
        Shared<A>.smem[delta_off + t] = ((A*)pcs.delta)[base + row];
    }
}

void attentionBackwardKV<T : ITorchVulkan>(uint3 wg, uint t, AttentionBackwardPushConstants pcs)
{
    typealias A = T.Accum;
    uint c0 = wg.x * BC;
    uint kvh = wg.y;
    uint b = wg.z;
    uint kv_heads = pcs.heads / GROUP;

    // shared: k[BC][D + 1], v[BC][DV + 1], q[BR][D + 1], dO[BR][DV + 1], p[BR][BC + 1], ds[BR][BC + 1], lse[BR], delta[BR]
    uint k_off = 0;
    uint v_off = k_off + BC * (D + 1);
    uint q_off = v_off + BC * (DV + 1);
    uint do_off = q_off + BR * (D + 1);
    uint p_off = do_off + BR * (DV + 1);
    uint ds_off = p_off + BR * (BC + 1);
    uint lse_off = ds_off + BR * (BC + 1);
    uint delta_off = lse_off + BR;

    uint kv_row = b * kv_heads + kvh;
    loadRows<T>(t, (T*)pcs.k, kv_row * pcs.S * D, c0, pcs.S, D, k_off, BC);
    loadRows<T>(t, (T*)pcs.v, kv_row * pcs.S * DV, c0, pcs.S, DV, v_off, BC);

    A dk[ACC_A];
    A dv[ACC_B];
    [unroll] for (uint j = 0; j < ACC_A; j++) dk[j] = A.ext_zero();
    [unroll] for (uint j = 0; j < ACC_B; j++) dv[j] = A.ext_zero();

    uint r_start = CAUSAL == 1 ? (c0 / BR) * BR : 0;

    for (uint g = 0; g < GROUP; g++)
    {
        uint h = kvh * GROUP + g;
        uint q_row = (b * pcs.heads + h) * pcs.L;
        for (uint r0 = r_start; r0 < pcs.L; r0 += BR)
        {
            GroupMemoryBarrierWithGroupSync();
            loadRows<T>(t, (T*)pcs.q, q_row * D, r0, pcs.L, D, q_off, BR);
            loadRows<T>(t, (T*)pcs.grad_out, q_row * DV, r0, pcs.L, DV, do_off, BR);
            loadRowStats<T>(t, q_row, r0, pcs, lse_off, delta_off);
            GroupMemoryBarrierWithGroupSync();

            probabilityGradients<T>(t, b, h, r0, c0, pcs, q_off, do_off, k_off, v_off, lse_off, delta_off, p_off, ds_off, true);
            GroupMemoryBarrierWithGroupSync();

            [unroll] for (uint j = 0; j < ACC_B; j++)
            {
                uint e = min(t + j * WG, BC * DV - 1);
                uint c = e / DV;
                uint d = e % DV;
                A acc = dv[j];
                for (uint r = 0; r < BR; r++) acc = acc + Shared<A>.smem[p_off + r * (BC + 1) + c] * Shared<A>.smem[do_off + r * (DV + 1) + d];
                dv[j] = acc;
            }
            [unroll] for (uint j = 0; j < ACC_A; j++)
            {
                uint e = min(t + j * WG, BC * D - 1);
                uint c = e / D;
                uint d = e % D;
                A acc = dk[j];
                for (uint r = 0; r < BR; r++) acc = acc + Shared<A>.smem[ds_off + r * (BC + 1) + c] * Shared<A>.smem[q_off + r * (D + 1) + d];
                dk[j] = acc;
            }
        }
    }

    A scale = A.castFromF32(pcs.scale);
    T* grad_k = (T*)pcs.grad_a;
    T* grad_v = (T*)pcs.grad_b;
    [unroll] for (uint j = 0; j < ACC_A; j++)
    {
        uint e = t + j * WG;
        uint key = c0 + min(e, BC * D - 1) / D;
        if (e < BC * D && key < pcs.S) grad_k[(kv_row * pcs.S + key) * D + e % D] = T.fromAccum(dk[j] * scale);
    }
    [unroll] for (uint j = 0; j < ACC_B; j++)
    {
        uint e = t + j * WG;
        uint key = c0 + min(e, BC * DV - 1) / DV;
        if (e < BC * DV && key < pcs.S) grad_v[(kv_row * pcs.S + key) * DV + e % DV] = T.fromAccum(dv[j]);
    }
}

void attentionBackwardQ<T : ITorchVulkan>(uint3 wg, uint t, AttentionBackwardPushConstants pcs)
{
    typealias A = T.Accum;
    uint r0 = wg.x * BR;
    uint h = wg.y;
    uint b = wg.z;
    uint kv_heads = pcs.heads / GROUP;
    uint kv_row = b * kv_heads + h / GROUP;
    uint q_row = (b * pcs.heads + h) * pcs.L;

    // shared: q[BR][D + 1], dO[BR][DV + 1], k[BC][D + 1], v[BC][DV + 1], ds[BR][BC + 1], lse[BR], delta[BR]
    uint q_off = 0;
    uint do_off = q_off + BR * (D + 1);
    uint k_off = do_off + BR * (DV + 1);
    uint v_off = k_off + BC * (D + 1);
    uint ds_off = v_off + BC * (DV + 1);
    uint lse_off = ds_off + BR * (BC + 1);
    uint delta_off = lse_off + BR;

    loadRows<T>(t, (T*)pcs.q, q_row * D, r0, pcs.L, D, q_off, BR);
    loadRows<T>(t, (T*)pcs.grad_out, q_row * DV, r0, pcs.L, DV, do_off, BR);
    loadRowStats<T>(t, q_row, r0, pcs, lse_off, delta_off);

    A dq[ACC_A];
    [unroll] for (uint j = 0; j < ACC_A; j++) dq[j] = A.ext_zero();

    uint kv_end = pcs.S;
    if (CAUSAL == 1) kv_end = min(pcs.S, r0 + BR);

    for (uint c0 = 0; c0 < kv_end; c0 += BC)
    {
        GroupMemoryBarrierWithGroupSync();
        loadRows<T>(t, (T*)pcs.k, kv_row * pcs.S * D, c0, pcs.S, D, k_off, BC);
        loadRows<T>(t, (T*)pcs.v, kv_row * pcs.S * DV, c0, pcs.S, DV, v_off, BC);
        GroupMemoryBarrierWithGroupSync();

        probabilityGradients<T>(t, b, h, r0, c0, pcs, q_off, do_off, k_off, v_off, lse_off, delta_off, ds_off, ds_off, false);
        GroupMemoryBarrierWithGroupSync();

        [unroll] for (uint j = 0; j < ACC_A; j++)
        {
            uint e = min(t + j * WG, BR * D - 1);
            uint r = e / D;
            uint d = e % D;
            A acc = dq[j];
            for (uint c = 0; c < BC; c++) acc = acc + Shared<A>.smem[ds_off + r * (BC + 1) + c] * Shared<A>.smem[k_off + c * (D + 1) + d];
            dq[j] = acc;
        }
    }

    A scale = A.castFromF32(pcs.scale);
    T* grad_q = (T*)pcs.grad_a;
    [unroll] for (uint j = 0; j < ACC_A; j++)
    {
        uint e = t + j * WG;
        uint row = r0 + min(e, BR * D - 1) / D;
        if (e < BR * D && row < pcs.L) grad_q[(q_row + row) * D + e % D] = T.fromAccum(dq[j] * scale);
    }
}

[shader("compute")]
[numthreads(WG, 1, 1)]
void attention_simd_main<T : ITorchVulkan>(
    uint3 wg : SV_GroupID,
    uint t : SV_GroupIndex,
    uniform AttentionPushConstants pcs)
{
    attentionForward<T>(wg, t, pcs);
}

[shader("compute")]
[numthreads(WG, 1, 1)]
void attention_simd_backward_main<T : ITorchVulkan>(
    uint3 wg : SV_GroupID,
    uint t : SV_GroupIndex,
    uniform AttentionBackwardPushConstants pcs)
{
    if (MODE == 1) attentionBackwardKV<T>(wg, t, pcs);
    else attentionBackwardQ<T>(wg, t, pcs);
}
