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
[[vk::constant_id(23)]] public const uint DROPOUT = 0;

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

// left where P goes: keep_scale where a score is kept, 0 where it's dropped. With key_rows, P's rows are the keys
void drawDropout<A : ITorchVulkan>(
    uint t, bool key_rows, uint pitch, uint64_t seed, uint64_t offset, uint stream, uint r0, uint L, uint k0, uint keep, float keep_scale)
{
    if (DROPOUT == 0) return;
    A scale = A.castFromF32(keep_scale);
    for (uint i = t; i < BR * BC / 8; i += WG)
    {
        uint r = i / (BC / 8);
        uint c = (i % (BC / 8)) * 8;
        uint kept = keptKeys(seed, offset, stream + min(r0 + r, L - 1), k0 + c, keep);
        [unroll] for (uint e = 0; e < 8; e++)
        {
            A value = isKept(kept, e) ? scale : A.ext_zero();
            if (key_rows) SharedP<A>.smem[(c + e) * pitch + r / 4][r % 4] = value;
            else SharedP<A>.smem[r * pitch + (c + e) / 4][(c + e) % 4] = value;
        }
    }
}

void attentionForward<T : ITorchVulkan>(uint3 wg, uint t, AttentionPushConstants pcs)
{
    typealias A = T.Accum;
    typealias T4 = vector<T, 4>;
    T* q = (T*)pcs.q;
    T* k = (T*)pcs.k;
    T* v = (T*)pcs.v;

    ForwardExtras extras = forwardExtras(pcs.metadata, HAS_BIAS == 1 || DROPOUT == 1);
    uint row0 = firstRow(wg.x, BR, pcs.L, CAUSAL == 1);
    uint h = wg.y;
    uint z = wg.z;
    uint b = z / SPLITS;
    uint kvh = h / GROUP;
    uint q_base = b * pcs.q_batch + h * pcs.q_head;
    uint k_base = b * pcs.k_batch + kvh * pcs.k_head;
    uint v_base = b * pcs.v_batch + kvh * pcs.v_head;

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
        drawDropout<A>(t, false, PW, extras.seed, extras.offset, (b * pcs.heads + h) * pcs.L, row0, pcs.L, c0, extras.keep, extras.keep_scale);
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
                if (HAS_BIAS == 1) bias = biasAt<T>(pcs.bias, b, h, row, key, pcs.L, pcs.S, extras.bias_strides);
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
                sum = sum + p;
                if (DROPOUT == 1) p = p * SharedP<A>.smem[r * PW + c / 4][c % 4];
                SharedP<A>.smem[r * PW + c / 4][c % 4] = p;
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

// rows first .. first + count of a matrix as groups of 4, zero past its end
void loadRows<T : ITorchVulkan>(uint t, uint64_t src, uint base, uint row_stride, uint first, uint count, uint rows, uint width, uint off, uint pitch)
{
    typealias T4 = vector<T, 4>;
    T* from = (T*)src;
    uint groups = (width + 3) / 4;
    for (uint i = t; i < count * groups; i += WG)
    {
        uint r = i / groups;
        uint g = i % groups;
        uint at = base + min(first + r, rows - 1) * row_stride;
        T4 value;
        [unroll] for (uint e = 0; e < 4; e++)
        {
            T x = from[at + min(g * 4 + e, width - 1)];
            value[e] = (g * 4 + e < width && first + r < rows) ? x : T.ext_zero();
        }
        SharedT<T>.smem[off + r * pitch + g] = value;
    }
}

// a workgroup owns keys for dK and dV (MODE 1), or query rows for dQ (MODE 2), and streams the other side's rows past them
static const uint OWN = MODE == 1 ? BC : BR;
static const uint STREAM = MODE == 1 ? BR : BC;

void attentionBackward<T : ITorchVulkan>(uint3 wg, uint t, AttentionBackwardPushConstants pcs)
{
    typealias A = T.Accum;
    typealias T4 = vector<T, 4>;
    const bool KV = MODE == 1;
    uint b = wg.z;
    BackwardStrides st = backwardStrides(pcs.metadata);
    uint3 own_a_st = KV ? st.k : st.q;
    uint3 own_b_st = KV ? st.v : st.grad_out;
    uint3 a_st = KV ? st.q : st.k;
    uint3 b_st = KV ? st.grad_out : st.v;
    uint own0 = KV ? wg.x * OWN : firstRow(wg.x, OWN, pcs.L, CAUSAL == 1);
    uint own_rows = KV ? pcs.S : pcs.L;
    uint stream_rows = KV ? pcs.L : pcs.S;

    // shared, in groups of 4: T own_a[OWN][AW], own_b[OWN][BW], a[STREAM][AW], b[STREAM][BW], where a is K or Q and b is
    // V or dO; Accum p[OWN][PW], ds[OWN][PW]
    const uint DP4 = (D + 3) / 4;
    const uint DV4 = (DV + 3) / 4;
    const uint AW = DP4 + PAD;
    const uint BW = DV4 + PAD;
    const uint PW = STREAM / 4 + PAD;
    uint own_b = OWN * AW;
    uint stream_a = own_b + OWN * BW;
    uint stream_b = stream_a + STREAM * AW;
    uint ds_off = OWN * PW;

    loadRows<T>(t, KV ? pcs.k : pcs.q, b * own_a_st.x + wg.y * own_a_st.y, own_a_st.z, own0, OWN, own_rows, D, 0, AW);
    loadRows<T>(t, KV ? pcs.v : pcs.grad_out, b * own_b_st.x + wg.y * own_b_st.y, own_b_st.z, own0, OWN, own_rows, DV, own_b, BW);

    const uint SRG = WG / LANES;
    uint sc = t % LANES;
    uint sr = t / LANES;
    const uint ORG = WG / O_THREADS;
    uint oc = t % O_THREADS;
    uint orow = t / O_THREADS;

    A grad_a[O_ROWS * ACC_A * 4];
    A grad_b[O_ROWS * ACC_B * 4];
    [unroll] for (uint e = 0; e < O_ROWS * ACC_A * 4; e++) grad_a[e] = A.ext_zero();
    [unroll] for (uint e = 0; e < O_ROWS * ACC_B * 4; e++) grad_b[e] = A.ext_zero();
    A lowest = maskedScore<A>();
    A scale = A.castFromF32(pcs.scale);

    // with CAUSAL, rows before the first own key attend to none of them, nor do the own rows to keys past the last
    uint first = CAUSAL == 1 && KV ? (own0 / STREAM) * STREAM : 0;
    uint end = CAUSAL == 1 && !KV ? min(stream_rows, own0 + OWN) : stream_rows;

    for (uint g = 0; g < (KV ? GROUP : 1); g++)
    {
        uint h = KV ? wg.y * GROUP + g : wg.y;
        uint stream_h = KV ? h : h / GROUP;
        uint stat_base = (b * pcs.heads + h) * pcs.L;
        for (uint c0 = first; c0 < end; c0 += STREAM)
        {
            GroupMemoryBarrierWithGroupSync();
            loadRows<T>(t, KV ? pcs.q : pcs.k, b * a_st.x + stream_h * a_st.y, a_st.z, c0, STREAM, stream_rows, D, stream_a, AW);
            loadRows<T>(t, KV ? pcs.grad_out : pcs.v, b * b_st.x + stream_h * b_st.y, b_st.z, c0, STREAM, stream_rows, DV, stream_b, BW);
            drawDropout<A>(t, KV, PW, pcs.seed, pcs.offset, stat_base, KV ? c0 : own0, pcs.L, KV ? own0 : c0, pcs.keep, pcs.keep_scale);
            GroupMemoryBarrierWithGroupSync();

            A s[S_ROWS * S_COLS];
            A dp[S_ROWS * S_COLS];
            [unroll] for (uint e = 0; e < S_ROWS * S_COLS; e++)
            {
                s[e] = A.ext_zero();
                dp[e] = A.ext_zero();
            }
            for (uint x4 = 0; x4 < DP4; x4++)
            {
                A sd[S_COLS * 4];
                [unroll] for (uint j = 0; j < S_COLS; j++)
                {
                    T4 x = SharedT<T>.smem[stream_a + (sc + j * LANES) * AW + x4];
                    [unroll] for (uint e = 0; e < 4; e++) sd[j * 4 + e] = x[e].toAccum();
                }
                [unroll] for (uint i = 0; i < S_ROWS; i++)
                {
                    T4 x = SharedT<T>.smem[(sr + i * SRG) * AW + x4];
                    [unroll] for (uint e = 0; e < 4; e++)
                    {
                        A od = x[e].toAccum();
                        [unroll] for (uint j = 0; j < S_COLS; j++) s[i * S_COLS + j] = s[i * S_COLS + j] + od * sd[j * 4 + e];
                    }
                }
            }
            for (uint x4 = 0; x4 < DV4; x4++)
            {
                A sd[S_COLS * 4];
                [unroll] for (uint j = 0; j < S_COLS; j++)
                {
                    T4 x = SharedT<T>.smem[stream_b + (sc + j * LANES) * BW + x4];
                    [unroll] for (uint e = 0; e < 4; e++) sd[j * 4 + e] = x[e].toAccum();
                }
                [unroll] for (uint i = 0; i < S_ROWS; i++)
                {
                    T4 x = SharedT<T>.smem[own_b + (sr + i * SRG) * BW + x4];
                    [unroll] for (uint e = 0; e < 4; e++)
                    {
                        A od = x[e].toAccum();
                        [unroll] for (uint j = 0; j < S_COLS; j++) dp[i * S_COLS + j] = dp[i * S_COLS + j] + od * sd[j * 4 + e];
                    }
                }
            }

            [unroll] for (uint i = 0; i < S_ROWS; i++)
            {
                uint r = sr + i * SRG;
                [unroll] for (uint j = 0; j < S_COLS; j++)
                {
                    uint c = sc + j * LANES;
                    uint row = KV ? c0 + c : own0 + r;
                    uint key = KV ? own0 + r : c0 + c;
                    uint stat = stat_base + min(row, pcs.L - 1);
                    A bias = A.ext_zero();
                    if (HAS_BIAS == 1) bias = biasAt<T>(pcs.bias, b, h, row, key, pcs.L, pcs.S, st.bias);
                    A sv = score<T>(s[i * S_COLS + j], scale, HAS_BIAS == 1, bias);
                    A lse = ((A*)pcs.lse)[stat];
                    // a row that attends to nothing has every score masked
                    bool masked = isMasked(row, key, pcs.L, pcs.S) || A.ext_eq(sv, lowest) || A.ext_eq(lse, positiveInfinity<A>());
                    A p = masked ? A.ext_zero() : A.ext_exp(sv - lse);
                    A drop = A.ext_one();
                    if (DROPOUT == 1) drop = SharedP<A>.smem[r * PW + c / 4][c % 4];
                    SharedP<A>.smem[r * PW + c / 4][c % 4] = p * drop;
                    SharedP<A>.smem[ds_off + r * PW + c / 4][c % 4] = p * (dp[i * S_COLS + j] * drop - ((A*)pcs.delta)[stat]);
                }
            }
            GroupMemoryBarrierWithGroupSync();

            for (uint c = 0; c < STREAM; c++)
            {
                A xa[ACC_A * 4];
                [unroll] for (uint j = 0; j < ACC_A; j++)
                {
                    T4 x = SharedT<T>.smem[stream_a + c * AW + min(oc + j * O_THREADS, DP4 - 1)];
                    [unroll] for (uint e = 0; e < 4; e++) xa[j * 4 + e] = x[e].toAccum();
                }
                [unroll] for (uint i = 0; i < O_ROWS; i++)
                {
                    A ds = SharedP<A>.smem[ds_off + (orow + i * ORG) * PW + c / 4][c % 4];
                    [unroll] for (uint e = 0; e < ACC_A * 4; e++) grad_a[i * ACC_A * 4 + e] = grad_a[i * ACC_A * 4 + e] + ds * xa[e];
                }
                if (KV)
                {
                    A xb[ACC_B * 4];
                    [unroll] for (uint j = 0; j < ACC_B; j++)
                    {
                        T4 x = SharedT<T>.smem[stream_b + c * BW + min(oc + j * O_THREADS, DV4 - 1)];
                        [unroll] for (uint e = 0; e < 4; e++) xb[j * 4 + e] = x[e].toAccum();
                    }
                    [unroll] for (uint i = 0; i < O_ROWS; i++)
                    {
                        A p = SharedP<A>.smem[(orow + i * ORG) * PW + c / 4][c % 4];
                        [unroll] for (uint e = 0; e < ACC_B * 4; e++) grad_b[i * ACC_B * 4 + e] = grad_b[i * ACC_B * 4 + e] + p * xb[e];
                    }
                }
            }
        }
    }

    uint grad_a_base = b * st.grad_a.x + wg.y * st.grad_a.y;
    uint grad_b_base = b * st.grad_b.x + wg.y * st.grad_b.y;
    [unroll] for (uint i = 0; i < O_ROWS; i++)
    {
        uint row = own0 + orow + i * ORG;
        [unroll] for (uint e = 0; e < ACC_A * 4; e++)
        {
            uint d = (oc + (e / 4) * O_THREADS) * 4 + e % 4;
            if (row < own_rows && d < D) ((T*)pcs.grad_a)[grad_a_base + row * st.grad_a.z + d] = T.fromAccum(grad_a[i * ACC_A * 4 + e] * scale);
        }
        [unroll] for (uint e = 0; e < ACC_B * 4; e++)
        {
            uint d = (oc + (e / 4) * O_THREADS) * 4 + e % 4;
            if (KV && row < own_rows && d < DV) ((T*)pcs.grad_b)[grad_b_base + row * st.grad_b.z + d] = T.fromAccum(grad_b[i * ACC_B * 4 + e]);
        }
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
    attentionBackward<T>(wg, t, pcs);
}
