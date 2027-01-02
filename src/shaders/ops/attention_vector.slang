module attention_vector;

__exported import core.dtype;
import helpers.attention;

[[vk::constant_id(0)]] public const uint WG = 128;
[[vk::constant_id(1)]] public const uint D = 64;
[[vk::constant_id(2)]] public const uint DV = 64;
[[vk::constant_id(3)]] public const uint GROUP = 1;
[[vk::constant_id(4)]] public const uint HAS_BIAS = 0;
[[vk::constant_id(5)]] public const uint CAUSAL = 0;
[[vk::constant_id(6)]] public const uint O_THREADS = 16;
[[vk::constant_id(7)]] public const uint O_COLS = 1;
[[vk::constant_id(8)]] public const uint SMEM_P = 1024;
[[vk::constant_id(9)]] public const uint SMEM_R = 136;
[[vk::constant_id(10)]] public const uint ALIGNED = 0; // every key and value row starts 16-byte aligned

static const uint KEYS = 8; // a thread's keys in each block; must match ATTENTION_VECTOR_KEYS in attention.cpp
static const uint RED = 16;

public struct SharedQ<T>
{
    public static groupshared T smem[D];
}

// a block's scores, then its probabilities; at the end, every thread's output columns
public struct SharedP<A>
{
    public static groupshared A smem[SMEM_P];
}

// combine's WG values, then the WG / RED they reduce to
public struct SharedR<A>
{
    public static groupshared A smem[SMEM_R];
}

void loadPiece<T : ITorchVulkan, let VEC : int>(uint64_t address, uint i, out T.Accum x[VEC])
{
    if (ALIGNED == 1)
    {
        uint4 w = ((uint4*)address)[i / VEC];
        [ForceUnroll] for (int e = 0; e < VEC; e++) x[e] = pieceElement<T>(w, e).toAccum();
    }
    else
    {
        [ForceUnroll] for (int e = 0; e < VEC; e++) x[e] = ((T*)address)[i + e].toAccum();
    }
}

T.Accum combine<T : ITorchVulkan>(uint t, T.Accum value, bool sum)
{
    typealias A = T.Accum;
    SharedR<A>.smem[t] = value;
    GroupMemoryBarrierWithGroupSync();
    if (t < WG / RED)
    {
        A part = SharedR<A>.smem[t * RED];
        for (uint i = 1; i < RED; i++)
        {
            A x = SharedR<A>.smem[t * RED + i];
            part = sum ? part + x : A.ext_max(part, x);
        }
        SharedR<A>.smem[WG + t] = part;
    }
    GroupMemoryBarrierWithGroupSync();
    A all = SharedR<A>.smem[WG];
    for (uint i = 1; i < WG / RED; i++)
    {
        A x = SharedR<A>.smem[WG + i];
        all = sum ? all + x : A.ext_max(all, x);
    }
    return all;
}

// a workgroup takes one query row: its threads split each block's keys, then its values and the output's columns
[shader("compute")]
[numthreads(WG, 1, 1)]
void attention_vector_main<T : ITorchVulkan, let VEC : int>(
    uint3 wg : SV_GroupID,
    uint t : SV_GroupIndex,
    uniform AttentionPushConstants pcs)
{
    typealias A = T.Accum;
    T* q = (T*)pcs.q;

    ForwardExtras extras = forwardExtras(pcs.metadata, HAS_BIAS == 1);
    uint row = firstRow(wg.x, 1, pcs.L, CAUSAL == 1);
    uint h = wg.y;
    uint b = wg.z;
    uint q_base = b * pcs.q_batch + h * pcs.q_head + row * pcs.q_row;
    uint k_base = b * pcs.k_batch + (h / GROUP) * pcs.k_head;
    uint v_base = b * pcs.v_batch + (h / GROUP) * pcs.v_head;

    const uint BLOCK = WG * KEYS;
    const uint O_ROWS = WG / O_THREADS;
    uint oc = t % O_THREADS;
    uint orow = t / O_THREADS;

    for (uint d = t; d < D; d += WG) SharedQ<T>.smem[d] = q[q_base + d];
    GroupMemoryBarrierWithGroupSync();

    A lowest = maskedScore<A>();
    A scale = A.castFromF32(pcs.scale);
    A m = lowest;
    A l = A.ext_zero();
    A o[O_COLS][VEC];
    [unroll] for (uint c = 0; c < O_COLS; c++)
    {
        [ForceUnroll] for (int e = 0; e < VEC; e++) o[c][e] = A.ext_zero();
    }

    uint end = CAUSAL == 1 ? min(pcs.S, row + 1) : pcs.S;
    for (uint c0 = 0; c0 < end; c0 += BLOCK)
    {
        uint count = min(end - c0, BLOCK);
        A block_max = lowest;
        for (uint j = t; j < count; j += WG)
        {
            uint key = min(c0 + j, pcs.S - 1);
            uint src = k_base + key * pcs.k_row;
            A dot = A.ext_zero();
            for (uint d = 0; d < D; d += VEC)
            {
                A x[VEC];
                loadPiece<T, VEC>(pcs.k, src + d, x);
                [ForceUnroll] for (int e = 0; e < VEC; e++) dot = dot + SharedQ<T>.smem[d + e].toAccum() * x[e];
            }
            A bias = A.ext_zero();
            if (HAS_BIAS == 1) bias = biasAt<T>(pcs.bias, b, h, row, key, pcs.L, pcs.S, extras.bias_strides);
            A value = score<T>(dot, scale, HAS_BIAS == 1, bias);
            SharedP<A>.smem[j] = value;
            block_max = A.ext_max(block_max, value);
        }

        A m_new = A.ext_max(m, combine<T>(t, block_max, false));
        bool empty = A.ext_eq(m_new, lowest);
        A alpha = empty ? A.ext_one() : A.ext_exp(m - m_new);
        m = m_new;
        l = l * alpha;
        for (uint j = t; j < count; j += WG)
        {
            A s = SharedP<A>.smem[j];
            A p = (empty || A.ext_eq(s, lowest)) ? A.ext_zero() : A.ext_exp(s - m_new);
            l = l + p;
            SharedP<A>.smem[j] = p;
        }
        GroupMemoryBarrierWithGroupSync();

        [unroll] for (uint c = 0; c < O_COLS; c++)
        {
            [ForceUnroll] for (int e = 0; e < VEC; e++) o[c][e] = o[c][e] * alpha;
        }
        for (uint j = orow; j < count; j += O_ROWS)
        {
            A p = SharedP<A>.smem[j];
            uint src = v_base + min(c0 + j, pcs.S - 1) * pcs.v_row;
            [unroll] for (uint c = 0; c < O_COLS; c++)
            {
                A x[VEC];
                loadPiece<T, VEC>(pcs.v, src + min(oc + c * O_THREADS, DV / VEC - 1) * VEC, x);
                [ForceUnroll] for (int e = 0; e < VEC; e++) o[c][e] = o[c][e] + p * x[e];
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    A total = combine<T>(t, l, true);
    bool attends = A.ext_gt(total, A.ext_zero());
    // a row that attends to nothing gets a logsumexp of +inf
    if (t == 0) ((A*)pcs.lse)[(b * pcs.heads + h) * pcs.L + row] = attends ? m + A.ext_log(total) : positiveInfinity<A>();

    [unroll] for (uint c = 0; c < O_COLS; c++)
    {
        [ForceUnroll] for (int e = 0; e < VEC; e++) SharedP<A>.smem[(t * O_COLS + c) * VEC + e] = o[c][e];
    }
    GroupMemoryBarrierWithGroupSync();

    if (orow != 0) return;
    uint out_base = b * pcs.out_batch + h * pcs.out_head + row * pcs.out_row;
    [unroll] for (uint c = 0; c < O_COLS; c++)
    {
        uint g = oc + c * O_THREADS;
        [ForceUnroll] for (int e = 0; e < VEC; e++)
        {
            A value = A.ext_zero();
            for (uint r = 0; r < O_ROWS; r++) value = value + SharedP<A>.smem[((r * O_THREADS + oc) * O_COLS + c) * VEC + e];
            value = attends ? value / total : A.ext_zero();
            if (g < DV / VEC) ((T*)pcs.out)[out_base + g * VEC + e] = T.fromAccum(value);
        }
    }
}
