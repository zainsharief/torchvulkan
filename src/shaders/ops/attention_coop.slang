module attention_coop;

__exported import core.dtype;
import helpers.attention;

[[vk::constant_id(0)]] public const uint WG = 128;
[[vk::constant_id(1)]] public const uint SUBGROUP_SIZE = 32;
[[vk::constant_id(2)]] public const uint BR = 16;
[[vk::constant_id(3)]] public const uint BC = 32;
[[vk::constant_id(4)]] public const uint D = 64;
[[vk::constant_id(5)]] public const uint DV = 64;
[[vk::constant_id(6)]] public const uint DP = 64;
[[vk::constant_id(7)]] public const uint DVP = 64;
[[vk::constant_id(8)]] public const uint GROUP = 1;
[[vk::constant_id(9)]] public const uint HAS_BIAS = 0;
[[vk::constant_id(10)]] public const uint CAUSAL = 0;
[[vk::constant_id(11)]] public const uint BLOCK_SIZE = 16;
[[vk::constant_id(14)]] public const uint VG = 1;
[[vk::constant_id(15)]] public const uint RB = 1;
[[vk::constant_id(16)]] public const uint SPLITS = 1;
[[vk::constant_id(17)]] public const uint SPLIT_KEYS = 0;
[[vk::constant_id(18)]] public const uint MODE = 1;
[[vk::constant_id(24)]] public const uint SMEM_KV = 1;
[[vk::constant_id(25)]] public const uint SMEM_S = 1;
[[vk::constant_id(26)]] public const uint SMEM_P = 1;
[[vk::constant_id(27)]] public const uint LOADS = 1;
[[vk::constant_id(28)]] public const uint WORD_ROWS = 0; // the rows of q, k and v start and end on 16 bytes

// Slang can't size a CoopMat by a spec constant: scripts/splice_coop_dims.py swaps this placeholder for BLOCK_SIZE,
// so it must only appear in the typealiases below
static const uint COOP_DIM = 1009;

public typealias Accumulator<U : __BuiltinArithmeticType> =
    linalg::CoopMat<U, MemoryScope.Subgroup, COOP_DIM, COOP_DIM, linalg::CoopMatMatrixUse.MatrixAccumulator>;
public typealias FragmentA<T : ICoopElement> =
    linalg::CoopMat<T, MemoryScope.Subgroup, COOP_DIM, COOP_DIM, linalg::CoopMatMatrixUse.MatrixA>;
public typealias FragmentB<T : ICoopElement> =
    linalg::CoopMat<T, MemoryScope.Subgroup, COOP_DIM, COOP_DIM, linalg::CoopMatMatrixUse.MatrixB>;

bool isMasked(uint row, uint key, uint L, uint S)
{
    return key >= S || row >= L || (CAUSAL == 1 && key > row);
}

// Forward. A row group of VG subgroups owns RB blocks of query rows from the scores to the output, so a block of keys
// takes two workgroup barriers however many rows the workgroup covers. The subgroups of a group split the head's columns:
// each sums the scores over its share of q and k, and multiplies the same probabilities into its share of v.
// Shared memory: the workgroup's k and v blocks (and first its query rows) as 16-byte words, then for each subgroup its
// scores [RB * BLOCK_SIZE][BC] and probabilities of the same shape. Rows are padded so a fragment's rows spread over
// the memory's banks: unpadded they collide, and the products wait on the loads.
static const uint LANES = SUBGROUP_SIZE / BLOCK_SIZE; // sharing a row in the softmax
static const uint SVECS = BC * BLOCK_SIZE / SUBGROUP_SIZE / 4; // each lane's vectors of scores per row
static const uint QK_FRAGS = DP / BLOCK_SIZE / VG;
static const uint V_FRAGS = DVP / BLOCK_SIZE / VG;
static const uint KEY_FRAGS = BC / BLOCK_SIZE;
static const uint S_STRIDE = BC / 4 + 1;

groupshared uint4 s_kv[SMEM_KV];

struct SharedScores<A>
{
    static groupshared vector<A, 4> smem[SMEM_S];
}

struct SharedProbs<T>
{
    static groupshared vector<T, 4> smem[SMEM_P];
}

// a probability in the dtype the product reads it in. The row sum takes the converted values, so a driver that truncates
// float16 biases neither, and the plain conversion does where the rest of the library rounds in software.
interface IProbability
{
    associatedtype From;
    static This fromExp(From p);
}

extension half : IProbability
{
    typealias From = float;
    static half fromExp(float p) { return half(p); }
}

extension BFloat16 : IProbability
{
    typealias From = float;
    static BFloat16 fromExp(float p) { return BFloat16.fromAccum(p); }
}

extension float : IProbability
{
    typealias From = float;
    static float fromExp(float p) { return p; }
}

extension double : IProbability
{
    typealias From = double;
    static double fromExp(double p) { return p; }
}

uint elementsPerWord<T>() { return 16 / sizeof(T); }
uint kvStride<T>() { return (DP > DVP ? DP : DVP) / elementsPerWord<T>() + 1; }
// coop loads need 16-byte aligned rows, which is two vectors of a 16-bit type
uint pStride<T>() { return BC / 4 + max(elementsPerWord<T>() / 4, 1); }

A shuffleXor<A : __BuiltinArithmeticType>(A x, uint mask)
{
    return spirv_asm {
        OpCapability GroupNonUniformShuffle;
        result:$$A = OpGroupNonUniformShuffleXor Subgroup $x $mask;
    };
}

// constant masks let the compiler move lanes without shared memory
A rowMax<A : ITorchVulkan & __BuiltinArithmeticType>(A x)
{
    if (LANES > 1) x = max(x, shuffleXor<A>(x, 1));
    if (LANES > 2) x = max(x, shuffleXor<A>(x, 2));
    if (LANES > 4) x = max(x, shuffleXor<A>(x, 4));
    return x;
}

A rowSum<A : ITorchVulkan & __BuiltinArithmeticType>(A x)
{
    if (LANES > 1) x = x + shuffleXor<A>(x, 1);
    if (LANES > 2) x = x + shuffleXor<A>(x, 2);
    if (LANES > 4) x = x + shuffleXor<A>(x, 4);
    return x;
}

// word w of a row: 16 bytes at a time where the rows allow it, else gathered, with zeros past the row's width. The word
// pointer comes straight from the address: AMD's Windows compiler misreads a 16-bit pointer cast to a wider one.
uint4 rowWord<T>(uint64_t address, uint row_start, uint w, uint width)
{
    if (WORD_ROWS == 1)
    {
        if (w * elementsPerWord<T>() >= width) return uint4(0);
        return loadAligned<16>((uint4*)address + row_start / elementsPerWord<T>() + w);
    }
    uint4 word = uint4(0);
    [unroll] for (uint e = 0; e < elementsPerWord<T>(); e++)
    {
        uint d = w * elementsPerWord<T>() + e;
        if (d < width)
        {
            uint i = row_start + d;
            if (sizeof(T) == 2) word[e / 2] |= uint(((uint16_t*)address)[i]) << (16 * (e % 2));
            else if (sizeof(T) == 4) word[e] = ((uint*)address)[i];
            else
            {
                uint2 v = ((uint2*)address)[i];
                word[(2 * e) % 4] = v.x;
                word[(2 * e + 1) % 4] = v.y;
            }
        }
    }
    return word;
}

void loadKeys<T>(uint t, uint c0, uint k_base, uint v_base, AttentionPushConstants pcs, inout uint4 rk[LOADS], inout uint4 rv[LOADS])
{
    uint kw = DP / elementsPerWord<T>();
    uint vw = DVP / elementsPerWord<T>();
    // rows past the end repeat the last one: their scores are masked
    [unroll] for (uint j = 0; j < LOADS; j++)
    {
        uint i = t + j * WG;
        if (i < BC * kw) rk[j] = rowWord<T>(pcs.k, k_base + min(c0 + i / kw, pcs.S - 1) * pcs.k_row, i % kw, D);
    }
    [unroll] for (uint j = 0; j < LOADS; j++)
    {
        uint i = t + j * WG;
        if (i < BC * vw) rv[j] = rowWord<T>(pcs.v, v_base + min(c0 + i / vw, pcs.S - 1) * pcs.v_row, i % vw, DV);
    }
}

void stageKeys<T>(uint t, uint4 rk[LOADS], uint4 rv[LOADS])
{
    uint kw = DP / elementsPerWord<T>();
    uint vw = DVP / elementsPerWord<T>();
    [unroll] for (uint j = 0; j < LOADS; j++)
    {
        uint i = t + j * WG;
        if (i < BC * kw) s_kv[(i / kw) * kvStride<T>() + i % kw] = rk[j];
        if (i < BC * vw) s_kv[(BC + i / vw) * kvStride<T>() + i % vw] = rv[j];
    }
}

void attentionCoop<T : ITorchVulkan & ICoopElement>(uint3 wg, uint t, AttentionPushConstants pcs) where T.Accum : __BuiltinArithmeticType where T : IProbability where T.From == T.Accum
{
    typealias A = T.Accum;

    uint lane = t % SUBGROUP_SIZE;
    uint warp = t / SUBGROUP_SIZE;
    uint group = warp / VG;
    uint part = warp % VG;
    uint r = lane / LANES;
    uint j0 = lane % LANES;

    uint wg_row = wg.x * BR;
    uint row0 = wg_row + group * RB * BLOCK_SIZE;
    uint h = wg.y;
    uint z = wg.z;
    uint b = z / SPLITS;
    uint kvh = h / GROUP;
    uint q_base = b * pcs.q_batch + h * pcs.q_head;
    uint k_base = b * pcs.k_batch + kvh * pcs.k_head;
    uint v_base = b * pcs.v_batch + kvh * pcs.v_head;
    uint4 bias_strides = uint4(pcs.bias_batch, pcs.bias_head, pcs.bias_row, pcs.bias_col);

    const uint WORD = elementsPerWord<T>();
    const uint KVS = kvStride<T>();
    const uint PS = pStride<T>();
    const uint S_SIZE = RB * BLOCK_SIZE * S_STRIDE;
    uint s_off = warp * S_SIZE;
    uint p_off = warp * RB * BLOCK_SIZE * PS;
    // a square of scores space for the rescale and the output: the subgroup's own scores unless others read them
    uint square = VG == 1 ? s_off : WG / SUBGROUP_SIZE * S_SIZE + warp * BLOCK_SIZE * BLOCK_SIZE / 4;

    uint4 rk[LOADS];
    uint4 rv[LOADS];

    uint kv_begin = 0;
    uint kv_end = pcs.S;
    if (SPLITS > 1)
    {
        kv_begin = (z % SPLITS) * SPLIT_KEYS;
        kv_end = min(pcs.S, kv_begin + SPLIT_KEYS);
    }
    if (CAUSAL == 1) kv_end = min(kv_end, wg_row + BR);

    uint qw = DP / WORD;
    for (uint i = t; i < BR * qw; i += WG)
        s_kv[(i / qw) * KVS + i % qw] = rowWord<T>(pcs.q, q_base + min(wg_row + i / qw, pcs.L - 1) * pcs.q_row, i % qw, D);
    loadKeys<T>(t, kv_begin, k_base, v_base, pcs, rk, rv);
    GroupMemoryBarrierWithGroupSync();

    FragmentA<T> q[RB * QK_FRAGS];
    [unroll] for (uint i = 0; i < RB; i++)
    {
        [unroll] for (uint g = 0; g < QK_FRAGS; g++)
            q[i * QK_FRAGS + g] = q[i * QK_FRAGS + g].Load<linalg::CoopMatMatrixLayout.RowMajor>(
                s_kv, (group * RB + i) * BLOCK_SIZE * KVS + (part * QK_FRAGS + g) * BLOCK_SIZE / WORD, KVS);
    }
    GroupMemoryBarrierWithGroupSync();

    Accumulator<A> o[RB * V_FRAGS];
    [unroll] for (uint i = 0; i < RB * V_FRAGS; i++) o[i] = Accumulator<A>(A.ext_zero());
    A lowest = maskedScore<A>();
    A scale = A.castFromF32(pcs.scale);
    A m[RB];
    A l[RB];
    [unroll] for (uint i = 0; i < RB; i++)
    {
        m[i] = lowest;
        l[i] = A.ext_zero();
    }

    for (uint c0 = kv_begin; c0 < kv_end; c0 += BC)
    {
        stageKeys<T>(t, rk, rv);
        GroupMemoryBarrierWithGroupSync();
        // the next keys load while these multiply
        if (c0 + BC < kv_end) loadKeys<T>(t, c0 + BC, k_base, v_base, pcs, rk, rv);

        Accumulator<A> s_acc[RB * KEY_FRAGS];
        [unroll] for (uint i = 0; i < RB * KEY_FRAGS; i++) s_acc[i] = Accumulator<A>(A.ext_zero());
        [unroll] for (uint g = 0; g < QK_FRAGS; g++)
        {
            [unroll] for (uint c = 0; c < KEY_FRAGS; c++)
            {
                FragmentB<T> fb;
                fb = fb.Load<linalg::CoopMatMatrixLayout.ColumnMajor>(s_kv, c * BLOCK_SIZE * KVS + (part * QK_FRAGS + g) * BLOCK_SIZE / WORD, KVS);
                [unroll] for (uint i = 0; i < RB; i++)
                    s_acc[i * KEY_FRAGS + c] = linalg::coopMatMulAdd<A, false>(q[i * QK_FRAGS + g], fb, s_acc[i * KEY_FRAGS + c]);
            }
        }
        [unroll] for (uint i = 0; i < RB; i++)
        {
            [unroll] for (uint c = 0; c < KEY_FRAGS; c++)
                s_acc[i * KEY_FRAGS + c].Store<linalg::CoopMatMatrixLayout.RowMajor>(
                    SharedScores<A>.smem, s_off + i * BLOCK_SIZE * S_STRIDE + c * BLOCK_SIZE / 4, S_STRIDE);
        }
        if (VG == 1) GroupMemoryBarrierWithWaveSync();
        else GroupMemoryBarrierWithGroupSync();

        vector<A, 4> s[RB * SVECS];
        A alpha[RB];
        bool moved = false;
        [unroll] for (uint i = 0; i < RB; i++)
        {
            uint row = row0 + i * BLOCK_SIZE + r;
            A block_max = lowest;
            [unroll] for (uint n = 0; n < SVECS; n++)
            {
                uint at = (i * BLOCK_SIZE + r) * S_STRIDE + j0 * SVECS + n;
                vector<A, 4> dots = SharedScores<A>.smem[group * VG * S_SIZE + at];
                [unroll] for (uint g = 1; g < VG; g++) dots = dots + SharedScores<A>.smem[(group * VG + g) * S_SIZE + at];
                [ForceUnroll] for (uint e = 0; e < 4; e++)
                {
                    uint key = c0 + (j0 * SVECS + n) * 4 + e;
                    A value = dots[e] * scale;
                    if (HAS_BIAS == 1) value = score<T>(dots[e], scale, true, biasAt<T>(pcs.bias, b, h, row, key, pcs.L, pcs.S, bias_strides));
                    if (isMasked(row, key, pcs.L, pcs.S)) value = lowest;
                    dots[e] = value;
                    // a NaN that the maximum drops still reaches the row's sum
                    block_max = max(block_max, value);
                }
                s[i * SVECS + n] = dots;
            }
            A m_new = max(m[i], rowMax<A>(block_max));
            alpha[i] = A.ext_eq(m_new, lowest) ? A.ext_one() : A.ext_exp(m[i] - m_new);
            moved = moved || !A.ext_eq(m_new, m[i]);
            m[i] = m_new;
        }
        [unroll] for (uint i = 0; i < RB; i++)
        {
            A sum = A.ext_zero();
            [unroll] for (uint n = 0; n < SVECS; n++)
            {
                vector<T, 4> probs;
                [ForceUnroll] for (uint e = 0; e < 4; e++)
                {
                    A value = s[i * SVECS + n][e];
                    // the sum takes P as the product reads it, rounded to T
                    T rounded = T.fromExp(A.ext_eq(value, lowest) ? A.ext_zero() : A.ext_exp(value - m[i]));
                    probs[e] = rounded;
                    sum = sum + rounded.toAccum();
                }
                SharedProbs<T>.smem[p_off + (i * BLOCK_SIZE + r) * PS + j0 * SVECS + n] = probs;
            }
            l[i] = l[i] * alpha[i] + sum;
        }
        GroupMemoryBarrierWithWaveSync();
        FragmentA<T> p[RB * KEY_FRAGS];
        [unroll] for (uint i = 0; i < RB; i++)
        {
            [unroll] for (uint c = 0; c < KEY_FRAGS; c++)
                p[i * KEY_FRAGS + c] = p[i * KEY_FRAGS + c].Load<linalg::CoopMatMatrixLayout.RowMajor>(
                    SharedProbs<T>.smem, p_off + i * BLOCK_SIZE * PS + c * BLOCK_SIZE / 4, PS);
        }

        // what the output summed so far was relative to the old maxima, which rarely move after the first keys
        if (WaveActiveAnyTrue(moved))
        {
            [unroll] for (uint i = 0; i < RB; i++)
            {
                // each lane writes its share of its row's columns, all alpha
                [unroll] for (uint v = j0; v < BLOCK_SIZE / 4; v += LANES)
                    SharedScores<A>.smem[square + r * BLOCK_SIZE / 4 + v] = vector<A, 4>(alpha[i], alpha[i], alpha[i], alpha[i]);
                GroupMemoryBarrierWithWaveSync();
                Accumulator<A> scaled;
                scaled = scaled.Load<linalg::CoopMatMatrixLayout.RowMajor>(SharedScores<A>.smem, square, BLOCK_SIZE / 4);
                [unroll] for (uint g = 0; g < V_FRAGS; g++) o[i * V_FRAGS + g] = o[i * V_FRAGS + g] * scaled;
                GroupMemoryBarrierWithWaveSync();
            }
        }

        [unroll] for (uint g = 0; g < V_FRAGS; g++)
        {
            [unroll] for (uint c = 0; c < KEY_FRAGS; c++)
            {
                FragmentB<T> fb;
                fb = fb.Load<linalg::CoopMatMatrixLayout.RowMajor>(s_kv, (BC + c * BLOCK_SIZE) * KVS + (part * V_FRAGS + g) * BLOCK_SIZE / WORD, KVS);
                [unroll] for (uint i = 0; i < RB; i++) o[i * V_FRAGS + g] = linalg::coopMatMulAdd<A, false>(p[i * KEY_FRAGS + c], fb, o[i * V_FRAGS + g]);
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    uint out_base = z * pcs.out_batch + h * pcs.out_head;
    [unroll] for (uint i = 0; i < RB; i++)
    {
        uint row = row0 + i * BLOCK_SIZE + r;
        A total = rowSum<A>(l[i]);
        bool attended = !A.ext_eq(total, A.ext_zero());
        // a row that attends to nothing gets a logsumexp of +inf
        if (part == 0 && j0 == 0 && row < pcs.L)
            ((A*)pcs.lse)[(z * pcs.heads + h) * pcs.L + row] = attended ? m[i] + A.ext_log(total) : positiveInfinity<A>();
        A inverse = attended ? A.ext_one() / total : A.ext_zero();

        [unroll] for (uint g = 0; g < V_FRAGS; g++)
        {
            o[i * V_FRAGS + g].Store<linalg::CoopMatMatrixLayout.RowMajor>(SharedScores<A>.smem, square, BLOCK_SIZE / 4);
            GroupMemoryBarrierWithWaveSync();
            [unroll] for (uint c = j0; c < BLOCK_SIZE; c += LANES)
            {
                uint d = (part * V_FRAGS + g) * BLOCK_SIZE + c;
                if (row < pcs.L && d < DV)
                {
                    A value = SharedScores<A>.smem[square + r * BLOCK_SIZE / 4 + c / 4][c % 4] * inverse;
                    uint index = out_base + row * pcs.out_row + d;
                    if (SPLITS > 1) ((A*)pcs.out)[index] = value;
                    else ((T*)pcs.out)[index] = T.fromAccum(value);
                }
            }
            GroupMemoryBarrierWithWaveSync();
        }
    }
}

// Backward. With P = exp(scores - lse), dP = dO V^T and dS = P * (dP - delta): dV = P^T dO, dK = dS^T Q, dQ = dS K.
// Both modes are one algorithm. The workgroup owns rows (MODE 1: keys, whose rows are k | v side by side; MODE 2: query
// rows, q | dO) and streams blocks of the other side's rows, staged as in the forward. A row group's subgroups take its
// rows times the block for the scores and dP, turn them into P and dS lane by lane, and multiply those into the block
// again for their gradients, so everything but the staging stays inside the group.
// A group of VG > 1 splits the columns, each subgroup then holding columns of only one of the two sides.
static const uint PAIR_FRAGS = (DP + DVP) / BLOCK_SIZE;
static const uint IN_FRAGS = PAIR_FRAGS / VG;
static const uint GRAD_FRAGS = MODE == 1 ? IN_FRAGS : QK_FRAGS;
static const uint SCORE_PARTS = DP / BLOCK_SIZE / IN_FRAGS; // the subgroups of a group that sum the scores, for VG > 1
static const uint SUMS = VG == 1 ? 2 : 1;                   // what a subgroup sums: scores and dP, or one of them
static const uint PROBS = MODE == 1 ? 2 : 1;                // what its gradients read: dS and P, or dS

uint pairStride<T>() { return (DP + DVP) / elementsPerWord<T>() + 1; }

// word w of a row of two tensors side by side, the second starting at column DP
uint4 pairWord<T>(uint64_t first, uint64_t second, uint row, uint w)
{
    uint split = DP / elementsPerWord<T>();
    if (w < split) return rowWord<T>(first, row * D, w, D);
    return rowWord<T>(second, row * DV, w - split, DV);
}

void loadPairs<T>(uint t, uint64_t first, uint64_t second, uint base, uint row0, uint rows, inout uint4 words[LOADS])
{
    uint width = (DP + DVP) / elementsPerWord<T>();
    // rows past the end repeat the last one: their scores are masked
    [unroll] for (uint j = 0; j < LOADS; j++)
    {
        uint i = t + j * WG;
        if (i < BC * width) words[j] = pairWord<T>(first, second, base + min(row0 + i / width, rows - 1), i % width);
    }
}

// four streamed query rows' logsumexp (the first BC / 4 threads) or delta (the next BC / 4)
vector<A, 4> loadStats<A : ITorchVulkan & __BuiltinArithmeticType>(uint t, uint base, uint row0, AttentionBackwardPushConstants pcs)
{
    vector<A, 4> stats = vector<A, 4>(A.ext_zero());
    if (MODE == 1 && t < BC / 2)
    {
        A* from = (A*)(t < BC / 4 ? pcs.lse : pcs.delta);
        [ForceUnroll] for (uint e = 0; e < 4; e++) stats[e] = from[base + min(row0 + t % (BC / 4) * 4 + e, pcs.L - 1)];
    }
    return stats;
}

void attentionCoopBackward<T : ITorchVulkan & ICoopElement>(uint3 wg, uint t, AttentionBackwardPushConstants pcs) where T.Accum : __BuiltinArithmeticType where T : IProbability where T.From == T.Accum
{
    typealias A = T.Accum;

    uint lane = t % SUBGROUP_SIZE;
    uint warp = t / SUBGROUP_SIZE;
    uint group = warp / VG;
    uint part = warp % VG;
    uint r = lane / LANES;
    uint j0 = lane % LANES;

    uint wg_row = wg.x * BR;
    uint row0 = wg_row + group * RB * BLOCK_SIZE;
    uint b = wg.z;
    uint kvh = MODE == 1 ? wg.y : wg.y / GROUP;
    uint kv_base = (b * (pcs.heads / GROUP) + kvh) * pcs.S;
    uint q_head = b * pcs.heads + (MODE == 1 ? wg.y * GROUP : wg.y);
    uint own_rows = MODE == 1 ? pcs.S : pcs.L;
    uint own_base = MODE == 1 ? kv_base : q_head * pcs.L;
    uint64_t own_first = MODE == 1 ? pcs.k : pcs.q;
    uint64_t own_second = MODE == 1 ? pcs.v : pcs.grad_out;
    uint rows = MODE == 1 ? pcs.L : pcs.S;
    uint64_t first = MODE == 1 ? pcs.q : pcs.k;
    uint64_t second = MODE == 1 ? pcs.grad_out : pcs.v;
    uint4 bias_strides = uint4(pcs.bias_batch, pcs.bias_head, pcs.bias_row, pcs.bias_col);

    // causal: keys are read by the rows from theirs on, and rows read the keys up to theirs
    uint begin = MODE == 1 && CAUSAL == 1 ? wg_row / BC * BC : 0;
    uint end = MODE == 2 && CAUSAL == 1 ? min(rows, wg_row + BR) : rows;
    uint per_head = begin < end ? (end - begin + BC - 1) / BC : 0;
    uint blocks = MODE == 1 ? per_head * GROUP : per_head;

    const uint WORD = elementsPerWord<T>();
    const uint KVS = pairStride<T>();
    const uint PS = pStride<T>();
    const uint S_SIZE = RB * BLOCK_SIZE * S_STRIDE;
    const uint P_SIZE = RB * BLOCK_SIZE * PS;
    uint s_off = warp * SUMS * S_SIZE;
    uint p_off = warp * PROBS * P_SIZE;

    const uint STATS = WG / SUBGROUP_SIZE * SUMS * S_SIZE; // past the scores: lse[BC], delta[BC]

    uint4 words[LOADS];
    [unroll] for (uint j = 0; j < LOADS; j++) words[j] = uint4(0);
    vector<A, 4> stats = vector<A, 4>(A.ext_zero());
    uint width = (DP + DVP) / WORD;
    for (uint i = t; i < BR * width; i += WG)
        s_kv[(i / width) * KVS + i % width] = pairWord<T>(own_first, own_second, own_base + min(wg_row + i / width, own_rows - 1), i % width);
    if (blocks > 0)
    {
        uint base = MODE == 1 ? q_head * pcs.L : kv_base;
        loadPairs<T>(t, first, second, base, begin, rows, words);
        stats = loadStats<A>(t, base, begin, pcs);
    }

    // MODE 2's rows are the owned ones
    A own_lse[RB];
    A own_delta[RB];
    [unroll] for (uint i = 0; i < RB; i++)
    {
        uint at = own_base + min(row0 + i * BLOCK_SIZE + r, own_rows - 1);
        own_lse[i] = MODE == 2 ? ((A*)pcs.lse)[at] : A.ext_zero();
        own_delta[i] = MODE == 2 ? ((A*)pcs.delta)[at] : A.ext_zero();
    }
    GroupMemoryBarrierWithGroupSync();

    FragmentA<T> own[RB * IN_FRAGS];
    [unroll] for (uint i = 0; i < RB; i++)
    {
        [unroll] for (uint g = 0; g < IN_FRAGS; g++)
            own[i * IN_FRAGS + g] = own[i * IN_FRAGS + g].Load<linalg::CoopMatMatrixLayout.RowMajor>(
                s_kv, (group * RB + i) * BLOCK_SIZE * KVS + (part * IN_FRAGS + g) * BLOCK_SIZE / WORD, KVS);
    }
    GroupMemoryBarrierWithGroupSync();

    Accumulator<A> grad[RB * GRAD_FRAGS];
    [unroll] for (uint i = 0; i < RB * GRAD_FRAGS; i++) grad[i] = Accumulator<A>(A.ext_zero());
    A lowest = maskedScore<A>();
    A scale = A.castFromF32(pcs.scale);

    for (uint n = 0; n < blocks; n++)
    {
        uint h = MODE == 1 ? wg.y * GROUP + n / per_head : wg.y;
        uint c0 = begin + n % per_head * BC;
        if (MODE == 1 && t < BC / 2) SharedScores<A>.smem[STATS + t] = stats;
        [unroll] for (uint j = 0; j < LOADS; j++)
        {
            uint i = t + j * WG;
            if (i < BC * width) s_kv[(i / width) * KVS + i % width] = words[j];
        }
        GroupMemoryBarrierWithGroupSync();
        // the next block loads while this one multiplies
        if (n + 1 < blocks)
        {
            uint base = MODE == 1 ? (q_head + (n + 1) / per_head) * pcs.L : kv_base;
            loadPairs<T>(t, first, second, base, begin + (n + 1) % per_head * BC, rows, words);
            stats = loadStats<A>(t, base, begin + (n + 1) % per_head * BC, pcs);
        }

        Accumulator<A> sums[SUMS * RB * KEY_FRAGS];
        [unroll] for (uint i = 0; i < SUMS * RB * KEY_FRAGS; i++) sums[i] = Accumulator<A>(A.ext_zero());
        [unroll] for (uint g = 0; g < IN_FRAGS; g++)
        {
            uint side = SUMS == 2 && g >= DP / BLOCK_SIZE ? 1 : 0;
            [unroll] for (uint c = 0; c < KEY_FRAGS; c++)
            {
                FragmentB<T> fb;
                fb = fb.Load<linalg::CoopMatMatrixLayout.ColumnMajor>(s_kv, c * BLOCK_SIZE * KVS + (part * IN_FRAGS + g) * BLOCK_SIZE / WORD, KVS);
                [unroll] for (uint i = 0; i < RB; i++)
                {
                    uint at = (side * RB + i) * KEY_FRAGS + c;
                    sums[at] = linalg::coopMatMulAdd<A, false>(own[i * IN_FRAGS + g], fb, sums[at]);
                }
            }
        }
        [unroll] for (uint i = 0; i < SUMS * RB; i++)
        {
            [unroll] for (uint c = 0; c < KEY_FRAGS; c++)
                sums[i * KEY_FRAGS + c].Store<linalg::CoopMatMatrixLayout.RowMajor>(
                    SharedScores<A>.smem, s_off + i * BLOCK_SIZE * S_STRIDE + c * BLOCK_SIZE / 4, S_STRIDE);
        }
        if (VG == 1) GroupMemoryBarrierWithWaveSync();
        else GroupMemoryBarrierWithGroupSync();

        vector<A, 4> lse[SVECS];
        vector<A, 4> delta[SVECS];
        [unroll] for (uint n4 = 0; n4 < SVECS; n4++)
        {
            lse[n4] = MODE == 1 ? SharedScores<A>.smem[STATS + j0 * SVECS + n4] : vector<A, 4>(A.ext_zero());
            delta[n4] = MODE == 1 ? SharedScores<A>.smem[STATS + BC / 4 + j0 * SVECS + n4] : vector<A, 4>(A.ext_zero());
        }
        [unroll] for (uint i = 0; i < RB; i++)
        {
            uint own_row = row0 + i * BLOCK_SIZE + r;
            [unroll] for (uint n4 = 0; n4 < SVECS; n4++)
            {
                uint at = (i * BLOCK_SIZE + r) * S_STRIDE + j0 * SVECS + n4;
                vector<A, 4> dots;
                vector<A, 4> dp;
                if (VG == 1)
                {
                    dots = SharedScores<A>.smem[s_off + at];
                    dp = SharedScores<A>.smem[s_off + S_SIZE + at];
                }
                else
                {
                    uint first_part = group * VG * S_SIZE + at;
                    dots = SharedScores<A>.smem[first_part];
                    [unroll] for (uint g = 1; g < SCORE_PARTS; g++) dots = dots + SharedScores<A>.smem[first_part + g * S_SIZE];
                    dp = SharedScores<A>.smem[first_part + SCORE_PARTS * S_SIZE];
                    [unroll] for (uint g = SCORE_PARTS + 1; g < VG; g++) dp = dp + SharedScores<A>.smem[first_part + g * S_SIZE];
                }
                vector<T, 4> p4;
                vector<T, 4> ds4;
                [ForceUnroll] for (uint e = 0; e < 4; e++)
                {
                    uint other = c0 + (j0 * SVECS + n4) * 4 + e;
                    uint row = MODE == 1 ? other : own_row;
                    uint key = MODE == 1 ? own_row : other;
                    A bias = A.ext_zero();
                    if (HAS_BIAS == 1) bias = biasAt<T>(pcs.bias, b, h, row, key, pcs.L, pcs.S, bias_strides);
                    A s = score<T>(dots[e], scale, HAS_BIAS == 1, bias);
                    A row_lse = MODE == 1 ? lse[n4][e] : own_lse[i];
                    // a row that attends to nothing has every score masked
                    bool masked = isMasked(row, key, pcs.L, pcs.S) || A.ext_eq(s, lowest) || A.ext_eq(row_lse, positiveInfinity<A>());
                    A p = masked ? A.ext_zero() : A.ext_exp(s - row_lse);
                    p4[e] = T.fromExp(p);
                    ds4[e] = T.fromExp(masked ? A.ext_zero() : p * (dp[e] - (MODE == 1 ? delta[n4][e] : own_delta[i])));
                }
                uint to = p_off + (i * BLOCK_SIZE + r) * PS + j0 * SVECS + n4;
                SharedProbs<T>.smem[to] = ds4;
                if (PROBS == 2) SharedProbs<T>.smem[to + P_SIZE] = p4;
            }
        }
        GroupMemoryBarrierWithWaveSync();

        // dK and dQ take dS times the first tensor's columns, dV takes P times the second's
        [unroll] for (uint c = 0; c < KEY_FRAGS; c++)
        {
            FragmentA<T> fa[SUMS * RB];
            [unroll] for (uint i = 0; i < SUMS * RB; i++)
            {
                uint side = MODE == 2 ? 0 : SUMS == 2 ? i / RB : part / SCORE_PARTS > 0 ? 1 : 0;
                if (MODE == 1 || i < RB)
                    fa[i] = fa[i].Load<linalg::CoopMatMatrixLayout.RowMajor>(
                        SharedProbs<T>.smem, p_off + side * P_SIZE + (i % RB) * BLOCK_SIZE * PS + c * BLOCK_SIZE / 4, PS);
            }
            [unroll] for (uint g = 0; g < GRAD_FRAGS; g++)
            {
                uint side = MODE == 1 && SUMS == 2 && g >= DP / BLOCK_SIZE ? 1 : 0;
                FragmentB<T> fb;
                fb = fb.Load<linalg::CoopMatMatrixLayout.RowMajor>(s_kv, c * BLOCK_SIZE * KVS + (part * GRAD_FRAGS + g) * BLOCK_SIZE / WORD, KVS);
                [unroll] for (uint i = 0; i < RB; i++)
                    grad[i * GRAD_FRAGS + g] = linalg::coopMatMulAdd<A, false>(fa[side * RB + i], fb, grad[i * GRAD_FRAGS + g]);
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    [unroll] for (uint i = 0; i < RB; i++)
    {
        uint row = row0 + i * BLOCK_SIZE + r;
        [unroll] for (uint g = 0; g < GRAD_FRAGS; g++)
        {
            grad[i * GRAD_FRAGS + g].Store<linalg::CoopMatMatrixLayout.RowMajor>(SharedScores<A>.smem, s_off, BLOCK_SIZE / 4);
            GroupMemoryBarrierWithWaveSync();
            [unroll] for (uint c = j0; c < BLOCK_SIZE; c += LANES)
            {
                uint d = (part * GRAD_FRAGS + g) * BLOCK_SIZE + c;
                bool value = MODE == 1 && d >= DP;
                uint col = value ? d - DP : d;
                uint columns = value ? DV : D;
                if (row < own_rows && col < columns)
                {
                    A x = SharedScores<A>.smem[s_off + r * BLOCK_SIZE / 4 + c / 4][c % 4];
                    ((T*)(value ? pcs.grad_b : pcs.grad_a))[(own_base + row) * columns + col] = T.fromAccum(value ? x : x * scale);
                }
            }
            GroupMemoryBarrierWithWaveSync();
        }
    }
}

[shader("compute")]
[numthreads(WG, 1, 1)]
void attention_coop_backward_main<T : ITorchVulkan & ICoopElement>(
    uint3 wg : SV_GroupID,
    uint t : SV_GroupIndex,
    uniform AttentionBackwardPushConstants pcs) where T.Accum : __BuiltinArithmeticType where T : IProbability where T.From == T.Accum
{
    attentionCoopBackward<T>(wg, t, pcs);
}

[shader("compute")]
[numthreads(WG, 1, 1)]
void attention_coop_main<T : ITorchVulkan & ICoopElement>(
    uint3 wg : SV_GroupID,
    uint t : SV_GroupIndex,
    uniform AttentionPushConstants pcs) where T.Accum : __BuiltinArithmeticType where T : IProbability where T.From == T.Accum
{
    attentionCoop<T>(wg, t, pcs);
}
