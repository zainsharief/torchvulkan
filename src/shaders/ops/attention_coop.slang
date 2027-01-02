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
[[vk::constant_id(28)]] public const uint ALIGNED = 0; // every operand row starts and ends on 16 bytes
[[vk::constant_id(29)]] public const uint DROPOUT = 0;
[[vk::constant_id(30)]] public const uint SMEM_KEPT = 1;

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
static const uint SQUARE_COLS = BLOCK_SIZE / 4; // a fragment in shared memory, as vectors
static const uint SQUARE = BLOCK_SIZE * SQUARE_COLS;

groupshared uint4 s_kv[SMEM_KV];

struct SharedScores<A>
{
    static groupshared vector<A, 4> smem[SMEM_S];
}

struct SharedProbs<T>
{
    static groupshared vector<T, 4> smem[SMEM_P];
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
    if (ALIGNED == 1)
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

// the rows of one head
struct HeadRows
{
    uint64_t address;
    uint base;
    uint stride;

    __init(uint64_t address, uint3 strides, uint b, uint h)
    {
        this.address = address;
        base = b * strides.x + h * strides.y;
        stride = strides.z;
    }

    uint4 word<T>(uint row, uint w, uint width) { return rowWord<T>(address, base + row * stride, w, width); }
}

vector<T, 4> fromAccum4<T : ITorchVulkan>(vector<T.Accum, 4> x)
{
    return vector<T, 4>(T.fromAccum(x[0]), T.fromAccum(x[1]), T.fromAccum(x[2]), T.fromAccum(x[3]));
}

// columns col .. col + 3 of a row, which are past its end from columns on
void storeColumns<T>(uint64_t row, uint col, uint columns, vector<T, 4> x)
{
    if (ALIGNED == 1)
    {
        if (col < columns) storeAligned<4 * sizeof(T)>((vector<T, 4>*)(row + col * sizeof(T)), x);
        return;
    }
    [ForceUnroll] for (uint e = 0; e < 4; e++)
    {
        if (col + e < columns) ((T*)row)[col + e] = x[e];
    }
}

void loadKeys<T>(uint t, uint c0, HeadRows k, HeadRows v, uint S, inout uint4 rk[LOADS], inout uint4 rv[LOADS])
{
    uint kw = DP / elementsPerWord<T>();
    uint vw = DVP / elementsPerWord<T>();
    // rows past the end repeat the last one: their scores are masked
    [unroll] for (uint j = 0; j < LOADS; j++)
    {
        uint i = t + j * WG;
        if (i < BC * kw) rk[j] = k.word<T>(min(c0 + i / kw, S - 1), i % kw, D);
    }
    [unroll] for (uint j = 0; j < LOADS; j++)
    {
        uint i = t + j * WG;
        if (i < BC * vw) rv[j] = v.word<T>(min(c0 + i / vw, S - 1), i % vw, DV);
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

    uint wg_row = firstRow(wg.x, BR, pcs.L, CAUSAL == 1);
    uint row0 = wg_row + group * RB * BLOCK_SIZE;
    uint h = wg.y;
    uint z = wg.z;
    uint b = z / SPLITS;
    uint kvh = h / GROUP;
    ForwardExtras extras = forwardExtras(pcs.metadata, HAS_BIAS == 1 || DROPOUT == 1);
    HeadRows q_rows = HeadRows(pcs.q, uint3(pcs.q_batch, pcs.q_head, pcs.q_row), b, h);
    HeadRows k_rows = HeadRows(pcs.k, uint3(pcs.k_batch, pcs.k_head, pcs.k_row), b, kvh);
    HeadRows v_rows = HeadRows(pcs.v, uint3(pcs.v_batch, pcs.v_head, pcs.v_row), b, kvh);
    uint stream = (b * pcs.heads + h) * pcs.L;

    const uint WORD = elementsPerWord<T>();
    const uint KVS = kvStride<T>();
    const uint PS = pStride<T>();
    const uint S_SIZE = RB * BLOCK_SIZE * S_STRIDE;
    uint s_off = warp * S_SIZE;
    uint p_off = warp * RB * BLOCK_SIZE * PS;
    // a square per row block for the rescale and the output: in the subgroup's own scores unless others read them
    uint squares = VG == 1 ? s_off : WG / SUBGROUP_SIZE * S_SIZE + warp * RB * SQUARE;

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
        s_kv[(i / qw) * KVS + i % qw] = q_rows.word<T>(min(wg_row + i / qw, pcs.L - 1), i % qw, D);
    if (kv_begin < kv_end) loadKeys<T>(t, kv_begin, k_rows, v_rows, pcs.S, rk, rv);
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
        if (c0 + BC < kv_end) loadKeys<T>(t, c0 + BC, k_rows, v_rows, pcs.S, rk, rv);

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
                    if (HAS_BIAS == 1) value = score<T>(dots[e], scale, true, biasAt<T>(pcs.bias, b, h, row, key, pcs.L, pcs.S, extras.bias_strides));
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
            uint kept = 0;
            [unroll] for (uint n = 0; n < SVECS; n++)
            {
                uint key = c0 + (j0 * SVECS + n) * 4;
                if (DROPOUT == 1 && n % 2 == 0) kept = keptKeys(extras.seed, extras.offset, stream + min(row0 + i * BLOCK_SIZE + r, pcs.L - 1), key / 8 * 8, extras.keep);
                vector<T, 4> probs;
                [ForceUnroll] for (uint e = 0; e < 4; e++)
                {
                    A value = s[i * SVECS + n][e];
                    // the sum takes P as the product reads it, rounded to T
                    T rounded = T.fromExp(A.ext_eq(value, lowest) ? A.ext_zero() : A.ext_exp(value - m[i]));
                    sum = sum + rounded.toAccum();
                    if (DROPOUT == 1) rounded = isKept(kept, key % 8 + e) ? T.fromExp(rounded.toAccum() * A.castFromF32(extras.keep_scale)) : T.ext_zero();
                    probs[e] = rounded;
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

        // what the output summed so far was relative to the old maxima, which rarely move after the first keys. Each lane
        // writes its share of its rows' columns, all alpha. Subgroups differ in this, so the barrier is outside the ifs
        bool rescale = WaveActiveAnyTrue(moved);
        if (rescale)
        {
            [unroll] for (uint i = 0; i < RB; i++)
            {
                [unroll] for (uint v = j0; v < BLOCK_SIZE / 4; v += LANES)
                    SharedScores<A>.smem[squares + i * SQUARE + r * BLOCK_SIZE / 4 + v] = vector<A, 4>(alpha[i], alpha[i], alpha[i], alpha[i]);
            }
        }
        GroupMemoryBarrierWithWaveSync();
        if (rescale)
        {
            [unroll] for (uint i = 0; i < RB; i++)
            {
                Accumulator<A> scaled;
                scaled = scaled.Load<linalg::CoopMatMatrixLayout.RowMajor>(SharedScores<A>.smem, squares + i * SQUARE, BLOCK_SIZE / 4);
                [unroll] for (uint g = 0; g < V_FRAGS; g++) o[i * V_FRAGS + g] = o[i * V_FRAGS + g] * scaled;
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

    A inverse[RB];
    [unroll] for (uint i = 0; i < RB; i++)
    {
        uint row = row0 + i * BLOCK_SIZE + r;
        A total = rowSum<A>(l[i]);
        bool attended = !A.ext_eq(total, A.ext_zero());
        // a row that attends to nothing gets a logsumexp of +inf
        if (part == 0 && j0 == 0 && row < pcs.L)
            ((A*)pcs.lse)[(z * pcs.heads + h) * pcs.L + row] = attended ? m[i] + A.ext_log(total) : positiveInfinity<A>();
        inverse[i] = attended ? A.ext_one() / total : A.ext_zero();
    }

    // the fragments go out through shared memory, as many at a time as it holds
    const uint HELD = VG == 1 ? S_SIZE / SQUARE : RB;
    [unroll] for (uint n = 0; n < RB * V_FRAGS; n++)
    {
        uint slot = n % HELD;
        o[n].Store<linalg::CoopMatMatrixLayout.RowMajor>(SharedScores<A>.smem, squares + slot * SQUARE, SQUARE_COLS);
        if (slot + 1 == HELD || n + 1 == RB * V_FRAGS)
        {
            GroupMemoryBarrierWithWaveSync();
            [unroll] for (uint at = j0; at < (slot + 1) * SQUARE_COLS; at += LANES)
            {
                uint held = at / SQUARE_COLS;
                uint i = (n - slot + held) / V_FRAGS;
                uint g = (n - slot + held) % V_FRAGS;
                // a variable index would move the array out of registers on Apple
                A by = inverse[0];
                [unroll] for (uint j = 1; j < RB; j++) by = i == j ? inverse[j] : by;
                vector<A, 4> x = SharedScores<A>.smem[squares + held * SQUARE + r * SQUARE_COLS + at % SQUARE_COLS] * by;
                uint row = row0 + i * BLOCK_SIZE + r;
                uint col = (part * V_FRAGS + g) * BLOCK_SIZE + at % SQUARE_COLS * 4;
                uint64_t index = z * pcs.out_batch + h * pcs.out_head + row * pcs.out_row;
                if (row < pcs.L && SPLITS > 1) storeColumns<A>(pcs.out + index * sizeof(A), col, DV, x);
                if (row < pcs.L && SPLITS == 1) storeColumns<T>(pcs.out + index * sizeof(T), col, DV, fromAccum4<T>(x));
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

// keptKeys for the block's scores, in MODE 1, whose lanes each hold one key of many rows: [BC][BR / 8]
groupshared uint s_kept[SMEM_KEPT];

// word w of a row of two tensors side by side, the second starting at column DP
uint4 pairWord<T>(HeadRows first, HeadRows second, uint row, uint w)
{
    uint split = DP / elementsPerWord<T>();
    return w < split ? first.word<T>(row, w, D) : second.word<T>(row, w - split, DV);
}

void loadPairs<T>(uint t, HeadRows first, HeadRows second, uint row0, uint rows, inout uint4 words[LOADS])
{
    uint width = (DP + DVP) / elementsPerWord<T>();
    // rows past the end repeat the last one: their scores are masked
    [unroll] for (uint j = 0; j < LOADS; j++)
    {
        uint i = t + j * WG;
        if (i < BC * width) words[j] = pairWord<T>(first, second, min(row0 + i / width, rows - 1), i % width);
    }
}

// a lane's share of a row of dO O, whose lanes sum to the row's delta
T.Accum partialDelta<T : ITorchVulkan>(HeadRows grad_out, HeadRows out, uint row, uint lane)
{
    typealias A = T.Accum;
    const uint VEC = elementsPerWord<T>();
    A sum = A.ext_zero();
    for (uint w = lane; w < DVP / VEC; w += LANES)
    {
        uint4 x = grad_out.word<T>(row, w, DV);
        uint4 y = out.word<T>(row, w, DV);
        [unroll] for (uint e = 0; e < VEC; e++) sum = sum + pieceElement<T>(x, e).toAccum() * pieceElement<T>(y, e).toAccum();
    }
    return sum;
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

    uint own_rows = MODE == 1 ? pcs.S : pcs.L;
    uint rows = MODE == 1 ? pcs.L : pcs.S;
    uint wg_row = firstRow(wg.x, BR, own_rows, MODE == 2 && CAUSAL == 1);
    uint row0 = wg_row + group * RB * BLOCK_SIZE;
    uint b = wg.z;
    uint kvh = MODE == 1 ? wg.y : wg.y / GROUP;
    uint qh = MODE == 1 ? wg.y * GROUP : wg.y;
    BackwardStrides st = backwardStrides(pcs.metadata);
    HeadRows q_rows = HeadRows(pcs.q, st.q, b, qh);
    HeadRows grad_out = HeadRows(pcs.grad_out, st.grad_out, b, qh);
    HeadRows k_rows = HeadRows(pcs.k, st.k, b, kvh);
    HeadRows v_rows = HeadRows(pcs.v, st.v, b, kvh);
    uint stats_base = (b * pcs.heads + qh) * pcs.L;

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
        s_kv[(i / width) * KVS + i % width] = pairWord<T>(MODE == 1 ? k_rows : q_rows, MODE == 1 ? v_rows : grad_out, min(wg_row + i / width, own_rows - 1), i % width);
    if (blocks > 0)
    {
        loadPairs<T>(t, MODE == 1 ? q_rows : k_rows, MODE == 1 ? grad_out : v_rows, begin, rows, words);
        stats = loadStats<A>(t, stats_base, begin, pcs);
    }

    // MODE 2's rows are the owned ones; it writes their delta for MODE 1, which runs after it
    A own_lse[RB];
    A own_delta[RB];
    [unroll] for (uint i = 0; i < RB; i++)
    {
        own_lse[i] = A.ext_zero();
        own_delta[i] = A.ext_zero();
        if (MODE == 2)
        {
            uint row = row0 + i * BLOCK_SIZE + r;
            uint at = min(row, pcs.L - 1);
            own_lse[i] = ((A*)pcs.lse)[stats_base + at];
            own_delta[i] = rowSum<A>(partialDelta<T>(grad_out, HeadRows(pcs.out, st.out, b, qh), at, j0));
            if (part == 0 && j0 == 0 && row < pcs.L) ((A*)pcs.delta)[stats_base + row] = own_delta[i];
        }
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
        uint h = MODE == 1 ? qh + n / per_head : qh;
        uint c0 = begin + n % per_head * BC;
        if (MODE == 1 && t < BC / 2) SharedScores<A>.smem[STATS + t] = stats;
        [unroll] for (uint j = 0; j < LOADS; j++)
        {
            uint i = t + j * WG;
            if (i < BC * width) s_kv[(i / width) * KVS + i % width] = words[j];
        }
        if (MODE == 1 && DROPOUT == 1)
        {
            uint stream = (b * pcs.heads + h) * pcs.L;
            for (uint i = t; i < BC * BR / 8; i += WG)
                s_kept[i] = keptKeys(pcs.seed, pcs.offset, stream + min(c0 + i / (BR / 8), pcs.L - 1), wg_row + i % (BR / 8) * 8, pcs.keep);
        }
        GroupMemoryBarrierWithGroupSync();
        // the next block loads while this one multiplies
        if (n + 1 < blocks)
        {
            uint next = begin + (n + 1) % per_head * BC;
            uint next_h = qh + (MODE == 1 ? (n + 1) / per_head : 0);
            if (MODE == 1) loadPairs<T>(t, HeadRows(pcs.q, st.q, b, next_h), HeadRows(pcs.grad_out, st.grad_out, b, next_h), next, rows, words);
            else loadPairs<T>(t, k_rows, v_rows, next, rows, words);
            stats = loadStats<A>(t, (b * pcs.heads + next_h) * pcs.L, next, pcs);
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
            uint kept = 0;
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
                uint other4 = c0 + (j0 * SVECS + n4) * 4;
                // MODE 2's lanes hold consecutive keys of a row, so each draws its own
                if (MODE == 2 && DROPOUT == 1 && n4 % 2 == 0) kept = keptKeys(pcs.seed, pcs.offset, stats_base + min(own_row, pcs.L - 1), other4 / 8 * 8, pcs.keep);
                vector<T, 4> p4;
                vector<T, 4> ds4;
                [ForceUnroll] for (uint e = 0; e < 4; e++)
                {
                    uint other = other4 + e;
                    uint row = MODE == 1 ? other : own_row;
                    uint key = MODE == 1 ? own_row : other;
                    A bias = A.ext_zero();
                    if (HAS_BIAS == 1) bias = biasAt<T>(pcs.bias, b, h, row, key, pcs.L, pcs.S, st.bias);
                    A s = score<T>(dots[e], scale, HAS_BIAS == 1, bias);
                    A row_lse = MODE == 1 ? lse[n4][e] : own_lse[i];
                    // a row that attends to nothing has every score masked
                    bool masked = isMasked(row, key, pcs.L, pcs.S) || A.ext_eq(s, lowest) || A.ext_eq(row_lse, positiveInfinity<A>());
                    A p = masked ? A.ext_zero() : A.ext_exp(s - row_lse);
                    A dropped = p;
                    A grad_p = dp[e];
                    if (DROPOUT == 1)
                    {
                        uint bits = MODE == 1 ? s_kept[(other - c0) * (BR / 8) + (own_row - wg_row) / 8] : kept;
                        A drop = isKept(bits, key % 8) ? A.castFromF32(pcs.keep_scale) : A.ext_zero();
                        dropped = p * drop;
                        grad_p = grad_p * drop;
                    }
                    p4[e] = T.fromExp(dropped);
                    ds4[e] = T.fromExp(masked ? A.ext_zero() : p * (grad_p - (MODE == 1 ? delta[n4][e] : own_delta[i])));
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

    const uint HELD = SUMS * S_SIZE / SQUARE;
    [unroll] for (uint n = 0; n < RB * GRAD_FRAGS; n++)
    {
        uint slot = n % HELD;
        grad[n].Store<linalg::CoopMatMatrixLayout.RowMajor>(SharedScores<A>.smem, s_off + slot * SQUARE, SQUARE_COLS);
        if (slot + 1 == HELD || n + 1 == RB * GRAD_FRAGS)
        {
            GroupMemoryBarrierWithWaveSync();
            [unroll] for (uint at = j0; at < (slot + 1) * SQUARE_COLS; at += LANES)
            {
                uint held = at / SQUARE_COLS;
                uint i = (n - slot + held) / GRAD_FRAGS;
                uint g = (n - slot + held) % GRAD_FRAGS;
                uint row = row0 + i * BLOCK_SIZE + r;
                uint col = (part * GRAD_FRAGS + g) * BLOCK_SIZE + at % SQUARE_COLS * 4;
                bool value = MODE == 1 && col >= DP;
                vector<A, 4> x = SharedScores<A>.smem[s_off + held * SQUARE + r * SQUARE_COLS + at % SQUARE_COLS];
                if (!value) x = x * scale;
                uint3 strides = value ? st.grad_b : st.grad_a;
                uint64_t index = b * strides.x + wg.y * strides.y + row * strides.z;
                uint64_t to = (value ? pcs.grad_b : pcs.grad_a) + index * sizeof(T);
                if (row < own_rows) storeColumns<T>(to, value ? col - DP : col, value ? DV : D, fromAccum4<T>(x));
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
