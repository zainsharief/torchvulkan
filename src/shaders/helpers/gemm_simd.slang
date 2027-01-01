module gemm_simd;

__exported import core.dtype;
__exported import helpers.gemm;
__exported import helpers.unary_ops;

[[vk::constant_id(0)]] public const uint WG_x = 0;
[[vk::constant_id(1)]] public const uint WG_y = 0;
[[vk::constant_id(2)]] public const uint IS_ALIGNED = 1;
[[vk::constant_id(3)]] public const uint HAS_BIAS = 0;
[[vk::constant_id(4)]] public const uint ACTIVATION = 0;
[[vk::constant_id(5)]] public const uint TILE_M = 128;
// conv_simd uses id 6. B's K dimension is the contiguous one (F.linear's w.t()), so its tile loads along K
[[vk::constant_id(7)]] public const uint B_KMAJOR = 0;
// the operands whose runs of 4 are aligned for vector loads (matmul.cpp and conv.cpp): 1 is A, 2 is B, for dot2 1 is both
[[vk::constant_id(9)]] public const uint VEC_LOADS = 0;
// A is M-major (a transposed A, as in a weight gradient grad_out^T @ x): loaded like an N-major B
[[vk::constant_id(10)]] public const uint A_MMAJOR = 0;

public static const int TILE_N = 128;
public static const int TILE_K = 16;
static const int THREAD_SIZE_M_MAX = 8;
static const int THREAD_SIZE_N = 8;

public struct StridedMatrix<T : ITorchVulkan> : IMatmulLoader<T>, IMatmulStore<T>
{
    public uint64_t address;
    public TensorStrides strides;

    public __init(uint64_t address, TensorStrides strides)
    {
        this.address = address;
        this.strides = strides;
    }

    uint offset(uint batch, uint row, uint col)
    {
        uint col_offset = (IS_ALIGNED == 1) ? col : col * strides.col;
        return batch * strides.batch + row * strides.row + col_offset;
    }

    public T load(uint batch, uint row, uint col)
    {
        return T.load(address, offset(batch, row, col));
    }

    public void store(uint batch, uint row, uint col, T value)
    {
        T.store(address, offset(batch, row, col), value);
    }
}

public vector<T.Accum, 4> loadAccumRun<T : ITorchVulkan>(uint64_t address, uint64_t index) where T.Accum : __BuiltinArithmeticType
{
    T.Accum run[4];
    T.loadRun(address, index, run);
    return vector<T.Accum, 4>(run[0], run[1], run[2], run[3]);
}

public struct AccumMatrix<T : ITorchVulkan> : IRunLoader<T.Accum>, IMatmulStore<T.Accum> where T.Accum : __BuiltinArithmeticType
{
    public StridedMatrix<T> matrix;

    public __init(uint64_t address, TensorStrides strides)
    {
        this.matrix = StridedMatrix<T>(address, strides);
    }

    public T.Accum load(uint batch, uint row, uint col)
    {
        return matrix.load(batch, row, col).toAccum();
    }

    public vector<T.Accum, 4> loadRun(uint batch, uint row, uint col)
    {
        return loadAccumRun<T>(matrix.address, matrix.offset(batch, row, col));
    }

    public void store(uint batch, uint row, uint col, T.Accum value)
    {
        matrix.store(batch, row, col, T.fromAccum(value));
    }
}

public struct LinearEpilogue<T : ITorchVulkan, Act : IUnaryOp<T>, Bias : IMatmulLoader<T>> : IMatmulEpilogue<T>
{
    public T alpha;
    public T beta;
    public Bias bias;

    public __init(T alpha, T beta, Bias bias)
    {
        this.alpha = alpha;
        this.beta = beta;
        this.bias = bias;
    }

    public T apply(uint batch, uint row, uint col, T acc)
    {
        T value = T.ext_mul(acc, alpha);
        if (HAS_BIAS == 1) value = T.ext_add(value, T.ext_mul(bias.load(batch, row, col), beta));
        return Act.eval(value);
    }
}

public struct Activation<T : ITorchVulkan> : IUnaryOp<T>
{
    public static T eval(T a)
    {
        switch (ACTIVATION)
        {
        case 1: return ReluOp<T>.eval(a);
        case 2: return GeluOp<T>.eval(a);
        default: return a;
        }
    }
}

static const bool A_RUNS = (VEC_LOADS & 1) != 0;
static const bool B_RUNS = (VEC_LOADS & 2) != 0;
static const uint A_GROUPS = TILE_M / 4;
static const uint B_GROUPS = TILE_N / 4;
static const uint K_GROUPS = TILE_K / 4;
// at most 4 runs a thread: a tile's 512 over 128 threads
static const uint MAX_RUNS = 4;

// the tile's loads into shared memory, as runs of 4 along each operand's contiguous dimension. A run along M (or N) is
// stored as it is; runs along K are transposed into K-major groups, 4 rows (or columns) at a time where they load in vectors
struct TileLoader<T : __BuiltinArithmeticType, A : IRunLoader<T>, B : IRunLoader<T>>
{
    A a;
    B b;
    uint batch, row0, col0, M, N, K, t;

    // a tile inside the matrix loads without checks: a branch per run would keep the loads from being issued together
    vector<T, 4> runA(uint row, uint k, bool inside)
    {
        if (inside && A_RUNS) return a.loadRun(batch, row, k);
        vector<T, 4> run = vector<T, 4>(T(0));
        [unroll] for (uint e = 0; e < 4; e++)
        {
            uint r = A_MMAJOR == 1 ? row + e : row;
            uint c = A_MMAJOR == 1 ? k : k + e;
            if (inside || (r < M && c < K)) run[e] = a.load(batch, r, c);
        }
        return run;
    }

    vector<T, 4> runB(uint k, uint col, bool inside)
    {
        if (inside && B_RUNS) return b.loadRun(batch, k, col);
        vector<T, 4> run = vector<T, 4>(T(0));
        [unroll] for (uint e = 0; e < 4; e++)
        {
            uint r = B_KMAJOR == 1 ? k + e : k;
            uint c = B_KMAJOR == 1 ? col : col + e;
            if (inside || (r < K && c < N)) run[e] = b.load(batch, r, c);
        }
        return run;
    }

    void loadA(uint k0, bool inside, __ref vector<T, 4> smemA[TILE_K * (TILE_M / 4 + 1)])
    {
        const uint ROW = TILE_M / 4 + 1;
        if (A_MMAJOR == 1)
        {
            [ForceUnroll] for (uint p = 0; p < MAX_RUNS; p++)
            {
                uint i = t + p * WG_x * WG_y;
                if (i < TILE_K * A_GROUPS) smemA[i / A_GROUPS * ROW + i % A_GROUPS] = runA(row0 + i % A_GROUPS * 4, k0 + i / A_GROUPS, inside);
            }
        }
        else if (!A_RUNS)
        {
            [ForceUnroll] for (uint p = 0; p < MAX_RUNS; p++)
            {
                uint i = t + p * WG_x * WG_y;
                if (i < TILE_M * K_GROUPS)
                {
                    uint r = i / K_GROUPS;
                    uint k = i % K_GROUPS * 4;
                    vector<T, 4> run = runA(row0 + r, k0 + k, inside);
                    [unroll] for (uint e = 0; e < 4; e++) smemA[(k + e) * ROW + r / 4][r % 4] = run[e];
                }
            }
        }
        else if (t < A_GROUPS * K_GROUPS)
        {
            uint g = t / K_GROUPS;
            uint k = t % K_GROUPS * 4;
            vector<T, 4> rows[4];
            [ForceUnroll] for (uint r = 0; r < 4; r++) rows[r] = runA(row0 + g * 4 + r, k0 + k, inside);
            [ForceUnroll] for (uint e = 0; e < 4; e++) smemA[(k + e) * ROW + g] = vector<T, 4>(rows[0][e], rows[1][e], rows[2][e], rows[3][e]);
        }
    }

    void loadB<let VEC : int>(uint k0, bool inside, __ref vector<T, VEC> smemB[TILE_K * (TILE_N / VEC)])
    {
        if (B_KMAJOR == 0)
        {
            [ForceUnroll] for (uint p = 0; p < MAX_RUNS; p++)
            {
                uint i = t + p * WG_x * WG_y;
                if (i < TILE_K * B_GROUPS) storeB<VEC>(i / B_GROUPS, i % B_GROUPS, runB(k0 + i / B_GROUPS, col0 + i % B_GROUPS * 4, inside), smemB);
            }
        }
        else if (!B_RUNS)
        {
            [ForceUnroll] for (uint p = 0; p < MAX_RUNS; p++)
            {
                uint i = t + p * WG_x * WG_y;
                if (i < TILE_N * K_GROUPS)
                {
                    uint c = i / K_GROUPS;
                    uint k = i % K_GROUPS * 4;
                    vector<T, 4> run = runB(k0 + k, col0 + c, inside);
                    [unroll] for (uint e = 0; e < 4; e++) smemB[((k + e) * TILE_N + c) / VEC][c % VEC] = run[e];
                }
            }
        }
        else if (t < B_GROUPS * K_GROUPS)
        {
            uint g = t / K_GROUPS;
            uint k = t % K_GROUPS * 4;
            vector<T, 4> cols[4];
            [ForceUnroll] for (uint c = 0; c < 4; c++) cols[c] = runB(k0 + k, col0 + g * 4 + c, inside);
            [ForceUnroll] for (uint e = 0; e < 4; e++) storeB<VEC>(k + e, g, vector<T, 4>(cols[0][e], cols[1][e], cols[2][e], cols[3][e]), smemB);
        }
    }

    void storeB<let VEC : int>(uint k, uint g, vector<T, 4> run, __ref vector<T, VEC> smemB[TILE_K * (TILE_N / VEC)])
    {
        [unroll] for (int q = 0; q < 4 / VEC; q++)
        {
            vector<T, VEC> value;
            [unroll] for (int v = 0; v < VEC; v++) value[v] = run[q * VEC + v];
            smemB[(k * TILE_N + g * 4) / VEC + q] = value;
        }
    }
}

public void matmulTile<
    T : __BuiltinArithmeticType,
    let VEC : int,
    A : IRunLoader<T>,
    B : IRunLoader<T>,
    E : IMatmulEpilogue<T>,
    S : IMatmulStore<T>>(
    uint3 li,
    uint3 wg,
    uint batch,
    __ref vector<T, 4> smemA[TILE_K * (TILE_M / 4 + 1)],
    __ref vector<T, VEC> smemB[TILE_K * (TILE_N / VEC)],
    A a,
    B b,
    E epilogue,
    S out,
    uint M,
    uint N,
    uint K)
{
    const int THREAD_SIZE_M = TILE_M / WG_y;
    const int VECTORS_PER_TILE_ROW_N = TILE_N / VEC;
    const int VECTORS_PER_THREAD_ROW_M = THREAD_SIZE_N / VEC;
    // A's tile is stored k-major in groups of 4 rows, so a thread reads its rows 4 at a time
    const uint A_ROW = TILE_M / 4 + 1;

    // 2D: Slang can't emit an array size that multiplies the TILE_M spec constant by VEC
    // sized by the largest TILE_M, with constant loop bounds: LLPC keeps an array sized by a spec constant in scratch
    vector<T, VEC> accum[THREAD_SIZE_M_MAX][THREAD_SIZE_N / VEC];
    [ForceUnroll] for (int i = 0; i < THREAD_SIZE_M_MAX; ++i)
    {
        if (i < THREAD_SIZE_M)
        {
            [unroll] for (int j = 0; j < THREAD_SIZE_N / VEC; ++j) accum[i][j] = vector<T, VEC>(T(0));
        }
    }

    // a thread's columns are runs of VEC, WG_x runs apart, so the threads along N read consecutive words of smemB
    uint thread_row_start = li.y * THREAD_SIZE_M;

    uint row0 = wg.y * TILE_M;
    uint col0 = wg.x * TILE_N;
    TileLoader<T, A, B> tile = { a, b, batch, row0, col0, M, N, K, li.y * WG_x + li.x };

    for (uint k_block = 0; k_block < K; k_block += TILE_K)
    {
        bool k_inside = k_block + TILE_K <= K;
        if (k_inside && row0 + TILE_M <= M) tile.loadA(k_block, true, smemA);
        else tile.loadA(k_block, false, smemA);
        if (k_inside && col0 + TILE_N <= N) tile.loadB<VEC>(k_block, true, smemB);
        else tile.loadB<VEC>(k_block, false, smemB);
        GroupMemoryBarrierWithGroupSync();

        // compute the matmul for this tile
        for (int k = 0; k < TILE_K; k++)
        {
            vector<T, VEC> b_frag[THREAD_SIZE_N / VEC];

            [unroll] for (int j = 0; j < THREAD_SIZE_N / VEC; ++j)
            {
                b_frag[j] = smemB[k * VECTORS_PER_TILE_ROW_N + j * WG_x + li.x];
            }

            vector<T, 4> a_frag[THREAD_SIZE_M_MAX / 4];
            [ForceUnroll] for (int q = 0; q < THREAD_SIZE_M_MAX / 4; ++q)
            {
                if (q < THREAD_SIZE_M / 4) a_frag[q] = smemA[k * A_ROW + thread_row_start / 4 + q];
            }

            [ForceUnroll] for (int i = 0; i < THREAD_SIZE_M_MAX; ++i)
            {
                if (i < THREAD_SIZE_M)
                {
                    T a_val = a_frag[i / 4][i % 4];

                    [unroll] for (int j = 0; j < THREAD_SIZE_N / VEC; ++j)
                    {
                        accum[i][j] += b_frag[j] * a_val;
                    }
                }
            }
        }

        GroupMemoryBarrierWithGroupSync();
    }

    uint global_row_start = wg.y * TILE_M + thread_row_start;

    // write the results back to global memory
    [ForceUnroll] for (int i = 0; i < THREAD_SIZE_M_MAX; ++i)
    {
        if (i < THREAD_SIZE_M)
        {
            uint g_row = global_row_start + i;

            [unroll] for (int j_vec = 0; j_vec < VECTORS_PER_THREAD_ROW_M; ++j_vec)
            {
                uint g_col_base = col0 + (j_vec * WG_x + li.x) * VEC;
                vector<T, VEC> result_vec = accum[i][j_vec];

                if (IS_ALIGNED == 1)
                {
                    if (g_row < M && g_col_base < N)
                    {
                        [unroll] for (int v = 0; v < VEC; ++v)
                        {
                            uint g_col = g_col_base + v;
                            out.store(batch, g_row, g_col, epilogue.apply(batch, g_row, g_col, result_vec[v]));
                        }
                    }
                }
                else
                {
                    [unroll] for (int v = 0; v < VEC; ++v)
                    {
                        uint g_col = g_col_base + v;
                        if (g_row < M && g_col < N)
                        {
                            out.store(batch, g_row, g_col, epilogue.apply(batch, g_row, g_col, result_vec[v]));
                        }
                    }
                }
            }
        }
    }
}
