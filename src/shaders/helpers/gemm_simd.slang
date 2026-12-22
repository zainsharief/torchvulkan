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
// matmul only (conv_simd uses id 6): B's K dimension is the contiguous one (F.linear's w.t()), so its tile loads along K
[[vk::constant_id(7)]] public const uint B_KMAJOR = 0;

public static const int TILE_N = 128;
public static const int TILE_K = 16;
static const int THREAD_SIZE_M_MAX = 128 / TILE_K;

// how a tile keeps a value in shared memory: as itself, or emulated float64 packed into its 8 bytes, which it unpacks
// once per register load
public interface ITileScalar : IArithmetic
{
    associatedtype Shared : __BuiltinArithmeticType;
    Shared toShared();
    static This fromShared(Shared v);
}

public extension<T : __BuiltinArithmeticType> T : ITileScalar
{
    public typealias Shared = T;
    public T toShared() { return this; }
    public static T fromShared(T v) { return v; }
}

public extension Float64Emulated : ITileScalar
{
    public typealias Shared = uint64_t;
    public uint64_t toShared() { return bits(); }
    public static Float64Emulated fromShared(uint64_t v) { return fromBits(v); }
}

public struct StridedMatrix<T : ITorchVulkan> : IMatmulLoader<T>, IMatmulStore<T>
{
    public uint64_t address;
    public TensorStrides strides;

    public __init(uint64_t address, TensorStrides strides)
    {
        this.address = address;
        this.strides = strides;
    }

    public uint offset(uint batch, uint row, uint col)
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

public struct AccumMatrix<T : ITorchVulkan> : IMatmulLoader<T.Accum>, IMatmulStore<T.Accum>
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

public void matmulTile<
    T : ITileScalar,
    let VEC : int,
    A : IMatmulLoader<T>,
    B : IMatmulLoader<T>,
    E : IMatmulEpilogue<T>,
    S : IMatmulStore<T>>(
    uint3 li,
    uint3 wg,
    uint batch,
    __ref vector<T.Shared, 4> smemA[TILE_K * (TILE_M / 4 + 1)],
    __ref vector<T.Shared, VEC> smemB[TILE_K * (TILE_N / VEC)],
    A a,
    B b,
    E epilogue,
    S out,
    uint M,
    uint N,
    uint K)
{
    const int THREAD_SIZE_M = TILE_M / TILE_K;
    const int THREAD_SIZE_N = TILE_N / TILE_K;
    const int VECTORS_PER_TILE_ROW_N = TILE_N / VEC;
    const int VECTORS_PER_TILE_ROW_K = TILE_K / VEC;
    const int VECTORS_PER_THREAD_ROW_M = THREAD_SIZE_N / VEC;
    // A's tile is stored k-major in groups of 4 rows, so a thread reads its rows 4 at a time
    const uint A_ROW = TILE_M / 4 + 1;

    // scalars, not vectors, so T can be a struct (emulated float64)
    // sized by the largest TILE_M, with constant loop bounds: LLPC keeps an array sized by a spec constant in scratch
    T accum[THREAD_SIZE_M_MAX][THREAD_SIZE_N];
    [ForceUnroll] for (int i = 0; i < THREAD_SIZE_M_MAX; ++i)
    {
        if (i < THREAD_SIZE_M)
        {
            [unroll] for (int j = 0; j < THREAD_SIZE_N; ++j) accum[i][j] = T(0);
        }
    }

    uint thread_idx = li.y * WG_x + li.x;
    uint threads = WG_x * WG_y;
    uint thread_row_start = li.y * THREAD_SIZE_M;
    uint thread_col_start = li.x * THREAD_SIZE_N;

    uint vectors_A = (TILE_M * TILE_K) / VEC;
    uint vectors_B = (TILE_K * TILE_N) / VEC;
    uint loads_per_thread_A = vectors_A / threads;
    uint loads_per_thread_B = vectors_B / threads;

    for (uint k_block = 0; k_block < K; k_block += TILE_K)
    {
        // loads a TILE_M x TILE_K block of A into shared memory
        [unroll] for (int i = 0; i < loads_per_thread_A; ++i)
        {
            uint load_idx = thread_idx + (i * threads);
            uint row_A = load_idx / VECTORS_PER_TILE_ROW_K;
            uint col_A = (load_idx % VECTORS_PER_TILE_ROW_K) * VEC;

            uint global_row = wg.y * TILE_M + row_A;
            uint global_col = k_block + col_A;

            if (IS_ALIGNED == 1)
            {
                vector<T.Shared, VEC> loaded_vec = vector<T.Shared, VEC>(T(0).toShared());
                if (global_row < M && global_col < K)
                {
                    [unroll] for (int v = 0; v < VEC; ++v) loaded_vec[v] = a.load(batch, global_row, global_col + v).toShared();
                }

                [unroll] for (int v = 0; v < VEC; ++v) smemA[(col_A + v) * A_ROW + row_A / 4][row_A % 4] = loaded_vec[v];
            }
            else
            {
                // bounds check each element, so a non-multiple tail is padded with zero
                [unroll] for (int v = 0; v < VEC; ++v)
                {
                    if (global_row < M && (global_col + v) < K)
                    {
                        smemA[(col_A + v) * A_ROW + row_A / 4][row_A % 4] = a.load(batch, global_row, global_col + v).toShared();
                    }
                    else
                    {
                        smemA[(col_A + v) * A_ROW + row_A / 4][row_A % 4] = T(0).toShared();
                    }
                }
            }
        }

        // loads a TILE_K x TILE_N block of B into shared memory
        [unroll] for (int i = 0; i < loads_per_thread_B; ++i)
        {
            uint load_idx = thread_idx + (i * threads);
            uint row_B = load_idx / VECTORS_PER_TILE_ROW_N;
            uint col_B = (load_idx % VECTORS_PER_TILE_ROW_N) * VEC;

            uint global_row = k_block + row_B;
            uint global_col = wg.x * TILE_N + col_B;

            vector<T.Shared, VEC> loaded_vec = vector<T.Shared, VEC>(T(0).toShared());

            if (IS_ALIGNED == 1)
            {
                if (global_row < K && global_col < N)
                {
                    [unroll] for (int v = 0; v < VEC; ++v) loaded_vec[v] = b.load(batch, global_row, global_col + v).toShared();
                }
            }
            else
            {
                [unroll] for (int v = 0; v < VEC; ++v)
                {
                    if (global_row < K && (global_col + v) < N)
                    {
                        loaded_vec[v] = b.load(batch, global_row, global_col + v).toShared();
                    }
                }
            }

            uint vec_col = col_B / VEC;
            smemB[row_B * VECTORS_PER_TILE_ROW_N + vec_col] = loaded_vec;
        }

        GroupMemoryBarrierWithGroupSync();

        // compute the matmul for this tile
        for (int k = 0; k < TILE_K; k++)
        {
            T b_frag[THREAD_SIZE_N];

            [unroll] for (int j = 0; j < THREAD_SIZE_N / VEC; ++j)
            {
                uint base_vec_col = (thread_col_start / VEC) + j;
                vector<T.Shared, VEC> b_vec = smemB[k * VECTORS_PER_TILE_ROW_N + base_vec_col];
                [unroll] for (int v = 0; v < VEC; ++v) b_frag[j * VEC + v] = T.fromShared(b_vec[v]);
            }

            T a_frag[THREAD_SIZE_M_MAX];
            [ForceUnroll] for (int q = 0; q < THREAD_SIZE_M_MAX / 4; ++q)
            {
                if (q < THREAD_SIZE_M / 4)
                {
                    vector<T.Shared, 4> a_vec = smemA[k * A_ROW + thread_row_start / 4 + q];
                    [unroll] for (int r = 0; r < 4; ++r) a_frag[q * 4 + r] = T.fromShared(a_vec[r]);
                }
            }

            [ForceUnroll] for (int i = 0; i < THREAD_SIZE_M_MAX; ++i)
            {
                if (i < THREAD_SIZE_M)
                {
                    T a_val = a_frag[i];

                    [unroll] for (int j = 0; j < THREAD_SIZE_N; ++j)
                    {
                        accum[i][j] = accum[i][j] + b_frag[j] * a_val;
                    }
                }
            }
        }

        GroupMemoryBarrierWithGroupSync();
    }

    uint global_row_start = wg.y * TILE_M + thread_row_start;
    uint global_col_start = wg.x * TILE_N + thread_col_start;

    // write the results back to global memory
    [ForceUnroll] for (int i = 0; i < THREAD_SIZE_M_MAX; ++i)
    {
        if (i < THREAD_SIZE_M)
        {
            uint g_row = global_row_start + i;

            [unroll] for (int j_vec = 0; j_vec < VECTORS_PER_THREAD_ROW_M; ++j_vec)
            {
                uint g_col_base = global_col_start + (j_vec * VEC);

                if (IS_ALIGNED == 1)
                {
                    if (g_row < M && g_col_base < N)
                    {
                        [unroll] for (int v = 0; v < VEC; ++v)
                        {
                            uint g_col = g_col_base + v;
                            out.store(batch, g_row, g_col, epilogue.apply(batch, g_row, g_col, accum[i][j_vec * VEC + v]));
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
                            out.store(batch, g_row, g_col, epilogue.apply(batch, g_row, g_col, accum[i][j_vec * VEC + v]));
                        }
                    }
                }
            }
        }
    }
}
