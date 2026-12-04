module matmul_simd_f16;

// float16 SIMD matmul for GPUs without cooperative matrices (RDNA2 on RADV).
// Same tiling as matmul_simd (TILE_M x 128 output tile, TILE_K = 16, 16x16 threads),
// with three changes:
//   - the shared-memory tiles stay float16 and the inner loop runs packed float16
//     FMAs: each TILE_K slice is summed in float16, then added to float32
//     accumulators (two FMAs per lane per cycle instead of one)
//   - global memory is read 4 elements (8 bytes) at a time along whichever
//     dimension is contiguous, so a transposed B (F.linear's weight.t()) loads
//     as fast as a row-major one; other layouts fall back to element loads
//   - the next K slice is loaded into registers while the current one computes

import helpers.gemm_simd;

struct MatmulPushConstants
{
    uint64_t tensor_a;
    uint64_t tensor_b;
    uint64_t tensor_out;
    uint64_t tensor_bias;
    TensorStrides strides_A;
    TensorStrides strides_B;
    TensorStrides strides_C;
    TensorStrides strides_bias;
    uint M;
    uint N;
    uint K;
    uint padding;
    float alpha;
    float beta;
}

typealias half4 = vector<half, 4>;

static const int THREADS = 256;  // WG_x * WG_y, fixed by the host (MATMUL_WG = 16)
static const int THREAD_SIZE_N = TILE_N / TILE_K;  // 8 output columns per thread
static const int THREAD_N_VECS = THREAD_SIZE_N / 4;
static const int THREAD_M_MAX = 128 / TILE_K;
static const int B_VECS_PER_ROW = TILE_N / 4;
// one vector of padding per k row, so the transposed-B scatter doesn't hit one LDS bank
static const int B_ROW = B_VECS_PER_ROW + 1;
static const int A_UNITS_MAX = 128 * TILE_K / 4 / THREADS;
static const int B_UNITS = TILE_K * TILE_N / 4 / THREADS;

groupshared half4 smemA[TILE_K * (128 / 4 + 1)];
groupshared half4 smemB[TILE_K * B_ROW];

// an operand can be read 4 elements at a time along a dimension of unit stride
bool vectorizable(uint64_t address, TensorStrides s, uint unit_stride, uint other_stride, uint extent)
{
    return unit_stride == 1 && (other_stride & 3) == 0 && (s.batch & 3) == 0 && (extent & 3) == 0 && (address & 7) == 0;
}

half4 loadVec(uint64_t address, uint index)
{
    return ((half4*)address)[index >> 2];
}

half loadElem(uint64_t address, uint index)
{
    return ((half*)address)[index];
}

// global-memory reads of one K slice of the A and B tiles
struct Fetcher
{
    uint64_t addrA, addrB;
    TensorStrides sA, sB;
    uint M, N, K, batch, thread_idx, tile_row, tile_col, a_units;
    bool a_vec, b_vec_n, b_vec_k;

    // A unit u covers row (idx / 4), k (idx % 4) * 4 .. +3 of the tile
    // B unit u covers k row (idx / 32), columns (idx % 32) * 4 .. +3, or with b_vec_k
    // column (idx / 4), k (idx % 4) * 4 .. +3
    // reads the K slice starting at k_block into regA / regB
    void fetch(uint k_block, out half4 regA[A_UNITS_MAX], out half4 regB[B_UNITS])
    {
        [ForceUnroll] for (int u = 0; u < A_UNITS_MAX; ++u)
        {
            if (u < a_units)
            {
                uint idx = thread_idx + u * THREADS;
                uint row = tile_row + idx / 4;
                uint k = k_block + (idx % 4) * 4;
                half4 v = half4(half(0.0));
                if (row < M)
                {
                    uint base = batch * sA.batch + row * sA.row;
                    if (a_vec)
                    {
                        if (k < K) v = loadVec(addrA, base + k);
                    }
                    else
                    {
                        [unroll] for (int e = 0; e < 4; ++e)
                            if (k + e < K) v[e] = loadElem(addrA, base + (k + e) * sA.col);
                    }
                }
                regA[u] = v;
            }
        }

        [ForceUnroll] for (int u = 0; u < B_UNITS; ++u)
        {
            uint idx = thread_idx + u * THREADS;
            half4 v = half4(half(0.0));
            if (b_vec_k)
            {
                uint col = tile_col + idx / 4;
                uint k = k_block + (idx % 4) * 4;
                if (col < N && k < K) v = loadVec(addrB, batch * sB.batch + col * sB.col + k);
            }
            else
            {
                uint k = k_block + idx / B_VECS_PER_ROW;
                uint col = tile_col + (idx % B_VECS_PER_ROW) * 4;
                if (k < K)
                {
                    uint base = batch * sB.batch + k * sB.row;
                    if (b_vec_n)
                    {
                        if (col < N) v = loadVec(addrB, base + col);
                    }
                    else
                    {
                        [unroll] for (int e = 0; e < 4; ++e)
                            if (col + e < N) v[e] = loadElem(addrB, base + (col + e) * sB.col);
                    }
                }
            }
            regB[u] = v;
        }
    }
}

[shader("compute")]
[numthreads(WG_x, WG_y, 1)]
void matmul_simd_f16_main<T : ITorchVulkan, let VEC_ : int>(
    uint3 li : SV_GroupThreadID,
    uint3 wg : SV_GroupID,
    uniform MatmulPushConstants pcs)
{
    AccumMatrix<half> bias = AccumMatrix<half>(pcs.tensor_bias, pcs.strides_bias);
    AccumMatrix<half> out = AccumMatrix<half>(pcs.tensor_out, pcs.strides_C);
    LinearEpilogue<float, Activation<float>, AccumMatrix<half>> epilogue =
        LinearEpilogue<float, Activation<float>, AccumMatrix<half>>(pcs.alpha, pcs.beta, bias);

    const uint M = pcs.M, N = pcs.N, K = pcs.K;
    const uint batch = wg.z;
    const TensorStrides sA = pcs.strides_A, sB = pcs.strides_B, sC = pcs.strides_C;
    const uint64_t addrA = pcs.tensor_a, addrB = pcs.tensor_b;
    const int THREAD_SIZE_M = TILE_M / TILE_K;
    const uint A_ROW = TILE_M / 4 + 1;
    const uint A_UNITS = TILE_M * TILE_K / 4 / THREADS;

    // uniform per dispatch, so these branches cost a scalar compare
    const bool a_vec = vectorizable(addrA, sA, sA.col, sA.row, K);
    const bool b_vec_n = vectorizable(addrB, sB, sB.col, sB.row, N);
    const bool b_vec_k = !b_vec_n && vectorizable(addrB, sB, sB.row, sB.col, K);
    const bool c_vec = HAS_BIAS == 0 && vectorizable(pcs.tensor_out, sC, sC.col, sC.row, N);

    uint thread_idx = li.y * WG_x + li.x;
    uint thread_row_start = li.y * THREAD_SIZE_M;
    uint thread_col_start = li.x * THREAD_SIZE_N;
    uint tile_row = wg.y * TILE_M;
    uint tile_col = wg.x * TILE_N;

    half4 regA[A_UNITS_MAX];
    half4 regB[B_UNITS];

    Fetcher f;
    f.addrA = addrA; f.addrB = addrB; f.sA = sA; f.sB = sB; f.M = M; f.N = N; f.K = K; f.batch = batch;
    f.thread_idx = thread_idx; f.tile_row = tile_row; f.tile_col = tile_col; f.a_units = A_UNITS;
    f.a_vec = a_vec; f.b_vec_n = b_vec_n; f.b_vec_k = b_vec_k;

    float4 accum[THREAD_M_MAX][THREAD_N_VECS];
    [ForceUnroll] for (int i = 0; i < THREAD_M_MAX; ++i)
        [unroll] for (int j = 0; j < THREAD_N_VECS; ++j) accum[i][j] = float4(0.0);

    f.fetch(0, regA, regB);
    for (uint k_block = 0; k_block < K; k_block += TILE_K)
    {
        // A is stored k-major in groups of 4 rows, so a thread reads its rows 4 at a time
        [ForceUnroll] for (int u = 0; u < A_UNITS_MAX; ++u)
        {
            if (u < A_UNITS)
            {
                uint idx = thread_idx + u * THREADS;
                uint row = idx / 4;
                uint k = (idx % 4) * 4;
                [unroll] for (int e = 0; e < 4; ++e) smemA[(k + e) * A_ROW + row / 4][row % 4] = regA[u][e];
            }
        }
        [ForceUnroll] for (int u = 0; u < B_UNITS; ++u)
        {
            uint idx = thread_idx + u * THREADS;
            if (b_vec_k)
            {
                uint col = idx / 4;
                uint k = (idx % 4) * 4;
                [unroll] for (int e = 0; e < 4; ++e) smemB[(k + e) * B_ROW + col / 4][col % 4] = regB[u][e];
            }
            else
            {
                smemB[(idx / B_VECS_PER_ROW) * B_ROW + idx % B_VECS_PER_ROW] = regB[u];
            }
        }

        GroupMemoryBarrierWithGroupSync();

        if (k_block + TILE_K < K) f.fetch(k_block + TILE_K, regA, regB);

        half4 partial[THREAD_M_MAX][THREAD_N_VECS];
        [ForceUnroll] for (int i = 0; i < THREAD_M_MAX; ++i)
            [unroll] for (int j = 0; j < THREAD_N_VECS; ++j) partial[i][j] = half4(half(0.0));

        [unroll] for (int k = 0; k < TILE_K; k++)
        {
            half4 b_frag[THREAD_N_VECS];
            [unroll] for (int j = 0; j < THREAD_N_VECS; ++j)
                b_frag[j] = smemB[k * B_ROW + thread_col_start / 4 + j];

            half4 a_frag[THREAD_M_MAX / 4];
            [ForceUnroll] for (int q = 0; q < THREAD_M_MAX / 4; ++q)
            {
                if (q < THREAD_SIZE_M / 4) a_frag[q] = smemA[k * A_ROW + thread_row_start / 4 + q];
            }

            [ForceUnroll] for (int i = 0; i < THREAD_M_MAX; ++i)
            {
                if (i < THREAD_SIZE_M)
                {
                    half4 a_val = half4(a_frag[i / 4][i % 4]);
                    [unroll] for (int j = 0; j < THREAD_N_VECS; ++j) partial[i][j] = fma(b_frag[j], a_val, partial[i][j]);
                }
            }
        }

        [ForceUnroll] for (int i = 0; i < THREAD_M_MAX; ++i)
        {
            if (i < THREAD_SIZE_M)
            {
                [unroll] for (int j = 0; j < THREAD_N_VECS; ++j) accum[i][j] += float4(partial[i][j]);
            }
        }

        GroupMemoryBarrierWithGroupSync();
    }

    uint global_row_start = tile_row + thread_row_start;
    uint global_col_start = tile_col + thread_col_start;
    [ForceUnroll] for (int i = 0; i < THREAD_M_MAX; ++i)
    {
        if (i < THREAD_SIZE_M)
        {
            uint g_row = global_row_start + i;
            [unroll] for (int j = 0; j < THREAD_N_VECS; ++j)
            {
                uint g_col = global_col_start + j * 4;
                if (g_row >= M) {}
                else if (c_vec)
                {
                    if (g_col < N)
                    {
                        half4 v;
                        [unroll] for (int e = 0; e < 4; ++e) v[e] = half.fromAccum(epilogue.apply(batch, g_row, g_col + e, accum[i][j][e]));
                        ((half4*)pcs.tensor_out)[(batch * sC.batch + g_row * sC.row + g_col) >> 2] = v;
                    }
                }
                else
                {
                    [unroll] for (int e = 0; e < 4; ++e)
                        if (g_col + e < N) out.store(batch, g_row, g_col + e, epilogue.apply(batch, g_row, g_col + e, accum[i][j][e]));
                }
            }
        }
    }
}
