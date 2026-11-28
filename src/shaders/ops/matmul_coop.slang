module matmul_coop;

import helpers.gemm_coop;

// the fragments' K size: BLOCK_SIZE for float types, 32 for int8 on GPUs that only offer 16x16x32
[[vk::constant_id(22)]] const uint BLOCK_K = 16;
// scripts/splice_coop_dims.py swaps this placeholder for BLOCK_K, as COOP_DIM for BLOCK_SIZE
static const uint COOP_DIM_K = 1013;

typealias FragmentAK<T : ICoopElement> =
    linalg::CoopMat<T, MemoryScope.Subgroup, COOP_DIM, COOP_DIM_K, linalg::CoopMatMatrixUse.MatrixA>;
typealias FragmentBK<T : ICoopElement> =
    linalg::CoopMat<T, MemoryScope.Subgroup, COOP_DIM_K, COOP_DIM, linalg::CoopMatMatrixUse.MatrixB>;

struct CoopPushConstants<T : ITorchVulkan>
{
    uint64_t tensor_a;
    uint64_t tensor_b;
    uint64_t tensor_out;
    uint64_t tensor_bias;
    TensorStrides strides_a;
    TensorStrides strides_b;
    TensorStrides strides_out;
    TensorStrides strides_bias;
    uint m_dim;
    uint n_dim;
    uint k_dim;
    uint padding;
    T.PushScalar alpha;
    T.PushScalar beta;
}

struct CoopTile
{
    uint batch_offset_a;
    uint batch_offset_b;
    uint batch_offset_out;
    uint tile_m;
    uint tile_n;
    uint warp_row_base;
    uint warp_col_base;
    uint total_threads;
}

CoopTile makeTile<Acc : ITorchVulkan>(uint3 wg, uint ti, CoopPushConstants<Acc> pcs)
{
    CoopTile tile;
    tile.batch_offset_a = wg.z * pcs.strides_a.batch;
    tile.batch_offset_b = wg.z * pcs.strides_b.batch;
    tile.batch_offset_out = wg.z * pcs.strides_out.batch;

    tile.tile_m = wg.y * (WARPS_M * WARP_FRAGS_M * BLOCK_SIZE);
    tile.tile_n = wg.x * (WARPS_N * WARP_FRAGS_N * BLOCK_SIZE);

    uint warp_id = ti / SUBGROUP_SIZE;
    uint warp_row = warp_id / WARPS_N;
    uint warp_col = warp_id % WARPS_N;
    tile.warp_row_base = warp_row * WARP_FRAGS_M * BLOCK_SIZE;
    tile.warp_col_base = warp_col * WARP_FRAGS_N * BLOCK_SIZE;
    tile.total_threads = WARPS_M * WARPS_N * SUBGROUP_SIZE;
    return tile;
}

// slangc 2026.10.2 crashes on the splat constructor vector<BFloat16, N>(x)
vector<T, VEC> zeroVector<T : ITorchVulkan, let VEC : int>()
{
    vector<T, VEC> v;
    [unroll] for (uint e = 0; e < VEC; ++e) v[e] = T.ext_zero();
    return v;
}

// AMD's Windows compiler misreads loads through a T* bitcast to a wider pointer when T is 16-bit (#69), so the word
// pointer comes straight from the address. idx must be a multiple of VEC.
vector<T, VEC> loadWords<T : ITorchVulkan, let VEC : int>(uint64_t address, uint idx)
{
    if (VEC * sizeof(T) == 16) return bit_cast<vector<T, VEC>>(((uint4*)address)[idx / VEC]);
    if (VEC * sizeof(T) == 8) return bit_cast<vector<T, VEC>>(((uint2*)address)[idx / VEC]);
    return bit_cast<vector<T, VEC>>(((uint*)address)[idx / VEC]);
}

vector<T, VEC> loadVectorA<T : ITorchVulkan & ICoopElement, TAcc : __BuiltinArithmeticType & ITorchVulkan, let VEC : int>(CoopTile tile, CoopPushConstants<TAcc> pcs, uint i, uint k)
{
    T* tensor_a = (T*)pcs.tensor_a;
    vector<T, VEC> v = zeroVector<T, VEC>();
    if (A_TRANSPOSED == 1)
    {
        uint kk = k + i / (SMEM_ROWS_A / VEC);
        uint m = tile.tile_m + (i % (SMEM_ROWS_A / VEC)) * VEC;
        if (kk >= pcs.k_dim) return v;
        uint base = tile.batch_offset_a + kk * pcs.strides_a.col;
        if (A_VEC_ALIGNED == 1 && (M_ALIGNED == 1 || m + VEC <= pcs.m_dim)) return loadWords<T, VEC>(pcs.tensor_a, base + m);
        [unroll] for (uint e = 0; e < VEC; ++e) v[e] = tensor_a[base + min(m + e, pcs.m_dim - 1) * pcs.strides_a.row];
        return v;
    }

    uint m = tile.tile_m + i / (BK / VEC);
    uint kk = k + (i % (BK / VEC)) * VEC;
    if (M_ALIGNED == 0) m = min(m, pcs.m_dim - 1);
    uint base = tile.batch_offset_a + m * pcs.strides_a.row;
    if (A_VEC_ALIGNED == 1 && kk + VEC <= pcs.k_dim) return loadWords<T, VEC>(pcs.tensor_a, base + kk);
    [unroll] for (uint e = 0; e < VEC; ++e)
    {
        if (kk + e < pcs.k_dim) v[e] = tensor_a[base + (kk + e) * pcs.strides_a.col];
    }
    return v;
}

vector<T, VEC> loadVectorB<T : ITorchVulkan & ICoopElement, TAcc : __BuiltinArithmeticType & ITorchVulkan, let VEC : int>(CoopTile tile, CoopPushConstants<TAcc> pcs, uint i, uint k)
{
    T* tensor_b = (T*)pcs.tensor_b;
    vector<T, VEC> v = zeroVector<T, VEC>();
    if (B_TRANSPOSED == 1)
    {
        uint n = tile.tile_n + i / (BK / VEC);
        uint kk = k + (i % (BK / VEC)) * VEC;
        if (N_ALIGNED == 0) n = min(n, pcs.n_dim - 1);
        uint base = tile.batch_offset_b + n * pcs.strides_b.col;
        if (B_VEC_ALIGNED == 1 && kk + VEC <= pcs.k_dim) return loadWords<T, VEC>(pcs.tensor_b, base + kk);
        [unroll] for (uint e = 0; e < VEC; ++e)
        {
            if (kk + e < pcs.k_dim) v[e] = tensor_b[base + (kk + e) * pcs.strides_b.row];
        }
        return v;
    }

    uint kk = k + i / (SMEM_COLS_B / VEC);
    uint n = tile.tile_n + (i % (SMEM_COLS_B / VEC)) * VEC;
    if (kk >= pcs.k_dim) return v;
    uint base = tile.batch_offset_b + kk * pcs.strides_b.row;
    if (B_VEC_ALIGNED == 1 && (N_ALIGNED == 1 || n + VEC <= pcs.n_dim)) return loadWords<T, VEC>(pcs.tensor_b, base + n);
    [unroll] for (uint e = 0; e < VEC; ++e) v[e] = tensor_b[base + min(n + e, pcs.n_dim - 1) * pcs.strides_b.col];
    return v;
}

void loadTile<T : ITorchVulkan & ICoopElement, TAcc : __BuiltinArithmeticType & ITorchVulkan, let VEC : int>(
    uint ti, CoopTile tile, CoopPushConstants<TAcc> pcs, uint k, inout vector<T, VEC> regA[LOADS_A], inout vector<T, VEC> regB[LOADS_B])
{
    [unroll] for (uint j = 0; j < LOADS_A; ++j)
    {
        uint i = ti + j * WORKGROUP_SIZE;
        if (i < SMEM_ROWS_A * BK / VEC) regA[j] = loadVectorA<T, TAcc, VEC>(tile, pcs, i, k);
    }
    [unroll] for (uint j = 0; j < LOADS_B; ++j)
    {
        uint i = ti + j * WORKGROUP_SIZE;
        if (i < BK * SMEM_COLS_B / VEC) regB[j] = loadVectorB<T, TAcc, VEC>(tile, pcs, i, k);
    }
}

// whether this workgroup's full K tiles can use loadTileFast
bool tileInBounds<A : ITorchVulkan>(CoopTile tile, CoopPushConstants<A> pcs)
{
    return A_VEC_ALIGNED == 1 && B_VEC_ALIGNED == 1
        && (A_TRANSPOSED == 0 || M_ALIGNED == 1 || tile.tile_m + SMEM_ROWS_A <= pcs.m_dim)
        && (B_TRANSPOSED == 1 || N_ALIGNED == 1 || tile.tile_n + SMEM_COLS_B <= pcs.n_dim);
}

// no bounds checks, so the prefetch isn't waited on before the current tile's MMAs
void loadTileFast<T : ITorchVulkan & ICoopElement, TAcc : __BuiltinArithmeticType & ITorchVulkan, let VEC : int>(
    uint ti, CoopTile tile, CoopPushConstants<TAcc> pcs, uint k, inout vector<T, VEC> regA[LOADS_A], inout vector<T, VEC> regB[LOADS_B])
{
    [unroll] for (uint j = 0; j < LOADS_A; ++j)
    {
        uint i = ti + j * WORKGROUP_SIZE;
        if (i < SMEM_ROWS_A * BK / VEC)
        {
            uint idx;
            if (A_TRANSPOSED == 1)
            {
                uint kk = k + i / (SMEM_ROWS_A / VEC);
                uint m = tile.tile_m + (i % (SMEM_ROWS_A / VEC)) * VEC;
                idx = kk * pcs.strides_a.col + m;
            }
            else
            {
                uint m = tile.tile_m + i / (BK / VEC);
                if (M_ALIGNED == 0) m = min(m, pcs.m_dim - 1);
                uint kk = k + (i % (BK / VEC)) * VEC;
                idx = m * pcs.strides_a.row + kk;
            }
            regA[j] = loadWords<T, VEC>(pcs.tensor_a, tile.batch_offset_a + idx);
        }
    }
    [unroll] for (uint j = 0; j < LOADS_B; ++j)
    {
        uint i = ti + j * WORKGROUP_SIZE;
        if (i < BK * SMEM_COLS_B / VEC)
        {
            uint idx;
            if (B_TRANSPOSED == 1)
            {
                uint n = tile.tile_n + i / (BK / VEC);
                if (N_ALIGNED == 0) n = min(n, pcs.n_dim - 1);
                uint kk = k + (i % (BK / VEC)) * VEC;
                idx = n * pcs.strides_b.col + kk;
            }
            else
            {
                uint kk = k + i / (SMEM_COLS_B / VEC);
                uint n = tile.tile_n + (i % (SMEM_COLS_B / VEC)) * VEC;
                idx = kk * pcs.strides_b.row + n;
            }
            regB[j] = loadWords<T, VEC>(pcs.tensor_b, tile.batch_offset_b + idx);
        }
    }
}

void storeTile<T : ITorchVulkan & ICoopElement, let VEC : int>(
    uint ti, uint stage, vector<T, VEC> regA[LOADS_A], vector<T, VEC> regB[LOADS_B])
{
    [unroll] for (uint j = 0; j < LOADS_A; ++j)
    {
        uint i = ti + j * WORKGROUP_SIZE;
        if (i < SMEM_ROWS_A * BK / VEC)
        {
            uint off = A_TRANSPOSED == 1
                ? (i / (SMEM_ROWS_A / VEC)) * (SMEM_ROWS_A + PAD) + (i % (SMEM_ROWS_A / VEC)) * VEC
                : (i / (BK / VEC)) * (BK + PAD) + (i % (BK / VEC)) * VEC;
            [unroll] for (uint e = 0; e < VEC; ++e) Shared<T>.smemA[stage * stageA() + off + e] = regA[j][e];
        }
    }
    [unroll] for (uint j = 0; j < LOADS_B; ++j)
    {
        uint i = ti + j * WORKGROUP_SIZE;
        if (i < BK * SMEM_COLS_B / VEC)
        {
            uint off = B_TRANSPOSED == 1
                ? (i / (BK / VEC)) * (BK + PAD) + (i % (BK / VEC)) * VEC
                : (i / (SMEM_COLS_B / VEC)) * (SMEM_COLS_B + PAD) + (i % (SMEM_COLS_B / VEC)) * VEC;
            [unroll] for (uint e = 0; e < VEC; ++e) Shared<T>.smemB[stage * stageB() + off + e] = regB[j][e];
        }
    }
}

void multiplyStage<T : ITorchVulkan & ICoopElement, TAcc : __BuiltinArithmeticType & ITorchVulkan>(
    CoopTile tile, uint stage, inout Accumulator<TAcc> acc[WARP_FRAGS_M * WARP_FRAGS_N])
{
    uint base_a = stage * stageA();
    uint base_b = stage * stageB();
    for (uint step = 0; step < BK; step += BLOCK_K)
    {
        FragmentAK<T> matA[WARP_FRAGS_M];
        [unroll] for (uint mi = 0; mi < WARP_FRAGS_M; ++mi)
        {
            uint row = tile.warp_row_base + mi * BLOCK_SIZE;
            if (A_TRANSPOSED == 1)
            {
                matA[mi] = matA[mi].Load<linalg::CoopMatMatrixLayout.ColumnMajor>(Shared<T>.smemA, base_a + step * (SMEM_ROWS_A + PAD) + row, SMEM_ROWS_A + PAD);
            }
            else
            {
                matA[mi] = matA[mi].Load<linalg::CoopMatMatrixLayout.RowMajor>(Shared<T>.smemA, base_a + row * (BK + PAD) + step, BK + PAD);
            }
        }

        FragmentBK<T> matB[WARP_FRAGS_N];
        [unroll] for (uint nj = 0; nj < WARP_FRAGS_N; ++nj)
        {
            uint col = tile.warp_col_base + nj * BLOCK_SIZE;
            if (B_TRANSPOSED == 1)
            {
                matB[nj] = matB[nj].Load<linalg::CoopMatMatrixLayout.ColumnMajor>(Shared<T>.smemB, base_b + col * (BK + PAD) + step, BK + PAD);
            }
            else
            {
                matB[nj] = matB[nj].Load<linalg::CoopMatMatrixLayout.RowMajor>(Shared<T>.smemB, base_b + step * (SMEM_COLS_B + PAD) + col, SMEM_COLS_B + PAD);
            }
        }

        [unroll] for (uint mi = 0; mi < WARP_FRAGS_M; ++mi)
        {
            [unroll] for (uint nj = 0; nj < WARP_FRAGS_N; ++nj)
            {
                uint flat_idx = mi * WARP_FRAGS_N + nj;
                acc[flat_idx] = linalg::coopMatMulAdd<TAcc, false>(matA[mi], matB[nj], acc[flat_idx]);
            }
        }
    }
}

void accumulateStaged<T : ITorchVulkan & ICoopElement, TAcc : __BuiltinArithmeticType & ITorchVulkan, let VEC : int>(
    uint ti, CoopTile tile, CoopPushConstants<TAcc> pcs, inout Accumulator<TAcc> acc[WARP_FRAGS_M * WARP_FRAGS_N])
{
    vector<T, VEC> regA[LOADS_A];
    vector<T, VEC> regB[LOADS_B];

    uint stage = 0;
    if (pcs.k_dim > 0)
    {
        loadTile<T, TAcc, VEC>(ti, tile, pcs, 0, regA, regB);
        storeTile<T, VEC>(ti, 0, regA, regB);
        GroupMemoryBarrierWithGroupSync();
    }

    // while the next tile is in bounds, its prefetch has no checks and no other load path in the loop
    uint k = 0;
    if (tileInBounds(tile, pcs))
    {
        for (; k + 2 * BK <= pcs.k_dim; k += BK)
        {
            loadTileFast<T, TAcc, VEC>(ti, tile, pcs, k + BK, regA, regB);
            multiplyStage<T, TAcc>(tile, stage, acc);
            storeTile<T, VEC>(ti, stage ^ 1, regA, regB);
            GroupMemoryBarrierWithGroupSync();
            stage ^= 1;
        }
    }

    for (; k < pcs.k_dim; k += BK)
    {
        bool has_next = k + BK < pcs.k_dim;
        if (has_next) loadTile<T, TAcc, VEC>(ti, tile, pcs, k + BK, regA, regB);
        multiplyStage<T, TAcc>(tile, stage, acc);
        if (has_next) storeTile<T, VEC>(ti, stage ^ 1, regA, regB);
        GroupMemoryBarrierWithGroupSync();
        stage ^= 1;
    }
}

FragmentAK<T> loadA<T : ITorchVulkan & ICoopElement, TAcc : __BuiltinArithmeticType & ITorchVulkan>(CoopTile tile, CoopPushConstants<TAcc> pcs, uint row, uint k)
{
    T* tensor_a = (T*)pcs.tensor_a;
    uint idx = tile.batch_offset_a + row * pcs.strides_a.row + k * pcs.strides_a.col;

    FragmentAK<T> m;
    if (A_TRANSPOSED == 1) return m.Load<linalg::CoopMatMatrixLayout.ColumnMajor>(tensor_a, idx, pcs.strides_a.col);
    return m.Load<linalg::CoopMatMatrixLayout.RowMajor>(tensor_a, idx, pcs.strides_a.row);
}

FragmentBK<T> loadB<T : ITorchVulkan & ICoopElement, TAcc : __BuiltinArithmeticType & ITorchVulkan>(CoopTile tile, CoopPushConstants<TAcc> pcs, uint k, uint col)
{
    T* tensor_b = (T*)pcs.tensor_b;
    uint idx = tile.batch_offset_b + k * pcs.strides_b.row + col * pcs.strides_b.col;

    FragmentBK<T> m;
    if (B_TRANSPOSED == 1) return m.Load<linalg::CoopMatMatrixLayout.ColumnMajor>(tensor_b, idx, pcs.strides_b.col);
    return m.Load<linalg::CoopMatMatrixLayout.RowMajor>(tensor_b, idx, pcs.strides_b.row);
}

// STEPS slices of K: all loads first, then all multiplies, so the loads overlap
void accumulateSteps<T : ITorchVulkan & ICoopElement, TAcc : __BuiltinArithmeticType & ITorchVulkan, let STEPS : uint>(
    CoopTile tile, CoopPushConstants<TAcc> pcs, uint a_rows[WARP_FRAGS_M], uint b_cols[WARP_FRAGS_N], uint k,
    inout Accumulator<TAcc> acc[WARP_FRAGS_M * WARP_FRAGS_N])
{
    FragmentAK<T> matA[STEPS][WARP_FRAGS_M];
    [ForceUnroll] for (uint s = 0; s < STEPS; ++s)
    {
        [unroll] for (uint mi = 0; mi < WARP_FRAGS_M; ++mi) matA[s][mi] = loadA<T, TAcc>(tile, pcs, a_rows[mi], k + s * BLOCK_K);
    }

    FragmentBK<T> matB[STEPS][WARP_FRAGS_N];
    [ForceUnroll] for (uint s = 0; s < STEPS; ++s)
    {
        [unroll] for (uint nj = 0; nj < WARP_FRAGS_N; ++nj) matB[s][nj] = loadB<T, TAcc>(tile, pcs, k + s * BLOCK_K, b_cols[nj]);
    }

    [ForceUnroll] for (uint s = 0; s < STEPS; ++s)
    {
        [unroll] for (uint mi = 0; mi < WARP_FRAGS_M; ++mi)
        {
            [unroll] for (uint nj = 0; nj < WARP_FRAGS_N; ++nj)
            {
                uint flat_idx = mi * WARP_FRAGS_N + nj;
                acc[flat_idx] = linalg::coopMatMulAdd<TAcc, false>(matA[s][mi], matB[s][nj], acc[flat_idx]);
            }
        }
    }
}

void accumulateDirect<T : ITorchVulkan & ICoopElement, TAcc : __BuiltinArithmeticType & ITorchVulkan>(
    uint ti, CoopTile tile, CoopPushConstants<TAcc> pcs, inout Accumulator<TAcc> acc[WARP_FRAGS_M * WARP_FRAGS_N])
{
    T* tensor_a = (T*)pcs.tensor_a;
    T* tensor_b = (T*)pcs.tensor_b;

    uint a_rows[WARP_FRAGS_M];
    [unroll] for (uint mi = 0; mi < WARP_FRAGS_M; ++mi)
    {
        a_rows[mi] = tile.tile_m + tile.warp_row_base + mi * BLOCK_SIZE;
        if (M_ALIGNED == 0) a_rows[mi] = min(a_rows[mi], pcs.m_dim - BLOCK_SIZE);
    }
    uint b_cols[WARP_FRAGS_N];
    [unroll] for (uint nj = 0; nj < WARP_FRAGS_N; ++nj)
    {
        b_cols[nj] = tile.tile_n + tile.warp_col_base + nj * BLOCK_SIZE;
        if (N_ALIGNED == 0) b_cols[nj] = min(b_cols[nj], pcs.n_dim - BLOCK_SIZE);
    }

    uint k_main_end = (pcs.k_dim / BK) * BK;
    uint k = 0;

    for (; k + 8 * BLOCK_K <= k_main_end; k += 8 * BLOCK_K) accumulateSteps<T, TAcc, 8>(tile, pcs, a_rows, b_cols, k, acc);
    for (; k + 4 * BLOCK_K <= k_main_end; k += 4 * BLOCK_K) accumulateSteps<T, TAcc, 4>(tile, pcs, a_rows, b_cols, k, acc);
    for (; k + 2 * BLOCK_K <= k_main_end; k += 2 * BLOCK_K) accumulateSteps<T, TAcc, 2>(tile, pcs, a_rows, b_cols, k, acc);
    for (; k + BLOCK_K <= k_main_end; k += BLOCK_K) accumulateSteps<T, TAcc, 1>(tile, pcs, a_rows, b_cols, k, acc);

    if (k >= pcs.k_dim) return;

    // the K tail: staged through shared memory and zero padded to a whole BK tile
    uint smem_b_cols = WARPS_N * WARP_FRAGS_N * BLOCK_SIZE;

    for (uint i = ti; i < (WARPS_M * WARP_FRAGS_M * BLOCK_SIZE) * BK; i += tile.total_threads)
    {
        uint r = i / BK;
        uint c = i % BK;
        uint a_row = (M_ALIGNED == 1 ? (tile.tile_m + r) : min(tile.tile_m + r, pcs.m_dim - 1));
        T val = T.ext_zero();
        if ((k + c) < pcs.k_dim)
        {
            uint global_idx = tile.batch_offset_a + a_row * pcs.strides_a.row + (k + c) * pcs.strides_a.col;
            val = tensor_a[global_idx];
        }
        Shared<T>.smemA[r * BK + c] = val;
    }

    for (uint i = ti; i < BK * smem_b_cols; i += tile.total_threads)
    {
        uint r = i / smem_b_cols;
        uint c = i % smem_b_cols;
        uint b_col = (N_ALIGNED == 1 ? (tile.tile_n + c) : min(tile.tile_n + c, pcs.n_dim - 1));
        T val = T.ext_zero();
        if ((k + r) < pcs.k_dim)
        {
            uint global_idx = tile.batch_offset_b + (k + r) * pcs.strides_b.row + b_col * pcs.strides_b.col;
            val = tensor_b[global_idx];
        }
        Shared<T>.smemB[r * smem_b_cols + c] = val;
    }

    GroupMemoryBarrierWithGroupSync();

    for (uint step = 0; step < BK; step += BLOCK_K)
    {
        FragmentAK<T> matA[WARP_FRAGS_M];
        [unroll] for (uint mi = 0; mi < WARP_FRAGS_M; ++mi)
        {
            uint off = (tile.warp_row_base + mi * BLOCK_SIZE) * BK + step;
            matA[mi] = matA[mi].Load<linalg::CoopMatMatrixLayout.RowMajor>(Shared<T>.smemA, off, BK);
        }

        FragmentBK<T> matB[WARP_FRAGS_N];
        [unroll] for (uint nj = 0; nj < WARP_FRAGS_N; ++nj)
        {
            uint off = step * smem_b_cols + (tile.warp_col_base + nj * BLOCK_SIZE);
            matB[nj] = matB[nj].Load<linalg::CoopMatMatrixLayout.RowMajor>(Shared<T>.smemB, off, smem_b_cols);
        }

        [unroll] for (uint mi = 0; mi < WARP_FRAGS_M; ++mi)
        {
            [unroll] for (uint nj = 0; nj < WARP_FRAGS_N; ++nj)
            {
                uint flat_idx = mi * WARP_FRAGS_N + nj;
                acc[flat_idx] = linalg::coopMatMulAdd<TAcc, false>(matA[mi], matB[nj], acc[flat_idx]);
            }
        }
    }
}

void finishTile<TAcc : __BuiltinArithmeticType & ITorchVulkan, TOut : ITorchVulkan & ICoopElement>(
    uint3 wg, uint ti, CoopTile tile, CoopPushConstants<TAcc> pcs, inout Accumulator<TAcc> acc[WARP_FRAGS_M * WARP_FRAGS_N])
{
    typealias A = TAcc;
    TOut* tensor_out = (TOut*)pcs.tensor_out;
    TOut* tensor_bias = (TOut*)pcs.tensor_bias;
    uint lane = ti % SUBGROUP_SIZE;
    uint scratch = (ti / SUBGROUP_SIZE) * BLOCK_SIZE * BLOCK_SIZE;
    bool direct = tile.tile_m + SMEM_ROWS_A <= pcs.m_dim && tile.tile_n + SMEM_COLS_B <= pcs.n_dim
        && OUT_ALIGNED == 1 && HAS_BIAS == 0 && ACTIVATION == 0;

    // no continue or early exit: Metal spills the accumulators when the control flow isn't structured
    [unroll] for (uint mi = 0; mi < WARP_FRAGS_M; ++mi)
    {
        [unroll] for (uint nj = 0; nj < WARP_FRAGS_N; ++nj)
        {
            uint row = tile.tile_m + tile.warp_row_base + mi * BLOCK_SIZE;
            uint col = tile.tile_n + tile.warp_col_base + nj * BLOCK_SIZE;
            Accumulator<A> value = acc[mi * WARP_FRAGS_N + nj];
            if (HAS_ALPHA == 1) value = value * A.fromPushScalar(pcs.alpha);

            if (direct)
            {
                uint out_idx = tile.batch_offset_out + row * pcs.strides_out.row + col * pcs.strides_out.col;
                Output<TOut>(value).Store<linalg::CoopMatMatrixLayout.RowMajor>(tensor_out, out_idx, pcs.strides_out.row);
            }
            else
            {
                value.Store<linalg::CoopMatMatrixLayout.RowMajor>(EpilogueShared<A>.smem, scratch, BLOCK_SIZE);
                GroupMemoryBarrierWithWaveSync();
                for (uint i = lane; i < BLOCK_SIZE * BLOCK_SIZE; i += SUBGROUP_SIZE)
                {
                    uint r = row + i / BLOCK_SIZE;
                    uint c = col + i % BLOCK_SIZE;
                    if (r < pcs.m_dim && c < pcs.n_dim)
                    {
                        A v = EpilogueShared<A>.smem[scratch + i];
                        if (HAS_BIAS == 1)
                        {
                            uint bias_idx = wg.z * pcs.strides_bias.batch + r * pcs.strides_bias.row + c * pcs.strides_bias.col;
                            v = v + A.fromPushScalar(pcs.beta) * castValue<TOut, A>(tensor_bias[bias_idx]);
                        }
                        if (ACTIVATION == 1) v = A.ext_max(v, A.ext_zero());
                        if (ACTIVATION == 2) v = A.ext_gelu(v);
                        // the same rounding as TOut.fromAccum for the float types
                        tensor_out[tile.batch_offset_out + r * pcs.strides_out.row + c * pcs.strides_out.col] = castValue<A, TOut>(v);
                    }
                }
                GroupMemoryBarrierWithWaveSync();
            }
        }
    }
}

void coopMatmulStaged<T : ITorchVulkan & ICoopElement, TAcc : __BuiltinArithmeticType & ITorchVulkan, TOut : ITorchVulkan & ICoopElement, let VEC : int>(
    uint3 wg, uint ti, CoopPushConstants<TAcc> pcs)
{
    CoopTile tile = makeTile<TAcc>(wg, ti, pcs);

    Accumulator<TAcc> acc[WARP_FRAGS_M * WARP_FRAGS_N];
    [unroll] for (uint i = 0; i < WARP_FRAGS_M * WARP_FRAGS_N; ++i) acc[i] = Accumulator<TAcc>(TAcc.ext_zero());
    GroupMemoryBarrierWithGroupSync();

    accumulateStaged<T, TAcc, VEC>(ti, tile, pcs, acc);
    finishTile<TAcc, TOut>(wg, ti, tile, pcs, acc);
}

void coopMatmulDirect<T : ITorchVulkan & ICoopElement, TAcc : __BuiltinArithmeticType & ITorchVulkan, TOut : ITorchVulkan & ICoopElement>(
    uint3 wg, uint ti, CoopPushConstants<TAcc> pcs)
{
    CoopTile tile = makeTile<TAcc>(wg, ti, pcs);

    Accumulator<TAcc> acc[WARP_FRAGS_M * WARP_FRAGS_N];
    [unroll] for (uint i = 0; i < WARP_FRAGS_M * WARP_FRAGS_N; ++i) acc[i] = Accumulator<TAcc>(TAcc.ext_zero());
    GroupMemoryBarrierWithGroupSync();

    accumulateDirect<T, TAcc>(ti, tile, pcs, acc);
    finishTile<TAcc, TOut>(wg, ti, tile, pcs, acc);
}

[shader("compute")]
[numthreads(WORKGROUP_SIZE, 1, 1)]
void matmul_coop_main<T : ITorchVulkan & ICoopElement, let VEC : int>(
    uint3 wg : SV_GroupID,
    uint ti : SV_GroupIndex,
    uniform CoopPushConstants<T.Accum> pcs) where T.Accum : __BuiltinArithmeticType
{
    if (USE_SHARED_MEMORY == 1) coopMatmulStaged<T, T.Accum, T, VEC>(wg, ti, pcs);
    else coopMatmulDirect<T, T.Accum, T>(wg, ti, pcs);
}

// torch._int_mm: int8 operands, int32 accumulation and output
[shader("compute")]
[numthreads(WORKGROUP_SIZE, 1, 1)]
void int_mm_coop_main<T : ITorchVulkan & ICoopElement, let VEC : int>(
    uint3 wg : SV_GroupID,
    uint ti : SV_GroupIndex,
    uniform CoopPushConstants<int32_t> pcs)
{
    if (USE_SHARED_MEMORY == 1) coopMatmulStaged<T, int32_t, int32_t, VEC>(wg, ti, pcs);
    else coopMatmulDirect<T, int32_t, int32_t>(wg, ti, pcs);
}

// torchvulkan::int_mm_scaled: int8 operands with int32 accumulation like _int_mm, then out = float(acc) * scale_a[row] *
// scale_b[col] (+ bias[col]) in float32, stored as TOut. The int32 result never reaches memory. The scales and the bias
// are contiguous float32; a scale with one element is broadcast (SCALE_A_ROWS / SCALE_B_COLS 0). The staged tiles load
// the int8 bytes with VEC 4, the host's int8 vector size. CoopPushConstants plus the two scale addresses would pass
// the 128-byte limit, so this carries only what the kernel varies.
struct IntMmScaledPushConstants
{
    uint64_t tensor_a;
    uint64_t tensor_b;
    uint64_t tensor_out;
    uint64_t tensor_bias;
    uint64_t scale_a;
    uint64_t scale_b;
    TensorStrides strides_a;
    TensorStrides strides_b;
    TensorStrides strides_out;
    uint m_dim;
    uint n_dim;
    uint k_dim;
    uint scale_layout; // bit 0: scale_a has one value per row, bit 1: scale_b has one value per column
}

void finishTileScaled<TOut : ITorchVulkan & ICoopElement>(
    uint ti, CoopTile tile, IntMmScaledPushConstants p, inout Accumulator<int32_t> acc[WARP_FRAGS_M * WARP_FRAGS_N])
{
    TOut* tensor_out = (TOut*)p.tensor_out;
    float* tensor_bias = (float*)p.tensor_bias;
    float* scale_a = (float*)p.scale_a;
    float* scale_b = (float*)p.scale_b;
    bool rows = (p.scale_layout & 1u) != 0;
    bool cols = (p.scale_layout & 2u) != 0;
    uint lane = ti % SUBGROUP_SIZE;
    uint scratch = (ti / SUBGROUP_SIZE) * BLOCK_SIZE * BLOCK_SIZE;

    // no continue or early exit: Metal spills the accumulators when the control flow isn't structured
    [unroll] for (uint mi = 0; mi < WARP_FRAGS_M; ++mi)
    {
        [unroll] for (uint nj = 0; nj < WARP_FRAGS_N; ++nj)
        {
            uint row = tile.tile_m + tile.warp_row_base + mi * BLOCK_SIZE;
            uint col = tile.tile_n + tile.warp_col_base + nj * BLOCK_SIZE;
            acc[mi * WARP_FRAGS_N + nj].Store<linalg::CoopMatMatrixLayout.RowMajor>(EpilogueShared<int32_t>.smem, scratch, BLOCK_SIZE);
            GroupMemoryBarrierWithWaveSync();
            for (uint i = lane; i < BLOCK_SIZE * BLOCK_SIZE; i += SUBGROUP_SIZE)
            {
                uint r = row + i / BLOCK_SIZE;
                uint c = col + i % BLOCK_SIZE;
                if (r < p.m_dim && c < p.n_dim)
                {
                    float v = float(EpilogueShared<int32_t>.smem[scratch + i]) * scale_a[rows ? r : 0] * scale_b[cols ? c : 0];
                    if (HAS_BIAS == 1) v = v + tensor_bias[c];
                    tensor_out[r * p.strides_out.row + c * p.strides_out.col] = castValue<float, TOut>(v);
                }
            }
            GroupMemoryBarrierWithWaveSync();
        }
    }
}

[shader("compute")]
[numthreads(WORKGROUP_SIZE, 1, 1)]
void int_mm_scaled_coop_main<TOut : ITorchVulkan & ICoopElement>(
    uint3 wg : SV_GroupID,
    uint ti : SV_GroupIndex,
    uniform IntMmScaledPushConstants p)
{
    CoopPushConstants<int32_t> pcs;
    pcs.tensor_a = p.tensor_a;
    pcs.tensor_b = p.tensor_b;
    pcs.tensor_out = p.tensor_out;
    pcs.tensor_bias = 0;
    pcs.strides_a = p.strides_a;
    pcs.strides_b = p.strides_b;
    pcs.strides_out = p.strides_out;
    pcs.strides_bias.batch = 0;
    pcs.strides_bias.row = 0;
    pcs.strides_bias.col = 0;
    pcs.strides_bias.padding = 0;
    pcs.m_dim = p.m_dim;
    pcs.n_dim = p.n_dim;
    pcs.k_dim = p.k_dim;
    pcs.padding = 0;
    pcs.alpha = 1;
    pcs.beta = 0;

    CoopTile tile = makeTile<int32_t>(wg, ti, pcs);
    Accumulator<int32_t> acc[WARP_FRAGS_M * WARP_FRAGS_N];
    [unroll] for (uint i = 0; i < WARP_FRAGS_M * WARP_FRAGS_N; ++i) acc[i] = Accumulator<int32_t>(int32_t(0));
    GroupMemoryBarrierWithGroupSync();

    if (USE_SHARED_MEMORY == 1) accumulateStaged<int8_t, int32_t, 4>(ti, tile, pcs, acc);
    else accumulateDirect<int8_t, int32_t>(ti, tile, pcs, acc);
    finishTileScaled<TOut>(ti, tile, p, acc);
}
