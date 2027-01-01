module matmul_coop;

import helpers.gemm_coop;

// the fragments' K size: BLOCK_SIZE for float types, 32 for int8 on GPUs that only offer 16x16x32
[[vk::constant_id(22)]] const uint BLOCK_K = 16;
// scripts/splice_coop_dims.py swaps this placeholder for BLOCK_K, as COOP_DIM for BLOCK_SIZE
static const uint COOP_DIM_K = 1013;

// 1 when no staged tile reaches past the operands, so the kernel compiles without its edge handling, whose registers
// slow the main loop down
[[vk::constant_id(24)]] const uint STAGES_IN_BOUNDS = 0;

// 1 when the grid's x walks M and its y walks N. Workgroups start in x order, so the operand x walks is read again for every
// step of y: it should be the smaller one, which the cache can hold
[[vk::constant_id(25)]] const uint GRID_M_FIRST = 0;

uint3 tileOf(uint3 group) { return GRID_M_FIRST == 1 ? group.yxz : group; }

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

// Both operands are staged as 16-byte words of WORD elements, whatever T is: a thread moves 16 bytes per load and per shared-memory
// store, and the fragments load their elements straight from the words.
struct StagedWords<let WORD : int>
{
    static groupshared uint4 a[(USE_SHARED_MEMORY == 1 ? 2 : 1) * (A_TRANSPOSED == 1 ? BK * (SMEM_ROWS_A + PAD) : SMEM_ROWS_A * (BK + PAD)) / WORD];
    static groupshared uint4 b[(USE_SHARED_MEMORY == 1 ? 2 : 1) * (B_TRANSPOSED == 1 ? SMEM_COLS_B * (BK + PAD) : BK * (SMEM_COLS_B + PAD)) / WORD];
}

// words in one shared-memory row without and with its padding, and in a whole tile
uint rowWordsA<let WORD : int>() { return (A_TRANSPOSED == 1 ? SMEM_ROWS_A : BK) / WORD; }
uint rowWordsB<let WORD : int>() { return (B_TRANSPOSED == 1 ? BK : SMEM_COLS_B) / WORD; }
uint strideWordsA<let WORD : int>() { return ((A_TRANSPOSED == 1 ? SMEM_ROWS_A : BK) + PAD) / WORD; }
uint strideWordsB<let WORD : int>() { return ((B_TRANSPOSED == 1 ? BK : SMEM_COLS_B) + PAD) / WORD; }
uint wordsA<let WORD : int>() { return SMEM_ROWS_A * BK / WORD; }
uint wordsB<let WORD : int>() { return SMEM_COLS_B * BK / WORD; }

// 16 bytes from element idx on, in pieces of the operand's alignment (16, 8 or 4 bytes). AMD's Windows compiler misreads loads through a T* bitcast to a
// wider pointer when T is 16-bit (#69), so the word pointer comes straight from the address. A plain load through it would
// only promise 4-byte alignment, which NVIDIA's driver splits into four.
uint4 loadWord<let WORD : int>(uint64_t address, uint idx, uint alignment)
{
    if (alignment == 16) return loadAligned<16>((uint4*)address + idx / WORD);
    if (alignment == 8)
    {
        uint2* p = (uint2*)address + idx / max(WORD / 2, 1);
        return uint4(loadAligned<8>(p), loadAligned<8>(p + 1));
    }
    uint* p = (uint*)address + idx / max(WORD / 4, 1);
    return uint4(p[0], p[1], p[2], p[3]);
}

// a word gathered element by element, with zeros past the end of K and the last row or column repeated past M or N
uint4 gatherWord<T, let WORD : int>(uint64_t address, uint base, uint along, uint stride, uint dim, bool along_k)
{
    uint4 w = uint4(0);
    [ForceUnroll] for (uint e = 0; e < WORD; ++e)
    {
        uint i = base + min(along + e, dim - 1) * stride;
        if (along_k && along + e >= dim) {}
        else if (sizeof(T) == 1) w[e / 4] |= uint(((uint8_t*)address)[i]) << (8 * (e % 4));
        else if (sizeof(T) == 2) w[e / 2] |= uint(((uint16_t*)address)[i]) << (16 * (e % 2));
        else if (sizeof(T) == 4) w[e] = ((uint*)address)[i];
        else
        {
            uint2 v = ((uint2*)address)[i];
            w[(2 * e) % 4] = v.x;
            w[(2 * e + 1) % 4] = v.y;
        }
    }
    return w;
}

// word i of the operand's tile, whose shared-memory rows run along M for a transposed A and along K otherwise
uint4 loadWordA<T, TAcc : ITorchVulkan, let WORD : int>(CoopTile tile, CoopPushConstants<TAcc> pcs, uint i, uint k)
{
    uint row = i / rowWordsA<WORD>();
    uint along = (i % rowWordsA<WORD>()) * WORD;
    if (A_TRANSPOSED == 1)
    {
        if (k + row >= pcs.k_dim) return uint4(0);
        uint m = tile.tile_m + along;
        uint base = tile.batch_offset_a + (k + row) * pcs.strides_a.col;
        if (A_VEC_ALIGNED != 0 && (M_ALIGNED == 1 || m + WORD <= pcs.m_dim)) return loadWord<WORD>(pcs.tensor_a, base + m, A_VEC_ALIGNED);
        return gatherWord<T, WORD>(pcs.tensor_a, base, m, pcs.strides_a.row, pcs.m_dim, false);
    }
    uint m = tile.tile_m + row;
    if (M_ALIGNED == 0) m = min(m, pcs.m_dim - 1);
    uint base = tile.batch_offset_a + m * pcs.strides_a.row;
    if (A_VEC_ALIGNED != 0 && k + along + WORD <= pcs.k_dim) return loadWord<WORD>(pcs.tensor_a, base + k + along, A_VEC_ALIGNED);
    return gatherWord<T, WORD>(pcs.tensor_a, base, k + along, pcs.strides_a.col, pcs.k_dim, true);
}

uint4 loadWordB<T, TAcc : ITorchVulkan, let WORD : int>(CoopTile tile, CoopPushConstants<TAcc> pcs, uint i, uint k)
{
    uint row = i / rowWordsB<WORD>();
    uint along = (i % rowWordsB<WORD>()) * WORD;
    if (B_TRANSPOSED == 1)
    {
        uint n = tile.tile_n + row;
        if (N_ALIGNED == 0) n = min(n, pcs.n_dim - 1);
        uint base = tile.batch_offset_b + n * pcs.strides_b.col;
        if (B_VEC_ALIGNED != 0 && k + along + WORD <= pcs.k_dim) return loadWord<WORD>(pcs.tensor_b, base + k + along, B_VEC_ALIGNED);
        return gatherWord<T, WORD>(pcs.tensor_b, base, k + along, pcs.strides_b.row, pcs.k_dim, true);
    }
    if (k + row >= pcs.k_dim) return uint4(0);
    uint n = tile.tile_n + along;
    uint base = tile.batch_offset_b + (k + row) * pcs.strides_b.row;
    if (B_VEC_ALIGNED != 0 && (N_ALIGNED == 1 || n + WORD <= pcs.n_dim)) return loadWord<WORD>(pcs.tensor_b, base + n, B_VEC_ALIGNED);
    return gatherWord<T, WORD>(pcs.tensor_b, base, n, pcs.strides_b.col, pcs.n_dim, false);
}

void loadTile<T, TAcc : ITorchVulkan, let WORD : int>(
    uint ti, CoopTile tile, CoopPushConstants<TAcc> pcs, uint k, inout uint4 regA[LOADS_A], inout uint4 regB[LOADS_B])
{
    [unroll] for (uint j = 0; j < LOADS_A; ++j)
    {
        uint i = ti + j * WORKGROUP_SIZE;
        if (i < wordsA<WORD>()) regA[j] = loadWordA<T, TAcc, WORD>(tile, pcs, i, k);
    }
    [unroll] for (uint j = 0; j < LOADS_B; ++j)
    {
        uint i = ti + j * WORKGROUP_SIZE;
        if (i < wordsB<WORD>()) regB[j] = loadWordB<T, TAcc, WORD>(tile, pcs, i, k);
    }
}

// whether this workgroup's full K tiles can use loadTileFast
bool tileInBounds<A : ITorchVulkan>(CoopTile tile, CoopPushConstants<A> pcs)
{
    return A_VEC_ALIGNED != 0 && B_VEC_ALIGNED != 0
        && (A_TRANSPOSED == 0 || M_ALIGNED == 1 || tile.tile_m + SMEM_ROWS_A <= pcs.m_dim)
        && (B_TRANSPOSED == 1 || N_ALIGNED == 1 || tile.tile_n + SMEM_COLS_B <= pcs.n_dim);
}

// no bounds checks, so the prefetch isn't waited on before the current tile's MMAs
void loadTileFast<T, TAcc : ITorchVulkan, let WORD : int>(
    uint ti, CoopTile tile, CoopPushConstants<TAcc> pcs, uint k, inout uint4 regA[LOADS_A], inout uint4 regB[LOADS_B])
{
    [unroll] for (uint j = 0; j < LOADS_A; ++j)
    {
        uint i = ti + j * WORKGROUP_SIZE;
        if (i < wordsA<WORD>())
        {
            uint row = i / rowWordsA<WORD>();
            uint along = (i % rowWordsA<WORD>()) * WORD;
            uint idx;
            if (A_TRANSPOSED == 1) idx = (k + row) * pcs.strides_a.col + tile.tile_m + along;
            else
            {
                uint m = tile.tile_m + row;
                if (M_ALIGNED == 0) m = min(m, pcs.m_dim - 1);
                idx = m * pcs.strides_a.row + k + along;
            }
            regA[j] = loadWord<WORD>(pcs.tensor_a, tile.batch_offset_a + idx, A_VEC_ALIGNED);
        }
    }
    [unroll] for (uint j = 0; j < LOADS_B; ++j)
    {
        uint i = ti + j * WORKGROUP_SIZE;
        if (i < wordsB<WORD>())
        {
            uint row = i / rowWordsB<WORD>();
            uint along = (i % rowWordsB<WORD>()) * WORD;
            uint idx;
            if (B_TRANSPOSED == 1)
            {
                uint n = tile.tile_n + row;
                if (N_ALIGNED == 0) n = min(n, pcs.n_dim - 1);
                idx = n * pcs.strides_b.col + k + along;
            }
            else idx = (k + row) * pcs.strides_b.row + tile.tile_n + along;
            regB[j] = loadWord<WORD>(pcs.tensor_b, tile.batch_offset_b + idx, B_VEC_ALIGNED);
        }
    }
}

void storeTile<let WORD : int>(uint ti, uint stage, uint4 regA[LOADS_A], uint4 regB[LOADS_B])
{
    uint base_a = stage * stageA() / WORD;
    uint base_b = stage * stageB() / WORD;
    [unroll] for (uint j = 0; j < LOADS_A; ++j)
    {
        uint i = ti + j * WORKGROUP_SIZE;
        if (i < wordsA<WORD>()) StagedWords<WORD>.a[base_a + (i / rowWordsA<WORD>()) * strideWordsA<WORD>() + i % rowWordsA<WORD>()] = regA[j];
    }
    [unroll] for (uint j = 0; j < LOADS_B; ++j)
    {
        uint i = ti + j * WORKGROUP_SIZE;
        if (i < wordsB<WORD>()) StagedWords<WORD>.b[base_b + (i / rowWordsB<WORD>()) * strideWordsB<WORD>() + i % rowWordsB<WORD>()] = regB[j];
    }
}

void multiplyStage<T : ITorchVulkan & ICoopElement, TAcc : __BuiltinArithmeticType & ITorchVulkan, let WORD : int>(
    CoopTile tile, uint stage, inout Accumulator<TAcc> acc[WARP_FRAGS_M * WARP_FRAGS_N])
{
    uint base_a = stage * stageA() / WORD;
    uint base_b = stage * stageB() / WORD;
    uint stride_a = strideWordsA<WORD>();
    uint stride_b = strideWordsB<WORD>();
    [unroll] for (uint step = 0; step < BK; step += BLOCK_K)
    {
        FragmentAK<T> matA[WARP_FRAGS_M];
        [unroll] for (uint mi = 0; mi < WARP_FRAGS_M; ++mi)
        {
            uint row = tile.warp_row_base + mi * BLOCK_SIZE;
            if (A_TRANSPOSED == 1)
            {
                matA[mi] = matA[mi].Load<linalg::CoopMatMatrixLayout.ColumnMajor>(StagedWords<WORD>.a, base_a + step * stride_a + row / WORD, stride_a);
            }
            else
            {
                matA[mi] = matA[mi].Load<linalg::CoopMatMatrixLayout.RowMajor>(StagedWords<WORD>.a, base_a + row * stride_a + step / WORD, stride_a);
            }
        }

        FragmentBK<T> matB[WARP_FRAGS_N];
        [unroll] for (uint nj = 0; nj < WARP_FRAGS_N; ++nj)
        {
            uint col = tile.warp_col_base + nj * BLOCK_SIZE;
            if (B_TRANSPOSED == 1)
            {
                matB[nj] = matB[nj].Load<linalg::CoopMatMatrixLayout.ColumnMajor>(StagedWords<WORD>.b, base_b + col * stride_b + step / WORD, stride_b);
            }
            else
            {
                matB[nj] = matB[nj].Load<linalg::CoopMatMatrixLayout.RowMajor>(StagedWords<WORD>.b, base_b + step * stride_b + col / WORD, stride_b);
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

void accumulateInBounds<T : ITorchVulkan & ICoopElement, TAcc : __BuiltinArithmeticType & ITorchVulkan, let WORD : int>(
    uint ti, CoopTile tile, CoopPushConstants<TAcc> pcs, inout Accumulator<TAcc> acc[WARP_FRAGS_M * WARP_FRAGS_N])
{
    uint4 regA[LOADS_A];
    uint4 regB[LOADS_B];

    uint stage = 0;
    loadTileFast<T, TAcc, WORD>(ti, tile, pcs, 0, regA, regB);
    storeTile<WORD>(ti, 0, regA, regB);
    GroupMemoryBarrierWithGroupSync();
    for (uint k = BK; k < pcs.k_dim; k += BK)
    {
        loadTileFast<T, TAcc, WORD>(ti, tile, pcs, k, regA, regB);
        multiplyStage<T, TAcc, WORD>(tile, stage, acc);
        storeTile<WORD>(ti, stage ^ 1, regA, regB);
        GroupMemoryBarrierWithGroupSync();
        stage ^= 1;
    }
    multiplyStage<T, TAcc, WORD>(tile, stage, acc);
}

void accumulateStaged<T : ITorchVulkan & ICoopElement, TAcc : __BuiltinArithmeticType & ITorchVulkan, let WORD : int>(
    uint ti, CoopTile tile, CoopPushConstants<TAcc> pcs, inout Accumulator<TAcc> acc[WARP_FRAGS_M * WARP_FRAGS_N])
{
    uint4 regA[LOADS_A];
    uint4 regB[LOADS_B];

    uint stage = 0;
    if (pcs.k_dim > 0)
    {
        loadTile<T, TAcc, WORD>(ti, tile, pcs, 0, regA, regB);
        storeTile<WORD>(ti, 0, regA, regB);
        GroupMemoryBarrierWithGroupSync();
    }

    // while the next tile is in bounds, its prefetch has no checks and no other load path in the loop
    uint k = 0;
    if (tileInBounds(tile, pcs))
    {
        for (; k + 2 * BK <= pcs.k_dim; k += BK)
        {
            loadTileFast<T, TAcc, WORD>(ti, tile, pcs, k + BK, regA, regB);
            multiplyStage<T, TAcc, WORD>(tile, stage, acc);
            storeTile<WORD>(ti, stage ^ 1, regA, regB);
            GroupMemoryBarrierWithGroupSync();
            stage ^= 1;
        }
    }

    for (; k < pcs.k_dim; k += BK)
    {
        bool has_next = k + BK < pcs.k_dim;
        if (has_next) loadTile<T, TAcc, WORD>(ti, tile, pcs, k + BK, regA, regB);
        multiplyStage<T, TAcc, WORD>(tile, stage, acc);
        if (has_next) storeTile<WORD>(ti, stage ^ 1, regA, regB);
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

void accumulateDirect<T : ITorchVulkan & ICoopElement, TAcc : __BuiltinArithmeticType & ITorchVulkan, let WORD : int>(
    uint ti, CoopTile tile, CoopPushConstants<TAcc> pcs, inout Accumulator<TAcc> acc[WARP_FRAGS_M * WARP_FRAGS_N])
{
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
    uint4 regA[LOADS_A];
    uint4 regB[LOADS_B];
    loadTile<T, TAcc, WORD>(ti, tile, pcs, k, regA, regB);
    storeTile<WORD>(ti, 0, regA, regB);
    GroupMemoryBarrierWithGroupSync();
    multiplyStage<T, TAcc, WORD>(tile, 0, acc);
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

void coopMatmulStaged<T : ITorchVulkan & ICoopElement, TAcc : __BuiltinArithmeticType & ITorchVulkan, TOut : ITorchVulkan & ICoopElement, let WORD : int>(
    uint3 wg, uint ti, CoopPushConstants<TAcc> pcs)
{
    CoopTile tile = makeTile<TAcc>(wg, ti, pcs);

    Accumulator<TAcc> acc[WARP_FRAGS_M * WARP_FRAGS_N];
    [unroll] for (uint i = 0; i < WARP_FRAGS_M * WARP_FRAGS_N; ++i) acc[i] = Accumulator<TAcc>(TAcc.ext_zero());
    GroupMemoryBarrierWithGroupSync();

    if (STAGES_IN_BOUNDS == 1) accumulateInBounds<T, TAcc, WORD>(ti, tile, pcs, acc);
    else accumulateStaged<T, TAcc, WORD>(ti, tile, pcs, acc);
    finishTile<TAcc, TOut>(wg, ti, tile, pcs, acc);
}

void coopMatmulDirect<T : ITorchVulkan & ICoopElement, TAcc : __BuiltinArithmeticType & ITorchVulkan, TOut : ITorchVulkan & ICoopElement, let WORD : int>(
    uint3 wg, uint ti, CoopPushConstants<TAcc> pcs)
{
    CoopTile tile = makeTile<TAcc>(wg, ti, pcs);

    Accumulator<TAcc> acc[WARP_FRAGS_M * WARP_FRAGS_N];
    [unroll] for (uint i = 0; i < WARP_FRAGS_M * WARP_FRAGS_N; ++i) acc[i] = Accumulator<TAcc>(TAcc.ext_zero());
    GroupMemoryBarrierWithGroupSync();

    accumulateDirect<T, TAcc, WORD>(ti, tile, pcs, acc);
    finishTile<TAcc, TOut>(wg, ti, tile, pcs, acc);
}

[shader("compute")]
[numthreads(WORKGROUP_SIZE, 1, 1)]
void matmul_coop_main<T : ITorchVulkan & ICoopElement, let WORD : int>(
    uint3 group : SV_GroupID,
    uint ti : SV_GroupIndex,
    uniform CoopPushConstants<T.Accum> pcs) where T.Accum : __BuiltinArithmeticType
{
    uint3 wg = tileOf(group);
    if (USE_SHARED_MEMORY == 1) coopMatmulStaged<T, T.Accum, T, WORD>(wg, ti, pcs);
    else coopMatmulDirect<T, T.Accum, T, WORD>(wg, ti, pcs);
}

// torch._int_mm: int8 operands, int32 accumulation and output
[shader("compute")]
[numthreads(WORKGROUP_SIZE, 1, 1)]
void int_mm_coop_main<T : ITorchVulkan & ICoopElement, let WORD : int>(
    uint3 group : SV_GroupID,
    uint ti : SV_GroupIndex,
    uniform CoopPushConstants<int32_t> pcs)
{
    uint3 wg = tileOf(group);
    if (USE_SHARED_MEMORY == 1) coopMatmulStaged<T, int32_t, int32_t, WORD>(wg, ti, pcs);
    else coopMatmulDirect<T, int32_t, int32_t, WORD>(wg, ti, pcs);
}
