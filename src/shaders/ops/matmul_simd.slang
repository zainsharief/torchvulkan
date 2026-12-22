module matmul_simd;

import helpers.gemm_simd;
import helpers.dot2;
import helpers.gemm_fixed;

struct MatmulPushConstants<T : ITorchVulkan>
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
    T.PushScalar alpha;
    T.PushScalar beta;
}

[shader("compute")]
[numthreads(WG_x, WG_y, 1)]
void matmul_simd_main<T : ITorchVulkan, let VEC : int>(
    uint3 li : SV_GroupThreadID,
    uint3 wg : SV_GroupID,
    uniform MatmulPushConstants<T.Accum> pcs) where T.Accum : ITileScalar
{
    typealias Acc = T.Accum;
    typealias Epilogue = LinearEpilogue<Acc, Activation<Acc>, AccumMatrix<T>>;

    static groupshared vector<Acc.Shared, 4> smemA[TILE_K * (TILE_M / 4 + 1)];
    static groupshared vector<Acc.Shared, VEC> smemB[TILE_K * (TILE_N / VEC)];

    AccumMatrix<T> a = AccumMatrix<T>(pcs.tensor_a, pcs.strides_A);
    AccumMatrix<T> b = AccumMatrix<T>(pcs.tensor_b, pcs.strides_B);
    AccumMatrix<T> bias = AccumMatrix<T>(pcs.tensor_bias, pcs.strides_bias);
    AccumMatrix<T> out = AccumMatrix<T>(pcs.tensor_out, pcs.strides_C);
    Epilogue epilogue = Epilogue(Acc.fromPushScalar(pcs.alpha), Acc.fromPushScalar(pcs.beta), bias);

    matmulTile<Acc, VEC, AccumMatrix<T>, AccumMatrix<T>, Epilogue, AccumMatrix<T>>(
        li, wg, wg.z, smemA, smemB, a, b, epilogue, out, pcs.M, pcs.N, pcs.K);
}

[shader("compute")]
[numthreads(WG_x, WG_y, 1)]
void matmul_fixed_main<T : ITorchVulkan>( // built for emulated float64 only; T just matches the other matmul entry points
    uint3 li : SV_GroupThreadID,
    uint3 wg : SV_GroupID,
    uniform MatmulPushConstants<Float64Emulated> pcs)
{
    typealias F = Float64Emulated;
    typealias Epilogue = LinearEpilogue<F, Activation<F>, AccumMatrix<F>>;

    AccumMatrix<F> a = AccumMatrix<F>(pcs.tensor_a, pcs.strides_A);
    AccumMatrix<F> b = AccumMatrix<F>(pcs.tensor_b, pcs.strides_B);
    AccumMatrix<F> bias = AccumMatrix<F>(pcs.tensor_bias, pcs.strides_bias);
    AccumMatrix<F> out = AccumMatrix<F>(pcs.tensor_out, pcs.strides_C);
    Epilogue epilogue = Epilogue(F.fromPushScalar(pcs.alpha), F.fromPushScalar(pcs.beta), bias);

    matmulFixed<Epilogue>(li, wg, wg.z, a, b, epilogue, out, pcs.M, pcs.N, pcs.K);
}

// float16 matmul on packed dot products: each OpFDot2MixAcc32VALVE multiplies a pair of halves along K and adds both
// products to a float32 accumulator (v_dot2_f32_f16 on AMD), so it does twice the FMAs of matmul_simd_main per instruction
// at the same accumulate precision. Only dispatched where VK_VALVE_shader_mixed_float_dot_product's
// shaderMixedFloatDotProductFloat16AccFloat32 is enabled.
//
// The workgroup is 8 x 16 threads (WG_x along N, WG_y along M) and each thread computes 16 columns by TILE_M / 16 rows;
// its columns are 4 runs of 4, 32 apart, so the 8 threads along N read 32 consecutive words of sB (no bank conflicts).
// Shared memory holds one K tile of 32 halves as K pairs, pair-major: sA[kp][m] and sB[kp][n] are uints of two halves,
// so a thread reads its rows and columns of one pair as uint4s. The next tile's global loads go to registers while this
// one computes, and are stored once every thread is past it. 32 halves per tile read a K-major operand (A, and
// F.linear's weight) 64 bytes per row; one stage of them fits where two of 16 did. IS_ALIGNED is ignored (the host
// passes 0 so the epilogue honours every stride); VEC_LOADS says rows are 16-byte aligned along K (and, for an N-major
// B, 8-byte aligned along N), so tiles inside the matrix load 8 halves at a time. DOT2_GROUP_M: workgroups walk
// DOT2_GROUP_M row tiles per column tile, so a weight larger than the GPU's caches is read once per group instead of
// once per row tile.

// id 9: gemm_simd's ids run to 8 (conv_simd uses 6)
[[vk::constant_id(9)]] const uint VEC_LOADS = 0;
// A is M-major (a transposed A, as in a weight gradient grad_out^T @ x): loaded like an N-major B
[[vk::constant_id(10)]] const uint A_MMAJOR = 0;
[[vk::constant_id(11)]] const uint DOT2_GROUP_M = 1;

static const int D2_TILE_N = 128;
static const int D2_TILE_K = 32;
static const int D2_RUNS = D2_TILE_K / 8; // 8-half load items per row along K
static const int D2_ITEMS = 4; // load items per thread, at most
static const int D2_KP = D2_TILE_K / 2;
static const int D2_TN = 16;
static const int D2_TM_MAX = 8; // rows per thread at TILE_M = 128
// pads each pair row by one uint4 so rows stay 16-byte aligned and the transposing stores spread over the banks
static const int D2_PAD = 4;
static const int D2_ROW_A = TILE_M + D2_PAD;
static const int D2_ROW_B = D2_TILE_N + D2_PAD;
static const int D2_STAGE_A = D2_KP * D2_ROW_A / 4;
static const int D2_STAGE_B = D2_KP * D2_ROW_B / 4;

static groupshared uint4 d2A[D2_STAGE_A];
static groupshared uint4 d2B[D2_STAGE_B];

uint halfBits(uint64_t address, uint offset)
{
    return uint(((uint16_t*)address)[offset]);
}

// VEC_LOADS loads: the host checked that these are 16- and 8-byte aligned. The pointers come from the address, not a
// half pointer (AMD's Windows compiler misreads a 16-bit pointer bitcast to a wider one).
uint4 load16(uint64_t p)
{
    return loadAligned<16>((uint4*)p);
}

uint2 load8(uint64_t p)
{
    return loadAligned<8>((uint2*)p);
}

uint4 packPairs(uint2 r0, uint2 r1)
{
    return uint4((r0.x & 0xffffu) | (r1.x << 16), (r0.x >> 16) | (r1.x & 0xffff0000u),
                 (r0.y & 0xffffu) | (r1.y << 16), (r0.y >> 16) | (r1.y & 0xffff0000u));
}

void storePair(bool is_a, uint kp, uint i, uint value)
{
    uint word = is_a ? kp * D2_ROW_A + i : kp * D2_ROW_B + i;
    if (is_a) d2A[word / 4][word % 4] = value;
    else d2B[word / 4][word % 4] = value;
}

// eight halves along K from element offset base + k * k_stride, as four K pairs; zero past the matrix
uint4 loadKRun(uint64_t address, uint base, uint k_stride, uint k, uint K, bool inside, bool vec)
{
    if (vec) return load16(address + uint64_t(base + k) * 2);
    uint4 pairs = uint4(0);
    [unroll] for (uint q = 0; q < 4; q++)
    {
        uint lo = (inside && k + 2 * q < K) ? halfBits(address, base + (k + 2 * q) * k_stride) : 0;
        uint hi = (inside && k + 2 * q + 1 < K) ? halfBits(address, base + (k + 2 * q + 1) * k_stride) : 0;
        pairs[q] = lo | (hi << 16);
    }
    return pairs;
}

// one thread's share of the tile loads, kept in registers between the global read and the shared-memory write.
// A (and a K-major B): item i covers row i / D2_RUNS, halves 8 * (i % D2_RUNS) .. +8 of the tile's K, so D2_RUNS lanes
// read 64 contiguous bytes. An N-major B: item i covers pair row i / 32 and columns 4 * (i % 32) .. +4, kept as its two
// K rows (xy, zw) and paired up in stash, so the compute doesn't wait for the loads. An M-major A the same way, pair
// row i / (TILE_M / 4) and rows 4 * (i % (TILE_M / 4)) .. +4: as many items as the K-major A.
struct Dot2Loader
{
    uint64_t a_address, b_address;
    TensorStrides sa, sb;
    uint batch, m0, n0, M, N, K, t;
    uint4 ra[D2_ITEMS], rb[D2_ITEMS];
    // the interior fast path: byte addresses of this thread's loads at k = 0, and how far they move per tile
    uint64_t pa[D2_ITEMS], pb[D2_ITEMS];
    uint64_t a_step, b_step;

    // a tile's load items: D2_RUNS per row of A (or of a K-major B) and per 4 columns of a K pair row of an N-major B;
    // a thread's items past them are idle
    bool active(uint p) { return p * (WG_x * WG_y) < D2_RUNS * TILE_M; }
    bool activeB(uint p) { return p * (WG_x * WG_y) < D2_RUNS * D2_TILE_N; }

    [mutating] void setupFast()
    {
        [unroll] for (uint p = 0; p < D2_ITEMS; p++)
        {
            uint item = t + p * (WG_x * WG_y);
            if (A_MMAJOR == 1) pa[p] = a_address + uint64_t(batch * sa.batch + 2 * (item / (TILE_M / 4)) * sa.col + m0 + 4 * (item % (TILE_M / 4))) * 2;
            else pa[p] = a_address + uint64_t(batch * sa.batch + (m0 + item / D2_RUNS) * sa.row + 8 * (item % D2_RUNS)) * 2;
            if (B_KMAJOR == 1) pb[p] = b_address + uint64_t(batch * sb.batch + (n0 + item / D2_RUNS) * sb.col + 8 * (item % D2_RUNS)) * 2;
            else pb[p] = b_address + uint64_t(batch * sb.batch + 2 * (item / 32) * sb.row + n0 + 4 * (item % 32)) * 2;
        }
        a_step = A_MMAJOR == 1 ? uint64_t(D2_TILE_K) * sa.col * 2 : uint64_t(D2_TILE_K) * 2;
        b_step = B_KMAJOR == 1 ? uint64_t(D2_TILE_K) * 2 : uint64_t(D2_TILE_K) * sb.row * 2;
    }

    // a tile wholly inside the matrix, with VEC_LOADS: no bounds checks, one 64-bit add per load
    [mutating] void fetchFast(uint tile)
    {
        [unroll] for (uint p = 0; p < D2_ITEMS; p++)
        {
            uint64_t a = pa[p] + uint64_t(tile) * a_step;
            if (!active(p)) {}
            else if (A_MMAJOR == 1) ra[p] = uint4(load8(a), load8(a + uint64_t(sa.col) * 2));
            else ra[p] = load16(a);
            uint64_t b = pb[p] + uint64_t(tile) * b_step;
            if (!activeB(p)) {}
            else if (B_KMAJOR == 1) rb[p] = load16(b);
            else rb[p] = uint4(load8(b), load8(b + uint64_t(sb.row) * 2));
        }
    }

    [mutating] void fetch(uint k0)
    {
        bool k_full = k0 + D2_TILE_K <= K;
        [unroll] for (uint p = 0; p < D2_ITEMS; p++)
        {
            uint item = t + p * (WG_x * WG_y);
            bool vec_a = VEC_LOADS == 1 && k_full && m0 + TILE_M <= M;
            if (!active(p)) {}
            else if (A_MMAJOR == 1)
            {
                uint k = k0 + 2 * (item / (TILE_M / 4));
                uint m = m0 + 4 * (item % (TILE_M / 4));
                uint base = batch * sa.batch + m * sa.row;
                if (vec_a)
                {
                    uint64_t row_k = a_address + uint64_t(base + k * sa.col) * 2;
                    ra[p] = uint4(load8(row_k), load8(row_k + uint64_t(sa.col) * 2));
                }
                else
                {
                    ra[p] = uint4(0);
                    [unroll] for (uint v = 0; v < 4; v++)
                    {
                        bool row_in = m + v < M;
                        uint lo = (row_in && k < K) ? halfBits(a_address, base + v * sa.row + k * sa.col) : 0;
                        uint hi = (row_in && k + 1 < K) ? halfBits(a_address, base + v * sa.row + (k + 1) * sa.col) : 0;
                        ra[p][v / 2] |= lo << (16 * (v % 2));
                        ra[p][2 + v / 2] |= hi << (16 * (v % 2));
                    }
                }
            }
            else
            {
                uint m = m0 + item / D2_RUNS;
                ra[p] = loadKRun(a_address, batch * sa.batch + m * sa.row, sa.col, k0 + 8 * (item % D2_RUNS), K, m < M, vec_a);
            }
            bool vec_b = VEC_LOADS == 1 && k_full && n0 + D2_TILE_N <= N;
            if (!activeB(p)) {}
            else if (B_KMAJOR == 1)
            {
                uint n = n0 + item / D2_RUNS;
                rb[p] = loadKRun(b_address, batch * sb.batch + n * sb.col, sb.row, k0 + 8 * (item % D2_RUNS), K, n < N, vec_b);
            }
            else
            {
                uint k = k0 + 2 * (item / 32);
                uint n = n0 + 4 * (item % 32);
                uint base = batch * sb.batch + n * sb.col;
                if (vec_b)
                {
                    uint64_t row_k = b_address + uint64_t(base + k * sb.row) * 2;
                    rb[p] = uint4(load8(row_k), load8(row_k + uint64_t(sb.row) * 2));
                }
                else
                {
                    rb[p] = uint4(0);
                    [unroll] for (uint v = 0; v < 4; v++)
                    {
                        bool col_in = n + v < N;
                        uint lo = (col_in && k < K) ? halfBits(b_address, base + v * sb.col + k * sb.row) : 0;
                        uint hi = (col_in && k + 1 < K) ? halfBits(b_address, base + v * sb.col + (k + 1) * sb.row) : 0;
                        rb[p][v / 2] |= lo << (16 * (v % 2));
                        rb[p][2 + v / 2] |= hi << (16 * (v % 2));
                    }
                }
            }
        }
    }

    void stash()
    {
        [unroll] for (uint p = 0; p < D2_ITEMS; p++)
        {
            uint item = t + p * (WG_x * WG_y);
            if (!active(p)) {}
            else if (A_MMAJOR == 1)
            {
                d2A[((item / (TILE_M / 4)) * D2_ROW_A + 4 * (item % (TILE_M / 4))) / 4] = packPairs(ra[p].xy, ra[p].zw);
            }
            else
            {
                [unroll] for (uint q = 0; q < 4; q++) storePair(true, 4 * (item % D2_RUNS) + q, item / D2_RUNS, ra[p][q]);
            }
            if (!activeB(p)) {}
            else if (B_KMAJOR == 1)
            {
                [unroll] for (uint q = 0; q < 4; q++) storePair(false, 4 * (item % D2_RUNS) + q, item / D2_RUNS, rb[p][q]);
            }
            else
            {
                d2B[((item / 32) * D2_ROW_B + 4 * (item % 32)) / 4] = packPairs(rb[p].xy, rb[p].zw);
            }
        }
    }
}

[shader("compute")]
[numthreads(WG_x, WG_y, 1)]
void matmul_dot2_main<T : ITorchVulkan>( // built for float16 only; T just matches the other matmul entry points
    uint3 li : SV_GroupThreadID,
    uint3 wg : SV_GroupID,
    uniform MatmulPushConstants<float> pcs)
{
    matmulDot2<Dot2Valve>(li, wg, pcs);
}

// without VK_VALVE_shader_mixed_float_dot_product: the same kernel, its pair products in plain float math
[shader("compute")]
[numthreads(WG_x, WG_y, 1)]
void matmul_dot2_plain_main<T : ITorchVulkan>(
    uint3 li : SV_GroupThreadID,
    uint3 wg : SV_GroupID,
    uniform MatmulPushConstants<float> pcs)
{
    matmulDot2<Dot2Plain>(li, wg, pcs);
}

void matmulDot2<D : IDot2>(uint3 li, uint3 wg, MatmulPushConstants<float> pcs)
{
    const int TM = TILE_M / 16;

    AccumMatrix<half> bias = AccumMatrix<half>(pcs.tensor_bias, pcs.strides_bias);
    AccumMatrix<half> out = AccumMatrix<half>(pcs.tensor_out, pcs.strides_C);

    uint batch = wg.z;
    // DOT2_GROUP_M row tiles per column tile, in dispatch order (1 is the grid's own order)
    uint tiles_n = (pcs.N + D2_TILE_N - 1) / D2_TILE_N;
    uint tiles_m = (pcs.M + TILE_M - 1) / TILE_M;
    uint id = wg.y * tiles_n + wg.x;
    uint first_m = (id / (DOT2_GROUP_M * tiles_n)) * DOT2_GROUP_M;
    uint group_rows = min(tiles_m - first_m, DOT2_GROUP_M);
    uint in_group = id % (DOT2_GROUP_M * tiles_n);
    uint m0 = (first_m + in_group % group_rows) * TILE_M;
    uint n0 = (in_group / group_rows) * D2_TILE_N;
    uint K = pcs.K;

    Dot2Loader ld;
    ld.a_address = pcs.tensor_a;
    ld.b_address = pcs.tensor_b;
    ld.sa = pcs.strides_A;
    ld.sb = pcs.strides_B;
    ld.batch = batch;
    ld.m0 = m0;
    ld.n0 = n0;
    ld.M = pcs.M;
    ld.N = pcs.N;
    ld.K = K;
    ld.t = li.y * WG_x + li.x;
    [ForceUnroll] for (int p = 0; p < D2_ITEMS; p++) { ld.ra[p] = uint4(0); ld.rb[p] = uint4(0); }

    // sized and looped by the largest TM, a compile-time constant: indexed under a spec-constant bound, AMD's Windows
    // compiler kept the 8 x 16 accumulators in scratch memory and reloaded them every K tile
    float acc[D2_TM_MAX][D2_TN];
    [ForceUnroll] for (int i = 0; i < D2_TM_MAX; i++)
    {
        [ForceUnroll] for (int j = 0; j < D2_TN; j++) acc[i][j] = 0.0;
    }

    uint row0 = li.y * TM;
    uint col0 = li.x * 4;

    // a workgroup whose tile lies inside the matrix loads its full K tiles without bounds checks
    bool interior = VEC_LOADS == 1 && m0 + TILE_M <= pcs.M && n0 + D2_TILE_N <= pcs.N;
    uint full_tiles = interior ? K / D2_TILE_K : 0;
    ld.setupFast();

    if (full_tiles > 0) ld.fetchFast(0);
    else ld.fetch(0);
    ld.stash();
    GroupMemoryBarrierWithGroupSync();

    uint tile = 0;
    for (uint k0 = 0; k0 < K; k0 += D2_TILE_K)
    {
        bool more = k0 + D2_TILE_K < K;
        tile++;
        if (more)
        {
            if (tile < full_tiles) ld.fetchFast(tile);
            else ld.fetch(k0 + D2_TILE_K);
        }

        // a real loop, not unrolled: unrolled, LLPC (AMD_ENABLE_LLPC=1) hoisted all 8 pairs' shared-memory reads ahead
        // of the dot products and ran out of registers (256 VGPRs, scratch, 2 TFLOPS at TILE_M = 128); AMD's default
        // compiler unrolls it either way
        // indices as a base plus kp times a row of uint4s plus constants, so the compiler keeps one running address
        // per operand and reaches the rest through the reads' offsets (row0, col0 and the pad are multiples of 4)
        uint a_base = row0 / 4;
        uint b_base = col0 / 4;
        [loop] for (uint kp = 0; kp < D2_KP; kp++)
        {
            uint a[D2_TM_MAX];
            [ForceUnroll] for (int i = 0; i < D2_TM_MAX; i += 4)
            {
                if (i < TM)
                {
                    uint4 a4 = d2A[a_base + kp * (D2_ROW_A / 4) + i / 4];
                    a[i] = a4.x; a[i + 1] = a4.y; a[i + 2] = a4.z; a[i + 3] = a4.w;
                }
            }
            uint b[D2_TN];
            [ForceUnroll] for (int j = 0; j < D2_TN; j += 4)
            {
                uint4 b4 = d2B[b_base + kp * (D2_ROW_B / 4) + 2 * j];
                b[j] = b4.x; b[j + 1] = b4.y; b[j + 2] = b4.z; b[j + 3] = b4.w;
            }

            [ForceUnroll] for (int i = 0; i < D2_TM_MAX; i++)
            {
                if (i < TM)
                {
                    [ForceUnroll] for (int j = 0; j < D2_TN; j++) acc[i][j] = D.acc(a[i], b[j], acc[i][j]);
                }
            }
        }

        // every thread is past this tile before the next one replaces it
        if (more)
        {
            GroupMemoryBarrierWithGroupSync();
            ld.stash();
            GroupMemoryBarrierWithGroupSync();
        }
    }

    [ForceUnroll] for (int i = 0; i < D2_TM_MAX; i++)
    {
        uint row = m0 + row0 + i;
        if (i < TM && row < pcs.M)
        {
            // the row's bias is read before any of it is stored, so its 16 loads are in flight together (stores may
            // alias the bias, so the compiler otherwise waits on each load in turn); columns past N read column N - 1
            float bv[D2_TN];
            [ForceUnroll] for (int j = 0; j < D2_TN; j++)
            {
                uint col = n0 + col0 + 32 * (j / 4) + j % 4;
                bv[j] = HAS_BIAS == 1 ? bias.load(batch, row, min(col, pcs.N - 1)) : 0.0;
            }
            [ForceUnroll] for (int j = 0; j < D2_TN; j++)
            {
                uint col = n0 + col0 + 32 * (j / 4) + j % 4;
                float value = acc[i][j] * pcs.alpha;
                if (HAS_BIAS == 1) value = value + bv[j] * pcs.beta;
                if (col < pcs.N) out.store(batch, row, col, Activation<float>.eval(value));
            }
        }
    }
}
