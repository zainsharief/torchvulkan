module gemm_fixed;

import helpers.gemm_simd;

/*
Emulated float64 matmul in block fixed point. Each TILE_K-long run of a row of A, and of a column of B, is aligned to its
own largest exponent as 58-bit integers in two signed 29-bit limbs, so a product is three 32x32->64 integer multiply-adds
with no rounding or alignment of its own. A run's sum folds into a 62-bit accumulator that keeps its own exponent and is
rounded to binary64 once, at the end.

A product loses at most 1.25 units of 2^58, where a run's largest product can reach 2^116 (each operand to the nearest
integer, and the low limbs' product). The float32 sum of |a||b| certifies per run that the result stays within a float64
matmul's error bound, K * 2^-53 * sum |a||b|; a run that fails it, or holds an inf or NaN, is summed in softfloat.
*/

static const int FIXED_TILE_M = 64;
static const int FIXED_THREAD_M = 4;
static const int FIXED_THREAD_N = 4;
static const int FIXED_THREADS_OUT = FIXED_THREAD_M * FIXED_THREAD_N;
// uint4s per K row, two elements each; A's are padded by one against bank conflicts
static const int FIXED_ROW_A = FIXED_TILE_M / 2 + 1;
static const int FIXED_ROW_B = TILE_N / 2;
static const int FIXED_EMPTY = -0x100000; // the exponent of a sum with nothing in it

// must match matmul_simd_fits in matmul.cpp. An element is its float64 bits, then its two limbs
groupshared uint4 fixedA[TILE_K * FIXED_ROW_A];
groupshared uint4 fixedB[TILE_K * FIXED_ROW_B];
// each run's largest exponent, in two sets: one is cleared while the other is in use
groupshared uint fixedExponentA[2][FIXED_TILE_M];
groupshared uint fixedExponentB[2][TILE_N];

// biased; 1 for a subnormal, 0 for zero
uint runExponent(uint2 bits)
{
    uint e = (bits.y >> 20) & 0x7FFu;
    return select((e == 0) & (((bits.y & 0xFFFFFu) | bits.x) != 0), 1u, e);
}

// the limbs (hi, lo) of a float64 in a run whose largest exponent is top: hi * 2^29 + lo. A nonzero value stays nonzero
int2 alignToRun(uint2 bits, uint top)
{
    uint64_t sig = (uint64_t(bits.y & 0xFFFFFu) << 32) | uint64_t(bits.x);
    sig |= select(((bits.y >> 20) & 0x7FFu) != 0, 1ull << 52, 0ull);
    sig <<= 5;
    uint shift = min(top - runExponent(bits), 62u);
    uint64_t magnitude = (sig + ((1ull << shift) >> 1)) >> shift;
    magnitude = select((magnitude == 0) & (sig != 0), 1ull, magnitude);
    int64_t v = select((bits.y >> 31) != 0, -int64_t(magnitude), int64_t(magnitude));
    int hi = int((v + (1ll << 28)) >> 29);
    return int2(hi, int(v - (int64_t(hi) << 29)));
}

// the |a||b| sum a run needs, in units of 2^58: K * 2^-53 times it covers the run's error and the final rounding.
// A single product (K = 1) can't absorb both, so it always runs in softfloat, which rounds it exactly
float certifiedSum(uint K)
{
    if (K == 1) return asfloat(0x7F800000u);
    return K < 5 ? 7.205759403792794e16 : 1.8014398509481984e16; // 2^56, 2^54
}

struct FixedSum
{
    int64_t value; // below 2^62 in magnitude
    int exponent;

    [mutating] void add(int64_t v, int e)
    {
        int top = max(exponent, e);
        int64_t sum = (value >> uint(min(top - exponent, 63))) + (v >> uint(min(top - e, 63)));
        bool wide = (sum ^ (sum << 1)) < 0;
        value = select(wide, sum >> 1, sum);
        exponent = top + select(wide, 1, 0);
    }

    Float64Emulated rounded()
    {
        if (value == 0) return Float64Emulated.zero(false);
        return Float64Emulated.rounded(value < 0, exponent, value < 0 ? uint64_t(-value) : uint64_t(value), false);
    }
}

// a run in softfloat, from global memory as shared memory holds only its limbs
[noinline]
Float64Emulated softRun(AccumMatrix<Float64Emulated> a, AccumMatrix<Float64Emulated> b, uint batch, uint row, uint col, uint k_start, uint k_end)
{
    Float64Emulated sum = Float64Emulated.zero(false);
    [loop] for (uint k = k_start; k < k_end; k++) sum = sum + a.load(batch, row, k) * b.load(batch, k, col);
    return sum;
}

// WG_x * FIXED_THREAD_N columns by FIXED_TILE_M rows per workgroup
public void matmulFixed<E : IMatmulEpilogue<Float64Emulated>>(
    uint3 li,
    uint3 wg,
    uint batch,
    AccumMatrix<Float64Emulated> a,
    AccumMatrix<Float64Emulated> b,
    E epilogue,
    AccumMatrix<Float64Emulated> out,
    uint M,
    uint N,
    uint K)
{
    uint tile_n = WG_x * FIXED_THREAD_N;
    uint threads = WG_x * WG_y;
    uint t = li.y * WG_x + li.x;
    uint tile_row = wg.y * FIXED_TILE_M;
    uint tile_col = wg.x * tile_n;
    uint row0 = li.y * FIXED_THREAD_M;
    uint col0 = li.x * FIXED_THREAD_N;
    uint loads_a = FIXED_TILE_M * TILE_K / threads;
    uint loads_b = tile_n * TILE_K / threads;
    float certified = certifiedSum(K);

    FixedSum acc[FIXED_THREAD_M][FIXED_THREAD_N];
    [ForceUnroll] for (int i = 0; i < FIXED_THREAD_M; i++)
    {
        [ForceUnroll] for (int j = 0; j < FIXED_THREAD_N; j++)
        {
            acc[i][j].value = 0;
            acc[i][j].exponent = FIXED_EMPTY;
        }
    }
    // a bit per output whose sum met an inf or NaN
    uint pos_inf = 0, neg_inf = 0, nans = 0;

    if (t < FIXED_TILE_M) fixedExponentA[0][t] = 0;
    if (t < tile_n) fixedExponentB[0][t] = 0;
    GroupMemoryBarrierWithGroupSync();

    uint set = 0;
    for (uint k_block = 0; k_block < K; k_block += TILE_K)
    {
        [unroll] for (int i = 0; i < loads_a; i++)
        {
            uint item = t + i * threads;
            uint r = item / TILE_K, k = item % TILE_K;
            uint2 bits = uint2(0);
            if (tile_row + r < M && k_block + k < K) bits = loadBits(a, batch, tile_row + r, k_block + k);
            if (r % 2 == 0) fixedA[k * FIXED_ROW_A + r / 2].xy = bits;
            else fixedA[k * FIXED_ROW_A + r / 2].zw = bits;
            InterlockedMax(fixedExponentA[set][r], runExponent(bits));
        }
        [unroll] for (int i = 0; i < loads_b; i++)
        {
            uint item = t + i * threads;
            uint k = item / tile_n, c = item % tile_n;
            uint2 bits = uint2(0);
            if (k_block + k < K && tile_col + c < N) bits = loadBits(b, batch, k_block + k, tile_col + c);
            if (c % 2 == 0) fixedB[k * FIXED_ROW_B + c / 2].xy = bits;
            else fixedB[k * FIXED_ROW_B + c / 2].zw = bits;
            InterlockedMax(fixedExponentB[set][c], runExponent(bits));
        }
        GroupMemoryBarrierWithGroupSync();

        // each thread aligns the elements it loaded, in place
        [unroll] for (int i = 0; i < loads_a; i++)
        {
            uint item = t + i * threads;
            uint r = item / TILE_K, k = item % TILE_K;
            uint4 pair = fixedA[k * FIXED_ROW_A + r / 2];
            uint2 limbs = asuint(alignToRun(select(r % 2 == 0, pair.xy, pair.zw), fixedExponentA[set][r]));
            if (r % 2 == 0) fixedA[k * FIXED_ROW_A + r / 2].xy = limbs;
            else fixedA[k * FIXED_ROW_A + r / 2].zw = limbs;
        }
        [unroll] for (int i = 0; i < loads_b; i++)
        {
            uint item = t + i * threads;
            uint k = item / tile_n, c = item % tile_n;
            uint4 pair = fixedB[k * FIXED_ROW_B + c / 2];
            uint2 limbs = asuint(alignToRun(select(c % 2 == 0, pair.xy, pair.zw), fixedExponentB[set][c]));
            if (c % 2 == 0) fixedB[k * FIXED_ROW_B + c / 2].xy = limbs;
            else fixedB[k * FIXED_ROW_B + c / 2].zw = limbs;
        }
        if (t < FIXED_TILE_M) fixedExponentA[set ^ 1][t] = 0;
        if (t < tile_n) fixedExponentB[set ^ 1][t] = 0;
        GroupMemoryBarrierWithGroupSync();

        // sums of the limb products worth 2^58 and 2^29, and of |a||b| in units of 2^58
        int64_t high[FIXED_THREAD_M][FIXED_THREAD_N];
        int64_t mid[FIXED_THREAD_M][FIXED_THREAD_N];
        float size[FIXED_THREAD_M][FIXED_THREAD_N];
        [ForceUnroll] for (int i = 0; i < FIXED_THREAD_M; i++)
        {
            [ForceUnroll] for (int j = 0; j < FIXED_THREAD_N; j++)
            {
                high[i][j] = 0;
                mid[i][j] = 0;
                size[i][j] = 0.0;
            }
        }

        [loop] for (int k = 0; k < TILE_K; k++)
        {
            int2 av[FIXED_THREAD_M], bv[FIXED_THREAD_N];
            [ForceUnroll] for (int q = 0; q < FIXED_THREAD_M / 2; q++)
            {
                int4 pair = asint(fixedA[k * FIXED_ROW_A + row0 / 2 + q]);
                av[2 * q] = pair.xy;
                av[2 * q + 1] = pair.zw;
            }
            [ForceUnroll] for (int q = 0; q < FIXED_THREAD_N / 2; q++)
            {
                int4 pair = asint(fixedB[k * FIXED_ROW_B + col0 / 2 + q]);
                bv[2 * q] = pair.xy;
                bv[2 * q + 1] = pair.zw;
            }
            float am[FIXED_THREAD_M], bm[FIXED_THREAD_N];
            [ForceUnroll] for (int i = 0; i < FIXED_THREAD_M; i++) am[i] = abs(float(av[i].x) + float(av[i].y) * 1.862645149230957e-9); // 2^-29
            [ForceUnroll] for (int j = 0; j < FIXED_THREAD_N; j++) bm[j] = abs(float(bv[j].x) + float(bv[j].y) * 1.862645149230957e-9);

            [ForceUnroll] for (int i = 0; i < FIXED_THREAD_M; i++)
            {
                [ForceUnroll] for (int j = 0; j < FIXED_THREAD_N; j++)
                {
                    high[i][j] += int64_t(av[i].x) * int64_t(bv[j].x);
                    mid[i][j] += int64_t(av[i].x) * int64_t(bv[j].y);
                    mid[i][j] += int64_t(av[i].y) * int64_t(bv[j].x);
                    size[i][j] += am[i] * bm[j];
                }
            }
        }

        uint soft_runs = 0;
        [ForceUnroll] for (int i = 0; i < FIXED_THREAD_M; i++)
        {
            int ea = int(fixedExponentA[set][row0 + i]);
            [ForceUnroll] for (int j = 0; j < FIXED_THREAD_N; j++)
            {
                int eb = int(fixedExponentB[set][col0 + j]);
                bool zero = size[i][j] == 0.0;
                bool soft = (ea == 0x7FF) | (eb == 0x7FF) | (!zero & (size[i][j] < certified));
                soft_runs |= select(soft, 1u << uint(i * FIXED_THREAD_N + j), 0u);
                int64_t sum = high[i][j] + ((mid[i][j] + (1ll << 28)) >> 29);
                acc[i][j].add(select(soft | zero, 0ll, sum >> 1), select(soft | zero, FIXED_EMPTY, ea + eb - 2101));
            }
        }

        [loop] while (soft_runs != 0)
        {
            uint n = uint(firstbitlow(soft_runs));
            uint bit = 1u << n;
            soft_runs ^= bit;
            uint row = tile_row + row0 + n / FIXED_THREAD_N;
            uint col = tile_col + col0 + n % FIXED_THREAD_N;
            if (row >= M || col >= N) continue;
            Float64Emulated run = softRun(a, b, batch, row, col, k_block, min(k_block + TILE_K, K));
            if (run.isNaN()) nans |= bit;
            else if (run.isInf() && run.negative) neg_inf |= bit;
            else if (run.isInf()) pos_inf |= bit;
            else if (!run.isZero())
            {
                int64_t v = int64_t(run.sig << 8);
                [ForceUnroll] for (int i = 0; i < FIXED_THREADS_OUT; i++)
                {
                    if (n == uint(i)) acc[i / FIXED_THREAD_N][i % FIXED_THREAD_N].add(run.negative ? -v : v, run.exponent - 8);
                }
            }
        }

        set ^= 1;
        GroupMemoryBarrierWithGroupSync();
    }
    nans |= pos_inf & neg_inf;

    [ForceUnroll] for (int i = 0; i < FIXED_THREAD_M; i++)
    {
        uint row = tile_row + row0 + i;
        [ForceUnroll] for (int j = 0; j < FIXED_THREAD_N; j++)
        {
            uint col = tile_col + col0 + j;
            if (row < M && col < N)
            {
                uint bit = 1u << uint(i * FIXED_THREAD_N + j);
                Float64Emulated value = acc[i][j].rounded();
                if ((nans & bit) != 0) value = Float64Emulated.nan();
                else if (((pos_inf | neg_inf) & bit) != 0) value = Float64Emulated.infinity((neg_inf & bit) != 0);
                out.store(batch, row, col, epilogue.apply(batch, row, col, value));
            }
        }
    }
}

// a float64's bits, without decoding it
[ForceInline]
uint2 loadBits(AccumMatrix<Float64Emulated> m, uint batch, uint row, uint col)
{
    return bit_cast<uint2>(((uint64_t*)m.matrix.address)[m.matrix.offset(batch, row, col)]);
}
