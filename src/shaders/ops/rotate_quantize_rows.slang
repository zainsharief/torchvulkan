module rotate_quantize_rows;

__exported import core.dtype;
import core.indexing;

[[vk::constant_id(0)]] public const uint WG_x = 256;
// the row in float32, from the host: Slang can't size an array by an expression of spec constants
[[vk::constant_id(1)]] public const uint ROW_SMEM = 1;
[[vk::constant_id(2)]] public const uint BLOCK = 256;   // Hadamard block, a power of 4
[[vk::constant_id(3)]] public const uint STAGES = 4;    // log4(BLOCK)

// torchvulkan::rotate_quantize_per_row: each row of a [rows, cols] input times the block-diagonal regular Hadamard
// (Kronecker powers of H4 = [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]], scaled by 1/sqrt(BLOCK)), then
// quantize_per_row's symmetric int8 quantization, in one pass: the rotated row stays in shared memory. The rotation is
// a radix-4 butterfly over each base-4 digit of the index within a block (H4 is symmetric, so x @ H = H x).
struct RotateQuantizePushConstants
{
    uint64_t x;
    uint64_t q;
    uint64_t scale;
    uint rows;
    uint cols;
    uint x_row_stride;
    float qmax;
    float norm; // 1 / sqrt(BLOCK)
}

static groupshared float row_smem[ROW_SMEM];
static groupshared float red[WG_x];

[shader("compute")]
[numthreads(WG_x, 1, 1)]
void rotate_quantize_rows_main<T : ITorchVulkan>(
    uint3 group_id : SV_GroupID,
    uint3 group_thread_id : SV_GroupThreadID,
    uniform RotateQuantizePushConstants p)
{
    uint row = flat_group(group_id);
    uint lane = group_thread_id.x;
    if (row >= p.rows) return;

    // elements only through T.load: an emulated dtype keeps them in whole 32-bit words
    uint64_t x0 = uint64_t(row) * p.x_row_stride;
    int8_t* q = ((int8_t*)p.q) + uint64_t(row) * p.cols;

    for (uint j = lane; j < p.cols; j += WG_x) row_smem[j] = castValue<T, float>(T.load(p.x, x0 + j)) * p.norm;
    GroupMemoryBarrierWithGroupSync();

    uint quads = p.cols / 4;
    uint stride = 1;
    for (uint s = 0; s < STAGES; s++)
    {
        for (uint t = lane; t < quads; t += WG_x)
        {
            // quad t of its block: the digit at `stride` varies, the others are fixed
            uint b = t / (BLOCK / 4);
            uint j = t - b * (BLOCK / 4);
            uint lo = j % stride;
            uint base = b * BLOCK + (j - lo) * 4 + lo;
            float a0 = row_smem[base], a1 = row_smem[base + stride], a2 = row_smem[base + 2 * stride], a3 = row_smem[base + 3 * stride];
            row_smem[base] = a0 + a1 + a2 - a3;
            row_smem[base + stride] = a0 + a1 - a2 + a3;
            row_smem[base + 2 * stride] = a0 - a1 + a2 + a3;
            row_smem[base + 3 * stride] = -a0 + a1 + a2 + a3;
        }
        stride *= 4;
        GroupMemoryBarrierWithGroupSync();
    }

    float m = 0.0f;
    for (uint j = lane; j < p.cols; j += WG_x) m = max(m, abs(row_smem[j]));
    red[lane] = m;
    GroupMemoryBarrierWithGroupSync();
    for (uint r = WG_x / 2; r > 0; r /= 2)
    {
        if (lane < r) red[lane] = max(red[lane], red[lane + r]);
        GroupMemoryBarrierWithGroupSync();
    }
    float amax = max(red[0], 1e-10f);
    float inv = (1.0f / amax) * p.qmax;
    if (lane == 0) ((float*)p.scale)[row] = amax / p.qmax;
    for (uint j = lane; j < p.cols; j += WG_x)
    {
        float v = clamp(float.ext_round(row_smem[j] * inv), -p.qmax, p.qmax);
        q[j] = int8_t(int(v));
    }
}
