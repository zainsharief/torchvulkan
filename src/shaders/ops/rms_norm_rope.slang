module rms_norm_rope;

__exported import core.dtype;
import core.indexing;

[[vk::constant_id(0)]] public const uint WG_x = 256;
[[vk::constant_id(1)]] public const uint HALF = 64;      // head_dim / 2, a power of two that divides WG_x
[[vk::constant_id(2)]] public const uint HAS_WEIGHT = 1;

// torchvulkan::rms_norm_rope: per head row of a [B, L, H, D] input, RMSNorm over D (times an optional [D] weight)
// and split-half rotary embedding, pair i = (i, i + D/2) rotated by the 2x2 matrix freqs[b, l, h, i] (float32,
// [B|1, L, H|1, D/2, 2, 2]), in one pass and in float32: out_i = f00 n_i + f01 n_{i+D/2}, out_{i+D/2} = f10 n_i + f11 n_{i+D/2}.
// Each lane owns one pair, a workgroup WG_x / HALF rows.
struct RmsNormRopePushConstants
{
    uint64_t x;
    uint64_t freqs;
    uint64_t weight;
    uint64_t out;
    uint rows;      // B * L * H
    uint heads;     // H
    uint length;    // L
    uint xs_b;      // x strides in elements; D is contiguous
    uint xs_l;
    uint xs_h;
    uint fs_b;      // freqs strides in elements, 0 where broadcast; a pair's 2x2 matrix is contiguous
    uint fs_l;
    uint fs_h;
    uint fs_i;
    float eps;
}

static groupshared float red[WG_x];

[shader("compute")]
[numthreads(WG_x, 1, 1)]
void rms_norm_rope_main<T : ITorchVulkan>(
    uint3 group_id : SV_GroupID,
    uint3 group_thread_id : SV_GroupThreadID,
    uniform RmsNormRopePushConstants p)
{
    uint lane = group_thread_id.x;
    uint seg = lane / HALF;
    uint i = lane - seg * HALF;
    uint row = flat_group(group_id) * (WG_x / HALF) + seg;
    bool live = row < p.rows;
    uint r = live ? row : p.rows - 1;
    uint h = r % p.heads;
    uint l = (r / p.heads) % p.length;
    uint b = r / p.heads / p.length;

    // elements only through T.load and T.store: an emulated dtype keeps them in whole 32-bit words
    uint64_t x0 = uint64_t(b) * p.xs_b + uint64_t(l) * p.xs_l + uint64_t(h) * p.xs_h;
    float a = castValue<T, float>(T.load(p.x, x0 + i));
    float c = castValue<T, float>(T.load(p.x, x0 + i + HALF));
    red[lane] = a * a + c * c;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = HALF / 2; s > 0; s /= 2)
    {
        if (i < s) red[lane] = red[lane] + red[lane + s];
        GroupMemoryBarrierWithGroupSync();
    }
    float rstd = rsqrt(red[seg * HALF] / float(2 * HALF) + p.eps);
    a = a * rstd;
    c = c * rstd;
    if (HAS_WEIGHT == 1)
    {
        a = a * castValue<T, float>(T.load(p.weight, i));
        c = c * castValue<T, float>(T.load(p.weight, i + HALF));
    }
    float* f = ((float*)p.freqs) + uint64_t(b) * p.fs_b + uint64_t(l) * p.fs_l + uint64_t(h) * p.fs_h + uint64_t(i) * p.fs_i;
    if (!live) return;
    uint64_t o = uint64_t(row) * (2 * HALF);
    T.store(p.out, o + i, castValue<float, T>(f[0] * a + f[1] * c));
    T.store(p.out, o + i + HALF, castValue<float, T>(f[2] * a + f[3] * c));
}
