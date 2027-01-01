module sort;

__exported import core.dtype;
import core.indexing;

[[vk::constant_id(0)]] public const uint WG_x = 0;
[[vk::constant_id(1)]] public const uint DESCENDING = 0;
[[vk::constant_id(2)]] public const uint LOAD = 0; // keys_in is the unpadded input, sorted from single keys

// must match SORT_BLOCK in sort.cpp
static const uint SORT_BLOCK = 1024;

public struct SortPushConstants
{
    public uint64_t keys_in;
    public uint64_t positions_in;
    public uint64_t keys_out;
    public uint64_t positions_out;
    public uint64_t threads;
    public uint n;
    public uint padded;
    public uint block;
    public uint distance;
}

public struct SortBlocksPushConstants
{
    public uint64_t keys_in;
    public uint64_t positions_in;
    public uint64_t keys_out;
    public uint64_t positions_out;
    public uint64_t numel;
    public uint n;
    public uint padded;
    public uint block;
}

bool sortsBefore<T : ITorchVulkan>(T x, int64_t px, T y, int64_t py, uint n)
{
    bool pad_x = px >= int64_t(n);
    bool pad_y = py >= int64_t(n);
    if (pad_x || pad_y) return pad_x == pad_y ? px < py : pad_y;

    bool nan_x = T.ext_isnan(x);
    bool nan_y = T.ext_isnan(y);
    if (nan_x || nan_y)
    {
        if (nan_x && nan_y) return px < py;
        return DESCENDING == 1 ? nan_x : nan_y;
    }

    if (DESCENDING == 1)
    {
        if (T.ext_gt(x, y)) return true;
        if (T.ext_gt(y, x)) return false;
    }
    else
    {
        if (T.ext_lt(x, y)) return true;
        if (T.ext_lt(y, x)) return false;
    }
    return px < py;
}

public void sortKernel<T : ITorchVulkan>(uint3 gi, SortPushConstants pcs)
{
    uint idx = flat_thread(gi, WG_x);
    if (uint64_t(idx) >= pcs.threads) return;

    int64_t* positions_out = (int64_t*)pcs.positions_out;
    int64_t* positions_in = (int64_t*)pcs.positions_in;

    uint half_padded = pcs.padded / 2;
    uint line = idx / half_padded;
    uint q = idx % half_padded;
    uint i = 2 * pcs.distance * (q / pcs.distance) + (q % pcs.distance);
    uint64_t a = uint64_t(line) * pcs.padded + i;
    uint64_t b = a + pcs.distance;

    T key_a = T.load(pcs.keys_in, a);
    T key_b = T.load(pcs.keys_in, b);
    int64_t pos_a = positions_in[a];
    int64_t pos_b = positions_in[b];

    // the first half of each block sorts forwards, the second backwards, which makes it bitonic
    bool forwards = (i & pcs.block) == 0;
    bool swap = forwards ? sortsBefore<T>(key_b, pos_b, key_a, pos_a, pcs.n) : sortsBefore<T>(key_a, pos_a, key_b, pos_b, pcs.n);

    T.store(pcs.keys_out, a, swap ? key_b : key_a);
    T.store(pcs.keys_out, b, swap ? key_a : key_b);
    positions_out[a] = swap ? pos_b : pos_a;
    positions_out[b] = swap ? pos_a : pos_b;
}

// keys as Accum: lavapipe orders shared float16 keys wrongly on CPUs with native float16 (AVX512-FP16)
struct SharedBlock<T : ITorchVulkan>
{
    static groupshared T.Accum keys[SORT_BLOCK];
    static groupshared uint positions[SORT_BLOCK];
}

// the steps with a distance under SORT_BLOCK: with LOAD of every stage up to pcs.block, else of that one stage
void sortBlocks<T : ITorchVulkan>(uint wg, uint t, SortBlocksPushConstants pcs)
{
    int64_t* positions_in = (int64_t*)pcs.positions_in;
    int64_t* positions_out = (int64_t*)pcs.positions_out;
    uint base = wg * SORT_BLOCK;
    uint count = uint(min(pcs.numel - base, uint64_t(SORT_BLOCK)));

    for (uint i = t; i < count; i += WG_x)
    {
        uint idx = base + i;
        uint p = idx % pcs.padded;
        if (LOAD == 1)
        {
            if (p < pcs.n) SharedBlock<T>.keys[i] = T.load(pcs.keys_in, uint64_t(idx / pcs.padded) * pcs.n + p).toAccum();
            else SharedBlock<T>.keys[i] = T.Accum.ext_zero();
            SharedBlock<T>.positions[i] = p;
        }
        else
        {
            SharedBlock<T>.keys[i] = T.load(pcs.keys_in, idx).toAccum();
            SharedBlock<T>.positions[i] = uint(positions_in[idx]);
        }
    }

    for (uint block = LOAD == 1 ? 2 : pcs.block; block <= pcs.block; block *= 2)
    {
        for (uint distance = min(block, SORT_BLOCK) / 2; distance > 0; distance /= 2)
        {
            GroupMemoryBarrierWithGroupSync();
            for (uint q = t; q < count / 2; q += WG_x)
            {
                uint a = 2 * distance * (q / distance) + q % distance;
                uint b = a + distance;
                T.Accum key_a = SharedBlock<T>.keys[a];
                T.Accum key_b = SharedBlock<T>.keys[b];
                uint pos_a = SharedBlock<T>.positions[a];
                uint pos_b = SharedBlock<T>.positions[b];
                bool forwards = (((base + a) % pcs.padded) & block) == 0;
                bool swap = forwards ? sortsBefore<T.Accum>(key_b, pos_b, key_a, pos_a, pcs.n) : sortsBefore<T.Accum>(key_a, pos_a, key_b, pos_b, pcs.n);
                if (swap)
                {
                    SharedBlock<T>.keys[a] = key_b;
                    SharedBlock<T>.keys[b] = key_a;
                    SharedBlock<T>.positions[a] = pos_b;
                    SharedBlock<T>.positions[b] = pos_a;
                }
            }
        }
    }

    GroupMemoryBarrierWithGroupSync();
    for (uint i = t; i < count; i += WG_x)
    {
        T.store(pcs.keys_out, base + i, T.fromAccumExact(SharedBlock<T>.keys[i]));
        positions_out[base + i] = int64_t(SharedBlock<T>.positions[i]);
    }
}

[shader("compute")]
[numthreads(WG_x, 1, 1)]
void sort_blocks_main<T : ITorchVulkan>(
    uint3 wg : SV_GroupID,
    uint t : SV_GroupIndex,
    uniform SortBlocksPushConstants pcs)
{
    sortBlocks<T>(flat_group(wg), t, pcs);
}

[shader("compute")]
[numthreads(WG_x, 1, 1)]
void sort_main<T : ITorchVulkan>(
    uint3 gi : SV_DispatchThreadID,
    uniform SortPushConstants pcs)
{
    sortKernel<T>(gi, pcs);
}
