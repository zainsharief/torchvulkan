module index_add;

__exported import core.dtype;
import core.indexing;

[[vk::constant_id(0)]] public const uint WG_x = 0;

public struct IndexAddPushConstants
{
    public uint64_t out; // float32
    public uint64_t src;
    public uint64_t index;
    public int64_t rows;
    public int64_t skip;
    public uint count;
    public uint n;
    public uint d;
}

// out[o, index[k], c] += src[o, k, c], in any order
public void indexAddKernel<T : ITorchVulkan>(uint3 gi, IndexAddPushConstants pcs)
{
    uint i = flat_thread(gi, WG_x);
    if (i >= pcs.count) return;

    uint k = i / pcs.d;
    uint c = i % pcs.d;
    uint o = k / pcs.n;
    int64_t row = ((int64_t*)pcs.index)[k % pcs.n];
    if (row == pcs.skip || row < 0 || row >= pcs.rows) return;

    InterlockedAdd(((float*)pcs.out)[(o * pcs.rows + row) * pcs.d + c], castValue<T, float32_t>(T.load(pcs.src, i)));
}

[shader("compute")]
[numthreads(WG_x, 1, 1)]
void index_add_main<T : ITorchVulkan>(
    uint3 gi : SV_DispatchThreadID,
    uniform IndexAddPushConstants pcs)
{
    indexAddKernel<T>(gi, pcs);
}
