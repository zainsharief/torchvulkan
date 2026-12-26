module pivot_permutation;

__exported import core.dtype;
import core.indexing;

[[vk::constant_id(0)]] public const uint WG_x = 0;

public struct PivotPermutationPushConstants
{
    public uint64_t pivots;
    public uint64_t out;
    public uint64_t count;
    public uint k;
    public uint m;
}

// the row that LAPACK's sequential swaps bring to each position, traced back from the last swap
void pivotPermutationKernel(uint3 gi, PivotPermutationPushConstants pcs)
{
    uint64_t idx = uint64_t(flat_thread(gi, WG_x));
    if (idx >= pcs.count) return;
    uint64_t batch = idx / uint64_t(pcs.m);
    int row = int(idx % uint64_t(pcs.m));
    int* pivots = (int*)pcs.pivots + batch * uint64_t(pcs.k);

    for (int step = 0; step < int(pcs.k); step++)
    {
        int i = int(pcs.k) - 1 - step;
        int p = pivots[i] - 1;
        if (row == i) row = p;
        else if (row == p) row = i;
    }
    ((int64_t*)pcs.out)[idx] = int64_t(row);
}

[shader("compute")]
[numthreads(WG_x, 1, 1)]
void pivot_permutation_main<T : ITorchVulkan>(
    uint3 gi : SV_DispatchThreadID,
    uniform PivotPermutationPushConstants pcs)
{
    pivotPermutationKernel(gi, pcs);
}
