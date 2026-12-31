module embedding_backward;

__exported import core.dtype;
import core.indexing;

[[vk::constant_id(0)]] public const uint WG_x = 0;

public struct EmbeddingBackwardPushConstants
{
    public uint64_t grad;
    public uint64_t sorted_indices;
    public uint64_t permutation;
    public uint64_t grad_weight;
    public int64_t padding_idx;
    public int64_t rows;
    public uint n;
    public uint d;
    public uint scale_by_frequency;
}

public void embeddingBackwardKernel<T : ITorchVulkan>(uint3 gi, EmbeddingBackwardPushConstants pcs)
{
    uint idx = flat_thread(gi, WG_x);
    uint first = idx / pcs.d;
    uint col = idx % pcs.d;
    if (first >= pcs.n) return;

    int64_t* sorted_indices = (int64_t*)pcs.sorted_indices;
    int64_t* permutation = (int64_t*)pcs.permutation;

    // the first occurrence of a row sums them all, into a weight zeroed beforehand
    int64_t row = sorted_indices[first];
    if (first > 0 && sorted_indices[max(first, 1u) - 1] == row) return;
    if (row == pcs.padding_idx || row < 0 || row >= pcs.rows) return;

    T.Accum acc = T.ext_zero().toAccum();
    uint i = first;
    for (; i < pcs.n && sorted_indices[min(i, pcs.n - 1)] == row; i++)
    {
        uint64_t source = uint64_t(permutation[i]) * pcs.d + col;
        acc = T.Accum.ext_add(acc, T.load(pcs.grad, source).toAccum());
    }

    if (pcs.scale_by_frequency == 1) acc = T.Accum.ext_div(acc, T.Accum.castFromI64(int64_t(i - first)));
    T.store(pcs.grad_weight, uint64_t(row) * pcs.d + col, T.fromAccum(acc));
}

[shader("compute")]
[numthreads(WG_x, 1, 1)]
void embedding_backward_main<T : ITorchVulkan>(
    uint3 gi : SV_DispatchThreadID,
    uniform EmbeddingBackwardPushConstants pcs)
{
    embeddingBackwardKernel<T>(gi, pcs);
}
