module attention_dropout_mask;

import core.dtype;
import core.indexing;
import helpers.attention;

[[vk::constant_id(0)]] const uint WG = 64;

struct AttentionDropoutMaskPushConstants
{
    uint64_t mask;
    uint64_t seed;
    uint64_t offset;
    uint batch_heads;
    uint L;
    uint S;
    uint r0;
    uint rows;
    uint keep;
    float keep_scale;
}

// the fused kernels' dropout for rows [r0, r0 + rows), as [batch * heads][rows][S]
[shader("compute")]
[numthreads(WG, 1, 1)]
void attention_dropout_mask_main<T : ITorchVulkan>(uint3 gi : SV_DispatchThreadID, uniform AttentionDropoutMaskPushConstants pcs)
{
    uint draws = (pcs.S + 7) / 8;
    uint i = flat_thread(gi, WG);
    uint line = i / draws;
    if (line >= pcs.batch_heads * pcs.rows) return;
    uint row = pcs.r0 + line % pcs.rows;
    uint key = (i % draws) * 8;

    uint kept = keptKeys(pcs.seed, pcs.offset, (line / pcs.rows) * pcs.L + row, key, pcs.keep);
    for (uint e = 0; e < min(8, pcs.S - key); e++)
    {
        T.store(pcs.mask, line * pcs.S + key + e, isKept(kept, e) ? T.castFromF32(pcs.keep_scale) : T.ext_zero());
    }
}
