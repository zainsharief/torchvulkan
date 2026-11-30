module mul_mixed;

__exported import core.dtype;
import core.indexing;

[[vk::constant_id(0)]] public const uint NDIM = 0;
[[vk::constant_id(1)]] public const uint WG_x = 0;
[[vk::constant_id(2)]] public const uint IS_CONTIG = 0;

struct Metadata
{
    uint64_t sizes;
    uint64_t strides_a;
    uint64_t strides_b;
    uint64_t strides_out;
}

struct PushConstants
{
    uint64_t a;
    uint64_t b;
    uint64_t out;
    uint64_t metadata;
    uint64_t numel;
}

void multiply<A : ITorchVulkan, D : ITorchVulkan, let VEC : int>(uint3 gi, PushConstants pcs)
{
    uint thread = flat_thread(gi, WG_x);
    if (IS_CONTIG != 0)
    {
        uint first = thread * VEC;
        if (first >= pcs.numel) return;
        uint count = uint(min(uint64_t(VEC), pcs.numel - first));
        D result[VEC];
        [ForceUnroll] for (uint k = 0; k < VEC; k++)
        {
            result[k] = D.ext_zero();
            if (k < count)
            {
                float av = castValue<A, float>(A.load(pcs.a, first + k));
                float bv = float.load(pcs.b, first + k);
                result[k] = castValue<float, D>(av * bv);
            }
        }
        D.storeVec<VEC>(pcs.out, first, result, count);
        return;
    }
    if (thread >= pcs.numel) return;
    Metadata md = *(Metadata*)pcs.metadata;
    uint* sa = (uint*)md.strides_a;
    uint* sb = (uint*)md.strides_b;
    uint* so = (uint*)md.strides_out;
    uint ia = 0, ib = 0, io = 0;
    var walker = IndexWalker(md.sizes, NDIM, thread);
    for (uint i = 0; i < NDIM; i++)
    {
        uint coord = walker.next(i);
        ia += coord * sa[i]; ib += coord * sb[i]; io += coord * so[i];
    }
    float av = castValue<A, float>(A.load(pcs.a, ia));
    float bv = float.load(pcs.b, ib);
    D.store(pcs.out, io, castValue<float, D>(av * bv));
}

[shader("compute")]
[numthreads(WG_x, 1, 1)]
void mul_promote_main<T : ITorchVulkan, let VEC : int>(uint3 gi : SV_DispatchThreadID, uniform PushConstants pcs)
{
    multiply<T, float, VEC>(gi, pcs);
}

[shader("compute")]
[numthreads(WG_x, 1, 1)]
void mul_store_main<T : ITorchVulkan, let VEC : int>(uint3 gi : SV_DispatchThreadID, uniform PushConstants pcs)
{
    multiply<float, T, VEC>(gi, pcs);
}
