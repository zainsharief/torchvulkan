module reduce;

__exported import core.dtype;
import core.indexing;

[[vk::constant_id(0)]] public const uint OP_TYPE = 0;
[[vk::constant_id(1)]] public const uint NDIM = 0;
[[vk::constant_id(2)]] public const uint WG_x = 0;
[[vk::constant_id(3)]] public const uint ACCUM = 0; // reduce and write in T.Accum
[[vk::constant_id(4)]] public const uint ROW_THREADS = 32; // a power of two up to ROW_WORKGROUP
[[vk::constant_id(5)]] public const uint ROW_ALIGNED = 0; // every row starts on a VEC-element boundary

public struct Metadata
{
    public uint64_t sizes;
    public uint64_t strides_in;
}

public struct ReducePushConstants
{
    public uint64_t tensor_in;
    public uint64_t tensor_out;
    public uint64_t metadata;
    public uint64_t numel_out;
    public uint reduce_stride;
    public uint reduce_size;
    public uint split;
    public uint chunk;
}

public interface IReduceOp<T>
{
    static T combine(T a, T b);
}

public struct SumReduceOp<T : ITorchVulkan> : IReduceOp<T> { public static T combine(T a, T b) { return T.ext_add(a, b); } }
public struct AmaxReduceOp<T : ITorchVulkan> : IReduceOp<T> { public static T combine(T a, T b) { return T.ext_max(a, b); } }
public struct AminReduceOp<T : ITorchVulkan> : IReduceOp<T> { public static T combine(T a, T b) { return T.ext_min(a, b); } }
public struct ProdReduceOp<T : ITorchVulkan> : IReduceOp<T> { public static T combine(T a, T b) { return T.ext_mul(a, b); } }

public void baseReduceKernel<T : ITorchVulkan, A : ITorchVulkan, Op : IReduceOp<A>>(
    uint3 gi,
    uint64_t address_in,
    uint64_t address_out,
    uint64_t address_metadata,
    uint64_t numel_out,
    uint reduce_stride,
    uint reduce_size,
    uint split,
    uint chunk)
{
    uint idx = flat_thread(gi, WG_x);
    if (uint64_t(idx) >= numel_out * split) return;

    // partials are [numel_out][split], a strided reduction's [split][numel_out] so neighbouring threads' loads coalesce
    bool contiguous = reduce_stride == 1;
    uint out_idx = contiguous ? idx / split : idx % uint(numel_out);
    uint r_begin = (contiguous ? idx % split : idx / uint(numel_out)) * chunk;
    uint r_end = min(reduce_size, r_begin + chunk);

    Metadata md = *(Metadata*)address_metadata;
    uint* strides_in = (uint*)md.strides_in;

    uint idx_in = 0;

    var walker = IndexWalker(md.sizes, NDIM, out_idx);
    for (uint i = 0; i < NDIM; i++) idx_in += walker.next(i) * strides_in[i];

    A acc = castValue<T, A>(T.load(address_in, idx_in + r_begin * reduce_stride));
    for (uint r = r_begin + 1; r < r_end; r++) acc = Op.combine(acc, castValue<T, A>(T.load(address_in, idx_in + r * reduce_stride)));

    A.store(address_out, idx, acc);
}

public void dispatchReduce<T : ITorchVulkan>(uint3 gi, ReducePushConstants pcs)
{
    if (ACCUM != 0)
    {
        baseReduceKernel<T, T.Accum, SumReduceOp<T.Accum>>(gi, pcs.tensor_in, pcs.tensor_out, pcs.metadata, pcs.numel_out, pcs.reduce_stride, pcs.reduce_size, pcs.split, pcs.chunk);
        return;
    }
    switch (OP_TYPE)
    {
    case 0: baseReduceKernel<T, T, SumReduceOp<T>>(gi, pcs.tensor_in, pcs.tensor_out, pcs.metadata, pcs.numel_out, pcs.reduce_stride, pcs.reduce_size, pcs.split, pcs.chunk); break;
    case 1: baseReduceKernel<T, T, AmaxReduceOp<T>>(gi, pcs.tensor_in, pcs.tensor_out, pcs.metadata, pcs.numel_out, pcs.reduce_stride, pcs.reduce_size, pcs.split, pcs.chunk); break;
    case 2: baseReduceKernel<T, T, AminReduceOp<T>>(gi, pcs.tensor_in, pcs.tensor_out, pcs.metadata, pcs.numel_out, pcs.reduce_stride, pcs.reduce_size, pcs.split, pcs.chunk); break;
    case 3: baseReduceKernel<T, T, ProdReduceOp<T>>(gi, pcs.tensor_in, pcs.tensor_out, pcs.metadata, pcs.numel_out, pcs.reduce_stride, pcs.reduce_size, pcs.split, pcs.chunk); break;
    default: break;
    }
}

[shader("compute")]
[numthreads(WG_x, 1, 1)]
void reduce_main<T : ITorchVulkan>(
    uint3 gi : SV_DispatchThreadID,
    uniform ReducePushConstants pcs)
{
    dispatchReduce<T>(gi, pcs);
}

// must match ROW_WORKGROUP in reduce.cpp
static const uint ROW_WORKGROUP = 256;

struct RowShared<A>
{
    static groupshared A value[ROW_WORKGROUP];
    static groupshared uint valid[ROW_WORKGROUP];
}

public void rowReduceKernel<T : ITorchVulkan, A : ITorchVulkan, Op : IReduceOp<A>, let VEC : int>(uint group, uint t, ReducePushConstants pcs)
{
    uint lane = t % ROW_THREADS;
    uint row = group * (ROW_WORKGROUP / ROW_THREADS) + t / ROW_THREADS;
    bool active = uint64_t(row) < pcs.numel_out * pcs.split;

    A acc = A.ext_zero();
    bool any = false;
    if (active)
    {
        uint out_idx = row / pcs.split;
        uint r_begin = (row % pcs.split) * pcs.chunk;
        uint r_end = min(pcs.reduce_size, r_begin + pcs.chunk);

        Metadata md = *(Metadata*)pcs.metadata;
        uint* strides_in = (uint*)md.strides_in;
        uint idx_in = 0;
        var walker = IndexWalker(md.sizes, NDIM, out_idx);
        for (uint i = 0; i < NDIM; i++) idx_in += walker.next(i) * strides_in[i];

        uint r = r_begin;
        if (ROW_ALIGNED == 1)
        {
            uint r_vec_end = r_begin + ((r_end - r_begin) / VEC) * VEC;
            for (uint v = r_begin + lane * VEC; v < r_vec_end; v += ROW_THREADS * VEC)
            {
                // not through a T*: AMD misreads a 16-bit T* cast to a wider one
                uint4 w;
                if (VEC * sizeof(T) == 16) w = ((uint4*)pcs.tensor_in)[(idx_in + v) / VEC];
                else w = uint4(((uint2*)pcs.tensor_in)[(idx_in + v) / VEC], 0, 0);
                [ForceUnroll] for (uint e = 0; e < VEC; ++e)
                {
                    A value = castValue<T, A>(pieceElement<T>(w, e));
                    acc = any ? Op.combine(acc, value) : value;
                    any = true;
                }
            }
            r = r_vec_end;
        }
        for (uint i = r + lane; i < r_end; i += ROW_THREADS)
        {
            A value = castValue<T, A>(T.load(pcs.tensor_in, idx_in + i));
            acc = any ? Op.combine(acc, value) : value;
            any = true;
        }
    }

    RowShared<A>.value[t] = acc;
    RowShared<A>.valid[t] = any ? 1 : 0;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = ROW_THREADS / 2; s > 0; s /= 2)
    {
        if (lane < s && RowShared<A>.valid[t + s] != 0)
        {
            A other = RowShared<A>.value[t + s];
            RowShared<A>.value[t] = RowShared<A>.valid[t] != 0 ? Op.combine(RowShared<A>.value[t], other) : other;
            RowShared<A>.valid[t] = 1;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (active && lane == 0) A.store(pcs.tensor_out, row, RowShared<A>.value[t]);
}

[shader("compute")]
[numthreads(ROW_WORKGROUP, 1, 1)]
void reduce_rows_main<T : ITorchVulkan, let VEC : int>(
    uint3 group_id : SV_GroupID,
    uint3 thread_id : SV_GroupThreadID,
    uniform ReducePushConstants pcs)
{
    uint group = flat_group(group_id);
    if (ACCUM != 0)
    {
        rowReduceKernel<T, T.Accum, SumReduceOp<T.Accum>, VEC>(group, thread_id.x, pcs);
        return;
    }
    switch (OP_TYPE)
    {
    case 0: rowReduceKernel<T, T, SumReduceOp<T>, VEC>(group, thread_id.x, pcs); break;
    case 1: rowReduceKernel<T, T, AmaxReduceOp<T>, VEC>(group, thread_id.x, pcs); break;
    case 2: rowReduceKernel<T, T, AminReduceOp<T>, VEC>(group, thread_id.x, pcs); break;
    case 3: rowReduceKernel<T, T, ProdReduceOp<T>, VEC>(group, thread_id.x, pcs); break;
    default: break;
    }
}
