module reduce_subgroup;

__exported import core.dtype;
import core.indexing;

[[vk::constant_id(0)]] public const uint OP_TYPE = 0;
[[vk::constant_id(1)]] public const uint NDIM = 0;
[[vk::constant_id(2)]] public const uint WG_x = 0;

public struct Metadata
{
    public uint64_t sizes;
    public uint64_t strides_in;
}

public struct SubgroupReducePushConstants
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

public interface IWaveReduceOp<T>
{
    static T identity();
    static T combine(T a, T b);
    static T wave_reduce(T a);
}

public struct SumWaveOp<T : __BuiltinFloatingPointType> : IWaveReduceOp<T>
{
    public static T identity() { return T.ext_zero(); }
    public static T combine(T a, T b) { return T.ext_add(a, b); }
    public static T wave_reduce(T a) { return WaveActiveSum(a); }
}

// not WaveActiveAnyTrue(isnan(a)): AMD's GCN compiler aborts on a ballot of an unordered compare
bool wave_any_nan<T : __BuiltinFloatingPointType>(T a) { return WaveActiveMax(isnan(a) ? 1u : 0u) != 0u; }

public struct AmaxWaveOp<T : __BuiltinFloatingPointType> : IWaveReduceOp<T>
{
    public static T identity() { return T.ext_lowest(); }
    public static T combine(T a, T b) { return T.ext_max(a, b); }
    public static T wave_reduce(T a) { return wave_any_nan(a) ? WaveActiveSum(a) : WaveActiveMax(a); }
}

public struct AminWaveOp<T : __BuiltinFloatingPointType> : IWaveReduceOp<T>
{
    public static T identity() { return T.ext_highest(); }
    public static T combine(T a, T b) { return T.ext_min(a, b); }
    public static T wave_reduce(T a) { return wave_any_nan(a) ? WaveActiveSum(a) : WaveActiveMin(a); }
}

public void baseSubgroupReduceKernel<T : __BuiltinFloatingPointType, Op : IWaveReduceOp<T>>(
    uint group,
    uint lane,
    uint64_t address_in,
    uint64_t address_out,
    uint64_t address_metadata,
    uint64_t numel_out,
    uint reduce_stride,
    uint reduce_size,
    uint split,
    uint chunk)
{
    if (uint64_t(group) >= numel_out * split) return;

    uint out_idx = group / split;
    uint r_begin = (group % split) * chunk;
    uint r_end = min(reduce_size, r_begin + chunk);

    T* tensor_in = (T*)address_in;
    T* tensor_out = (T*)address_out;

    Metadata md = *(Metadata*)address_metadata;
    uint* strides_in = (uint*)md.strides_in;

    uint idx_in = 0;

    var walker = IndexWalker(md.sizes, NDIM, out_idx);
    for (uint i = 0; i < NDIM; i++) idx_in += walker.next(i) * strides_in[i];

    T acc = Op.identity();
    for (uint r = r_begin + lane; r < r_end; r += WG_x) acc = Op.combine(acc, tensor_in[idx_in + r * reduce_stride]);
    acc = Op.wave_reduce(acc);

    if (lane == 0) tensor_out[group] = acc;
}

public void dispatchSubgroupReduce<T : __BuiltinFloatingPointType>(
    uint group, uint lane, SubgroupReducePushConstants pcs)
{
    switch (OP_TYPE)
    {
    case 0: baseSubgroupReduceKernel<T, SumWaveOp<T>>(group, lane, pcs.tensor_in, pcs.tensor_out, pcs.metadata, pcs.numel_out, pcs.reduce_stride, pcs.reduce_size, pcs.split, pcs.chunk); break;
    case 1: baseSubgroupReduceKernel<T, AmaxWaveOp<T>>(group, lane, pcs.tensor_in, pcs.tensor_out, pcs.metadata, pcs.numel_out, pcs.reduce_stride, pcs.reduce_size, pcs.split, pcs.chunk); break;
    case 2: baseSubgroupReduceKernel<T, AminWaveOp<T>>(group, lane, pcs.tensor_in, pcs.tensor_out, pcs.metadata, pcs.numel_out, pcs.reduce_stride, pcs.reduce_size, pcs.split, pcs.chunk); break;
    default: break;
    }
}

[shader("compute")]
[numthreads(WG_x, 1, 1)]
void reduce_subgroup_main<T : __BuiltinFloatingPointType>(
    uint3 group_id : SV_GroupID,
    uint3 group_thread_id : SV_GroupThreadID,
    uniform SubgroupReducePushConstants pcs)
{
    dispatchSubgroupReduce<T>(flat_group(group_id), group_thread_id.x, pcs);
}

// BF16 extrema select input values; use F32 wave arithmetic for comparisons.
// Load/store through ITorchVulkan to support both native and emulated BF16,
// without requiring 16-bit subgroup arithmetic or a full F32 tensor copy.
[shader("compute")]
[numthreads(WG_x, 1, 1)]
void extrema_subgroup_main<T : ITorchVulkan>(
    uint3 group_id : SV_GroupID,
    uint3 group_thread_id : SV_GroupThreadID,
    uniform SubgroupReducePushConstants pcs)
{
    uint group = flat_group(group_id);
    uint lane = group_thread_id.x;
    if (uint64_t(group) >= pcs.numel_out * pcs.split) return;

    uint out_idx = group / pcs.split;
    uint r_begin = (group % pcs.split) * pcs.chunk;
    uint r_end = min(pcs.reduce_size, r_begin + pcs.chunk);

    Metadata md = *(Metadata*)pcs.metadata;
    uint* strides_in = (uint*)md.strides_in;
    uint idx_in = 0;
    var walker = IndexWalker(md.sizes, NDIM, out_idx);
    for (uint i = 0; i < NDIM; i++) idx_in += walker.next(i) * strides_in[i];

    float acc = OP_TYPE == 1 ? float.ext_lowest() : float.ext_highest();
    for (uint r = r_begin + lane; r < r_end; r += WG_x)
    {
        float value = castValue<T, float>(T.load(pcs.tensor_in, idx_in + r * pcs.reduce_stride));
        acc = OP_TYPE == 1 ? float.ext_max(acc, value) : float.ext_min(acc, value);
    }
    acc = OP_TYPE == 1 ? AmaxWaveOp<float>.wave_reduce(acc) : AminWaveOp<float>.wave_reduce(acc);
    if (lane == 0) T.store(pcs.tensor_out, group, castValue<float, T>(acc));
}
