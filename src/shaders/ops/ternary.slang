module ternary;

__exported import core.dtype;
import core.indexing;
import helpers.elementwise;

[[vk::constant_id(0)]] public const uint OP = 0;
[[vk::constant_id(1)]] public const uint IS_CONTIG = 0;
[[vk::constant_id(2)]] public const uint NDIM = 0;
[[vk::constant_id(3)]] public const uint WG_x = 0;
[[vk::constant_id(4)]] public const uint A_SOURCE = 0;
[[vk::constant_id(5)]] public const uint B_SOURCE = 0;
[[vk::constant_id(6)]] public const uint C_SOURCE = 0;

public struct Metadata
{
    public uint64_t sizes;
    public uint64_t strides_a;
    public uint64_t strides_b;
    public uint64_t strides_c;
    public uint64_t strides_out;
}

public struct TernaryPushConstants<T : ITorchVulkan>
{
    public uint64_t tensor_a;
    public uint64_t tensor_b;
    public uint64_t tensor_c;
    public uint64_t tensor_out;
    public uint64_t metadata;
    public uint64_t numel;
    public T.Accum.PushScalar scalar_a;
    public T.Accum.PushScalar scalar_b;
    public T.Accum.PushScalar scalar_c;
    public T.Accum.PushScalar value;
}

// evaluated in T.Accum and rounded to T once, as torch's opmath
public interface ITernaryOp<T : ITorchVulkan>
{
    static T.Accum eval(T.Accum a, T.Accum b, T.Accum c, T.Accum value);
}

public struct AddcmulOp<T : ITorchVulkan> : ITernaryOp<T>
{
    public static T.Accum eval(T.Accum a, T.Accum b, T.Accum c, T.Accum value) { return a + (value * b) * c; }
}

public struct AddcdivOp<T : ITorchVulkan> : ITernaryOp<T>
{
    public static T.Accum eval(T.Accum a, T.Accum b, T.Accum c, T.Accum value) { return a + value * T.Accum.ext_div(b, c); }
}

// weight c, from whichever end is nearer, so weight 1 gives exactly b
public struct LerpOp<T : ITorchVulkan> : ITernaryOp<T>
{
    public static T.Accum eval(T.Accum a, T.Accum b, T.Accum c, T.Accum value)
    {
        T.Accum diff = b - a;
        if (T.Accum.ext_lt(T.Accum.ext_abs(c), T.Accum.castFromF32(0.5f))) return a + c * diff;
        return b - diff * (T.Accum.ext_one() - c);
    }
}

// a NaN in any operand gives NaN
public struct ClampOp<T : ITorchVulkan> : ITernaryOp<T>
{
    public static T.Accum eval(T.Accum a, T.Accum b, T.Accum c, T.Accum value)
    {
        if (T.Accum.ext_isnan(a)) return a;
        if (T.Accum.ext_isnan(b)) return b;
        if (T.Accum.ext_isnan(c)) return c;
        return T.Accum.ext_min(T.Accum.ext_max(a, b), c);
    }
}

public void ternaryKernel<T : ITorchVulkan, Op : ITernaryOp<T>>(uint3 gi, TernaryPushConstants<T> pcs)
{
    uint idx = flat_thread(gi, WG_x);
    if (idx >= pcs.numel) return;

    uint idx_a = idx;
    uint idx_b = idx;
    uint idx_c = idx;
    uint idx_out = idx;
    if (IS_CONTIG == 0)
    {
        Metadata md = *(Metadata*)pcs.metadata;
        uint* strides_a = (uint*)md.strides_a;
        uint* strides_b = (uint*)md.strides_b;
        uint* strides_c = (uint*)md.strides_c;
        uint* strides_out = (uint*)md.strides_out;
        idx_a = 0;
        idx_b = 0;
        idx_c = 0;
        idx_out = 0;
        var walker = IndexWalker(md.sizes, NDIM, idx);
        for (uint i = 0; i < NDIM; i++)
        {
            uint coord = walker.next(i);
            idx_a += coord * strides_a[i];
            idx_b += coord * strides_b[i];
            idx_c += coord * strides_c[i];
            idx_out += coord * strides_out[i];
        }
    }

    T.Accum a = loadOperand<T>(A_SOURCE, pcs.tensor_a, idx_a, T.Accum.fromPushScalar(pcs.scalar_a));
    T.Accum b = loadOperand<T>(B_SOURCE, pcs.tensor_b, idx_b, T.Accum.fromPushScalar(pcs.scalar_b));
    T.Accum c = loadOperand<T>(C_SOURCE, pcs.tensor_c, idx_c, T.Accum.fromPushScalar(pcs.scalar_c));
    T.store(pcs.tensor_out, idx_out, T.fromAccum(Op.eval(a, b, c, T.Accum.fromPushScalar(pcs.value))));
}

// OP is TernaryOp in binary.cpp
[shader("compute")]
[numthreads(WG_x, 1, 1)]
void ternary_main<T : ITorchVulkan>(
    uint3 group : SV_GroupID,
    uint3 thread : SV_GroupThreadID,
    uniform TernaryPushConstants<T> pcs)
{
    uint3 gi = dispatch_thread(group, thread, WG_x);
    switch (OP)
    {
    case 0: ternaryKernel<T, AddcmulOp<T>>(gi, pcs); break;
    case 1: ternaryKernel<T, AddcdivOp<T>>(gi, pcs); break;
    case 2: ternaryKernel<T, LerpOp<T>>(gi, pcs); break;
    case 3: ternaryKernel<T, ClampOp<T>>(gi, pcs); break;
    default: break;
    }
}
