module binary;

__exported import core.dtype;
import core.indexing;
import helpers.elementwise;

[[vk::constant_id(0)]] public const uint OP = 0;
[[vk::constant_id(1)]] public const uint IS_CONTIG = 0;
[[vk::constant_id(2)]] public const uint NDIM = 0;
[[vk::constant_id(3)]] public const uint WG_x = 0;
[[vk::constant_id(4)]] public const uint A_SOURCE = 0;
[[vk::constant_id(5)]] public const uint B_SOURCE = 0;
[[vk::constant_id(6)]] public const uint IS_BOOL = 0; // bool bytes: read as 0/1 and written as 0/1
[[vk::constant_id(7)]] public const uint INT_DIV = 0; // integer division, where a zero divisor gives p0 (a >= 0) or p1 (a < 0)
[[vk::constant_id(8)]] public const uint INNER_VEC = 0; // VEC_SIZE elements per thread along the innermost dimension

public struct Metadata
{
    public uint64_t sizes;
    public uint64_t strides_a;
    public uint64_t strides_b;
    public uint64_t strides_out;
}

public struct BinaryPushConstants<T : ITorchVulkan>
{
    public uint64_t tensor_a;
    public uint64_t tensor_b;
    public uint64_t tensor_out;
    public uint64_t metadata;
    public uint64_t numel;
    public T.Accum.PushScalar scalar_a;
    public T.Accum.PushScalar scalar_b;
    public T.Accum.PushScalar p0;
    public T.Accum.PushScalar p1;
    public T.Accum.PushScalar p2;
}

public struct Params<A>
{
    public A p0;
    public A p1;
    public A p2;
}

// evaluated in T.Accum and rounded to T once, as torch's opmath
public interface IBinaryOp<T : ITorchVulkan>
{
    static T.Accum eval(T.Accum a, T.Accum b, Params<T.Accum> p);
}

bool isIntegerZero<A : ITorchVulkan>(A b)
{
    return INT_DIV != 0 && A.ext_eq(b, A.ext_zero());
}

A divisionByZero<A : ITorchVulkan>(A a, Params<A> p)
{
    return A.ext_ge(a, A.ext_zero()) ? p.p0 : p.p1;
}

public struct AddOp<T : ITorchVulkan> : IBinaryOp<T>
{
    public static T.Accum eval(T.Accum a, T.Accum b, Params<T.Accum> p) { return a + p.p0 * b; }
}

public struct MulOp<T : ITorchVulkan> : IBinaryOp<T>
{
    public static T.Accum eval(T.Accum a, T.Accum b, Params<T.Accum> p) { return a * b; }
}

public struct DivOp<T : ITorchVulkan> : IBinaryOp<T>
{
    public static T.Accum eval(T.Accum a, T.Accum b, Params<T.Accum> p) { return T.Accum.ext_div(a, b); }
}

public struct DivTruncOp<T : ITorchVulkan> : IBinaryOp<T>
{
    public static T.Accum eval(T.Accum a, T.Accum b, Params<T.Accum> p)
    {
        if (isIntegerZero(b)) return divisionByZero(a, p);
        T.Accum q = T.Accum.ext_div(a, b);
        // a tensor divisor's quotient is rounded to the dtype before truncating, as torch's CPU kernel
        if (B_SOURCE == TENSOR) q = T.fromAccum(q).toAccum();
        return T.Accum.ext_trunc(q);
    }
}

public struct DivFloorOp<T : ITorchVulkan> : IBinaryOp<T>
{
    public static T.Accum eval(T.Accum a, T.Accum b, Params<T.Accum> p)
    {
        if (isIntegerZero(b)) return divisionByZero(a, p);
        return T.Accum.ext_floor_divide(a, b);
    }
}

public struct MaximumOp<T : ITorchVulkan> : IBinaryOp<T>
{
    public static T.Accum eval(T.Accum a, T.Accum b, Params<T.Accum> p) { return T.Accum.ext_max(a, b); }
}

public struct MinimumOp<T : ITorchVulkan> : IBinaryOp<T>
{
    public static T.Accum eval(T.Accum a, T.Accum b, Params<T.Accum> p) { return T.Accum.ext_min(a, b); }
}

public struct FmaxOp<T : ITorchVulkan> : IBinaryOp<T>
{
    public static T.Accum eval(T.Accum a, T.Accum b, Params<T.Accum> p) { return T.Accum.ext_fmax(a, b); }
}

public struct FminOp<T : ITorchVulkan> : IBinaryOp<T>
{
    public static T.Accum eval(T.Accum a, T.Accum b, Params<T.Accum> p) { return T.Accum.ext_fmin(a, b); }
}

public struct PowOp<T : ITorchVulkan> : IBinaryOp<T>
{
    public static T.Accum eval(T.Accum a, T.Accum b, Params<T.Accum> p) { return T.Accum.ext_pow(a, b); }
}

public struct Atan2Op<T : ITorchVulkan> : IBinaryOp<T>
{
    public static T.Accum eval(T.Accum a, T.Accum b, Params<T.Accum> p) { return T.Accum.ext_atan2(a, b); }
}

public struct FmodOp<T : ITorchVulkan> : IBinaryOp<T>
{
    public static T.Accum eval(T.Accum a, T.Accum b, Params<T.Accum> p)
    {
        if (isIntegerZero(b)) return divisionByZero(a, p);
        return T.Accum.ext_fmod(a, b);
    }
}

public struct RemainderOp<T : ITorchVulkan> : IBinaryOp<T>
{
    public static T.Accum eval(T.Accum a, T.Accum b, Params<T.Accum> p)
    {
        if (isIntegerZero(b)) return divisionByZero(a, p);
        return T.Accum.ext_remainder(a, b);
    }
}

public struct HypotOp<T : ITorchVulkan> : IBinaryOp<T>
{
    public static T.Accum eval(T.Accum a, T.Accum b, Params<T.Accum> p) { return T.Accum.ext_hypot(a, b); }
}

public struct XlogyOp<T : ITorchVulkan> : IBinaryOp<T>
{
    public static T.Accum eval(T.Accum a, T.Accum b, Params<T.Accum> p) { return T.Accum.ext_xlogy(a, b); }
}

public struct LogaddexpOp<T : ITorchVulkan> : IBinaryOp<T>
{
    public static T.Accum eval(T.Accum a, T.Accum b, Params<T.Accum> p) { return T.Accum.ext_logaddexp(a, b); }
}

public struct Logaddexp2Op<T : ITorchVulkan> : IBinaryOp<T>
{
    public static T.Accum eval(T.Accum a, T.Accum b, Params<T.Accum> p) { return T.Accum.ext_logaddexp2(a, b); }
}

public struct ThresholdOp<T : ITorchVulkan> : IBinaryOp<T>
{
    public static T.Accum eval(T.Accum a, T.Accum b, Params<T.Accum> p) { return T.Accum.ext_le(a, p.p0) ? p.p1 : b; }
}

public struct GeluBackwardOp<T : ITorchVulkan> : IBinaryOp<T>
{
    public static T.Accum eval(T.Accum a, T.Accum b, Params<T.Accum> p) { return T.Accum.ext_gelu_backward(a, b); }
}

public struct GeluTanhBackwardOp<T : ITorchVulkan> : IBinaryOp<T>
{
    public static T.Accum eval(T.Accum a, T.Accum b, Params<T.Accum> p) { return T.Accum.ext_gelu_tanh_backward(a, b); }
}

public struct ClampOp<T : ITorchVulkan> : IBinaryOp<T>
{
    public static T.Accum eval(T.Accum a, T.Accum b, Params<T.Accum> p)
    {
        if (T.Accum.ext_isnan(a)) return a;
        return T.Accum.ext_min(T.Accum.ext_max(a, p.p0), p.p1);
    }
}

// a + p0 * b clamped to [p1, p2]; a NaN sum stays NaN, as in the CPU's vectorized loop (its scalar tail gives p1)
public struct AddClampOp<T : ITorchVulkan> : IBinaryOp<T>
{
    public static T.Accum eval(T.Accum a, T.Accum b, Params<T.Accum> p)
    {
        return T.Accum.ext_min(T.Accum.ext_max(a + p.p0 * b, p.p1), p.p2);
    }
}

// from whichever end is nearer, so weight 1 gives exactly b
public struct LerpOp<T : ITorchVulkan> : IBinaryOp<T>
{
    public static T.Accum eval(T.Accum a, T.Accum b, Params<T.Accum> p)
    {
        T.Accum diff = b - a;
        if (T.Accum.ext_lt(T.Accum.ext_abs(p.p0), T.Accum.castFromF32(0.5f))) return a + p.p0 * diff;
        return b - diff * (T.Accum.ext_one() - p.p0);
    }
}

// round(a * 10^d) / 10^d, or round(a / 10^-d) * 10^-d when p1 is set
public struct RoundDecimalsOp<T : ITorchVulkan> : IBinaryOp<T>
{
    public static T.Accum eval(T.Accum a, T.Accum b, Params<T.Accum> p)
    {
        if (T.Accum.ext_nonzero(p.p1)) return T.Accum.ext_round(T.Accum.ext_div(a, p.p0)) * p.p0;
        return T.Accum.ext_div(T.Accum.ext_round(a * p.p0), p.p0);
    }
}

// a is the output's gradient, and b the output for tanh and sigmoid, the input for the rest
public struct TanhBackwardOp<T : ITorchVulkan> : IBinaryOp<T>
{
    public static T.Accum eval(T.Accum a, T.Accum b, Params<T.Accum> p) { return a * (T.Accum.ext_one() - b * b); }
}

public struct SigmoidBackwardOp<T : ITorchVulkan> : IBinaryOp<T>
{
    public static T.Accum eval(T.Accum a, T.Accum b, Params<T.Accum> p) { return a * ((T.Accum.ext_one() - b) * b); }
}

public struct SiluBackwardOp<T : ITorchVulkan> : IBinaryOp<T>
{
    public static T.Accum eval(T.Accum a, T.Accum b, Params<T.Accum> p)
    {
        T.Accum one = T.Accum.ext_one();
        T.Accum s = T.Accum.ext_sigmoid(b);
        return a * (s * (one + b * (one - s)));
    }
}

// torch passes the input first here; p0 is the negative slope
public struct LeakyReluBackwardOp<T : ITorchVulkan> : IBinaryOp<T>
{
    public static T.Accum eval(T.Accum a, T.Accum b, Params<T.Accum> p) { return T.Accum.ext_gt(a, T.Accum.ext_zero()) ? b : b * p.p0; }
}

public struct HardtanhBackwardOp<T : ITorchVulkan> : IBinaryOp<T>
{
    public static T.Accum eval(T.Accum a, T.Accum b, Params<T.Accum> p)
    {
        return T.Accum.ext_le(b, p.p0) || T.Accum.ext_ge(b, p.p1) ? T.Accum.ext_zero() : a;
    }
}

public struct HardsigmoidBackwardOp<T : ITorchVulkan> : IBinaryOp<T>
{
    public static T.Accum eval(T.Accum a, T.Accum b, Params<T.Accum> p)
    {
        bool inside = T.Accum.ext_gt(b, T.Accum.castFromF32(-3.0f)) && T.Accum.ext_lt(b, T.Accum.castFromF32(3.0f));
        return inside ? T.Accum.ext_div(a, T.Accum.castFromF32(6.0f)) : T.Accum.ext_zero();
    }
}

// torch counts the boundaries as flat: 0 at -3 and 1 at 3
public struct HardswishBackwardOp<T : ITorchVulkan> : IBinaryOp<T>
{
    public static T.Accum eval(T.Accum a, T.Accum b, Params<T.Accum> p)
    {
        T.Accum three = T.Accum.castFromF32(3.0f);
        if (T.Accum.ext_le(b, T.Accum.castFromF32(-3.0f))) return T.Accum.ext_zero();
        if (!T.Accum.ext_lt(b, three)) return a;
        return a * (T.Accum.ext_div(b, three) + T.Accum.castFromF32(0.5f));
    }
}

// p0 is the negative slope
public struct LeakyReluOp<T : ITorchVulkan> : IBinaryOp<T>
{
    public static T.Accum eval(T.Accum a, T.Accum b, Params<T.Accum> p) { return T.Accum.ext_gt(a, T.Accum.ext_zero()) ? a : a * p.p0; }
}

V normalizeBool<V : ITorchVulkan>(V v)
{
    if (IS_BOOL == 0) return v;
    return V.ext_nonzero(v) ? V.ext_one() : V.ext_zero();
}

// OP is BinaryOp in binary.cpp
T evaluate<T : ITorchVulkan>(T.Accum a, T.Accum b, Params<T.Accum> p)
{
    a = normalizeBool(a);
    b = normalizeBool(b);
    T.Accum r = a;
    switch (OP)
    {
    case 0:  r = AddOp<T>.eval(a, b, p); break;
    case 1:  r = MulOp<T>.eval(a, b, p); break;
    case 2:  r = DivOp<T>.eval(a, b, p); break;
    case 3:  r = DivTruncOp<T>.eval(a, b, p); break;
    case 4:  r = DivFloorOp<T>.eval(a, b, p); break;
    case 5:  r = MaximumOp<T>.eval(a, b, p); break;
    case 6:  r = MinimumOp<T>.eval(a, b, p); break;
    case 7:  r = FmaxOp<T>.eval(a, b, p); break;
    case 8:  r = FminOp<T>.eval(a, b, p); break;
    case 9:  r = PowOp<T>.eval(a, b, p); break;
    case 10: r = Atan2Op<T>.eval(a, b, p); break;
    case 11: r = FmodOp<T>.eval(a, b, p); break;
    case 12: r = RemainderOp<T>.eval(a, b, p); break;
    case 13: r = HypotOp<T>.eval(a, b, p); break;
    case 14: r = XlogyOp<T>.eval(a, b, p); break;
    case 15: r = LogaddexpOp<T>.eval(a, b, p); break;
    case 16: r = Logaddexp2Op<T>.eval(a, b, p); break;
    case 17: r = ThresholdOp<T>.eval(a, b, p); break;
    case 18: r = GeluBackwardOp<T>.eval(a, b, p); break;
    case 19: r = GeluTanhBackwardOp<T>.eval(a, b, p); break;
    case 20: r = ClampOp<T>.eval(a, b, p); break;
    case 21: r = AddClampOp<T>.eval(a, b, p); break;
    case 22: r = LerpOp<T>.eval(a, b, p); break;
    case 23: r = RoundDecimalsOp<T>.eval(a, b, p); break;
    case 24: r = TanhBackwardOp<T>.eval(a, b, p); break;
    case 25: r = SigmoidBackwardOp<T>.eval(a, b, p); break;
    case 26: r = SiluBackwardOp<T>.eval(a, b, p); break;
    case 27: r = LeakyReluBackwardOp<T>.eval(a, b, p); break;
    case 28: r = HardtanhBackwardOp<T>.eval(a, b, p); break;
    case 29: r = HardsigmoidBackwardOp<T>.eval(a, b, p); break;
    case 30: r = HardswishBackwardOp<T>.eval(a, b, p); break;
    case 31: r = LeakyReluOp<T>.eval(a, b, p); break;
    default: break;
    }
    return T.fromAccum(normalizeBool(r));
}

[shader("compute")]
[numthreads(WG_x, 1, 1)]
void binary_main<T : ITorchVulkan, let VEC_SIZE : int>(
    uint3 gi : SV_DispatchThreadID,
    uniform BinaryPushConstants<T> pcs)
{
    uint idx = flat_thread(gi, WG_x);
    T.Accum scalar_a = T.Accum.fromPushScalar(pcs.scalar_a);
    T.Accum scalar_b = T.Accum.fromPushScalar(pcs.scalar_b);
    Params<T.Accum> p;
    p.p0 = T.Accum.fromPushScalar(pcs.p0);
    p.p1 = T.Accum.fromPushScalar(pcs.p1);
    p.p2 = T.Accum.fromPushScalar(pcs.p2);

    uint count = 1;
    uint64_t idx_out = 0;
    T.Accum a[VEC_SIZE];
    T.Accum b[VEC_SIZE];
    if (IS_CONTIG != 0)
    {
        idx_out = uint64_t(idx) * VEC_SIZE;
        if (idx_out >= pcs.numel) return;
        count = uint(min(uint64_t(VEC_SIZE), pcs.numel - idx_out));
        a = loadOperandVec<T, VEC_SIZE>(A_SOURCE, pcs.tensor_a, idx_out, count, scalar_a);
        b = loadOperandVec<T, VEC_SIZE>(B_SOURCE, pcs.tensor_b, idx_out, count, scalar_b);
    }
    else
    {
        uint first = INNER_VEC != 0 ? idx * VEC_SIZE : idx;
        if (first >= pcs.numel) return;

        Metadata md = *(Metadata*)pcs.metadata;
        uint* strides_a = (uint*)md.strides_a;
        uint* strides_b = (uint*)md.strides_b;
        uint* strides_out = (uint*)md.strides_out;

        uint idx_a = 0;
        uint idx_b = 0;
        var walker = IndexWalker(md.sizes, NDIM, first);
        for (uint i = 0; i < NDIM; i++)
        {
            uint coord = walker.next(i);
            idx_a += coord * strides_a[i];
            idx_b += coord * strides_b[i];
            idx_out += coord * strides_out[i];
        }

        if (INNER_VEC != 0) count = VEC_SIZE;
        [ForceUnroll] for (int k = 0; k < VEC_SIZE; k++)
        {
            if (k == 0 || INNER_VEC != 0)
            {
                a[k] = loadOperand<T>(A_SOURCE, pcs.tensor_a, idx_a + k * strides_a[0], scalar_a);
                b[k] = loadOperand<T>(B_SOURCE, pcs.tensor_b, idx_b + k * strides_b[0], scalar_b);
            }
        }
    }

    T res[VEC_SIZE];
    [ForceUnroll] for (int k = 0; k < VEC_SIZE; k++)
    {
        if (k == 0 || IS_CONTIG != 0 || INNER_VEC != 0) res[k] = evaluate<T>(a[k], b[k], p);
    }
    T.storeVec<VEC_SIZE>(pcs.tensor_out, idx_out, res, count);
}
