module foreach;

__exported import core.dtype;
import core.indexing;

[[vk::constant_id(0)]] public const uint WG_x = 0;
[[vk::constant_id(1)]] public const uint OP = 0;
[[vk::constant_id(2)]] public const uint INPUTS = 1;
[[vk::constant_id(3)]] public const uint INPLACE = 0;
[[vk::constant_id(4)]] public const uint SCALARS = 0; // ForeachScalar in foreach.cpp

// must match FOREACH_ELEMS in foreach.cpp
static const uint ELEMS = 4;

public struct ForeachPushConstants<T : ITorchVulkan>
{
    public uint64_t metadata;
    public uint64_t scalar_tensor;
    public uint64_t found_inf;
    public T.Accum.PushScalar scalar;
    public uint count;
}

// OP is ForeachOp in foreach.cpp; +inf arrives in `inf` as drivers may fold away a test against a constant one
T.Accum evaluate<T : ITorchVulkan>(T.Accum a, T.Accum b, T.Accum c, T.Accum s, T.Accum inf, inout bool nonfinite)
{
    switch (OP)
    {
    case 0: return INPUTS > 1 ? a + s * b : a + s;
    case 1: return INPUTS > 1 ? a * b : a * s;
    case 2: return T.Accum.ext_div(a, INPUTS > 1 ? b : s);
    case 3: return T.Accum.ext_sqrt(a);
    case 4:
        // from whichever end is nearer, so weight 1 gives exactly b
        if (T.Accum.ext_lt(T.Accum.ext_abs(s), T.Accum.castFromF32(0.5f))) return a + s * (b - a);
        return b - (b - a) * (T.Accum.ext_one() - s);
    case 5: return a + (s * b) * c;
    case 6: return a + s * T.Accum.ext_div(b, c);
    case 7:
        if (T.Accum.ext_isnan(a) || T.Accum.ext_eq(T.Accum.ext_abs(a), inf)) nonfinite = true;
        return T.Accum.ext_eq(s, T.Accum.ext_one()) ? a : a * s;
    default: return a;
    }
}

[shader("compute")]
[numthreads(WG_x, 1, 1)]
void foreach_main<T : ITorchVulkan>(
    uint3 group_id : SV_GroupID,
    uint3 local_id : SV_GroupThreadID,
    uniform ForeachPushConstants<T> pcs)
{
    // the address of each list, the per-tensor scalars, the first workgroup of each tensor and its numel
    uint64_t* sections = (uint64_t*)pcs.metadata;
    const uint lists = INPUTS + (INPLACE != 0 ? 0 : 1);
    uint* starts = (uint*)sections[lists + 1];
    uint* numels = (uint*)sections[lists + 2];

    uint group = flat_group(group_id);
    if (group >= starts[pcs.count]) return;

    uint lo = 0;
    uint hi = pcs.count - 1;
    while (lo < hi)
    {
        uint mid = (lo + hi + 1) / 2;
        if (starts[mid] <= group) lo = mid;
        else hi = mid - 1;
    }
    uint t = lo;

    // not selects, which would load through an absent list's address
    uint numel = numels[t];
    uint64_t a_address = ((uint64_t*)sections[0])[t];
    uint64_t b_address = a_address;
    uint64_t c_address = a_address;
    uint64_t out_address = a_address;
    if (INPUTS > 1) b_address = ((uint64_t*)sections[1])[t];
    if (INPUTS > 2) c_address = ((uint64_t*)sections[2])[t];
    if (INPLACE == 0) out_address = ((uint64_t*)sections[INPUTS])[t];

    T.Accum scalar = T.Accum.fromPushScalar(pcs.scalar);
    T.Accum s;
    if (SCALARS == 1) s = T.Accum.load(sections[lists], t);
    else if (SCALARS == 2) s = T.Accum.load(pcs.scalar_tensor, 0);
    else s = scalar;

    uint base = (group - starts[t]) * WG_x * ELEMS + local_id.x;
    bool nonfinite = false;
    for (uint k = 0; k < ELEMS; k++)
    {
        uint i = base + k * WG_x;
        // lavapipe runs guarded loads
        uint j = min(i, numel - 1);
        T.Accum a = T.load(a_address, j).toAccum();
        T.Accum b = a;
        T.Accum c = a;
        if (INPUTS > 1) b = T.load(b_address, j).toAccum();
        if (INPUTS > 2) c = T.load(c_address, j).toAccum();

        T r = T.fromAccum(evaluate<T>(a, b, c, s, scalar, nonfinite));
        if (i < numel) T.store(out_address, i, r);
    }
    if (OP == 7 && nonfinite) float.store(pcs.found_inf, 0, 1.0f);
}
