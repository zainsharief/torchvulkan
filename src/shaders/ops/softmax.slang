module softmax;

__exported import core.dtype;
import core.indexing;

// softmax or log_softmax over contiguous rows, ROW_THREADS threads per row (the workgroup, or one subgroup when a
// workgroup takes ROWS short rows): one pass for the max and the sum of exponentials, one to write the result, in float32. NaN and inf are checked by their bits, as Vulkan doesn't promise to keep them.
// softmax_backward_main: their gradients, from the output y and its gradient g, rows split the same way: one pass for
// s = sum(g y) (softmax) or sum(g) (log_softmax), one to write y (g - s) or g - exp(y) s.

[[vk::constant_id(0)]] const uint WG_x = 256;
[[vk::constant_id(1)]] const uint LOG = 0;
// half or bfloat16 in, float32 out (half_to_float)
[[vk::constant_id(2)]] const uint OUT_ACCUM = 0;
[[vk::constant_id(3)]] const uint SUBGROUP_REDUCE = 0;
// the length is a multiple of V and both tensors are aligned to V elements
[[vk::constant_id(4)]] const uint VEC_ALIGNED = 0;
// the row fits in MAX_STEPS steps and is kept in registers
[[vk::constant_id(5)]] const uint CACHED = 0;
// rows per workgroup: with SUBGROUP_REDUCE each taken by one subgroup, else by ROW_THREADS threads reducing through their
// own part of shared memory
[[vk::constant_id(6)]] const uint ROWS = 1;
// an emulated dtype packs its elements into words, so they're reached only through T.load and T.storeVec, V in a row
// per thread (the host never sets VEC_ALIGNED with it)
[[vk::constant_id(7)]] const uint EMULATED = 0;
static const uint ROW_THREADS = WG_x / ROWS;

struct SoftmaxPushConstants
{
    uint64_t input;
    uint64_t output;
    uint rows;
    uint length;
}

struct SoftmaxBackwardPushConstants
{
    uint64_t grad;
    uint64_t output; // the forward's output y
    uint64_t result;
    uint rows;
    uint length;
}

static const uint SOFTMAX_SMEM = 256;
// compile-time bound, so the step arrays stay in registers
static const uint MAX_STEPS = 8;
static const uint NEG_INF = 0xff800000u;
static const uint POS_INF = 0x7f800000u;
static const uint QNAN = 0x7fc00000u;
static const float LOWEST = -3.402823466e38f;

groupshared float smem_max[SOFTMAX_SMEM];
groupshared float smem_sum[SOFTMAX_SMEM];
groupshared uint smem_special[SOFTMAX_SMEM];

bool isFinite(float x) { return (asuint(x) & 0x7fffffffu) < POS_INF; }

// element u of a thread's step within its row: V in a row when aligned or emulated, else V loads ROW_THREADS apart
// (each coalesced across the row)
uint stepIndex<let V : int>(uint step, uint lane, int u)
{
    return VEC_ALIGNED == 1 || EMULATED == 1 ? (step * ROW_THREADS + lane) * V + u : (step * V + u) * ROW_THREADS + lane;
}

// word pointers come from the address: AMD's Windows compiler misreads 16-bit pointers cast to wider ones
uint4 loadWords<T : ITorchVulkan, let V : int>(uint64_t address, uint idx)
{
    if (V * sizeof(T) == 16) return ((uint4*)address)[idx / V];
    if (V * sizeof(T) == 8) return uint4(((uint2*)address)[idx / V], 0, 0);
    return uint4(((uint*)address)[idx / V], 0, 0, 0);
}

T[V] fromWords<T : ITorchVulkan, let V : int>(uint4 w)
{
    if (V * sizeof(T) == 16) return bit_cast<T[V]>(w);
    if (V * sizeof(T) == 8) return bit_cast<T[V]>(w.xy);
    return bit_cast<T[V]>(w.x);
}

uint4 toWords<T : ITorchVulkan, let V : int>(T v[V])
{
    if (V * sizeof(T) == 16) return bit_cast<uint4>(v);
    if (V * sizeof(T) == 8) return uint4(bit_cast<uint2>(v), 0, 0);
    return uint4(bit_cast<uint>(v), 0, 0, 0);
}

void storeWords<T : ITorchVulkan, let V : int>(uint64_t address, uint idx, T v[V])
{
    if (V * sizeof(T) == 16) ((uint4*)address)[idx / V] = bit_cast<uint4>(v);
    else if (V * sizeof(T) == 8) ((uint2*)address)[idx / V] = bit_cast<uint2>(v);
    else ((uint*)address)[idx / V] = bit_cast<uint>(v);
}

// a row's elements are start + its indices (start is a multiple of V when aligned)
// loads are clamped into the row, not branched around, so they can all be in flight before the first wait
uint4 loadStepWords<T : ITorchVulkan, let V : int>(uint64_t address, uint start, uint length, uint step, uint lane)
{
    return loadWords<T, V>(address, start + min(stepIndex<V>(step, lane, 0), length - V));
}

T[V] loadStepElems<T : ITorchVulkan, let V : int>(uint64_t address, uint start, uint length, uint step, uint lane)
{
    T w[V];
    [ForceUnroll] for (int u = 0; u < V; ++u) w[u] = T.load(address, start + min(stepIndex<V>(step, lane, u), length - 1));
    return w;
}

// a step to keep in registers, as words: 16-bit elements stay two to a register (as separate scalars, RADV's ACO gave
// each its own and spilled)
uint4 loadStepPacked<T : ITorchVulkan, let V : int>(uint64_t address, uint start, uint length, uint step, uint lane)
{
    if (VEC_ALIGNED == 1) return loadStepWords<T, V>(address, start, length, step, lane);
    return toWords<T, V>(loadStepElems<T, V>(address, start, length, step, lane));
}

T[V] loadStep<T : ITorchVulkan, let V : int>(uint64_t address, uint start, uint length, uint step, uint lane)
{
    if (VEC_ALIGNED == 1) return fromWords<T, V>(loadStepWords<T, V>(address, start, length, step, lane));
    return loadStepElems<T, V>(address, start, length, step, lane);
}

// the step in float32; past the end of the row the elements read as -inf, which adds nothing and isn't written
vector<float, V> toFloat<T : ITorchVulkan, let V : int>(T w[V], uint length, uint step, uint lane)
    where T.Accum == float
{
    vector<float, V> v;
    [ForceUnroll] for (int u = 0; u < V; ++u) v[u] = stepIndex<V>(step, lane, u) < length ? w[u].toAccum() : asfloat(NEG_INF);
    return v;
}

// folds a step into (max, sum of exp(x - max)); NaN and +inf set special
void foldStep<let V : int>(inout float m, inout float s, inout uint special, vector<float, V> v)
{
    float step_max = LOWEST;
    [ForceUnroll] for (int u = 0; u < V; ++u)
    {
        if (isFinite(v[u])) step_max = max(step_max, v[u]);
        else if (asuint(v[u]) != NEG_INF) special = 1;
    }
    if (step_max > m)
    {
        s *= exp(m - step_max);
        m = step_max;
    }
    [ForceUnroll] for (int u = 0; u < V; ++u)
    {
        if (isFinite(v[u])) s += exp(v[u] - m);
    }
}

// (m, s) := the combination of (m, s) and (m2, s2); an empty side has s = 0 and contributes nothing
void combine(inout float m, inout float s, float m2, float s2)
{
    float mx = max(m, m2);
    s = s * exp(m - mx) + s2 * exp(m2 - mx);
    m = mx;
}

// every thread gets its row's (m, s, special); index is the thread's in the workgroup, lane its in the row
void reduceRow(uint index, uint lane, inout float m, inout float s, inout uint special)
{
    if (SUBGROUP_REDUCE == 1)
    {
        float mx = WaveActiveMax(m);
        s = WaveActiveSum(s * exp(m - mx));
        m = mx;
        special = WaveActiveBitOr(special);
        uint subgroup = WaveGetLaneCount();
        if (ROW_THREADS <= subgroup) return;
        if (WaveIsFirstLane())
        {
            smem_max[lane / subgroup] = m;
            smem_sum[lane / subgroup] = s;
            smem_special[lane / subgroup] = special;
        }
        GroupMemoryBarrierWithGroupSync();
        m = smem_max[0];
        s = smem_sum[0];
        special = smem_special[0];
        for (uint w = 1; w < ROW_THREADS / subgroup; ++w)
        {
            combine(m, s, smem_max[w], smem_sum[w]);
            special |= smem_special[w];
        }
        return;
    }

    if (ROW_THREADS == 1) return;
    smem_max[index] = m;
    smem_sum[index] = s;
    smem_special[index] = special;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = ROW_THREADS / 2; stride > 0; stride /= 2)
    {
        if (lane < stride)
        {
            combine(m, s, smem_max[index + stride], smem_sum[index + stride]);
            special |= smem_special[index + stride];
            smem_max[index] = m;
            smem_sum[index] = s;
            smem_special[index] = special;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    m = smem_max[index - lane];
    s = smem_sum[index - lane];
    special = smem_special[index - lane];
}

void writeStep<T : ITorchVulkan, let V : int>(uint64_t address, uint start, uint length, uint step, uint lane,
    vector<float, V> v, float m, float s, float log_s, bool nan_row)
    where T.Accum == float
{
    float r[V];
    [ForceUnroll] for (int u = 0; u < V; ++u)
    {
        // the min stops NVIDIA's compiler reassociating (v - m) - log_s, which loses log_s for large |m|
        float shifted = min(v[u] - m, 0.0f);
        r[u] = LOG == 1 ? shifted - log_s : exp(shifted) / s;
        if (asuint(v[u]) == NEG_INF) r[u] = LOG == 1 ? asfloat(NEG_INF) : 0.0f;
        if (nan_row) r[u] = asfloat(QNAN);
    }
    if (VEC_ALIGNED == 1 || (EMULATED == 1 && OUT_ACCUM == 0))
    {
        uint i = stepIndex<V>(step, lane, 0);
        if (i >= length) return;
        if (OUT_ACCUM == 1)
        {
            storeWords<float, V>(address, start + i, r);
            return;
        }
        T t[V];
        [ForceUnroll] for (int u = 0; u < V; ++u) t[u] = T.fromAccum(r[u]);
        if (EMULATED == 1) T.storeVec<V>(address, start + i, t, min(uint(V), length - i));
        else storeWords<T, V>(address, start + i, t);
        return;
    }
    [ForceUnroll] for (int u = 0; u < V; ++u)
    {
        uint i = stepIndex<V>(step, lane, u);
        if (i < length)
        {
            if (OUT_ACCUM == 1) float.store(address, start + i, r[u]);
            else T.store(address, start + i, T.fromAccum(r[u]));
        }
    }
}

[shader("compute")]
[numthreads(WG_x, 1, 1)]
void softmax_main<T : ITorchVulkan, let V : int>(
    uint3 group : SV_GroupID,
    uint3 li : SV_GroupThreadID,
    uniform SoftmaxPushConstants pcs) where T.Accum == float
{
    // past the last row: a subgroup's row returns as a whole, and one reducing through shared memory reads the last row
    // to meet the others at its barriers, writing nothing
    uint row = flat_group(group) * ROWS + li.x / ROW_THREADS;
    bool live = row < pcs.rows;
    if (!live && (SUBGROUP_REDUCE == 1 || ROW_THREADS == 1)) return;
    row = min(row, pcs.rows - 1);
    uint lane = li.x % ROW_THREADS;
    uint start = row * pcs.length;
    uint steps = (pcs.length + ROW_THREADS * V - 1) / (ROW_THREADS * V);

    float m = LOWEST;
    float s = 0.0f;
    uint special = 0;
    uint4 words[MAX_STEPS];
    if (CACHED == 1)
    {
        [ForceUnroll] for (uint st = 0; st < MAX_STEPS; ++st)
        {
            if (st < steps) words[st] = loadStepPacked<T, V>(pcs.input, start, pcs.length, st, lane);
        }
        [ForceUnroll] for (uint st = 0; st < MAX_STEPS; ++st)
        {
            if (st < steps) foldStep<V>(m, s, special, toFloat<T, V>(fromWords<T, V>(words[st]), pcs.length, st, lane));
        }
    }
    else
    {
        for (uint st = 0; st < steps; ++st)
            foldStep<V>(m, s, special, toFloat<T, V>(loadStep<T, V>(pcs.input, start, pcs.length, st, lane), pcs.length, st, lane));
    }

    reduceRow(li.x, lane, m, s, special);
    if (!live) return;
    // s >= 1 once the row has a finite value (its max adds exp(0)), so s == 0 means every value is -inf
    bool nan_row = special != 0 || s == 0.0f;
    float log_s = log(s);

    if (CACHED == 1)
    {
        [ForceUnroll] for (uint st = 0; st < MAX_STEPS; ++st)
        {
            if (st < steps)
            {
                writeStep<T, V>(pcs.output, start, pcs.length, st, lane, toFloat<T, V>(fromWords<T, V>(words[st]), pcs.length, st, lane), m, s, log_s, nan_row);
            }
        }
    }
    else
    {
        for (uint st = 0; st < steps; ++st)
        {
            vector<float, V> v = toFloat<T, V>(loadStep<T, V>(pcs.input, start, pcs.length, st, lane), pcs.length, st, lane);
            writeStep<T, V>(pcs.output, start, pcs.length, st, lane, v, m, s, log_s, nan_row);
        }
    }
}

// a step's sum term: g y (softmax) or g (log_softmax); past the end of the row 0
float stepTerm<T : ITorchVulkan, let V : int>(T g[V], T y[V], uint length, uint step, uint lane)
    where T.Accum == float
{
    float t = 0.0f;
    [ForceUnroll] for (int u = 0; u < V; ++u)
    {
        float gu = g[u].toAccum();
        float term = LOG == 1 ? gu : gu * y[u].toAccum();
        if (stepIndex<V>(step, lane, u) < length) t = t + term;
    }
    return t;
}

void writeGradStep<T : ITorchVulkan, let V : int>(
    uint64_t address, uint start, uint length, uint step, uint lane, T g[V], T y[V], float s)
    where T.Accum == float
{
    T r[V];
    [ForceUnroll] for (int u = 0; u < V; ++u)
    {
        float gu = g[u].toAccum(), yu = y[u].toAccum();
        r[u] = T.fromAccum(LOG == 1 ? gu - exp(yu) * s : yu * (gu - s));
    }
    if (VEC_ALIGNED == 1 || EMULATED == 1)
    {
        uint i = stepIndex<V>(step, lane, 0);
        if (i >= length) return;
        if (EMULATED == 1) T.storeVec<V>(address, start + i, r, min(uint(V), length - i));
        else storeWords<T, V>(address, start + i, r);
        return;
    }
    [ForceUnroll] for (int u = 0; u < V; ++u)
    {
        uint i = stepIndex<V>(step, lane, u);
        if (i < length) T.store(address, start + i, r[u]);
    }
}

[shader("compute")]
[numthreads(WG_x, 1, 1)]
void softmax_backward_main<T : ITorchVulkan, let V : int>(
    uint3 group : SV_GroupID,
    uint3 li : SV_GroupThreadID,
    uniform SoftmaxBackwardPushConstants pcs) where T.Accum == float
{
    uint row = flat_group(group) * ROWS + li.x / ROW_THREADS;
    bool live = row < pcs.rows;
    if (!live && (SUBGROUP_REDUCE == 1 || ROW_THREADS == 1)) return;
    row = min(row, pcs.rows - 1);
    uint lane = li.x % ROW_THREADS;
    uint start = row * pcs.length;
    uint steps = (pcs.length + ROW_THREADS * V - 1) / (ROW_THREADS * V);

    float s = 0.0f;
    uint4 gs[MAX_STEPS], ys[MAX_STEPS];
    if (CACHED == 1)
    {
        [ForceUnroll] for (uint st = 0; st < MAX_STEPS; ++st)
        {
            if (st < steps)
            {
                gs[st] = loadStepPacked<T, V>(pcs.grad, start, pcs.length, st, lane);
                ys[st] = loadStepPacked<T, V>(pcs.output, start, pcs.length, st, lane);
            }
        }
        [ForceUnroll] for (uint st = 0; st < MAX_STEPS; ++st)
        {
            if (st < steps) s += stepTerm<T, V>(fromWords<T, V>(gs[st]), fromWords<T, V>(ys[st]), pcs.length, st, lane);
        }
    }
    else
    {
        for (uint st = 0; st < steps; ++st)
        {
            s += stepTerm<T, V>(loadStep<T, V>(pcs.grad, start, pcs.length, st, lane),
                                loadStep<T, V>(pcs.output, start, pcs.length, st, lane), pcs.length, st, lane);
        }
    }

    // a plain sum through the softmax reduction: with every max 0 its rescales are exp(0) = 1
    float m = 0.0f;
    uint special = 0;
    reduceRow(li.x, lane, m, s, special);
    if (!live) return;

    if (CACHED == 1)
    {
        [ForceUnroll] for (uint st = 0; st < MAX_STEPS; ++st)
        {
            if (st < steps) writeGradStep<T, V>(pcs.result, start, pcs.length, st, lane, fromWords<T, V>(gs[st]), fromWords<T, V>(ys[st]), s);
        }
    }
    else
    {
        for (uint st = 0; st < steps; ++st)
        {
            writeGradStep<T, V>(pcs.result, start, pcs.length, st, lane, loadStep<T, V>(pcs.grad, start, pcs.length, st, lane),
                                loadStep<T, V>(pcs.output, start, pcs.length, st, lane), s);
        }
    }
}
