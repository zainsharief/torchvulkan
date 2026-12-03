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
// rows per workgroup, each taken by one subgroup (the host only sets more than 1 with SUBGROUP_REDUCE)
[[vk::constant_id(6)]] const uint ROWS = 1;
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

// element u of a thread's step: V in a row when aligned, else V loads ROW_THREADS apart (each coalesced across the row)
uint stepIndex<let V : int>(uint step, uint lane, int u)
{
    return VEC_ALIGNED == 1 ? (step * ROW_THREADS + lane) * V + u : (step * V + u) * ROW_THREADS + lane;
}

// word pointers come from the address: AMD's Windows compiler misreads 16-bit pointers cast to wider ones
uint4 loadWords<T : ITorchVulkan, let V : int>(uint64_t address, uint idx)
{
    if (V * sizeof(T) == 16) return ((uint4*)address)[idx / V];
    if (V * sizeof(T) == 8) return uint4(((uint2*)address)[idx / V], 0, 0);
    return uint4(((uint*)address)[idx / V], 0, 0, 0);
}

vector<T, V> fromWords<T : ITorchVulkan, let V : int>(uint4 w)
{
    if (V * sizeof(T) == 16) return bit_cast<vector<T, V>>(w);
    if (V * sizeof(T) == 8) return bit_cast<vector<T, V>>(w.xy);
    return bit_cast<vector<T, V>>(w.x);
}

void storeWords<T : ITorchVulkan, let V : int>(uint64_t address, uint idx, vector<T, V> v)
{
    if (V * sizeof(T) == 16) ((uint4*)address)[idx / V] = bit_cast<uint4>(v);
    else if (V * sizeof(T) == 8) ((uint2*)address)[idx / V] = bit_cast<uint2>(v);
    else ((uint*)address)[idx / V] = bit_cast<uint>(v);
}

// loads are clamped into the row, not branched around, so they can all be in flight before the first wait
uint4 loadStepWords<T : ITorchVulkan, let V : int>(uint64_t row_in, uint length, uint step, uint lane)
{
    return loadWords<T, V>(row_in, min(stepIndex<V>(step, lane, 0), length - V));
}

vector<T, V> loadStepElems<T : ITorchVulkan, let V : int>(uint64_t row_in, uint length, uint step, uint lane)
{
    vector<T, V> w;
    [ForceUnroll] for (int u = 0; u < V; ++u) w[u] = ((T*)row_in)[min(stepIndex<V>(step, lane, u), length - 1)];
    return w;
}

vector<T, V> loadStep<T : ITorchVulkan, let V : int>(uint64_t row_in, uint length, uint step, uint lane)
{
    if (VEC_ALIGNED == 1) return fromWords<T, V>(loadStepWords<T, V>(row_in, length, step, lane));
    return loadStepElems<T, V>(row_in, length, step, lane);
}

// the step in float32; past the end of the row the elements read as -inf, which adds nothing and isn't written
vector<float, V> toFloat<T : ITorchVulkan, let V : int>(vector<T, V> w, uint length, uint step, uint lane)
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

// every thread gets its row's (m, s, special)
void reduceRow(uint lane, inout float m, inout float s, inout uint special)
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

    smem_max[lane] = m;
    smem_sum[lane] = s;
    smem_special[lane] = special;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = ROW_THREADS / 2; stride > 0; stride /= 2)
    {
        if (lane < stride)
        {
            combine(m, s, smem_max[lane + stride], smem_sum[lane + stride]);
            special |= smem_special[lane + stride];
            smem_max[lane] = m;
            smem_sum[lane] = s;
            smem_special[lane] = special;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    m = smem_max[0];
    s = smem_sum[0];
    special = smem_special[0];
}

void writeStep<T : ITorchVulkan, let V : int>(
    uint64_t row_out, uint length, uint step, uint lane, vector<float, V> v, float m, float s, float log_s, bool nan_row)
    where T.Accum == float
{
    vector<float, V> r;
    [ForceUnroll] for (int u = 0; u < V; ++u)
    {
        // the min stops NVIDIA's compiler reassociating (v - m) - log_s, which loses log_s for large |m|
        float shifted = min(v[u] - m, 0.0f);
        r[u] = LOG == 1 ? shifted - log_s : exp(shifted) / s;
        if (asuint(v[u]) == NEG_INF) r[u] = LOG == 1 ? asfloat(NEG_INF) : 0.0f;
        if (nan_row) r[u] = asfloat(QNAN);
    }
    if (VEC_ALIGNED == 1)
    {
        uint i = stepIndex<V>(step, lane, 0);
        if (i >= length) return;
        if (OUT_ACCUM == 1)
        {
            storeWords<float, V>(row_out, i, r);
            return;
        }
        vector<T, V> t;
        [ForceUnroll] for (int u = 0; u < V; ++u) t[u] = T.fromAccum(r[u]);
        storeWords<T, V>(row_out, i, t);
        return;
    }
    [ForceUnroll] for (int u = 0; u < V; ++u)
    {
        uint i = stepIndex<V>(step, lane, u);
        if (i < length)
        {
            if (OUT_ACCUM == 1) ((float*)row_out)[i] = r[u];
            else ((T*)row_out)[i] = T.fromAccum(r[u]);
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
    // with several rows a workgroup, a row's subgroup returns as a whole and the rest don't meet at a barrier
    uint row = flat_group(group) * ROWS + li.x / ROW_THREADS;
    if (row >= pcs.rows) return;
    uint lane = li.x % ROW_THREADS;
    uint64_t row_in = pcs.input + uint64_t(row) * pcs.length * uint64_t(sizeof(T));
    uint64_t row_out = pcs.output + uint64_t(row) * pcs.length * uint64_t(OUT_ACCUM == 1 ? 4 : sizeof(T));
    uint steps = (pcs.length + ROW_THREADS * V - 1) / (ROW_THREADS * V);

    float m = LOWEST;
    float s = 0.0f;
    uint special = 0;
    uint4 words[MAX_STEPS];
    vector<T, V> elems[MAX_STEPS];
    if (CACHED == 1)
    {
        [ForceUnroll] for (uint st = 0; st < MAX_STEPS; ++st)
        {
            if (st < steps)
            {
                if (VEC_ALIGNED == 1) words[st] = loadStepWords<T, V>(row_in, pcs.length, st, lane);
                else elems[st] = loadStepElems<T, V>(row_in, pcs.length, st, lane);
            }
        }
        [ForceUnroll] for (uint st = 0; st < MAX_STEPS; ++st)
        {
            if (st < steps)
            {
                if (VEC_ALIGNED == 1) elems[st] = fromWords<T, V>(words[st]);
                foldStep<V>(m, s, special, toFloat<T, V>(elems[st], pcs.length, st, lane));
            }
        }
    }
    else
    {
        for (uint st = 0; st < steps; ++st)
            foldStep<V>(m, s, special, toFloat<T, V>(loadStep<T, V>(row_in, pcs.length, st, lane), pcs.length, st, lane));
    }

    reduceRow(lane, m, s, special);
    // s >= 1 once the row has a finite value (its max adds exp(0)), so s == 0 means every value is -inf
    bool nan_row = special != 0 || s == 0.0f;
    float log_s = log(s);

    if (CACHED == 1)
    {
        [ForceUnroll] for (uint st = 0; st < MAX_STEPS; ++st)
        {
            if (st < steps)
            {
                writeStep<T, V>(row_out, pcs.length, st, lane, toFloat<T, V>(elems[st], pcs.length, st, lane), m, s, log_s, nan_row);
            }
        }
    }
    else
    {
        for (uint st = 0; st < steps; ++st)
        {
            vector<float, V> v = toFloat<T, V>(loadStep<T, V>(row_in, pcs.length, st, lane), pcs.length, st, lane);
            writeStep<T, V>(row_out, pcs.length, st, lane, v, m, s, log_s, nan_row);
        }
    }
}

// a step's sum term: g y (softmax) or g (log_softmax); past the end of the row 0
float stepTerm<T : ITorchVulkan, let V : int>(vector<T, V> g, vector<T, V> y, uint length, uint step, uint lane)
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
    uint64_t row_out, uint length, uint step, uint lane, vector<T, V> g, vector<T, V> y, float s)
    where T.Accum == float
{
    vector<T, V> r;
    [ForceUnroll] for (int u = 0; u < V; ++u)
    {
        float gu = g[u].toAccum(), yu = y[u].toAccum();
        r[u] = T.fromAccum(LOG == 1 ? gu - exp(yu) * s : yu * (gu - s));
    }
    if (VEC_ALIGNED == 1)
    {
        uint i = stepIndex<V>(step, lane, 0);
        if (i < length) storeWords<T, V>(row_out, i, r);
        return;
    }
    [ForceUnroll] for (int u = 0; u < V; ++u)
    {
        uint i = stepIndex<V>(step, lane, u);
        if (i < length) ((T*)row_out)[i] = r[u];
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
    if (row >= pcs.rows) return;
    uint lane = li.x % ROW_THREADS;
    uint64_t offset = uint64_t(row) * pcs.length * uint64_t(sizeof(T));
    uint64_t row_g = pcs.grad + offset, row_y = pcs.output + offset, row_out = pcs.result + offset;
    uint steps = (pcs.length + ROW_THREADS * V - 1) / (ROW_THREADS * V);

    float s = 0.0f;
    vector<T, V> gs[MAX_STEPS], ys[MAX_STEPS];
    if (CACHED == 1)
    {
        [ForceUnroll] for (uint st = 0; st < MAX_STEPS; ++st)
        {
            if (st < steps)
            {
                gs[st] = loadStep<T, V>(row_g, pcs.length, st, lane);
                ys[st] = loadStep<T, V>(row_y, pcs.length, st, lane);
            }
        }
        [ForceUnroll] for (uint st = 0; st < MAX_STEPS; ++st)
        {
            if (st < steps) s += stepTerm<T, V>(gs[st], ys[st], pcs.length, st, lane);
        }
    }
    else
    {
        for (uint st = 0; st < steps; ++st)
        {
            s += stepTerm<T, V>(loadStep<T, V>(row_g, pcs.length, st, lane), loadStep<T, V>(row_y, pcs.length, st, lane),
                                pcs.length, st, lane);
        }
    }

    // a plain sum through the softmax reduction: with every max 0 its rescales are exp(0) = 1
    float m = 0.0f;
    uint special = 0;
    reduceRow(lane, m, s, special);

    if (CACHED == 1)
    {
        [ForceUnroll] for (uint st = 0; st < MAX_STEPS; ++st)
        {
            if (st < steps) writeGradStep<T, V>(row_out, pcs.length, st, lane, gs[st], ys[st], s);
        }
    }
    else
    {
        for (uint st = 0; st < steps; ++st)
        {
            writeGradStep<T, V>(row_out, pcs.length, st, lane, loadStep<T, V>(row_g, pcs.length, st, lane),
                                loadStep<T, V>(row_y, pcs.length, st, lane), s);
        }
    }
}
