module conv_depthwise;

import core.indexing;
import helpers.conv;

[[vk::constant_id(0)]] const uint WG_x = 0;
[[vk::constant_id(1)]] const uint HAS_BIAS = 0;
[[vk::constant_id(2)]] const uint RUN = 1; // neighbouring columns a thread takes at a time, sharing their loads

// one input and one output channel per group. The loops below load from clamped positions and drop the values outside,
// so a thread's loads don't wait behind branches

static const uint WG_MAX = 256;
static const uint RUN_MAX = 8;
static const uint SPAN_MAX = 24; // columns a run's taps reach over

static const uint KERNEL_ROWS = KERNEL_D * KERNEL_H;
static const uint REACH = (KERNEL_W - 1) * DILATION_W;
// columns read: the inputs of a run of outputs, or for the grad input the outputs that read a run of inputs. A run is a
// multiple of the stride then, so its first column always sits PAD_W % STRIDE_W past an output's
uint span()
{
    if (MODE == 1) return REACH / STRIDE_W + (PAD_W % STRIDE_W + RUN - 1) / STRIDE_W + 1;
    return (RUN - 1) * STRIDE_W + REACH + 1;
}

// the tap between a run's column k and its span's column j, KERNEL_W if none
uint tapAt(uint j, uint k)
{
    int from = MODE == 1 ? int(PAD_W % STRIDE_W + k) - (int(j) - int(REACH / STRIDE_W)) * int(STRIDE_W) : int(j) - int(k * STRIDE_W);
    if (k >= RUN || from < 0 || uint(from) % DILATION_W != 0) return KERNEL_W;
    return min(uint(from) / DILATION_W, KERNEL_W);
}

// not tapOffset, whose depth AMD's Windows driver gets wrong when KERNEL_W is 1
int3 rowOffset(uint row) { return int3(row / KERNEL_H * DILATION_D, row % KERNEL_H * DILATION_H, 0); }

int3 inside(int3 at, int3 size) { return clamp(at, int3(0), size - 1); }

T.Accum forward<T : ITorchVulkan>(uint plane, uint channel, uint position, ConvPushConstants pcs, Geometry g)
    where T.Accum : __BuiltinArithmeticType
{
    int3 origin = minusPadding(timesStride(g.outputSize.unflatten(position)));
    T.Accum acc = T.Accum(0);
    for (uint d = 0; d < KERNEL_D; d++)
    {
        for (uint h = 0; h < KERNEL_H; h++)
        {
            for (uint w = 0; w < KERNEL_W; w++)
            {
                int3 at = origin + int3(d * DILATION_D, h * DILATION_H, w * DILATION_W);
                int3 from = PADDED == 1 ? inside(at, g.inputSize.size) : at;
                T.Accum x = T.load(pcs.x, plane * g.inputs.d + g.inputSize.flatten(from)).toAccum();
                T.Accum v = T.load(pcs.weight, channel * TAPS + (d * KERNEL_H + h) * KERNEL_W + w).toAccum();
                acc += all(from == at) ? x * v : T.Accum(0);
            }
        }
    }
    return acc;
}

void correlate<T : ITorchVulkan>(uint64_t source, uint64_t weight, Size3 size, uint base, uint channel, int3 at, out T.Accum acc[RUN_MAX])
    where T.Accum : __BuiltinArithmeticType
{
    [ForceUnroll] for (uint k = 0; k < RUN_MAX; k++) acc[k] = T.Accum(0);
    int3 origin = MODE == 1 ? plusPadding(at) : minusPadding(timesStride(at));
    for (uint row = 0; row < KERNEL_ROWS; row++)
    {
        int3 offset = rowOffset(row);
        int3 from = origin + offset;
        bool reached = true;
        if (MODE == 1)
        {
            int3 to = origin - offset;
            from = overStride(to);
            reached = all(timesStride(from).xy == to.xy);
            from.z -= int(REACH / STRIDE_W);
        }
        int3 line = inside(from, size.size);
        reached = all(bool3(reached, line.x == from.x, line.y == from.y));
        uint start = base + size.flatten(int3(line.x, line.y, 0));

        T.Accum v[SPAN_MAX];
        [ForceUnroll] for (uint w = 0; w < SPAN_MAX; w++)
        {
            if (w < KERNEL_W) v[w] = T.load(weight, (channel * KERNEL_ROWS + row) * KERNEL_W + w).toAccum();
        }
        [ForceUnroll] for (uint j = 0; j < SPAN_MAX; j++)
        {
            if (j < span())
            {
                int column = from.z + int(j);
                int clamped = clamp(column, 0, size.size.z - 1);
                T.Accum x = T.load(source, start + clamped).toAccum();
                if (PADDED == 1 || MODE == 1) x = reached && clamped == column ? x : T.Accum(0);
                [ForceUnroll] for (uint k = 0; k < RUN_MAX; k++)
                {
                    if (tapAt(j, k) < KERNEL_W) acc[k] += x * v[tapAt(j, k)];
                }
            }
        }
    }
}

// with unit dilation, the taps that reach an input position are every stride-th one
uint tapStep(uint stride, uint dilation) { return dilation == 1 ? stride : 1; }
uint tapCount(uint kernel, uint step) { return (kernel + step - 1) / step; }

T.Accum gradInput<T : ITorchVulkan>(uint plane, uint channel, uint position, ConvPushConstants pcs, Geometry g)
    where T.Accum : __BuiltinArithmeticType
{
    int3 full = plusPadding(g.inputSize.unflatten(position));
    uint step_d = tapStep(STRIDE_D, DILATION_D), step_h = tapStep(STRIDE_H, DILATION_H), step_w = tapStep(STRIDE_W, DILATION_W);
    T.Accum acc = T.Accum(0);
    for (uint d = 0; d < tapCount(KERNEL_D, step_d); d++)
    {
        for (uint h = 0; h < tapCount(KERNEL_H, step_h); h++)
        {
            for (uint w = 0; w < tapCount(KERNEL_W, step_w); w++)
            {
                uint kd = uint(full.x) % step_d + d * step_d;
                uint kh = uint(full.y) % step_h + h * step_h;
                uint kw = uint(full.z) % step_w + w * step_w;
                uint tap = (min(kd, KERNEL_D - 1) * KERNEL_H + min(kh, KERNEL_H - 1)) * KERNEL_W + min(kw, KERNEL_W - 1);
                int3 at = full - int3(kd * DILATION_D, kh * DILATION_H, kw * DILATION_W);
                int3 from = inside(overStride(at), g.outputSize.size);
                bool reached = all(bool4(all(timesStride(from) == at), kd < KERNEL_D, kh < KERNEL_H, kw < KERNEL_W));
                T.Accum y = T.load(pcs.y, plane * g.outputs.d + g.outputSize.flatten(from)).toAccum();
                T.Accum v = T.load(pcs.weight, channel * TAPS + tap).toAccum();
                acc += reached ? y * v : T.Accum(0);
            }
        }
    }
    return acc;
}

// one kernel row's sums over every lanes-th run of [first, end), runs numbered along the output rows of all the items
void gradWeight<T : ITorchVulkan>(uint row, uint channel, uint first, uint end, uint lanes, ConvPushConstants pcs, Geometry g, out T.Accum acc[SPAN_MAX])
    where T.Accum : __BuiltinArithmeticType
{
    int3 size = g.outputSize.size;
    uint per_row = (size.z + RUN - 1) / RUN;
    int3 offset = minusPadding(rowOffset(row));
    [ForceUnroll] for (uint w = 0; w < SPAN_MAX; w++) acc[w] = T.Accum(0);
    for (uint run = first; run < end; run += lanes)
    {
        uint line = run / per_row;
        uint depth = line / size.y;
        uint item = depth / size.x;
        int3 to = int3(depth - item * size.x, line - depth * size.y, (run - line * per_row) * RUN);
        uint plane = item * g.groups + channel;

        T.Accum y[RUN_MAX];
        uint outputs = plane * g.outputs.d + g.outputSize.flatten(int3(to.x, to.y, 0));
        [ForceUnroll] for (uint k = 0; k < RUN_MAX; k++)
        {
            if (k < RUN)
            {
                int column = to.z + int(k);
                y[k] = T.load(pcs.y, outputs + min(column, size.z - 1)).toAccum();
                y[k] = column < size.z ? y[k] : T.Accum(0);
            }
        }

        int3 at = timesStride(to) + offset;
        int3 from = inside(at, g.inputSize.size);
        bool reached = all(from.xy == at.xy);
        uint inputs = plane * g.inputs.d + g.inputSize.flatten(int3(from.x, from.y, 0));
        [ForceUnroll] for (uint j = 0; j < SPAN_MAX; j++)
        {
            if (j < span())
            {
                int column = at.z + int(j);
                int clamped = clamp(column, 0, g.inputSize.size.z - 1);
                T.Accum x = T.load(pcs.x, inputs + clamped).toAccum();
                x = reached && clamped == column ? x : T.Accum(0);
                [ForceUnroll] for (uint k = 0; k < RUN_MAX; k++)
                {
                    if (tapAt(j, k) < KERNEL_W) acc[tapAt(j, k)] += x * y[k];
                }
            }
        }
    }
}

[shader("compute")]
[numthreads(WG_x, 1, 1)]
void conv_depthwise_main<T : ITorchVulkan>(
    uint3 gi : SV_DispatchThreadID,
    uint3 li : SV_GroupThreadID,
    uint3 wg : SV_GroupID,
    uniform ConvPushConstants pcs) where T.Accum : __BuiltinArithmeticType
{
    static groupshared T.Accum sums[WG_MAX];
    uint* source = (uint*)(*(Metadata*)pcs.metadata).params;
    for (uint i = li.x; i < PARAMS; i += WG_x) params[i] = source[i];
    GroupMemoryBarrierWithGroupSync();
    Geometry g = Geometry();

    if (MODE == 2)
    {
        // a workgroup sums one channel's chunk of runs, each kernel row over `lanes` threads
        uint lanes = WG_x / KERNEL_ROWS;
        uint row = li.x % KERNEL_ROWS;
        uint lane = li.x / KERNEL_ROWS;
        uint runs = pcs.n * uint(g.outputSize.size.x * g.outputSize.size.y) * ((g.outputSize.size.z + RUN - 1) / RUN);
        uint first = wg.x * pcs.chunk;
        uint end = lane < lanes ? min(first + pcs.chunk, runs) : 0;
        T.Accum acc[SPAN_MAX];
        gradWeight<T>(row, wg.y, first + lane, end, lanes, pcs, g, acc);
        [ForceUnroll] for (uint w = 0; w < SPAN_MAX; w++)
        {
            if (w < KERNEL_W)
            {
                GroupMemoryBarrierWithGroupSync();
                sums[li.x] = acc[w];
                [ForceUnroll] for (uint stride = WG_MAX / 2; stride > 0; stride /= 2)
                {
                    if (stride < lanes)
                    {
                        GroupMemoryBarrierWithGroupSync();
                        if (lane < stride && lane + stride < lanes) sums[li.x] += sums[li.x + stride * KERNEL_ROWS];
                    }
                }
                if (lane == 0) ((T.Accum*)pcs.weight)[(wg.x * g.groups + wg.y) * TAPS + row * KERNEL_W + w] = sums[li.x];
            }
        }
        return;
    }

    uint index = flat_thread(gi, WG_x);
    Size3 size = g.inputSize;
    Divider positions = g.inputs;
    if (MODE == 0)
    {
        size = g.outputSize;
        positions = g.outputs;
    }
    uint64_t target = MODE == 0 ? pcs.y : pcs.x;

    if (RUN > 1)
    {
        uint per_row = (size.size.z + RUN - 1) / RUN;
        uint line = index / per_row;
        uint depth = line / size.size.y;
        uint plane = depth / size.size.x;
        if (plane >= pcs.n * g.groups) return;
        uint channel = plane - g.groupsDiv.div(plane) * g.groups;
        int3 at = int3(depth - plane * size.size.x, line - depth * size.size.y, (index - line * per_row) * RUN);
        T.Accum acc[RUN_MAX];
        if (MODE == 0)
        {
            correlate<T>(pcs.x, pcs.weight, g.inputSize, plane * g.inputs.d, channel, at, acc);
        }
        else
        {
            correlate<T>(pcs.y, pcs.weight, g.outputSize, plane * g.outputs.d, channel, at, acc);
        }
        T.Accum bias = T.Accum(0);
        if (HAS_BIAS == 1) bias = T.load(pcs.bias, channel).toAccum();
        uint start = plane * positions.d + size.flatten(at);
        [ForceUnroll] for (uint k = 0; k < RUN_MAX; k++)
        {
            if (k < RUN && at.z + int(k) < size.size.z) T.store(target, start + k, T.fromAccum(acc[k] + bias));
        }
        return;
    }

    if (index >= pcs.n * g.groups * positions.d) return;
    uint plane = positions.div(index);
    uint position = index - plane * positions.d;
    uint channel = plane - g.groupsDiv.div(plane) * g.groups;
    T.Accum value = MODE == 0 ? forward<T>(plane, channel, position, pcs, g) : gradInput<T>(plane, channel, position, pcs, g);
    if (HAS_BIAS == 1) value += T.load(pcs.bias, channel).toAccum();
    T.store(target, index, T.fromAccum(value));
}
