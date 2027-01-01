module norm;

__exported import core.dtype;
import core.indexing;

[[vk::constant_id(0)]] public const uint MODE = 0;
[[vk::constant_id(1)]] public const uint WG_x = 0;
[[vk::constant_id(2)]] public const uint HAS_WEIGHT = 0;
[[vk::constant_id(3)]] public const uint HAS_BIAS = 0;
[[vk::constant_id(4)]] public const uint TRAINING = 0;
[[vk::constant_id(5)]] public const uint UPDATE_RUNNING = 0;
[[vk::constant_id(6)]] public const uint RMS = 0;
[[vk::constant_id(7)]] public const uint STATS_ACCUM = 0;
[[vk::constant_id(8)]] public const uint OUTPUTS = 0;
[[vk::constant_id(9)]] public const uint COLUMNS = 32;
[[vk::constant_id(10)]] public const uint ROW_LANES = 1;

public static const int NORM_SMEM_SIZE = 256;
// elements a lane loads at a time, as one load in flight per lane can't keep the memory busy
public static const uint STEP = 8;
// distance between a batch norm lane's elements, so that lanes next to each other share cache lines
public static const uint SPREAD = 32;

public struct NormPushConstants<T : ITorchVulkan>
{
    public uint64_t x;
    public uint64_t dy;
    public uint64_t y;
    public uint64_t weight;
    public uint64_t bias;
    public uint64_t mean;
    public uint64_t rstd;
    public uint64_t running_mean;
    public uint64_t running_var;
    public uint64_t grad_weight;
    public uint64_t grad_bias;
    public uint64_t partial;
    public T.Accum.PushScalar eps;
    public T.Accum.PushScalar momentum;
    public uint outer;
    public uint channels;
    public uint inner;
    public uint chunks;
}

// statistics of float16 and bfloat16 are float32 (STATS_ACCUM), the others the input's dtype
T.Accum loadStat<T : ITorchVulkan>(uint64_t address, uint i)
{
    if (STATS_ACCUM == 1) return T.Accum.load(address, i);
    return T.load(address, i).toAccum();
}

void storeStat<T : ITorchVulkan>(uint64_t address, uint i, T.Accum v)
{
    if (STATS_ACCUM == 1) T.Accum.store(address, i, v);
    else T.store(address, i, T.fromAccum(v));
}

T.Accum blockSum<T : ITorchVulkan>(T.Accum v, uint lane, __ref T.Accum smem[NORM_SMEM_SIZE])
{
    GroupMemoryBarrierWithGroupSync();
    smem[lane] = v;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = WG_x / 2; stride > 0; stride /= 2)
    {
        if (lane < stride) smem[lane] = smem[lane] + smem[lane + stride];
        GroupMemoryBarrierWithGroupSync();
    }
    return smem[0];
}

uint batchIndex<T : ITorchVulkan>(uint i, uint c, NormPushConstants<T> pcs)
{
    uint count = pcs.outer * pcs.inner;
    i = min(i, count - 1);
    uint n = i / pcs.inner;
    return (n * pcs.channels + c) * pcs.inner + (i - n * pcs.inner);
}

uint firstOf(uint lane) { return lane / SPREAD * SPREAD * STEP + lane % SPREAD; }

// batchIndex of i, i + SPREAD, ..., with those past the end kept inside the tensor
void batchIndices<T : ITorchVulkan>(uint i, uint c, NormPushConstants<T> pcs, out uint idx[STEP])
{
    uint count = pcs.outer * pcs.inner;
    idx[0] = batchIndex(i, c, pcs);
    if (pcs.inner < SPREAD)
    {
        [ForceUnroll] for (uint k = 1; k < STEP; k++) idx[k] = batchIndex(i + k * SPREAD, c, pcs);
        return;
    }
    uint at = idx[0];
    uint rest = pcs.inner - i % pcs.inner;
    [ForceUnroll] for (uint k = 1; k < STEP; k++)
    {
        bool next = rest <= SPREAD;
        at += SPREAD + (next ? (pcs.channels - 1) * pcs.inner : 0);
        rest = rest - SPREAD + (next ? pcs.inner : 0);
        idx[k] = i + k * SPREAD < count ? at : idx[0];
    }
}

void loadStep<T : ITorchVulkan>(uint64_t address, uint idx[STEP], out T.Accum values[STEP])
{
    [ForceUnroll] for (uint k = 0; k < STEP; k++) values[k] = T.load(address, idx[k]).toAccum();
}

void storeBatchStats<T : ITorchVulkan>(uint c, T.Accum mean, T.Accum invstd, T.Accum var, T.Accum n, NormPushConstants<T> pcs)
{
    typealias A = T.Accum;
    storeStat<T>(pcs.mean, c, mean);
    storeStat<T>(pcs.rstd, c, invstd);
    if (UPDATE_RUNNING == 1)
    {
        A m = A.fromPushScalar(pcs.momentum);
        A keep = A.ext_one() - m;
        A unbiased = var * n / (n - A.ext_one());
        T.store(pcs.running_mean, c, T.fromAccum(keep * T.load(pcs.running_mean, c).toAccum() + m * mean));
        T.store(pcs.running_var, c, T.fromAccum(keep * T.load(pcs.running_var, c).toAccum() + m * unbiased));
    }
}

void loadBatchStats<T : ITorchVulkan>(uint c, out T.Accum mean, out T.Accum invstd, NormPushConstants<T> pcs)
{
    typealias A = T.Accum;
    if (TRAINING == 1)
    {
        mean = loadStat<T>(pcs.mean, c);
        invstd = loadStat<T>(pcs.rstd, c);
    }
    else
    {
        mean = T.load(pcs.running_mean, c).toAccum();
        invstd = A.ext_rsqrt(T.load(pcs.running_var, c).toAccum() + A.fromPushScalar(pcs.eps));
    }
}

void batchForward<T : ITorchVulkan>(uint c, uint lane, __ref T.Accum smem[NORM_SMEM_SIZE], NormPushConstants<T> pcs)
{
    typealias A = T.Accum;
    if (c >= pcs.channels) return;

    uint count = pcs.outer * pcs.inner;
    A eps = A.fromPushScalar(pcs.eps);

    A mean, invstd;
    if (TRAINING == 1)
    {
        // shifted by the channel's first value, as columnForwardStats
        A n = A.castFromU64(uint64_t(count));
        A first = T.load(pcs.x, batchIndex(0, c, pcs)).toAccum();
        A sum = A.ext_zero();
        A sq = A.ext_zero();
        for (uint i = firstOf(lane); i < count; i += WG_x * STEP)
        {
            uint idx[STEP];
            A x[STEP];
            batchIndices<T>(i, c, pcs, idx);
            loadStep<T>(pcs.x, idx, x);
            [ForceUnroll] for (uint k = 0; k < STEP; k++)
            {
                A d = i + k * SPREAD < count ? x[k] - first : A.ext_zero();
                sum = sum + d;
                sq = sq + d * d;
            }
        }
        A d = blockSum<T>(sum, lane, smem) / n;
        mean = first + d;
        A var = A.ext_max(blockSum<T>(sq, lane, smem) / n - d * d, A.ext_zero());
        invstd = A.ext_rsqrt(var + eps);

        if (lane == 0) storeBatchStats<T>(c, mean, invstd, var, n, pcs);
    }
    else
    {
        mean = T.load(pcs.running_mean, c).toAccum();
        invstd = A.ext_rsqrt(T.load(pcs.running_var, c).toAccum() + eps);
    }

    A scale = invstd;
    if (HAS_WEIGHT == 1) scale = scale * T.load(pcs.weight, c).toAccum();
    A shift = A.ext_zero();
    if (HAS_BIAS == 1) shift = T.load(pcs.bias, c).toAccum();

    for (uint i = firstOf(lane); i < count; i += WG_x * STEP)
    {
        uint idx[STEP];
        A x[STEP];
        batchIndices<T>(i, c, pcs, idx);
        loadStep<T>(pcs.x, idx, x);
        [ForceUnroll] for (uint k = 0; k < STEP; k++)
        {
            if (i + k * SPREAD < count) T.store(pcs.y, idx[k], T.fromAccum((x[k] - mean) * scale + shift));
        }
    }
}

void batchBackward<T : ITorchVulkan>(uint c, uint lane, __ref T.Accum smem[NORM_SMEM_SIZE], NormPushConstants<T> pcs)
{
    typealias A = T.Accum;
    if (c >= pcs.channels) return;

    uint count = pcs.outer * pcs.inner;
    A n = A.castFromU64(uint64_t(count));

    A mean, invstd;
    loadBatchStats<T>(c, mean, invstd, pcs);

    A sum_dy = A.ext_zero();
    A sum_dy_xmu = A.ext_zero();
    if (TRAINING == 1 || (OUTPUTS & 6) != 0)
    {
        for (uint i = firstOf(lane); i < count; i += WG_x * STEP)
        {
            uint idx[STEP];
            A x[STEP];
            A dy[STEP];
            batchIndices<T>(i, c, pcs, idx);
            loadStep<T>(pcs.dy, idx, dy);
            loadStep<T>(pcs.x, idx, x);
            [ForceUnroll] for (uint k = 0; k < STEP; k++)
            {
                A g = i + k * SPREAD < count ? dy[k] : A.ext_zero();
                sum_dy = sum_dy + g;
                sum_dy_xmu = sum_dy_xmu + g * (x[k] - mean);
            }
        }
        sum_dy = blockSum<T>(sum_dy, lane, smem);
        sum_dy_xmu = blockSum<T>(sum_dy_xmu, lane, smem);
    }

    if (lane == 0)
    {
        if ((OUTPUTS & 2) != 0) T.store(pcs.grad_weight, c, T.fromAccum(sum_dy_xmu * invstd));
        if ((OUTPUTS & 4) != 0) T.store(pcs.grad_bias, c, T.fromAccum(sum_dy));
    }

    if ((OUTPUTS & 1) == 0) return;

    A scale = invstd;
    if (HAS_WEIGHT == 1) scale = scale * T.load(pcs.weight, c).toAccum();
    A mean_dy = sum_dy / n;
    A proj = sum_dy_xmu / n * invstd * invstd;

    for (uint i = firstOf(lane); i < count; i += WG_x * STEP)
    {
        uint idx[STEP];
        A x[STEP];
        A dy[STEP];
        batchIndices<T>(i, c, pcs, idx);
        loadStep<T>(pcs.dy, idx, dy);
        if (TRAINING == 1) loadStep<T>(pcs.x, idx, x);
        [ForceUnroll] for (uint k = 0; k < STEP; k++)
        {
            A g = dy[k];
            if (TRAINING == 1) g = g - mean_dy - (x[k] - mean) * proj;
            if (i + k * SPREAD < count) T.store(pcs.y, idx[k], T.fromAccum(g * scale));
        }
    }
}

// COLUMNS channels of one chunk of rows, over channels-innermost data
struct ColumnTile
{
    uint col;
    uint channel;
    uint lane;
    uint lanes;
    uint chunk;
    uint begin;
    uint end;
}

ColumnTile columnTile<T : ITorchVulkan>(uint group, uint lane, NormPushConstants<T> pcs)
{
    uint col_groups = (pcs.channels + COLUMNS - 1) / COLUMNS;
    uint rows = pcs.outer * pcs.inner;
    uint chunk_rows = (rows + pcs.chunks - 1) / pcs.chunks;
    ColumnTile t;
    t.chunk = group / col_groups;
    t.col = (group - t.chunk * col_groups) * COLUMNS + lane % COLUMNS;
    t.channel = min(t.col, pcs.channels - 1);
    t.lane = lane / COLUMNS;
    t.lanes = WG_x / COLUMNS;
    t.begin = min(t.chunk * chunk_rows, rows);
    t.end = min(t.begin + chunk_rows, rows);
    return t;
}

// the elements of a lane's next STEP rows of channel c, from r; rows past the end repeat its last
void columnIndices<T : ITorchVulkan>(uint r, uint c, ColumnTile t, NormPushConstants<T> pcs, out uint idx[STEP])
{
    [ForceUnroll] for (uint k = 0; k < STEP; k++) idx[k] = min(r + k * t.lanes, t.end - 1) * pcs.channels + c;
}

T.Accum columnSum<T : ITorchVulkan>(T.Accum v, uint lane, __ref T.Accum smem[NORM_SMEM_SIZE])
{
    GroupMemoryBarrierWithGroupSync();
    smem[lane] = v;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = WG_x / COLUMNS / 2; stride > 0; stride /= 2)
    {
        if (lane / COLUMNS < stride) smem[lane] = smem[lane] + smem[lane + stride * COLUMNS];
        GroupMemoryBarrierWithGroupSync();
    }
    return smem[lane % COLUMNS];
}

void storePartials<T : ITorchVulkan>(ColumnTile t, T.Accum first, T.Accum second, uint lane, __ref T.Accum smem[NORM_SMEM_SIZE], NormPushConstants<T> pcs)
{
    first = columnSum<T>(first, lane, smem);
    second = columnSum<T>(second, lane, smem);
    if (t.lane == 0 && t.col < pcs.channels)
    {
        T.Accum.store(pcs.partial, uint64_t(2 * t.chunk) * pcs.channels + t.col, first);
        T.Accum.store(pcs.partial, uint64_t(2 * t.chunk + 1) * pcs.channels + t.col, second);
    }
}

void loadPartials<T : ITorchVulkan>(ColumnTile t, out T.Accum first, out T.Accum second, uint lane, __ref T.Accum smem[NORM_SMEM_SIZE], NormPushConstants<T> pcs)
{
    first = T.Accum.ext_zero();
    second = T.Accum.ext_zero();
    for (uint k = t.lane; k < pcs.chunks; k += t.lanes)
    {
        first = first + T.Accum.load(pcs.partial, uint64_t(2 * k) * pcs.channels + t.channel);
        second = second + T.Accum.load(pcs.partial, uint64_t(2 * k + 1) * pcs.channels + t.channel);
    }
    first = columnSum<T>(first, lane, smem);
    second = columnSum<T>(second, lane, smem);
}

// shifted by the channel's first value, so the variance keeps its precision when the mean is large
void columnForwardStats<T : ITorchVulkan>(uint group, uint lane, __ref T.Accum smem[NORM_SMEM_SIZE], NormPushConstants<T> pcs)
{
    typealias A = T.Accum;
    ColumnTile t = columnTile<T>(group, lane, pcs);
    A shift = T.load(pcs.x, t.channel).toAccum();
    A sum = A.ext_zero();
    A sq = A.ext_zero();
    for (uint r = t.begin + t.lane; r < t.end; r += t.lanes * STEP)
    {
        uint idx[STEP];
        A x[STEP];
        columnIndices<T>(r, t.channel, t, pcs, idx);
        loadStep<T>(pcs.x, idx, x);
        [ForceUnroll] for (uint k = 0; k < STEP; k++)
        {
            A d = r + k * t.lanes < t.end ? x[k] - shift : A.ext_zero();
            sum = sum + d;
            sq = sq + d * d;
        }
    }
    storePartials<T>(t, sum, sq, lane, smem, pcs);
}

void columnForward<T : ITorchVulkan>(uint group, uint lane, __ref T.Accum smem[NORM_SMEM_SIZE], NormPushConstants<T> pcs)
{
    typealias A = T.Accum;
    ColumnTile t = columnTile<T>(group, lane, pcs);
    uint c = t.channel;
    A eps = A.fromPushScalar(pcs.eps);

    A mean, invstd;
    if (TRAINING == 1)
    {
        A sum, sq;
        loadPartials<T>(t, sum, sq, lane, smem, pcs);
        A n = A.castFromU64(uint64_t(pcs.outer * pcs.inner));
        A d = sum / n;
        mean = T.load(pcs.x, c).toAccum() + d;
        A var = A.ext_max(sq / n - d * d, A.ext_zero());
        invstd = A.ext_rsqrt(var + eps);
        if (t.chunk == 0 && t.lane == 0 && t.col < pcs.channels) storeBatchStats<T>(c, mean, invstd, var, n, pcs);
    }
    else
    {
        mean = T.load(pcs.running_mean, c).toAccum();
        invstd = A.ext_rsqrt(T.load(pcs.running_var, c).toAccum() + eps);
    }
    if (t.col >= pcs.channels) return;

    A scale = invstd;
    if (HAS_WEIGHT == 1) scale = scale * T.load(pcs.weight, c).toAccum();
    A shift = A.ext_zero();
    if (HAS_BIAS == 1) shift = T.load(pcs.bias, c).toAccum();

    for (uint r = t.begin + t.lane; r < t.end; r += t.lanes * STEP)
    {
        uint idx[STEP];
        A x[STEP];
        columnIndices<T>(r, c, t, pcs, idx);
        loadStep<T>(pcs.x, idx, x);
        [ForceUnroll] for (uint k = 0; k < STEP; k++)
        {
            if (r + k * t.lanes < t.end) T.store(pcs.y, idx[k], T.fromAccum((x[k] - mean) * scale + shift));
        }
    }
}

void columnBackwardSums<T : ITorchVulkan>(uint group, uint lane, __ref T.Accum smem[NORM_SMEM_SIZE], NormPushConstants<T> pcs)
{
    typealias A = T.Accum;
    ColumnTile t = columnTile<T>(group, lane, pcs);
    A mean, invstd;
    loadBatchStats<T>(t.channel, mean, invstd, pcs);
    A sum_dy = A.ext_zero();
    A sum_dy_xmu = A.ext_zero();
    for (uint r = t.begin + t.lane; r < t.end; r += t.lanes * STEP)
    {
        uint idx[STEP];
        A x[STEP];
        A dy[STEP];
        columnIndices<T>(r, t.channel, t, pcs, idx);
        loadStep<T>(pcs.dy, idx, dy);
        loadStep<T>(pcs.x, idx, x);
        [ForceUnroll] for (uint k = 0; k < STEP; k++)
        {
            A g = r + k * t.lanes < t.end ? dy[k] : A.ext_zero();
            sum_dy = sum_dy + g;
            sum_dy_xmu = sum_dy_xmu + g * (x[k] - mean);
        }
    }
    storePartials<T>(t, sum_dy, sum_dy_xmu, lane, smem, pcs);
}

void columnBackward<T : ITorchVulkan>(uint group, uint lane, __ref T.Accum smem[NORM_SMEM_SIZE], NormPushConstants<T> pcs)
{
    typealias A = T.Accum;
    ColumnTile t = columnTile<T>(group, lane, pcs);
    uint c = t.channel;
    A mean, invstd;
    loadBatchStats<T>(c, mean, invstd, pcs);

    A sum_dy = A.ext_zero();
    A sum_dy_xmu = A.ext_zero();
    if (TRAINING == 1 || (OUTPUTS & 6) != 0) loadPartials<T>(t, sum_dy, sum_dy_xmu, lane, smem, pcs);
    if (t.col >= pcs.channels) return;

    if (t.chunk == 0 && t.lane == 0)
    {
        if ((OUTPUTS & 2) != 0) T.store(pcs.grad_weight, c, T.fromAccum(sum_dy_xmu * invstd));
        if ((OUTPUTS & 4) != 0) T.store(pcs.grad_bias, c, T.fromAccum(sum_dy));
    }
    if ((OUTPUTS & 1) == 0) return;

    A n = A.castFromU64(uint64_t(pcs.outer * pcs.inner));
    A scale = invstd;
    if (HAS_WEIGHT == 1) scale = scale * T.load(pcs.weight, c).toAccum();
    A mean_dy = sum_dy / n;
    A proj = sum_dy_xmu / n * invstd * invstd;

    for (uint r = t.begin + t.lane; r < t.end; r += t.lanes * STEP)
    {
        uint idx[STEP];
        A x[STEP];
        A dy[STEP];
        columnIndices<T>(r, c, t, pcs, idx);
        loadStep<T>(pcs.dy, idx, dy);
        if (TRAINING == 1) loadStep<T>(pcs.x, idx, x);
        [ForceUnroll] for (uint k = 0; k < STEP; k++)
        {
            A g = dy[k];
            if (TRAINING == 1) g = g - mean_dy - (x[k] - mean) * proj;
            if (r + k * t.lanes < t.end) T.store(pcs.y, idx[k], T.fromAccum(g * scale));
        }
    }
}

// layer and RMS norm: ROW_LANES lanes share a row, and a workgroup takes WG_x / ROW_LANES rows
struct RowTile
{
    uint lane;
    uint row;
    uint begin; // the row's first element; rows past the end repeat the last
    bool live;
}

RowTile rowTile<T : ITorchVulkan>(uint group, uint lane, NormPushConstants<T> pcs)
{
    RowTile t;
    t.lane = lane % ROW_LANES;
    uint row = group * (WG_x / ROW_LANES) + lane / ROW_LANES;
    t.live = row < pcs.outer;
    t.row = min(row, pcs.outer - 1);
    t.begin = t.row * pcs.channels;
    return t;
}

void rowColumns<T : ITorchVulkan>(uint j, NormPushConstants<T> pcs, out uint cols[STEP])
{
    [ForceUnroll] for (uint k = 0; k < STEP; k++) cols[k] = min(j + k * ROW_LANES, pcs.channels - 1);
}

void loadRowStep<T : ITorchVulkan>(uint64_t address, uint begin, uint cols[STEP], out T.Accum values[STEP])
{
    [ForceUnroll] for (uint k = 0; k < STEP; k++) values[k] = T.load(address, begin + cols[k]).toAccum();
}

T.Accum rowSum<T : ITorchVulkan>(T.Accum v, uint lane, __ref T.Accum smem[NORM_SMEM_SIZE])
{
    GroupMemoryBarrierWithGroupSync();
    smem[lane] = v;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = ROW_LANES / 2; stride > 0; stride /= 2)
    {
        if (lane % ROW_LANES < stride) smem[lane] = smem[lane] + smem[lane + stride];
        GroupMemoryBarrierWithGroupSync();
    }
    return smem[lane - lane % ROW_LANES];
}

void rowForward<T : ITorchVulkan>(uint group, uint lane, __ref T.Accum smem[NORM_SMEM_SIZE], NormPushConstants<T> pcs)
{
    typealias A = T.Accum;
    RowTile t = rowTile<T>(group, lane, pcs);
    uint size = pcs.channels;
    A n = A.castFromU64(uint64_t(size));

    A mean = A.ext_zero();
    if (RMS == 0)
    {
        A sum = A.ext_zero();
        for (uint j = t.lane; j < size; j += ROW_LANES * STEP)
        {
            uint cols[STEP];
            A x[STEP];
            rowColumns<T>(j, pcs, cols);
            loadRowStep<T>(pcs.x, t.begin, cols, x);
            [ForceUnroll] for (uint k = 0; k < STEP; k++) sum = sum + (j + k * ROW_LANES < size ? x[k] : A.ext_zero());
        }
        mean = rowSum<T>(sum, lane, smem) / n;
    }

    A sq = A.ext_zero();
    for (uint j = t.lane; j < size; j += ROW_LANES * STEP)
    {
        uint cols[STEP];
        A x[STEP];
        rowColumns<T>(j, pcs, cols);
        loadRowStep<T>(pcs.x, t.begin, cols, x);
        [ForceUnroll] for (uint k = 0; k < STEP; k++)
        {
            A d = j + k * ROW_LANES < size ? x[k] - mean : A.ext_zero();
            sq = sq + d * d;
        }
    }
    A rstd = A.ext_rsqrt(rowSum<T>(sq, lane, smem) / n + A.fromPushScalar(pcs.eps));
    if (!t.live) return;

    if (t.lane == 0)
    {
        if (RMS == 0) storeStat<T>(pcs.mean, t.row, mean);
        storeStat<T>(pcs.rstd, t.row, rstd);
    }

    for (uint j = t.lane; j < size; j += ROW_LANES * STEP)
    {
        uint cols[STEP];
        A x[STEP];
        A weight[STEP];
        A bias[STEP];
        rowColumns<T>(j, pcs, cols);
        loadRowStep<T>(pcs.x, t.begin, cols, x);
        if (HAS_WEIGHT == 1) loadRowStep<T>(pcs.weight, 0, cols, weight);
        if (HAS_BIAS == 1) loadRowStep<T>(pcs.bias, 0, cols, bias);
        [ForceUnroll] for (uint k = 0; k < STEP; k++)
        {
            A v = (x[k] - mean) * rstd;
            if (HAS_WEIGHT == 1) v = v * weight[k];
            if (HAS_BIAS == 1) v = v + bias[k];
            if (j + k * ROW_LANES < size) T.store(pcs.y, t.begin + cols[k], T.fromAccum(v));
        }
    }
}

// a lane's next STEP gradients (times the weight) and normalised inputs
void loadRowGradients<T : ITorchVulkan>(uint j, RowTile t, T.Accum mean, T.Accum rstd, NormPushConstants<T> pcs,
    out uint cols[STEP], out T.Accum g[STEP], out T.Accum xhat[STEP])
{
    typealias A = T.Accum;
    A weight[STEP];
    rowColumns<T>(j, pcs, cols);
    loadRowStep<T>(pcs.dy, t.begin, cols, g);
    loadRowStep<T>(pcs.x, t.begin, cols, xhat);
    if (HAS_WEIGHT == 1) loadRowStep<T>(pcs.weight, 0, cols, weight);
    [ForceUnroll] for (uint k = 0; k < STEP; k++)
    {
        if (HAS_WEIGHT == 1) g[k] = g[k] * weight[k];
        xhat[k] = (xhat[k] - mean) * rstd;
    }
}

void rowBackwardInput<T : ITorchVulkan>(uint group, uint lane, __ref T.Accum smem[NORM_SMEM_SIZE], NormPushConstants<T> pcs)
{
    typealias A = T.Accum;
    RowTile t = rowTile<T>(group, lane, pcs);
    uint size = pcs.channels;
    A n = A.castFromU64(uint64_t(size));

    A mean = A.ext_zero();
    if (RMS == 0) mean = loadStat<T>(pcs.mean, t.row);
    A rstd = loadStat<T>(pcs.rstd, t.row);

    A sum_g = A.ext_zero();
    A sum_g_xhat = A.ext_zero();
    for (uint j = t.lane; j < size; j += ROW_LANES * STEP)
    {
        uint cols[STEP];
        A g[STEP];
        A xhat[STEP];
        loadRowGradients<T>(j, t, mean, rstd, pcs, cols, g, xhat);
        [ForceUnroll] for (uint k = 0; k < STEP; k++)
        {
            A gk = j + k * ROW_LANES < size ? g[k] : A.ext_zero();
            sum_g = sum_g + gk;
            sum_g_xhat = sum_g_xhat + gk * xhat[k];
        }
    }
    A mean_g = A.ext_zero();
    if (RMS == 0) mean_g = rowSum<T>(sum_g, lane, smem) / n;
    A mean_g_xhat = rowSum<T>(sum_g_xhat, lane, smem) / n;
    if (!t.live) return;

    for (uint j = t.lane; j < size; j += ROW_LANES * STEP)
    {
        uint cols[STEP];
        A g[STEP];
        A xhat[STEP];
        loadRowGradients<T>(j, t, mean, rstd, pcs, cols, g, xhat);
        [ForceUnroll] for (uint k = 0; k < STEP; k++)
        {
            if (j + k * ROW_LANES < size) T.store(pcs.y, t.begin + cols[k], T.fromAccum(rstd * (g[k] - mean_g - xhat[k] * mean_g_xhat)));
        }
    }
}

void storeRowParams<T : ITorchVulkan>(ColumnTile t, T.Accum sum_dy_xhat, T.Accum sum_dy, NormPushConstants<T> pcs)
{
    if (t.lane != 0 || t.col >= pcs.channels) return;
    if ((OUTPUTS & 2) != 0) T.store(pcs.grad_weight, t.col, T.fromAccum(sum_dy_xhat));
    if ((OUTPUTS & 4) != 0) T.store(pcs.grad_bias, t.col, T.fromAccum(sum_dy));
}

// with more than one chunk, the partial sums rowBackwardParamsSum adds up
void rowBackwardParams<T : ITorchVulkan>(uint group, uint lane, __ref T.Accum smem[NORM_SMEM_SIZE], NormPushConstants<T> pcs)
{
    typealias A = T.Accum;
    ColumnTile t = columnTile<T>(group, lane, pcs);
    A sum_dy = A.ext_zero();
    A sum_dy_xhat = A.ext_zero();
    for (uint r = t.begin + t.lane; r < t.end; r += t.lanes)
    {
        uint row = min(r, pcs.outer - 1);
        A mean = A.ext_zero();
        if (RMS == 0) mean = loadStat<T>(pcs.mean, row);
        A rstd = loadStat<T>(pcs.rstd, row);
        uint idx = row * pcs.channels + t.channel;
        A g = T.load(pcs.dy, idx).toAccum();
        sum_dy = sum_dy + g;
        sum_dy_xhat = sum_dy_xhat + g * (T.load(pcs.x, idx).toAccum() - mean) * rstd;
    }

    if (pcs.chunks > 1)
    {
        storePartials<T>(t, sum_dy_xhat, sum_dy, lane, smem, pcs);
        return;
    }
    sum_dy_xhat = columnSum<T>(sum_dy_xhat, lane, smem);
    sum_dy = columnSum<T>(sum_dy, lane, smem);
    storeRowParams<T>(t, sum_dy_xhat, sum_dy, pcs);
}

void rowBackwardParamsSum<T : ITorchVulkan>(uint group, uint lane, __ref T.Accum smem[NORM_SMEM_SIZE], NormPushConstants<T> pcs)
{
    ColumnTile t = columnTile<T>(group, lane, pcs);
    T.Accum sum_dy_xhat, sum_dy;
    loadPartials<T>(t, sum_dy_xhat, sum_dy, lane, smem, pcs);
    storeRowParams<T>(t, sum_dy_xhat, sum_dy, pcs);
}

public void dispatchNorm<T : ITorchVulkan>(uint group, uint lane, __ref T.Accum smem[NORM_SMEM_SIZE], NormPushConstants<T> pcs)
{
    switch (MODE)
    {
    case 0: batchForward<T>(group, lane, smem, pcs); break;
    case 1: batchBackward<T>(group, lane, smem, pcs); break;
    case 2: rowForward<T>(group, lane, smem, pcs); break;
    case 3: rowBackwardInput<T>(group, lane, smem, pcs); break;
    case 4: rowBackwardParams<T>(group, lane, smem, pcs); break;
    case 5: columnForwardStats<T>(group, lane, smem, pcs); break;
    case 6: columnForward<T>(group, lane, smem, pcs); break;
    case 7: columnBackwardSums<T>(group, lane, smem, pcs); break;
    case 8: columnBackward<T>(group, lane, smem, pcs); break;
    case 9: rowBackwardParamsSum<T>(group, lane, smem, pcs); break;
    default: break;
    }
}

[shader("compute")]
[numthreads(WG_x, 1, 1)]
void norm_main<T : ITorchVulkan>(
    uint3 group_id : SV_GroupID,
    uint3 group_thread_id : SV_GroupThreadID,
    uniform NormPushConstants<T> pcs)
{
    static groupshared T.Accum smem[NORM_SMEM_SIZE];
    dispatchNorm<T>(flat_group(group_id), group_thread_id.x, smem, pcs);
}
