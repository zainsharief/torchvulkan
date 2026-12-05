module transpose_copy;

// A strided copy that swaps the unit-stride dimension (out[i0, i1] = in[i0, i1] where
// the output is contiguous along i0 and the input along i1), such as
// weight.t().contiguous(). The generic copy reads such a source one element per
// lane at a large stride, so every lane of a wave touches its own cache line.
// Here a workgroup moves a 64 x 64 tile through shared memory: it reads rows of
// the tile along the input's contiguous dimension and writes them along the
// output's, so both sides are coalesced. A third dimension is the grid's z.

static const uint TILE = 64;
static const uint WG_X = 64;
static const uint WG_Y = 4;

struct TransposeCopyPushConstants
{
    uint64_t tensor_in;
    uint64_t tensor_out;
    uint n0;         // size of the output's unit-stride dimension
    uint n1;         // size of the input's unit-stride dimension
    uint in_stride0;
    uint out_stride1;
    uint in_stride2;
    uint out_stride2;
}

[shader("compute")]
[numthreads(WG_X, WG_Y, 1)]
void transpose_copy_main<T>(
    uint3 li : SV_GroupThreadID,
    uint3 wg : SV_GroupID,
    uniform TransposeCopyPushConstants pcs)
{
    // one element of padding per row keeps the column reads off a single bank
    static groupshared T tile[TILE][TILE + 1];

    T* src = (T*)pcs.tensor_in;
    T* dst = (T*)pcs.tensor_out;
    uint base0 = wg.x * TILE;
    uint base1 = wg.y * TILE;
    uint in_batch = wg.z * pcs.in_stride2;
    uint out_batch = wg.z * pcs.out_stride2;

    // lanes run along i1, the input's contiguous dimension
    uint i1 = base1 + li.x;
    [unroll] for (uint r = 0; r < TILE / WG_Y; ++r)
    {
        uint row = li.y + r * WG_Y;
        uint i0 = base0 + row;
        if (i0 < pcs.n0 && i1 < pcs.n1) tile[row][li.x] = src[in_batch + i0 * pcs.in_stride0 + i1];
    }

    GroupMemoryBarrierWithGroupSync();

    // lanes run along i0, the output's contiguous dimension
    uint i0 = base0 + li.x;
    [unroll] for (uint r = 0; r < TILE / WG_Y; ++r)
    {
        uint col = li.y + r * WG_Y;
        uint j1 = base1 + col;
        if (i0 < pcs.n0 && j1 < pcs.n1) dst[out_batch + i0 + j1 * pcs.out_stride1] = tile[li.x][col];
    }
}
