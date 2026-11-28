module unpack_int4;

__exported import core.dtype;
import core.indexing;

[[vk::constant_id(0)]] public const uint WG_x = 256;

// torchvulkan::unpack_int4: packed two's-complement int4 codes, two per byte (element 2j in the low nibble of byte j,
// 2j + 1 in the high one), sign-extended to int8. Each thread reads four packed bytes as a word and writes eight codes.
struct UnpackInt4PushConstants
{
    uint64_t packed;
    uint64_t out;
    uint words; // packed bytes / 4
}

int8_t low(uint b) { return int8_t(int(b << 28) >> 28); }
int8_t high(uint b) { return int8_t(int(b << 24) >> 28); }

[shader("compute")]
[numthreads(WG_x, 1, 1)]
void unpack_int4_main<T : ITorchVulkan>(
    uint3 group_id : SV_GroupID,
    uint3 group_thread_id : SV_GroupThreadID,
    uniform UnpackInt4PushConstants p)
{
    uint i = flat_group(group_id) * WG_x + group_thread_id.x;
    if (i >= p.words) return;
    uint w = ((uint*)p.packed)[i];
    int8_t* o = ((int8_t*)p.out) + uint64_t(i) * 8;
    for (uint k = 0; k < 4; k++)
    {
        uint b = (w >> (8 * k)) & 0xFF;
        o[2 * k] = low(b);
        o[2 * k + 1] = high(b);
    }
}
