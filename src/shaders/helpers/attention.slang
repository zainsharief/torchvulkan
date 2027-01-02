module attention;

__exported import core.dtype;
__exported import core.philox;

// metadata holds what forwardExtras reads, only when there is a bias or dropout
public struct AttentionPushConstants
{
    public uint64_t q;
    public uint64_t k;
    public uint64_t v;
    public uint64_t bias;
    public uint64_t out;
    public uint64_t lse;
    public uint64_t metadata;
    public uint q_batch;
    public uint q_head;
    public uint q_row;
    public uint k_batch;
    public uint k_head;
    public uint k_row;
    public uint v_batch;
    public uint v_head;
    public uint v_row;
    public uint out_batch;
    public uint out_head;
    public uint out_row;
    public uint L;
    public uint S;
    public uint heads;
    public float scale;
}

// metadata holds the strides, which backwardStrides reads
public struct AttentionBackwardPushConstants
{
    public uint64_t q;
    public uint64_t k;
    public uint64_t v;
    public uint64_t bias;
    public uint64_t grad_out;
    public uint64_t out;
    public uint64_t lse;
    public uint64_t delta; // the coop Q pass writes it, for the KV pass after it
    public uint64_t grad_a;
    public uint64_t grad_b;
    public uint64_t metadata;
    public uint64_t seed;
    public uint64_t offset;
    public uint L;
    public uint S;
    public uint heads;
    public float scale;
    public uint keep;
    public float keep_scale;
}

// a bit for each of the 8 scores from key (a multiple of 8) that dropout keeps; stream is (batch * heads + head) * L + row
public uint keptKeys(uint64_t seed, uint64_t offset, uint stream, uint key, uint keep)
{
    var draw = Philox(seed, offset, stream, key / 8);
    uint4 bits = draw.next<7>();
    uint4 kept = select((bits & 0xffff) < keep, uint4(1, 2, 4, 8), uint4(0)) | select((bits >> 16) < keep, uint4(16, 32, 64, 128), uint4(0));
    return kept.x | kept.y | kept.z | kept.w;
}

public bool isKept(uint kept, uint i) { return ((kept >> i) & 1) != 0; }

// a probability in the dtype the product reads it in, by the driver's own conversion: rounding as halfFromFloat does costs
// a tenth of the kernel. Where that truncates, the row sums and the backward's probabilities are low alike, which cancels
public interface IProbability
{
    public associatedtype From;
    public static This fromExp(From p);
}

public extension half : IProbability
{
    public typealias From = float;
    public static half fromExp(float p) { return half(p); }
}

public extension BFloat16 : IProbability
{
    public typealias From = float;
    public static BFloat16 fromExp(float p) { return BFloat16.fromAccum(p); }
}

public extension float : IProbability
{
    public typealias From = float;
    public static float fromExp(float p) { return p; }
}

public extension double : IProbability
{
    public typealias From = double;
    public static double fromExp(double p) { return p; }
}

// the lowest finite value rather than -inf, which fast math may not keep
public A maskedScore<A : ITorchVulkan>() { return A.ext_lowest(); }

public A positiveInfinity<A : ITorchVulkan>() { return A.castFromF32(asfloat(0x7f800000u)); }

public T.Accum biasAt<T : ITorchVulkan>(uint64_t address, uint b, uint h, uint row, uint key, uint L, uint S, uint4 strides)
{
    T* bias = (T*)address;
    uint r = min(row, L - 1);
    uint c = min(key, S - 1);
    return bias[b * strides.x + h * strides.y + r * strides.z + c * strides.w].toAccum();
}

public T.Accum score<T : ITorchVulkan>(T.Accum dot, T.Accum scale, bool has_bias, T.Accum bias)
{
    typealias A = T.Accum;
    A s = dot * scale;
    if (has_bias) s = s + bias;
    return A.ext_max(s, maskedScore<A>());
}

struct ForwardMetadata
{
    uint64_t random;
    uint64_t settings;
}

public struct ForwardExtras
{
    public uint4 bias_strides;
    public uint64_t seed, offset;
    public uint keep;
    public float keep_scale;
}

// pass used = false without a bias or dropout: there is no metadata then
public ForwardExtras forwardExtras(uint64_t metadata, bool used)
{
    ForwardExtras r = {};
    if (!used) return r;
    ForwardMetadata m = *(ForwardMetadata*)metadata;
    uint64_t* random = (uint64_t*)m.random;
    uint* settings = (uint*)m.settings;
    r.seed = random[0];
    r.offset = random[1];
    r.bias_strides = uint4(settings[0], settings[1], settings[2], settings[3]);
    r.keep = settings[4];
    r.keep_scale = asfloat(settings[5]);
    return r;
}

struct BackwardMetadata
{
    uint64_t strides;
}

uint3 stridesOf(uint* strides, uint tensor) { return uint3(strides[3 * tensor], strides[3 * tensor + 1], strides[3 * tensor + 2]); }

public struct BackwardStrides
{
    public uint3 q, k, v, grad_out, out, grad_a, grad_b;
    public uint4 bias;
}

public BackwardStrides backwardStrides(uint64_t metadata)
{
    uint* s = (uint*)(*(BackwardMetadata*)metadata).strides;
    BackwardStrides r;
    r.q = stridesOf(s, 0);
    r.k = stridesOf(s, 1);
    r.v = stridesOf(s, 2);
    r.grad_out = stridesOf(s, 3);
    r.out = stridesOf(s, 4);
    r.grad_a = stridesOf(s, 5);
    r.grad_b = stridesOf(s, 6);
    r.bias = uint4(s[21], s[22], s[23], s[24]);
    return r;
}

// under a causal mask the last rows see the most keys, so their workgroups start first
public uint firstRow(uint x, uint rows, uint L, bool causal)
{
    return causal ? ((L + rows - 1) / rows - 1 - x) * rows : x * rows;
}
