implementing dtype;

public extension double : ITorchVulkan
{
    public static double load(uint64_t address, uint64_t index) { return ((double*)address)[index]; }
    public static void store(uint64_t address, uint64_t index, double value) { ((double*)address)[index] = value; }
    public static void storeVec<let N : int>(uint64_t address, uint64_t index, double values[N], uint count)
    {
        [ForceUnroll] for (int k = 0; k < N; k++) if (uint(k) < count) ((double*)address)[index + uint64_t(k)] = values[k];
    }

    public typealias Accum = double;
    public double toAccum() { return this; }
    public static double fromAccum(double v) { return v; }
    public static double fromAccumExact(double v) { return v; }
    public typealias PushScalar = double;
    public static double fromPushScalar(double v) { return v; }

    public typealias Wide = double;
    public double widen() { return this; }
    public static double castFromI64(int64_t v) { return double(v); }
    public static double castFromU64(uint64_t v) { return double(v); }
    public static double castFromF32(float v) { return double(v); }
    public static double castFromF64(double v) { return v; }
    public static double castFromEmulatedF64(Float64Emulated v) { return bit_cast<double>(v.bits()); }
}

/*
float64 on devices without shaderFloat64, built like EmulatedFloat: a value is kept decoded (sign, exponent,
53-bit significand) and already rounded to binary64, loads decode it once and stores encode it once, and every
op computes in integers and rounds its result to nearest even, as native float64 does. Add, subtract, multiply,
divide, sqrt, fmod and the conversions are correctly rounded, so they match the CPU bit for bit. The ops native
float64 computes in float32 (exp, log, sin, ...) compute in float32 here too, so they match native float64.

No Float64 type reaches the SPIR-V: a double travels as its 8 bytes in a uint64_t.

The arithmetic is [noinline]: inlined, the largest kernels hold hundreds of copies and twice the SPIR-V. fromI64 is not:
it takes loop counters, and SPIRV-Cross moves a pure call past its counter's update.
*/

static const uint64_t F64_SIGN = 0x8000000000000000ull;
static const uint64_t F64_FRAC = 0x000FFFFFFFFFFFFFull;
static const uint64_t F64_INF = 0x7FF0000000000000ull;
static const uint64_t F64_QUIET = 0x0008000000000000ull;
static const uint64_t F64_ONE53 = 0x0010000000000000ull;  // a significand's leading one, at bit 52
// the exponent of zero, and of infinity and NaN: below and above every finite value's
static const int F64_EXP_ZERO = -0x10000;
static const int F64_EXP_SPECIAL = 0x10000;

// Slang turns ?:, && and || into branches; the arithmetic's common path uses select, & and | to stay straight-line
uint leadingZeros64(uint64_t x)
{
    uint hi = uint(x >> 32);
    uint lo = uint(x);
    return select(hi != 0, 31 - uint(firstbithigh(hi)), select(lo != 0, 63 - uint(firstbithigh(lo)), 64u));
}

public struct Float64Emulated : IArithmetic
{
    // a finite nonzero value is sig * 2^exponent with sig's leading one at bit 52; zero has exponent F64_EXP_ZERO and sig 0;
    // infinity and NaN have exponent F64_EXP_SPECIAL, and sig holds a NaN's fraction (0 for infinity)
    public uint64_t sig;
    public int exponent;
    public bool negative;

    // exact: 32 bits fit the significand
    public __init(int v)
    {
        uint m = uint(select(v < 0, -v, v));
        uint shift = 31 - uint(firstbithigh(m | 1u));
        sig = uint64_t(m << shift) << 21;
        exponent = select(m == 0, F64_EXP_ZERO, -21 - int(shift));
        negative = v < 0;
    }
    // exact: a float32 literal, as Slang reads one, or a float32 value
    public __init(float v)
    {
        Float64Emulated r = fromF32(v);
        sig = r.sig;
        exponent = r.exponent;
        negative = r.negative;
    }

    public __init(Float64Emulated v)
    {
        sig = v.sig;
        exponent = v.exponent;
        negative = v.negative;
    }

    public static Float64Emulated make(bool negative, int exponent, uint64_t sig)
    {
        Float64Emulated r;
        r.negative = negative;
        r.exponent = exponent;
        r.sig = sig;
        return r;
    }
    public static Float64Emulated zero(bool negative) { return make(negative, F64_EXP_ZERO, 0); }
    public static Float64Emulated infinity(bool negative) { return make(negative, F64_EXP_SPECIAL, 0); }
    public static Float64Emulated nan() { return make(false, F64_EXP_SPECIAL, F64_QUIET); }

    public bool isFinite() { return exponent != F64_EXP_SPECIAL; }
    public bool isZero() { return exponent == F64_EXP_ZERO; }
    public bool isNaN() { return (exponent == F64_EXP_SPECIAL) & (sig != 0); }
    public bool isInf() { return (exponent == F64_EXP_SPECIAL) & (sig == 0); }
    // finite and nonzero: the one test the arithmetic's common path takes
    public bool isNormalized() { return uint(exponent + 0x8000) < 0x10000u; }
    // a NaN operand's result: that NaN, quieted
    public Float64Emulated quieted() { return make(negative, F64_EXP_SPECIAL, sig | F64_QUIET); }

    public static Float64Emulated fromBits(uint64_t b)
    {
        bool negative = (b & F64_SIGN) != 0;
        int e = int(uint(b >> 52) & 0x7FFu);
        uint64_t f = b & F64_FRAC;
        // a subnormal, normalized; zero shifts by 53 and stays 0
        uint shift = leadingZeros64(f) - 11;
        uint64_t sig = select(e == 0, f << shift, f | F64_ONE53);
        int exponent = select(e == 0, select(f == 0, F64_EXP_ZERO, -1074 - int(shift)), e - 1075);
        return make(negative, select(e == 0x7FF, F64_EXP_SPECIAL, exponent), select(e == 0x7FF, f, sig));
    }

    public uint64_t bits()
    {
        uint64_t s = negative ? F64_SIGN : 0ull;
        if (exponent == F64_EXP_ZERO) return s;
        if (exponent == F64_EXP_SPECIAL) return s | F64_INF | (sig & F64_FRAC);
        int biased = exponent + 1075;
        if (biased >= 1) return s | (uint64_t(uint(biased)) << 52) | (sig & F64_FRAC);
        return s | (sig >> uint(1 - biased));  // a subnormal: rounding left its low bits zero
    }

    // sign * (sig + sticky) * 2^exp2 for any nonzero sig, rounded to binary64 (to nearest, ties to even)
    public static Float64Emulated rounded(bool negative, int exp2, uint64_t sig, bool sticky)
    {
        uint lz = leadingZeros64(sig);
        return roundedTop(negative, exp2 - int(lz), sig << lz, sticky);
    }

    // rounded, for a sig whose leading one is at bit 63
    static Float64Emulated roundedTop(bool negative, int exp2, uint64_t sig, bool sticky)
    {
        // sig's leading one is worth 2^lead
        int lead = exp2 + 63;
        if (uint(lead + 1022) > 2044u) return roundedEdge(negative, lead, sig, sticky);
        return roundedNormal(negative, exp2, sig, sticky);
    }

    // roundedTop, for a result known to be inside the normal range
    static Float64Emulated roundedNormal(bool negative, int exp2, uint64_t sig, bool sticky)
    {
        uint64_t kept = roundedBits(sig, sticky);
        // rounding up 1.1...1 carries into bit 53
        uint carry = uint(kept >> 53);
        return make(negative, exp2 + 11 + int(carry), kept >> carry);
    }

    // sig without its low 11 bits, rounded to nearest even
    static uint64_t roundedBits(uint64_t sig, bool sticky)
    {
        uint64_t kept = sig >> 11;
        bool guard = ((sig >> 10) & 1) != 0;
        bool rest = sticky | ((sig & 0x3FFull) != 0);
        return kept + select(guard & (rest | ((kept & 1) != 0)), 1ull, 0ull);
    }

    // a result in the largest binade, which can round up to infinity, or outside the normal range. Every op holds a copy
    // once a driver inlines it, so it is kept short
    [noinline]
    static Float64Emulated roundedEdge(bool negative, int lead, uint64_t sig, bool sticky)
    {
        // below the smallest normal fewer than 53 bits are kept: the smallest subnormal is 2^-1074
        uint drop = uint(max(-1022 - lead, 0));
        uint shift = min(drop, 63u);
        uint64_t kept = roundedBits(sig >> shift, sticky | ((sig & ((1ull << shift) - 1)) != 0));
        uint lz = leadingZeros64(kept);
        int exponent = lead + int(drop) - 41 - int(lz);
        bool isInfinite = exponent > 971;
        bool isZero = kept == 0;
        return make(negative, select(isInfinite, F64_EXP_SPECIAL, select(isZero, F64_EXP_ZERO, exponent)),
                    select(isInfinite | isZero, 0ull, (kept << (lz & 63)) >> 11));
    }

    public static Float64Emulated fromI64(int64_t v)
    {
        if (v == 0) return zero(false);
        bool negative = v < 0;
        uint64_t m = negative ? uint64_t(0) - uint64_t(v) : uint64_t(v);
        uint lz = leadingZeros64(m);
        return roundedNormal(negative, -int(lz), m << lz, false);
    }

    public static Float64Emulated fromU64(uint64_t v)
    {
        uint lz = leadingZeros64(v);
        return v == 0 ? zero(false) : roundedNormal(false, -int(lz), v << (lz & 63), false);
    }

    [noinline]
    public static Float64Emulated fromF32(float f)
    {
        uint x = asuint(f);
        bool negative = (x >> 31) != 0;
        uint e = (x >> 23) & 0xFFu;
        uint m = x & 0x7FFFFFu;
        if (e == 0xFF) return make(negative, F64_EXP_SPECIAL, m != 0 ? (uint64_t(m) << 29) | F64_QUIET : 0ull);
        if (e != 0) return make(negative, int(e) - 179, (uint64_t(m | 0x800000u)) << 29);
        if (m == 0) return zero(negative);
        uint shift = 23 - uint(firstbithigh(m));
        return make(negative, -149 - int(shift) - 29, uint64_t(m << shift) << 29);
    }

    // to nearest even, as the native conversion
    [noinline]
    public float toF32()
    {
        uint s = negative ? 0x80000000u : 0u;
        if (exponent == F64_EXP_ZERO) return asfloat(s);
        if (exponent == F64_EXP_SPECIAL) return asfloat(s | 0x7F800000u | (sig != 0 ? 0x400000u | uint(sig >> 29) : 0u));
        int lead = exponent + 52;
        if (lead > 127) return asfloat(s | 0x7F800000u);
        uint drop = 29;
        if (lead < -126)
        {
            drop += uint(-126 - lead);
            if (drop > 53) return asfloat(s);  // below half the smallest subnormal
        }
        uint kept = uint(sig >> drop);
        bool guard = ((sig >> (drop - 1)) & 1) != 0;
        bool rest = (sig & ((1ull << (drop - 1)) - 1)) != 0;
        if (guard && (rest || (kept & 1) != 0)) kept += 1;
        if (lead < -126) return asfloat(s | kept);  // a subnormal, or rounded up to the smallest normal
        if (kept == 0x1000000u)
        {
            kept = 0x800000u;
            lead += 1;
            if (lead > 127) return asfloat(s | 0x7F800000u);
        }
        return asfloat(s | (uint(lead + 127) << 23) | (kept & 0x7FFFFFu));
    }

    // toward zero; NaN is 0 and out of range saturates
    public int64_t toI64()
    {
        if (exponent == F64_EXP_ZERO || isNaN()) return 0;
        if (exponent == F64_EXP_SPECIAL || exponent + 52 >= 63) return negative ? int64_t(F64_SIGN) : int64_t(~F64_SIGN);
        uint64_t mag = exponent >= 0 ? sig << uint(exponent) : (exponent <= -53 ? 0ull : sig >> uint(-exponent));
        return negative ? -int64_t(mag) : int64_t(mag);
    }

    // as toI64 below 2^63 (so negative values wrap, as through int64), saturating at 2^64
    public uint64_t toU64()
    {
        if (exponent == F64_EXP_ZERO || isNaN()) return 0;
        if (negative || exponent + 52 < 63) return uint64_t(toI64());
        if (exponent + 52 >= 64) return 0xFFFFFFFFFFFFFFFFull;  // 2^64 and up, infinity included
        return sig << 11;  // [2^63, 2^64)
    }

    [noinline]
    public Float64Emulated add(Float64Emulated o)
    {
        if (!isNormalized() | !o.isNormalized()) return addSpecial(this, o);
        // a has the larger magnitude
        bool swap = (o.exponent > exponent) | ((o.exponent == exponent) & (o.sig > sig));
        int exponentA = select(swap, o.exponent, exponent);
        int exponentB = select(swap, exponent, o.exponent);
        bool negativeA = select(swap, o.negative, negative);
        // 10 spare bits below each significand; what b loses to the alignment is jammed into its lowest bit
        uint64_t sa = select(swap, o.sig, sig) << 10;
        uint64_t sb = select(swap, sig, o.sig) << 10;
        // sb is below 2^63, so a shift of 63 leaves the same 1 as any larger one
        uint shift = min(uint(exponentA - exponentB), 63u);
        sb = (sb >> shift) | select((sb & ((1ull << shift) - 1)) != 0, 1ull, 0ull);
        uint64_t sum = select(negative == o.negative, sa + sb, sa - sb);
        if (sum == 0) return zero(false);  // x - x is +0
        return rounded(negativeA, exponentA - 10, sum, false);
    }

    [noinline]
    static Float64Emulated addSpecial(Float64Emulated a, Float64Emulated b)
    {
        // NaN, then infinity, then a finite value, then zero wins, and a on a tie
        bool takeB = !a.isNaN() & (b.isNaN() | (b.exponent > a.exponent));
        int exponent = select(takeB, b.exponent, a.exponent);
        uint64_t sig = select(takeB, b.sig, a.sig);
        bool negative = select(takeB, b.negative, a.negative);
        negative &= (exponent != F64_EXP_ZERO) | b.negative;  // -0 only from -0 + -0
        bool invalid = a.isInf() & b.isInf() & (a.negative != b.negative);  // inf - inf
        bool isNaN = invalid | ((exponent == F64_EXP_SPECIAL) & (sig != 0));
        return make(negative & !invalid, exponent, sig | select(isNaN, F64_QUIET, 0ull));
    }

    public Float64Emulated sub(Float64Emulated o) { return add(o.isNaN() ? o : o.neg()); }

    [noinline]
    public Float64Emulated mul(Float64Emulated o)
    {
        if (!isNormalized() | !o.isNormalized()) return mulSpecial(this, o);
        // the 106-bit product from 32-bit halves
        uint64_t a0 = sig & 0xFFFFFFFFull, a1 = sig >> 32;
        uint64_t b0 = o.sig & 0xFFFFFFFFull, b1 = o.sig >> 32;
        uint64_t mid = a0 * b1 + a1 * b0;  // both terms are below 2^53, so the sum can't overflow
        uint64_t lo = a0 * b0;
        uint64_t hi = a1 * b1 + (mid >> 32);
        uint64_t lo2 = lo + (mid << 32);
        hi += select(lo2 < lo, 1ull, 0ull);
        // its top 64 bits, the rest as sticky; the product of two significands has its leading one at bit 63 or 62
        uint64_t top = (hi << 22) | (lo2 >> 42);
        bool sticky = (lo2 & ((1ull << 42) - 1)) != 0;
        uint low = uint(top >> 63) ^ 1u;
        return roundedTop(negative != o.negative, exponent + o.exponent + 42 - int(low), top << low, sticky);
    }

    [noinline]
    static Float64Emulated mulSpecial(Float64Emulated a, Float64Emulated b)
    {
        bool nanA = a.isNaN();
        bool isNaN = nanA | b.isNaN();
        bool isInfinite = a.isInf() | b.isInf();
        bool invalid = !isNaN & isInfinite & (a.isZero() | b.isZero());  // inf * 0
        bool negative = select(isNaN, select(nanA, a.negative, b.negative), (a.negative != b.negative) & !invalid);
        uint64_t sig = select(isNaN, select(nanA, a.sig, b.sig), 0ull) | select(isNaN | invalid, F64_QUIET, 0ull);
        return make(negative, select(isNaN | isInfinite, F64_EXP_SPECIAL, F64_EXP_ZERO), sig);
    }

    [noinline]
    public Float64Emulated div(Float64Emulated o)
    {
        bool negative = this.negative != o.negative;
        if (!isNormalized() || !o.isNormalized())
        {
            if (isNaN()) return quieted();
            if (o.isNaN()) return o.quieted();
            if (isInf()) return o.isInf() ? nan() : infinity(negative);
            if (o.isInf()) return zero(negative);
            if (o.isZero()) return isZero() ? nan() : infinity(negative);
            return zero(negative);
        }
        // sig / o.sig is in (1/2, 2): its quotient bits from 2^0 down to 2^-57, 19 at a time
        uint64_t b = o.sig;
        uint64_t q = select(sig >= b, 1ull, 0ull);
        uint64_t rem = select(sig >= b, sig - b, sig);
        float inverse = 1.0 / float(uint(b >> 21));
        [ForceUnroll] for (int i = 0; i < 3; i++) q = (q << 19) | quotientStep(rem, b, inverse, 19);
        return rounded(negative, exponent - o.exponent - 57, q, rem != 0);
    }

    // the next k (at most 19) bits of rem / b, leaving their remainder. The float32 estimate is off by at most one; the
    // remainder it leaves wraps modulo 2^64 but fits in a signed 64-bit integer, and says which way
    [ForceInline]
    static uint quotientStep(inout uint64_t rem, uint64_t b, float inverse, uint k)
    {
        uint d = uint(float(uint(rem >> 21)) * asfloat((127 + k) << 23) * inverse);
        uint64_t t = (rem << k) - uint64_t(d) * b;
        bool under = (t >> 63) != 0;
        bool over = !under & (t >= b);
        rem = t + select(under, b, 0ull) - select(over, b, 0ull);
        return d - select(under, 1u, 0u) + select(over, 1u, 0u);
    }

    [noinline]
    public Float64Emulated squareRoot()
    {
        if (isNaN()) return quieted();
        if (isZero()) return this;  // sqrt(-0) is -0
        if (negative) return nan();
        if (isInf()) return this;
        uint64_t s = sig;
        int e = exponent;
        if ((e & 1) != 0)
        {
            s <<= 1;
            e -= 1;
        }
        // isqrt(s * 2^54), a 54-bit root: 16 bits from a float32 estimate of the top 32 radicand bits, then 14, 16 and 8
        // more as long division takes them, from the remainder and the radicand's next bits
        uint top = uint(s >> 22);
        uint64_t root = uint64_t(uint(sqrt(float(top))));
        int64_t rem0 = int64_t(top) - int64_t(root * root);
        // the estimate is off by at most one
        bool under = rem0 < 0;
        root -= select(under, 1ull, 0ull);
        rem0 += select(under, int64_t(2 * root + 1), 0ll);
        bool over = rem0 > int64_t(2 * root);
        root += select(over, 1ull, 0ull);
        rem0 -= select(over, int64_t(2 * root - 1), 0ll);
        uint64_t rem = uint64_t(rem0);
        sqrtStep(root, rem, 14, (s & 0x3FFFFFull) << 6);
        sqrtStep(root, rem, 16, 0);
        sqrtStep(root, rem, 8, 0);
        return rounded(false, (e - 54) / 2, root, rem != 0);
    }

    // k more root bits: rem stays below 2^(63 - 2k), so the step's products fit, and the float32 estimate of the k bits
    // is within 0.25 of the exact value, so off by at most one after rounding down
    [ForceInline]
    static void sqrtStep(inout uint64_t root, inout uint64_t rem, uint k, uint64_t next)
    {
        uint64_t x = (rem << (2 * k)) | next;
        uint64_t t = root << k;
        uint64_t d = uint64_t(uint(float(x) / float(2 * t)));
        // wraps below zero when d is one too many
        uint64_t r = x - d * (2 * t + d);
        bool under = (r >> 63) != 0;
        d -= select(under, 1ull, 0ull);
        r += select(under, 2 * (t + d) + 1, 0ull);
        bool over = !under & (r > 2 * (t + d));
        r -= select(over, 2 * (t + d) + 1, 0ull);
        d += select(over, 1ull, 0ull);
        root = t + d;
        rem = r;
    }

    // the remainder of a / b with a's sign, exact: long division, 19 quotient bits at a time
    [noinline]
    public Float64Emulated mod(Float64Emulated o)
    {
        if (isNaN() || o.isNaN() || isInf() || o.isZero()) return nan();
        if (o.isInf() || isZero()) return this;
        if (exponent < o.exponent || (exponent == o.exponent && sig < o.sig)) return this;
        uint64_t r = sig >= o.sig ? sig - o.sig : sig;
        float inverse = 1.0 / float(uint(o.sig >> 21));
        [loop] for (int left = exponent - o.exponent; left > 0; left -= 19) quotientStep(r, o.sig, inverse, uint(min(left, 19)));
        if (r == 0) return zero(negative);
        return rounded(negative, o.exponent, r, false);
    }

    public Float64Emulated neg() { return make(!negative, exponent, sig); }
    public Float64Emulated absolute() { return make(false, exponent, sig); }

    // magnitudes order like (exponent, sig), zero and infinity included
    static bool magnitudeLess(Float64Emulated a, Float64Emulated b) { return a.exponent < b.exponent || (a.exponent == b.exponent && a.sig < b.sig); }

    public bool lessThan(Float64Emulated o)
    {
        if (isNaN() || o.isNaN() || (isZero() && o.isZero())) return false;
        if (negative != o.negative) return negative;
        return negative ? magnitudeLess(o, this) : magnitudeLess(this, o);
    }

    public bool equals(Float64Emulated o)
    {
        if (isNaN() || o.isNaN()) return false;
        if (isZero() && o.isZero()) return true;
        return negative == o.negative && exponent == o.exponent && sig == o.sig;
    }

    public bool lessThanOrEquals(Float64Emulated o) { return lessThan(o) || equals(o); }

    public Float64Emulated truncated()
    {
        if (!isNormalized() || exponent >= 0) return this;  // already whole, zero, inf or NaN
        if (exponent <= -53) return zero(negative);
        return make(negative, exponent, sig & ~((1ull << uint(-exponent)) - 1));
    }

    public Float64Emulated floored()
    {
        Float64Emulated t = truncated();
        if (t.equals(this) || !negative || !isNormalized()) return t;
        return t.sub(Float64Emulated(1));
    }

    public Float64Emulated ceiled()
    {
        Float64Emulated t = truncated();
        if (t.equals(this) || negative || !isNormalized()) return t;
        return t.add(Float64Emulated(1));
    }

    // x - floor(x), as HLSL's frac
    public Float64Emulated fractional() { return sub(floored()); }

    // to the nearest whole number, ties to even, keeping the sign of zero (the CPU's nearbyint)
    public Float64Emulated roundedEven()
    {
        if (!isNormalized() || exponent >= 0) return this;
        if (exponent < -53) return zero(negative);  // below one half
        uint shift = uint(-exponent);
        uint64_t q = sig >> shift;
        uint64_t rest = sig & ((1ull << shift) - 1);
        uint64_t half = 1ull << (shift - 1);
        if (rest > half || (rest == half && (q & 1) != 0)) q += 1;
        if (q == 0) return zero(negative);
        return rounded(negative, 0, q, false);
    }

    // max and min order -0 below +0, as IEEE 754's maximum and minimum
    public static Float64Emulated larger(Float64Emulated a, Float64Emulated b)
    {
        if (a.isZero() && b.isZero()) return zero(a.negative && b.negative);
        return (a < b) ? b : a;
    }
    public static Float64Emulated smaller(Float64Emulated a, Float64Emulated b)
    {
        if (a.isZero() && b.isZero()) return zero(a.negative || b.negative);
        return (b < a) ? b : a;
    }
}

public extension Float64Emulated : ICastWide
{
    public D narrow<D : ICastable>() { return D.castFromEmulatedF64(this); }
}

public extension Float64Emulated : ITorchVulkan
{
    // a double's 8 bytes, as a uint64_t
    public static Float64Emulated load(uint64_t address, uint64_t index) { return fromBits(((uint64_t*)address)[index]); }
    public static void store(uint64_t address, uint64_t index, Float64Emulated value) { ((uint64_t*)address)[index] = value.bits(); }
    public static void storeVec<let N : int>(uint64_t address, uint64_t index, Float64Emulated values[N], uint count)
    {
        [ForceUnroll] for (int k = 0; k < N; k++) if (uint(k) < count) ((uint64_t*)address)[index + uint64_t(k)] = values[k].bits();
    }

    // accumulates in float64, rounding after each op, as native float64 does
    public typealias Accum = Float64Emulated;
    public Float64Emulated toAccum() { return this; }
    public static Float64Emulated fromAccum(Float64Emulated v) { return v; }
    public static Float64Emulated fromAccumExact(Float64Emulated v) { return v; }
    // the host pushes a double's 8 bytes
    public typealias PushScalar = uint64_t;
    public static Float64Emulated fromPushScalar(uint64_t v) { return fromBits(v); }

    public typealias Wide = Float64Emulated;
    public Float64Emulated widen() { return this; }
    public static Float64Emulated castFromI64(int64_t v) { return fromI64(v); }
    public static Float64Emulated castFromU64(uint64_t v) { return fromU64(v); }
    public static Float64Emulated castFromF32(float v) { return fromF32(v); }
    public static Float64Emulated castFromF64(double v) { return fromBits(bit_cast<uint64_t>(v)); }
    public static Float64Emulated castFromEmulatedF64(Float64Emulated v) { return v; }
}

Float64Emulated f64Const(uint64_t b) { return Float64Emulated.fromBits(b); }
Float64Emulated f64ViaF32(float v) { return Float64Emulated.fromF32(v); }
// a unary op computed in float32; a NaN skips it, as AMD's compiler takes exp's result to have a clear sign bit, so a
// -NaN from it would decode as a number
public Float64Emulated viaF32(Float64Emulated a, float r) { return a.isNaN() ? a.quieted() : Float64Emulated.fromF32(r); }

static const uint64_t F64_HALF = 0x3FE0000000000000ull;

// each op as native float64 computes it (the generic float ops in dtype.slang). Constants are by their bits, and
// match native's: Slang reads an unsuffixed literal as float32, so a double's T(0.4) is float32 0.4 widened
public extension Float64Emulated : IDtypeOps
{
    static Float64Emulated _pow_f32(Float64Emulated a, Float64Emulated b) { return f64ViaF32(pow(a.toF32(), b.toF32())); }

    public static Float64Emulated ext_pow(Float64Emulated a, Float64Emulated b)
    {
        Float64Emulated z = zero(false);
        Float64Emulated one = Float64Emulated(1);
        if (b == z) return one;
        else if (b == one) return a;
        else if (b == Float64Emulated(2)) return a * a;
        else if (a == one) return one;
        else if (a.isNaN() || b.isNaN()) return nan();
        else if (a == z)
        {
            if (b < z) return ext_highest();
            return z;
        }
        else if (a > z) return _pow_f32(a, b);
        else if (b.isInf()) return _pow_f32(a.absolute(), b);
        else if (b.fractional() != z) return nan();

        Float64Emulated res = _pow_f32(a.absolute(), b);
        if ((b.absolute() * f64Const(F64_HALF)).fractional() != z) return res.neg();  // b is an odd integer
        return res;
    }

    // max/min propagate NaN, fmax/fmin suppress it
    public static Float64Emulated ext_max(Float64Emulated a, Float64Emulated b) { if (a.isNaN() || b.isNaN()) return a + b; return larger(a, b); }
    public static Float64Emulated ext_min(Float64Emulated a, Float64Emulated b) { if (a.isNaN() || b.isNaN()) return a + b; return smaller(a, b); }
    public static Float64Emulated ext_zero() { return zero(false); }
    public static Float64Emulated ext_one() { return Float64Emulated(1); }
    public static Float64Emulated ext_lowest() { return infinity(true); }
    public static Float64Emulated ext_highest() { return infinity(false); }

    public static Float64Emulated ext_neg(Float64Emulated a) { return a.neg(); }
    public static Float64Emulated ext_threshold_backward(Float64Emulated grad, Float64Emulated self, Float64Emulated threshold) { return (self > threshold) ? grad : zero(false); }
    public static Float64Emulated ext_add(Float64Emulated a, Float64Emulated b) { return a + b; }
    public static Float64Emulated ext_sub(Float64Emulated a, Float64Emulated b) { return a - b; }
    public static Float64Emulated ext_mul(Float64Emulated a, Float64Emulated b) { return a * b; }
    public static Float64Emulated ext_div(Float64Emulated a, Float64Emulated b) { return a / b; }

    public static Float64Emulated ext_floor(Float64Emulated a) { return a.floored(); }
    public static Float64Emulated ext_ceil(Float64Emulated a) { return a.ceiled(); }
    public static Float64Emulated ext_trunc(Float64Emulated a) { return a.truncated(); }

    // exact, where the generic float op can lose the sign of a zero result
    public static Float64Emulated ext_round(Float64Emulated a) { return a.roundedEven(); }

    public static Float64Emulated ext_frac(Float64Emulated a) { return a - a.truncated(); }
    public static Float64Emulated ext_abs(Float64Emulated a) { return a.absolute(); }
    public static Float64Emulated ext_sign(Float64Emulated a)
    {
        if (a.isNaN()) return a;
        if (a.isZero()) return zero(false);  // +0 for -0 too, as the CPU
        return Float64Emulated(a.negative ? -1 : 1);
    }

    public static Float64Emulated ext_fmax(Float64Emulated a, Float64Emulated b) { if (a.isNaN()) return b; if (b.isNaN()) return a; return larger(a, b); }
    public static Float64Emulated ext_fmin(Float64Emulated a, Float64Emulated b) { if (a.isNaN()) return b; if (b.isNaN()) return a; return smaller(a, b); }
    public static Float64Emulated ext_fmod(Float64Emulated a, Float64Emulated b) { return a % b; }

    public static Float64Emulated ext_remainder(Float64Emulated a, Float64Emulated b)
    {
        Float64Emulated z = zero(false);
        Float64Emulated r = a % b;
        if (r != z && ((r < z) != (b < z))) r = r + b;
        return r;
    }

    public static Float64Emulated ext_floor_divide(Float64Emulated a, Float64Emulated b)
    {
        Float64Emulated z = zero(false);
        if (b == z) return a / b;

        Float64Emulated mod = a % b;
        Float64Emulated div = (a - mod) / b;
        if (mod != z && ((b < z) != (mod < z))) div = div - Float64Emulated(1);

        if (div != z)
        {
            Float64Emulated floordiv = div.floored();
            if (div - floordiv > f64Const(F64_HALF)) floordiv = floordiv + Float64Emulated(1);
            return floordiv;
        }
        Float64Emulated q = a / b;
        bool negative = q < z || (q == z && q.negative);
        return Float64Emulated.zero(negative);
    }

    public static bool ext_eq(Float64Emulated a, Float64Emulated b) { return a == b; }
    public static bool ext_ne(Float64Emulated a, Float64Emulated b) { return !(a == b); }
    public static bool ext_lt(Float64Emulated a, Float64Emulated b) { return a < b; }
    public static bool ext_le(Float64Emulated a, Float64Emulated b) { return a <= b; }
    public static bool ext_gt(Float64Emulated a, Float64Emulated b) { return b < a; }
    public static bool ext_ge(Float64Emulated a, Float64Emulated b) { return b <= a; }
    public static bool ext_nonzero(Float64Emulated a) { return !a.isZero(); }
    public static bool ext_isnan(Float64Emulated a) { return a.isNaN(); }

    public static Float64Emulated ext_atan2(Float64Emulated a, Float64Emulated b)
    {
        if (a.isZero() && b.isZero()) return zero(false);
        return f64ViaF32(atan2(a.toF32(), b.toF32()));
    }

    public static Float64Emulated ext_exp(Float64Emulated a) { return viaF32(a, exp(a.toF32())); }

    public static Float64Emulated ext_log(Float64Emulated a)
    {
        if (a < zero(false)) return nan();
        if (a.isZero()) return ext_lowest();
        return viaF32(a, log(a.toF32()));
    }

    public static Float64Emulated ext_sqrt(Float64Emulated a) { return a.squareRoot(); }
    public static Float64Emulated ext_reciprocal(Float64Emulated a) { return Float64Emulated(1) / a; }
    public static Float64Emulated ext_sin(Float64Emulated a) { return viaF32(a, sin(a.toF32())); }
    public static Float64Emulated ext_cos(Float64Emulated a) { return viaF32(a, cos(a.toF32())); }
    public static Float64Emulated ext_tan(Float64Emulated a) { return viaF32(a, tan(a.toF32())); }
    public static Float64Emulated ext_asin(Float64Emulated a) { return viaF32(a, asin(a.toF32())); }
    public static Float64Emulated ext_acos(Float64Emulated a) { return viaF32(a, acos(a.toF32())); }
    public static Float64Emulated ext_atan(Float64Emulated a) { return viaF32(a, atan(a.toF32())); }
    public static Float64Emulated ext_sinh(Float64Emulated a) { return viaF32(a, sinh(a.toF32())); }
    public static Float64Emulated ext_cosh(Float64Emulated a) { return viaF32(a, cosh(a.toF32())); }
    public static Float64Emulated ext_tanh(Float64Emulated a) { return viaF32(a, float.ext_tanh(a.toF32())); }
    public static Float64Emulated ext_exp2(Float64Emulated a) { return viaF32(a, exp2(a.toF32())); }

    public static Float64Emulated ext_log2(Float64Emulated a)
    {
        if (a < zero(false)) return nan();
        if (a.isZero()) return ext_lowest();
        return viaF32(a, log2(a.toF32()));
    }

    public static Float64Emulated ext_log10(Float64Emulated a)
    {
        if (a < zero(false)) return nan();
        if (a.isZero()) return ext_lowest();
        return viaF32(a, log10(a.toF32()));
    }

    public static Float64Emulated ext_expm1(Float64Emulated a)
    {
        if (a.absolute() >= f64Const(F64_HALF)) return ext_exp(a) - Float64Emulated(1);
        Float64Emulated p = f64Const(0x3EC71DE3A0000000ull);  // 1/362880
        p = f64Const(0x3EFA01A020000000ull) + a * p;     // 1/40320
        p = f64Const(0x3F2A01A020000000ull) + a * p;     // 1/5040
        p = f64Const(0x3F56C16C20000000ull) + a * p;     // 1/720
        p = f64Const(0x3F81111120000000ull) + a * p;     // 1/120
        p = f64Const(0x3FA5555560000000ull) + a * p;     // 1/24
        p = f64Const(0x3FC5555560000000ull) + a * p;     // 1/6
        p = f64Const(F64_HALF) + a * p;
        p = Float64Emulated(1) + a * p;
        return a * p;
    }

    public static Float64Emulated ext_log1p(Float64Emulated a)
    {
        if (a < f64Const(0xBFD0000000000000ull) || a > f64Const(0x3FD99999A0000000ull)) return ext_log(Float64Emulated(1) + a);  // -0.25, 0.4
        Float64Emulated s = a / (Float64Emulated(2) + a);
        Float64Emulated s2 = s * s;
        Float64Emulated p = f64Const(0x3FB1111120000000ull);  // 1/15
        p = f64Const(0x3FB3B13B20000000ull) + s2 * p;    // 1/13
        p = f64Const(0x3FB745D180000000ull) + s2 * p;    // 1/11
        p = f64Const(0x3FBC71C720000000ull) + s2 * p;    // 1/9
        p = f64Const(0x3FC24924A0000000ull) + s2 * p;    // 1/7
        p = f64Const(0x3FC99999A0000000ull) + s2 * p;    // 1/5
        p = f64Const(0x3FD5555560000000ull) + s2 * p;    // 1/3
        p = Float64Emulated(1) + s2 * p;
        return Float64Emulated(2) * s * p;
    }

    public static Float64Emulated ext_rsqrt(Float64Emulated a) { return Float64Emulated(1) / ext_sqrt(a); }
    public static Float64Emulated ext_sigmoid(Float64Emulated a) { return Float64Emulated(1) / (Float64Emulated(1) + ext_exp(a.neg())); }
    public static Float64Emulated ext_asinh(Float64Emulated a) { return viaF32(a, asinh(a.toF32())); }
    public static Float64Emulated ext_acosh(Float64Emulated a) { return viaF32(a, acosh(a.toF32())); }

    public static Float64Emulated ext_atanh(Float64Emulated a)
    {
        Float64Emulated m = a.absolute();
        if (m == Float64Emulated(1)) return infinity(a.negative);
        if (m > Float64Emulated(1)) return nan();
        return viaF32(a, atanh(a.toF32()));
    }

    public static Float64Emulated ext_deg2rad(Float64Emulated a) { return a * f64Const(0x3F91DF46A0000000ull); }
    public static Float64Emulated ext_rad2deg(Float64Emulated a) { return a * f64Const(0x404CA5DC20000000ull); }

    public static Float64Emulated ext_erf(Float64Emulated a) { return viaF32(a, float.ext_erf(a.toF32())); }
    public static Float64Emulated ext_erfc(Float64Emulated a) { return viaF32(a, float.ext_erfc(a.toF32())); }
    public static Float64Emulated ext_erfcx(Float64Emulated a) { return viaF32(a, float.ext_erfcx(a.toF32())); }
    public static Float64Emulated ext_log_ndtr(Float64Emulated a) { return viaF32(a, float.ext_log_ndtr(a.toF32())); }
    public static Float64Emulated ext_erfinv(Float64Emulated a) { return viaF32(a, float.ext_erfinv(a.toF32())); }
    public static Float64Emulated ext_sinc(Float64Emulated a) { return viaF32(a, float.ext_sinc(a.toF32())); }
    public static Float64Emulated ext_entr(Float64Emulated a) { return viaF32(a, float.ext_entr(a.toF32())); }
    public static Float64Emulated ext_lgamma(Float64Emulated a) { return viaF32(a, float.ext_lgamma(a.toF32())); }
    public static Float64Emulated ext_digamma(Float64Emulated a) { return viaF32(a, float.ext_digamma(a.toF32())); }
    public static Float64Emulated ext_i0(Float64Emulated a) { return viaF32(a, float.ext_i0(a.toF32())); }
    public static Float64Emulated ext_i1(Float64Emulated a) { return viaF32(a, float.ext_i1(a.toF32())); }
    public static Float64Emulated ext_i0e(Float64Emulated a) { return viaF32(a, float.ext_i0e(a.toF32())); }
    public static Float64Emulated ext_i1e(Float64Emulated a) { return viaF32(a, float.ext_i1e(a.toF32())); }

    public static Float64Emulated ext_hypot(Float64Emulated a, Float64Emulated b)
    {
        Float64Emulated x = a.absolute();
        Float64Emulated y = b.absolute();
        if (x.isInf() || y.isInf()) return ext_highest();
        if (x.isNaN() || y.isNaN()) return x + y;
        Float64Emulated m = (x < y) ? y : x;
        Float64Emulated n = (x < y) ? x : y;
        if (m.isZero()) return zero(false);
        Float64Emulated scale = m > f64Const(0x46293E5940000000ull) ? f64Const(0x3DF0000000000000ull) : Float64Emulated(1);  // 1e30, 2^-32
        Float64Emulated r = (n * scale) / (m * scale);
        return m * ext_sqrt(Float64Emulated(1) + r * r);
    }

    public static Float64Emulated ext_xlogy(Float64Emulated a, Float64Emulated b) { if (a.isNaN()) return a; if (a.isZero()) return zero(false); return a * ext_log(b); }

    public static Float64Emulated ext_logaddexp(Float64Emulated a, Float64Emulated b)
    {
        Float64Emulated m = ext_max(a, b);
        Float64Emulated n = ext_min(a, b);
        if (m.isInf()) return m;
        return m + ext_log1p(ext_exp(n - m));
    }

    public static Float64Emulated ext_logaddexp2(Float64Emulated a, Float64Emulated b)
    {
        Float64Emulated m = ext_max(a, b);
        Float64Emulated n = ext_min(a, b);
        if (m.isInf()) return m;
        return m + ext_log2(Float64Emulated(1) + ext_exp2(n - m));
    }

    public static Float64Emulated ext_gelu(Float64Emulated a)
    {
        return f64Const(F64_HALF) * a * (Float64Emulated(1) + ext_erf(a * f64Const(0x3FE6A09E60000000ull)));
    }

    public static Float64Emulated ext_gelu_tanh(Float64Emulated a)
    {
        Float64Emulated inner = f64Const(0x3FE9884540000000ull) * (a + f64Const(0x3FA6E4E260000000ull) * a * a * a);
        return f64Const(F64_HALF) * a * (Float64Emulated(1) + ext_tanh(inner));
    }

    public static Float64Emulated ext_gelu_backward(Float64Emulated grad, Float64Emulated a)
    {
        Float64Emulated half = f64Const(F64_HALF);
        Float64Emulated cdf = half * (Float64Emulated(1) + ext_erf(a * f64Const(0x3FE6A09E60000000ull)));
        Float64Emulated pdf = ext_exp(f64Const(0xBFE0000000000000ull) * a * a) * f64Const(0x3FD9884540000000ull);
        return grad * (cdf + a * pdf);
    }

    public static Float64Emulated ext_gelu_tanh_backward(Float64Emulated grad, Float64Emulated a)
    {
        Float64Emulated half = f64Const(F64_HALF);
        Float64Emulated one = Float64Emulated(1);
        Float64Emulated x2 = a * a;
        Float64Emulated t = ext_tanh(f64Const(0x3FE9884540000000ull) * (a + f64Const(0x3FA6E4E260000000ull) * x2 * a));
        Float64Emulated dinner = f64Const(0x3FE9884540000000ull) * (one + f64Const(0x3FC12BA9C0000000ull) * x2);
        return grad * (half * (one + t) + half * a * (one - t * t) * dinner);
    }
}
