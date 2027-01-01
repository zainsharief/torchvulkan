module fft;

__exported import core.dtype;
import core.indexing;

[[vk::constant_id(0)]] public const uint MODE = 0;
[[vk::constant_id(1)]] public const uint INVERSE = 0;
[[vk::constant_id(2)]] public const uint WG_x = 0;

public struct FftPushConstants
{
    public uint64_t input;
    public uint64_t output;
    public uint64_t aux;
    public uint64_t count;
    public uint n;
    public uint m;
    public uint half_span;
    public uint padding;
}

struct Complex<T : ITorchVulkan>
{
    T re;
    T im;

    __init(T re, T im)
    {
        this.re = re;
        this.im = im;
    }

    static Complex<T> load(uint64_t address, uint64_t index) { return Complex<T>(T.load(address, index * 2), T.load(address, index * 2 + 1)); }
    void store(uint64_t address, uint64_t index)
    {
        T.store(address, index * 2, re);
        T.store(address, index * 2 + 1, im);
    }

    Complex<T> add(Complex<T> o) { return Complex<T>(T.ext_add(re, o.re), T.ext_add(im, o.im)); }
    Complex<T> sub(Complex<T> o) { return Complex<T>(T.ext_sub(re, o.re), T.ext_sub(im, o.im)); }
    Complex<T> mul(Complex<T> o)
    {
        return Complex<T>(T.ext_sub(T.ext_mul(re, o.re), T.ext_mul(im, o.im)), T.ext_add(T.ext_mul(re, o.im), T.ext_mul(im, o.re)));
    }
    Complex<T> divide(T d) { return Complex<T>(T.ext_div(re, d), T.ext_div(im, d)); }
};

// exp(+-2 pi i num / den) for num < den, reduced to an octant on the integers so the rounded angle is at most pi / 4
Complex<T> rootOfUnity<T : ITorchVulkan>(uint64_t num, uint64_t den, bool negative)
{
    uint octant = uint(num * 8 / den);
    uint64_t rem = num * 8 - uint64_t(octant) * den;
    if ((octant & 1) != 0) rem = den - rem;
    T angle = T.ext_deg2rad(T.ext_div(castValue<uint64_t, T>(rem * 45), castValue<uint64_t, T>(den)));
    T c = T.ext_cos(angle);
    T s = T.ext_sin(angle);
    bool swapped = ((octant + 1) & 2) != 0;
    T re = swapped ? s : c;
    T im = swapped ? c : s;
    if (octant >= 2 && octant < 6) re = T.ext_neg(re);
    if ((octant >= 4) != negative) im = T.ext_neg(im);
    return Complex<T>(re, im);
}

// exp(+-pi i j^2 / n), with j^2 reduced modulo 2n
Complex<T> chirp<T : ITorchVulkan>(uint j, uint n, bool conjugate)
{
    uint64_t period = uint64_t(2) * n;
    return rootOfUnity<T>((uint64_t(j) * uint64_t(j)) % period, period, (INVERSE == 0) != conjugate);
}

void fftKernel<T : ITorchVulkan>(uint64_t idx, FftPushConstants pcs)
{
    if (idx >= pcs.count) return;

    if (MODE == 0)
    {
        // radix-2 Stockham stage
        uint half = pcs.n / 2;
        uint64_t row = idx / half;
        uint j = uint(idx % half);
        uint span = pcs.half_span;
        uint k = j % span;
        uint64_t base = row * pcs.n;
        Complex<T> v0 = Complex<T>.load(pcs.input, base + j);
        Complex<T> v1 = Complex<T>.load(pcs.input, base + j + half);
        v1 = v1.mul(rootOfUnity<T>(k, uint64_t(2) * span, INVERSE == 0));
        uint out_index = (j / span) * span * 2 + k;
        v0.add(v1).store(pcs.output, base + out_index);
        v0.sub(v1).store(pcs.output, base + out_index + span);
        return;
    }

    if (MODE == 1)
    {
        uint64_t row = idx / pcs.m;
        uint j = uint(idx % pcs.m);
        Complex<T> v = Complex<T>(T.ext_zero(), T.ext_zero());
        if (j < pcs.n) v = Complex<T>.load(pcs.input, row * pcs.n + j).mul(chirp<T>(j, pcs.n, false));
        v.store(pcs.output, idx);
        return;
    }

    if (MODE == 2)
    {
        uint j = uint(idx);
        uint distance = (j < pcs.n) ? j : ((pcs.m - j < pcs.n) ? pcs.m - j : pcs.n);
        Complex<T> v = Complex<T>(T.ext_zero(), T.ext_zero());
        if (distance < pcs.n) v = chirp<T>(distance, pcs.n, true);
        v.store(pcs.output, idx);
        return;
    }

    if (MODE == 3)
    {
        uint j = uint(idx % pcs.m);
        Complex<T>.load(pcs.input, idx).mul(Complex<T>.load(pcs.aux, j)).store(pcs.output, idx);
        return;
    }

    uint64_t row = idx / pcs.n;
    uint k = uint(idx % pcs.n);
    Complex<T> c = Complex<T>.load(pcs.input, row * pcs.m + k);
    c.mul(chirp<T>(k, pcs.n, false)).divide(castValue<uint32_t, T>(pcs.m)).store(pcs.output, idx);
}

[shader("compute")]
[numthreads(WG_x, 1, 1)]
void fft_main<T : ITorchVulkan>(
    uint3 gi : SV_DispatchThreadID,
    uniform FftPushConstants pcs)
{
    fftKernel<T>(uint64_t(flat_thread(gi, WG_x)), pcs);
}
