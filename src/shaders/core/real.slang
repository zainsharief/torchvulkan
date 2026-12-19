module real;

__exported import core.dtype;

// The float types the linalg, fft, ctc and sampling kernels compute in: float, double, and Float64Emulated where the
// device has no shaderFloat64. float and double run each op as the builtin; Float64Emulated as native float64 does.
public interface IReal : ITorchVulkan, IArithmetic
{
    __init(float v);
    float toF32();
    static bool isFloat64();
    static This realMax(This a, This b);
    static This realMin(This a, This b);
    static This realFmod(This a, This b);
    // exp and log of a double in float32, as SPIR-V has no 64-bit ones; Float64Emulated computes all three in float32
    static This realExp(This a);
    static This realLog(This a);
    static This realSin(This a);
}

public extension float : IReal
{
    public float toF32() { return this; }
    public static bool isFloat64() { return false; }
    public static float realMax(float a, float b) { return max(a, b); }
    public static float realMin(float a, float b) { return min(a, b); }
    public static float realFmod(float a, float b) { return fmod(a, b); }
    public static float realExp(float a) { return exp(a); }
    public static float realLog(float a) { return log(a); }
    public static float realSin(float a) { return sin(a); }
}

public extension double : IReal
{
    public float toF32() { return float(this); }
    public static bool isFloat64() { return true; }
    public static double realMax(double a, double b) { return max(a, b); }
    public static double realMin(double a, double b) { return min(a, b); }
    public static double realFmod(double a, double b) { return fmod(a, b); }
    public static double realExp(double a) { return double(exp(float(a))); }
    public static double realLog(double a) { return double(log(float(a))); }
    public static double realSin(double a) { return sin(a); }
}

public extension Float64Emulated : IReal
{
    public static bool isFloat64() { return true; }
    // IEEE maxNum/minNum, which the builtins give on a NaN on most drivers (SPIR-V leaves it undefined)
    public static Float64Emulated realMax(Float64Emulated a, Float64Emulated b) { return ext_fmax(a, b); }
    public static Float64Emulated realMin(Float64Emulated a, Float64Emulated b) { return ext_fmin(a, b); }
    public static Float64Emulated realFmod(Float64Emulated a, Float64Emulated b) { return a % b; }
    public static Float64Emulated realExp(Float64Emulated a) { return viaF32(a, exp(a.toF32())); }
    public static Float64Emulated realLog(Float64Emulated a) { return viaF32(a, log(a.toF32())); }
    public static Float64Emulated realSin(Float64Emulated a) { return viaF32(a, sin(a.toF32())); }
}

// Slang defines these only for the builtin types
public T operator+=<T : IReal>(inout T a, T b) { a = a + b; return a; }
public T operator-=<T : IReal>(inout T a, T b) { a = a - b; return a; }
public T operator*=<T : IReal>(inout T a, T b) { a = a * b; return a; }
public T operator/=<T : IReal>(inout T a, T b) { a = a / b; return a; }

// a T* for any dtype: reaches its elements through T.load and T.store, so an emulated dtype keeps its own layout
public struct Elements<T : ITorchVulkan>
{
    public uint64_t address;
    public int64_t start;

    public __init(uint64_t address, int64_t start)
    {
        this.address = address;
        this.start = start;
    }

    // inline: SPIRV-Cross forwards a load-only call that takes a loop index past the counter's update
    public __subscript(int64_t i) -> T
    {
        [ForceInline] get { return T.load(address, uint64_t(start + i)); }
        [ForceInline] [nonmutating] set { T.store(address, uint64_t(start + i), newValue); }
    }

    public Elements<T> offset(int64_t count) { return Elements<T>(address, start + count); }
}
