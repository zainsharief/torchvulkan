module dot2;

// a pair of halves times a pair of halves, added to a float32 accumulator: v_dot2_f32_f16 on AMD. The dot2 kernels are
// generic over it and built twice, so a device without the VALVE extension never sees its capability.
public interface IDot2
{
    public static float acc(uint a, uint b, float c);
}

// OpFDot2MixAcc32VALVE, where VK_VALVE_shader_mixed_float_dot_product is exposed (RADV)
public struct Dot2Valve : IDot2
{
    public static float acc(uint a, uint b, float c)
    {
        half2 ha = bit_cast<half2>(a);
        half2 hb = bit_cast<half2>(b);
        return spirv_asm {
            OpExtension "SPV_VALVE_mixed_float_dot_product";
            OpCapability DotProductFloat16AccFloat32VALVE;
            result:$$float = OpFDot2MixAcc32VALVE $ha $hb $c;
        };
    }
}

// the same pair product in plain float math: AMD's Windows compiler turns this pattern into v_dot2c_f32_f16 itself
public struct Dot2Plain : IDot2
{
    public static float acc(uint a, uint b, float c)
    {
        float2 fa = float2(bit_cast<half2>(a));
        float2 fb = float2(bit_cast<half2>(b));
        return fma(fa.y, fb.y, fma(fa.x, fb.x, c));
    }
}
