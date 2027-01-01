implementing dtype;

/*
The functions SPIR-V has no 64-bit form of, computed in float64. Generic over the type holding the float64, so
double and a float64 built from integers share them: a conformance to IFloat64 is all such a type needs.

Constants are written as their bits: Slang reads an unsuffixed literal as float32, rounds an L one up to an ulp off,
and a double in the code would need shaderFloat64.

log, atan, erf, lgamma and pow are ported from fdlibm:
    Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
    Developed at SunSoft, a Sun Microsystems, Inc. business. Permission to use, copy, modify, and distribute this
    software is freely granted, provided that this notice is preserved.
erfinv, digamma and the Bessel functions are ported from ATen/native/Math.h (the latter two from Cephes).
*/

public interface IFloat64 : IArithmetic
{
    static This fromBits(uint64_t b);
    uint64_t bits();
    static This fromI64(int64_t v);
    int64_t toI64(); // toward zero
    This squareRoot();
}

public extension double : IFloat64
{
    public static double fromBits(uint64_t b) { return bit_cast<double>(b); }
    public uint64_t bits() { return bit_cast<uint64_t>(this); }
    public static double fromI64(int64_t v) { return double(v); }
    public int64_t toI64() { return int64_t(this); }
    public double squareRoot() { return sqrt(this); }
}

// (e^r - 1 - r) / r^2
static const uint64_t F64_EXPM1[12] = {
    0x3FE0000000000000ull, 0x3FC5555555555555ull, 0x3FA5555555555555ull, 0x3F81111111111111ull, 0x3F56C16C16C16C17ull, 0x3F2A01A01A01A01Aull,
    0x3EFA01A01A01A01Aull, 0x3EC71DE3A556C734ull, 0x3E927E4FB7789F5Cull, 0x3E5AE64567F544E4ull, 0x3E21EED8EFF8D898ull, 0x3DE6124613A86D09ull
};
// fdlibm's e_log.c
static const uint64_t F64_LOG[7] = {
    0x3FE5555555555593ull, 0x3FD999999997FA04ull, 0x3FD2492494229359ull, 0x3FCC71C51D8E78AFull, 0x3FC7466496CB03DEull, 0x3FC39A09D078C69Full,
    0x3FC2F112DF3E5244ull
};
// k_sin.c and k_cos.c
static const uint64_t F64_SIN[6] = { 0xBFC5555555555549ull, 0x3F8111111110F8A6ull, 0xBF2A01A019C161D5ull, 0x3EC71DE357B1FE7Dull, 0xBE5AE5E68A2B9CEBull, 0x3DE5D93A5ACFD57Cull };
static const uint64_t F64_COS[6] = { 0x3FA555555555554Cull, 0xBF56C16C16C15177ull, 0x3EFA01A019CB1590ull, 0xBE927E4F809C52ADull, 0x3E21EE9EBDB4B1C4ull, 0xBDA8FAE9BE8838D4ull };
// s_atan.c
static const uint64_t F64_ATAN[11] = {
    0x3FD555555555550Dull, 0xBFC999999998EBC4ull, 0x3FC24924920083FFull, 0xBFBC71C6FE231671ull, 0x3FB745CDC54C206Eull, 0xBFB3B0F2AF749A6Dull,
    0x3FB10D66A0D03D51ull, 0xBFADDE2D52DEFD9Aull, 0x3FA97B4B24760DEBull, 0xBFA2B4442C6A6C2Full, 0x3F90AD3AE322DA11ull
};
static const uint64_t F64_ATAN_HI[4] = { 0x3FDDAC670561BB4Full, 0x3FE921FB54442D18ull, 0x3FEF730BD281F69Bull, 0x3FF921FB54442D18ull };
static const uint64_t F64_ATAN_LO[4] = { 0x3C7A2B7F222F65E2ull, 0x3C81A62633145C07ull, 0x3C7007887AF0CBBDull, 0x3C91A62633145C07ull };
// s_erf.c
static const uint64_t F64_ERF_PP[5] = { 0x3FC06EBA8214DB68ull, 0xBFD4CD7D691CB913ull, 0xBF9D2A51DBD7194Full, 0xBF77A291236668E4ull, 0xBEF8EAD6120016ACull };
static const uint64_t F64_ERF_QQ[6] = { 0x3FF0000000000000ull, 0x3FD97779CDDADC09ull, 0x3FB0A54C5536CEBAull, 0x3F74D022C4D36B0Full, 0x3F215DC9221C1A10ull, 0xBED09C4342A26120ull };
static const uint64_t F64_ERF_PA[7] = {
    0xBF6359B8BEF77538ull, 0x3FDA8D00AD92B34Dull, 0xBFD7D240FBB8C3F1ull, 0x3FD45FCA805120E4ull, 0xBFBC63983D3E28ECull, 0x3FA22A36599795EBull,
    0xBF61BF380A96073Full
};
static const uint64_t F64_ERF_QA[7] = {
    0x3FF0000000000000ull, 0x3FBB3E6618EEE323ull, 0x3FE14AF092EB6F33ull, 0x3FB2635CD99FE9A7ull, 0x3FC02660E763351Full, 0x3F8BEDC26B51DD1Cull,
    0x3F888B545735151Dull
};
static const uint64_t F64_ERF_RA[8] = {
    0xBF843412600D6435ull, 0xBFE63416E4BA7360ull, 0xC0251E0441B0E726ull, 0xC04F300AE4CBA38Dull, 0xC0644CB184282266ull, 0xC067135CEBCCABB2ull,
    0xC054526557E4D2F2ull, 0xC023A0EFC69AC25Cull
};
static const uint64_t F64_ERF_SA[9] = {
    0x3FF0000000000000ull, 0x4033A6B9BD707687ull, 0x4061350C526AE721ull, 0x407B290DD58A1A71ull, 0x40842B1921EC2868ull, 0x407AD02157700314ull,
    0x405B28A3EE48AE2Cull, 0x401A47EF8E484A93ull, 0xBFAEEFF2EE749A62ull
};
static const uint64_t F64_ERF_RB[7] = {
    0xBF84341239E86F4Aull, 0xBFE993BA70C285DEull, 0xC031C209555F995Aull, 0xC064145D43C5ED98ull, 0xC083EC881375F228ull, 0xC09004616A2E5992ull,
    0xC07E384E9BDC383Full
};
static const uint64_t F64_ERF_SB[8] = {
    0x3FF0000000000000ull, 0x403E568B261D5190ull, 0x40745CAE221B9F0Aull, 0x409802EB189D5118ull, 0x40A8FFB7688C246Aull, 0x40A3F219CEDF3BE6ull,
    0x407DA874E79FE763ull, 0xC03670E242712D62ull
};
// e_lgamma_r.c
static const uint64_t F64_LG_A0[6] = { 0x3FB3C467E37DB0C8ull, 0x3FB13E001A5562A7ull, 0x3F7E404FB68FEFE8ull, 0x3F538A94116F3F5Dull, 0x3F2CF2ECED10E54Dull, 0x3EFA7074428CFA52ull };
static const uint64_t F64_LG_A1[6] = { 0x3FD4A34CC4A60FADull, 0x3F951322AC92547Bull, 0x3F67ADD8CCB7926Bull, 0x3F40B6C689B99C00ull, 0x3F1C5088987DFB07ull, 0x3F07858E90A45837ull };
static const uint64_t F64_LG_T0[5] = { 0x3FDEF72BC8EE38A2ull, 0xBFA0C9A8DF35B713ull, 0x3F78FCE0E370E344ull, 0xBF56FE8EBF2D1AF1ull, 0x3F34AF6D6C0EBBF7ull };
static const uint64_t F64_LG_T1[5] = { 0xBFC2E4278DC6C509ull, 0x3F9266E7970AF9ECull, 0xBF6E2EFFB3E914D7ull, 0x3F4CDF0CEF61A8E9ull, 0xBF347F24ECC38C38ull };
static const uint64_t F64_LG_T2[5] = { 0x3FB08B4294D5419Bull, 0xBF851F9FBA91EC6Aull, 0x3F6282D32E15C915ull, 0xBF41A6109C73E0ECull, 0x3F35FD3EE8C2D3F4ull };
static const uint64_t F64_LG_U[6] = { 0xBFB3C467E37DB0C8ull, 0x3FE4401E8B005DFFull, 0x3FF7475CD119BD6Full, 0x3FEF497644EA8450ull, 0x3FCD4EAEF6010924ull, 0x3F8B678BBF2BAB09ull };
static const uint64_t F64_LG_V[6] = { 0x3FF0000000000000ull, 0x4003A5D7C2BD619Cull, 0x40010725A42B18F5ull, 0x3FE89DFBE45050AFull, 0x3FBAAE55D6537C88ull, 0x3F6A5ABB57D0CF61ull };
static const uint64_t F64_LG_S[7] = {
    0xBFB3C467E37DB0C8ull, 0x3FCB848B36E20878ull, 0x3FD4D98F4F139F59ull, 0x3FC2BB9CBEE5F2F7ull, 0x3F9B481C7E939961ull, 0x3F5E26B67368F239ull,
    0x3F00BFECDD17E945ull
};
static const uint64_t F64_LG_R[7] = {
    0x3FF0000000000000ull, 0x3FF645A762C4AB74ull, 0x3FE71A1893D3DCDCull, 0x3FC601EDCCFBDF27ull, 0x3F9317EA742ED475ull, 0x3F497DDACA41A95Bull,
    0x3EDEBAF7A5B38140ull
};
static const uint64_t F64_LG_W[6] = { 0x3FB555555555553Bull, 0xBF66C16C16B02E5Cull, 0x3F4A019F98CF38B6ull, 0xBF4380CB8C0FE741ull, 0x3F4B67BA4CDAD5D1ull, 0xBF5AB89D0B9E43E4ull };
// e_pow.c
static const uint64_t F64_POW_L[6] = { 0x3FE3333333333303ull, 0x3FDB6DB6DB6FABFFull, 0x3FD55555518F264Dull, 0x3FD17460A91D4101ull, 0x3FCD864A93C9DB65ull, 0x3FCA7E284A454EEFull };
static const uint64_t F64_POW_P[5] = { 0x3FC555555555553Eull, 0xBF66C16C16BEBD93ull, 0x3F11566AAF25DE2Cull, 0xBEBBBD41C5D26BF1ull, 0x3E66376972BEA4D0ull };
// ATen/native/Math.h's digamma, erfinv and Bessel functions
static const uint64_t F64_DIGAMMA[7] = {
    0x3FB5555555555555ull, 0xBF81111111111111ull, 0x3F70410410410410ull, 0xBF71111111111111ull, 0x3F7F07C1F07C1F08ull, 0xBF95995995995996ull,
    0x3FB5555555555555ull
};
static const uint64_t F64_ERFINV_A[4] = { 0x3FEC5BF883814BBCull, 0xBFFA535A1FCAE55Bull, 0x3FED449B6C715C28ull, 0xBFC1FD52E9286F82ull };
static const uint64_t F64_ERFINV_B[4] = { 0xC000F270054B995Cull, 0x3FF7155790BE315Cull, 0xBFD50FEF0607ABF1ull, 0x3F890BF01AA717A9ull };
static const uint64_t F64_ERFINV_C[4] = { 0xBFFF888FFFF9054Bull, 0xBFF9FF9DF367E38Bull, 0x400B6FC13E8A6585ull, 0x3FFA42F34D0301D7ull };
static const uint64_t F64_ERFINV_D[2] = { 0x400C59E294B52E4Bull, 0x3FFA316E01655ACEull };
static const uint64_t F64_I0E_A[30] = {
    0xBC545CB72134D0EFull, 0x3C833362977DA589ull, 0xBCB184EB721EBBB4ull, 0x3CDEE6D893F65EBAull, 0xBD0A5022C297FBEBull, 0x3D359B464B262627ull,
    0xBD61164C62EE1AF0ull, 0x3D89FE2FE19BD324ull, 0xBDB2FC957A946ABCull, 0x3DDA98BECC743C10ull, 0xBE01D4FE13AE9556ull, 0x3E26D903A454CB34ull,
    0xBE4BEAF68C0B30ABull, 0x3E703B769D4D6435ull, 0xBE91EC638F227F8Dull, 0x3EB2BF24978CF4ACull, 0xBED2866FCBA56427ull, 0x3EF13F58BE9A2859ull,
    0xBF0E2B2659C41D5Aull, 0x3F28B51B74107CABull, 0xBF42E2FD1F15EB52ull, 0x3F5ADC758A12100Eull, 0xBF71B65E201AA849ull, 0x3F859961F3DDE3DDull,
    0xBF984E9EF121B6F0ull, 0x3FA93E8ACEA8A32Dull, 0xBFB84B70342D06EAull, 0x3FC5F7AC77AC88C0ull, 0xBFD37FEBC057CD8Dull, 0x3FE5A84E9035A22Aull
};
static const uint64_t F64_I0E_B[25] = {
    0xBC60ADB754CA8B19ull, 0xBC5646DA66119130ull, 0x3C89BE1812D98421ull, 0x3C83F3DD076041CDull, 0xBCB4600BABD21FE4ull, 0xBCB8AEE7D908DE38ull,
    0x3CDFEE7DA3EAFB1Full, 0x3CF12A919094E6D7ull, 0xBD0583FE7E65629Aull, 0xBD275D99CF68BB32ull, 0x3D1156FF0D5FC545ull, 0x3D5B1C8C6B83C073ull,
    0x3D694347FA268CECull, 0xBD7F904303178D66ull, 0xBDAD0FD7357E7BF2ull, 0xBDC1511D08397425ull, 0x3DAA24FEABE8004Full, 0x3E00F9CCC0F46F75ull,
    0x3E2D2C64A9225B87ull, 0x3E58569280D6D56Dull, 0x3E8B8007D9CD616Eull, 0x3EC8412BC101C586ull, 0x3F120FA378999E52ull, 0x3F6B998CA2E59049ull,
    0x3FE9BE62ACA809CBull
};
static const uint64_t F64_I1E_A[29] = {
    0x3C499F2A0C3C4014ull, 0xBC7857D0C38A0576ull, 0x3CA663E3E593BFACull, 0xBCD3EAAA7E0D1573ull, 0x3D011D7F0615290Cull, 0xBD2C628E1C8F0B3Bull,
    0x3D56AF784779D955ull, 0xBD8173835FB70366ull, 0x3DA9CEE2B21D3154ull, 0xBDD2510397EB07DEull, 0x3DF8EA34B43FDF6Cull, 0xBE20361B28EA67E6ull,
    0x3E44258E02395010ull, 0xBE67DD3E24B8C3E8ull, 0x3E8AE344B347D108ull, 0xBEACC0798363992Aull, 0x3ECD1C4ED511AFC5ull, 0xBEEBD5F9B8DEBBCFull,
    0x3F0911B542C70D0Bull, 0xBF2533CAD3D694FEull, 0x3F40C95DB6C6DF7Dull, 0xBF58CC620B3CD4A4ull, 0x3F71065349D3A1B4ull, 0xBF85A29F7913A26Aull,
    0x3F9951E3E7BB2349ull, 0xBFAB1BBC537C9EBCull, 0x3FBA46DAD536F53Cull, 0xBFC694D10469192Eull, 0x3FD02A63724A7FFAull
};
static const uint64_t F64_I1E_B[25] = {
    0x3C61556DB352E8E6ull, 0x3C545B8AEA87B950ull, 0xBC8ACEA3B2532277ull, 0xBC82806C9C773320ull, 0x3CB55915FCEB588Aull, 0x3CB7D68E5F04A2D1ull,
    0xBCE0EFCD8BC4D22Aull, 0xBCF12DB5138AFBC7ull, 0x3D0776E1762D31E8ull, 0x3D280D3C26B3281Eull, 0xBD17A9482E6D22A0ull, 0xBD5CBC458E73E255ull,
    0xBD6953E1076AB493ull, 0x3D81E7D3F6439FA3ull, 0x3DAF101F653C457Bull, 0x3DC1E1A1F1587865ull, 0xBDB4DCF9D4504C0Cull, 0xBE0334CA5423DD80ull,
    0xBE30790B9AD53528ull, 0xBE5C415394BB46C1ull, 0xBE90DBFD2E9E5443ull, 0xBED048DF49CA0373ull, 0xBF1CFD7F804AA9A6ull, 0xBF83FDA053FCDB4Cull,
    0x3FE8EA18B55B1514ull
};
// 2 / pi: 64 zero bits, then its first 1280
static const uint64_t F64_TWO_OVER_PI[21] = {
    0x0000000000000000ull, 0xA2F9836E4E441529ull, 0xFC2757D1F534DDC0ull, 0xDB6295993C439041ull, 0xFE5163ABDEBBC561ull, 0xB7246E3A424DD2E0ull,
    0x06492EEA09D1921Cull, 0xFE1DEB1CB129A73Eull, 0xE88235F52EBB4484ull, 0xE99C7026B45F7E41ull, 0x3991D639835339F4ull, 0x9C845F8BBDF9283Bull,
    0x1FF897FFDE05980Full, 0xEF2F118B5A0A6D1Full, 0x6D367ECF27CB09B7ull, 0x4F463F669E5FEA2Dull, 0x7527BAC7EBE5F17Bull, 0x3D0739F78A5292EAull,
    0x6BFB5FB11F8D5D08ull, 0x56033046FC7B6BABull, 0xF0CFBC209AF4361Dull
};

static const uint64_t F64_PI = 0x400921FB54442D18ull;
static const uint64_t F64_HALF_PI = 0x3FF921FB54442D18ull;
static const uint64_t F64_PI_LO = 0x3CA1A62633145C07ull; // pi - F64_PI
static const uint64_t F64_LN2 = 0x3FE62E42FEFA39EFull;
static const uint64_t F64_LN2_HI = 0x3FE62E42FEE00000ull; // ln 2 in two parts, n * LN2_HI is exact
static const uint64_t F64_LN2_LO = 0x3DEA39EF35793C76ull;
static const uint64_t F64_INV_LN2 = 0x3FF71547652B82FEull;
static const uint64_t F64_SQRT_HALF = 0x3FE6A09E667F3BCDull;
static const uint64_t F64_TWO_OVER_SQRT_PI = 0x3FF20DD750429B6Dull;
static const uint64_t F64_ERX = 0x3FEB0AC160000000ull; // erf(1), to float32

static const uint64_t F64_SIGN_BIT = 0x8000000000000000ull;
static const uint64_t F64_FRACTION = 0x000FFFFFFFFFFFFFull;
static const uint64_t F64_INFINITY = 0x7FF0000000000000ull;
static const uint64_t F64_NAN = 0x7FF8000000000000ull;
static const uint64_t F64_MIN_NORMAL = 0x0010000000000000ull;

uint64_t mulHigh64(uint64_t a, uint64_t b)
{
    uint64_t a0 = a & 0xFFFFFFFFull, a1 = a >> 32, b0 = b & 0xFFFFFFFFull, b1 = b >> 32;
    uint64_t mid = a1 * b0 + ((a0 * b0) >> 32);
    uint64_t mid2 = a0 * b1 + (mid & 0xFFFFFFFFull);
    return a1 * b1 + (mid >> 32) + (mid2 >> 32);
}

public struct Float64Math<T : IFloat64>
{
    static T c(uint64_t b) { return T.fromBits(b); }
    static T whole(int n) { return T.fromI64(int64_t(n)); }
    static T half() { return c(0x3FE0000000000000ull); }
    static T inf() { return c(F64_INFINITY); }
    static T nan() { return c(F64_NAN); }
    static bool isNan(T x) { return (x.bits() & ~F64_SIGN_BIT) > F64_INFINITY; }
    static bool isInf(T x) { return (x.bits() & ~F64_SIGN_BIT) == F64_INFINITY; }
    // by the bits: a device may flush subnormals to zero in a comparison
    static bool isZero(T x) { return (x.bits() & ~F64_SIGN_BIT) == 0; }
    static bool isNegative(T x) { return (x.bits() >> 63) != 0; }
    static T absolute(T x) { return c(x.bits() & ~F64_SIGN_BIT); }
    static T negated(T x) { return c(x.bits() ^ F64_SIGN_BIT); }
    static T withSign(T magnitude, T sign) { return c((magnitude.bits() & ~F64_SIGN_BIT) | (sign.bits() & F64_SIGN_BIT)); }
    static T highWord(T x) { return c(x.bits() & 0xFFFFFFFF00000000ull); }
    static T powerOf2(int n) { return c(uint64_t(n + 1023) << 52); }
    // x * 2^n in two steps, so a subnormal result or n = 1024 needs no power out of range
    static T scaled(T x, int n) { int first = n >> 1; return x * powerOf2(first) * powerOf2(n - first); }
    static int nearest(T x) { return int((x + withSign(half(), x)).toI64()); }

    static T horner<let N : int>(T x, uint64_t coefficients[N])
    {
        T p = c(coefficients[N - 1]);
        [ForceUnroll] for (int i = N - 2; i >= 0; i--) p = p * x + c(coefficients[i]);
        return p;
    }

    static T chebyshev<let N : int>(T x, uint64_t coefficients[N])
    {
        T b0 = c(coefficients[0]), b1 = whole(0), b2 = whole(0);
        [ForceUnroll] for (int i = 1; i < N; i++)
        {
            b2 = b1;
            b1 = b0;
            b0 = x * b1 - b2 + c(coefficients[i]);
        }
        return half() * (b0 - b2);
    }

    // e^r - 1 for |r| <= ln(2) / 2, with r = hi - lo
    static T expm1Reduced(T hi, T lo)
    {
        T r = hi - lo;
        T tail = (hi - r) - lo;
        return r + (r * r * horner(r, F64_EXPM1) + tail);
    }

    static T expm1Reduced(T x, out int n)
    {
        n = nearest(x * c(F64_INV_LN2));
        return expm1Reduced(x - whole(n) * c(F64_LN2_HI), whole(n) * c(F64_LN2_LO));
    }

    [noinline]
    public static T exp(T x)
    {
        if (isNan(x)) return x;
        if (x > c(0x40862E42FEFA39EFull)) return inf();     // 709.78
        if (x < c(0xC0874910D52D3052ull)) return whole(0);  // -745.13
        int n;
        T p = expm1Reduced(x, n);
        return scaled(whole(1) + p, n);
    }

    [noinline]
    public static T expm1(T x)
    {
        if (isNan(x)) return x;
        if (x > c(0x40862E42FEFA39EFull)) return inf();
        if (x < whole(-40)) return whole(-1);
        if (absolute(x) < powerOf2(-54)) return x;
        int n;
        T p = expm1Reduced(x, n);
        if (n == 0) return p;
        if (n > 60) return scaled(whole(1) + p, n);
        T s = powerOf2(n);
        return s * p + (s - whole(1));
    }

    public static T exp2(T x)
    {
        if (isNan(x)) return x;
        if (x >= whole(1024)) return inf();
        if (x < whole(-1075)) return whole(0);
        int n = nearest(x);
        return scaled(whole(1) + expm1Reduced((x - whole(n)) * c(F64_LN2), whole(0)), n);
    }

    // log(1 + f) + k ln(2), for 1 + f in [sqrt(1/2), sqrt(2)] and a small correction to f
    static T logReduced(T f, T correction, int k)
    {
        T hfsq = half() * f * f;
        T s = f / (whole(2) + f);
        T z = s * s;
        T r = z * horner(z, F64_LOG);
        T n = whole(k);
        return n * c(F64_LN2_HI) - ((hfsq - (s * (hfsq + r) + (n * c(F64_LN2_LO) + correction))) - f);
    }

    // x = 2^k (1 + f), for a positive finite x
    static T logSplit(T x, out int k)
    {
        k = 0;
        if (x.bits() < F64_MIN_NORMAL)
        {
            x = T.fromI64(int64_t(x.bits()));  // x * 2^1074
            k = -1074;
        }
        uint64_t b = x.bits() + (0x3FF0000000000000ull - F64_SQRT_HALF);
        k += int(uint(b >> 52)) - 1023;
        return c((b & F64_FRACTION) + F64_SQRT_HALF) - whole(1);
    }

    static bool logSpecial(T x, out T result)
    {
        result = x;
        if (isNan(x)) return true;
        if (isZero(x)) result = negated(inf());
        else if (isNegative(x)) result = nan();
        else return isInf(x);
        return true;
    }

    [noinline]
    public static T log(T x)
    {
        T special;
        if (logSpecial(x, special)) return special;
        int k;
        T f = logSplit(x, k);
        return logReduced(f, whole(0), k);
    }

    public static T log2(T x)
    {
        T special;
        if (logSpecial(x, special)) return special;
        int k;
        T f = logSplit(x, k);
        return whole(k) + logReduced(f, whole(0), 0) * c(F64_INV_LN2);
    }

    public static T log10(T x)
    {
        T special;
        if (logSpecial(x, special)) return special;
        int k;
        T f = logSplit(x, k);
        // log10(2) in two parts, as ln(2)
        return whole(k) * c(0x3FD34413509F6000ull) + (whole(k) * c(0x3D59FEF311F12B36ull) + logReduced(f, whole(0), 0) * c(0x3FDBCB7B1526E50Eull));
    }

    [noinline]
    public static T log1p(T x)
    {
        if (isNan(x) || (isInf(x) && !isNegative(x))) return x;
        if (x == whole(-1)) return negated(inf());
        if (x < whole(-1)) return nan();
        if (absolute(x) < c(0x3C90000000000000ull)) return x;  // 2^-54
        // 1 + x in [sqrt(1/2), sqrt(2)]
        if (x > c(0xBFD2BEC333018866ull) && x < c(0x3FDA827999FCEF34ull)) return logReduced(x, whole(0), 0);
        T u = whole(1) + x;
        int k;
        T f = logSplit(u, k);
        T lost = (k > 0) ? whole(1) - (u - x) : x - (u - whole(1));
        return logReduced(f, k < 54 ? lost / u : whole(0), k);
    }

    [noinline]
    static T sinReduced(T r)
    {
        T z = r * r;
        return r + r * z * horner(z, F64_SIN);
    }

    [noinline]
    static T cosReduced(T r)
    {
        T z = r * r;
        T hz = half() * z;
        T w = whole(1) - hz;
        return w + (((whole(1) - w) - hz) + z * z * horner(z, F64_COS));
    }

    // |x| = quadrant * pi/2 + r with |r| <= pi/4, for a finite x. Payne-Hanek: |x| is an integer times a power of two,
    // which picks the 192 bits of 2/pi that decide |x| * 2/pi modulo 4
    [noinline]
    static T reduceHalfPi(T x, out uint quadrant)
    {
        uint64_t b = x.bits() & ~F64_SIGN_BIT;
        quadrant = 0;
        if (b <= 0x3FE921FB54442D18ull) return c(b);  // pi/4

        uint64_t m = (b & F64_FRACTION) | 0x0010000000000000ull;
        uint start = uint(b >> 52) - 1013;
        uint word = start >> 6, shift = start & 63;
        uint64_t w[4];
        [ForceUnroll] for (uint i = 0; i < 4; i++) w[i] = F64_TWO_OVER_PI[word + i];
        if (shift != 0)
        {
            [ForceUnroll] for (uint i = 0; i < 3; i++) w[i] = (w[i] << shift) | (w[i + 1] >> (64 - shift));
        }

        uint64_t low = m * w[1];
        uint64_t mid = low + mulHigh64(m, w[2]);
        uint64_t high = m * w[0] + mulHigh64(m, w[1]) + (mid < low ? 1ull : 0ull);
        quadrant = uint(high >> 62);
        // the fraction of a quadrant, moved from [0, 1) into [-1/2, 1/2)
        high = (high << 2) | (mid >> 62);
        mid <<= 2;
        bool negative = (high >> 63) != 0;
        if (negative)
        {
            quadrant = (quadrant + 1) & 3;
            mid = ~mid + 1;
            high = ~high + (mid == 0 ? 1ull : 0ull);
        }
        uint hi = uint(high >> 32);
        uint lead = hi != 0 ? 31 - firstbithigh(hi) : 63 - firstbithigh(uint(high) | 1u);
        if (lead != 0) high = (high << lead) | (mid >> (64 - lead));
        T r = T.fromI64(int64_t(high >> 1)) * powerOf2(-63 - int(lead)) * c(F64_HALF_PI);
        return negative ? negated(r) : r;
    }

    // sin(quadrant * pi/2 + r); a quadrant more gives the cosine
    static T sinQuadrant(uint quadrant, T r)
    {
        T s = (quadrant & 1) != 0 ? cosReduced(r) : sinReduced(r);
        return (quadrant & 2) != 0 ? negated(s) : s;
    }

    public static T sin(T x)
    {
        if (isNan(x) || isInf(x)) return nan();
        uint quadrant;
        T r = reduceHalfPi(x, quadrant);
        T s = sinQuadrant(quadrant, r);
        return isNegative(x) ? negated(s) : s;
    }

    public static T cos(T x)
    {
        if (isNan(x) || isInf(x)) return nan();
        uint quadrant;
        T r = reduceHalfPi(x, quadrant);
        return sinQuadrant(quadrant + 1, r);
    }

    public static T tan(T x)
    {
        if (isNan(x) || isInf(x)) return nan();
        uint quadrant;
        T r = reduceHalfPi(x, quadrant);
        T s = sinReduced(r), k = cosReduced(r);
        T t = (quadrant & 1) != 0 ? negated(k / s) : s / k;
        return isNegative(x) ? negated(t) : t;
    }

    // pi |x| = quadrant * pi/2 + r
    static T reducePi(T x, out uint quadrant)
    {
        T a = absolute(x);
        quadrant = 0;
        if (a >= powerOf2(53)) return whole(0);
        int64_t n = (a * whole(2) + half()).toI64();
        quadrant = uint(n) & 3;
        return c(F64_PI) * (a - T.fromI64(n) * half());
    }

    public static T sinPi(T x)
    {
        uint quadrant;
        T r = reducePi(x, quadrant);
        T s = sinQuadrant(quadrant, r);
        return isNegative(x) ? negated(s) : s;
    }

    public static T sinc(T x)
    {
        if (isNan(x)) return x;
        if (x == whole(0)) return whole(1);
        if (isInf(x)) return nan();
        return sinPi(x) / (c(F64_PI) * x);
    }

    [noinline]
    public static T atan(T x)
    {
        if (isNan(x)) return x;
        T a = absolute(x);
        int id = -1;
        if (a >= c(0x4003800000000000ull)) { id = 3; a = whole(-1) / a; }                                                              // 39/16
        else if (a >= c(0x3FF3000000000000ull)) { id = 2; a = (a - c(0x3FF8000000000000ull)) / (whole(1) + c(0x3FF8000000000000ull) * a); } // 19/16
        else if (a >= c(0x3FE6000000000000ull)) { id = 1; a = (a - whole(1)) / (a + whole(1)); }                                        // 11/16
        else if (a >= c(0x3FDC000000000000ull)) { id = 0; a = (whole(2) * a - whole(1)) / (whole(2) + a); }                             // 7/16
        T z = a * a;
        T s = z * horner(z, F64_ATAN);
        T r = id < 0 ? a - a * s : c(F64_ATAN_HI[max(id, 0)]) - ((a * s - c(F64_ATAN_LO[max(id, 0)])) - a);
        return withSign(r, x);
    }

    public static T atan2(T y, T x)
    {
        if (isNan(x) || isNan(y)) return nan();
        T ay = absolute(y), ax = absolute(x);
        if (ay.bits() < F64_MIN_NORMAL && ax.bits() < F64_MIN_NORMAL)
        {
            ay = T.fromI64(int64_t(ay.bits()));
            ax = T.fromI64(int64_t(ax.bits()));
        }
        T r;
        if (isZero(ay)) r = whole(0);
        else if (isInf(ax) && isInf(ay)) r = c(0x3FE921FB54442D18ull);
        else if (isZero(ax)) r = c(F64_HALF_PI);
        else r = atan(ay / ax);
        if (isNegative(x)) r = c(F64_PI) - (r - c(F64_PI_LO));
        return withSign(r, y);
    }

    static T cofunction(T x) { return ((whole(1) - x) * (whole(1) + x)).squareRoot(); }
    public static T asin(T x) { return absolute(x) <= whole(1) ? atan2(x, cofunction(x)) : nan(); }
    public static T acos(T x) { return absolute(x) <= whole(1) ? atan2(cofunction(x), x) : nan(); }

    public static T sinh(T x)
    {
        T a = absolute(x);
        T r;
        if (a > whole(40))
        {
            T e = exp(half() * a);
            r = half() * e * e;
        }
        else
        {
            T t = expm1(a);
            r = half() * (t + t / (t + whole(1)));
        }
        return isNan(x) ? x : withSign(r, x);
    }

    public static T cosh(T x)
    {
        T a = absolute(x);
        if (a > whole(40))
        {
            T e = exp(half() * a);
            return half() * e * e;
        }
        T e = exp(a);
        return half() * e + half() / e;
    }

    public static T tanh(T x)
    {
        if (isNan(x)) return x;
        T a = absolute(x);
        T r;
        if (a > whole(22)) r = whole(1);
        else if (a >= whole(1)) r = whole(1) - whole(2) / (expm1(whole(2) * a) + whole(2));
        else
        {
            T t = expm1(whole(-2) * a);
            r = negated(t) / (t + whole(2));
        }
        return withSign(r, x);
    }

    public static T sigmoid(T x) { return whole(1) / (whole(1) + exp(negated(x))); }

    public static T asinh(T x)
    {
        if (isNan(x) || isInf(x)) return x;
        T a = absolute(x);
        T r;
        if (a > powerOf2(28)) r = log(a) + c(F64_LN2);
        else if (a > whole(2)) r = log(whole(2) * a + whole(1) / ((a * a + whole(1)).squareRoot() + a));
        else r = log1p(a + a * a / (whole(1) + (whole(1) + a * a).squareRoot()));
        return withSign(r, x);
    }

    public static T acosh(T x)
    {
        if (isNan(x)) return x;
        if (x < whole(1)) return nan();
        if (x > powerOf2(28)) return log(x) + c(F64_LN2);
        if (x > whole(2)) return log(whole(2) * x - whole(1) / (x + (x * x - whole(1)).squareRoot()));
        T t = x - whole(1);
        return log1p(t + (whole(2) * t + t * t).squareRoot());
    }

    public static T atanh(T x)
    {
        T a = absolute(x);
        if (!(a <= whole(1))) return nan();
        if (a == whole(1)) return withSign(inf(), x);
        T t = whole(2) * a;
        return withSign(half() * log1p(a < half() ? t + t * a / (whole(1) - a) : t / (whole(1) - a)), x);
    }

    // log(x erfc(x)) + x^2 + 9/16, for x >= 1.25
    static T erfcExponent(T x)
    {
        T s = whole(1) / (x * x);
        if (x < c(0x4006DB6DB6DB6DB7ull)) return horner(s, F64_ERF_RA) / horner(s, F64_ERF_SA);  // 1/0.35
        return horner(s, F64_ERF_RB) / horner(s, F64_ERF_SB);
    }

    // x erfc(x), for x >= 1.25: x^2 is split so its rounding error isn't exponentiated
    static T erfcTail(T x)
    {
        T z = highWord(x);
        return exp(negated(z * z) - c(0x3FE2000000000000ull)) * exp((z - x) * (z + x) + erfcExponent(x));
    }

    // erf(x) / x - 1, for |x| < 0.84375
    static T erfSmall(T x)
    {
        T z = x * x;
        return horner(z, F64_ERF_PP) / horner(z, F64_ERF_QQ);
    }

    // erf(x) - erx, for x in [0.84375, 1.25]
    static T erfMiddle(T x)
    {
        T s = x - whole(1);
        return horner(s, F64_ERF_PA) / horner(s, F64_ERF_QA);
    }

    [noinline]
    public static T erf(T x)
    {
        if (isNan(x)) return x;
        T a = absolute(x);
        T r;
        if (a < c(0x3FEB000000000000ull)) return x + x * erfSmall(x);
        if (a < c(0x3FF4000000000000ull)) r = c(F64_ERX) + erfMiddle(a);
        else if (a < whole(6)) r = whole(1) - erfcTail(a) / a;
        else r = whole(1);
        return withSign(r, x);
    }

    [noinline]
    public static T erfc(T x)
    {
        if (isNan(x)) return x;
        T a = absolute(x);
        bool negative = isNegative(x);
        if (a < c(0x3FEB000000000000ull))
        {
            T y = x * erfSmall(x);
            if (x < c(0x3FD0000000000000ull)) return whole(1) - (x + y);
            return half() - (y + (x - half()));
        }
        if (a < c(0x3FF4000000000000ull))
        {
            T p = erfMiddle(a);
            return negative ? whole(1) + (c(F64_ERX) + p) : (whole(1) - c(F64_ERX)) - p;
        }
        T tail = a < whole(28) ? erfcTail(a) / a : whole(0);
        return negative ? whole(2) - tail : tail;
    }

    // e^(x^2)
    static T expSquare(T x)
    {
        T a = absolute(x);
        if (a > whole(27)) return inf();
        T z = highWord(a);
        return exp(z * z) * exp((a - z) * (a + z));
    }

    // e^(x^2) erfc(x)
    [noinline]
    public static T erfcx(T x)
    {
        if (isNan(x)) return x;
        T a = absolute(x);
        T r;
        if (a < c(0x3FF4000000000000ull)) return expSquare(x) * erfc(x);
        if (a < whole(28)) r = exp(erfcExponent(a) - c(0x3FE2000000000000ull)) / a;
        else
        {
            // 1 - 1/(2 x^2) + 3/(2 x^2)^2 - 15/(2 x^2)^3 + ...
            T t = half() / a / a;
            r = whole(1) - t * (whole(1) - t * (whole(3) - t * (whole(15) - t * (whole(105) - t * whole(945)))));
            r = r * half() * c(F64_TWO_OVER_SQRT_PI) / a;
        }
        return isNegative(x) ? whole(2) * expSquare(a) - r : r;
    }

    // log(erfc(-x / sqrt(2)) / 2)
    public static T logNdtr(T x)
    {
        T t = x * c(F64_SQRT_HALF);
        if (x < whole(-1)) return log(half() * erfcx(negated(t))) - half() * x * x;
        return log1p(negated(half() * erfc(t)));
    }

    public static T erfinv(T y)
    {
        T a = absolute(y);
        if (!(a <= whole(1))) return nan();
        if (a == whole(1)) return withSign(inf(), y);
        bool central = a <= c(0x3FE6666666666666ull);  // 0.7
        T x;
        if (central)
        {
            T z = a * a;
            x = a * horner(z, F64_ERFINV_A) / (horner(z, F64_ERFINV_B) * z + whole(1));
        }
        else
        {
            T z = negated(log((whole(1) - a) * half())).squareRoot();
            x = horner(z, F64_ERFINV_C) / (horner(z, F64_ERFINV_D) * z + whole(1));
        }
        // Newton's method, on erfc in the tail where erf(x) - y cancels
        for (int i = 0; i < 3; i++)
        {
            T error = central ? a - erf(x) : erfc(x) - (whole(1) - a);
            x = x + error / (c(F64_TWO_OVER_SQRT_PI) * exp(negated(x * x)));
        }
        return withSign(x, y);
    }

    public static T entr(T x)
    {
        if (isNan(x)) return x;
        if (isZero(x)) return whole(0);
        return isNegative(x) ? negated(inf()) : negated(x * log(x));
    }

    // lgamma for x > 0
    [noinline]
    static T lgammaPositive(T x)
    {
        if (x >= whole(8))
        {
            if (x >= powerOf2(56)) return x * (log(x) - whole(1));
            T z = whole(1) / x;
            return (x - half()) * (log(x) - whole(1)) + (c(0x3FDACFE390C97D69ull) + z * horner(z * z, F64_LG_W));
        }
        if (x >= whole(2))
        {
            int i = int(x.toI64());
            T y = x - whole(i);
            T r = half() * y + y * horner(y, F64_LG_S) / horner(y, F64_LG_R);
            T product = whole(1);
            [loop] for (int k = 2; k < 7; k++) if (k < i) product = product * (y + whole(k));
            return i > 2 ? r + log(product) : r;
        }
        // below 0.9, lgamma(x) = lgamma(x + 1) - log(x)
        bool shift = x < c(0x3FECCCCD00000000ull);
        T r = shift ? negated(log(x)) : whole(0);
        T from = shift ? whole(0) : whole(1); // y is taken from x - from, exact on both sides
        T u = x - from;
        if (u >= c(0x3FE7694400000000ull))
        {
            T y = whole(1) - u;
            T z = y * y;
            return r + ((y * horner(z, F64_LG_A0) + z * horner(z, F64_LG_A1)) - half() * y);
        }
        if (u >= c(0x3FCDA66100000000ull))
        {
            // around lgamma's minimum, tc
            T y = shift ? x - (c(0x3FF762D86356BE3Full) - whole(1)) : x - c(0x3FF762D86356BE3Full);
            T z = y * y;
            T w = z * y;
            T p = z * horner(w, F64_LG_T0) - (c(0xBC50C7CAA48A971Full) - w * (horner(w, F64_LG_T1) + y * horner(w, F64_LG_T2)));
            return r + (c(0xBFBF19B9BCC38A42ull) + p);
        }
        return r + (u * horner(u, F64_LG_U) / horner(u, F64_LG_V) - half() * u);
    }

    public static T lgamma(T x)
    {
        if (isNan(x)) return x;
        T a = absolute(x);
        if (isZero(a) || isInf(x)) return inf();
        if (a < c(0x3C70000000000000ull)) return negated(log(a));  // 2^-56
        if (!isNegative(x)) return lgammaPositive(x);
        T s = absolute(sinPi(x));
        if (s == whole(0)) return inf();
        return log(c(F64_PI) / (s * a)) - lgammaPositive(a);
    }

    public static T digamma(T x)
    {
        if (isNan(x)) return x;
        if ((x.bits() & ~F64_SIGN_BIT) < F64_MIN_NORMAL) return withSign(inf(), negated(x));
        T result = whole(0);
        if (isNegative(x))
        {
            uint quadrant;
            T r = reducePi(x, quadrant);
            if (r == whole(0) && (quadrant & 1) == 0) return nan();
            // digamma(1 - x) - pi / tan(pi x)
            T s = sinReduced(r), k = cosReduced(r);
            result = c(F64_PI) * ((quadrant & 1) != 0 ? negated(s / k) : k / s);
            x = whole(1) - x;
        }
        [loop] for (int i = 0; i < 10; i++)
        {
            if (x >= whole(10)) break;
            result = result - whole(1) / x;
            x = x + whole(1);
        }
        if (isInf(x)) return x;
        T z = whole(1) / x / x;
        return result + log(x) - half() / x - z * horner(z, F64_DIGAMMA);
    }

    // e^-|x| I0(x) and e^-|x| I1(x)
    [noinline]
    public static T i0e(T x)
    {
        T a = absolute(x);
        if (a <= whole(8)) return chebyshev(half() * a - whole(2), F64_I0E_A);
        return chebyshev(whole(32) / a - whole(2), F64_I0E_B) / a.squareRoot();
    }

    [noinline]
    public static T i1e(T x)
    {
        T a = absolute(x);
        T r;
        if (a <= whole(8)) r = chebyshev(half() * a - whole(2), F64_I1E_A) * a;
        else r = chebyshev(whole(32) / a - whole(2), F64_I1E_B) / a.squareRoot();
        return isNegative(x) ? negated(r) : r;
    }

    public static T i0(T x) { return exp(absolute(x)) * i0e(x); }
    public static T i1(T x) { return exp(absolute(x)) * i1e(x); }

    // log2(x) = high + low for a positive finite x, with high's low word zero
    static T log2Split(T x, out T low)
    {
        int n = 0;
        if (x.bits() < F64_MIN_NORMAL)
        {
            x = T.fromI64(int64_t(x.bits()));
            n = -1074;
        }
        uint64_t b = x.bits();
        n += int(uint(b >> 52)) - 1023;
        uint fraction = uint(b >> 32) & 0xFFFFFu;
        b = (b & F64_FRACTION) | 0x3FF0000000000000ull;
        bool upper = fraction > 0x3988Eu && fraction < 0xBB67Au;  // m in (sqrt(3/2), sqrt(3)), taken around 3/2
        if (fraction >= 0xBB67Au)
        {
            n += 1;
            b -= 0x0010000000000000ull;
        }
        T m = c(b);
        T base = upper ? c(0x3FF8000000000000ull) : whole(1);
        T u = m - base;
        T v = whole(1) / (m + base);
        T s = u * v;
        T sHigh = highWord(s);
        T sumHigh = c((((b >> 33) | 0x20000000ull) + 0x00080000ull + (upper ? 0x00040000ull : 0ull)) << 32);
        T sumLow = m - (sumHigh - base);
        T sLow = v * ((u - sHigh * sumHigh) - sHigh * sumLow);
        T s2 = s * s;
        T r = s2 * s2 * horner(s2, F64_POW_L) + sLow * (sHigh + s);
        s2 = sHigh * sHigh;
        T tHigh = highWord(whole(3) + s2 + r);
        T tLow = r - ((tHigh - whole(3)) - s2);
        u = sHigh * tHigh;
        v = sLow * tHigh + tLow * s;
        T pHigh = highWord(u + v);
        T pLow = v - (pHigh - u);
        // times 2 / (3 ln 2), and log2(base) in two parts
        T zHigh = c(0x3FEEC709E0000000ull) * pHigh;
        T zLow = c(0xBE3E2FE0145B01F5ull) * pHigh + pLow * c(0x3FEEC709DC3A03FDull) + (upper ? c(0x3E4CFDEB43CFD006ull) : whole(0));
        T baseHigh = upper ? c(0x3FE2B80340000000ull) : whole(0);
        T high = highWord(((zHigh + zLow) + baseHigh) + whole(n));
        low = zLow - (((high - whole(n)) - baseHigh) - zHigh);
        return high;
    }

    // for x > 0
    [noinline]
    public static T pow(T x, T y)
    {
        if (x == whole(1)) return whole(1);
        bool grows = (x > whole(1)) != isNegative(y);
        T ay = absolute(y);
        if (isInf(x) || ay > powerOf2(65)) return grows ? inf() : whole(0);

        T low;
        T high;
        T t = x - whole(1);
        if (ay > powerOf2(31) && absolute(t) < powerOf2(-20))
        {
            T w = t * t * (half() - t * (c(0x3FD5555555555555ull) - t * c(0x3FD0000000000000ull)));
            T u = c(0x3FF7154760000000ull) * t;
            T v = t * c(0x3E54AE0BF85DDF44ull) - w * c(F64_INV_LN2);
            high = highWord(u + v);
            low = v - (high - u);
        }
        else high = log2Split(x, low);

        T yHigh = highWord(y);
        T pLow = (y - yHigh) * high + y * low;
        T pHigh = yHigh * high;
        T z = pLow + pHigh;
        if (z >= whole(1025)) return inf();
        if (z < whole(-1076)) return whole(0);

        int n = nearest(z);
        pHigh = pHigh - whole(n);
        t = highWord(pLow + pHigh);
        // t * ln(2), with ln(2) in two parts
        T u = t * c(0x3FE62E4300000000ull);
        T v = (pLow - (t - pHigh)) * c(F64_LN2) + t * c(0xBE205C610CA86C39ull);
        z = u + v;
        T w = v - (z - u);
        t = z * z;
        T r = z - t * horner(t, F64_POW_P);
        r = z * r / (r - whole(2)) - (w + z * w);
        return scaled(whole(1) - (r - z), n);
    }

    static T gaussian(T x) { return exp(c(0xBFE0000000000000ull) * x * x) * c(0x3FD9884533D43651ull); }
    static T geluTanhInner(T x) { return c(0x3FE9884533D43651ull) * (x + c(0x3FA6E4E26D4801F7ull) * x * x * x); }  // sqrt(2/pi), 0.044715
    public static T gelu(T x) { return half() * x * erfc(negated(x * c(F64_SQRT_HALF))); }
    public static T geluTanh(T x) { return half() * x * (whole(1) + tanh(geluTanhInner(x))); }
    public static T geluDerivative(T x) { return half() * erfc(negated(x * c(F64_SQRT_HALF))) + x * gaussian(x); }
    public static T geluTanhDerivative(T x)
    {
        T t = tanh(geluTanhInner(x));
        T inner = c(0x3FE9884533D43651ull) * (whole(1) + whole(3) * c(0x3FA6E4E26D4801F7ull) * x * x);
        return half() * (whole(1) + t) + half() * x * (whole(1) - t * t) * inner;
    }

    public static T deg2rad(T x) { return x * c(0x3F91DF46A2529D39ull); }
    public static T rad2deg(T x) { return x * c(0x404CA5DC1A63C1F8ull); }
}
