module elementwise;

__exported import core.dtype;

// must match OperandSource in helpers.h
public static const uint TENSOR = 0;
public static const uint SCALAR = 1;
public static const uint SPLAT = 2;

public T.Accum loadOperand<T : ITorchVulkan>(uint source, uint64_t address, uint64_t index, T.Accum scalar)
{
    if (source == SCALAR) return scalar;
    return T.load(address, source == SPLAT ? uint64_t(0) : index).toAccum();
}

public T.Accum[N] loadOperandVec<T : ITorchVulkan, let N : int>(uint source, uint64_t address, uint64_t index, uint count, T.Accum scalar)
{
    T.Accum values[N];
    if (source == TENSOR)
    {
        T loaded[N] = loadVec<T, N>(address, index, count);
        [ForceUnroll] for (int k = 0; k < N; k++) values[k] = loaded[k].toAccum();
    }
    else
    {
        T.Accum v = loadOperand<T>(source, address, 0, scalar);
        [ForceUnroll] for (int k = 0; k < N; k++) values[k] = v;
    }
    return values;
}
