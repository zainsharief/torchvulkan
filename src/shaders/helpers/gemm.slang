module gemm;

public struct TensorStrides
{
    public uint batch;
    public uint row;
    public uint col;
    public uint padding;
}

public interface IMatmulLoader<T>
{
    T load(uint batch, uint row, uint col);
}

// an operand the SIMD GEMM can also load 4 elements at a time, from (row, col) along the dimension it is contiguous in
public interface IRunLoader<T> : IMatmulLoader<T>
{
    vector<T, 4> loadRun(uint batch, uint row, uint col);
}

public interface IMatmulStore<T>
{
    void store(uint batch, uint row, uint col, T value);
}

public interface IMatmulEpilogue<T>
{
    T apply(uint batch, uint row, uint col, T acc);
}
