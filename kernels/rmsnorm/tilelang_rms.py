"""One thread block per BF16 row, with an FP32 sum of squares."""

import tilelang
import tilelang.language as T


@tilelang.jit(target="maca", execution_backend="cython")
def build_rms(rows, hidden, threads):
    @T.prim_func
    def rms_rows(x: T.Tensor((rows, hidden), T.bfloat16),
                 weight: T.Tensor((hidden,), T.bfloat16),
                 out: T.Tensor((rows, hidden), T.bfloat16)):
        with T.Kernel(rows, threads=threads) as row:
            squares = T.alloc_fragment((1, hidden), T.float32)
            sums = T.alloc_fragment((1,), T.float32)
            for i, j in T.Parallel(1, hidden):
                value = T.cast(x[row, j], T.float32)
                squares[i, j] = value * value
            T.reduce_sum(squares, sums, dim=1)
            for j in T.Parallel(hidden):
                out[row, j] = (T.cast(x[row, j], T.float32) * T.rsqrt(sums[0] / hidden + 1e-6)
                               * T.cast(weight[j], T.float32))
    return rms_rows
