#include <tl_templates/maca/gemm.h>
#include <tl_templates/maca/reduce.h>
#include <tl_templates/maca/scan.h>
#include <tl_templates/maca/intrin.h>
#include <tl_templates/maca/atomic.h>
#include <tl_templates/maca/ldsm.h>
#include <tl_templates/maca/threadblock_swizzle.h>
#include <tl_templates/maca/debug.h>

extern "C" __global__ void rms_rows_kernel(bfloat16_t* __restrict__ out, const bfloat16_t* __restrict__ weight, const bfloat16_t* __restrict__ x);
extern "C" __global__ void __launch_bounds__(256, 1) rms_rows_kernel(bfloat16_t* __restrict__ out, const bfloat16_t* __restrict__ weight, const bfloat16_t* __restrict__ x) {
  float squares[11];
  float sums[1];
  extern __shared__ __align__(1024) float workspace[];
  #pragma unroll
  for (int i = 0; i < 11; ++i) {
    float value = ((float)x[(((((int)blockIdx.x) * 2816) + (i * 256)) + ((int)threadIdx.x))]);
    squares[i] = (value * value);
  }
  sums[0] = 0x0p+0f/*0.000000e+00*/;
  #pragma unroll
  for (int rv = 0; rv < 11; ++rv) {
    sums[0] = (sums[0] + squares[rv]);
  }
  sums[0] = tl::AllReduce<tl::SumOp, 256, 1, 0>::run(sums[0], (&(workspace[0])));
  #pragma unroll
  for (int i_1 = 0; i_1 < 11; ++i_1) {
    out[(((((int)blockIdx.x) * 2816) + (i_1 * 256)) + ((int)threadIdx.x))] = ((bfloat16_t)((((float)x[(((((int)blockIdx.x) * 2816) + (i_1 * 256)) + ((int)threadIdx.x))]) * rsqrtf(((sums[0] / 0x1.6p+11f/*2.816000e+03*/) + 0x1.0c6f7a0b5ed8dp-20f/*1.000000e-06*/))) * ((float)weight[((i_1 * 256) + ((int)threadIdx.x))])));
  }
}

