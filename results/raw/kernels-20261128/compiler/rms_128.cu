#include <tl_templates/maca/gemm.h>
#include <tl_templates/maca/reduce.h>
#include <tl_templates/maca/scan.h>
#include <tl_templates/maca/intrin.h>
#include <tl_templates/maca/atomic.h>
#include <tl_templates/maca/ldsm.h>
#include <tl_templates/maca/threadblock_swizzle.h>
#include <tl_templates/maca/debug.h>

extern "C" __global__ void rms_rows_kernel(bfloat16_t* __restrict__ out, const bfloat16_t* __restrict__ weight, const bfloat16_t* __restrict__ x);
extern "C" __global__ void __launch_bounds__(128, 1) rms_rows_kernel(bfloat16_t* __restrict__ out, const bfloat16_t* __restrict__ weight, const bfloat16_t* __restrict__ x) {
  float squares[22];
  float sums[1];
  extern __shared__ __align__(1024) float workspace[];
  #pragma unroll
  for (int i = 0; i < 11; ++i) {
    bfloat16_t x_local_cast[2];
    *(uint1*)(x_local_cast + 0) = *(uint1*)(x + (((((int)blockIdx.x) * 2816) + (i * 256)) + (((int)threadIdx.x) * 2)));
    float2 __1;
      float2 __2;
      uint1 v_ = *(uint1*)(x_local_cast + 0);
      ((float2*)(&__2))[0] = __bfloat1622float2((reinterpret_cast<__maca_bfloat162*>(&v_))[0]);
      float2 __3;
      ((float2*)(&__3))[0] = __bfloat1622float2((reinterpret_cast<__maca_bfloat162*>(&v_))[0]);
      *(float2*)(&(__1.x)) = tl::mul2(*(float2*)(&(__2.x)), *(float2*)(&(__3.x)));
    *(float2*)(squares + (i * 2)) = __1;
  }
  sums[0] = 0x0p+0f/*0.000000e+00*/;
  #pragma unroll
  for (int rv = 0; rv < 22; ++rv) {
    sums[0] = (sums[0] + squares[(((rv % 11) * 2) + (rv / 11))]);
  }
  sums[0] = tl::AllReduce<tl::SumOp, 128, 1, 0>::run(sums[0], (&(workspace[0])));
  #pragma unroll
  for (int i_1 = 0; i_1 < 11; ++i_1) {
    bfloat16_t x_local_cast_2[2];
    bfloat16_t weight_local_cast_3[2];
    bfloat16_t out_local_cast_1[2];
    *(uint1*)(x_local_cast_2 + 0) = *(uint1*)(x + (((((int)blockIdx.x) * 2816) + (i_1 * 256)) + (((int)threadIdx.x) * 2)));
    *(uint1*)(weight_local_cast_3 + 0) = *(uint1*)(weight + ((i_1 * 256) + (((int)threadIdx.x) * 2)));
    uint1 __4;
    float2 __5;
      float2 __6;
        float2 __7;
        uint1 v__1 = *(uint1*)(x_local_cast_2 + 0);
        ((float2*)(&__7))[0] = __bfloat1622float2((reinterpret_cast<__maca_bfloat162*>(&v__1))[0]);
        float2 v__2 = make_float2(rsqrtf(((sums[0] / 0x1.6p+11f/*2.816000e+03*/) + 0x1.0c6f7a0b5ed8dp-20f/*1.000000e-06*/)), rsqrtf(((sums[0] / 0x1.6p+11f/*2.816000e+03*/) + 0x1.0c6f7a0b5ed8dp-20f/*1.000000e-06*/)));
        *(float2*)(&(__6.x)) = tl::mul2(*(float2*)(&(__7.x)), *(float2*)(&(v__2.x)));
      float2 __8;
      uint1 v__3 = *(uint1*)(weight_local_cast_3 + 0);
      ((float2*)(&__8))[0] = __bfloat1622float2((reinterpret_cast<__maca_bfloat162*>(&v__3))[0]);
      *(float2*)(&(__5.x)) = tl::mul2(*(float2*)(&(__6.x)), *(float2*)(&(__8.x)));
    (reinterpret_cast<__maca_bfloat162*>(&__4))[0] = __float22bfloat162_rn(((float2*)(&__5))[0]);
    *(uint1*)(out_local_cast_1 + 0) = __4;
    *(uint1*)(out + (((((int)blockIdx.x) * 2816) + (i_1 * 256)) + (((int)threadIdx.x) * 2))) = *(uint1*)(out_local_cast_1 + 0);
  }
}

