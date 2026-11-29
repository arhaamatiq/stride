// C entry points around stride's own tensor-core kernels, so they can be timed and compared
// bit for bit from Python against the Triton ports. Built from the unmodified kernel sources:
//   nvcc -O3 -arch=sm_89 -fmad=false -std=c++17 -Xcompiler -fPIC -shared -Isrc \
//        agent/baselines/stride_shim.cu src/kernels_tc.cu src/kernels.cu -o libstride_shim.so
#include <cuda_runtime.h>

#include "kernels_tc.h"

namespace stride {
cudaStream_t& kernel_stream();
}

extern "C" {

void shim_set_stream(void* s) { stride::kernel_stream() = static_cast<cudaStream_t>(s); }

void shim_tc_norm(const float* h, uint16_t* x, const float* w, int rows, int dim, float eps, int per_lane) {
  stride::TcNormParams p{};
  p.l.rows = rows;
  p.l.lane_groups = (rows + 15) / 16;
  p.h = h;
  p.x = x;
  p.weight = w;
  p.dim = dim;
  p.eps = eps;
  stride::tc_norm(p, per_lane != 0);
}

void shim_tc_gemm_residual(const uint16_t* x, const uint16_t* w, int out_rows, int cols, float* h, int rows, int r, int lt) {
  stride::TcGemmResidualParams p{};
  p.l.rows = rows;
  p.l.lane_groups = (rows + 15) / 16;
  p.x = x;
  p.m.w = w;
  p.m.groups = out_rows / 16;
  p.m.cols = cols;
  p.h = h;
  stride::tc_gemm_residual(p, r, lt);
}

int shim_last_error() { return static_cast<int>(cudaGetLastError()); }
}
