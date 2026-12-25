#pragma once
#include <hip/hip_runtime.h>
// CUDA names for the engine sources when hipcc builds them.
#define BRMSCUDA_HIP 1
#define BRMSCUDA_WARP 64
// HIP's own *_sync versions test the lane mask at run time (and trap when a
// lane is missing). In this package every lane of a block always takes part.
#define __shfl_xor_sync(mask, v, o) __shfl_xor(v, o)
#define __shfl_down_sync(mask, v, o) __shfl_down(v, o)
#define __ballot_sync(mask, p) __ballot(p)
// Only the block size is passed on: a number of blocks per multiprocessor would cap
// the registers and force spills to memory. HIP's own version of this attribute does
// not raise the limit of --gpu-max-threads-per-block.
#undef __launch_bounds__
#define __launch_bounds__(threads, ...) __attribute__((amdgpu_flat_work_group_size(1, threads)))
#define __CUDACC__ 1
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
#define __CUDA_ARCH__ 1
#endif
#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaMemcpy brmscuda_hip_copy
#define cudaMemset hipMemset
#define cudaMemcpyToSymbol(symbol, src, n) hipMemcpyToSymbol(HIP_SYMBOL(symbol), src, n)
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaSuccess hipSuccess
#define cudaError_t hipError_t
#define cudaErrorMemoryAllocation hipErrorOutOfMemory
#define cudaDeviceGetAttribute hipDeviceGetAttribute
#define cudaDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount
#define cudaOccupancyMaxActiveBlocksPerMultiprocessor hipOccupancyMaxActiveBlocksPerMultiprocessor
#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
#define cudaFuncSetAttribute(f, attr, value) hipFuncSetAttribute(reinterpret_cast<const void*>(f), attr, value)
#define cudaGetLastError hipGetLastError
#define cudaGetErrorString hipGetErrorString
#define cudaSetDevice hipSetDevice
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaMemGetInfo hipMemGetInfo
#define cudaDeviceProp hipDeviceProp_t
#define cudaGetDeviceProperties hipGetDeviceProperties
// Copies between host and card in pieces of at most 1 MiB. HIP locks the host
// pages of larger copies for the card, and ROCm 7.2 keeps these locks by address
// for the whole process: when two cards copy from the same or touching host
// blocks, one can release pages that the other still reads. The card then stops
// with an uncorrectable error until the machine is restarted. Smaller copies go
// through HIP's own buffer and lock nothing.
static inline hipError_t brmscuda_hip_copy(void* dst, const void* src, size_t n, hipMemcpyKind kind) {
  const size_t piece = (size_t)1 << 20;
  for (size_t at = 0; at < n; at += piece) {
    const hipError_t e = hipMemcpy((char*)dst + at, (const char*)src + at, n - at < piece ? n - at : piece, kind);
    if (e != hipSuccess) return e;
  }
  return hipSuccess;
}
