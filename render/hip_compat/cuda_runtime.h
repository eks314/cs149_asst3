// CUDA -> HIP compatibility shim, so the unmodified CUDA sources build with hipcc for AMD GPUs.
// Only covers the CUDA runtime API this assignment uses; extend the list if you use more.
#pragma once
#include <hip/hip_runtime.h>

#define cudaError_t               hipError_t
#define cudaSuccess               hipSuccess
#define cudaGetErrorString        hipGetErrorString
#define cudaGetLastError          hipGetLastError
#define cudaDeviceProp            hipDeviceProp_t
#define cudaGetDeviceCount        hipGetDeviceCount
#define cudaGetDeviceProperties   hipGetDeviceProperties
#define cudaSetDevice             hipSetDevice
#define cudaDeviceSynchronize     hipDeviceSynchronize
#define cudaDeviceReset           hipDeviceReset
#define cudaMalloc                hipMalloc
#define cudaFree                  hipFree
#define cudaMemset                hipMemset
#define cudaMemcpy                hipMemcpy
#define cudaMemcpyToSymbol        hipMemcpyToSymbol
#define cudaMemcpyHostToDevice    hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost    hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice  hipMemcpyDeviceToDevice
#define cudaEvent_t               hipEvent_t
#define cudaEventCreate           hipEventCreate
#define cudaEventRecord           hipEventRecord
#define cudaEventSynchronize      hipEventSynchronize
#define cudaEventElapsedTime      hipEventElapsedTime
#define cudaEventDestroy          hipEventDestroy
