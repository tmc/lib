/* Driver callback ids and parameter structs the launch-plan capture
   (cupti_plan.h) handles, transcribed from CUDA 13.5
   targets/sbsa-linux/include/cupti_driver_cbid.h and generated_cuda_meta.h.
   Callback ids are append-only across CUDA releases. */
#ifndef CUDAPROF_TESTCUPTI_PLAN_H
#define CUDAPROF_TESTCUPTI_PLAN_H

typedef int CUdevice;
typedef struct CUmemPoolHandle_st *CUmemoryPool;
typedef void (*CUhostFn)(void *userData);
typedef void (*CUstreamCallback)(CUstream hStream, CUresult status, void *userData);
typedef unsigned long long CUmemGenericAllocationHandle;
typedef int CUfunction_attribute;
typedef int CUfunc_cache;
struct CUlaunchAttribute_st {
	CUlaunchAttributeID id;
	char pad[8 - sizeof(CUlaunchAttributeID)];
	CUlaunchAttributeValue value;
};

enum {
	CUPTI_DRIVER_TRACE_CBID_cuCtxSynchronize = 17,
	CUPTI_DRIVER_TRACE_CBID_cuCtxSynchronize_v2 = 800,
	CUPTI_DRIVER_TRACE_CBID_cuEventRecord_ptsz = 441,
	CUPTI_DRIVER_TRACE_CBID_cuEventRecord = 119,
	CUPTI_DRIVER_TRACE_CBID_cuEventRecordWithFlags_ptsz = 588,
	CUPTI_DRIVER_TRACE_CBID_cuEventRecordWithFlags = 587,
	CUPTI_DRIVER_TRACE_CBID_cuEventSynchronize = 121,
	CUPTI_DRIVER_TRACE_CBID_cuFuncSetAttribute = 481,
	CUPTI_DRIVER_TRACE_CBID_cuFuncSetCacheConfig = 86,
	CUPTI_DRIVER_TRACE_CBID_cuKernelSetAttribute = 687,
	CUPTI_DRIVER_TRACE_CBID_cuKernelSetCacheConfig = 688,
	CUPTI_DRIVER_TRACE_CBID_cuLaunchHostFunc_ptsz = 528,
	CUPTI_DRIVER_TRACE_CBID_cuLaunchHostFunc = 527,
	CUPTI_DRIVER_TRACE_CBID_cuLibraryGetGlobal = 684,
	CUPTI_DRIVER_TRACE_CBID_cuMemAddressReserve = 547,
	CUPTI_DRIVER_TRACE_CBID_cuMemAllocAsync_ptsz = 599,
	CUPTI_DRIVER_TRACE_CBID_cuMemAllocAsync = 598,
	CUPTI_DRIVER_TRACE_CBID_cuMemAllocFromPoolAsync_ptsz = 612,
	CUPTI_DRIVER_TRACE_CBID_cuMemAllocFromPoolAsync = 611,
	CUPTI_DRIVER_TRACE_CBID_cuMemAllocManaged = 371,
	CUPTI_DRIVER_TRACE_CBID_cuMemAllocPitch_v2 = 244,
	CUPTI_DRIVER_TRACE_CBID_cuMemAlloc_v2 = 243,
	CUPTI_DRIVER_TRACE_CBID_cuMemcpy2DAsync_v2 = 289,
	CUPTI_DRIVER_TRACE_CBID_cuMemcpy2D_v2 = 287,
	CUPTI_DRIVER_TRACE_CBID_cuMemcpy3DAsync_v2 = 291,
	CUPTI_DRIVER_TRACE_CBID_cuMemcpy3D_v2 = 290,
	CUPTI_DRIVER_TRACE_CBID_cuMemcpyAsync_ptsz = 418,
	CUPTI_DRIVER_TRACE_CBID_cuMemcpyAsync = 306,
	CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoDAsync_v2_ptsz = 423,
	CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoDAsync_v2 = 281,
	CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoD_v2_ptds = 399,
	CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoD_v2 = 280,
	CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoHAsync_v2_ptsz = 422,
	CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoHAsync_v2 = 279,
	CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoH_v2_ptds = 398,
	CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoH_v2 = 278,
	CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoDAsync_v2_ptsz = 421,
	CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoDAsync_v2 = 277,
	CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoD_v2_ptds = 397,
	CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoD_v2 = 276,
	CUPTI_DRIVER_TRACE_CBID_cuMemcpyPeerAsync = 319,
	CUPTI_DRIVER_TRACE_CBID_cuMemcpyPeer = 318,
	CUPTI_DRIVER_TRACE_CBID_cuMemcpy_ptds = 408,
	CUPTI_DRIVER_TRACE_CBID_cuMemcpy = 305,
	CUPTI_DRIVER_TRACE_CBID_cuMemFreeAsync_ptsz = 601,
	CUPTI_DRIVER_TRACE_CBID_cuMemFreeAsync = 600,
	CUPTI_DRIVER_TRACE_CBID_cuMemFree_v2 = 245,
	CUPTI_DRIVER_TRACE_CBID_cuMemHostGetDevicePointer_v2 = 247,
	CUPTI_DRIVER_TRACE_CBID_cuMemMap = 551,
	CUPTI_DRIVER_TRACE_CBID_cuMemsetD16Async_ptsz = 429,
	CUPTI_DRIVER_TRACE_CBID_cuMemsetD16Async = 218,
	CUPTI_DRIVER_TRACE_CBID_cuMemsetD16_v2_ptds = 412,
	CUPTI_DRIVER_TRACE_CBID_cuMemsetD16_v2 = 250,
	CUPTI_DRIVER_TRACE_CBID_cuMemsetD2D16Async = 224,
	CUPTI_DRIVER_TRACE_CBID_cuMemsetD2D16_v2 = 253,
	CUPTI_DRIVER_TRACE_CBID_cuMemsetD2D32Async = 226,
	CUPTI_DRIVER_TRACE_CBID_cuMemsetD2D32_v2 = 254,
	CUPTI_DRIVER_TRACE_CBID_cuMemsetD2D8Async = 222,
	CUPTI_DRIVER_TRACE_CBID_cuMemsetD2D8_v2 = 252,
	CUPTI_DRIVER_TRACE_CBID_cuMemsetD32Async_ptsz = 430,
	CUPTI_DRIVER_TRACE_CBID_cuMemsetD32Async = 220,
	CUPTI_DRIVER_TRACE_CBID_cuMemsetD32_v2_ptds = 413,
	CUPTI_DRIVER_TRACE_CBID_cuMemsetD32_v2 = 251,
	CUPTI_DRIVER_TRACE_CBID_cuMemsetD8Async_ptsz = 428,
	CUPTI_DRIVER_TRACE_CBID_cuMemsetD8Async = 216,
	CUPTI_DRIVER_TRACE_CBID_cuMemsetD8_v2_ptds = 411,
	CUPTI_DRIVER_TRACE_CBID_cuMemsetD8_v2 = 249,
	CUPTI_DRIVER_TRACE_CBID_cuModuleGetGlobal_v2 = 241,
	CUPTI_DRIVER_TRACE_CBID_cuStreamAddCallback_ptsz = 437,
	CUPTI_DRIVER_TRACE_CBID_cuStreamAddCallback = 346,
	CUPTI_DRIVER_TRACE_CBID_cuStreamSynchronize_ptsz = 440,
	CUPTI_DRIVER_TRACE_CBID_cuStreamSynchronize = 126,
	CUPTI_DRIVER_TRACE_CBID_cuStreamWaitEvent_ptsz = 436,
	CUPTI_DRIVER_TRACE_CBID_cuStreamWaitEvent = 295,
};

typedef struct { CUdeviceptr *dptr; size_t bytesize; } cuMemAlloc_v2_params;
typedef struct { CUdeviceptr *dptr; size_t *pPitch; size_t WidthInBytes; size_t Height; unsigned int ElementSizeBytes; } cuMemAllocPitch_v2_params;
typedef struct { CUdeviceptr *dptr; size_t bytesize; CUstream hStream; } cuMemAllocAsync_params;
typedef struct { CUdeviceptr *dptr; size_t bytesize; CUmemoryPool pool; CUstream hStream; } cuMemAllocFromPoolAsync_params;
typedef struct { CUdeviceptr *dptr; size_t bytesize; unsigned int flags; } cuMemAllocManaged_params;
typedef struct { CUdeviceptr *pdptr; void *p; unsigned int Flags; } cuMemHostGetDevicePointer_v2_params;
typedef struct { CUdeviceptr *ptr; size_t size; size_t alignment; CUdeviceptr addr; unsigned long long flags; } cuMemAddressReserve_params;
typedef struct { CUdeviceptr *dptr; size_t *bytes; CUmodule hmod; const char *name; } cuModuleGetGlobal_v2_params;
typedef struct { CUdeviceptr *dptr; size_t *bytes; CUlibrary library; const char *name; } cuLibraryGetGlobal_params;
typedef struct { CUdeviceptr dptr; } cuMemFree_v2_params;
typedef struct { CUdeviceptr dptr; CUstream hStream; } cuMemFreeAsync_params;
typedef struct { CUdeviceptr dstDevice; const void *srcHost; size_t ByteCount; } cuMemcpyHtoD_v2_params;
typedef struct { CUdeviceptr dstDevice; const void *srcHost; size_t ByteCount; CUstream hStream; } cuMemcpyHtoDAsync_v2_params;
typedef struct { void *dstHost; CUdeviceptr srcDevice; size_t ByteCount; } cuMemcpyDtoH_v2_params;
typedef struct { CUdeviceptr dstDevice; CUdeviceptr srcDevice; size_t ByteCount; } cuMemcpyDtoD_v2_params;
typedef struct { CUdeviceptr dstDevice; CUdeviceptr srcDevice; size_t ByteCount; CUstream hStream; } cuMemcpyDtoDAsync_v2_params;
typedef struct { CUdeviceptr dst; CUdeviceptr src; size_t ByteCount; } cuMemcpy_params;
typedef struct { CUdeviceptr dst; CUdeviceptr src; size_t ByteCount; CUstream hStream; } cuMemcpyAsync_params;
typedef struct { CUdeviceptr dstDevice; unsigned char uc; size_t N; } cuMemsetD8_v2_params;
typedef struct { CUdeviceptr dstDevice; unsigned char uc; size_t N; CUstream hStream; } cuMemsetD8Async_params;
typedef struct { CUdeviceptr dstDevice; unsigned short us; size_t N; } cuMemsetD16_v2_params;
typedef struct { CUdeviceptr dstDevice; unsigned short us; size_t N; CUstream hStream; } cuMemsetD16Async_params;
typedef struct { CUdeviceptr dstDevice; unsigned int ui; size_t N; } cuMemsetD32_v2_params;
typedef struct { CUdeviceptr dstDevice; unsigned int ui; size_t N; CUstream hStream; } cuMemsetD32Async_params;
typedef struct { CUfunction hfunc; CUfunction_attribute attrib; int value; } cuFuncSetAttribute_params;
typedef struct { CUfunction_attribute attrib; int val; CUkernel kernel; CUdevice dev; } cuKernelSetAttribute_params;
typedef struct { CUfunction hfunc; CUfunc_cache config; } cuFuncSetCacheConfig_params;
typedef struct { CUkernel kernel; CUfunc_cache config; CUdevice dev; } cuKernelSetCacheConfig_params;
#endif
