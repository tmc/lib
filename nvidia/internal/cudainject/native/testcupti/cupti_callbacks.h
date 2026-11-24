#ifndef CUDAPROF_TESTCUPTI_CALLBACKS_H
#define CUDAPROF_TESTCUPTI_CALLBACKS_H

#include "cupti_activity.h"

/* Declarations transcribed from CUDA 13.0
   targets/sbsa-linux/include/cupti_callbacks.h. cupti_agent.c static-asserts
   the CUpti_CallbackData layout, so this must match the real header byte for
   byte; the enumerator values below are additionally checked against the
   generated Go bindings in nvidia/cupti/enums.gen.go, which carry the same
   numbers, and are unchanged across CUDA 12.6 through 13.1. */

typedef enum {
	CUPTI_API_ENTER = 0,
	CUPTI_API_EXIT = 1,
	CUPTI_API_CBSITE_FORCE_INT = 0x7fffffff
} CUpti_ApiCallbackSite;

typedef enum {
	CUPTI_CB_DOMAIN_INVALID = 0,
	CUPTI_CB_DOMAIN_DRIVER_API = 1,
	CUPTI_CB_DOMAIN_RUNTIME_API = 2,
	CUPTI_CB_DOMAIN_RESOURCE = 3,
	CUPTI_CB_DOMAIN_SYNCHRONIZE = 4,
	CUPTI_CB_DOMAIN_NVTX = 5,
	CUPTI_CB_DOMAIN_STATE = 6,
	CUPTI_CB_DOMAIN_SIZE,
	CUPTI_CB_DOMAIN_FORCE_INT = 0x7fffffff
} CUpti_CallbackDomain;

/* The four callback ids capture-range gating triggers on. The runtime pair
   covers cudaProfilerStart/Stop; the driver pair covers a target that calls
   cuProfilerStart/Stop directly, which the runtime pair never sees. */
typedef enum {
	CUPTI_RUNTIME_TRACE_CBID_cudaGetDevice_v3020 = 17,
	CUPTI_RUNTIME_TRACE_CBID_cudaGraphKernelNodeSetParams_v10000 = 288,
	CUPTI_RUNTIME_TRACE_CBID_cudaGraphAddKernelNode_v10000 = 289,
	CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiate_v10000 = 310,
	CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_v10000 = 311,
	CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_ptsz_v10000 = 312,
	CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecKernelNodeSetParams_v10010 = 326,
	CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecDestroy_v10000 = 313,
	CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecUpdate_v10020 = 335,
	CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiateWithFlags_v11040 = 418,
	CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiateWithParams_v12000 = 436,
	CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiateWithParams_ptsz_v12000 = 437,
	CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiate_v12000 = 443,
	CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecChildGraphNodeSetParams_v11010 = 361,
	CUPTI_RUNTIME_TRACE_CBID_cudaGraphNodeSetParams_v12020 = 446,
	CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecNodeSetParams_v12020 = 447,
	CUPTI_RUNTIME_TRACE_CBID_cudaProfilerStart_v4000 = 171,
	CUPTI_RUNTIME_TRACE_CBID_cudaProfilerStop_v4000 = 172,
	CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000 = 211,
	CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_ptsz_v7000 = 214,
	CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_v9000 = 269,
	CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_ptsz_v9000 = 270,
	CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_v11060 = 430,
	CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_ptsz_v11060 = 431,
	CUPTI_RUNTIME_TRACE_CBID_cudaStreamBeginCapture_v10000 = 315,
	CUPTI_RUNTIME_TRACE_CBID_cudaStreamBeginCapture_ptsz_v10000 = 316,
	CUPTI_RUNTIME_TRACE_CBID_cudaStreamEndCapture_v10000 = 319,
	CUPTI_RUNTIME_TRACE_CBID_cudaStreamEndCapture_ptsz_v10000 = 320,
	CUPTI_RUNTIME_TRACE_CBID_cudaStreamBeginCaptureToGraph_v12030 = 452,
	CUPTI_RUNTIME_TRACE_CBID_cudaStreamBeginCaptureToGraph_ptsz_v12030 = 453,
	CUPTI_RUNTIME_TRACE_CBID_cudaMalloc_v3020 = 20,
	CUPTI_RUNTIME_TRACE_CBID_cudaFree_v3020 = 22,
	CUPTI_RUNTIME_TRACE_CBID_cudaMallocAsync_v11020 = 373,
	CUPTI_RUNTIME_TRACE_CBID_cudaMallocAsync_ptsz_v11020 = 374,
	CUPTI_RUNTIME_TRACE_CBID_cudaFreeAsync_v11020 = 375,
	CUPTI_RUNTIME_TRACE_CBID_cudaFreeAsync_ptsz_v11020 = 376,
	CUPTI_RUNTIME_TRACE_CBID_cudaMemPoolTrimTo_v11020 = 377,
	CUPTI_RUNTIME_TRACE_CBID_cudaMemPoolCreate_v11020 = 383,
	CUPTI_RUNTIME_TRACE_CBID_cudaMemPoolDestroy_v11020 = 384,
	CUPTI_RUNTIME_TRACE_CBID_cudaMallocFromPoolAsync_v11020 = 391,
	CUPTI_RUNTIME_TRACE_CBID_cudaMallocFromPoolAsync_ptsz_v11020 = 392
} CUpti_runtime_api_trace_cbid_subset;

typedef enum {
	CUPTI_DRIVER_TRACE_CBID_cuGraphCreate = 501,
	CUPTI_DRIVER_TRACE_CBID_cuCtxGetCurrent = 304,
	CUPTI_DRIVER_TRACE_CBID_cuStreamIsCapturing = 499,
	CUPTI_DRIVER_TRACE_CBID_cuMemRangeGetAttribute=471,
 CUPTI_DRIVER_TRACE_CBID_cuMemAdvise_v2=715,
 CUPTI_DRIVER_TRACE_CBID_cuMemPrefetchAsync_v2=716,
 CUPTI_DRIVER_TRACE_CBID_cuMemPrefetchAsync_v2_ptsz=717,
 CUPTI_DRIVER_TRACE_CBID_cuStreamEndCapture = 497,
	CUPTI_DRIVER_TRACE_CBID_cuStreamEndCapture_ptsz = 498,
	CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture = 495,
	CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture_ptsz = 496,
	CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture_v2 = 539,
	CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture_v2_ptsz = 540,
	CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCaptureToGraph = 720,
	CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCaptureToGraph_ptsz = 721,
	CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiate = 513,
	CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiate_v2 = 578,
	CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithFlags = 643,
	CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithParams = 656,
	CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithParams_ptsz = 657,
	CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch = 514,
	CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz = 515,
	CUPTI_DRIVER_TRACE_CBID_cuGraphExecDestroy = 516,
	CUPTI_DRIVER_TRACE_CBID_cuGraphDestroy = 517,
	CUPTI_DRIVER_TRACE_CBID_cuGraphAddKernelNode = 502,
	CUPTI_DRIVER_TRACE_CBID_cuGraphAddKernelNode_v2 = 689,
	CUPTI_DRIVER_TRACE_CBID_cuGraphExecChildGraphNodeSetParams = 586,
	CUPTI_DRIVER_TRACE_CBID_cuGraphExecKernelNodeSetParams = 538,
	CUPTI_DRIVER_TRACE_CBID_cuGraphExecKernelNodeSetParams_v2 = 692,
	CUPTI_DRIVER_TRACE_CBID_cuGraphExecNodeSetParams = 714,
	CUPTI_DRIVER_TRACE_CBID_cuGraphExecUpdate = 561,
	CUPTI_DRIVER_TRACE_CBID_cuGraphExecUpdate_v2 = 696,
	CUPTI_DRIVER_TRACE_CBID_cuGraphKernelNodeSetParams = 521,
	CUPTI_DRIVER_TRACE_CBID_cuGraphKernelNodeSetParams_v2 = 691,
	CUPTI_DRIVER_TRACE_CBID_cuGraphNodeSetParams = 713,
	CUPTI_DRIVER_TRACE_CBID_cuCtxCreate = 10,
	CUPTI_DRIVER_TRACE_CBID_cuCtxPushCurrent = 14,
	CUPTI_DRIVER_TRACE_CBID_cuModuleLoad = 18,
	CUPTI_DRIVER_TRACE_CBID_cuModuleLoadData = 19,
	CUPTI_DRIVER_TRACE_CBID_cuModuleLoadDataEx = 20,
	CUPTI_DRIVER_TRACE_CBID_cuModuleLoadFatBinary = 21,
	CUPTI_DRIVER_TRACE_CBID_cuModuleGetFunction = 23,
	CUPTI_DRIVER_TRACE_CBID_cuCtxCreate_v2 = 235,
	CUPTI_DRIVER_TRACE_CBID_cuCtxSetCurrent = 303,
	CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel = 307,
	CUPTI_DRIVER_TRACE_CBID_cuProfilerStart = 308,
	CUPTI_DRIVER_TRACE_CBID_cuProfilerStop = 309,
	CUPTI_DRIVER_TRACE_CBID_cuCtxPushCurrent_v2 = 323,
	CUPTI_DRIVER_TRACE_CBID_cuDevicePrimaryCtxRetain = 386,
	CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz = 442,
	CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel = 477,
	CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz = 478,
	CUPTI_DRIVER_TRACE_CBID_cuCtxCreate_v3 = 645,
	CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx = 652,
	CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz = 653,
	CUPTI_DRIVER_TRACE_CBID_cuLibraryLoadData = 678,
	CUPTI_DRIVER_TRACE_CBID_cuLibraryLoadFromFile = 679,
	CUPTI_DRIVER_TRACE_CBID_cuLibraryGetKernel = 681,
	CUPTI_DRIVER_TRACE_CBID_cuKernelGetFunction = 683,
	CUPTI_DRIVER_TRACE_CBID_cuMemAlloc = 29,
	CUPTI_DRIVER_TRACE_CBID_cuMemFree = 33,
	CUPTI_DRIVER_TRACE_CBID_cuMemAddressFree = 548,
	CUPTI_DRIVER_TRACE_CBID_cuMemCreate = 549,
	CUPTI_DRIVER_TRACE_CBID_cuMemRelease = 550,
	CUPTI_DRIVER_TRACE_CBID_cuMemUnmap = 552,
	CUPTI_DRIVER_TRACE_CBID_cuMemPoolTrimTo = 602,
	CUPTI_DRIVER_TRACE_CBID_cuMemPoolCreate = 607,
	CUPTI_DRIVER_TRACE_CBID_cuMemPoolDestroy = 608,
} CUpti_driver_api_trace_cbid_subset;

/* The resource callback ids module attribution follows. A module is announced
   here and nowhere else: the activity record of a kernel names the kernel and
   not the image it was loaded from. */
typedef enum {
	CUPTI_CBID_RESOURCE_CONTEXT_CREATED = 1,
	CUPTI_CBID_RESOURCE_CU_INIT_FINISHED = 5,
	CUPTI_CBID_RESOURCE_MODULE_LOADED = 6,
	CUPTI_CBID_RESOURCE_GRAPHNODE_CREATED = 13,
	CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED = 20,
	CUPTI_CBID_RESOURCE_GRAPH_NODE_UPDATED = 22,
	CUPTI_CBID_RESOURCE_GRAPH_NODE_SET_PARAMS = 23
} CUpti_CallbackIdResource;

typedef enum {
	CUPTI_CBID_STATE_INVALID = 0,
	CUPTI_CBID_STATE_FATAL_ERROR = 1,
	CUPTI_CBID_STATE_ERROR = 2,
	CUPTI_CBID_STATE_WARNING = 3
} CUpti_CallbackIdState;

typedef struct {
	struct {
		CUptiResult result;
		const char *message;
	} notification;
} CUpti_StateData;

/* The driver handles module attribution threads together. They are opaque
   pointers to the agent, which never dereferences one: a handle is only ever
   compared against another handle. */
typedef struct CUmod_st *CUmodule;
typedef struct CUfunc_st *CUfunction;
typedef struct CUlib_st *CUlibrary;
typedef struct CUkern_st *CUkernel;
typedef struct CUstream_st *CUstream;
typedef struct CUevent_st *CUevent;
typedef struct { CUevent *phEvent; unsigned int Flags; } cuEventCreate_params;
typedef struct { CUevent hEvent; CUstream hStream; } cuEventRecord_params;
typedef struct { CUevent hEvent; CUstream hStream; unsigned int flags; } cuEventRecordWithFlags_params;
typedef struct { CUevent hEvent; } cuEventSynchronize_params;
typedef struct { CUevent hEvent; } cuEventDestroy_v2_params;
typedef struct { CUstream *phStream; unsigned int Flags; } cuStreamCreate_params;
typedef struct { CUstream *phStream; unsigned int flags; int priority; } cuStreamCreateWithPriority_params;
typedef struct { CUstream hStream; } cuStreamSynchronize_params;
typedef struct { CUstream hStream; } cuStreamDestroy_v2_params;
typedef struct { CUstream hStream; CUevent hEvent; unsigned int Flags; } cuStreamWaitEvent_params;
typedef struct { void *dstHost; unsigned long long srcDevice; size_t ByteCount; CUstream hStream; } cuMemcpyDtoHAsync_v2_params;
/* Stream capture and the launch configurations, from CUDA 13.4
   include/cuda.h and include/driver_types.h. */
typedef enum {
	CU_STREAM_CAPTURE_STATUS_NONE = 0,
	CU_STREAM_CAPTURE_STATUS_ACTIVE = 1,
	CU_STREAM_CAPTURE_STATUS_INVALIDATED = 2
} CUstreamCaptureStatus;
#define CU_STREAM_LEGACY ((CUstream)0x1)
#define CU_STREAM_PER_THREAD ((CUstream)0x2)
typedef struct CUlaunchAttribute_st CUlaunchAttribute;
typedef struct CUlaunchConfig_st {
	unsigned int gridDimX;
	unsigned int gridDimY;
	unsigned int gridDimZ;
	unsigned int blockDimX;
	unsigned int blockDimY;
	unsigned int blockDimZ;
	unsigned int sharedMemBytes;
	CUstream hStream;
	CUlaunchAttribute *attrs;
	unsigned int numAttrs;
} CUlaunchConfig;
typedef struct { unsigned int x, y, z; } dim3;
typedef struct cudaLaunchAttribute_st cudaLaunchAttribute;
typedef struct cudaLaunchConfig_st {
	dim3 gridDim;
	dim3 blockDim;
	size_t dynamicSmemBytes;
	CUstream stream;
	cudaLaunchAttribute *attrs;
	unsigned int numAttrs;
} cudaLaunchConfig_t;
typedef int CUjit_option;
typedef int CUlibraryOption;

typedef uint32_t CUpti_CallbackId;
typedef struct CUpti_Subscriber_st *CUpti_SubscriberHandle;

typedef void (*CUpti_CallbackFunc)(void *userdata, CUpti_CallbackDomain domain, CUpti_CallbackId cbid, const void *cbdata);

typedef struct {
	CUpti_ApiCallbackSite callbackSite;
	const char *functionName;
	const void *functionParams;
	void *functionReturnValue;
	const char *symbolName;
	CUcontext context;
	uint32_t contextUid;
	uint64_t *correlationData;
	uint32_t correlationId;
} CUpti_CallbackData;

typedef struct {
	CUcontext context;
	union {
		CUstream stream;
	} resourceHandle;
	void *resourceDescriptor;
} CUpti_ResourceData;

typedef struct {
	uint32_t moduleId;
	size_t cubinSize;
	const char *pCubin;
} CUpti_ModuleResourceData;

/* The driver parameter blocks the agent reads, transcribed from CUDA 13.0
   targets/sbsa-linux/include/generated_cuda_meta.h. Only the leading fields
   the agent reads have to match, but the whole block is carried so the next
   field it needs is already right. */
typedef struct {
	CUmodule *module;
	const char *fname;
} cuModuleLoad_params;

typedef struct {
	CUfunction *hfunc;
	CUmodule hmod;
	const char *name;
} cuModuleGetFunction_params;

typedef struct {
	CUfunction f;
	unsigned int gridDimX;
	unsigned int gridDimY;
	unsigned int gridDimZ;
	unsigned int blockDimX;
	unsigned int blockDimY;
	unsigned int blockDimZ;
	unsigned int sharedMemBytes;
	CUstream hStream;
	void **kernelParams;
	void **extra;
} cuLaunchKernel_params;

typedef struct {
	const CUlaunchConfig *config;
	CUfunction f;
	void **kernelParams;
	void **extra;
} cuLaunchKernelEx_params;

typedef struct {
	CUfunction f;
	unsigned int gridDimX;
	unsigned int gridDimY;
	unsigned int gridDimZ;
	unsigned int blockDimX;
	unsigned int blockDimY;
	unsigned int blockDimZ;
	unsigned int sharedMemBytes;
	CUstream hStream;
	void **kernelParams;
} cuLaunchCooperativeKernel_params;

/* The extra array's keys, from CUDA 13.4 include/cuda.h. */
#define CU_LAUNCH_PARAM_END_AS_INT 0x00
#define CU_LAUNCH_PARAM_END ((void *)CU_LAUNCH_PARAM_END_AS_INT)
#define CU_LAUNCH_PARAM_BUFFER_POINTER_AS_INT 0x01
#define CU_LAUNCH_PARAM_BUFFER_POINTER ((void *)CU_LAUNCH_PARAM_BUFFER_POINTER_AS_INT)
#define CU_LAUNCH_PARAM_BUFFER_SIZE_AS_INT 0x02
#define CU_LAUNCH_PARAM_BUFFER_SIZE ((void *)CU_LAUNCH_PARAM_BUFFER_SIZE_AS_INT)

typedef struct {
	CUlibrary *library;
	const void *code;
	CUjit_option *jitOptions;
	void **jitOptionsValues;
	unsigned int numJitOptions;
	CUlibraryOption *libraryOptions;
	void **libraryOptionValues;
	unsigned int numLibraryOptions;
} cuLibraryLoadData_params;

typedef struct {
	CUkernel *pKernel;
	CUlibrary library;
	const char *name;
} cuLibraryGetKernel_params;

typedef struct {
	CUfunction *pFunc;
	CUkernel kernel;
} cuKernelGetFunction_params;

/* The runtime parameter blocks, transcribed from CUDA 13.4
   include/generated_cuda_runtime_api_meta.h. */
typedef struct {
	const void *func;
	dim3 gridDim;
	dim3 blockDim;
	void **args;
	size_t sharedMem;
	CUstream stream;
} cudaLaunchKernel_v7000_params;

typedef struct {
	const cudaLaunchConfig_t *config;
	const void *func;
	void **args;
} cudaLaunchKernelExC_v11060_params;

typedef struct {
	const void *func;
	dim3 gridDim;
	dim3 blockDim;
	void **args;
	size_t sharedMem;
	CUstream stream;
} cudaLaunchCooperativeKernel_v9000_params;

CUptiResult cuptiSubscribe(CUpti_SubscriberHandle *subscriber, CUpti_CallbackFunc callback, void *userdata);
CUptiResult cuptiUnsubscribe(CUpti_SubscriberHandle subscriber);
CUptiResult cuptiEnableCallback(uint32_t enable, CUpti_SubscriberHandle subscriber, CUpti_CallbackDomain domain, CUpti_CallbackId cbid);
CUptiResult cuptiEnableDomain(uint32_t enable, CUpti_SubscriberHandle subscriber, CUpti_CallbackDomain domain);

/* Graph identity declarations read by the producer. The stub treats a
   non-null node handle as its stable CUPTI id. */
typedef struct CUgraph_st *CUgraph;
typedef struct CUgraphNode_st *CUgraphNode;
typedef struct CUgraphExec_st *CUgraphExec;
typedef int CUresult;
#define CUDA_SUCCESS 0
#define CUDA_ERROR_INVALID_VALUE 1
#define CUDA_ERROR_STREAM_CAPTURE_INVALIDATED 901
typedef struct {
	CUgraph graph;
	CUgraph originalGraph;
	CUgraphNode node;
	CUgraphNode originalNode;
	int nodeType;
	CUgraphNode dependency;
	CUgraphExec graphExec;
} CUpti_GraphData;
/* Kernel node parameters, from CUDA 13.4 include/cuda.h, unchanged since
   12.8. CUDA_KERNEL_NODE_PARAMS is _v2; _v3, a distinct type, has the
   same members. */
typedef struct CUctx_st *CUcontext;
typedef struct {
	CUfunction func;
	unsigned int gridDimX, gridDimY, gridDimZ;
	unsigned int blockDimX, blockDimY, blockDimZ;
	unsigned int sharedMemBytes;
	void **kernelParams;
	void **extra;
} CUDA_KERNEL_NODE_PARAMS_v1;
typedef struct {
	CUfunction func;
	unsigned int gridDimX, gridDimY, gridDimZ;
	unsigned int blockDimX, blockDimY, blockDimZ;
	unsigned int sharedMemBytes;
	void **kernelParams;
	void **extra;
	CUkernel kern;
	CUcontext ctx;
} CUDA_KERNEL_NODE_PARAMS_v2;
typedef CUDA_KERNEL_NODE_PARAMS_v2 CUDA_KERNEL_NODE_PARAMS;
typedef struct {
	CUfunction func;
	unsigned int gridDimX, gridDimY, gridDimZ;
	unsigned int blockDimX, blockDimY, blockDimZ;
	unsigned int sharedMemBytes;
	void **kernelParams;
	void **extra;
	CUkernel kern;
	CUcontext ctx;
} CUDA_KERNEL_NODE_PARAMS_v3;
typedef enum { CU_GRAPH_NODE_TYPE_KERNEL = 0, CU_GRAPH_NODE_TYPE_MEMCPY = 1 } CUgraphNodeType;
typedef struct {
	CUgraphNodeType type;
	int reserved0[3];
	union {
		long long reserved1[29];
		CUDA_KERNEL_NODE_PARAMS_v3 kernel;
	};
	long long reserved2;
} CUgraphNodeParams;
typedef struct CUgraphDeviceUpdatableNode_st *CUgraphDeviceNode;
typedef enum { CU_LAUNCH_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE = 13 } CUlaunchAttributeID;
typedef CUlaunchAttributeID CUkernelNodeAttrID;
typedef union {
	char pad[64];
	struct { int deviceUpdatable; CUgraphDeviceNode devNode; } deviceUpdatableKernelNode;
} CUlaunchAttributeValue;
typedef CUlaunchAttributeValue CUkernelNodeAttrValue;
#define CUDA_GRAPH_INSTANTIATE_FLAG_DEVICE_LAUNCH 4
typedef struct { unsigned long long flags; CUstream hUploadStream; CUgraphNode hErrNode_out; int result_out; } CUDA_GRAPH_INSTANTIATE_PARAMS;
typedef struct {
	CUgraphNode *phGraphNode;
	CUgraph hGraph;
	const CUgraphNode *dependencies;
	size_t numDependencies;
	const CUDA_KERNEL_NODE_PARAMS_v1 *nodeParams;
} cuGraphAddKernelNode_params;
typedef struct {
	CUgraphNode *phGraphNode;
	CUgraph hGraph;
	const CUgraphNode *dependencies;
	size_t numDependencies;
	const CUDA_KERNEL_NODE_PARAMS *nodeParams;
} cuGraphAddKernelNode_v2_params;

typedef struct { CUgraph *phGraph; unsigned flags; } cuGraphCreate_params;
typedef struct { CUstream hStream; CUgraph *phGraph; } cuStreamEndCapture_params;
typedef cuStreamEndCapture_params cuStreamEndCapture_ptsz_params;
typedef struct { CUgraphExec *phGraphExec; CUgraph hGraph; CUgraphNode *phErrorNode; char *logBuffer; size_t bufferSize; } cuGraphInstantiate_params;
typedef cuGraphInstantiate_params cuGraphInstantiate_v2_params;
typedef struct { CUgraphExec *phGraphExec; CUgraph hGraph; unsigned long long flags; } cuGraphInstantiateWithFlags_params;
typedef struct { CUgraphExec *phGraphExec; CUgraph hGraph; CUDA_GRAPH_INSTANTIATE_PARAMS *instantiateParams; } cuGraphInstantiateWithParams_params;
typedef cuGraphInstantiateWithParams_params cuGraphInstantiateWithParams_ptsz_params;
typedef struct { CUgraphExec hGraph; CUstream hStream; } cuGraphLaunch_params;
typedef struct { CUgraphExec hGraphExec; CUstream hStream; } cuGraphLaunch_ptsz_params;
typedef uint64_t CUdeviceptr;
typedef uint32_t CUdeviceptr_v1;
typedef unsigned long long CUmemGenericAllocationHandle;
typedef struct CUmemPoolHandle_st *CUmemoryPool;
typedef CUmemoryPool cudaMemPool_t;
typedef int CUmem_range_attribute;
typedef int CUmem_advise;
typedef struct {int type,id;} CUmemLocation;
typedef struct {void *data;size_t dataSize;CUmem_range_attribute attribute;CUdeviceptr devPtr;size_t count;} cuMemRangeGetAttribute_params;
typedef struct {CUdeviceptr devPtr;size_t count;CUmem_advise advice;CUmemLocation location;} cuMemAdvise_v2_params;
typedef struct {CUdeviceptr devPtr;size_t count;CUmemLocation location;unsigned flags;CUstream hStream;} cuMemPrefetchAsync_v2_params;
/* Driver memory timeline parameter blocks (generated_cuda_meta.h). */
typedef struct {CUdeviceptr_v1 *dptr; unsigned int bytesize;} cuMemAlloc_params;
typedef struct {CUdeviceptr_v1 dptr;} cuMemFree_params;
typedef struct {CUmemGenericAllocationHandle *handle; size_t size; const void *prop; unsigned long long flags;} cuMemCreate_params;
typedef struct {CUmemGenericAllocationHandle handle;} cuMemRelease_params;
typedef struct {CUdeviceptr ptr; size_t size; size_t offset; CUmemGenericAllocationHandle handle; unsigned long long flags;} cuMemMap_params;
typedef struct {CUdeviceptr ptr; size_t size;} cuMemUnmap_params;
typedef struct {CUdeviceptr ptr; size_t size;} cuMemAddressFree_params;
typedef struct {CUmemoryPool *pool; const void *poolProps;} cuMemPoolCreate_params;
typedef struct {CUmemoryPool pool;} cuMemPoolDestroy_params;
typedef struct {CUmemoryPool pool; size_t minBytesToKeep;} cuMemPoolTrimTo_params;
typedef struct {CUstream hStream; int mode;} cuStreamBeginCapture_v2_params;
/* Runtime memory timeline parameter blocks (generated_cuda_runtime_api_meta.h). */
typedef struct {void **devPtr; size_t size;} cudaMalloc_v3020_params;
typedef struct {void *devPtr;} cudaFree_v3020_params;
typedef struct {void **devPtr; size_t size; CUstream hStream;} cudaMallocAsync_v11020_params;
typedef struct {void **devPtr; size_t size; cudaMemPool_t memPool; CUstream stream;} cudaMallocFromPoolAsync_v11020_params;
typedef struct {void *devPtr; CUstream hStream;} cudaFreeAsync_v11020_params;
typedef struct {cudaMemPool_t *memPool; const void *poolProps;} cudaMemPoolCreate_v11020_params;
typedef struct {cudaMemPool_t memPool;} cudaMemPoolDestroy_v11020_params;
typedef struct {cudaMemPool_t memPool; size_t minBytesToKeep;} cudaMemPoolTrimTo_v11020_params;
typedef struct {CUstream stream; int mode;} cudaStreamBeginCapture_v10000_params;
typedef struct {CUstream stream; CUgraph *pGraph;} cudaStreamEndCapture_v10000_params;
typedef struct { CUgraphExec hGraphExec; } cuGraphExecDestroy_params;
typedef struct { CUgraph *phGraphClone; CUgraph originalGraph; } cuGraphClone_params;
typedef struct { CUgraphNode *phGraphNode; CUgraph hGraph; const CUgraphNode *dependencies; size_t numDependencies; CUgraph childGraph; } cuGraphAddChildGraphNode_params;
typedef struct { CUgraphNode hNode; CUgraph *phGraph; } cuGraphChildGraphNodeGetGraph_params;
typedef struct { CUgraph hGraph; } cuGraphDestroy_params;
typedef int CUgraphExecUpdateResult;
typedef struct { CUgraphExecUpdateResult result; CUgraphNode errorNode, errorFromNode; } CUgraphExecUpdateResultInfo;
typedef struct { CUgraphExec hGraphExec; CUgraph hGraph; CUgraphNode *hErrorNode_out; CUgraphExecUpdateResult *updateResult_out; } cuGraphExecUpdate_params;
typedef struct { CUgraphExec hGraphExec; CUgraph hGraph; CUgraphExecUpdateResultInfo *resultInfo; } cuGraphExecUpdate_v2_params;
typedef struct { CUgraphExec hGraphExec; CUgraphNode hNode; const CUDA_KERNEL_NODE_PARAMS_v1 *nodeParams; } cuGraphExecKernelNodeSetParams_params;
typedef struct { CUgraphExec hGraphExec; CUgraphNode hNode; const CUDA_KERNEL_NODE_PARAMS *nodeParams; } cuGraphExecKernelNodeSetParams_v2_params;
typedef struct { CUgraphNode hNode; const CUDA_KERNEL_NODE_PARAMS_v1 *nodeParams; } cuGraphKernelNodeSetParams_params;
typedef struct { CUgraphNode hNode; const CUDA_KERNEL_NODE_PARAMS *nodeParams; } cuGraphKernelNodeSetParams_v2_params;
typedef struct { CUgraphExec hGraphExec; CUgraphNode hNode; CUgraphNodeParams *nodeParams; } cuGraphExecNodeSetParams_params;
typedef struct { CUgraphNode hNode; CUkernelNodeAttrID attr; CUkernelNodeAttrValue *value_out; } cuGraphKernelNodeGetAttribute_params;
typedef CUgraphExec cudaGraphExec_t;
typedef CUgraph cudaGraph_t;
typedef CUgraphNode cudaGraphNode_t;
typedef CUstream cudaStream_t;

/* The runtime's, from CUDA 13.4 include/driver_types.h and
   generated_cuda_runtime_api_meta.h. */
struct cudaKernelNodeParams {
	void *func;
	dim3 gridDim;
	dim3 blockDim;
	unsigned int sharedMemBytes;
	void **kernelParams;
	void **extra;
};
typedef struct { cudaGraphNode_t *pGraphNode; cudaGraph_t graph; const cudaGraphNode_t *pDependencies; size_t numDependencies; const struct cudaKernelNodeParams *pNodeParams; } cudaGraphAddKernelNode_v10000_params;
typedef struct { cudaGraphNode_t node; const struct cudaKernelNodeParams *pNodeParams; } cudaGraphKernelNodeSetParams_v10000_params;
typedef struct { cudaGraphExec_t graphExec; cudaStream_t stream; } cudaGraphLaunch_v10000_params;
typedef cudaGraphLaunch_v10000_params cudaGraphLaunch_ptsz_v10000_params;
typedef struct { unsigned long long flags; cudaStream_t uploadStream; cudaGraphNode_t errNode_out; int result_out; } cudaGraphInstantiateParams;
typedef struct { cudaGraphExec_t *pGraphExec; cudaGraph_t graph; unsigned long long flags; } cudaGraphInstantiate_v12000_params;
typedef struct { cudaGraphExec_t *pGraphExec; cudaGraph_t graph; unsigned long long flags; } cudaGraphInstantiateWithFlags_v11040_params;
typedef struct { cudaGraphExec_t *pGraphExec; cudaGraph_t graph; cudaGraphInstantiateParams *instantiateParams; } cudaGraphInstantiateWithParams_v12000_params;
typedef cudaGraphInstantiateWithParams_v12000_params cudaGraphInstantiateWithParams_ptsz_v12000_params;
typedef struct { cudaGraphExec_t graphExec; } cudaGraphExecDestroy_v10000_params;
typedef struct { cudaGraphExec_t hGraphExec; cudaGraphNode_t node; const struct cudaKernelNodeParams *pNodeParams; } cudaGraphExecKernelNodeSetParams_v10010_params;
typedef struct { cudaGraphExec_t graphExec; cudaGraphNode_t node; void *nodeParams; } cudaGraphExecNodeSetParams_v12020_params;
typedef struct { cudaGraphExec_t hGraphExec; cudaGraph_t hGraph; void *resultInfo; } cudaGraphExecUpdate_v10020_params;

CUptiResult cuptiGetGraphNodeId(CUgraphNode node, uint64_t *id);
CUptiResult cuptiGetGraphExecId(CUgraphExec graphExec, uint32_t *id);
#endif
