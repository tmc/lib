#ifndef CUDAPROF_TESTCUPTI_ACTIVITY_H
#define CUDAPROF_TESTCUPTI_ACTIVITY_H

#include <stddef.h>
#include <stdint.h>

#define CUPTIAPI
#define CUPTI_TIMESTAMP_UNKNOWN ((uint64_t)0)

typedef struct CUctx_st *CUcontext;

typedef enum {
	CUPTI_SUCCESS = 0,
	CUPTI_ERROR_NOT_SUPPORTED = 1,
	CUPTI_ERROR_INVALID_PARAMETER = 2,
	CUPTI_ERROR_MAX_LIMIT_REACHED = 3,
	CUPTI_ERROR_OUT_OF_MEMORY = 8,
	CUPTI_ERROR_UNKNOWN = 999
} CUptiResult;

typedef enum {
	CUPTI_ACTIVITY_KIND_INVALID = 0,
	CUPTI_ACTIVITY_KIND_MEMCPY = 1,
	CUPTI_ACTIVITY_KIND_MEMSET = 2,
	CUPTI_ACTIVITY_KIND_KERNEL = 3,
	CUPTI_ACTIVITY_KIND_DRIVER = 4,
	CUPTI_ACTIVITY_KIND_RUNTIME = 5,
	CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL = 6,
	CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION = 7,
	CUPTI_ACTIVITY_KIND_MARKER = 12,
	CUPTI_ACTIVITY_KIND_OVERHEAD = 17,
	CUPTI_ACTIVITY_KIND_MEMCPY2 = 22,
 CUPTI_ACTIVITY_KIND_UNIFIED_MEMORY_COUNTER = 25,
	CUPTI_ACTIVITY_KIND_SYNCHRONIZATION = 38,
	CUPTI_ACTIVITY_KIND_GRAPH_TRACE = 51,
	/* A kind the producer has no decode branch for, and never will. CUPTI's
	   own kinds are a dense enum -- CUDA 13 reaches the low nineties -- so a
	   value five orders of magnitude above the top of that range cannot
	   collide with a real kind this agent later learns to decode. That
	   non-collision is the point: the control has to stay a control after
	   MEMSET, SYNCHRONIZATION and whatever follows them are all handled. */
	CUPTI_ACTIVITY_KIND_TEST_UNDECODED = 9000000
} CUpti_ActivityKind;

/* NVTX reaches CUPTI as three separate marker records rather than as one
   range: a range opens with a START record and closes with an END record
   carrying the same id, and a point event arrives alone as INSTANTANEOUS.
   Nothing in a single record says how long anything took. */
typedef enum {
	CUPTI_ACTIVITY_FLAG_NONE = 0,
	CUPTI_ACTIVITY_FLAG_MARKER_INSTANTANEOUS = 1 << 0,
	CUPTI_ACTIVITY_FLAG_MARKER_START = 1 << 1,
	CUPTI_ACTIVITY_FLAG_MARKER_END = 1 << 2
} CUpti_ActivityFlag;

typedef enum {
	CUPTI_ACTIVITY_OBJECT_UNKNOWN = 0,
	CUPTI_ACTIVITY_OBJECT_PROCESS = 1,
	CUPTI_ACTIVITY_OBJECT_THREAD = 2,
	CUPTI_ACTIVITY_OBJECT_DEVICE = 3,
	CUPTI_ACTIVITY_OBJECT_CONTEXT = 4,
	CUPTI_ACTIVITY_OBJECT_STREAM = 5
} CUpti_ActivityObjectKind;

typedef union {
	struct { uint32_t processId, threadId; } pt;
	struct { uint32_t deviceId, contextId, streamId; } dcs;
} CUpti_ActivityObjectKindId;

typedef enum {
	CUPTI_EXTERNAL_CORRELATION_KIND_UNKNOWN = 0,
	CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0 = 1
} CUpti_ExternalCorrelationKind;

typedef struct { CUpti_ActivityKind kind; } CUpti_Activity;

typedef struct {
	CUpti_ActivityKind kind;
	const char *name;
	uint64_t start, end, queued, submitted;
	uint32_t deviceId, contextId, streamId, correlationId;
	int32_t gridX, gridY, gridZ;
	int32_t blockX, blockY, blockZ;
	uint16_t registersPerThread;
	int32_t dynamicSharedMemory;
	uint32_t graphId;
	uint64_t graphNodeId;
	/* Launch-geometry fields, named as in the CUDA 13 header; the layout
	   here is the stub's own. */
	int32_t staticSharedMemory;
	uint32_t localMemoryPerThread;
	uint64_t localMemoryTotal_v2;
	uint8_t launchType;
	uint32_t sharedMemoryExecuted;
	uint32_t clusterX, clusterY, clusterZ;
} CUpti_ActivityKernel9;

typedef struct {
	CUpti_ActivityKind kind;
	const char *name;
	uint64_t start, end, queued, submitted;
	uint32_t deviceId, contextId, streamId, correlationId;
	int32_t gridX, gridY, gridZ;
	int32_t blockX, blockY, blockZ;
	uint16_t registersPerThread;
	int32_t dynamicSharedMemory;
	uint32_t graphId;
	uint64_t graphNodeId;
	/* Launch-geometry fields, named as in the CUDA 13 header; the layout
	   here is the stub's own. */
	int32_t staticSharedMemory;
	uint32_t localMemoryPerThread;
	uint64_t localMemoryTotal_v2;
	uint8_t launchType;
	uint32_t sharedMemoryExecuted;
	uint32_t clusterX, clusterY, clusterZ;
	uint8_t isDeviceLaunched;
} CUpti_ActivityKernel10;

typedef enum {
	CUPTI_ACTIVITY_MEMCPY_KIND_UNKNOWN = 0,
	CUPTI_ACTIVITY_MEMCPY_KIND_PTOP = 10
} CUpti_ActivityMemcpyKind;

typedef struct {
	CUpti_ActivityKind kind;
	uint64_t start, end, bytes;
	uint8_t copyKind;
	uint32_t runtimeCorrelationId, deviceId, contextId, streamId, correlationId;
} CUpti_ActivityMemcpy6;

typedef struct {
	CUpti_ActivityKind kind;
	uint8_t copyKind;
	uint8_t srcKind;
	uint8_t dstKind;
	uint8_t flags;
	uint64_t bytes;
	uint64_t start;
	uint64_t end;
	uint32_t deviceId;
	uint32_t contextId;
	uint32_t streamId;
	uint32_t srcDeviceId;
	uint32_t srcContextId;
	uint32_t dstDeviceId;
	uint32_t dstContextId;
	uint32_t correlationId;
	void *reserved0;
	uint64_t graphNodeId;
	uint32_t graphId;
	uint32_t channelID;
	uint32_t channelType;
} CUpti_ActivityMemcpyPtoP4;

/* Only the prefix cupti_agent.c reads. The real CUpti_ActivityMemset4 carries
   flags, memoryKind, graph attribution and channel fields after these; the
   agent reads none of them, and a stub that invented their offsets would be
   asserting a layout nothing here checks. */
typedef struct {
	CUpti_ActivityKind kind;
	uint32_t value;
	uint64_t bytes, start, end;
	uint32_t deviceId, contextId, streamId, correlationId;
} CUpti_ActivityMemset4;

typedef struct {
	CUpti_ActivityKind kind;
	uint32_t cbid;
	uint64_t start, end;
	uint32_t processId, threadId, correlationId, returnValue;
} CUpti_ActivityAPI;

/* CUPTI's own cost, as spans. The overhead kinds below are the values the real
   header gives them: the low bits are driver overheads and everything CUPTI
   charges to itself is shifted into the high half, so a consumer that treats
   the field as an opaque number still sorts them apart. */
typedef enum {
	CUPTI_ACTIVITY_OVERHEAD_UNKNOWN = 0,
	CUPTI_ACTIVITY_OVERHEAD_DRIVER_COMPILER = 1,
	CUPTI_ACTIVITY_OVERHEAD_CUPTI_BUFFER_FLUSH = 1 << 16,
	CUPTI_ACTIVITY_OVERHEAD_CUPTI_INSTRUMENTATION = 2 << 16,
	CUPTI_ACTIVITY_OVERHEAD_CUPTI_RESOURCE = 3 << 16
} CUpti_ActivityOverheadKind;

/* Only the prefix cupti_agent.c reads. The real CUpti_ActivityOverhead3 adds a
   correlation id and an overhead-data pointer after these; the agent reads
   neither, and a stub that invented their offsets would assert a layout
   nothing here checks.

   An overhead record has no deviceId. What it has is an object identity that
   is usually a process or a thread, because CUPTI's own cost is paid on the
   host -- which is why the consumer cannot place one on a device timeline and
   must not pretend otherwise. */
typedef struct {
	CUpti_ActivityKind kind;
	CUpti_ActivityOverheadKind overheadKind;
	CUpti_ActivityObjectKind objectKind;
	CUpti_ActivityObjectKindId objectId;
	uint64_t start, end;
} CUpti_ActivityOverhead;

typedef enum {
	CUPTI_ACTIVITY_SYNCHRONIZATION_TYPE_UNKNOWN = 0,
	CUPTI_ACTIVITY_SYNCHRONIZATION_TYPE_EVENT_SYNCHRONIZE = 1,
	CUPTI_ACTIVITY_SYNCHRONIZATION_TYPE_STREAM_WAIT_EVENT = 2,
	CUPTI_ACTIVITY_SYNCHRONIZATION_TYPE_STREAM_SYNCHRONIZE = 3,
	CUPTI_ACTIVITY_SYNCHRONIZATION_TYPE_CONTEXT_SYNCHRONIZE = 4
} CUpti_ActivitySynchronizationType;

/* Only the prefix cupti_agent.c reads; CUpti_ActivitySynchronization2 adds an
   event sync id and a return value after these.

   Note what is absent: a deviceId. A synchronization record names a context
   and a stream and stops there, so the device a sync belongs to is something a
   consumer has to resolve through records that carry both -- or report as
   unresolved. */
typedef struct {
	CUpti_ActivityKind kind;
	CUpti_ActivitySynchronizationType type;
	uint64_t start, end;
	uint32_t correlationId, contextId, streamId, cudaEventId;
} CUpti_ActivitySynchronization;

/* Only the prefix cupti_agent.c reads; CUpti_ActivityGraphTrace2 adds an end
   device and end context after these. Unlike the two above, a graph trace does
   carry a deviceId, so the replay envelope needs no resolution step. */
typedef struct {
	CUpti_ActivityKind kind;
	uint32_t correlationId;
	uint64_t start, end;
	uint32_t deviceId, graphId, contextId, streamId;
} CUpti_ActivityGraphTrace;

/* cupti_agent.c static-asserts this layout, so the stub must match the real
   one byte for byte. */
typedef struct {
	CUpti_ActivityKind kind;
	uint32_t externalKind;
	uint64_t externalId;
	uint32_t correlationId;
	uint32_t reserved;
} CUpti_ActivityExternalCorrelation;

/* cupti_agent.c static-asserts this layout, so the stub must match the real
   one byte for byte. */
typedef struct {
	CUpti_ActivityKind kind;
	CUpti_ActivityFlag flags;
	uint64_t timestamp;
	uint32_t id;
	CUpti_ActivityObjectKind objectKind;
	CUpti_ActivityObjectKindId objectId;
	uint32_t pad;
	const char *name;
	const char *domain;
} CUpti_ActivityMarker2;

typedef enum {
 CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_BYTES_TRANSFER_HTOD=1,
 CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_BYTES_TRANSFER_DTOH=2,
 CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_CPU_PAGE_FAULT_COUNT=3,
 CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_GPU_PAGE_FAULT=4
} CUpti_ActivityUnifiedMemoryCounterKind;
typedef enum {CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_SCOPE_PROCESS_ALL_DEVICES=2} CUpti_ActivityUnifiedMemoryCounterScope;
typedef struct {CUpti_ActivityUnifiedMemoryCounterScope scope;CUpti_ActivityUnifiedMemoryCounterKind kind;uint32_t deviceId,enable;} CUpti_ActivityUnifiedMemoryCounterConfig;
typedef struct {
 CUpti_ActivityKind kind; CUpti_ActivityUnifiedMemoryCounterKind counterKind;
 uint64_t value,start,end,address;uint32_t srcId,dstId,streamId,processId,flags,pad;uint64_t processors[5];
} CUpti_ActivityUnifiedMemoryCounter3;

typedef uint64_t (CUPTIAPI *CUpti_TimestampCallbackFunc)(void);
typedef void (CUPTIAPI *CUpti_BuffersCallbackRequestFunc)(uint8_t **buffer, size_t *size, size_t *maxNumRecords);
typedef void (CUPTIAPI *CUpti_BuffersCallbackCompleteFunc)(CUcontext context, uint32_t streamId, uint8_t *buffer, size_t size, size_t validSize);

CUptiResult cuptiActivityRegisterCallbacks(CUpti_BuffersCallbackRequestFunc, CUpti_BuffersCallbackCompleteFunc);
/* Declared even when CUDAPROF_TEST_NO_TIMESTAMP_CALLBACK suppresses the
   definition: the producer resolves this one through dlsym and never
   references the declaration, so the absence under test is the absence of the
   symbol at link time, not of the prototype. */
CUptiResult cuptiActivityRegisterTimestampCallback(CUpti_TimestampCallbackFunc);
CUptiResult cuptiActivityEnable(CUpti_ActivityKind);
CUptiResult cuptiActivityDisable(CUpti_ActivityKind);
CUptiResult cuptiActivityFlushAll(uint32_t flag);
CUptiResult cuptiActivityGetNextRecord(uint8_t *buffer, size_t validSize, CUpti_Activity **record);
CUptiResult cuptiActivityGetNumDroppedRecords(CUcontext, uint32_t streamId, size_t *dropped);
CUptiResult cuptiActivityPushExternalCorrelationId(CUpti_ExternalCorrelationKind, uint64_t id);
CUptiResult cuptiActivityPopExternalCorrelationId(CUpti_ExternalCorrelationKind, uint64_t *id);

#endif
