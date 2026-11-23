#ifndef CUDAPROF_TESTCUPTI_RANGE_PROFILER_H
#define CUDAPROF_TESTCUPTI_RANGE_PROFILER_H

/* The range profiler surface the producer compiles against, in the layout
   CUPTI publishes it. The harness emulates what was measured of the real one
   on a GB10 (CUPTI 13.5): a profiler object keeps one pass position for its
   context, SetConfig's passIndex is honoured only on a freshly enabled
   object, Stop reports the last pass when the position wraps, and an image
   whose passes did not arrive in order evaluates to NaN.

   An emulated configuration image is the eight bytes "STUBCFG" and NUL and
   a little-endian uint32 pass count. An emulated counter image is a
   cudaprof_test_counter_image followed by one double per metric. */

#include <stddef.h>
#include <stdint.h>

#include "cupti_profiler_target.h"

typedef struct CUpti_RangeProfiler_Object CUpti_RangeProfiler_Object;

typedef struct {
	size_t structSize;
	void *pPriv;
	CUcontext ctx;
	CUpti_RangeProfiler_Object *pRangeProfilerObject;
	uint32_t cacheControlMode;
} CUpti_RangeProfiler_Enable_Params;

typedef struct {
	size_t structSize;
	void *pPriv;
	CUpti_RangeProfiler_Object *pRangeProfilerObject;
} CUpti_RangeProfiler_Disable_Params;

typedef struct {
	size_t structSize;
	void *pPriv;
	CUpti_RangeProfiler_Object *pRangeProfilerObject;
	size_t configSize;
	const uint8_t *pConfig;
	size_t counterDataImageSize;
	uint8_t *pCounterDataImage;
	CUpti_ProfilerRange range;
	CUpti_ProfilerReplayMode replayMode;
	size_t maxRangesPerPass;
	uint16_t numNestingLevels;
	uint16_t minNestingLevel;
	size_t passIndex;
	uint16_t targetNestingLevel;
} CUpti_RangeProfiler_SetConfig_Params;

typedef struct {
	size_t structSize;
	void *pPriv;
	CUpti_RangeProfiler_Object *pRangeProfilerObject;
} CUpti_RangeProfiler_Start_Params;

typedef struct {
	size_t structSize;
	void *pPriv;
	CUpti_RangeProfiler_Object *pRangeProfilerObject;
	size_t passIndex;
	size_t targetNestingLevel;
	uint8_t isAllPassSubmitted;
} CUpti_RangeProfiler_Stop_Params;

typedef struct {
	size_t structSize;
	void *pPriv;
	CUpti_RangeProfiler_Object *pRangeProfilerObject;
	size_t numOfRangeDropped;
} CUpti_RangeProfiler_DecodeData_Params;

typedef struct {
	size_t structSize;
	void *pPriv;
	CUpti_RangeProfiler_Object *pRangeProfilerObject;
	const char **pMetricNames;
	size_t numMetrics;
	size_t maxNumOfRanges;
	uint32_t maxNumRangeTreeNodes;
	size_t counterDataSize;
} CUpti_RangeProfiler_GetCounterDataSize_Params;

typedef struct {
	size_t structSize;
	void *pPriv;
	CUpti_RangeProfiler_Object *pRangeProfilerObject;
	size_t counterDataSize;
	uint8_t *pCounterData;
} CUpti_RangeProfiler_CounterDataImage_Initialize_Params;

typedef struct {
	size_t structSize;
	void *pPriv;
	const uint8_t *pCounterDataImage;
	size_t counterDataImageSize;
	size_t numTotalRanges;
} CUpti_RangeProfiler_GetCounterDataInfo_Params;

CUptiResult cuptiRangeProfilerEnable(CUpti_RangeProfiler_Enable_Params *pParams);
CUptiResult cuptiRangeProfilerDisable(CUpti_RangeProfiler_Disable_Params *pParams);
CUptiResult cuptiRangeProfilerSetConfig(CUpti_RangeProfiler_SetConfig_Params *pParams);
CUptiResult cuptiRangeProfilerStart(CUpti_RangeProfiler_Start_Params *pParams);
CUptiResult cuptiRangeProfilerStop(CUpti_RangeProfiler_Stop_Params *pParams);
CUptiResult cuptiRangeProfilerDecodeData(CUpti_RangeProfiler_DecodeData_Params *pParams);
CUptiResult cuptiRangeProfilerGetCounterDataSize(CUpti_RangeProfiler_GetCounterDataSize_Params *pParams);
CUptiResult cuptiRangeProfilerCounterDataImageInitialize(CUpti_RangeProfiler_CounterDataImage_Initialize_Params *pParams);
CUptiResult cuptiRangeProfilerGetCounterDataInfo(CUpti_RangeProfiler_GetCounterDataInfo_Params *pParams);

#define CUDAPROF_TEST_COUNTER_MAGIC 0x49544d43u

/* cudaprof_test_counter_image heads an emulated counter image. symbol_hash
   is the 32-bit FNV-1a hash of the symbol launched inside the last pass;
   a clean image's metric i then evaluates to symbol_hash % 1000 + i / 16. */
struct cudaprof_test_counter_image {
	uint32_t magic;
	uint32_t metrics;
	uint32_t next_pass; /* passes received so far */
	uint32_t ranges;    /* most launches inside any one pass */
	uint32_t poisoned;  /* a pass arrived out of order */
	uint32_t symbol_hash;
};

/* cudaprof_test_range_violations counts what the emulated profiler saw done
   to its object: a started range configured or started again; an image
   the object may still reach freed, which the agent reports through
   cudaprof_test_counter_image_released, or found freed when the object
   next reaches it; and any call on an object after a disable or stop of
   it failed, which leaves it poisoned. cudaprof_test_range_audit reaches
   every image an object may still reach, as the driver may until the
   process exits. */
unsigned cudaprof_test_range_violations(void);
void cudaprof_test_range_audit(void);
void cudaprof_test_counter_image_released(void *image);

/* cudaprof_test_fire_kernel delivers a driver launch of symbol: the entry
   callback, the launch itself as the emulated profiler sees it, and the exit
   callback with result. */
int cudaprof_test_fire_kernel(const char *symbol, uint32_t correlation, int result);
/* cudaprof_test_fire_kernel_on is fire_kernel into stream, a CUstream. */
int cudaprof_test_fire_kernel_on(const char *symbol, uint32_t correlation, int result, void *stream);

#endif
