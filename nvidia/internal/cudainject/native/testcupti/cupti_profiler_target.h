#ifndef CUDAPROF_TESTCUPTI_PROFILER_TARGET_H
#define CUDAPROF_TESTCUPTI_PROFILER_TARGET_H

/* The part of the Profiling API the range profiler needs, in the layout
   CUPTI publishes it. */

#include <stddef.h>
#include <stdint.h>

#include "cupti_activity.h"

typedef enum {
	CUPTI_AutoRange,
	CUPTI_UserRange
} CUpti_ProfilerRange;

typedef enum {
	CUPTI_ApplicationReplay,
	CUPTI_KernelReplay,
	CUPTI_UserReplay
} CUpti_ProfilerReplayMode;

typedef struct {
	size_t structSize;
	void *pPriv;
} CUpti_Profiler_Initialize_Params;

CUptiResult cuptiProfilerInitialize(CUpti_Profiler_Initialize_Params *pParams);

#endif
