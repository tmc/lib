#ifndef CUDAPROF_TESTCUPTI_H
#define CUDAPROF_TESTCUPTI_H

#include "cupti_activity.h"
#include "cupti_callbacks.h"
#include "cupti_plan_driver.h"
#include "cupti_pcsampling.h"
#include "cupti_range_profiler.h"
#include "cupti_version.h"

CUptiResult cuptiGetVersion(uint32_t *version);
CUptiResult cuptiGetResultString(CUptiResult, const char **message);

/* Harness-only entry points. offer() synthesizes one activity buffer of the
   requested shape and delivers it through the registered request/complete
   callbacks exactly as CUPTI would, including the dropped-record count the
   producer must attribute to CUPTI rather than to its own queue. */
void cudaprof_test_graph_lifecycle(void);
void cudaprof_test_graph_updates(void);
void cudaprof_test_graph_runtime_replay(void);
void cudaprof_test_dependencies(void);
void cudaprof_test_graph_child(void);
int cudaprof_test_graph_replay_attribution(unsigned mode);
unsigned cudaprof_test_hw_trace_synced_before_flush(void);
void cudaprof_test_set_native_dropped(size_t dropped);
int cudaprof_test_offer(unsigned kernels, unsigned memcpys, unsigned apis, unsigned externals);
int cudaprof_test_offer_markers(unsigned kernels, unsigned memcpys, unsigned apis, unsigned externals, unsigned markers);
int cudaprof_test_offer_mix(unsigned kernels, unsigned memcpys, unsigned apis, unsigned externals, unsigned markers, unsigned memsets);
int cudaprof_test_offer_undecoded(unsigned kernels, unsigned memcpys, unsigned apis, unsigned externals, unsigned markers, unsigned memsets, unsigned undecoded);
int cudaprof_test_offer_tiers(unsigned kernels, unsigned memcpys, unsigned apis, unsigned externals, unsigned markers, unsigned memsets, unsigned undecoded, unsigned overheads, unsigned graph_traces, unsigned syncs);
int cudaprof_test_offer_graph_replays(unsigned nodes, unsigned replays);
int cudaprof_test_callbacks_registered(void);
/* wait_drain returns after at least records have reached the journal, or -1
   if the acknowledgement misses its deadline. */
int cudaprof_test_wait_drain(uint64_t records, unsigned timeout_ms);

/* Drives the Callback API surface capture-range gating subscribes to. fire()
   invokes the producer's subscribed callback exactly as CUPTI would, but only
   for a (domain, cbid) the producer actually enabled: a gate that fires for an
   id nobody subscribed to would pass on a producer that subscribed to nothing.
   It reports whether the callback was delivered. */
int cudaprof_test_subscribed(void);
int cudaprof_test_callback_enabled(unsigned domain, unsigned cbid);
int cudaprof_test_fire_callback(unsigned domain, unsigned cbid, unsigned site);

/* Fires the module-loaded resource callback for one image, as the driver does
   inside every module load, and reports whether it was delivered. */
int cudaprof_test_load_module(uint32_t id, const void *cubin, size_t size);

/* Fires one API callback with a parameter block and correlation id, as the
   driver or runtime does around a call, and reports whether it was
   delivered. offer_kernel then completes one kernel record with that
   correlation id, which is what the producer joins a launch to. */
int cudaprof_test_fire_api(unsigned domain, unsigned cbid, unsigned site, const void *params, uint32_t correlation);
int cudaprof_test_offer_kernel(uint32_t correlation);
int cudaprof_test_offer_named_kernel(const char *name, uint32_t device_id, uint64_t start, uint64_t end, uint32_t correlation);
int cudaprof_test_offer_memcpy2(uint32_t device_id, uint32_t src_device_id, uint32_t dst_device_id, uint64_t bytes, uint64_t start, uint64_t end, uint32_t correlation);
void cudaprof_test_configure_pcsampling(int ready_after_calls, size_t num_reasons, int only_not_issued);
unsigned cudaprof_test_pcsampling_enable_calls(void);
unsigned cudaprof_test_pcsampling_start_calls(void);
unsigned cudaprof_test_pcsampling_stop_calls(void);
int cudaprof_test_pcsampling_started(void);
size_t cudaprof_test_pcsampling_configured_reasons(void);
/* cudaprof_test_pcsampling_wait_drained waits up to timeout_ms for the
   producer to call cuptiPCSamplingGetData again after the call that handed
   it the stub's sample, and reports whether it did. The producer drains from
   one thread, so the later call means the earlier sample has been folded. */
int cudaprof_test_pcsampling_wait_drained(unsigned timeout_ms);
void cudaprof_test_configure_pmsampling(int enable);
unsigned cudaprof_test_pmsampling_enable_calls(void);
unsigned cudaprof_test_pmsampling_start_calls(void);
unsigned cudaprof_test_pmsampling_stop_calls(void);
unsigned cudaprof_test_pmsampling_disable_calls(void);
int cudaprof_test_pmsampling_started(void);
int cudaprof_test_pmsampling_enabled(void);
int cudaprof_test_create_context(CUcontext ctx);
int cudaprof_test_activate_context(CUcontext ctx, unsigned cbid);
int cudaprof_test_launch_context(CUcontext ctx, unsigned domain, unsigned cbid);

/* Reports how many activity kinds are enabled right now. Gating's whole claim
   is that this is zero before the range opens and nonzero inside it, so the
   control reads it rather than inferring it from record counts. */
unsigned cudaprof_test_enabled_kind_count(void);

/* Invokes only the producer's buffer-request callback and reports whether it
   handed out a buffer. A forked child must be refused one, so the control
   needs to ask without also delivering a completed buffer. */
int cudaprof_test_request_buffer(void);

/* Reports the call ordering CUPTI's timestamp-callback contract turns on: the
   sequence number of the cuptiActivityRegisterTimestampCallback that stuck and
   of the first cuptiActivityEnable, or zero for a call that never happened.
   The registration must come first, or records produced before it keep CUPTI's
   previous timestamp method and the journal straddles two clock bases.
   cudaprof_test_timestamp() invokes the registered callback, which is how a
   control tells a callback on the producer's own clock from any other. */
unsigned cudaprof_test_timestamp_registered_at(void);
unsigned cudaprof_test_first_enable_at(void);
uint64_t cudaprof_test_timestamp(void);

/* Stages a buffer that is delivered only when something calls
   cuptiActivityFlushAll, and reports how many flushes happened and how many
   records they delivered. A control that stages records and never triggers a
   flush collects nothing, which is the state an interval flush exists to
   bound. */
void cudaprof_test_stage_for_flush(unsigned kernels, unsigned memcpys, unsigned apis);
unsigned cudaprof_test_flush_count(void);
unsigned cudaprof_test_flush_delivered(void);

/* Fakes of the driver and runtime calls the producer resolves a launch's
   module with, found by the producer through dlsym like the real ones.
   map_code binds one answer: a CUfunction's CUmodule (CODE_FUNCTION), a
   CUkernel's CUlibrary (CODE_KERNEL), a CUlibrary's CUmodule
   (CODE_LIBRARY), or a host stub's CUfunction (CODE_STUB). A handle with no
   binding is refused, as the driver refuses a handle it does not know.
   resolver_calls counts every call into the fakes, which is how a control
   tells one resolution per handle from one per launch. */
enum { CUDAPROF_TEST_CODE_FUNCTION, CUDAPROF_TEST_CODE_KERNEL, CUDAPROF_TEST_CODE_LIBRARY, CUDAPROF_TEST_CODE_STUB };
void cudaprof_test_map_code(int kind, const void *handle, const void *answer);
unsigned cudaprof_test_resolver_calls(void);
CUresult cuFuncGetModule(CUmodule *hmod, CUfunction hfunc);
CUresult cuKernelGetLibrary(CUlibrary *pLib, CUkernel kernel);
CUresult cuLibraryGetModule(CUmodule *pMod, CUlibrary library);
int cudaGetFuncBySymbol(CUfunction *functionPtr, const void *symbolPtr);

/* Fakes of cuFuncGetParamInfo and cuKernelGetParamInfo, the driver calls
   argument capture sizes kernelParams with. map_params gives a CUfunction or
   CUkernel count parameters at offsets and sizes; any other handle is
   refused with CUDA_ERROR_INVALID_HANDLE, and an index at or past the count
   with CUDA_ERROR_INVALID_VALUE, as the driver does. A handle mapped as a
   CUkernel (CODE_KERNEL) is answered only by cuKernelGetParamInfo, and any
   other only by cuFuncGetParamInfo. param_info_calls counts
   the calls, which tells a layout asked once per handle from once per
   launch. */
void cudaprof_test_map_params(const void *handle, unsigned count, const size_t *offsets, const size_t *sizes);
unsigned cudaprof_test_param_info_calls(void);
/* The graph kernel-node fakes: cudaprof_test_map_node binds a template
   node to the parameters cuGraphKernelNodeGetParams returns for it, and
   cudaprof_test_clone reports a GRAPHNODE_CLONED. */
void cudaprof_test_map_node(const void *node, const CUDA_KERNEL_NODE_PARAMS_v2 *params, int device_updatable, int result);
unsigned cudaprof_test_node_params_calls(void);
int cudaprof_test_clone(const void *exec, const void *node, const void *original, int type);
int cudaprof_test_fire_api_result(unsigned domain, unsigned cbid, unsigned site, const void *params, uint32_t correlation, int result);
int cudaprof_test_offer_graph_kernel(uint32_t correlation, uint32_t graph, uint64_t node);
CUresult cuFuncGetParamInfo(CUfunction func, size_t paramIndex, size_t *paramOffset, size_t *paramSize);
/* The fake of cuStreamIsCapturing. set_capturing makes a stream answer
   status, or fail with result if it is not zero; any other stream is not
   capturing. capture_queries counts the calls and capture_queried reports
   whether a stream was asked. */
void cudaprof_test_set_capturing(CUstream stream, CUstreamCaptureStatus status, int result);
unsigned cudaprof_test_capture_queries(void);
int cudaprof_test_capture_queried(CUstream stream);
/* capture_violations counts the calls the driver refuses inside an active
   capture that the fakes see while a stream is capturing: cuCtxSynchronize,
   which also invalidates every active capture as the driver does, and
   cuptiRangeProfilerStart. */
unsigned cudaprof_test_capture_violations(void);
/* The schedule hooks let a control stop one thread at a point inside the
   agent's calls and run another thread's calls there. set_hook arms fn for
   point, and the point runs it once and disarms it. The stub runs the
   first two; the agent, built as the harness, runs the third as a begin
   capture call starts waiting for the sampler. */
enum {
	CUDAPROF_TEST_HOOK_SYNC,         /* cuCtxSynchronize, before it acts */
	CUDAPROF_TEST_HOOK_LAUNCH,       /* between a launch's enter and exit callbacks */
	CUDAPROF_TEST_HOOK_CAPTURE_WAIT, /* a begin capture waits for an admitted sample */
	CUDAPROF_TEST_HOOK_CAPTURE_ABANDON, /* a begin that stopped waiting, before it takes the sampler's lock */
	CUDAPROF_TEST_HOOKS
};
void cudaprof_test_set_hook(int point, void (*fn)(void));
void cudaprof_test_hook(int point);
/* capture_wait_ns is how long the agent, built as the harness, lets a
   begin capture wait for a sample: what set_capture_wait_ns set, or 0 for
   the agent's own bound. */
void cudaprof_test_set_capture_wait_ns(uint64_t ns);
uint64_t cudaprof_test_capture_wait_ns(void);
CUresult cuStreamIsCapturing(CUstream hStream, CUstreamCaptureStatus *captureStatus);
/* The all-API callback fakes. fire_named delivers an enter and an exit
   callback for one call, with CUPTI's name for it and its return value, if
   the agent enabled that callback; it returns how many it delivered.
   offer_api delivers the activity API record of one call. enabled_set
   writes the domains enabled whole and the cbids enabled one by one as
   JSON. The fake cuStreamIsCapturing raises its own driver callbacks, as
   the driver does for every call, the agent's included. */
int cudaprof_test_fire_named(unsigned domain, unsigned cbid, const char *name, uint32_t correlation, int result);
int cudaprof_test_offer_api(int driver, uint32_t cbid, uint32_t correlation);
int cudaprof_test_enabled_set(char *buf, size_t size);
CUresult cuKernelGetParamInfo(CUkernel kernel, size_t paramIndex, size_t *paramOffset, size_t *paramSize);

/* Mock struct size functions for layout compatibility test injection. */
CUptiResult cuptiActivityGetStructSize(CUpti_ActivityKind kind, uint32_t flags, size_t *size);
CUptiResult cudaprof_test_mock_short_kernel_struct_size(CUpti_ActivityKind kind, uint32_t flags, size_t *size);
CUptiResult cudaprof_test_mock_short_memcpy_struct_size(CUpti_ActivityKind kind, uint32_t flags, size_t *size);

#endif
