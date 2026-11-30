#define _GNU_SOURCE
/*
 * Stub CUPTI used by the producer control harness. It delivers synthetic
 * activity buffers through the producer's own registered request/complete
 * callbacks, so the path under test is the real one: buffer_requested,
 * buffer_completed, the bounded ring, the batched drain, and the journal.
 */
#include "cupti.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <string.h>
#include <time.h>

#ifdef CUDAPROF_TEST_INTERRUPT_POLL
#include <errno.h>
#include <poll.h>
/* Built with -Dpoll=cudaprof_test_poll. An interrupted wait that has used
   its whole deadline must not leave the producer retrying EINTR forever. */
int cudaprof_test_poll(struct pollfd *fds, nfds_t n, int timeout) {
	(void)fds;
	(void)n;
	struct timespec ts = {timeout / 1000, (long)(timeout % 1000) * 1000000L};
	while (nanosleep(&ts, &ts) != 0 && errno == EINTR) { }
	errno = EINTR;
	return -1;
}
#endif

#if CUPTI_API_VERSION >= 130000
#define TEST_KERNEL_TYPE CUpti_ActivityKernel10
#else
#define TEST_KERNEL_TYPE CUpti_ActivityKernel9
#endif

static CUpti_BuffersCallbackRequestFunc request_cb;
static unsigned registration_calls;

unsigned cudaprof_test_registration_calls(void) { return registration_calls; }
static CUpti_BuffersCallbackCompleteFunc complete_cb;
static _Atomic size_t native_dropped;
static _Atomic uint32_t next_correlation;

static size_t record_size(CUpti_ActivityKind kind) {
	size_t n;
	switch (kind) {
	case CUPTI_ACTIVITY_KIND_KERNEL:
	case CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL: n = sizeof(TEST_KERNEL_TYPE); break;
	case CUPTI_ACTIVITY_KIND_MEMCPY: n = sizeof(CUpti_ActivityMemcpy6); break;
	case CUPTI_ACTIVITY_KIND_MEMCPY2: n = sizeof(CUpti_ActivityMemcpyPtoP4); break;
	case CUPTI_ACTIVITY_KIND_MEMSET: n = sizeof(CUpti_ActivityMemset4); break;
	case CUPTI_ACTIVITY_KIND_UNIFIED_MEMORY_COUNTER: n = sizeof(CUpti_ActivityUnifiedMemoryCounter3); break;
	case CUPTI_ACTIVITY_KIND_OVERHEAD: n = sizeof(CUpti_ActivityOverhead); break;
	case CUPTI_ACTIVITY_KIND_SYNCHRONIZATION: n = sizeof(CUpti_ActivitySynchronization); break;
	case CUPTI_ACTIVITY_KIND_GRAPH_TRACE: n = sizeof(CUpti_ActivityGraphTrace); break;
	case CUPTI_ACTIVITY_KIND_DRIVER:
	case CUPTI_ACTIVITY_KIND_RUNTIME: n = sizeof(CUpti_ActivityAPI); break;
	case CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION: n = sizeof(CUpti_ActivityExternalCorrelation); break;
	case CUPTI_ACTIVITY_KIND_MARKER: n = sizeof(CUpti_ActivityMarker2); break;
	/* Only the kind prefix: a record nothing decodes is read for its kind and
	   nothing else, so inventing a body for it would assert a layout no code
	   on either side looks at. */
	case CUPTI_ACTIVITY_KIND_TEST_UNDECODED: n = sizeof(CUpti_Activity); break;
	default: return 0;
	}
	return (n + 7u) & ~(size_t)7u;
}

CUptiResult cuptiActivityRegisterCallbacks(CUpti_BuffersCallbackRequestFunc request, CUpti_BuffersCallbackCompleteFunc complete) {
	if (request == NULL || complete == NULL) return CUPTI_ERROR_INVALID_PARAMETER;
	registration_calls++;
	request_cb = request;
	complete_cb = complete;
	return CUPTI_SUCCESS;
}

/* Call ordering. CUPTI requires the timestamp callback to be registered before
   any activity kind is enabled, because records produced earlier keep the
   previous timestamp method. That is a property of the order of two calls and
   nothing else -- a journal from a late registration is byte-indistinguishable
   from a correct one on this stub, and on a real host it differs only by an
   offset no field names. So the stub numbers the calls as they arrive and the
   control reads the two numbers back. A control that only asked "was it
   registered" would pass on the broken order. */
static _Atomic unsigned attribute_calls;

CUptiResult cuptiActivitySetAttribute(int attr, size_t *size, void *value) {
	(void)attr;
	(void)size;
	(void)value;
	atomic_fetch_add(&attribute_calls, 1);
	return CUPTI_SUCCESS;
}

unsigned cudaprof_test_attribute_calls(void) { return atomic_load(&attribute_calls); }

static _Atomic unsigned call_sequence;
static _Atomic unsigned timestamp_registered_at;
static _Atomic unsigned first_enable_at;

static unsigned next_call_sequence(void) { return atomic_fetch_add(&call_sequence, 1u) + 1u; }

/* Tracks which kinds the producer enabled, so an activity-only configuration
   really does stop API records from being delivered, as CUPTI would.

   The bound covers CUPTI's own dense kind enum, which reaches the low nineties
   in CUDA 13, rather than the handful of kinds the agent happened to enable
   when this was written: a kind past the end was refused with
   CUPTI_ERROR_INVALID_PARAMETER, and because every optional kind here degrades
   on a refusal, adding one whose value exceeded the bound would have produced
   a producer that enabled nothing, a stub that delivered nothing, and a suite
   that passed. */
#define TEST_MAX_ACTIVITY_KINDS 128
static _Atomic int enabled_kinds[TEST_MAX_ACTIVITY_KINDS];
static _Atomic unsigned activity_enable_calls[TEST_MAX_ACTIVITY_KINDS];
unsigned cudaprof_test_activity_enable_calls(CUpti_ActivityKind kind) {
	return atomic_load(&activity_enable_calls[kind]);
}

unsigned cudaprof_test_total_activity_enable_calls(void) {
	unsigned total = 0;
	for (unsigned i = 0; i < TEST_MAX_ACTIVITY_KINDS; i++) total += atomic_load(&activity_enable_calls[i]);
	return total;
}

static int kind_enabled(CUpti_ActivityKind kind) {
	if ((unsigned)kind >= TEST_MAX_ACTIVITY_KINDS) return 0;
	return atomic_load(&enabled_kinds[(unsigned)kind]);
}

/* Defined with the PC sampling stub below. */
static int pcsampling_stub_state_allocated;

/* The NVTX initializers count their calls and the export-table pointer
   they were handed, so a control can tell the agent's NVTX entry points
   forwarded to this CUPTI and not elsewhere. */
static _Atomic unsigned nvtx_inits[2];
static void *_Atomic nvtx_init_arg;

CUptiResult cuptiNvtxInitialize(void *pfnGetExportTable) {
	atomic_fetch_add(&nvtx_inits[0], 1);
	atomic_store(&nvtx_init_arg, pfnGetExportTable);
	return CUPTI_SUCCESS;
}

CUptiResult cuptiNvtxInitialize2(void *pfnGetExportTable) {
	atomic_fetch_add(&nvtx_inits[1], 1);
	atomic_store(&nvtx_init_arg, pfnGetExportTable);
	return CUPTI_SUCCESS;
}

unsigned cudaprof_test_nvtx_inits(int version) { return atomic_load(&nvtx_inits[version == 2]); }
void *cudaprof_test_nvtx_init_arg(void) { return atomic_load(&nvtx_init_arg); }

CUptiResult cuptiActivityEnable(CUpti_ActivityKind kind) {
	if ((unsigned)kind < TEST_MAX_ACTIVITY_KINDS) atomic_fetch_add(&activity_enable_calls[kind], 1);
	/* CUDAPROF_TEST_PCSAMPLING_REFUSES_KERNEL models what lane 87 measured on
	   an L4: enabling CONCURRENT_KERNEL on a context whose PC sampling is
	   already enabled is refused. */
	if (kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL && pcsampling_stub_state_allocated &&
	    getenv("CUDAPROF_TEST_PCSAMPLING_REFUSES_KERNEL") != NULL) return CUPTI_ERROR_NOT_SUPPORTED;
    if (kind==CUPTI_ACTIVITY_KIND_UNIFIED_MEMORY_COUNTER) {
        const char *value=getenv("CUDAPROF_TEST_UM_ENABLE_RESULT");
        if(value!=NULL && strtol(value,NULL,10)!=0)return (CUptiResult)strtol(value,NULL,10);
    }
	if (kind == CUPTI_ACTIVITY_KIND_MEMCPY2) {
		const char *refuse = getenv("CUDAPROF_TEST_REFUSE_MEMCPY2");
		if (refuse != NULL && *refuse != '\0' && strcmp(refuse, "0") != 0) return CUPTI_ERROR_NOT_SUPPORTED;
	}
	unsigned at = next_call_sequence();
	unsigned unset = 0;
	/* Only the FIRST enable matters: the requirement is that no record can be
	   produced before the callback is installed, and the first enable is when
	   that becomes possible. */
	(void)atomic_compare_exchange_strong(&first_enable_at, &unset, at);
	if ((unsigned)kind >= TEST_MAX_ACTIVITY_KINDS) return CUPTI_ERROR_INVALID_PARAMETER;
	atomic_store(&enabled_kinds[(unsigned)kind], 1);
	return CUPTI_SUCCESS;
}

/* The timestamp source the producer registered, retained so the control can
   read what it returns. Registering a callback is not the property under test;
   registering one that reads the same clock as the producer's own record
   headers is, and only calling it can tell those apart. */
static _Atomic(CUpti_TimestampCallbackFunc) timestamp_cb;

#ifndef CUDAPROF_TEST_NO_TIMESTAMP_CALLBACK
/* Defining this symbol is what makes the producer's dlsym probe succeed; a
   build with CUDAPROF_TEST_NO_TIMESTAMP_CALLBACK omits the definition and
   stands for a CUPTI predating the API. CUDAPROF_TEST_REFUSE_TIMESTAMP stands
   for one that exports it and rejects the callback. */
CUptiResult cuptiActivityRegisterTimestampCallback(CUpti_TimestampCallbackFunc callback) {
	unsigned at = next_call_sequence();
	if (callback == NULL) return CUPTI_ERROR_INVALID_PARAMETER;
	const char *refuse = getenv("CUDAPROF_TEST_REFUSE_TIMESTAMP");
	if (refuse != NULL && *refuse != '\0' && strcmp(refuse, "0") != 0) return CUPTI_ERROR_NOT_SUPPORTED;
	atomic_store(&timestamp_cb, callback);
	atomic_store(&timestamp_registered_at, at);
	return CUPTI_SUCCESS;
}
#endif

unsigned cudaprof_test_timestamp_registered_at(void) { return atomic_load(&timestamp_registered_at); }
unsigned cudaprof_test_first_enable_at(void) { return atomic_load(&first_enable_at); }

uint64_t cudaprof_test_timestamp(void) {
	CUpti_TimestampCallbackFunc fn = atomic_load(&timestamp_cb);
	if (fn == NULL) return 0;
	return fn();
}

CUptiResult cuptiActivityDisable(CUpti_ActivityKind kind) {
	if ((unsigned)kind >= TEST_MAX_ACTIVITY_KINDS) return CUPTI_ERROR_INVALID_PARAMETER;
	atomic_store(&enabled_kinds[(unsigned)kind], 0);
	return CUPTI_SUCCESS;
}
/* Callback API, the surface capture-range gating subscribes to. CUPTI allows
   one subscriber per process and returns CUPTI_ERROR_MAX_LIMIT_REACHED for a
   second; the stub reproduces that so a producer that subscribes twice fails
   here rather than silently in the field. */
static CUpti_CallbackFunc subscriber_cb;
static void *subscriber_data;
static int subscriber_live;

#define TEST_MAX_ENABLED_CBIDS 128
static struct { unsigned domain, cbid; } enabled_cbids[TEST_MAX_ENABLED_CBIDS];
static unsigned enabled_cbid_count;
/* Domains enabled whole by cuptiEnableDomain, indexed by domain. */
#define TEST_MAX_DOMAINS 8
static int enabled_domains[TEST_MAX_DOMAINS];
static _Atomic unsigned callback_enable_calls[TEST_MAX_DOMAINS];
static _Atomic unsigned subscribe_calls;
unsigned cudaprof_test_callback_enable_calls(CUpti_CallbackDomain domain) {
	return atomic_load(&callback_enable_calls[domain]);
}
unsigned cudaprof_test_subscribe_calls(void) { return atomic_load(&subscribe_calls); }

CUptiResult cuptiSubscribe(CUpti_SubscriberHandle *subscriber, CUpti_CallbackFunc callback, void *userdata) {
	atomic_fetch_add(&subscribe_calls, 1);
	if (subscriber == NULL || callback == NULL) return CUPTI_ERROR_INVALID_PARAMETER;
	if (subscriber_live) return CUPTI_ERROR_MAX_LIMIT_REACHED;
	subscriber_cb = callback;
	subscriber_data = userdata;
	subscriber_live = 1;
	/* The handle is opaque to the producer and is only ever handed back to
	   this stub, so a non-null distinguished value is the whole contract. */
	*subscriber = (CUpti_SubscriberHandle)&subscriber_live;
	return CUPTI_SUCCESS;
}

CUptiResult cuptiUnsubscribe(CUpti_SubscriberHandle subscriber) {
	if (!subscriber_live || subscriber != (CUpti_SubscriberHandle)&subscriber_live) return CUPTI_ERROR_INVALID_PARAMETER;
	subscriber_cb = NULL;
	subscriber_data = NULL;
	subscriber_live = 0;
	enabled_cbid_count = 0;
	memset(enabled_domains, 0, sizeof enabled_domains);
	return CUPTI_SUCCESS;
}

/* refuses_cbid reports whether the test asked this stub to refuse arming a
   particular callback. CUDAPROF_TEST_REFUSE_CBIDS is a comma-separated list of
   decimal cbids, matched in any domain.

   A partial arming failure is not otherwise reachable: real CUPTI refuses a
   cbid only on a version or permission mismatch, and a producer that treats
   "some triggers armed" as "the gate is established" can close a gate around a
   range nothing is able to open. That state is invisible from outside -- the
   journal is byte-identical to a correctly gated run whose target never
   profiled -- so it needs an injected refusal to be tested at all. */
static int refuses_cbid(unsigned cbid) {
	const char *list = getenv("CUDAPROF_TEST_REFUSE_CBIDS");
	if (list == NULL || *list == '\0') return 0;
	for (const char *p = list; *p != '\0';) {
		char *end = NULL;
		unsigned long v = strtoul(p, &end, 10);
		if (end == p) break;
		if (v == cbid) return 1;
		p = (*end == ',') ? end + 1 : end;
		if (*end != ',' && *end != '\0') break;
	}
	return 0;
}

CUptiResult cuptiEnableCallback(uint32_t enable, CUpti_SubscriberHandle subscriber, CUpti_CallbackDomain domain, CUpti_CallbackId cbid) {
	if (enable && (unsigned)domain < TEST_MAX_DOMAINS) atomic_fetch_add(&callback_enable_calls[domain], 1);
	if (!subscriber_live || subscriber != (CUpti_SubscriberHandle)&subscriber_live) return CUPTI_ERROR_INVALID_PARAMETER;
	if (enable && refuses_cbid((unsigned)cbid)) return CUPTI_ERROR_INVALID_PARAMETER;
	for (unsigned i = 0; i < enabled_cbid_count; i++) {
		if (enabled_cbids[i].domain != (unsigned)domain || enabled_cbids[i].cbid != (unsigned)cbid) continue;
		if (enable) return CUPTI_SUCCESS;
		enabled_cbids[i] = enabled_cbids[--enabled_cbid_count];
		return CUPTI_SUCCESS;
	}
	if (!enable) return CUPTI_SUCCESS;
	if (enabled_cbid_count == TEST_MAX_ENABLED_CBIDS) return CUPTI_ERROR_MAX_LIMIT_REACHED;
	enabled_cbids[enabled_cbid_count].domain = (unsigned)domain;
	enabled_cbids[enabled_cbid_count].cbid = (unsigned)cbid;
	enabled_cbid_count++;
	return CUPTI_SUCCESS;
}

CUptiResult cuptiEnableDomain(uint32_t enable, CUpti_SubscriberHandle subscriber, CUpti_CallbackDomain domain) {
	if (enable && (unsigned)domain < TEST_MAX_DOMAINS) atomic_fetch_add(&callback_enable_calls[domain], 1);
	if (!subscriber_live || subscriber != (CUpti_SubscriberHandle)&subscriber_live) return CUPTI_ERROR_INVALID_PARAMETER;
	if ((unsigned)domain >= TEST_MAX_DOMAINS) return CUPTI_ERROR_INVALID_PARAMETER;
	if (enable && getenv("CUDAPROF_TEST_REFUSE_DOMAINS") != NULL) return CUPTI_ERROR_INVALID_PARAMETER;
	enabled_domains[domain] = enable != 0;
	if (!enable) {
		unsigned out = 0;
		for (unsigned i = 0; i < enabled_cbid_count; i++) {
			if (enabled_cbids[i].domain != (unsigned)domain) {
				enabled_cbids[out++] = enabled_cbids[i];
			}
		}
		enabled_cbid_count = out;
	}
	return CUPTI_SUCCESS;
}

int cudaprof_test_subscribed(void) { return subscriber_live; }

int cudaprof_test_callback_enabled(unsigned domain, unsigned cbid) {
	if (domain < TEST_MAX_DOMAINS && enabled_domains[domain]) return 1;
	for (unsigned i = 0; i < enabled_cbid_count; i++) {
		if (enabled_cbids[i].domain == domain && enabled_cbids[i].cbid == cbid) return 1;
	}
	return 0;
}

int cudaprof_test_fire_callback(unsigned domain, unsigned cbid, unsigned site) {
	if (!subscriber_live || subscriber_cb == NULL) return 0;
	if (!cudaprof_test_callback_enabled(domain, cbid)) return 0;
	CUpti_CallbackData data;
	memset(&data, 0, sizeof data);
	data.callbackSite = (CUpti_ApiCallbackSite)site;
	data.functionName = "cudaprof_control_profiler_api";
	data.correlationId = 1;
	subscriber_cb(subscriber_data, (CUpti_CallbackDomain)domain, (CUpti_CallbackId)cbid, &data);
	return 1;
}

static uint64_t *call_data(unsigned domain, uint32_t correlation, unsigned site);

/* fire_one delivers one API callback named name, with result as its return
   value at exit, if the agent enabled it. */
static int fire_one(unsigned domain, unsigned cbid, unsigned site, const char *name, uint32_t correlation, int *result) {
	if (!subscriber_live || subscriber_cb == NULL) return 0;
	if (!cudaprof_test_callback_enabled(domain, cbid)) return 0;
	CUpti_CallbackData data;
	memset(&data, 0, sizeof data);
	data.callbackSite = (CUpti_ApiCallbackSite)site;
	data.functionName = name;
	data.functionReturnValue = site == CUPTI_API_EXIT ? result : NULL;
	data.correlationId = correlation;
	data.correlationData = call_data(domain, correlation, site);
	subscriber_cb(subscriber_data, (CUpti_CallbackDomain)domain, (CUpti_CallbackId)cbid, &data);
	return 1;
}

int cudaprof_test_fire_named(unsigned domain, unsigned cbid, const char *name, uint32_t correlation, int result) {
	return fire_one(domain, cbid, CUPTI_API_ENTER, name, correlation, NULL) + fire_one(domain, cbid, CUPTI_API_EXIT, name, correlation, &result);
}

int cudaprof_test_enabled_set(char *buf, size_t size) {
	int n = snprintf(buf, size, "{\"domains\":[");
	for (unsigned d = 0, first = 1; d < TEST_MAX_DOMAINS && n > 0 && (size_t)n < size; d++) {
		if (!enabled_domains[d]) continue;
		n += snprintf(buf + n, size - (size_t)n, "%s%u", first ? "" : ",", d);
		first = 0;
	}
	if (n > 0 && (size_t)n < size) n += snprintf(buf + n, size - (size_t)n, "],\"cbids\":[");
	for (unsigned i = 0; i < enabled_cbid_count && n > 0 && (size_t)n < size; i++)
		n += snprintf(buf + n, size - (size_t)n, "%s[%u,%u]", i ? "," : "", enabled_cbids[i].domain, enabled_cbids[i].cbid);
	if (n > 0 && (size_t)n < size) n += snprintf(buf + n, size - (size_t)n, "]}");
	return n > 0 && (size_t)n < size ? 0 : -1;
}

int cudaprof_test_load_module(uint32_t id, const void *cubin, size_t size) {
	if (!subscriber_live || subscriber_cb == NULL) return 0;
	if (!cudaprof_test_callback_enabled(CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_MODULE_LOADED)) return 0;
	CUpti_ModuleResourceData mod = {id, size, (const char *)cubin};
	CUpti_ResourceData res;
	memset(&res, 0, sizeof res);
	res.resourceDescriptor = &mod;
	subscriber_cb(subscriber_data, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_MODULE_LOADED, &res);
	return 1;
}

/* call_data is the correlationData CUPTI shares between one call's enter
   and exit callbacks, which the stub delivers in separate fire calls: one
   slot per domain and correlation id, modulo the table, zeroed at enter. */
#define TEST_CALL_DATA 1024
static uint64_t test_call_data[TEST_MAX_DOMAINS][TEST_CALL_DATA];

static uint64_t *call_data(unsigned domain, uint32_t correlation, unsigned site) {
	if (domain >= TEST_MAX_DOMAINS) return NULL;
	uint64_t *d = &test_call_data[domain][correlation % TEST_CALL_DATA];
	if (site == CUPTI_API_ENTER) *d = 0;
	return d;
}

int cudaprof_test_fire_api(unsigned domain, unsigned cbid, unsigned site, const void *params, uint32_t correlation) {
	if (!subscriber_live || subscriber_cb == NULL) return 0;
	if (!cudaprof_test_callback_enabled(domain, cbid)) return 0;
	CUpti_CallbackData data;
	memset(&data, 0, sizeof data);
	data.callbackSite = (CUpti_ApiCallbackSite)site;
	data.functionName = "cudaprof_control_api";
	data.functionParams = params;
	data.correlationId = correlation;
	data.correlationData = call_data(domain, correlation, site);
	subscriber_cb(subscriber_data, (CUpti_CallbackDomain)domain, (CUpti_CallbackId)cbid, &data);
	return 1;
}

int cudaprof_test_offer_kernel(uint32_t correlation) {
	if (request_cb == NULL || complete_cb == NULL) return -1;
	if (!kind_enabled(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL)) return 0;
	uint8_t *buffer = NULL;
	size_t size = 0, max_records = 0;
	request_cb(&buffer, &size, &max_records);
	size_t n = record_size(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
	if (buffer == NULL || size < n) return 0;
	TEST_KERNEL_TYPE *k = (TEST_KERNEL_TYPE *)buffer;
	memset(k, 0, n);
	k->kind = CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL;
	k->name = "cudaprof_module_kernel";
	k->start = 50000 + (uint64_t)correlation * 1000;
	k->end = k->start + 100;
	k->queued = k->start - 10;
	k->submitted = k->start - 5;
	k->contextId = 1;
	k->streamId = 7;
	k->correlationId = correlation;
	k->gridX = k->gridY = k->gridZ = 1;
	k->blockX = 32;
	k->blockY = k->blockZ = 1;
	complete_cb(NULL, 7, buffer, size, n);
	return 1;
}

int cudaprof_test_offer_named_kernel(const char *name, uint32_t device_id, uint64_t start, uint64_t end, uint32_t correlation) {
	if (request_cb == NULL || complete_cb == NULL) return -1;
	if (!kind_enabled(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL)) return 0;
	uint8_t *buffer = NULL;
	size_t size = 0, max_records = 0;
	request_cb(&buffer, &size, &max_records);
	size_t n = record_size(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
	if (buffer == NULL || size < n) return 0;
	TEST_KERNEL_TYPE *k = (TEST_KERNEL_TYPE *)buffer;
	memset(k, 0, n);
	k->kind = CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL;
	k->name = name != NULL ? name : "cudaprof_module_kernel";
	k->start = start;
	k->end = end;
	k->queued = start > 10 ? start - 10 : start;
	k->submitted = start > 5 ? start - 5 : start;
	k->deviceId = device_id;
	k->contextId = 1;
	k->streamId = 7;
	k->correlationId = correlation;
	k->gridX = k->gridY = k->gridZ = 1;
	k->blockX = 32;
	k->blockY = k->blockZ = 1;
	complete_cb(NULL, 7, buffer, size, n);
	return 1;
}

int cudaprof_test_offer_memcpy2(uint32_t device_id, uint32_t src_device_id, uint32_t dst_device_id, uint64_t bytes, uint64_t start, uint64_t end, uint32_t correlation) {
	if (request_cb == NULL || complete_cb == NULL) return -1;
	if (!kind_enabled(CUPTI_ACTIVITY_KIND_MEMCPY2)) return 0;
	uint8_t *buffer = NULL;
	size_t size = 0, max_records = 0;
	request_cb(&buffer, &size, &max_records);
	size_t n = record_size(CUPTI_ACTIVITY_KIND_MEMCPY2);
	if (buffer == NULL || size < n) return 0;
	CUpti_ActivityMemcpyPtoP4 *m2 = (CUpti_ActivityMemcpyPtoP4 *)buffer;
	memset(m2, 0, n);
	m2->kind = CUPTI_ACTIVITY_KIND_MEMCPY2;
	m2->copyKind = CUPTI_ACTIVITY_MEMCPY_KIND_PTOP;
	m2->bytes = bytes;
	m2->start = start;
	m2->end = end;
	m2->deviceId = device_id;
	m2->contextId = 1;
	m2->streamId = 7;
	m2->srcDeviceId = src_device_id;
	m2->srcContextId = 1;
	m2->dstDeviceId = dst_device_id;
	m2->dstContextId = 2;
	m2->correlationId = correlation;
	complete_cb(NULL, 7, buffer, size, n);
	return 1;
}

/* cudaprof_test_offer_kernels delivers kernel records for correlations
   first .. first+count-1, as many to a buffer as fit, shaped like
   cudaprof_test_offer_kernel's. It returns the number delivered. */
int cudaprof_test_offer_kernels(uint32_t first, uint32_t count) {
	if (request_cb == NULL || complete_cb == NULL) return -1;
	if (!kind_enabled(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL)) return 0;
	size_t n = record_size(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
	uint32_t done = 0;
	while (done < count) {
		uint8_t *buffer = NULL;
		size_t size = 0, max_records = 0;
		request_cb(&buffer, &size, &max_records);
		if (buffer == NULL || size < n) break;
		size_t used = 0;
		for (; done < count && used + n <= size; done++, used += n) {
			TEST_KERNEL_TYPE *k = (TEST_KERNEL_TYPE *)(buffer + used);
			uint32_t correlation = first + done;
			memset(k, 0, n);
			k->kind = CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL;
			k->name = "cudaprof_module_kernel";
			k->start = 50000 + (uint64_t)correlation * 1000;
			k->end = k->start + 100;
			k->queued = k->start - 10;
			k->submitted = k->start - 5;
			k->contextId = 1;
			k->streamId = 7;
			k->correlationId = correlation;
			k->gridX = k->gridY = k->gridZ = 1;
			k->blockX = 32;
			k->blockY = k->blockZ = 1;
			/* Geometry a consumer can recompute from the correlation:
			   every third launch is a 2x1x1 cluster launch. */
			if (correlation % 3 == 0) { k->clusterX = 2; k->clusterY = 1; k->clusterZ = 1; }
			k->staticSharedMemory = (int32_t)(correlation % 7) * 256;
			k->localMemoryPerThread = correlation % 5;
			k->localMemoryTotal_v2 = (uint64_t)correlation << 33;
			k->launchType = (uint8_t)(correlation % 4);
			k->sharedMemoryExecuted = 49152;
		}
		complete_cb(NULL, 7, buffer, size, used);
	}
	return (int)done;
}

unsigned cudaprof_test_enabled_kind_count(void) {
	unsigned n = 0;
	for (unsigned i = 0; i < TEST_MAX_ACTIVITY_KINDS; i++) {
		if (atomic_load(&enabled_kinds[i])) n++;
	}
	return n;
}

/* Records held back until something flushes. Real CUPTI hands a buffer to
   buffer_completed when that buffer fills or when a flush asks for it, and a
   run whose buffers never fill sees its records only through the second path.
   Staging a buffer here is what lets a control ask what the flush path alone
   delivers: nothing at all reaches the journal until a flush happens. */
static _Atomic unsigned flush_calls;
static _Atomic unsigned flush_delivered;
static _Atomic unsigned staged_kernels, staged_memcpys, staged_apis;
static _Atomic unsigned hw_trace_sync_calls;
static _Atomic unsigned hw_trace_synced_before_flush;

void cudaprof_test_stage_for_flush(unsigned kernels, unsigned memcpys, unsigned apis) {
	atomic_store(&staged_kernels, kernels);
	atomic_store(&staged_memcpys, memcpys);
	atomic_store(&staged_apis, apis);
}

unsigned cudaprof_test_flush_count(void) { return atomic_load(&flush_calls); }
unsigned cudaprof_test_flush_delivered(void) { return atomic_load(&flush_delivered); }
unsigned cudaprof_test_hw_trace_synced_before_flush(void) { return atomic_load(&hw_trace_synced_before_flush); }

int cuDeviceGet(int *device, int ordinal) {
	if (device == NULL || ordinal < 0) return 1;
	*device = ordinal;
	return 0;
}

int cuDevicePrimaryCtxRetain(void **pctx, int dev) {
	(void)dev;
	if (pctx == NULL) return 1;
	*pctx = (void *)(uintptr_t)0x9001;
	return 0;
}

static void *stub_current_ctx;

int cuCtxSetCurrent(void *ctx) {
	stub_current_ctx = ctx;
	return 0;
}

int cuCtxGetCurrent(void **pctx) {
	if (pctx == NULL) return 1;
	*pctx = stub_current_ctx;
	return 0;
}

static void stub_capture_violated(int invalidate);

static void (*_Atomic test_hooks[CUDAPROF_TEST_HOOKS])(void);

void cudaprof_test_set_hook(int point, void (*fn)(void)) {
	if (point >= 0 && point < CUDAPROF_TEST_HOOKS) atomic_store(&test_hooks[point], fn);
}

void cudaprof_test_hook(int point) {
	if (point < 0 || point >= CUDAPROF_TEST_HOOKS) return;
	void (*fn)(void) = atomic_exchange(&test_hooks[point], NULL);
	if (fn != NULL) fn();
}

static _Atomic uint64_t test_capture_wait_ns;

void cudaprof_test_set_capture_wait_ns(uint64_t ns) { atomic_store(&test_capture_wait_ns, ns); }
uint64_t cudaprof_test_capture_wait_ns(void) { return atomic_load(&test_capture_wait_ns); }

int cuCtxSynchronize(void) {
	cudaprof_test_hook(CUDAPROF_TEST_HOOK_SYNC);
	atomic_fetch_add(&hw_trace_sync_calls, 1);
	stub_capture_violated(1);
	return 0;
}

CUptiResult cuptiActivityEnableHWTrace(uint8_t enable) {
	(void)enable;
	return CUPTI_SUCCESS;
}

CUptiResult cuptiActivityFlushAll(uint32_t flag) {
	if (atomic_load(&flush_calls) == 0 && atomic_load(&hw_trace_sync_calls) > 0) {
		atomic_store(&hw_trace_synced_before_flush, 1);
	}
	atomic_fetch_add(&flush_calls, 1);
	/* A real flush costs time in proportion to the records it delivers. A
	   delay on the non-forced flush, the one a range stop issues, lets a test
	   tell an edge stamped before the flush from one stamped after it. */
	const char *delay = getenv("CUDAPROF_TEST_FLUSH_DELAY_MS");
	if (flag == 0 && delay != NULL) {
		long ms = strtol(delay, NULL, 10);
		struct timespec ts = {ms / 1000, (ms % 1000) * 1000000L};
		while (nanosleep(&ts, &ts) != 0) {
		}
	}
	unsigned kernels = atomic_exchange(&staged_kernels, 0);
	unsigned memcpys = atomic_exchange(&staged_memcpys, 0);
	unsigned apis = atomic_exchange(&staged_apis, 0);
	if (kernels == 0 && memcpys == 0 && apis == 0) return CUPTI_SUCCESS;
	/* Delivered on the caller's thread, as CUPTI delivers a flushed buffer,
	   so the producer's flusher really does take the buffer_completed path. */
	int placed = cudaprof_test_offer_markers(kernels, memcpys, apis, 0, 0);
	if (placed > 0) atomic_fetch_add(&flush_delivered, (unsigned)placed);
	return CUPTI_SUCCESS;
}

CUptiResult cuptiActivityGetNextRecord(uint8_t *buffer, size_t valid_size, CUpti_Activity **record) {
	if (buffer == NULL || record == NULL) return CUPTI_ERROR_INVALID_PARAMETER;
	uint8_t *next;
	if (*record == NULL) {
		next = buffer;
	} else {
		size_t n = record_size((*record)->kind);
		if (n == 0) return CUPTI_ERROR_UNKNOWN;
		next = (uint8_t *)*record + n;
	}
	if ((size_t)(next - buffer) + sizeof(CUpti_Activity) > valid_size) return CUPTI_ERROR_MAX_LIMIT_REACHED;
	CUpti_Activity *candidate = (CUpti_Activity *)next;
	size_t n = record_size(candidate->kind);
	if (n == 0 || (size_t)(next - buffer) + n > valid_size) return CUPTI_ERROR_MAX_LIMIT_REACHED;
	*record = candidate;
	return CUPTI_SUCCESS;
}

CUptiResult cuptiActivityGetNumDroppedRecords(CUcontext context, uint32_t stream_id, size_t *dropped) {
	(void)context;
	(void)stream_id;
	if (dropped == NULL) return CUPTI_ERROR_INVALID_PARAMETER;
	*dropped = atomic_exchange(&native_dropped, 0);
	return CUPTI_SUCCESS;
}

CUptiResult cuptiActivityPushExternalCorrelationId(CUpti_ExternalCorrelationKind kind, uint64_t id) { (void)kind; (void)id; return CUPTI_SUCCESS; }
CUptiResult cuptiActivityPopExternalCorrelationId(CUpti_ExternalCorrelationKind kind, uint64_t *id) { (void)kind; if (id) *id = 0; return CUPTI_SUCCESS; }
CUptiResult cuptiGetVersion(uint32_t *version) { if (version == NULL) return CUPTI_ERROR_INVALID_PARAMETER; *version = CUPTI_API_VERSION; return CUPTI_SUCCESS; }
CUptiResult cuptiGetResultString(CUptiResult result, const char **message) { (void)result; if (message) *message = "stub"; return CUPTI_SUCCESS; }

void cudaprof_test_set_native_dropped(size_t dropped) { atomic_store(&native_dropped, dropped); }
int cudaprof_test_callbacks_registered(void) { return request_cb != NULL && complete_cb != NULL; }

int cudaprof_test_request_buffer(void) {
	if (request_cb == NULL) return -1;
	uint8_t *buffer = NULL;
	size_t size = 0, max_records = 0;
	request_cb(&buffer, &size, &max_records);
	return buffer != NULL && size != 0;
}

/* Fills one buffer with the requested record mix and delivers it. Returns the
   number of records actually placed, which is the offered count for that
   buffer; a return of zero means the producer's buffer pool was exhausted and
   nothing was offered. */
int cudaprof_test_offer(unsigned kernels, unsigned memcpys, unsigned apis, unsigned externals) {
	return cudaprof_test_offer_markers(kernels, memcpys, apis, externals, 0);
}

/* Markers are offered in START/END pairs sharing an id, because that is the
   only shape CUPTI delivers an NVTX range in. A caller asking for an odd
   count gets a trailing START with no END, which is the open-range case a
   consumer has to survive rather than a malformed input. */
int cudaprof_test_offer_markers(unsigned kernels, unsigned memcpys, unsigned apis, unsigned externals, unsigned markers) {
	return cudaprof_test_offer_mix(kernels, memcpys, apis, externals, markers, 0);
}

/* Memsets are offered above the other counts for the same reason markers are:
   a scenario calibrated on a kernel/memcpy/api mix keeps that mix when a
   memset count is added to it. */
int cudaprof_test_offer_mix(unsigned kernels, unsigned memcpys, unsigned apis, unsigned externals, unsigned markers, unsigned memsets) {
	return cudaprof_test_offer_undecoded(kernels, memcpys, apis, externals, markers, memsets, 0);
}

/* undecoded records carry a kind the producer has no branch for. CUPTI
   delivers only kinds that were enabled, so this shape does not arise from a
   cuptiActivityEnable the agent made; it is what a runtime newer than the
   build delivers, and what the decode loop's final else has to answer for. */
int cudaprof_test_offer_undecoded(unsigned kernels, unsigned memcpys, unsigned apis, unsigned externals, unsigned markers, unsigned memsets, unsigned undecoded) {
	return cudaprof_test_offer_tiers(kernels, memcpys, apis, externals, markers, memsets, undecoded, 0, 0, 0);
}

/* cudaprof_test_offer_graph_replays offers what CUPTI delivers for a graph of
   nodes kernel nodes launched replays times, in one buffer.

   It models the trade the graph trace kind makes. With
   CUPTI_ACTIVITY_KIND_GRAPH_TRACE enabled, each replay is one envelope and
   the kernels inside it are not delivered (cupti_activity.h: a graph trace
   "represents execution for a graph without giving visibility about the
   execution of its nodes"). With it off, each replay delivers one kernel
   record per node, carrying the graph id and the node's id. The kernels of
   one replay share the replay's correlation id, as the launch's do. Graph and
   node ids exist only in the CUDA 13 kernel layout, so a CUDA 12 build
   delivers the node kernels with no ids, as that CUPTI would.

   Returns the number of records placed, or -1 without buffer callbacks. */
int cudaprof_test_offer_graph_replays(unsigned nodes, unsigned replays) {
	if (request_cb == NULL || complete_cb == NULL) return -1;
	uint8_t *buffer = NULL;
	size_t size = 0, max_records = 0;
	request_cb(&buffer, &size, &max_records);
	if (buffer == NULL || size == 0) return 0;
	int envelopes = kind_enabled(CUPTI_ACTIVITY_KIND_GRAPH_TRACE);
	size_t offset = 0;
	int placed = 0;
	for (unsigned r = 0; r < replays; r++) {
		uint32_t correlation = atomic_fetch_add(&next_correlation, 1) + 1;
		if (cudaprof_test_callback_enabled(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch)) {
			CUpti_CallbackData data = {0};
			data.callbackSite = CUPTI_API_ENTER;
			data.correlationId = correlation;
			subscriber_cb(subscriber_data, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch, &data);
		}
		uint64_t start = 20000 + (uint64_t)r * 1000;
		if (envelopes) {
			size_t n = record_size(CUPTI_ACTIVITY_KIND_GRAPH_TRACE);
			if (offset + n > size) break;
			CUpti_ActivityGraphTrace *g = (CUpti_ActivityGraphTrace *)(buffer + offset);
			memset(g, 0, n);
			g->kind = CUPTI_ACTIVITY_KIND_GRAPH_TRACE;
			g->correlationId = correlation;
			g->start = start;
			g->end = start + 100 * (uint64_t)nodes + 50;
			g->graphId = 5;
			g->contextId = 1;
			g->streamId = 7;
			offset += n;
			placed++;
			continue;
		}
		if (!kind_enabled(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL)) continue;
		for (unsigned i = 0; i < nodes; i++) {
			size_t n = record_size(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
			if (offset + n > size) break;
			TEST_KERNEL_TYPE *k = (TEST_KERNEL_TYPE *)(buffer + offset);
			memset(k, 0, n);
			k->kind = CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL;
			k->name = "cudaprof_graph_node";
			k->start = start + 25 + (uint64_t)i * 100;
			k->end = k->start + 80;
			k->queued = k->start - 10;
			k->submitted = k->start - 5;
			k->contextId = 1;
			k->streamId = 7;
			k->correlationId = correlation;
			k->gridX = k->gridY = k->gridZ = 1;
			k->blockX = 32;
			k->blockY = k->blockZ = 1;
			k->graphId = 5;
			k->graphNodeId = (uint64_t)i + 1;
			offset += n;
			placed++;
		}
	}
	complete_cb(NULL, 7, buffer, size, offset);
	return placed;
}

/* Buffers the stub has asked for and not yet returned, standing for the
   buffers a real CUPTI holds while its contexts fill them. */
#define TEST_MAX_HELD 256
static uint8_t *held_buffers[TEST_MAX_HELD];
static size_t held_sizes[TEST_MAX_HELD];
static unsigned held_count;

/* cudaprof_test_hold_buffers asks the producer for n buffers and keeps the
   ones it grants, returning how many that was. */
int cudaprof_test_hold_buffers(unsigned n) {
	if (request_cb == NULL) return -1;
	int granted = 0;
	for (unsigned i = 0; i < n && held_count < TEST_MAX_HELD; i++) {
		uint8_t *buffer = NULL;
		size_t size = 0, max_records = 0;
		request_cb(&buffer, &size, &max_records);
		if (buffer == NULL || size == 0) continue;
		held_buffers[held_count] = buffer;
		held_sizes[held_count] = size;
		held_count++;
		granted++;
	}
	return granted;
}

/* cudaprof_test_release_held completes every held buffer with no records. */
void cudaprof_test_release_held(void) {
	for (unsigned i = 0; i < held_count; i++) complete_cb(NULL, 0, held_buffers[i], held_sizes[i], 0);
	held_count = 0;
}

/* cudaprof_test_offer_api_calls offers, in one buffer, the API records of a
   run that called every cbid in [first, limit) of one domain, cbid c called
   1 + c%3 times, each call with its own correlation id. A domain whose kind
   is not enabled delivers nothing, as CUPTI would. Returns the number of
   records placed, 0 when the producer's pool was exhausted, or -1 without
   buffer callbacks. */
int cudaprof_test_offer_api_calls(int driver, uint32_t first, uint32_t limit) {
	if (request_cb == NULL || complete_cb == NULL) return -1;
	CUpti_ActivityKind kind = driver ? CUPTI_ACTIVITY_KIND_DRIVER : CUPTI_ACTIVITY_KIND_RUNTIME;
	if (!kind_enabled(kind)) return 0;
	uint8_t *buffer = NULL;
	size_t size = 0, max_records = 0;
	request_cb(&buffer, &size, &max_records);
	if (buffer == NULL || size == 0) return 0;
	size_t n = record_size(kind), offset = 0;
	int placed = 0;
	for (uint32_t cbid = first; cbid < limit; cbid++) {
		for (uint32_t k = 0; k <= cbid % 3u; k++) {
			if (offset + n > size) break;
			CUpti_ActivityAPI *a = (CUpti_ActivityAPI *)(buffer + offset);
			memset(a, 0, n);
			uint32_t correlation = atomic_fetch_add(&next_correlation, 1) + 1;
			a->kind = kind;
			a->cbid = cbid;
			a->start = 3000 + correlation;
			a->end = a->start + 5;
			a->processId = 1;
			a->threadId = 2;
			a->correlationId = correlation;
			offset += n;
			placed++;
		}
	}
	complete_cb(NULL, 0, buffer, size, offset);
	return placed;
}

int cudaprof_test_offer_api(int driver, uint32_t cbid, uint32_t correlation) {
	if (request_cb == NULL || complete_cb == NULL) return -1;
	CUpti_ActivityKind kind = driver ? CUPTI_ACTIVITY_KIND_DRIVER : CUPTI_ACTIVITY_KIND_RUNTIME;
	if (!kind_enabled(kind)) return 0;
	uint8_t *buffer = NULL;
	size_t size = 0, max_records = 0;
	request_cb(&buffer, &size, &max_records);
	size_t n = record_size(kind);
	if (buffer == NULL || size < n) return 0;
	CUpti_ActivityAPI *a = (CUpti_ActivityAPI *)buffer;
	memset(a, 0, n);
	a->kind = kind;
	a->cbid = cbid;
	a->start = 3000 + correlation;
	a->end = a->start + 5;
	a->processId = 1;
	a->threadId = 2;
	a->correlationId = correlation;
	complete_cb(NULL, 0, buffer, size, n);
	return 1;
}

/* Overheads, graph traces and syncs are offered above the other counts on the
   same rule as markers and memsets: a scenario calibrated on a kernel/memcpy/
   api mix keeps that mix when one of them is added to it.

   The three are the kinds a consumer must not count as device work. The stub
   gives each a span that overlaps the hole between the kernels it writes, so a
   consumer that does count them erases idle time rather than merely reporting
   an extra record. */
int cudaprof_test_offer_tiers(unsigned kernels, unsigned memcpys, unsigned apis, unsigned externals, unsigned markers, unsigned memsets, unsigned undecoded, unsigned overheads, unsigned graph_traces, unsigned syncs) {
	if (request_cb == NULL || complete_cb == NULL) return -1;
	uint8_t *buffer = NULL;
	size_t size = 0, max_records = 0;
	request_cb(&buffer, &size, &max_records);
	if (buffer == NULL || size == 0) return 0;
	size_t offset = 0;
	int placed = 0;
	unsigned markers_placed = 0;
	for (;;) {
		CUpti_ActivityKind kind;
		if (kernels) { kind = CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL; kernels--; }
		else if (memcpys) { kind = CUPTI_ACTIVITY_KIND_MEMCPY; memcpys--; }
		else if (apis) { kind = CUPTI_ACTIVITY_KIND_RUNTIME; apis--; }
		else if (externals) { kind = CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION; externals--; }
		else if (markers) { kind = CUPTI_ACTIVITY_KIND_MARKER; markers--; }
		else if (memsets) { kind = CUPTI_ACTIVITY_KIND_MEMSET; memsets--; }
		else if (undecoded) { kind = CUPTI_ACTIVITY_KIND_TEST_UNDECODED; undecoded--; }
		else if (overheads) { kind = CUPTI_ACTIVITY_KIND_OVERHEAD; overheads--; }
		else if (graph_traces) { kind = CUPTI_ACTIVITY_KIND_GRAPH_TRACE; graph_traces--; }
		else if (syncs) { kind = CUPTI_ACTIVITY_KIND_SYNCHRONIZATION; syncs--; }
		else break;
		if (kind != CUPTI_ACTIVITY_KIND_TEST_UNDECODED && !kind_enabled(kind)) continue;
		size_t n = record_size(kind);
		if (offset + n > size) break;
		uint8_t *slot = buffer + offset;
		memset(slot, 0, n);
		uint32_t correlation = atomic_fetch_add(&next_correlation, 1) + 1;
		switch (kind) {
		case CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL: {
			TEST_KERNEL_TYPE *k = (TEST_KERNEL_TYPE *)slot;
			k->kind = kind;
			k->name = "cudaprof_control_kernel";
			k->start = 1000 + correlation;
			k->end = k->start + 100;
			k->queued = k->start - 10;
			k->submitted = k->start - 5;
			k->deviceId = correlation & 1u;
			k->contextId = 1;
			k->streamId = 7;
			k->correlationId = correlation;
			k->gridX = 1;
			k->gridY = 1;
			k->gridZ = 1;
			k->blockX = 32;
			k->blockY = 1;
			k->blockZ = 1;
			k->registersPerThread = 32;
			k->dynamicSharedMemory = 1024;
#if CUPTI_API_VERSION >= 130000
			k->graphId = 0;
			k->graphNodeId = 0;
#endif
			break;
		}
		case CUPTI_ACTIVITY_KIND_MEMCPY: {
			CUpti_ActivityMemcpy6 *m = (CUpti_ActivityMemcpy6 *)slot;
			m->kind = kind;
			m->start = 2000 + correlation;
			m->end = m->start + 20;
			m->bytes = 4096;
			m->copyKind = 1;
			m->runtimeCorrelationId = correlation;
			m->deviceId = correlation & 1u;
			m->contextId = 1;
			m->streamId = 7;
			m->correlationId = correlation;
			break;
		}
		case CUPTI_ACTIVITY_KIND_TEST_UNDECODED:
			((CUpti_Activity *)slot)->kind = kind;
			break;
		case CUPTI_ACTIVITY_KIND_OVERHEAD: {
			CUpti_ActivityOverhead *o = (CUpti_ActivityOverhead *)slot;
			o->kind = kind;
			o->overheadKind = CUPTI_ACTIVITY_OVERHEAD_CUPTI_BUFFER_FLUSH;
			/* A thread, not a device: this is where CUPTI's own cost is
			   actually charged, and a stub that handed the agent a device id
			   would hide the resolution problem the consumer has to solve. */
			o->objectKind = CUPTI_ACTIVITY_OBJECT_THREAD;
			o->objectId.pt.processId = 4242;
			o->objectId.pt.threadId = 99;
			o->start = 6000 + correlation;
			o->end = o->start + 70;
			break;
		}
		case CUPTI_ACTIVITY_KIND_GRAPH_TRACE: {
			CUpti_ActivityGraphTrace *g = (CUpti_ActivityGraphTrace *)slot;
			g->kind = kind;
			g->correlationId = correlation;
			g->start = 7000 + correlation;
			g->end = g->start + 90;
			g->deviceId = correlation & 1u;
			g->graphId = 5;
			g->contextId = 1;
			g->streamId = 7;
			break;
		}
		case CUPTI_ACTIVITY_KIND_SYNCHRONIZATION: {
			CUpti_ActivitySynchronization *y = (CUpti_ActivitySynchronization *)slot;
			y->kind = kind;
			y->type = CUPTI_ACTIVITY_SYNCHRONIZATION_TYPE_STREAM_SYNCHRONIZE;
			y->start = 8000 + correlation;
			y->end = y->start + 60;
			y->correlationId = correlation;
			y->contextId = 1;
			y->streamId = 7;
			y->cudaEventId = 3;
			break;
		}
		case CUPTI_ACTIVITY_KIND_MEMSET: {
			CUpti_ActivityMemset4 *ms = (CUpti_ActivityMemset4 *)slot;
			ms->kind = kind;
			ms->start = 5000 + correlation;
			ms->end = ms->start + 40;
			ms->bytes = 8192;
			ms->value = 0;
			ms->deviceId = correlation & 1u;
			ms->contextId = 1;
			ms->streamId = 7;
			ms->correlationId = correlation;
			break;
		}
		case CUPTI_ACTIVITY_KIND_RUNTIME: {
			CUpti_ActivityAPI *a = (CUpti_ActivityAPI *)slot;
			a->kind = kind;
			a->cbid = 211;
			a->start = 3000 + correlation;
			a->end = a->start + 5;
			a->processId = 1;
			a->threadId = 2;
			a->correlationId = correlation;
			a->returnValue = 0;
			break;
		}
		case CUPTI_ACTIVITY_KIND_MARKER: {
			CUpti_ActivityMarker2 *m = (CUpti_ActivityMarker2 *)slot;
			m->kind = kind;
			m->flags = (markers_placed % 2u) == 0u ? CUPTI_ACTIVITY_FLAG_MARKER_START : CUPTI_ACTIVITY_FLAG_MARKER_END;
			m->id = (markers_placed / 2u) + 1u;
			markers_placed++;
			m->timestamp = 4000 + correlation;
			m->objectKind = CUPTI_ACTIVITY_OBJECT_THREAD;
			m->objectId.pt.processId = 1;
			m->objectId.pt.threadId = 2;
			m->name = "cudaprof_control_range";
			m->domain = "cudaprof";
			break;
		}
		default: {
			CUpti_ActivityExternalCorrelation *x = (CUpti_ActivityExternalCorrelation *)slot;
			x->kind = kind;
			x->externalKind = 1;
			x->externalId = correlation;
			x->correlationId = correlation;
			break;
		}
		}
		offset += n;
		placed++;
	}
	complete_cb(NULL, 7, buffer, size, offset);
	return placed;
}

/* The real CUPTI exports this from 13.2 on, and the producer resolves it with
   dlsym(RTLD_DEFAULT, ...). Without a definition here that lookup found
   nothing, so every layout check the producer makes was skipped in every
   scenario and only the CUDAPROF_TEST_STRUCT_SIZE_FN builds reached them.
   Reporting the compiled sizes is the compatible case. On its own that arm
   is tautological: these sizeof expressions and the producer's come from the
   same headers in the same build, so the check compares the layout against
   itself and cannot reject. The short-size mocks below are the other half of
   the control and the only reason the comparison discriminates -- delete them
   and what is left is an assertion that cannot fail. */
#ifndef CUDAPROF_TEST_NO_STRUCT_SIZE_SYMBOL
CUptiResult cuptiActivityGetStructSize(CUpti_ActivityKind kind, uint32_t flags, size_t *size) {
	(void)flags;
	if (size == NULL) return CUPTI_ERROR_INVALID_PARAMETER;
	switch (kind) {
	case CUPTI_ACTIVITY_KIND_UNIFIED_MEMORY_COUNTER:
		*size = sizeof(CUpti_ActivityUnifiedMemoryCounter3);
        const char *memory_size=getenv("CUDAPROF_TEST_UM_STRUCT_SIZE");
        if(memory_size!=NULL)*size=(size_t)strtoul(memory_size,NULL,10);
		return CUPTI_SUCCESS;
	case CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL:
	case CUPTI_ACTIVITY_KIND_KERNEL:
		*size = sizeof(TEST_KERNEL_TYPE);
		return CUPTI_SUCCESS;
	case CUPTI_ACTIVITY_KIND_MEMCPY:
		*size = sizeof(CUpti_ActivityMemcpy6);
		return CUPTI_SUCCESS;
	case CUPTI_ACTIVITY_KIND_MEMCPY2:
		*size = sizeof(CUpti_ActivityMemcpyPtoP4);
		return CUPTI_SUCCESS;
	case CUPTI_ACTIVITY_KIND_MEMSET:
		*size = sizeof(CUpti_ActivityMemset4);
		return CUPTI_SUCCESS;
	case CUPTI_ACTIVITY_KIND_OVERHEAD:
		*size = sizeof(CUpti_ActivityOverhead);
		return CUPTI_SUCCESS;
	case CUPTI_ACTIVITY_KIND_GRAPH_TRACE:
		*size = sizeof(CUpti_ActivityGraphTrace);
		return CUPTI_SUCCESS;
	case CUPTI_ACTIVITY_KIND_SYNCHRONIZATION:
		*size = sizeof(CUpti_ActivitySynchronization);
		return CUPTI_SUCCESS;
	default:
		return CUPTI_ERROR_NOT_SUPPORTED;
	}
}

#endif /* CUDAPROF_TEST_NO_STRUCT_SIZE_SYMBOL */
CUptiResult cudaprof_test_mock_short_kernel_struct_size(CUpti_ActivityKind kind, uint32_t flags, size_t *size) {
	(void)flags;
	if (size == NULL) return CUPTI_ERROR_INVALID_PARAMETER;
	if (kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL || kind == CUPTI_ACTIVITY_KIND_KERNEL) {
		*size = sizeof(CUpti_ActivityKernel9) > 8 ? sizeof(CUpti_ActivityKernel9) - 8 : 1;
		return CUPTI_SUCCESS;
	}
	if (kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
		*size = sizeof(CUpti_ActivityMemcpy6);
		return CUPTI_SUCCESS;
	}
	if (kind == CUPTI_ACTIVITY_KIND_MEMSET) {
		*size = sizeof(CUpti_ActivityMemset4);
		return CUPTI_SUCCESS;
	}
	if (kind == CUPTI_ACTIVITY_KIND_OVERHEAD) {
		*size = sizeof(CUpti_ActivityOverhead);
		return CUPTI_SUCCESS;
	}
	if (kind == CUPTI_ACTIVITY_KIND_SYNCHRONIZATION) {
		*size = sizeof(CUpti_ActivitySynchronization);
		return CUPTI_SUCCESS;
	}
	if (kind == CUPTI_ACTIVITY_KIND_GRAPH_TRACE) {
		*size = sizeof(CUpti_ActivityGraphTrace);
		return CUPTI_SUCCESS;
	}
	return CUPTI_ERROR_NOT_SUPPORTED;
}

CUptiResult cudaprof_test_mock_short_memcpy_struct_size(CUpti_ActivityKind kind, uint32_t flags, size_t *size) {
	(void)flags;
	if (size == NULL) return CUPTI_ERROR_INVALID_PARAMETER;
	if (kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL || kind == CUPTI_ACTIVITY_KIND_KERNEL) {
		*size = sizeof(CUpti_ActivityKernel9);
		return CUPTI_SUCCESS;
	}
	if (kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
		*size = sizeof(CUpti_ActivityMemcpy6) > 8 ? sizeof(CUpti_ActivityMemcpy6) - 8 : 1;
		return CUPTI_SUCCESS;
	}
	if (kind == CUPTI_ACTIVITY_KIND_MEMSET) {
		*size = sizeof(CUpti_ActivityMemset4);
		return CUPTI_SUCCESS;
	}
	if (kind == CUPTI_ACTIVITY_KIND_OVERHEAD) {
		*size = sizeof(CUpti_ActivityOverhead);
		return CUPTI_SUCCESS;
	}
	if (kind == CUPTI_ACTIVITY_KIND_SYNCHRONIZATION) {
		*size = sizeof(CUpti_ActivitySynchronization);
		return CUPTI_SUCCESS;
	}
	if (kind == CUPTI_ACTIVITY_KIND_GRAPH_TRACE) {
		*size = sizeof(CUpti_ActivityGraphTrace);
		return CUPTI_SUCCESS;
	}
	return CUPTI_ERROR_NOT_SUPPORTED;
}

/* cudaprof_test_mock_short_graph_trace_struct_size reports every layout at its
   compiled size except the graph trace record, which it reports short. It is
   the runtime on which a graph trace request cannot be met. */
CUptiResult cudaprof_test_mock_short_graph_trace_struct_size(CUpti_ActivityKind kind, uint32_t flags, size_t *size) {
	(void)flags;
	if (size == NULL) return CUPTI_ERROR_INVALID_PARAMETER;
	switch (kind) {
	case CUPTI_ACTIVITY_KIND_UNIFIED_MEMORY_COUNTER:
		*size = sizeof(CUpti_ActivityUnifiedMemoryCounter3);
        const char *memory_size=getenv("CUDAPROF_TEST_UM_STRUCT_SIZE");
        if(memory_size!=NULL)*size=(size_t)strtoul(memory_size,NULL,10);
		return CUPTI_SUCCESS;
	case CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL:
	case CUPTI_ACTIVITY_KIND_KERNEL:
		*size = sizeof(TEST_KERNEL_TYPE);
		return CUPTI_SUCCESS;
	case CUPTI_ACTIVITY_KIND_MEMCPY:
		*size = sizeof(CUpti_ActivityMemcpy6);
		return CUPTI_SUCCESS;
	case CUPTI_ACTIVITY_KIND_MEMCPY2:
		*size = sizeof(CUpti_ActivityMemcpyPtoP4);
		return CUPTI_SUCCESS;
	case CUPTI_ACTIVITY_KIND_MEMSET:
		*size = sizeof(CUpti_ActivityMemset4);
		return CUPTI_SUCCESS;
	case CUPTI_ACTIVITY_KIND_OVERHEAD:
		*size = sizeof(CUpti_ActivityOverhead);
		return CUPTI_SUCCESS;
	case CUPTI_ACTIVITY_KIND_GRAPH_TRACE:
		*size = sizeof(CUpti_ActivityGraphTrace) - 8;
		return CUPTI_SUCCESS;
	case CUPTI_ACTIVITY_KIND_SYNCHRONIZATION:
		*size = sizeof(CUpti_ActivitySynchronization);
		return CUPTI_SUCCESS;
	default:
		return CUPTI_ERROR_NOT_SUPPORTED;
	}
}

/* PC sampling. By default the harness reports the surface unavailable: a
   producer that treats an unavailable sampler as a failure of the whole
   capture would fail here, which is the point.

   When cudaprof_test_configure_pcsampling enables the stub, it models CUPTI
   13's per-context state caching: cuptiPCSamplingEnable allocates per-context
   state once and caches the stall-reason count produced at that moment,
   returning the cached count on subsequent calls until cuptiPCSamplingDisable
   tears the state down. As on a device, there is nothing to sample until a
   kernel launches: a started sampler returns no PCs before the first
   cudaprof_test_launch_context, so no sample can precede its module's load. */
static int pcsampling_stub_mode;
static int pcsampling_stub_ready_after;
static size_t pcsampling_stub_num_reasons;
static int pcsampling_stub_only_not_issued;
static int pcsampling_stub_state_allocated;
static int pcsampling_stub_enable_calls;
static size_t pcsampling_stub_cached_reasons;
static size_t pcsampling_stub_configured_reasons;
static int pcsampling_stub_started;
static int pcsampling_stub_drainable;
static unsigned pcsampling_stub_start_calls;
static unsigned pcsampling_stub_stop_calls;
static atomic_int pcsampling_stub_launched;
static size_t pcsampling_stub_emitted_pcs;
static CUpti_PCSamplingData *pcsampling_stub_output_buf;
static atomic_uint pcsampling_stub_getdata_calls;
static atomic_uint pcsampling_stub_emit_call;

void cudaprof_test_configure_pcsampling(int ready_after_calls, size_t num_reasons, int only_not_issued) {
	pcsampling_stub_mode = 1;
	pcsampling_stub_ready_after = ready_after_calls;
	pcsampling_stub_num_reasons = num_reasons;
	pcsampling_stub_only_not_issued = only_not_issued;
	pcsampling_stub_state_allocated = 0;
	pcsampling_stub_enable_calls = 0;
	pcsampling_stub_cached_reasons = 0;
	pcsampling_stub_configured_reasons = 0;
	pcsampling_stub_started = 0;
	pcsampling_stub_drainable = 0;
	pcsampling_stub_start_calls = 0;
	pcsampling_stub_stop_calls = 0;
	atomic_store(&pcsampling_stub_launched, 0);
	pcsampling_stub_emitted_pcs = 0;
	pcsampling_stub_output_buf = NULL;
	atomic_store(&pcsampling_stub_getdata_calls, 0);
	atomic_store(&pcsampling_stub_emit_call, 0);
}

int cudaprof_test_pcsampling_wait_drained(unsigned timeout_ms) {
	for (unsigned waited = 0; waited <= timeout_ms; waited++) {
		unsigned emit = atomic_load(&pcsampling_stub_emit_call);
		if (emit != 0 && atomic_load(&pcsampling_stub_getdata_calls) > emit) return 1;
		struct timespec ts = {0, 1000000L};
		nanosleep(&ts, NULL);
	}
	return 0;
}

unsigned cudaprof_test_pcsampling_enable_calls(void) {
	return (unsigned)pcsampling_stub_enable_calls;
}

unsigned cudaprof_test_pcsampling_start_calls(void) {
	return pcsampling_stub_start_calls;
}

unsigned cudaprof_test_pcsampling_stop_calls(void) {
	return pcsampling_stub_stop_calls;
}

int cudaprof_test_pcsampling_started(void) {
	return pcsampling_stub_started;
}

size_t cudaprof_test_pcsampling_configured_reasons(void) {
	return pcsampling_stub_configured_reasons;
}

int cudaprof_test_create_context(CUcontext ctx) {
	if (!subscriber_live || subscriber_cb == NULL) return 0;
	if (!cudaprof_test_callback_enabled(CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_CONTEXT_CREATED)) return 0;
	CUpti_ResourceData res;
	memset(&res, 0, sizeof res);
	res.context = ctx;
	subscriber_cb(subscriber_data, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_CONTEXT_CREATED, &res);
	return 1;
}

int cudaprof_test_activate_context(CUcontext ctx, unsigned cbid) {
	if (!subscriber_live || subscriber_cb == NULL) return 0;
	if (!cudaprof_test_callback_enabled(CUPTI_CB_DOMAIN_DRIVER_API, cbid)) return 0;
	CUpti_CallbackData data;
	memset(&data, 0, sizeof data);
	data.callbackSite = CUPTI_API_EXIT;
	data.functionName = "cuCtxSetCurrent";
	data.context = ctx;
	data.correlationId = 1;
	subscriber_cb(subscriber_data, CUPTI_CB_DOMAIN_DRIVER_API, (CUpti_CallbackId)cbid, &data);
	return 1;
}

int cudaprof_test_launch_context(CUcontext ctx, unsigned domain, unsigned cbid) {
	atomic_store(&pcsampling_stub_launched, 1);
	if (!subscriber_live || subscriber_cb == NULL) return 0;
	if (!cudaprof_test_callback_enabled(domain, cbid)) return 0;
	CUpti_CallbackData data;
	memset(&data, 0, sizeof data);
	data.callbackSite = CUPTI_API_ENTER;
	data.functionName = "cuLaunchKernel";
	data.context = ctx;
	data.correlationId = 2;
	subscriber_cb(subscriber_data, (CUpti_CallbackDomain)domain, (CUpti_CallbackId)cbid, &data);
	return 1;
}

static size_t pcsampling_stub_target_pcs(void) {
	const char *env = getenv("CUDAPROF_TEST_PCSAMPLING_DISTINCT_PCS");
	if (env != NULL && *env != '\0') {
		unsigned long n = strtoul(env, NULL, 10);
		if (n > 0) return (size_t)n;
	}
	return 1;
}

static void pcsampling_stub_write_sample(CUpti_PCSamplingData *d) {
	if (d == NULL || d->collectNumPcs == 0 || d->pPcData == NULL || d->pPcData[0].stallReason == NULL) return;
	size_t target = pcsampling_stub_target_pcs();
	if (pcsampling_stub_emitted_pcs >= target) {
		d->totalNumPcs = 0;
		d->totalSamples = 0;
		d->droppedSamples = 0;
		d->remainingNumPcs = 0;
		return;
	}
	size_t remaining = target - pcsampling_stub_emitted_pcs;
	size_t batch = remaining > d->collectNumPcs ? d->collectNumPcs : remaining;
	d->totalNumPcs = batch;
	d->totalSamples = batch * 7;
	/* CUDAPROF_TEST_PCSAMPLING_NON_USER adds that many samples CUPTI counted
	   and attributed to no user kernel to each filled buffer. */
	const char *non_user_env = getenv("CUDAPROF_TEST_PCSAMPLING_NON_USER");
	if (non_user_env != NULL && *non_user_env != '\0') {
		d->nonUsrKernelsTotalSamples = strtoull(non_user_env, NULL, 10);
		d->totalSamples += d->nonUsrKernelsTotalSamples;
	}
	d->droppedSamples = 0;
	d->remainingNumPcs = remaining - batch;
	size_t modulo = 0;
	const char *mod_env = getenv("CUDAPROF_TEST_PCSAMPLING_REPEAT_MODULO");
	if (mod_env != NULL && *mod_env != '\0') {
		modulo = (size_t)strtoul(mod_env, NULL, 10);
	}
	for (size_t i = 0; i < batch; i++) {
		size_t idx = pcsampling_stub_emitted_pcs + i;
		if (modulo > 0) idx %= modulo;
		d->pPcData[i].cubinCrc = 0x1234;
		d->pPcData[i].pcOffset = 0x80 + (uint64_t)(idx * 16);
		d->pPcData[i].functionName = "cudaprof_pcsample_kernel";
		d->pPcData[i].stallReasonCount = 1;
		d->pPcData[i].stallReason[0].pcSamplingStallReasonIndex = 100;
		d->pPcData[i].stallReason[0].samples = 7;
	}
	pcsampling_stub_emitted_pcs += batch;
}

CUptiResult cuptiPCSamplingEnable(CUpti_PCSamplingEnableParams *pParams) {
	if (!pcsampling_stub_mode) return CUPTI_ERROR_NOT_SUPPORTED;
	if (pParams == NULL || pParams->ctx == NULL) return CUPTI_ERROR_INVALID_PARAMETER;
	if (!pcsampling_stub_state_allocated) {
		pcsampling_stub_state_allocated = 1;
		pcsampling_stub_enable_calls++;
		if (pcsampling_stub_enable_calls > pcsampling_stub_ready_after) {
			pcsampling_stub_cached_reasons = pcsampling_stub_num_reasons;
		} else {
			pcsampling_stub_cached_reasons = 0;
		}
	}
	return CUPTI_SUCCESS;
}

CUptiResult cuptiPCSamplingDisable(CUpti_PCSamplingDisableParams *pParams) {
	if (!pcsampling_stub_mode) return CUPTI_ERROR_NOT_SUPPORTED;
	if (pParams == NULL || pParams->ctx == NULL) return CUPTI_ERROR_INVALID_PARAMETER;
	if ((pcsampling_stub_started || pcsampling_stub_drainable) && atomic_load(&pcsampling_stub_launched) && pcsampling_stub_emitted_pcs < pcsampling_stub_target_pcs()) {
		pcsampling_stub_write_sample(pcsampling_stub_output_buf);
	}
	pcsampling_stub_started = 0;
	pcsampling_stub_drainable = 0;
	pcsampling_stub_state_allocated = 0;
	return CUPTI_SUCCESS;
}

CUptiResult cuptiPCSamplingStart(CUpti_PCSamplingStartParams *pParams) {
	if (!pcsampling_stub_mode) return CUPTI_ERROR_NOT_SUPPORTED;
	if (pParams == NULL || pParams->ctx == NULL || !pcsampling_stub_state_allocated) return CUPTI_ERROR_INVALID_PARAMETER;
	pcsampling_stub_started = 1;
	pcsampling_stub_drainable = 0;
	pcsampling_stub_start_calls++;
	pcsampling_stub_emitted_pcs = 0;
	return CUPTI_SUCCESS;
}

CUptiResult cuptiPCSamplingStop(CUpti_PCSamplingStopParams *pParams) {
	if (!pcsampling_stub_mode) return CUPTI_ERROR_NOT_SUPPORTED;
	if (pParams == NULL || pParams->ctx == NULL || !pcsampling_stub_started) return CUPTI_ERROR_INVALID_PARAMETER;
	pcsampling_stub_started = 0;
	pcsampling_stub_stop_calls++;
	if (atomic_load(&pcsampling_stub_launched) && pcsampling_stub_emitted_pcs < pcsampling_stub_target_pcs()) {
		pcsampling_stub_drainable = 1;
	}
	return CUPTI_SUCCESS;
}

CUptiResult cuptiPCSamplingGetData(CUpti_PCSamplingGetDataParams *pParams) {
	if (!pcsampling_stub_mode) return CUPTI_ERROR_NOT_SUPPORTED;
	if (pParams == NULL || pParams->pcSamplingData == NULL) return CUPTI_ERROR_INVALID_PARAMETER;
	CUpti_PCSamplingData *d = (CUpti_PCSamplingData *)pParams->pcSamplingData;
	unsigned call = atomic_fetch_add(&pcsampling_stub_getdata_calls, 1) + 1;
	if ((pcsampling_stub_started || pcsampling_stub_drainable) && atomic_load(&pcsampling_stub_launched) && pcsampling_stub_emitted_pcs < pcsampling_stub_target_pcs()) {
		pcsampling_stub_write_sample(d);
		atomic_store(&pcsampling_stub_emit_call, call);
		if (pcsampling_stub_emitted_pcs >= pcsampling_stub_target_pcs()) {
			pcsampling_stub_drainable = 0;
		}
		return CUPTI_SUCCESS;
	}
	pcsampling_stub_drainable = 0;
	d->totalNumPcs = 0;
	d->totalSamples = 0;
	d->droppedSamples = 0;
	d->remainingNumPcs = 0;
	return CUPTI_SUCCESS;
}

CUptiResult cuptiPCSamplingSetConfigurationAttribute(CUpti_PCSamplingConfigurationInfoParams *pParams) {
	if (!pcsampling_stub_mode) return CUPTI_ERROR_NOT_SUPPORTED;
	if (pParams == NULL || pParams->pPCSamplingConfigurationInfo == NULL) return CUPTI_ERROR_INVALID_PARAMETER;
	for (size_t i = 0; i < pParams->numAttributes; i++) {
		CUpti_PCSamplingConfigurationInfo *info = &pParams->pPCSamplingConfigurationInfo[i];
		if (info->attributeType == CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_STALL_REASON) {
			pcsampling_stub_configured_reasons = info->attributeData.stallReasonData.stallReasonCount;
		} else if (info->attributeType == CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_SAMPLING_DATA_BUFFER) {
			pcsampling_stub_output_buf = (CUpti_PCSamplingData *)info->attributeData.samplingDataBufferData.samplingDataBuffer;
		}
	}
	return CUPTI_SUCCESS;
}

CUptiResult cuptiPCSamplingGetNumStallReasons(CUpti_PCSamplingGetNumStallReasonsParams *pParams) {
	if (!pcsampling_stub_mode) return CUPTI_ERROR_NOT_SUPPORTED;
	if (pParams == NULL || pParams->numStallReasons == NULL || !pcsampling_stub_state_allocated) return CUPTI_ERROR_INVALID_PARAMETER;
	*pParams->numStallReasons = pcsampling_stub_cached_reasons;
	return CUPTI_SUCCESS;
}

CUptiResult cuptiPCSamplingGetStallReasons(CUpti_PCSamplingGetStallReasonsParams *pParams) {
	if (!pcsampling_stub_mode) return CUPTI_ERROR_NOT_SUPPORTED;
	if (pParams == NULL || pParams->stallReasonIndex == NULL || pParams->stallReasons == NULL) return CUPTI_ERROR_INVALID_PARAMETER;
	for (size_t i = 0; i < pParams->numStallReasons; i++) {
		pParams->stallReasonIndex[i] = (uint32_t)(100 + i);
		if (pcsampling_stub_only_not_issued || (i % 2) == 1) {
			snprintf(pParams->stallReasons[i], CUPTI_STALL_REASON_STRING_SIZE, "smsp__pcsamp_warps_issue_stalled_reason_%zu_not_issued", i);
		} else {
			snprintf(pParams->stallReasons[i], CUPTI_STALL_REASON_STRING_SIZE, "smsp__pcsamp_warps_issue_stalled_reason_%zu", i);
		}
	}
	return CUPTI_SUCCESS;
}

CUptiResult cuptiGetCubinCrc(CUpti_GetCubinCrcParams *pParams) {
	if (!pcsampling_stub_mode) return CUPTI_ERROR_NOT_SUPPORTED;
	if (pParams == NULL) return CUPTI_ERROR_INVALID_PARAMETER;
	pParams->cubinCrc = 0x1234;
	return CUPTI_SUCCESS;
}

CUptiResult cuptiGetGraphNodeId(CUgraphNode node, uint64_t *id) {
	if (node == NULL || id == NULL) return CUPTI_ERROR_INVALID_PARAMETER;
	*id = (uint64_t)(uintptr_t)node;
	return CUPTI_SUCCESS;
}

/* Announce two same-named functions and clone their explicit kernel nodes.
			Node ids 1 and 2 are the identities emitted by offer_graph_replays. */
void cudaprof_test_graph_modules(int mutate) {
	for (uintptr_t i = 1; i <= 2; i++) {
		CUmodule module = (CUmodule)(100 + i);
		CUfunction fn = (CUfunction)(200 + i);
		CUgraphNode node = (CUgraphNode)(300 + i);
		CUpti_ModuleResourceData image = {(uint32_t)(20 + i), 0, NULL};
		CUpti_ResourceData resource = {0}; resource.resourceDescriptor = &image;
		subscriber_cb(subscriber_data, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_MODULE_LOADED, &resource);
		cuModuleLoad_params load = {&module, NULL};
		CUresult success = CUDA_SUCCESS;
		CUpti_CallbackData call = {0}; call.callbackSite = CUPTI_API_EXIT; call.functionReturnValue = &success;
		call.functionParams = &load;
		subscriber_cb(subscriber_data, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuModuleLoad, &call);
		cuModuleGetFunction_params function = {&fn, module, "same"}; call.functionParams = &function;
		subscriber_cb(subscriber_data, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuModuleGetFunction, &call);
		CUDA_KERNEL_NODE_PARAMS_v1 params = {.func = fn};
		cuGraphAddKernelNode_params add = {&node, NULL, NULL, 0, &params}; call.functionParams = &add;
		subscriber_cb(subscriber_data, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphAddKernelNode, &call);
		CUpti_GraphData clone = {0}; clone.node = (CUgraphNode)i; clone.originalNode = node;
		resource.resourceDescriptor = &clone;
		subscriber_cb(subscriber_data, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED, &resource);
	}
	if (mutate == 2001) {
		/* Clear the old bindings and reuse the second replay ID for module 21. */
		CUpti_CallbackData call = {0};
		subscriber_cb(subscriber_data, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphKernelNodeSetParams, &call);
		CUgraphNode node = (CUgraphNode)(uintptr_t)2;
		CUDA_KERNEL_NODE_PARAMS_v1 params = {.func = (CUfunction)(uintptr_t)201};
		cuGraphAddKernelNode_params add = {&node, NULL, NULL, 0, &params};
		CUresult success = CUDA_SUCCESS;
		call.callbackSite = CUPTI_API_EXIT;
		call.functionParams = &add;
		call.functionReturnValue = &success;
		subscriber_cb(subscriber_data, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphAddKernelNode, &call);
	} else if (mutate == 2000) {
		CUDA_KERNEL_NODE_PARAMS_v1 params = {.func = (CUfunction)(uintptr_t)901};
		cuGraphKernelNodeSetParams_params set = {(CUgraphNode)(uintptr_t)301, &params};
		CUresult success = CUDA_SUCCESS;
		CUpti_CallbackData call = {0};
		call.callbackSite = CUPTI_API_EXIT;
		call.functionParams = &set;
		call.functionReturnValue = &success;
		subscriber_cb(subscriber_data, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphKernelNodeSetParams, &call);
	} else if (mutate) {
		CUpti_CallbackData call = {0}; call.callbackSite = CUPTI_API_ENTER;
		subscriber_cb(subscriber_data, mutate >= 1000 ? CUPTI_CB_DOMAIN_RUNTIME_API : CUPTI_CB_DOMAIN_DRIVER_API, (CUpti_CallbackId)(mutate % 1000), &call);
	}
}


static void graph_call(unsigned cbid, const char *name, const void *params, unsigned correlation) {
 if (!subscriber_live || !subscriber_cb || !cudaprof_test_callback_enabled(CUPTI_CB_DOMAIN_DRIVER_API,cbid)) return;
 CUresult success=CUDA_SUCCESS;
 CUpti_CallbackData call={0}; call.callbackSite=CUPTI_API_EXIT; call.functionName=name; call.functionParams=params; call.functionReturnValue=&success; call.correlationId=correlation; call.contextUid=3;
 subscriber_cb(subscriber_data,CUPTI_CB_DOMAIN_DRIVER_API,cbid,&call);
}

void cudaprof_test_graph_lifecycle(void) {
 CUgraph graph=(CUgraph)(uintptr_t)0x101;
 CUgraphExec exec=(CUgraphExec)(uintptr_t)0x202;
 cuGraphCreate_params create={&graph,0}; graph_call(501,"cuGraphCreate",&create,1);
 cuGraphInstantiateWithFlags_params instantiate={&exec,graph,0}; graph_call(643,"cuGraphInstantiateWithFlags",&instantiate,2);
 cuGraphLaunch_params launch={exec,0}; graph_call(514,"cuGraphLaunch",&launch,3);
 cuGraphExecDestroy_params destroy={exec}; graph_call(516,"cuGraphExecDestroy",&destroy,4);
 graph_call(643,"cuGraphInstantiateWithFlags",&instantiate,5);
 graph_call(514,"cuGraphLaunch",&launch,6);
 graph_call(516,"cuGraphExecDestroy",&destroy,7);
 cuGraphDestroy_params destroy_graph={graph}; graph_call(517,"cuGraphDestroy",&destroy_graph,8);
}


void cudaprof_test_graph_updates(void) {
 CUgraph graph=(CUgraph)(uintptr_t)0x101;
 CUgraphExec exec=(CUgraphExec)(uintptr_t)0x202;
 cuGraphCreate_params create={&graph,0}; graph_call(501,"cuGraphCreate",&create,1);
 cuGraphInstantiateWithFlags_params instantiate={&exec,graph,0}; graph_call(643,"cuGraphInstantiateWithFlags",&instantiate,2);
 CUgraphNode node=(CUgraphNode)(uintptr_t)0x303;
 cuGraphAddKernelNode_params add={&node,graph,NULL,0,NULL}; graph_call(502,"cuGraphAddKernelNode",&add,3);
 CUgraphExecUpdateResult result=0;
 cuGraphExecUpdate_params update={exec,graph,NULL,&result}; graph_call(561,"cuGraphExecUpdate",&update,4);
 cuGraphLaunch_params launch={exec,0}; graph_call(514,"cuGraphLaunch",&launch,5);
 cuGraphExecKernelNodeSetParams_params kernel={exec,node,NULL}; graph_call(538,"cuGraphExecKernelNodeSetParams",&kernel,6);
 graph_call(514,"cuGraphLaunch",&launch,7);
 graph_call(586,"cuGraphExecChildGraphNodeSetParams",&kernel,8);
 graph_call(514,"cuGraphLaunch",&launch,9);
}


void cudaprof_test_graph_runtime_replay(void) {
 CUgraph graph=(CUgraph)(uintptr_t)0x101;
 CUgraphExec exec=(CUgraphExec)(uintptr_t)0x202;
 cuGraphCreate_params create={&graph,0}; graph_call(501,"cuGraphCreate",&create,1);
 cuGraphInstantiateWithFlags_params instantiate={&exec,graph,0}; graph_call(643,"cuGraphInstantiateWithFlags",&instantiate,2);
 cuGraphLaunch_params launch={exec,0}; graph_call(514,"cuGraphLaunch",&launch,3);
 if (!subscriber_live || !subscriber_cb || !cudaprof_test_callback_enabled(CUPTI_CB_DOMAIN_RUNTIME_API,311)) return;
 cudaGraphLaunch_v10000_params runtime_launch={exec,0};
 int success=0;
 CUpti_CallbackData call={0};call.callbackSite=CUPTI_API_EXIT;call.functionName="cudaGraphLaunch";call.functionParams=&runtime_launch;call.functionReturnValue=&success;call.correlationId=3;call.contextUid=3;
 subscriber_cb(subscriber_data,CUPTI_CB_DOMAIN_RUNTIME_API,CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_v10000,&call);
}

static void dependency_call(unsigned cbid, const char *name, const void *params, unsigned correlation) {
 if (!subscriber_live || !subscriber_cb || !cudaprof_test_callback_enabled(CUPTI_CB_DOMAIN_DRIVER_API,cbid)) return;
 CUresult success=CUDA_SUCCESS;
 CUpti_CallbackData call={0}; call.functionName=name;call.functionParams=params;call.correlationId=correlation;call.contextUid=3;
 call.callbackSite=CUPTI_API_ENTER;subscriber_cb(subscriber_data,CUPTI_CB_DOMAIN_DRIVER_API,cbid,&call);
 call.callbackSite=CUPTI_API_EXIT;call.functionReturnValue=&success;subscriber_cb(subscriber_data,CUPTI_CB_DOMAIN_DRIVER_API,cbid,&call);
}

void cudaprof_test_dependencies(void) {
 CUstream a=(CUstream)(uintptr_t)0x101,b=(CUstream)(uintptr_t)0x102;
 CUevent event=(CUevent)(uintptr_t)0x201;
 cuStreamCreate_params create={&a,1};dependency_call(124,"cuStreamCreate",&create,1);
 create.phStream=&b;dependency_call(124,"cuStreamCreate",&create,2);
 cuEventCreate_params ce={&event,0};dependency_call(118,"cuEventCreate",&ce,3);
 cuLaunchKernel_params launch={0};launch.hStream=a;dependency_call(307,"cuLaunchKernel",&launch,4);
 cuEventRecord_params record={event,a};dependency_call(119,"cuEventRecord",&record,5);
 cuStreamWaitEvent_params wait={b,event,0};dependency_call(295,"cuStreamWaitEvent",&wait,6);
 launch.hStream=b;dependency_call(307,"cuLaunchKernel",&launch,7);
 cuStreamSynchronize_params sync={b};dependency_call(126,"cuStreamSynchronize",&sync,8);
}

/* Optional memory controls exercise the real producer without CUDA. */
CUptiResult cuptiActivityConfigureUnifiedMemoryCounter(CUpti_ActivityUnifiedMemoryCounterConfig *config, uint32_t count) {
 if (config == NULL || count != 1) return CUPTI_ERROR_INVALID_PARAMETER;
 const char *result = getenv("CUDAPROF_TEST_UM_RESULT");
 return result == NULL ? CUPTI_SUCCESS : (CUptiResult)strtol(result,NULL,10);
}
int cudaprof_test_memory(void) {
 if (request_cb == NULL || complete_cb == NULL) return -1;
 if (!kind_enabled(CUPTI_ACTIVITY_KIND_UNIFIED_MEMORY_COUNTER)) return 0;
 uint8_t *buffer=NULL;size_t size=0,max_records=0;
 request_cb(&buffer,&size,&max_records);
 if(buffer==NULL || size<2*sizeof(CUpti_ActivityUnifiedMemoryCounter3))return 0;
 CUpti_ActivityUnifiedMemoryCounter3 *records=(void *)buffer;
 memset(records,0,2*sizeof(*records));
 records[0].kind=CUPTI_ACTIVITY_KIND_UNIFIED_MEMORY_COUNTER;
 records[0].counterKind=CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_BYTES_TRANSFER_HTOD;
 records[0].start=100;records[0].end=150;records[0].value=4096;records[0].address=0x1000;records[0].srcId=0;records[0].dstId=2;records[0].streamId=999;records[0].processId=(uint32_t)getpid();
 records[1].kind=CUPTI_ACTIVITY_KIND_UNIFIED_MEMORY_COUNTER;
 records[1].counterKind=CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_CPU_PAGE_FAULT_COUNT;
 records[1].start=200;records[1].end=1;records[1].value=0xfeed;records[1].address=0x2000;records[1].streamId=999;records[1].processId=(uint32_t)getpid();
 complete_cb(NULL,999,buffer,size,2*sizeof(*records));
 return 2;
}
void cudaprof_test_memory_policy(void) {
 if(!subscriber_live||!subscriber_cb)return;
 int32_t value=-1;CUresult success=0;
 cuMemRangeGetAttribute_params query={&value,sizeof(value),4,0x1000,4096};
 CUpti_CallbackData call={0};call.callbackSite=CUPTI_API_EXIT;call.functionParams=&query;call.functionReturnValue=&success;call.correlationId=17;call.contextUid=3;
 subscriber_cb(subscriber_data,CUPTI_CB_DOMAIN_DRIVER_API,CUPTI_DRIVER_TRACE_CBID_cuMemRangeGetAttribute,&call);
 CUresult failure=1;call.functionReturnValue=&failure;
 subscriber_cb(subscriber_data,CUPTI_CB_DOMAIN_DRIVER_API,CUPTI_DRIVER_TRACE_CBID_cuMemRangeGetAttribute,&call);
 cuMemPrefetchAsync_v2_params prefetch={0};prefetch.devPtr=0x1000;prefetch.count=4096;prefetch.location.type=1;prefetch.location.id=2;
 call.functionParams=&prefetch;call.functionReturnValue=&success;
 subscriber_cb(subscriber_data,CUPTI_CB_DOMAIN_DRIVER_API,CUPTI_DRIVER_TRACE_CBID_cuMemPrefetchAsync_v2,&call);
}

static void mem_timeline_fire(CUpti_CallbackDomain domain, CUpti_CallbackId cbid, CUpti_ApiCallbackSite site, const void *params, uint32_t corr, CUresult res) {
	if (!subscriber_live || !subscriber_cb) return;
	CUpti_CallbackData call = {0};
	call.callbackSite = site;
	call.functionParams = params;
	call.functionReturnValue = &res;
	call.correlationId = corr;
	call.contextUid = 1;
	subscriber_cb(subscriber_data, domain, cbid, &call);
}

void cudaprof_test_memory_timeline(void) {
	if (!subscriber_live || !subscriber_cb) return;
	uint32_t corr = 100;
	CUstream s1 = (CUstream)(uintptr_t)0x7f0000001111ULL;
	CUstream s2 = (CUstream)(uintptr_t)0x7f0000002222ULL;
	CUmemoryPool dpool = (CUmemoryPool)(uintptr_t)0x3333;
	cudaMemPool_t rpool = (cudaMemPool_t)(uintptr_t)0x4444;

	/* 1. Sync driver & runtime allocations. */
	CUdeviceptr dptr = 0x100000;
	cuMemAlloc_v2_params drv_alloc = {&dptr, 16u << 20};
	mem_timeline_fire(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuMemAlloc_v2, CUPTI_API_EXIT, &drv_alloc, ++corr, 0);
	cuMemFree_v2_params drv_free = {dptr};
	mem_timeline_fire(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuMemFree_v2, CUPTI_API_EXIT, &drv_free, ++corr, 0);

	void *rptr = (void *)(uintptr_t)0x200000;
	cudaMalloc_v3020_params rt_alloc = {&rptr, 8u << 20};
	mem_timeline_fire(CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaMalloc_v3020, CUPTI_API_EXIT, &rt_alloc, ++corr, 0);
	cudaFree_v3020_params rt_free = {rptr};
	mem_timeline_fire(CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaFree_v3020, CUPTI_API_EXIT, &rt_free, ++corr, 0);

	/* 2. Virtual Memory Management (VMM). */
	CUdeviceptr vmm_va = 0x300000;
	CUmemGenericAllocationHandle vmm_handle = 0x9001;
	cuMemAddressReserve_params vmm_res = {&vmm_va, 64u << 20, 2u << 20, 0, 0};
	mem_timeline_fire(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuMemAddressReserve, CUPTI_API_EXIT, &vmm_res, ++corr, 0);
	cuMemCreate_params vmm_create = {&vmm_handle, 32u << 20, NULL, 0};
	mem_timeline_fire(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuMemCreate, CUPTI_API_EXIT, &vmm_create, ++corr, 0);
	cuMemMap_params vmm_map = {vmm_va, 32u << 20, 0, vmm_handle, 0};
	mem_timeline_fire(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuMemMap, CUPTI_API_EXIT, &vmm_map, ++corr, 0);
	cuMemUnmap_params vmm_unmap = {vmm_va, 32u << 20};
	mem_timeline_fire(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuMemUnmap, CUPTI_API_EXIT, &vmm_unmap, ++corr, 0);
	cuMemRelease_params vmm_rel = {vmm_handle};
	mem_timeline_fire(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuMemRelease, CUPTI_API_EXIT, &vmm_rel, ++corr, 0);
	cuMemAddressFree_params vmm_afree = {vmm_va, 64u << 20};
	mem_timeline_fire(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuMemAddressFree, CUPTI_API_EXIT, &vmm_afree, ++corr, 0);

	/* 3. Driver async & pool allocations, including one during CUDA Graph capture. */
	cuMemPoolCreate_params dpool_create = {&dpool, NULL};
	mem_timeline_fire(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuMemPoolCreate, CUPTI_API_EXIT, &dpool_create, ++corr, 0);
	CUdeviceptr aptr = 0x400000;
	cuMemAllocAsync_params d_aalloc = {&aptr, 4u << 20, s1};
	mem_timeline_fire(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuMemAllocAsync, CUPTI_API_EXIT, &d_aalloc, ++corr, 0);

	cuStreamBeginCapture_v2_params cap_begin = {s1, 0};
	mem_timeline_fire(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture_v2, CUPTI_API_ENTER, &cap_begin, ++corr, 0);
	mem_timeline_fire(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture_v2, CUPTI_API_EXIT, &cap_begin, corr, 0);
	CUdeviceptr gptr = 0x500000;
	cuMemAllocFromPoolAsync_params d_palloc = {&gptr, 12u << 20, dpool, s1};
	mem_timeline_fire(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuMemAllocFromPoolAsync, CUPTI_API_EXIT, &d_palloc, ++corr, 0);
	CUgraph graph_out = (CUgraph)(uintptr_t)0x7777;
	cuStreamEndCapture_params cap_end = {s1, &graph_out};
	mem_timeline_fire(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuStreamEndCapture, CUPTI_API_EXIT, &cap_end, ++corr, 0);

	cuMemFreeAsync_params d_afree = {aptr, s1};
	mem_timeline_fire(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuMemFreeAsync, CUPTI_API_EXIT, &d_afree, ++corr, 0);
	cuMemPoolTrimTo_params d_trim = {dpool, 2u << 20};
	mem_timeline_fire(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuMemPoolTrimTo, CUPTI_API_EXIT, &d_trim, ++corr, 0);
	cuMemPoolDestroy_params d_pdest = {dpool};
	mem_timeline_fire(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuMemPoolDestroy, CUPTI_API_EXIT, &d_pdest, ++corr, 0);

	/* 4. Runtime async & pool allocations. */
	cudaMemPoolCreate_v11020_params rpool_create = {&rpool, NULL};
	mem_timeline_fire(CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaMemPoolCreate_v11020, CUPTI_API_EXIT, &rpool_create, ++corr, 0);
	void *raptr = (void *)(uintptr_t)0x600000;
	cudaMallocAsync_v11020_params r_aalloc = {&raptr, 6u << 20, s2};
	mem_timeline_fire(CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaMallocAsync_v11020, CUPTI_API_EXIT, &r_aalloc, ++corr, 0);
	void *rpptr = (void *)(uintptr_t)0x700000;
	cudaMallocFromPoolAsync_v11020_params r_palloc = {&rpptr, 10u << 20, rpool, s2};
	mem_timeline_fire(CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaMallocFromPoolAsync_v11020, CUPTI_API_EXIT, &r_palloc, ++corr, 0);
	cudaFreeAsync_v11020_params r_afree = {raptr, s2};
	mem_timeline_fire(CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaFreeAsync_v11020, CUPTI_API_EXIT, &r_afree, ++corr, 0);
	cudaMemPoolTrimTo_v11020_params r_trim = {rpool, 1u << 20};
	mem_timeline_fire(CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaMemPoolTrimTo_v11020, CUPTI_API_EXIT, &r_trim, ++corr, 0);
	cudaMemPoolDestroy_v11020_params r_pdest = {rpool};
	mem_timeline_fire(CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaMemPoolDestroy_v11020, CUPTI_API_EXIT, &r_pdest, ++corr, 0);
}

void cudaprof_test_graph_child(void) {
 CUgraph child=(CUgraph)(uintptr_t)0x101,parent=(CUgraph)(uintptr_t)0x102,clone=(CUgraph)(uintptr_t)0x103;
 CUgraphNode node=(CUgraphNode)(uintptr_t)0x301;CUgraphExec exec=(CUgraphExec)(uintptr_t)0x201;
 cuGraphCreate_params create={&child,0};graph_call(501,"cuGraphCreate",&create,1);create.phGraph=&parent;graph_call(501,"cuGraphCreate",&create,2);
 cuGraphAddChildGraphNode_params add={&node,parent,NULL,0,child};graph_call(525,"cuGraphAddChildGraphNode",&add,3);
 cuGraphInstantiateWithFlags_params instantiate={&exec,parent,0};graph_call(643,"cuGraphInstantiateWithFlags",&instantiate,4);
 cuGraphDestroy_params destroy={child};graph_call(517,"cuGraphDestroy",&destroy,5);create.phGraph=&child;graph_call(501,"cuGraphCreate",&create,6);
 cuGraphClone_params copied={&clone,parent};graph_call(523,"cuGraphClone",&copied,7);
 cuGraphLaunch_params launch={exec,0};graph_call(514,"cuGraphLaunch",&launch,8);
}

int cudaprof_test_graph_replay_attribution(unsigned mode) {
	if (request_cb == NULL || complete_cb == NULL) return -1;
	if (mode == 5) {
		if (subscriber_live && subscriber_cb && cudaprof_test_callback_enabled(CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_CU_INIT_FINISHED)) {
			CUpti_ResourceData res = {0};
			subscriber_cb(subscriber_data, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_CU_INIT_FINISHED, &res);
		}
		uint8_t *buffer = NULL;
		size_t size = 0, max_records = 0;
		request_cb(&buffer, &size, &max_records);
		if (buffer == NULL || size == 0) return 0;
		size_t offset = 0;
		int placed = 0;
		if (kind_enabled(CUPTI_ACTIVITY_KIND_GRAPH_TRACE)) {
			size_t n = record_size(CUPTI_ACTIVITY_KIND_GRAPH_TRACE);
			if (offset + 2 * n <= size) {
				CUpti_ActivityGraphTrace *g0 = (CUpti_ActivityGraphTrace *)(buffer + offset);
				memset(g0, 0, n);
				g0->kind = CUPTI_ACTIVITY_KIND_GRAPH_TRACE;
				g0->correlationId = 1;
				g0->start = 0;
				g0->end = 0;
				g0->graphId = 5;
				g0->contextId = 1;
				g0->streamId = 7;
				offset += n;
				placed++;
				CUpti_ActivityGraphTrace *g1 = (CUpti_ActivityGraphTrace *)(buffer + offset);
				memset(g1, 0, n);
				g1->kind = CUPTI_ACTIVITY_KIND_GRAPH_TRACE;
				g1->correlationId = 2;
				g1->start = 30000;
				g1->end = 30090;
				g1->graphId = 5;
				g1->contextId = 1;
				g1->streamId = 7;
				offset += n;
				placed++;
			}
		} else if (kind_enabled(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL)) {
			size_t n = record_size(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
			uint64_t starts[3] = {0, ~(uint64_t)0, 25000};
			uint64_t ends[3] = {0, ~(uint64_t)0, 25080};
			for (unsigned i = 0; i < 3; i++) {
				if (offset + n > size) break;
				TEST_KERNEL_TYPE *k = (TEST_KERNEL_TYPE *)(buffer + offset);
				memset(k, 0, n);
				k->kind = CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL;
				k->name = "cudaprof_graph_node";
				k->start = starts[i];
				k->end = ends[i];
				k->contextId = 1;
				k->streamId = 7;
				k->correlationId = i + 1;
				k->gridX = k->gridY = k->gridZ = 1;
				k->blockX = 32;
				k->blockY = k->blockZ = 1;
				k->graphId = 5;
				k->graphNodeId = (uint64_t)i + 1;
				offset += n;
				placed++;
			}
		}
		complete_cb(NULL, 7, buffer, size, offset);
		return placed;
	}

	CUresult success = CUDA_SUCCESS;
	int rt_success = 0;
	for (uintptr_t i = 1; i <= 3; i++) {
		CUmodule module = (CUmodule)(100 + i);
		CUfunction fn = (CUfunction)(200 + i);
		CUpti_ModuleResourceData image = {(uint32_t)(20 + i), 0, NULL};
		CUpti_ResourceData resource = {0};
		resource.resourceDescriptor = &image;
		subscriber_cb(subscriber_data, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_MODULE_LOADED, &resource);
		cuModuleLoad_params load = {&module, NULL};
		CUpti_CallbackData call = {0};
		call.callbackSite = CUPTI_API_EXIT;
		call.functionReturnValue = &success;
		call.functionParams = &load;
		subscriber_cb(subscriber_data, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuModuleLoad, &call);
		cuModuleGetFunction_params function = {&fn, module, "same"};
		call.functionParams = &function;
		subscriber_cb(subscriber_data, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuModuleGetFunction, &call);
	}

	if (mode == 4) {
		for (uintptr_t i = 1; i <= 2; i++) {
			CUfunction fn = (CUfunction)(200 + i);
			CUgraphNode tmpl = (CUgraphNode)(300 + i);
			cuLaunchKernel_params launch = {0};
			launch.f = fn;
			CUpti_CallbackData call = {0};
			call.callbackSite = CUPTI_API_ENTER;
			call.functionParams = &launch;
			call.correlationId = (uint32_t)(50 + i);
			subscriber_cb(subscriber_data, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, &call);
			CUpti_GraphData created = {0};
			created.node = tmpl;
			CUpti_ResourceData resource = {0};
			resource.resourceDescriptor = &created;
			subscriber_cb(subscriber_data, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_GRAPHNODE_CREATED, &resource);
			call.callbackSite = CUPTI_API_EXIT;
			call.functionReturnValue = &success;
			subscriber_cb(subscriber_data, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, &call);
			CUpti_GraphData clone = {0};
			clone.node = (CUgraphNode)i;
			clone.originalNode = tmpl;
			resource.resourceDescriptor = &clone;
			subscriber_cb(subscriber_data, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED, &resource);
		}
		return cudaprof_test_offer_graph_replays(2, 1);
	}

	for (uintptr_t i = 1; i <= 2; i++) {
		CUfunction fn = (CUfunction)(200 + i);
		CUgraphNode node = (CUgraphNode)(300 + i);
		CUDA_KERNEL_NODE_PARAMS_v1 params = {.func = fn};
		cuGraphAddKernelNode_params add = {&node, NULL, NULL, 0, &params};
		CUpti_CallbackData call = {0};
		call.callbackSite = CUPTI_API_EXIT;
		call.functionReturnValue = &success;
		call.functionParams = &add;
		subscriber_cb(subscriber_data, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphAddKernelNode, &call);
		CUpti_GraphData clone = {0};
		clone.node = (CUgraphNode)i;
		clone.originalNode = node;
		CUpti_ResourceData resource = {0};
		resource.resourceDescriptor = &clone;
		subscriber_cb(subscriber_data, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED, &resource);
	}

	CUfunction fn3 = (CUfunction)(uintptr_t)203;
	CUDA_KERNEL_NODE_PARAMS_v1 new_drv_params = {.func = fn3};
	struct cudaKernelNodeParams new_rt_params = {.func = fn3};
	CUgraphExec exec = (CUgraphExec)(uintptr_t)0x401;
	CUgraph graph = (CUgraph)(uintptr_t)0x402;
	if (mode == 0) {
		cuGraphExecKernelNodeSetParams_params setp = {exec, (CUgraphNode)(uintptr_t)1, &new_drv_params};
		CUpti_CallbackData call = {0};
		call.callbackSite = CUPTI_API_EXIT;
		call.functionReturnValue = &success;
		call.functionParams = &setp;
		subscriber_cb(subscriber_data, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphExecKernelNodeSetParams, &call);
	} else if (mode == 1) {
		cudaGraphExecKernelNodeSetParams_v10010_params setp = {exec, (CUgraphNode)(uintptr_t)1, &new_rt_params};
		CUpti_CallbackData call = {0};
		call.callbackSite = CUPTI_API_EXIT;
		call.functionReturnValue = &rt_success;
		call.functionParams = &setp;
		subscriber_cb(subscriber_data, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecKernelNodeSetParams_v10010, &call);
	} else if (mode == 2) {
		cuGraphKernelNodeSetParams_params setp = {(CUgraphNode)(uintptr_t)301, &new_drv_params};
		CUpti_CallbackData call = {0};
		call.callbackSite = CUPTI_API_EXIT;
		call.functionReturnValue = &success;
		call.functionParams = &setp;
		subscriber_cb(subscriber_data, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphKernelNodeSetParams, &call);
		CUgraphExecUpdateResult upd_res = 0;
		cuGraphExecUpdate_params upd = {exec, graph, NULL, &upd_res};
		call.functionParams = &upd;
		subscriber_cb(subscriber_data, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphExecUpdate, &call);
	} else if (mode == 3) {
		cudaGraphKernelNodeSetParams_v10000_params setp = {(CUgraphNode)(uintptr_t)301, &new_rt_params};
		CUpti_CallbackData call = {0};
		call.callbackSite = CUPTI_API_EXIT;
		call.functionReturnValue = &rt_success;
		call.functionParams = &setp;
		subscriber_cb(subscriber_data, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphKernelNodeSetParams_v10000, &call);
		CUgraphExecUpdateResult upd_res = 0;
		cudaGraphExecUpdate_v10020_params upd = {exec, graph, &upd_res};
		call.functionParams = &upd;
		subscriber_cb(subscriber_data, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecUpdate_v10020, &call);
	}
	return cudaprof_test_offer_graph_replays(2, 1);
}

/* The resolver fakes. A small table: a control binds a handful of handles. */
#define TEST_CODE_MAX 64
static struct { int kind; const void *handle; const void *answer; } test_code[TEST_CODE_MAX];
static int test_code_count;
static pthread_mutex_t test_code_mu = PTHREAD_MUTEX_INITIALIZER;
static _Atomic unsigned resolver_calls;

void cudaprof_test_map_code(int kind, const void *handle, const void *answer) {
	pthread_mutex_lock(&test_code_mu);
	if (test_code_count < TEST_CODE_MAX) {
		test_code[test_code_count].kind = kind;
		test_code[test_code_count].handle = handle;
		test_code[test_code_count].answer = answer;
		test_code_count++;
	}
	pthread_mutex_unlock(&test_code_mu);
}

unsigned cudaprof_test_resolver_calls(void) { return atomic_load(&resolver_calls); }

static const void *test_code_answer(int kind, const void *handle) {
	const void *answer = NULL;
	atomic_fetch_add(&resolver_calls, 1);
	pthread_mutex_lock(&test_code_mu);
	for (int i = 0; i < test_code_count; i++) {
		if (test_code[i].kind == kind && test_code[i].handle == handle) { answer = test_code[i].answer; break; }
	}
	pthread_mutex_unlock(&test_code_mu);
	return answer;
}

/* 400 and 98 are CUDA_ERROR_INVALID_HANDLE and cudaErrorInvalidDeviceFunction. */
CUresult cuFuncGetModule(CUmodule *hmod, CUfunction hfunc) {
	const void *a = test_code_answer(CUDAPROF_TEST_CODE_FUNCTION, hfunc);
	if (hmod == NULL || a == NULL) return 400;
	*hmod = (CUmodule)(uintptr_t)a;
	return CUDA_SUCCESS;
}

CUresult cuKernelGetLibrary(CUlibrary *pLib, CUkernel kernel) {
	const void *a = test_code_answer(CUDAPROF_TEST_CODE_KERNEL, kernel);
	if (pLib == NULL || a == NULL) return 400;
	*pLib = (CUlibrary)(uintptr_t)a;
	return CUDA_SUCCESS;
}

CUresult cuLibraryGetModule(CUmodule *pMod, CUlibrary library) {
	const void *a = test_code_answer(CUDAPROF_TEST_CODE_LIBRARY, library);
	if (pMod == NULL || a == NULL) return 400;
	*pMod = (CUmodule)(uintptr_t)a;
	return CUDA_SUCCESS;
}

int cudaGetFuncBySymbol(CUfunction *functionPtr, const void *symbolPtr) {
	const void *a = test_code_answer(CUDAPROF_TEST_CODE_STUB, symbolPtr);
	if (functionPtr == NULL || a == NULL) return 98;
	*functionPtr = (CUfunction)(uintptr_t)a;
	return 0;
}

/* The parameter-layout fakes. */
#define TEST_PARAM_HANDLES 16
#define TEST_PARAMS_MAX 160
static struct { const void *handle; unsigned count; size_t offsets[TEST_PARAMS_MAX], sizes[TEST_PARAMS_MAX]; } test_params[TEST_PARAM_HANDLES];
static int test_param_count;
static _Atomic unsigned param_info_calls;

void cudaprof_test_map_params(const void *handle, unsigned count, const size_t *offsets, const size_t *sizes) {
	pthread_mutex_lock(&test_code_mu);
	if (test_param_count < TEST_PARAM_HANDLES && count <= TEST_PARAMS_MAX) {
		test_params[test_param_count].handle = handle;
		test_params[test_param_count].count = count;
		for (unsigned i = 0; i < count; i++) {
			test_params[test_param_count].offsets[i] = offsets[i];
			test_params[test_param_count].sizes[i] = sizes[i];
		}
		test_param_count++;
	}
	pthread_mutex_unlock(&test_code_mu);
}

unsigned cudaprof_test_param_info_calls(void) { return atomic_load(&param_info_calls); }

/* test_param_info answers for a CUkernel only through cuKernelGetParamInfo
   and for anything else only through cuFuncGetParamInfo, so a layout the
   agent learns says which kind of handle it asked about. */
static CUresult test_param_info(const void *handle, int kernel, size_t index, size_t *offset, size_t *size) {
	CUresult r = 400;
	atomic_fetch_add(&param_info_calls, 1);
	pthread_mutex_lock(&test_code_mu);
	int is_kernel = 0;
	for (int i = 0; i < test_code_count; i++) {
		if (test_code[i].kind == CUDAPROF_TEST_CODE_KERNEL && test_code[i].handle == handle) { is_kernel = 1; break; }
	}
	for (int i = 0; is_kernel == kernel && i < test_param_count; i++) {
		if (test_params[i].handle != handle) continue;
		if (index >= test_params[i].count) { r = CUDA_ERROR_INVALID_VALUE; break; }
		if (offset != NULL) *offset = test_params[i].offsets[index];
		if (size != NULL) *size = test_params[i].sizes[index];
		r = CUDA_SUCCESS;
		break;
	}
	pthread_mutex_unlock(&test_code_mu);
	return r;
}

CUresult cuFuncGetParamInfo(CUfunction func, size_t paramIndex, size_t *paramOffset, size_t *paramSize) {
	return test_param_info(func, 0, paramIndex, paramOffset, paramSize);
}

CUresult cuKernelGetParamInfo(CUkernel kernel, size_t paramIndex, size_t *paramOffset, size_t *paramSize) {
	return test_param_info(kernel, 1, paramIndex, paramOffset, paramSize);
}

#define TEST_CAPTURE_STREAMS 8
static struct { CUstream stream; CUstreamCaptureStatus status; int result, queried; } test_captures[TEST_CAPTURE_STREAMS];
static int test_capture_count;
static _Atomic unsigned capture_queries;

static _Atomic unsigned capture_violations;

unsigned cudaprof_test_capture_violations(void) { return atomic_load(&capture_violations); }

/* stub_capture_violated counts a call made while a stream captures, and
   with invalidate marks every active capture invalidated. */
static void stub_capture_violated(int invalidate) {
	int active = 0;
	pthread_mutex_lock(&test_code_mu);
	for (int i = 0; i < test_capture_count; i++) {
		if (test_captures[i].status != CU_STREAM_CAPTURE_STATUS_ACTIVE) continue;
		active = 1;
		if (invalidate) test_captures[i].status = CU_STREAM_CAPTURE_STATUS_INVALIDATED;
	}
	pthread_mutex_unlock(&test_code_mu);
	if (active) atomic_fetch_add(&capture_violations, 1);
}

void cudaprof_test_set_capturing(CUstream stream, CUstreamCaptureStatus status, int result) {
	pthread_mutex_lock(&test_code_mu);
	for (int i = 0; i < test_capture_count; i++) {
		if (test_captures[i].stream != stream) continue;
		test_captures[i].status = status;
		test_captures[i].result = result;
		pthread_mutex_unlock(&test_code_mu);
		return;
	}
	if (test_capture_count < TEST_CAPTURE_STREAMS) {
		test_captures[test_capture_count].stream = stream;
		test_captures[test_capture_count].status = status;
		test_captures[test_capture_count].result = result;
		test_capture_count++;
	}
	pthread_mutex_unlock(&test_code_mu);
}

unsigned cudaprof_test_capture_queries(void) { return atomic_load(&capture_queries); }

int cudaprof_test_capture_queried(CUstream stream) {
	int queried = 0;
	pthread_mutex_lock(&test_code_mu);
	for (int i = 0; i < test_capture_count; i++) {
		if (test_captures[i].stream == stream) queried = test_captures[i].queried;
	}
	pthread_mutex_unlock(&test_code_mu);
	return queried;
}

CUresult cuStreamIsCapturing(CUstream hStream, CUstreamCaptureStatus *captureStatus) {
	CUresult r = CUDA_SUCCESS;
	CUstreamCaptureStatus status = CU_STREAM_CAPTURE_STATUS_NONE;
	atomic_fetch_add(&capture_queries, 1);
	uint32_t correlation = 9000 + atomic_load(&capture_queries);
	(void)fire_one(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuStreamIsCapturing, CUPTI_API_ENTER, "cuStreamIsCapturing", correlation, NULL);
	pthread_mutex_lock(&test_code_mu);
	for (int i = 0; i < test_capture_count; i++) {
		if (test_captures[i].stream != hStream) continue;
		test_captures[i].queried = 1;
		status = test_captures[i].status;
		r = (CUresult)test_captures[i].result;
		break;
	}
	pthread_mutex_unlock(&test_code_mu);
	if (r == CUDA_SUCCESS && captureStatus != NULL) *captureStatus = status;
	int result = (int)r;
	(void)fire_one(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuStreamIsCapturing, CUPTI_API_EXIT, "cuStreamIsCapturing", correlation, &result);
	return r;
}

/* The graph kernel-node fakes. A control binds a template node to the
   parameters cuGraphKernelNodeGetParams returns for it, and to whether it
   is device-updatable; result, if not zero, is what the call fails with. */
#define TEST_GRAPH_NODES 16
static struct { const void *node; CUDA_KERNEL_NODE_PARAMS_v2 params; int device_updatable, result; } test_nodes[TEST_GRAPH_NODES];
static int test_node_count;
static _Atomic unsigned node_params_calls;

void cudaprof_test_map_node(const void *node, const CUDA_KERNEL_NODE_PARAMS_v2 *params, int device_updatable, int result) {
	pthread_mutex_lock(&test_code_mu);
	if (test_node_count < TEST_GRAPH_NODES) {
		test_nodes[test_node_count].node = node;
		test_nodes[test_node_count].params = *params;
		test_nodes[test_node_count].device_updatable = device_updatable;
		test_nodes[test_node_count].result = result;
		test_node_count++;
	}
	pthread_mutex_unlock(&test_code_mu);
}

unsigned cudaprof_test_node_params_calls(void) { return atomic_load(&node_params_calls); }

CUresult cuGraphKernelNodeGetParams_v2(CUgraphNode node, CUDA_KERNEL_NODE_PARAMS_v2 *params) {
	CUresult r = 400;
	atomic_fetch_add(&node_params_calls, 1);
	pthread_mutex_lock(&test_code_mu);
	for (int i = 0; i < test_node_count; i++) {
		if (test_nodes[i].node != node) continue;
		r = test_nodes[i].result;
		if (r == CUDA_SUCCESS && params != NULL) *params = test_nodes[i].params;
		break;
	}
	pthread_mutex_unlock(&test_code_mu);
	return r;
}

CUresult cuGraphKernelNodeGetAttribute(CUgraphNode node, CUkernelNodeAttrID attr, CUkernelNodeAttrValue *value) {
	if (attr != CU_LAUNCH_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE || value == NULL) return CUDA_ERROR_INVALID_VALUE;
	CUresult r = 400;
	pthread_mutex_lock(&test_code_mu);
	for (int i = 0; i < test_node_count; i++) {
		if (test_nodes[i].node != node) continue;
		memset(value, 0, sizeof(*value));
		value->deviceUpdatableKernelNode.deviceUpdatable = test_nodes[i].device_updatable;
		r = CUDA_SUCCESS;
		break;
	}
	pthread_mutex_unlock(&test_code_mu);
	return r;
}

/* The stub treats an executable graph's handle as its id, as it does a
   node's. */
CUptiResult cuptiGetGraphExecId(CUgraphExec exec, uint32_t *id) {
	if (exec == NULL || id == NULL) return CUPTI_ERROR_INVALID_PARAMETER;
	*id = (uint32_t)(uintptr_t)exec;
	return CUPTI_SUCCESS;
}

/* cudaprof_test_clone reports that instantiation cloned template node
   original as node of exec, the way CUPTI's GRAPHNODE_CLONED does. */
int cudaprof_test_clone(const void *exec, const void *node, const void *original, int type) {
	if (!subscriber_live || subscriber_cb == NULL) return 0;
	if (!cudaprof_test_callback_enabled(CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED)) return 0;
	CUpti_GraphData g;
	memset(&g, 0, sizeof g);
	g.graphExec = (CUgraphExec)(uintptr_t)exec;
	g.node = (CUgraphNode)(uintptr_t)node;
	g.originalNode = (CUgraphNode)(uintptr_t)original;
	g.nodeType = type;
	CUpti_ResourceData res;
	memset(&res, 0, sizeof res);
	res.resourceDescriptor = &g;
	subscriber_cb(subscriber_data, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED, &res);
	return 1;
}

/* cudaprof_test_fire_api_result is cudaprof_test_fire_api with a return
   value, for an exit callback that reads one. */
int cudaprof_test_fire_api_result(unsigned domain, unsigned cbid, unsigned site, const void *params, uint32_t correlation, int result) {
	if (!subscriber_live || subscriber_cb == NULL) return 0;
	if (!cudaprof_test_callback_enabled(domain, cbid)) return 0;
	CUpti_CallbackData data;
	memset(&data, 0, sizeof data);
	data.callbackSite = (CUpti_ApiCallbackSite)site;
	data.functionName = "cudaprof_control_api";
	data.functionParams = params;
	data.functionReturnValue = &result;
	data.correlationId = correlation;
	data.correlationData = call_data(domain, correlation, site);
	subscriber_cb(subscriber_data, (CUpti_CallbackDomain)domain, (CUpti_CallbackId)cbid, &data);
	return 1;
}

/* cudaprof_test_offer_graph_kernel delivers the kernel record of a graph
   replay's node: correlation is the replay's, as CUPTI gives every kernel
   of one cuGraphLaunch. */
int cudaprof_test_offer_graph_kernel(uint32_t correlation, uint32_t graph, uint64_t node) {
	if (request_cb == NULL || complete_cb == NULL) return -1;
	if (!kind_enabled(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL)) return 0;
	uint8_t *buffer = NULL;
	size_t size = 0, max_records = 0;
	request_cb(&buffer, &size, &max_records);
	size_t n = record_size(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
	if (buffer == NULL || size < n) return 0;
	TEST_KERNEL_TYPE *k = (TEST_KERNEL_TYPE *)buffer;
	memset(k, 0, n);
	k->kind = CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL;
	k->name = "cudaprof_graph_kernel";
	k->start = 50000 + (uint64_t)correlation * 1000 + node;
	k->end = k->start + 100;
	k->queued = k->start - 10;
	k->submitted = k->start - 5;
	k->contextId = 1;
	k->streamId = 7;
	k->correlationId = correlation;
	k->graphId = graph;
	k->graphNodeId = node;
	k->gridX = k->gridY = k->gridZ = 1;
	k->blockX = 32;
	k->blockY = k->blockZ = 1;
	complete_cb(NULL, 7, buffer, size, n);
	return 1;
}

/* The emulated range profiler; cupti_range_profiler.h says what it models.
   CUDAPROF_TEST_METRICS_REFUSE names a symbol whose samples Start refuses,
   and CUDAPROF_TEST_METRICS_FAIL an entry point (initialize, chip, enable, size)
   that fails, "setconfig", "decode", "disable" for one that fails and
   leaves the object as it was, "stop" for a Stop that fails and leaves the
   range started; a list of them, separated by commas, fails each, or "position" for an object that starts one pass ahead of
   where it is told. CUDAPROF_TEST_METRICS_INIT_MS makes initialization take
   that long. */
struct cudaprof_test_chip_params {
	size_t structSize;
	void *pPriv;
	size_t deviceIndex;
	const char *pChipName;
};

static struct {
	int enabled;
	int fresh;   /* no SetConfig since Enable */
	int started;
	void *ctx;
	uint32_t passes;
	uint32_t position;
	uint32_t launches; /* inside the open range */
	uint32_t symbol_hash;
	struct cudaprof_test_counter_image *image;
	struct cudaprof_test_counter_image *maybe; /* also reachable: a SetConfig failed */
	int poisoned; /* a Disable or Stop failed */
} range_stub;
static const char *range_firing; /* the symbol whose entry callback is running */
static _Atomic unsigned range_violations;

unsigned cudaprof_test_range_violations(void) { return atomic_load(&range_violations); }

/* The images poisoned objects may reach for the rest of the process. */
static struct cudaprof_test_counter_image *range_kept[8];
static unsigned range_kept_count;

static void range_violated(void) { atomic_fetch_add(&range_violations, 1); }

/* range_reaches reports whether an object may still reach image. */
static int range_reaches(const void *image) {
	if (image == NULL) return 0;
	if (range_stub.enabled && (image == range_stub.image || image == range_stub.maybe)) return 1;
	for (unsigned i = 0; i < range_kept_count; i++) {
		if (image == range_kept[i]) return 1;
	}
	return 0;
}

/* range_check reaches image. One the agent freed has lost its magic:
   cudaprof_test_counter_image_released clears it, and the allocator writes
   over the start of a freed block on its own. */
static void range_check(const struct cudaprof_test_counter_image *image) {
	if (image != NULL && image->magic != CUDAPROF_TEST_COUNTER_MAGIC) range_violated();
}

/* range_reach is the driver reaching the image of a started range. */
static void range_reach(void) {
	if (!range_stub.enabled || !range_stub.started) return;
	range_check(range_stub.image);
}

/* range_poison keeps what the object may reach, after a teardown failed. */
static void range_poison(void) {
	range_stub.poisoned = 1;
	struct cudaprof_test_counter_image *held[2] = {range_stub.image, range_stub.maybe};
	for (int i = 0; i < 2; i++) {
		if (held[i] != NULL && range_kept_count < sizeof range_kept / sizeof range_kept[0]) range_kept[range_kept_count++] = held[i];
	}
}

/* range_live reports whether a call may be made on the object, and counts
   one made on a poisoned object. */
static int range_live(void) {
	if (!range_stub.poisoned) return 1;
	range_violated();
	return 0;
}

void cudaprof_test_counter_image_released(void *image) {
	if (range_reaches(image)) range_violated();
	((struct cudaprof_test_counter_image *)image)->magic = 0;
}

void cudaprof_test_range_audit(void) {
	range_reach();
	if (range_stub.enabled) range_check(range_stub.maybe);
	for (unsigned i = 0; i < range_kept_count; i++) range_check(range_kept[i]);
}

static int range_fails(const char *what) {
	const char *fail = getenv("CUDAPROF_TEST_METRICS_FAIL");
	size_t n = strlen(what);
	for (const char *p = fail; p != NULL && *p != '\0';) {
		const char *comma = strchr(p, ',');
		size_t len = comma != NULL ? (size_t)(comma - p) : strlen(p);
		if (len == n && strncmp(p, what, n) == 0) return 1;
		p = comma != NULL ? comma + 1 : NULL;
	}
	return 0;
}

static uint32_t range_hash(const char *s) {
	uint32_t h = 2166136261u;
	for (; *s; s++) h = (h ^ (unsigned char)*s) * 16777619u;
	return h;
}

CUptiResult cuptiProfilerInitialize(CUpti_Profiler_Initialize_Params *pParams) {
	if (pParams == NULL || range_fails("initialize")) return CUPTI_ERROR_UNKNOWN;
	const char *ms = getenv("CUDAPROF_TEST_METRICS_INIT_MS");
	if (ms != NULL) {
		struct timespec wait = {0, atol(ms) * 1000000L};
		(void)nanosleep(&wait, NULL);
	}
	return CUPTI_SUCCESS;
}

int cuCtxGetDevice(int *device) {
	if (device == NULL) return 1;
	*device = 0;
	return 0;
}

/* cuptiDeviceGetChipName names the emulated chip, STUB, or the one
   CUDAPROF_TEST_METRICS_CHIP names. */
CUptiResult cuptiDeviceGetChipName(struct cudaprof_test_chip_params *pParams) {
	if (pParams == NULL || pParams->structSize != sizeof *pParams || range_fails("chip")) return CUPTI_ERROR_INVALID_PARAMETER;
	const char *chip = getenv("CUDAPROF_TEST_METRICS_CHIP");
	pParams->pChipName = chip != NULL ? chip : "STUB";
	return CUPTI_SUCCESS;
}

CUptiResult cuptiRangeProfilerEnable(CUpti_RangeProfiler_Enable_Params *pParams) {
	if (pParams == NULL || pParams->ctx == NULL) return CUPTI_ERROR_INVALID_PARAMETER;
	if (!range_live() || range_stub.enabled) return CUPTI_ERROR_INVALID_PARAMETER;
	if (range_fails("enable")) return CUPTI_ERROR_UNKNOWN;
	memset(&range_stub, 0, sizeof range_stub);
	range_stub.enabled = 1;
	range_stub.fresh = 1;
	range_stub.ctx = pParams->ctx;
	pParams->pRangeProfilerObject = (CUpti_RangeProfiler_Object *)&range_stub;
	return CUPTI_SUCCESS;
}

static int range_object(const void *object) {
	return range_stub.enabled && object == (const void *)&range_stub;
}

CUptiResult cuptiRangeProfilerDisable(CUpti_RangeProfiler_Disable_Params *pParams) {
	if (pParams == NULL || !range_object(pParams->pRangeProfilerObject) || !range_live()) return CUPTI_ERROR_INVALID_PARAMETER;
	/* Disabling ends a started range, which reaches its image. */
	range_reach();
	if (range_fails("disable")) {
		range_poison();
		return CUPTI_ERROR_UNKNOWN;
	}
	range_stub.started = 0;
	range_stub.enabled = 0;
	range_stub.image = range_stub.maybe = NULL;
	return CUPTI_SUCCESS;
}

CUptiResult cuptiRangeProfilerGetCounterDataSize(CUpti_RangeProfiler_GetCounterDataSize_Params *pParams) {
	if (pParams == NULL || !range_object(pParams->pRangeProfilerObject) || !range_live() || pParams->numMetrics == 0) return CUPTI_ERROR_INVALID_PARAMETER;
	if (range_fails("size")) return CUPTI_ERROR_UNKNOWN;
	pParams->counterDataSize = sizeof(struct cudaprof_test_counter_image) + pParams->numMetrics * sizeof(double);
	return CUPTI_SUCCESS;
}

CUptiResult cuptiRangeProfilerCounterDataImageInitialize(CUpti_RangeProfiler_CounterDataImage_Initialize_Params *pParams) {
	if (pParams == NULL || !range_object(pParams->pRangeProfilerObject) || !range_live() || pParams->pCounterData == NULL || pParams->counterDataSize < sizeof(struct cudaprof_test_counter_image)) return CUPTI_ERROR_INVALID_PARAMETER;
	struct cudaprof_test_counter_image *image = (struct cudaprof_test_counter_image *)(void *)pParams->pCounterData;
	/* A started range's image handed out again. */
	if (range_stub.started && image == range_stub.image) atomic_fetch_add(&range_violations, 1);
	memset(image, 0, pParams->counterDataSize);
	image->magic = CUDAPROF_TEST_COUNTER_MAGIC;
	image->metrics = (uint32_t)((pParams->counterDataSize - sizeof *image) / sizeof(double));
	return CUPTI_SUCCESS;
}

CUptiResult cuptiRangeProfilerSetConfig(CUpti_RangeProfiler_SetConfig_Params *pParams) {
	if (pParams == NULL || !range_object(pParams->pRangeProfilerObject) || !range_live()) return CUPTI_ERROR_INVALID_PARAMETER;
	if (range_stub.started) {
		range_violated();
		return CUPTI_ERROR_INVALID_PARAMETER;
	}
	if (pParams->configSize < 12 || memcmp(pParams->pConfig, "STUBCFG", 8) != 0) return CUPTI_ERROR_INVALID_PARAMETER;
	struct cudaprof_test_counter_image *image = (struct cudaprof_test_counter_image *)(void *)pParams->pCounterDataImage;
	if (image == NULL || image->magic != CUDAPROF_TEST_COUNTER_MAGIC) return CUPTI_ERROR_INVALID_PARAMETER;
	uint32_t passes;
	memcpy(&passes, pParams->pConfig + 8, sizeof passes);
	if (passes == 0 || pParams->passIndex >= passes) return CUPTI_ERROR_INVALID_PARAMETER;
	if (range_fails("setconfig")) {
		/* Which image the object now keeps is not said: either. */
		if (image != range_stub.image) range_stub.maybe = image;
		return CUPTI_ERROR_UNKNOWN;
	}
	range_stub.maybe = NULL;
	range_stub.passes = passes;
	range_stub.image = image;
	if (range_stub.fresh) {
		range_stub.position = (uint32_t)pParams->passIndex;
		if (range_fails("position")) range_stub.position = (range_stub.position + 1) % passes;
	}
	range_stub.fresh = 0;
	return CUPTI_SUCCESS;
}

CUptiResult cuptiRangeProfilerStart(CUpti_RangeProfiler_Start_Params *pParams) {
	if (pParams == NULL || !range_object(pParams->pRangeProfilerObject) || !range_live() || range_stub.image == NULL) return CUPTI_ERROR_INVALID_PARAMETER;
	if (range_stub.started) {
		range_violated();
		return CUPTI_ERROR_INVALID_PARAMETER;
	}
	if (stub_current_ctx != range_stub.ctx) return CUPTI_ERROR_INVALID_PARAMETER;
	stub_capture_violated(0);
	const char *refuse = getenv("CUDAPROF_TEST_METRICS_REFUSE");
	if (refuse != NULL && range_firing != NULL && strcmp(refuse, range_firing) == 0) return CUPTI_ERROR_UNKNOWN;
	/* The first Start of a process sets the profiler up, about 0.4 s on a
	   GB10. 30 ms here is enough to exceed 1% of the runs the tests make. */
	static int set_up;
	if (!set_up) {
		struct timespec ts = {0, 30000000L};
		nanosleep(&ts, NULL);
		set_up = 1;
	}
	range_stub.started = 1;
	range_stub.launches = 0;
	return CUPTI_SUCCESS;
}

CUptiResult cuptiRangeProfilerStop(CUpti_RangeProfiler_Stop_Params *pParams) {
	if (pParams == NULL || !range_object(pParams->pRangeProfilerObject) || !range_live() || !range_stub.started) return CUPTI_ERROR_INVALID_PARAMETER;
	range_reach();
	if (range_fails("stop")) {
		range_poison();
		return CUPTI_ERROR_UNKNOWN;
	}
	struct cudaprof_test_counter_image *image = range_stub.image;
	range_stub.started = 0;
	/* A pass out of order, or one no launch ran in, spoils the image. */
	if (image->next_pass != range_stub.position || range_stub.launches == 0) image->poisoned = 1;
	image->next_pass++;
	if (range_stub.launches > image->ranges) image->ranges = range_stub.launches;
	image->symbol_hash = range_stub.symbol_hash;
	range_stub.position = (range_stub.position + 1) % range_stub.passes;
	pParams->isAllPassSubmitted = range_stub.position == 0;
	double *values = (double *)(void *)(image + 1);
	for (uint32_t i = 0; i < image->metrics; i++) {
		if (image->poisoned) values[i] = 0.0 / 0.0;
		else values[i] = (double)(image->symbol_hash % 1000u) + (double)i / 16;
	}
	return CUPTI_SUCCESS;
}

CUptiResult cuptiRangeProfilerDecodeData(CUpti_RangeProfiler_DecodeData_Params *pParams) {
	if (pParams == NULL || !range_object(pParams->pRangeProfilerObject) || !range_live() || range_stub.started) return CUPTI_ERROR_INVALID_PARAMETER;
	if (range_fails("decode")) return CUPTI_ERROR_UNKNOWN;
	pParams->numOfRangeDropped = 0;
	return CUPTI_SUCCESS;
}

CUptiResult cuptiRangeProfilerGetCounterDataInfo(CUpti_RangeProfiler_GetCounterDataInfo_Params *pParams) {
	if (pParams == NULL || pParams->pCounterDataImage == NULL || pParams->counterDataImageSize < sizeof(struct cudaprof_test_counter_image)) return CUPTI_ERROR_INVALID_PARAMETER;
	const struct cudaprof_test_counter_image *image = (const struct cudaprof_test_counter_image *)(const void *)pParams->pCounterDataImage;
	if (image->magic != CUDAPROF_TEST_COUNTER_MAGIC) return CUPTI_ERROR_INVALID_PARAMETER;
	pParams->numTotalRanges = image->ranges;
	return CUPTI_SUCCESS;
}

int cudaprof_test_fire_kernel(const char *symbol, uint32_t correlation, int result) {
	return cudaprof_test_fire_kernel_on(symbol, correlation, result, NULL);
}

int cudaprof_test_fire_kernel_on(const char *symbol, uint32_t correlation, int result, void *stream) {
	if (!subscriber_live || subscriber_cb == NULL) return 0;
	if (!cudaprof_test_callback_enabled(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel)) return 0;
	cuLaunchKernel_params launch;
	memset(&launch, 0, sizeof launch);
	launch.hStream = (CUstream)stream;
	CUpti_CallbackData data;
	memset(&data, 0, sizeof data);
	data.callbackSite = CUPTI_API_ENTER;
	data.functionName = "cuLaunchKernel";
	data.functionParams = &launch;
	data.symbolName = symbol;
	data.context = stub_current_ctx;
	data.correlationId = correlation;
	data.correlationData = call_data(CUPTI_CB_DOMAIN_DRIVER_API, correlation, CUPTI_API_ENTER);
	range_firing = symbol;
	subscriber_cb(subscriber_data, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, &data);
	range_firing = NULL;
	cudaprof_test_hook(CUDAPROF_TEST_HOOK_LAUNCH);
	if (range_stub.enabled && range_stub.started && result == 0) {
		range_reach();
		range_stub.launches++;
		range_stub.symbol_hash = range_hash(symbol);
	}
	data.callbackSite = CUPTI_API_EXIT;
	data.functionReturnValue = &result;
	data.correlationData = call_data(CUPTI_CB_DOMAIN_DRIVER_API, correlation, CUPTI_API_EXIT);
	/* A hook between the callbacks may have finalized the agent. */
	if (!subscriber_live || subscriber_cb == NULL) return 1;
	subscriber_cb(subscriber_data, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, &data);
	return 2;
}

/* PM sampling stub: models CUPTI 12.8+ PM sampling symbols resolved via dlsym.
   Disabled by default (returns CUPTI_ERROR_NOT_SUPPORTED) unless enabled via
   cudaprof_test_configure_pmsampling(1). */
static int pmsampling_stub_mode;
static int pmsampling_stub_enabled;
static int pmsampling_stub_started;
static unsigned pmsampling_stub_enable_calls;
static unsigned pmsampling_stub_start_calls;
static unsigned pmsampling_stub_stop_calls;
static unsigned pmsampling_stub_disable_calls;
static size_t pmsampling_stub_pending_samples;
static uint64_t pmsampling_stub_ts = 1000000ull;

typedef struct {
	size_t structSize;
	void *pPriv;
	size_t deviceIndex;
	size_t counterAvailabilityImageSize;
	uint8_t *pCounterAvailabilityImage;
} stub_pm_counter_avail_params;

typedef struct {
	size_t structSize;
	void *pPriv;
	int32_t profilerType;
	const char *pChipName;
	const uint8_t *pCounterAvailabilityImage;
	void *pHostObject;
	const char *pSinglePassMetricSetName;
} stub_pm_host_init_params;

typedef struct {
	size_t structSize;
	void *pPriv;
	void *pHostObject;
} stub_pm_host_deinit_params;

typedef struct {
	size_t structSize;
	void *pPriv;
	void *pHostObject;
	const char **ppMetricNames;
	size_t numMetrics;
} stub_pm_host_add_metrics_params;

typedef struct {
	size_t structSize;
	void *pPriv;
	void *pHostObject;
	size_t configImageSize;
} stub_pm_host_config_size_params;

typedef struct {
	size_t structSize;
	void *pPriv;
	void *pHostObject;
	size_t configImageSize;
	uint8_t *pConfigImage;
} stub_pm_host_config_image_params;

typedef struct {
	size_t structSize;
	void *pPriv;
	size_t configImageSize;
	uint8_t *pConfigImage;
	size_t numOfPasses;
} stub_pm_host_num_passes_params;

typedef struct {
	size_t structSize;
	void *pPriv;
	void *pHostObject;
	const uint8_t *pCounterDataImage;
	size_t counterDataImageSize;
	size_t rangeIndex;
	const char **ppMetricNames;
	size_t numMetrics;
	double *pMetricValues;
} stub_pm_host_eval_params;

typedef struct {
	size_t structSize;
	void *pPriv;
	size_t deviceIndex;
	void *pPmSamplingObject;
} stub_pm_enable_params;

typedef struct {
	size_t structSize;
	void *pPriv;
	void *pPmSamplingObject;
} stub_pm_disable_params;

typedef struct {
	size_t structSize;
	void *pPriv;
	void *pPmSamplingObject;
	size_t configSize;
	const uint8_t *pConfig;
	size_t hardwareBufferSize;
	uint64_t samplingInterval;
	int32_t triggerMode;
	int32_t hwBufferAppendMode;
} stub_pm_set_config_params;

typedef struct {
	size_t structSize;
	void *pPriv;
	void *pPmSamplingObject;
	const char **pMetricNames;
	size_t numMetrics;
	uint32_t maxSamples;
	size_t counterDataSize;
} stub_pm_counter_data_size_params;

typedef struct {
	size_t structSize;
	void *pPriv;
	void *pPmSamplingObject;
	size_t counterDataSize;
	uint8_t *pCounterData;
} stub_pm_counter_data_init_params;

typedef struct {
	size_t structSize;
	void *pPriv;
	void *pPmSamplingObject;
} stub_pm_start_params;

typedef struct {
	size_t structSize;
	void *pPriv;
	void *pPmSamplingObject;
} stub_pm_stop_params;

typedef struct {
	size_t structSize;
	void *pPriv;
	void *pPmSamplingObject;
	uint8_t *pCounterDataImage;
	size_t counterDataImageSize;
	int32_t decodeStopReason;
	uint8_t overflow;
} stub_pm_decode_data_params;

typedef struct {
	size_t structSize;
	void *pPriv;
	const uint8_t *pCounterDataImage;
	size_t counterDataImageSize;
	size_t numTotalSamples;
	size_t numPopulatedSamples;
	size_t numCompletedSamples;
} stub_pm_counter_data_info_params;

typedef struct {
	size_t structSize;
	void *pPriv;
	void *pPmSamplingObject;
	const uint8_t *pCounterDataImage;
	size_t counterDataImageSize;
	size_t sampleIndex;
	uint64_t startTimestamp;
	uint64_t endTimestamp;
} stub_pm_sample_info_params;

typedef struct {
	size_t completed;
	uint64_t start_ts;
	uint64_t end_ts;
} stub_pm_counter_image;

static int pmsampling_stub_host_token;
static int pmsampling_stub_obj_token;
static int pmsampling_stub_setconfig_failed_once;
static int pmsampling_stub_has_multipass;

static int stub_csv_contains(const char *csv, const char *needle) {
	if (csv == NULL || *csv == '\0' || needle == NULL || *needle == '\0') return 0;
	size_t nlen = strlen(needle);
	const char *p = csv;
	while (*p != '\0') {
		while (*p == ',' || *p == ' ' || *p == '\t') p++;
		if (*p == '\0') break;
		const char *start = p;
		while (*p != '\0' && *p != ',' && *p != ' ' && *p != '\t') p++;
		if ((size_t)(p - start) == nlen && memcmp(start, needle, nlen) == 0) {
			return 1;
		}
	}
	return 0;
}

void cudaprof_test_configure_pmsampling(int enable) {
	pmsampling_stub_mode = enable ? 1 : 0;
	pmsampling_stub_enabled = 0;
	pmsampling_stub_started = 0;
	pmsampling_stub_enable_calls = 0;
	pmsampling_stub_start_calls = 0;
	pmsampling_stub_stop_calls = 0;
	pmsampling_stub_disable_calls = 0;
	pmsampling_stub_pending_samples = 0;
	pmsampling_stub_setconfig_failed_once = 0;
	pmsampling_stub_ts = 1000000ull;
}

unsigned cudaprof_test_pmsampling_enable_calls(void) { return pmsampling_stub_enable_calls; }
unsigned cudaprof_test_pmsampling_start_calls(void) { return pmsampling_stub_start_calls; }
unsigned cudaprof_test_pmsampling_stop_calls(void) { return pmsampling_stub_stop_calls; }
unsigned cudaprof_test_pmsampling_disable_calls(void) { return pmsampling_stub_disable_calls; }
int cudaprof_test_pmsampling_started(void) { return pmsampling_stub_started; }
int cudaprof_test_pmsampling_enabled(void) { return pmsampling_stub_enabled; }

CUptiResult cuptiPmSamplingGetCounterAvailability(stub_pm_counter_avail_params *p) {
	if (!pmsampling_stub_mode) return CUPTI_ERROR_NOT_SUPPORTED;
	if (p == NULL) return CUPTI_ERROR_INVALID_PARAMETER;
	p->counterAvailabilityImageSize = 16;
	if (p->pCounterAvailabilityImage != NULL) {
		memset(p->pCounterAvailabilityImage, 0x5a, 16);
	}
	return CUPTI_SUCCESS;
}

CUptiResult cuptiProfilerHostInitialize(stub_pm_host_init_params *p) {
	if (!pmsampling_stub_mode) return CUPTI_ERROR_NOT_SUPPORTED;
	if (p == NULL) return CUPTI_ERROR_INVALID_PARAMETER;
	pmsampling_stub_has_multipass = 0;
	p->pHostObject = &pmsampling_stub_host_token;
	return CUPTI_SUCCESS;
}

CUptiResult cuptiProfilerHostDeinitialize(stub_pm_host_deinit_params *p) {
	if (!pmsampling_stub_mode) return CUPTI_ERROR_NOT_SUPPORTED;
	if (p == NULL || p->pHostObject != &pmsampling_stub_host_token) return CUPTI_ERROR_INVALID_PARAMETER;
	return CUPTI_SUCCESS;
}

CUptiResult cuptiProfilerHostConfigAddMetrics(stub_pm_host_add_metrics_params *p) {
	if (!pmsampling_stub_mode) return CUPTI_ERROR_NOT_SUPPORTED;
	if (p == NULL || p->pHostObject != &pmsampling_stub_host_token || p->numMetrics == 0) return CUPTI_ERROR_INVALID_PARAMETER;
	const char *reject = getenv("CUDAPROF_TEST_PM_REJECT_METRICS");
	const char *multipass = getenv("CUDAPROF_TEST_PM_MULTIPASS_METRICS");
	for (size_t i = 0; i < p->numMetrics; i++) {
		const char *name = p->ppMetricNames != NULL ? p->ppMetricNames[i] : NULL;
		if (stub_csv_contains(reject, name)) {
			return CUPTI_ERROR_INVALID_PARAMETER;
		}
		if (stub_csv_contains(multipass, name)) {
			pmsampling_stub_has_multipass = 1;
		}
	}
	return CUPTI_SUCCESS;
}

CUptiResult cuptiProfilerHostGetConfigImageSize(stub_pm_host_config_size_params *p) {
	if (!pmsampling_stub_mode) return CUPTI_ERROR_NOT_SUPPORTED;
	if (p == NULL || p->pHostObject != &pmsampling_stub_host_token) return CUPTI_ERROR_INVALID_PARAMETER;
	p->configImageSize = 32;
	return CUPTI_SUCCESS;
}

CUptiResult cuptiProfilerHostGetConfigImage(stub_pm_host_config_image_params *p) {
	if (!pmsampling_stub_mode) return CUPTI_ERROR_NOT_SUPPORTED;
	if (p == NULL || p->pHostObject != &pmsampling_stub_host_token || p->pConfigImage == NULL) return CUPTI_ERROR_INVALID_PARAMETER;
	memset(p->pConfigImage, 0x3c, p->configImageSize);
	return CUPTI_SUCCESS;
}

CUptiResult cuptiProfilerHostGetNumOfPasses(stub_pm_host_num_passes_params *p) {
	if (!pmsampling_stub_mode) return CUPTI_ERROR_NOT_SUPPORTED;
	if (p == NULL) return CUPTI_ERROR_INVALID_PARAMETER;
	p->numOfPasses = pmsampling_stub_has_multipass ? 2 : 1;
	return CUPTI_SUCCESS;
}

CUptiResult cuptiProfilerHostEvaluateToGpuValues(stub_pm_host_eval_params *p) {
	if (!pmsampling_stub_mode) return CUPTI_ERROR_NOT_SUPPORTED;
	if (p == NULL || p->pHostObject != &pmsampling_stub_host_token || p->pMetricValues == NULL) return CUPTI_ERROR_INVALID_PARAMETER;
	for (size_t i = 0; i < p->numMetrics; i++) {
		p->pMetricValues[i] = 50.0 + (double)i;
	}
	return CUPTI_SUCCESS;
}

CUptiResult cuptiPmSamplingEnable(stub_pm_enable_params *p) {
	if (!pmsampling_stub_mode) return CUPTI_ERROR_NOT_SUPPORTED;
	if (p == NULL) return CUPTI_ERROR_INVALID_PARAMETER;
	pmsampling_stub_enabled = 1;
	pmsampling_stub_enable_calls++;
	p->pPmSamplingObject = &pmsampling_stub_obj_token;
	return CUPTI_SUCCESS;
}

CUptiResult cuptiPmSamplingDisable(stub_pm_disable_params *p) {
	if (!pmsampling_stub_mode) return CUPTI_ERROR_NOT_SUPPORTED;
	if (p == NULL || p->pPmSamplingObject != &pmsampling_stub_obj_token || !pmsampling_stub_enabled) return CUPTI_ERROR_INVALID_PARAMETER;
	pmsampling_stub_enabled = 0;
	pmsampling_stub_started = 0;
	pmsampling_stub_disable_calls++;
	return CUPTI_SUCCESS;
}

CUptiResult cuptiPmSamplingSetConfig(stub_pm_set_config_params *p) {
	if (!pmsampling_stub_mode) return CUPTI_ERROR_NOT_SUPPORTED;
	if (p == NULL || p->pPmSamplingObject != &pmsampling_stub_obj_token || !pmsampling_stub_enabled) return CUPTI_ERROR_INVALID_PARAMETER;
	if (!pmsampling_stub_setconfig_failed_once) {
		const char *fail_once = getenv("CUDAPROF_TEST_PM_FAIL_SETCONFIG_ONCE");
		if (fail_once != NULL && strcmp(fail_once, "1") == 0) {
			pmsampling_stub_setconfig_failed_once = 1;
			return CUPTI_ERROR_UNKNOWN;
		}
	}
	return CUPTI_SUCCESS;
}

CUptiResult cuptiPmSamplingGetCounterDataSize(stub_pm_counter_data_size_params *p) {
	if (!pmsampling_stub_mode) return CUPTI_ERROR_NOT_SUPPORTED;
	if (p == NULL || p->pPmSamplingObject != &pmsampling_stub_obj_token || !pmsampling_stub_enabled) return CUPTI_ERROR_INVALID_PARAMETER;
	p->counterDataSize = sizeof(stub_pm_counter_image);
	return CUPTI_SUCCESS;
}

CUptiResult cuptiPmSamplingCounterDataImageInitialize(stub_pm_counter_data_init_params *p) {
	if (!pmsampling_stub_mode) return CUPTI_ERROR_NOT_SUPPORTED;
	if (p == NULL || p->pPmSamplingObject != &pmsampling_stub_obj_token || p->pCounterData == NULL || p->counterDataSize < sizeof(stub_pm_counter_image)) {
		return CUPTI_ERROR_INVALID_PARAMETER;
	}
	memset(p->pCounterData, 0, p->counterDataSize);
	return CUPTI_SUCCESS;
}

CUptiResult cuptiPmSamplingStart(stub_pm_start_params *p) {
	if (!pmsampling_stub_mode) return CUPTI_ERROR_NOT_SUPPORTED;
	if (p == NULL || p->pPmSamplingObject != &pmsampling_stub_obj_token || !pmsampling_stub_enabled || pmsampling_stub_started) {
		return CUPTI_ERROR_INVALID_PARAMETER;
	}
	pmsampling_stub_started = 1;
	pmsampling_stub_start_calls++;
	pmsampling_stub_pending_samples = 1;
	return CUPTI_SUCCESS;
}

CUptiResult cuptiPmSamplingStop(stub_pm_stop_params *p) {
	if (!pmsampling_stub_mode) return CUPTI_ERROR_NOT_SUPPORTED;
	if (p == NULL || p->pPmSamplingObject != &pmsampling_stub_obj_token || !pmsampling_stub_started) {
		return CUPTI_ERROR_INVALID_PARAMETER;
	}
	pmsampling_stub_started = 0;
	pmsampling_stub_stop_calls++;
	return CUPTI_SUCCESS;
}

CUptiResult cuptiPmSamplingDecodeData(stub_pm_decode_data_params *p) {
	if (!pmsampling_stub_mode) return CUPTI_ERROR_NOT_SUPPORTED;
	if (p == NULL || p->pPmSamplingObject != &pmsampling_stub_obj_token || p->pCounterDataImage == NULL || p->counterDataImageSize < sizeof(stub_pm_counter_image)) {
		return CUPTI_ERROR_INVALID_PARAMETER;
	}
	stub_pm_counter_image *img = (stub_pm_counter_image *)(void *)p->pCounterDataImage;
	if (pmsampling_stub_pending_samples > 0) {
		img->completed = pmsampling_stub_pending_samples;
		img->start_ts = pmsampling_stub_ts;
		img->end_ts = pmsampling_stub_ts + 1000ull;
		pmsampling_stub_ts += 2000ull;
		pmsampling_stub_pending_samples = 0;
	} else {
		img->completed = 0;
	}
	p->decodeStopReason = 2; /* END_OF_RECORDS */
	p->overflow = 0;
	return CUPTI_SUCCESS;
}

CUptiResult cuptiPmSamplingGetCounterDataInfo(stub_pm_counter_data_info_params *p) {
	if (!pmsampling_stub_mode) return CUPTI_ERROR_NOT_SUPPORTED;
	if (p == NULL || p->pCounterDataImage == NULL || p->counterDataImageSize < sizeof(stub_pm_counter_image)) {
		return CUPTI_ERROR_INVALID_PARAMETER;
	}
	const stub_pm_counter_image *img = (const stub_pm_counter_image *)(const void *)p->pCounterDataImage;
	p->numTotalSamples = img->completed;
	p->numPopulatedSamples = img->completed;
	p->numCompletedSamples = img->completed;
	return CUPTI_SUCCESS;
}

CUptiResult cuptiPmSamplingCounterDataGetSampleInfo(stub_pm_sample_info_params *p) {
	if (!pmsampling_stub_mode) return CUPTI_ERROR_NOT_SUPPORTED;
	if (p == NULL || p->pCounterDataImage == NULL || p->counterDataImageSize < sizeof(stub_pm_counter_image)) {
		return CUPTI_ERROR_INVALID_PARAMETER;
	}
	const stub_pm_counter_image *img = (const stub_pm_counter_image *)(const void *)p->pCounterDataImage;
	p->startTimestamp = img->start_ts;
	p->endTimestamp = img->end_ts;
	return CUPTI_SUCCESS;
}
