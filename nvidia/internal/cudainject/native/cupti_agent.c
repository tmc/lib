#define _GNU_SOURCE
/*
 * Loadable CUPTI activity producer for Linux. Build this file only against a
 * qualified CUDA toolkit; it is deliberately separate from the portable C11
 * bootstrap and from Go collector/decoder packages.
 */
/* CUDA 13.1's cupti_profiler_target.h uses bool without including it. */
#include <stdbool.h>
#include <cupti.h>
#include <cupti_activity.h>
#include <cupti_pcsampling.h>
#include <cupti_version.h>
#if CUPTI_API_VERSION < 26
/* CUpti_ActivityMemcpy6 and CUpti_ActivityUnifiedMemoryCounter3 first
   appear in CUPTI 12.8, whose CUPTI_API_VERSION is 26. */
#error "cupti_agent needs CUPTI 12.8 or newer"
#endif
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdarg.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdatomic.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>
#ifdef __linux__
#include <link.h>
#include <linux/audit.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <unwind.h>
#endif

/* CUDAPROF_AGENT_REVISION is set by the build to the revision of the source
   this agent was compiled from. Empty means the build did not say. */
#ifndef CUDAPROF_AGENT_REVISION
#define CUDAPROF_AGENT_REVISION ""
#endif

/* Embedded in .rodata so cudaprof can read the agent's build revision from the
   shared object on disk before the target runs, and refuse a mismatched
   cudaprof/cupti_agent.so pair even when the target never loads the agent. */
__attribute__((used)) static const char cudaprof_agent_revision_tag[] =
	"cudaprof_agent_revision=" CUDAPROF_AGENT_REVISION;

/* cudaprof_agent_revision is the same revision as an exported symbol, so a
   harness can read it from the file without loading the library: cudaprof
   campaign and ab compare it with their manifest's source revision before
   any GPU work, and the capability record's agent_revision after it. */
extern __attribute__((visibility("default"))) const char cudaprof_agent_revision[];
__attribute__((visibility("default"), used)) const char cudaprof_agent_revision[] = CUDAPROF_AGENT_REVISION;

/* CUDAPROF_CAPABILITY_BUFFER is the capability record's formatting buffer.
   It is a macro so a test can build the agent with a buffer too small to hold
   the record and exercise the truncation path, which is otherwise reachable
   only by adding fields until it overflows. */
#ifndef CUDAPROF_CAPABILITY_BUFFER
#define CUDAPROF_CAPABILITY_BUFFER 16384
#endif

#define WIRE_HEADER 80
#define MAX_PAYLOAD 4096
/* CUPTI asks for a buffer whenever every buffer it holds is full, and it drops
   records outright -- counted in native_dropped, not in this agent's own
   accounting -- for as long as the request goes unanswered. A pool of 4 is
   enough only for a workload that launches slowly. A 2048-token ds4-min
   prefill launches 548,145 activities in 23 s and lost 513,943 of them to
   native_dropped at 4 buffers of 8 MiB; at 64 the same capture lost none. The
   ring below was never the constraint in either run -- the agent retained
   100% of what it was offered even while CUPTI was dropping -- so
   pending ring is independently configurable with CUDAPROF_PENDING_RECORDS.

   The pool is static BSS and demand-paged, and buffer_requested hands out the
   lowest free buffer, so the pool's resident cost is the most buffers CUPTI
   ever held at once times BUFFER_BYTES, and it is never given back. Buffers
   of 4 MiB charge that in half the steps 8 MiB did; the default of 64 bounds
   it at 256 MiB so multi-rank --graph-trace=node workloads do not exhaust the
   pool under bursty flushes. CUDAPROF_BUFFER_POOL sets the count up to
   BUFFER_POOL_MAX (256), which remains demand-paged BSS. A request the pool
   cannot meet is counted as exhausted; it never waits. */
#define BUFFER_BYTES (4u << 20)
#define BUFFER_POOL 64
#define BUFFER_POOL_MAX 256
#define CUDAPROF_STR(x) #x
#define CUDAPROF_XSTR(x) CUDAPROF_STR(x)
#define PENDING_RECORDS_DEFAULT 16384
#define PENDING_RECORDS_MAX 16384
static size_t pending_capacity = PENDING_RECORDS_DEFAULT;
#define ENQUEUE_BATCH 128
/* Records drained per writev. CUPTI hands the buffer-completed callback a
   whole activity buffer in one burst; writing one record per write(2)
   cannot keep up with that and the ring refuses admission. Batching bounds
   the drain at one syscall and one journal-lock acquisition per DRAIN_BATCH
   records. Two iovecs per record must stay under IOV_MAX. */
#define DRAIN_BATCH 256
/* How long admission will wait for the drain to free a slot before charging
   the record to queue_capacity_dropped. Overridable only so a control can set
   it to zero and exercise the real drop path under real pressure.

   This bounds one record's wait, not one callback's: a CUPTI buffer callback
   offers thousands of records and pays this wait per record that finds the
   ring full. Under the burst control, callbacks reach half a second while no
   single admission waits more than a few tens of milliseconds.

   The wait ends when the drain publishes a freed tail, which it does only
   after its batch write returns, so this deadline is really a bound on
   journal write latency. Measured over 2,500 batches on a quiet Darwin/arm64
   host the longest admission wait equals the longest batch write to the
   millisecond -- 16 to 40 ms -- and under concurrent host I/O that pair rises
   together to 99 ms. A write slower than this deadline is what a capacity
   drop is made of; queue_backpressure_max_nanos and drain_write_max_nanos in
   the finalized record are there to say so rather than leave the loss
   unattributed. */
#ifndef ADMIT_WAIT_NANOS
#define ADMIT_WAIT_NANOS (100 * 1000 * 1000L)
#endif
#define KIND_BOOTSTRAP 1
#define KIND_ACTIVITY 2
#define KIND_FINALIZED 3
#define KIND_CAPABILITY 4
#define KIND_FAILURE 5
#define KIND_EXTERNAL 6
#define KIND_API 7
#define KIND_HOST 8
/* A module is not an activity: it is not work the device did and it has no
   duration. Giving it its own kind keeps it out of the activity counts and out
   of the sample projection, where a zero-length record would read as a kernel
   that took no time. */
#define KIND_MODULE 9
/* One folded PC sample, or the run's sampling summary. Gated on
   CUDAPROF_PCSAMPLING for the same reason modules are gated: a consumer that
   meets a kind it cannot decode refuses the whole journal. */
#define KIND_PCSAMPLE 10
/* One cuBLASLt call, or the link from a call to a kernel launch it made.
   Gated on CUDAPROF_GEMMS for the same reason again. */
#define KIND_GEMM 11
/* A window: the run's loss and attribution counters so far, written every
   CUDAPROF_WINDOW_MS while the target runs, so a reader learns of loss before
   the finalized record exists -- or when it never will. Gated like the kinds
   above: an older consumer refuses a journal holding one. */
#define KIND_WINDOW 12
/* Per-cbid counts of the runtime and driver API calls whose records were not
   kept; see api_record_mode. Cumulative like a window and written with each
   one, and once more at finalization whether or not windows are on, so the
   last of them holds the run's totals. A record of its own rather than a
   field of the window: a run calls a few hundred distinct cbids at most, but
   that is more than a window's fixed payload holds, and windows are opt-in
   while these counts are the default. */
#define KIND_API_CALLS 13
/* One launch's kernel argument bytes, or a part of them; see arg_launch.
   Gated on CUDAPROF_ARGS like the opt-in kinds above. */
#define KIND_ARGS 14
/* Timing of the agent's own work on the target's time: each journal write,
   CUPTI flush and buffer completion, each wait for room in the ring, and the
   time each launch spent copying its arguments. Gated on
   CUDAPROF_DIAG_TIMING like the opt-in kinds above; see diag_note. */
#define KIND_DIAG 15
/* One runtime or driver API call as the callback API saw it, written at the
   call's exit. Gated on CUDAPROF_API_CALLBACKS like the opt-in kinds above;
   see api_callback. */
#define KIND_API_CALLBACK 16
/* One periodic PM sampling metric sample, or the run's PM sampling summary.
   Gated on CUDAPROF_PM_SAMPLING=1 like the opt-in kinds above. */
#define KIND_PMSAMPLE 17

/* Host-state sampling. CUPTI can say the device was idle for 8 ms; it cannot
   say what the host was doing during those 8 ms, so every device gap reads the
   same whether the host was computing, blocked on a copy, or asleep on a
   futex. This tier answers that question at the cheapest resolution that
   answers it at all: a thread reads each of this process's /proc task stat
   files on a timer and transcribes the run state and the two CPU-time
   counters. No signals, no stack unwinding, no privilege. It cannot say WHICH
   host code, only which of R/S/D/Z each thread was in, which -- joined against
   the KIND_API stream this agent already collects -- localizes most gaps.

   The alternative, a signal-based sampler with backtraces, is a different
   project: glibc's backtrace() takes the loader lock through dl_iterate_phdr
   and CUDA dlopens lazily throughout a run, so a sample landing inside a
   dlopen can deadlock the target. Nothing here runs in signal context.

   Off unless CUDAPROF_HOST_SAMPLE names a rate, because this agent has no
   measurement of the cost on a Linux host and will not default something on
   against an unmeasured budget. */
#define HOST_SAMPLE_MAX_HZ 1000
#define HOST_SAMPLE_MAX_THREADS 4096
/* Room reserved at the end of a host-sample payload for the fields that follow
   the thread array. Every part is closed with them, so admission of a thread
   entry has to leave space for the close or the record cannot be terminated. */
#define HOST_SAMPLE_SUFFIX_RESERVE 224
/* A root longer than this is refused rather than truncated into the capability
   record, which is a fixed 1024-byte buffer whose overflow would suppress the
   capability record and with it the whole capture. */
#define HOST_SAMPLE_ROOT_MAX 200

/* CUDA 12.x exposes Kernel9; CUDA 13.0 exposes the compatible Kernel10
   extension. Keep the decoder tied to the headers used for this build. */
#if CUPTI_API_VERSION >= 130000
#define CUDAPROF_KERNEL_TYPE CUpti_ActivityKernel10
#define CUDAPROF_KERNEL_LAYOUT "Kernel10"
#define CUDAPROF_GRAPH_ID(k) ((uint32_t)(k)->graphId)
#define CUDAPROF_GRAPH_NODE_ID(k) ((uint64_t)(k)->graphNodeId)
/* "Set to 1 if the kernel is part of a device launched graph": such a
   replay has no host correlation a graph node snapshot can be ordered by. */
#define CUDAPROF_DEVICE_LAUNCHED 1

_Static_assert(sizeof(((CUDAPROF_KERNEL_TYPE *)0)->graphId) == 4, "unexpected graph id width");
_Static_assert(sizeof(((CUDAPROF_KERNEL_TYPE *)0)->graphNodeId) == 8, "unexpected graph node id width");
#else
#define CUDAPROF_KERNEL_TYPE CUpti_ActivityKernel9
#define CUDAPROF_KERNEL_LAYOUT "Kernel9"
#define CUDAPROF_GRAPH_ID(k) ((uint32_t)(k)->graphId)
#define CUDAPROF_GRAPH_NODE_ID(k) ((uint64_t)(k)->graphNodeId)
#endif

_Static_assert(sizeof(CUpti_ActivityExternalCorrelation) == 24, "unexpected external correlation size");
_Static_assert(offsetof(CUpti_ActivityExternalCorrelation, kind) == 0, "unexpected external kind offset");
_Static_assert(offsetof(CUpti_ActivityExternalCorrelation, externalKind) == 4, "unexpected external API offset");
_Static_assert(offsetof(CUpti_ActivityExternalCorrelation, externalId) == 8, "unexpected external ID offset");
_Static_assert(offsetof(CUpti_ActivityExternalCorrelation, correlationId) == 16, "unexpected CUDA correlation offset");
_Static_assert(offsetof(CUpti_ActivityExternalCorrelation, reserved) == 20, "unexpected external reserved offset");

/* An NVTX range is two records, not one: CUPTI reports the open and the close
   separately, each carrying the range id and its own timestamp, so the agent
   transcribes them as it receives them and the pairing happens downstream
   where a map is affordable. */
_Static_assert(sizeof(CUpti_ActivityMarker2) == 56, "unexpected marker size");
_Static_assert(offsetof(CUpti_ActivityMarker2, flags) == 4, "unexpected marker flags offset");
_Static_assert(offsetof(CUpti_ActivityMarker2, timestamp) == 8, "unexpected marker timestamp offset");
_Static_assert(offsetof(CUpti_ActivityMarker2, id) == 16, "unexpected marker id offset");
_Static_assert(offsetof(CUpti_ActivityMarker2, name) == 40, "unexpected marker name offset");
_Static_assert(offsetof(CUpti_ActivityMarker2, domain) == 48, "unexpected marker domain offset");

/* Capture-range gating reads callbackSite out of a CUpti_CallbackData the
   library owns, so the two builds must agree on where it sits. The offsets
   below are from CUDA 13.0 cupti_callbacks.h; the enumerator values the gate
   compares against are carried independently by nvidia/cupti/enums.gen.go and
   are unchanged across CUDA 12.6 through 13.1. */
_Static_assert(offsetof(CUpti_CallbackData, callbackSite) == 0, "unexpected callback site offset");
_Static_assert(offsetof(CUpti_CallbackData, functionName) == 8, "unexpected callback name offset");
_Static_assert(offsetof(CUpti_CallbackData, correlationId) == 64, "unexpected callback correlation offset");
_Static_assert(CUPTI_API_ENTER == 0 && CUPTI_API_EXIT == 1, "unexpected callback site values");
_Static_assert(CUPTI_CB_DOMAIN_DRIVER_API == 1 && CUPTI_CB_DOMAIN_RUNTIME_API == 2, "unexpected callback domain values");

static int journal_fd = -1;
/* CUDAPROF_STREAM selects a Unix socket instead of a local journal. The
   protocol and drain are unchanged; the receiver owns optional retention. */
static int output_is_socket;
static _Atomic int output_failed;
static uint64_t output_timeout_ns = 1000000000ull;
static char worker_dir[PATH_MAX];
static char transport_dir[PATH_MAX];
static unsigned char session_id[16];
static uint64_t generation;
static uint64_t sequence = 1;
static _Atomic uint64_t activity_count;
static _Atomic uint64_t dropped_count;
static _Atomic uint64_t native_dropped_count;
static _Atomic uint64_t queue_dropped_count;
static _Atomic uint64_t queue_oversize_dropped;
static _Atomic uint64_t queue_contention_dropped;
static _Atomic uint64_t queue_capacity_dropped;
static _Atomic uint64_t offered_count;

/* Per-kind admission accounting. offered_count, dropped_count and the three
   drop categories are kind-agnostic -- every record kind shares one ring and
   one admission path -- so a loss figure derived from them describes all kinds
   together. Dividing a kind-specific retained count by an all-kinds dropped
   count compares different populations, which is exactly how a receipt came to
   report an "activity loss" rate that no artifact established. These carry the
   kind identity through admission and out to the finalized record so that a
   per-kind loss statement is derivable rather than inferred. Indexed by the
   KIND_ constants; only kinds that pass through the ring are ever nonzero. */
#define KIND_COUNT 18
static _Atomic uint64_t offered_by_kind[KIND_COUNT];
static _Atomic uint64_t retained_by_kind[KIND_COUNT];
static _Atomic uint64_t dropped_by_kind[KIND_COUNT];
/* Launch-slot accounting; the table is described at launch_slots. The size
   is a build define so a control can measure the overwrite count at another
   size. */
#ifndef LAUNCH_SLOTS
#define LAUNCH_SLOTS (1u << 17)
#endif
static _Atomic uint64_t launch_slot_launches;    /* launches seen, counted at their API entry */
static _Atomic uint64_t launch_slot_hits;        /* kernel records that found their launch */
static _Atomic uint64_t launch_slot_overwritten; /* found a later launch in their slot */
static _Atomic uint64_t launch_slot_unfilled;    /* found no launch: never filled, or an older one */
static _Atomic uint64_t launch_slot_exit_misses; /* misses among records decoded once shutdown began */

/* API record selection. CUPTI delivers a record for every runtime and driver
   call, and on a torch training step most of them are calls no activity
   record names: 1.77M API records against the kernel, copy and sync records
   that join to a fraction of them, which made the journal 761 MB. By default
   (CUDAPROF_API_RECORDS=referenced) only the records an activity record can
   join by correlation id are kept: kernel and graph launches, copies, memsets
   and the synchronization calls. Every other record is replaced by a count
   for its cbid, so call volume stays visible at a few bytes per distinct
   call. "all" keeps every record, as the agent did before; "off" enables
   neither API kind.

   The decision is made per record by cbid, from api_referenced.h. It cannot
   wait for the activity record: CUPTI delivers the API record first, often in
   an earlier buffer. A cbid at or above API_CBID_LIMIT is past every table
   this agent was generated from, so it cannot be counted in a fixed array and
   its record is kept rather than lost. */
#define API_RECORDS_REFERENCED 0
#define API_RECORDS_ALL 1
#define API_RECORDS_OFF 2
#define API_CBID_LIMIT 2048
#define API_RUNTIME 0
#define API_DRIVER 1
static int api_record_mode;
static unsigned char api_referenced[2][API_CBID_LIMIT];
static unsigned api_referenced_count[2];
static _Atomic uint64_t api_calls[2][API_CBID_LIMIT];
static _Atomic uint64_t api_unreferenced[2];

static const char *api_record_mode_name(void) {
	switch (api_record_mode) {
	case API_RECORDS_ALL: return "all";
	case API_RECORDS_OFF: return "off";
	default: return "referenced";
	}
}

/* api_keep reports whether the API record with this domain and cbid goes to
   the journal, and counts it when it does not. */
static int api_keep(int domain, uint32_t cbid) {
	if (api_record_mode != API_RECORDS_REFERENCED || cbid >= API_CBID_LIMIT || api_referenced[domain][cbid]) return 1;
	atomic_fetch_add(&api_calls[domain][cbid], 1);
	atomic_fetch_add(&api_unreferenced[domain], 1);
	return 0;
}

/* All-API callbacks, a diagnostic (CUDAPROF_API_CALLBACKS=all). The API
   records above are what CUPTI's runtime and driver activity kinds deliver.
   This mode also enables the callback API for every runtime and driver cbid
   (cuptiEnableDomain) and writes one record per call at its exit: domain,
   cbid, CUPTI's name for the function, correlation id, thread, enter and
   exit times and return value. A call the activity kinds do not report, or
   one the default referenced mode only counts, is then in the journal with
   its correlation id, and a reader can set the two side by side per cbid.

   It is a diagnostic. Every call the target makes takes a ring admission, so
   the run does not have the default configuration's overhead, and a capture
   made with it says so: the capability record names the mode and readers
   label the capture diagnostic.

   The agent's own runtime and driver calls -- module and parameter lookups,
   cuStreamIsCapturing -- raise callbacks too. They are made with resolving
   set, and their records carry "agent":true, so a reader never counts them
   as the target's and can tell which activity API records are the agent's. */
static int api_callbacks_requested;
static int api_callbacks_enabled;
static _Atomic uint64_t api_callback_app[2];   /* the target's calls recorded, by API_RUNTIME/API_DRIVER */
static _Atomic uint64_t api_callback_agent[2]; /* the agent's own */
static _Atomic uint64_t api_callback_no_enter; /* exits whose enter time was not seen */

/* configure_api_callbacks reads CUDAPROF_API_CALLBACKS: all, or off, 0, empty
   or unset. Any other value is refused in a failure record and enables
   nothing: a diagnostic nobody asked for by name is not turned on. */
static const char *configure_api_callbacks(void) {
	const char *v = getenv("CUDAPROF_API_CALLBACKS");
	api_callbacks_requested = v != NULL && strcmp(v, "all") == 0;
	if (v == NULL || *v == '\0' || api_callbacks_requested || strcmp(v, "off") == 0 || strcmp(v, "0") == 0) return NULL;
	return "{\"state\":\"producer_failure\",\"error\":\"CUDAPROF_API_CALLBACKS is not all or off; collecting none\"}";
}

static void count_kind(_Atomic uint64_t *counters, uint16_t kind, uint64_t n) {
	if (kind < KIND_COUNT) atomic_fetch_add(&counters[kind], n);
}
static _Atomic uint64_t queue_backpressure_waits;
static _Atomic uint64_t queue_backpressure_nanos;
/* The longest single admission wait. The totals above say how much latency
   backpressure spent; only the maximum says how close any one record came to
   ADMIT_WAIT_NANOS, which is the boundary a capacity drop crosses. */
static _Atomic uint64_t queue_backpressure_max_nanos;
static _Atomic uint64_t drain_batches;
static _Atomic uint64_t drain_records;
static _Atomic uint64_t drain_max_batch;
static _Atomic uint64_t drain_write_nanos;
/* The longest single batch write. Admission waits on exactly this: the drain
   publishes a freed tail only after its write returns, so a write longer than
   ADMIT_WAIT_NANOS is what a capacity drop is made of. */
static _Atomic uint64_t drain_write_max_nanos;
static _Atomic uint64_t callback_count;
static _Atomic uint64_t callback_total_nanos;
static _Atomic uint64_t callback_max_nanos;
static _Atomic uint64_t flush_count;
static _Atomic uint64_t flush_total_nanos;
static _Atomic uint64_t flush_max_nanos;
static _Atomic int producer_failed;
static _Atomic unsigned callback_active;
static _Atomic int shutdown_started;
static _Atomic int callbacks_closed;
static pthread_mutex_t journal_mu = PTHREAD_MUTEX_INITIALIZER;
static int initialized;
static int cupti_ready;
enum ablation_kind {
	ABLATE_KERNEL,
	ABLATE_GRAPH_TRACE,
	ABLATE_MEMCPY,
	ABLATE_MEMCPY2,
	ABLATE_MEMSET,
	ABLATE_SYNCHRONIZATION,
	ABLATE_OVERHEAD,
	ABLATE_EXTERNAL_CORRELATION,
	ABLATE_MARKER,
	ABLATE_DRIVER_ACTIVITY,
	ABLATE_RUNTIME_ACTIVITY,
	ABLATE_DRIVER_CB,
	ABLATE_RUNTIME_CB,
	ABLATE_RESOURCE_CB,
	ABLATE_SUBSCRIBE,
	ABLATE_INIT,
	ABLATE_CLOCK_UNIFY,
	ABLATE_INIT_ATTRIBUTES,
	ABLATE_COUNT,
};
static const char *const ablation_env[ABLATE_COUNT] = {
	[ABLATE_KERNEL] = "CUDAPROF_ABLATE_KERNEL",
	[ABLATE_GRAPH_TRACE] = "CUDAPROF_ABLATE_GRAPH_TRACE",
	[ABLATE_MEMCPY] = "CUDAPROF_ABLATE_MEMCPY",
	[ABLATE_MEMCPY2] = "CUDAPROF_ABLATE_MEMCPY2",
	[ABLATE_MEMSET] = "CUDAPROF_ABLATE_MEMSET",
	[ABLATE_SYNCHRONIZATION] = "CUDAPROF_ABLATE_SYNCHRONIZATION",
	[ABLATE_OVERHEAD] = "CUDAPROF_ABLATE_OVERHEAD",
	[ABLATE_EXTERNAL_CORRELATION] = "CUDAPROF_ABLATE_EXTERNAL_CORRELATION",
	[ABLATE_MARKER] = "CUDAPROF_ABLATE_MARKER",
	[ABLATE_DRIVER_ACTIVITY] = "CUDAPROF_ABLATE_DRIVER_ACTIVITY",
	[ABLATE_RUNTIME_ACTIVITY] = "CUDAPROF_ABLATE_RUNTIME_ACTIVITY",
	[ABLATE_DRIVER_CB] = "CUDAPROF_ABLATE_DRIVER_CB",
	[ABLATE_RUNTIME_CB] = "CUDAPROF_ABLATE_RUNTIME_CB",
	[ABLATE_RESOURCE_CB] = "CUDAPROF_ABLATE_RESOURCE_CB",
	[ABLATE_SUBSCRIBE] = "CUDAPROF_ABLATE_SUBSCRIBE",
	[ABLATE_INIT_ATTRIBUTES] = "CUDAPROF_ABLATE_INIT_ATTRIBUTES",
	[ABLATE_CLOCK_UNIFY] = "CUDAPROF_ABLATE_CLOCK_UNIFY",
	[ABLATE_INIT] = "CUDAPROF_ABLATE_INIT",
};
static int ablated[ABLATE_COUNT];
static const char *ablation_kernel_mode;

static int ablation_allows_domain(CUpti_CallbackDomain domain) {
	switch (domain) {
	case CUPTI_CB_DOMAIN_DRIVER_API: return !ablated[ABLATE_DRIVER_CB];
	case CUPTI_CB_DOMAIN_RUNTIME_API: return !ablated[ABLATE_RUNTIME_CB];
	case CUPTI_CB_DOMAIN_RESOURCE: return !ablated[ABLATE_RESOURCE_CB];
	default: return 1;
	}
}

/* Apply the same opt-out at startup and during range transitions. A skipped
   call leaves the other domains available to features that arm several. */
static CUptiResult set_cupti_callback(uint32_t enable, CUpti_SubscriberHandle sub,
                                    CUpti_CallbackDomain domain, CUpti_CallbackId cbid) {
	if (!ablation_allows_domain(domain)) return CUPTI_SUCCESS;
	return cuptiEnableCallback(enable, sub, domain, cbid);
}

static CUptiResult set_cupti_domain(uint32_t enable, CUpti_SubscriberHandle sub,
                                  CUpti_CallbackDomain domain) {
	if (!ablation_allows_domain(domain)) return CUPTI_SUCCESS;
	return cuptiEnableDomain(enable, sub, domain);
}

static int append_ablation_capability(char *buf, size_t cap, int len) {
	int first = 1;
	for (int i = 0; i < ABLATE_COUNT; i++) {
		if (!ablated[i]) continue;
		if (len <= 0 || (size_t)len >= cap) return len;
		int pos = len - (first ? 1 : 2);
		int n = snprintf(buf + pos, cap - pos,
		    first ? ",\"ablation\":{\"%s\":false}}" : ",\"%s\":false}}",
		    ablation_env[i]);
		if (n < 0) return n;
		len = pos + n;
		first = 0;
	}
	if (ablation_kernel_mode != NULL && len > 0 && (size_t)len < cap) {
		int pos = len - (first ? 1 : 2);
		int n = snprintf(buf + pos, cap - pos,
		    first ? ",\"ablation\":{\"CUDAPROF_KERNEL_MODE\":\"%s\"}}" : ",\"CUDAPROF_KERNEL_MODE\":\"%s\"}}",
		    ablation_kernel_mode);
		if (n < 0) return n;
		len = pos + n;
	}
	return len;
}

static int concurrent_enabled;
static int legacy_enabled;
static int memcpy_enabled;
static int memcpy2_enabled;
static int memset_enabled;
static int overhead_enabled;
static int graph_trace_enabled;
static uint64_t graph_sample_every;
static uint64_t graph_sample_window;
static int graph_sample_armed;
static int graph_sample_on = 1;
static pthread_mutex_t graph_sample_mu = PTHREAD_MUTEX_INITIALIZER;
static _Atomic uint64_t graph_sample_launches;
/* graph_trace_mode is the graph trace mode the capability record reports:
   "graph" (default), "node" or "requested_unavailable". See graph_trace_requested. */
static const char *graph_trace_mode = "graph";
static int sync_enabled;
static atomic_int external_enabled;
static atomic_int marker_enabled;
static int runtime_enabled;
static int driver_enabled;
static atomic_int callback_registered;

/* Capture-range gating. When CUDAPROF_CAPTURE_RANGE names the profiler API,
   the kinds above are enabled at init as usual -- that is how the agent learns
   which of them this CUPTI supports, and a refusal must still be reported at
   init rather than at the first range -- and then collection is switched off
   until the target calls cudaProfilerStart. The *_enabled flags therefore mean
   "this kind is ours to toggle", not "records are arriving right now";
   collecting says which of those two states the agent is in.

   Both the runtime and the driver pair are subscribed: a target that calls
   cuProfilerStart directly never reaches the runtime entry point, and a gate
   that watched only the runtime would silently never open for it. */
static CUpti_SubscriberHandle range_subscriber;
static int graph_lifecycle_enabled;
static int graph_lifecycle_requested;
static int annotate_graphs_requested;
static unsigned graph_runtime_replay_enabled;
static int range_subscribed;

/* Hardware Event System (HES) kernel timestamp tracing (--hw-trace /
   CUDAPROF_HW_TRACE=1). Prefers CUPTI_ACTIVITY_ATTR_ENABLE_HES (13) via
   cuptiActivitySetAttribute_v2 / cuptiActivitySetAttribute when exported, and
   calls cuptiActivityEnableHWTrace(1) in CUPTI_CBID_RESOURCE_CU_INIT_FINISHED
   (after driver initialization and before context creation). Subscribes to
   CUPTI_CB_DOMAIN_STATE so any asynchronous fallback to software/semaphore
   tracing is recorded rather than silently ignored. */
#ifndef CUPTI_ACTIVITY_ATTR_DEVICE_BUFFER_SIZE
#define CUPTI_ACTIVITY_ATTR_DEVICE_BUFFER_SIZE 0
#endif
#ifndef CUPTI_ACTIVITY_ATTR_PER_THREAD_ACTIVITY_BUFFER
#define CUPTI_ACTIVITY_ATTR_PER_THREAD_ACTIVITY_BUFFER 7
#endif
#ifndef CUPTI_ACTIVITY_ATTR_ENABLE_HES
#define CUPTI_ACTIVITY_ATTR_ENABLE_HES 13
#endif
#ifndef CUPTI_ACTIVITY_ATTR_HES_BUFFER_SIZE
#define CUPTI_ACTIVITY_ATTR_HES_BUFFER_SIZE 24
#endif
typedef CUptiResult (CUPTIAPI *pfn_set_attr_v2)(CUpti_SubscriberHandle, int, size_t *, void *);
typedef CUptiResult (CUPTIAPI *pfn_set_attr)(int, size_t *, void *);
typedef CUptiResult (CUPTIAPI *pfn_get_attr_v2)(CUpti_SubscriberHandle, int, size_t *, void *);
typedef CUptiResult (CUPTIAPI *pfn_get_attr)(int, size_t *, void *);
typedef CUptiResult (CUPTIAPI *pfn_enable_hw_trace)(uint8_t);
typedef CUptiResult (CUPTIAPI *pfn_get_result_string)(CUptiResult, const char **);
static int hw_trace_requested;
static int hw_trace_enable_ok;
static size_t hw_trace_buffer_mb_requested;
static size_t hw_trace_buffer_mb_active;
static int hw_trace_buffer_set_result = -1;
static _Atomic int hw_trace_active;
static _Atomic int hw_trace_cu_init_seen;
static _Atomic int hw_trace_state_fallback_seen;
static _Atomic int hw_trace_zero_ts_kernels;
static _Atomic int hw_trace_enable_result = -1;
static char hw_trace_method[32];
static char hw_trace_enable_error[128];
static char hw_trace_fallback_reason[256];
static pthread_mutex_t hw_trace_mu = PTHREAD_MUTEX_INITIALIZER;
static pfn_set_attr_v2 fn_set_attr_v2;
static pfn_set_attr fn_set_attr;
static pfn_get_attr_v2 fn_get_attr_v2;
static pfn_get_attr fn_get_attr;
static pfn_enable_hw_trace fn_enable_hw_trace;
static pfn_get_result_string fn_get_result_string;
#define RANGE_NONE 0
#define RANGE_GATED 1
#define RANGE_UNAVAILABLE 2
#define RANGE_GATED_GLOBAL 3
static int range_gated;
static inline int is_range_gated(void) {
	return range_gated == RANGE_GATED || range_gated == RANGE_GATED_GLOBAL;
}
#define RANGE_CONTROL_POLL_NANOS 5000000L
#define RANGE_TRIGGER_WAIT_NANOS 1000000L
#define RANGE_TRIGGER_WAIT_STEPS 50
static char range_control_path[PATH_MAX];
static int range_control_armed;
static pthread_t range_controller;
static pthread_mutex_t local_range_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t range_control_mu = PTHREAD_MUTEX_INITIALIZER;
static uint64_t range_control_epoch;
static atomic_uint range_trigger_seq;
static atomic_int collecting;
static atomic_int range_draining;
static atomic_uint range_opens;
/* Dormant (armed) mode (--dormant / CUDAPROF_DORMANT=1) with capture-range
   gating: keep only CUPTI_CB_DOMAIN_RESOURCE callbacks, the 4 profiler-API
   range triggers, and capture-time MARKER / session-sticky GRAPH_TRACE enabled
   while the range is closed. High-rate driver/runtime API callbacks and
   activity kinds are enabled only when a range opens and disabled immediately
   when it closes. */
static int dormant_requested;
static int dormant_active;
static int dormant_api_callbacks_armed;
static int dormant_range_callbacks_wanted;
static pthread_mutex_t dormant_callback_mu = PTHREAD_MUTEX_INITIALIZER;
static int dormant_metrics_callbacks;
static int dormant_domains_armed;
/* range_kinds_enabled is set once a range's start edge has enabled the
   activity kinds, which under a range is when PC sampling may begin. */
static atomic_int range_kinds_enabled;
_Static_assert(CUPTI_RUNTIME_TRACE_CBID_cudaProfilerStart_v4000 == 171, "unexpected cudaProfilerStart cbid");
_Static_assert(CUPTI_RUNTIME_TRACE_CBID_cudaProfilerStop_v4000 == 172, "unexpected cudaProfilerStop cbid");
_Static_assert(CUPTI_DRIVER_TRACE_CBID_cuProfilerStart == 308, "unexpected cuProfilerStart cbid");
_Static_assert(CUPTI_DRIVER_TRACE_CBID_cuProfilerStop == 309, "unexpected cuProfilerStop cbid");
/* Finalization policy. The ELF destructor, atexit and the SIGTERM terminator
   all describe a process that winds down through libc. A Go program does not:
   its runtime leaves through exit_group, which runs neither a destructor nor
   an atexit handler, so a Go target that returns from main keeps whatever
   CUPTI was still holding and its journal ends with no finalized record --
   measured as 0 activity records against 51 from the same capture of a C
   target. CUDAPROF_FINALIZE=profiler-stop makes the target's own
   cudaProfilerStop the trigger instead, which is a point the target chooses
   and reaches.

   It is opt-in because a stop is not by itself the end of a capture: a target
   may stop and start collection again, and finalizing on every stop would end
   the journal at the first one. The mode is reported in the capability record,
   including when it was asked for and the stop callback could not be armed, so
   a reader never assumes a trigger that is not there.

   CUDAPROF_FINALIZE=exit-group needs nothing from the target: it catches the
   exit_group syscall itself. See install_exit_group. */
#define FINALIZE_EXIT 0
#define FINALIZE_PROFILER_STOP 1
#define FINALIZE_UNAVAILABLE 2
#define FINALIZE_EXIT_GROUP 3
static int finalize_mode;
static _Atomic int finalize_started;
static _Atomic int finalize_done;
/* device_active is set by the first buffer request, journal_ready by the
   constructor once bootstrap and capability are down, and device_active_written
   by whichever of the two publishes the record. journal_ready also holds the
   interval flusher until the journal can accept an activity record. */
static _Atomic int device_active;
static _Atomic int device_active_written;
static _Atomic int journal_ready;
static const char *finalize_trigger;
static uint64_t self_pid;
static unsigned char buffer_pool[BUFFER_POOL_MAX][BUFFER_BYTES] __attribute__((aligned(64)));
static _Atomic int buffer_busy[BUFFER_POOL_MAX];
/* buffer_count is the pool size in force, set once before CUPTI can ask.
   granted counts buffers handed to CUPTI and exhausted the requests the pool
   could not meet, each of which CUPTI answers by dropping records. held is
   the number CUPTI holds now and high_water the most it held at once.
   touched counts the buffers ever handed out, which is how much of the pool
   is resident: touched x BUFFER_BYTES. */
static int buffer_count = BUFFER_POOL;
static _Atomic int buffer_touched[BUFFER_POOL_MAX];
static _Atomic int32_t pmsampling_seen_device = -1;
static _Atomic uint64_t buffers_granted;
static _Atomic uint64_t buffers_exhausted;
static _Atomic uint64_t buffers_held;
static _Atomic uint64_t buffers_high_water;
static _Atomic uint64_t buffers_touched;
struct pending_record { uint16_t kind; uint64_t timestamp; size_t length; char payload[MAX_PAYLOAD]; };
static struct pending_record *pending;
static size_t pending_head, pending_tail;
static pthread_mutex_t pending_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t pending_cond = PTHREAD_COND_INITIALIZER;
static pthread_cond_t pending_space_cond = PTHREAD_COND_INITIALIZER;
static int worker_stop;
static pthread_t worker;
static _Atomic int in_graph_capture;

/* The args queue. A launch's argument record is written on the launching
   thread, inside the target's cudaLaunchKernel. Through the ring above it
   would share admission with the buffer-completed callback, which offers
   thousands of records at once: on GB10 a 4 MiB buffer is about 16k records
   into a ring of 2048, so for the 50-70 ms a completion lasts the launch
   waited out admission too, up to ADMIT_WAIT_NANOS per record, and the
   training step with it. So argument records have a queue of their own that
   only launches write and the drain empties alongside the ring, and admission
   to it never waits: a launch that finds it full gives up its bytes.

   It holds ARGS_QUEUE records of the ring's own size, 2048 x 4 KiB, the
   same 8 MiB footprint as the ring, chosen before any measurement and not
   from one. CUDAPROF_ARGS_QUEUE sets it from 1 to ARGS_QUEUE_MAX. It is
   allocated only when argument capture is asked for.

   A record of several parts is admitted whole or not at all: a launch
   reserves arg_parts_bound slots, an upper bound on its parts, and publishes
   only once every part is in. A launch refused is counted as absent
   queue_full with the bytes it would have carried, and its correlation goes
   to args_drops, a list as long as the queue, from which the drain writes it
   an args record that says queue_full; the reader then counts the kernel
   without arguments for that reason, not as one with no record. A launch
   refused while that list is full too is counted as unlisted.

   args_mu orders launches against each other and is held for a bounded
   copy, never across I/O or a wait; the drain takes no part in it. It reads
   what launches published through the atomics, and a launch wakes it only
   when it is idle, which drain_idle says without either side taking the
   other's lock. See drain_worker. */
#define ARGS_QUEUE 2048
#define ARGS_QUEUE_MAX 65536
/* Drop records the drain formats per write. */
#define ARGS_DROP_BATCH 32
/* A graph node snapshot the queue had no room for is listed too, with what
   the reader needs to know its node's arguments are unknown from then on:
   event is its graph_events index plus one, zero for a launch. */
struct arg_drop {
	uint64_t full_size;
	uint64_t snapshot, node_id, template_node_id;
	uint32_t correlation, cbid, exec_id;
	uint8_t driver, extra, event, capture;
};
static pthread_mutex_t args_mu = PTHREAD_MUTEX_INITIALIZER;
static struct pending_record *args_ring;
static struct arg_drop *args_drops;
static struct pending_record *args_drop_batch; /* drain-owned scratch */
static size_t args_capacity = ARGS_QUEUE;
static size_t args_high_water;                 /* under args_mu */
static _Atomic size_t args_published, args_taken;
static _Atomic size_t drops_published, drops_taken;
static _Atomic int drain_idle;
/* Launches the queue had no room for, the bytes they would have carried,
   and those the drop list had no room for either. arg_queue_full is the
   finalized record's absent.queue_full. */
static _Atomic uint64_t arg_queue_full, arg_queue_full_bytes, arg_queue_unlisted;
static _Atomic uint64_t arg_records; /* args records offered, parts and drop records included */
static int args_enabled;             /* see "Kernel argument capture" */

/* Optional interval flush. CUPTI hands a completed buffer to buffer_completed
   only when that buffer fills or when something flushes it, so a target whose
   buffers never fill and which never reaches a finalization trigger leaves
   every record inside CUPTI. CUDAPROF_FLUSH_INTERVAL_MS asks for a flush every
   so many milliseconds, which bounds how much of a run is held there. Records
   published this way reach the journal with no finalized record after them,
   which is what they are: a partial capture, and the consumer reads them as
   one.

   The flush runs on its own thread rather than in the drain because
   cuptiActivityFlushAll delivers the buffer on the thread that called it. A
   drain thread that flushed would be inside buffer_completed offering a whole
   buffer to a ring that only it can empty; every record past pending_capacity
   would wait out ADMIT_WAIT_NANOS and then be dropped for capacity. */
static long flush_interval_ms;
/* The window writer; see KIND_WINDOW. It shares flush_mu and flush_cond with
   the flusher, and window_stop is its own stop flag. */
static long window_ms;
static pthread_t windower;
static int window_started;
static int window_stop;
static uint64_t window_seq;
static uint64_t window_start_ns;
static uint64_t window_last_offered;
static pthread_t flusher;
static int flush_started;
static int flush_stop;
static pthread_mutex_t flush_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t flush_cond = PTHREAD_COND_INITIALIZER;
/* Drain-owned scratch. Only the single drain thread touches these. */
static unsigned char batch_headers[DRAIN_BATCH][WIRE_HEADER];
static struct iovec batch_iov[DRAIN_BATCH * 2];

/* SIGTERM finalization. The handler does nothing but an atomic store and a
   one-byte self-pipe write; the terminator thread performs the ordered CUPTI
   flush, disable, drain and journal close in a normal execution context. */
static int term_pipe[2] = {-1, -1};
static _Atomic int term_signalled;
static pthread_t terminator;
static struct sigaction prev_sigterm;
static int sigterm_installed;
static int sigterm_rechain;
static pthread_mutex_t sigterm_mu = PTHREAD_MUTEX_INITIALIZER;
/* exit_group finalization: the seccomp listener. See install_exit_group. */
static int exit_listener = -1;
/* The rendezvous socket a descendant listens on instead; see
   install_exit_group. */
static int exit_rendezvous = -1;
/* Whether the fork guard is registered; reported in the capability record so a
   run never silently assumes it. */
static int atfork_guard;

/* Which clock CUPTI stamped its records with, and therefore whether a CUPTI
   timestamp and an agent timestamp name the same instant. CUPTI's platform
   default on Linux is clock_gettime(CLOCK_REALTIME) while every timestamp this
   agent takes itself is CLOCK_MONOTONIC, so the two are separated by the
   wall-clock time the host booted: subtracting one from the other yields
   decades, not a skew. Registering a
   timestamp callback replaces CUPTI's source with this agent's, which is the
   only way to make the journal's two timestamp origins comparable. A CUPTI
   that cannot do it is a supported configuration; a capture that silently
   pretends otherwise is not, so the outcome is named in the capability
   record. */
enum {
	AGENT_CLOCK_UNIFIED = 0,    /* CUPTI stamps through cupti_timestamp */
	AGENT_CLOCK_UNSUPPORTED,    /* runtime CUPTI does not export the API */
	AGENT_CLOCK_REFUSED,        /* CUPTI exports it and rejected the callback */
};
static int clock_state = AGENT_CLOCK_UNSUPPORTED;

static uint64_t now_ns(void);
static int write_record(uint16_t, uint64_t, const char *, size_t);
static void cudaprof_cupti_atexit(void);
static void cudaprof_cupti_finalize(const char *trigger, int in_range_callback);

static int write_batch(const struct pending_record *ring, size_t capacity, size_t tail, size_t n);
static int drain_args(void);
static int arg_drop_record(char *buf, size_t size, const struct arg_drop *d);

/* Timing diagnostics, on only under CUDAPROF_DIAG_TIMING. The finalized
   record says how long the drain's writes took in total and at worst; it
   cannot say when, so it cannot say whether a slow training step lined up
   with them. With diagnostics on the agent notes each span of its own work
   that can hold up the target or its records -- a journal write, a CUPTI
   flush, a buffer completion, a wait for room in the ring, a module image
   written beside the journal -- with its CLOCK_MONOTONIC start and end in
   nanoseconds, its bytes and its record count, and writes them as kind 15
   records every DIAG_PERIOD_MS. A launch's argument copy is far more
   frequent, so it is folded per period instead: a count, a sum, a maximum,
   a log2 histogram and the DIAG_SLOWEST slowest launches with their
   timestamps.

   CLOCK_MONOTONIC is what now_ns reads and what Python's time.monotonic_ns
   reads on Linux, so a workload's own step boundaries join these spans
   without conversion.

   Spans are kept in one of two fixed buffers of DIAG_EVENTS; the writer
   swaps them, so a noting thread waits only on that swap. A span that finds
   its buffer full is counted as overflow, by kind, and the finalized record
   carries for each kind noted = emitted + overflow + unemitted, unemitted
   being the spans noted after the last diag record was taken. The finalized
   record's own write and the journal's one fsync, at close, follow it and
   are in no count; the agent issues no fsync while the target runs. When off,
   diag_enabled is 0, every note returns at its first test, and the journal
   holds no diag record. */
#ifndef DIAG_EVENTS
#define DIAG_EVENTS 8192
#endif
#define DIAG_SLOWEST 16
#define DIAG_BUCKETS 40
#define DIAG_PERIOD_MS 100

enum {
	DIAG_WRITE,           /* a drain batch: journal lock taken to write returned */
	DIAG_WRITE_RECORD,    /* one record written outside the ring */
	DIAG_CUPTI_FLUSH,     /* cuptiActivityFlushAll */
	DIAG_BUFFER_COMPLETE, /* CUPTI's buffer-completed callback */
	DIAG_ADMIT_WAIT,      /* a record waiting for room in the ring */
	DIAG_MODULE_FILE,     /* a module image written beside the journal */
	DIAG_KINDS
};
static const char *const diag_kind_names[DIAG_KINDS] = {
	"write", "write_record", "cupti_flush", "buffer_complete", "admit_wait", "module_file",
};

struct diag_event { uint64_t start, end, bytes, tid; uint32_t count; uint8_t kind; };

static int diag_requested;
static int diag_enabled;
static pthread_mutex_t diag_mu = PTHREAD_MUTEX_INITIALIZER;
static struct diag_event diag_buf[2][DIAG_EVENTS];
static size_t diag_fill[2];
static int diag_active;
static uint64_t diag_noted[DIAG_KINDS];
static uint64_t diag_overflow[DIAG_KINDS];
static uint64_t diag_emitted[DIAG_KINDS];
static uint64_t diag_records;
static uint64_t diag_seq;

/* thread_id is the calling thread's kernel thread id, the number
   /proc/PID/task, perf and gdb name it by: gettid(2) on Linux,
   pthread_threadid_np on Darwin, where the stub controls run, and 0 where
   neither exists. It is read on every call rather than cached, so a forked
   child never reports its parent's thread. */
static uint64_t thread_id(void) {
#if defined(__linux__)
	return (uint64_t)syscall(SYS_gettid);
#elif defined(__APPLE__)
	uint64_t tid = 0;
	return pthread_threadid_np(NULL, &tid) == 0 ? tid : 0;
#else
	return 0;
#endif
}

#if defined(__linux__)
#define DIAG_TID_SOURCE "gettid"
#elif defined(__APPLE__)
#define DIAG_TID_SOURCE "pthread_threadid_np"
#else
#define DIAG_TID_SOURCE "none"
#endif

/* diag_note records one span, with the id of the thread that did the work:
   every span is noted on the thread whose time it took. It takes no lock but
   diag_mu and calls nothing that waits, so it may be called with any other
   lock held. */
static void diag_note(int kind, uint64_t start, uint64_t end, uint64_t bytes, uint32_t count) {
	if (!diag_enabled) return;
	uint64_t tid = thread_id();
	pthread_mutex_lock(&diag_mu);
	diag_noted[kind]++;
	size_t *fill = &diag_fill[diag_active];
	if (*fill < DIAG_EVENTS) diag_buf[diag_active][(*fill)++] = (struct diag_event){start, end, bytes, tid, count, (uint8_t)kind};
	else diag_overflow[kind]++;
	pthread_mutex_unlock(&diag_mu);
}

/* The argument copy, folded per period. */
struct diag_slow { uint64_t enter, exit, tid; uint32_t correlation; uint8_t queried; };
static pthread_mutex_t diag_copy_mu = PTHREAD_MUTEX_INITIALIZER;
static struct diag_copy {
	uint64_t start, count, sum, max, queried;
	uint64_t hist[DIAG_BUCKETS];
	struct diag_slow slowest[DIAG_SLOWEST];
	unsigned slow;
} diag_copy;
static uint64_t diag_copy_count, diag_copy_sum, diag_copy_max, diag_copy_queried;

static unsigned diag_bucket(uint64_t d) {
	unsigned b = 0;
	while (d > 1 && b < DIAG_BUCKETS - 1) { d >>= 1; b++; }
	return b;
}

/* diag_copy_note folds one launch's argument copy, from the callback's
   entry to its return, into the period. queried says the copy asked the
   driver for a layout rather than finding one cached. */
static void diag_copy_note(uint64_t enter, uint64_t exit, uint32_t correlation, int queried) {
	if (!diag_enabled) return;
	uint64_t d = exit - enter, tid = thread_id();
	pthread_mutex_lock(&diag_copy_mu);
	struct diag_copy *c = &diag_copy;
	c->count++;
	c->sum += d;
	if (d > c->max) c->max = d;
	if (queried) c->queried++;
	c->hist[diag_bucket(d)]++;
	diag_copy_count++;
	diag_copy_sum += d;
	if (d > diag_copy_max) diag_copy_max = d;
	if (queried) diag_copy_queried++;
	unsigned slot = c->slow;
	if (slot == DIAG_SLOWEST) {
		slot = 0;
		for (unsigned i = 1; i < DIAG_SLOWEST; i++)
			if (c->slowest[i].exit - c->slowest[i].enter < c->slowest[slot].exit - c->slowest[slot].enter) slot = i;
		if (c->slowest[slot].exit - c->slowest[slot].enter >= d) slot = DIAG_SLOWEST;
	} else {
		c->slow++;
	}
	if (slot < DIAG_SLOWEST) c->slowest[slot] = (struct diag_slow){enter, exit, tid, correlation, (uint8_t)(queried != 0)};
	pthread_mutex_unlock(&diag_copy_mu);
}

/* flush_all is cuptiActivityFlushAll, timed. CUPTI delivers what it flushes
   on the calling thread, so the span holds any buffer completion it caused. */
static CUptiResult flush_all(uint32_t flag) {
	uint64_t began = now_ns();
	CUptiResult r = cuptiActivityFlushAll(flag);
	uint64_t ended = now_ns();
	uint64_t elapsed = ended - began;
	diag_note(DIAG_CUPTI_FLUSH, began, ended, 0, 0);
	atomic_fetch_add(&flush_count, 1);
	atomic_fetch_add(&flush_total_nanos, elapsed);
	uint64_t observed = atomic_load(&flush_max_nanos);
	while (elapsed > observed && !atomic_compare_exchange_weak(&flush_max_nanos, &observed, elapsed)) { }
	return r;
}

/* finalize_writer marks the thread that finalizes once callbacks have closed,
   along with the agent's own periodic writers that finalization joins before
   stopping the drain. Their writes -- windows, api_calls, host samples, PC
   sampling and diag records -- come outside CUPTI while the drain still runs,
   so admission may wait for the drain as it does during the run. Any
   other thread that offers a record after callbacks close does not wait:
   a callback still inside CUPTI must not hold finalization up. The first
   wait the finalizer gives up on clears it, so a stalled journal costs
   finalization one admission deadline, not one per record. */
static _Thread_local int finalize_writer;

struct pending_batch {
	struct pending_record *slots;
	size_t count;
	size_t cap;
};
static _Thread_local struct pending_batch *active_enqueue_batch;

/* Opt-in host attribution. Callback elapsed time is inclusive and may
   overlap across threads; it is not a process wall-time partition. */
enum overhead_domain {
	OH_DRIVER, OH_RUNTIME, OH_RESOURCE, OH_NVTX, OH_SYNC, OH_REQUEST, OH_COMPLETE, OH_DOMAINS
};
enum overhead_lock { OH_PENDING, OH_JOURNAL, OH_LOCKS };
struct overhead_counter { _Atomic uint64_t count, nanos; };
static int overhead_counters_enabled;
static struct overhead_counter overhead_callbacks[2][OH_DOMAINS];
static struct overhead_counter overhead_locks[OH_LOCKS];
static _Atomic uint64_t overhead_flush_cpu_ns;
static _Atomic int overhead_flush_cpu_measured;

static unsigned collection_active(void) {
	return !is_range_gated() || atomic_load_explicit(&collecting, memory_order_relaxed) ||
		atomic_load_explicit(&range_draining, memory_order_relaxed);
}

static void overhead_add(struct overhead_counter *counter, uint64_t began) {
	uint64_t ended = now_ns();
	atomic_fetch_add_explicit(&counter->count, 1, memory_order_relaxed);
	if (ended >= began) atomic_fetch_add_explicit(&counter->nanos, ended - began, memory_order_relaxed);
}

#ifdef CUDAPROF_TEST_HARNESS
static _Atomic int overhead_test_contended;
#endif

static int overhead_mutex_lock(pthread_mutex_t *mu, enum overhead_lock lock) {
	if (!overhead_counters_enabled) return pthread_mutex_lock(mu);
	int rc = pthread_mutex_trylock(mu);
	if (rc != EBUSY) return rc;
	uint64_t began = now_ns();
#ifdef CUDAPROF_TEST_HARNESS
	atomic_store(&overhead_test_contended, 1);
#endif
	rc = pthread_mutex_lock(mu);
	if (rc == 0) overhead_add(&overhead_locks[lock], began);
	return rc;
}

static void dump_overhead_counters(void) {
	if (!overhead_counters_enabled || worker_dir[0] == '\0') return;
	char path[PATH_MAX];
	int n = snprintf(path, sizeof(path), "%s/overhead-counters.json", worker_dir);
	if (n < 0 || (size_t)n >= sizeof(path)) return;
	int fd = open(path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
	if (fd < 0) return;
	FILE *out = fdopen(fd, "w");
	if (out == NULL) { close(fd); return; }
	static const char *const domains[OH_DOMAINS] = {
		"driver_api", "runtime_api", "resource", "nvtx", "synchronize", "buffer_requested", "buffer_completed"
	};
	static const char *const locks[OH_LOCKS] = {"pending", "journal"};
	fprintf(out, "{\"version\":1,\"callbacks\":{");
	for (unsigned state = 0; state < 2; state++) {
		fprintf(out, "%s\"%s\":{", state ? "," : "", state ? "active" : "dormant");
		for (unsigned i = 0; i < OH_DOMAINS; i++) {
			const struct overhead_counter *c = &overhead_callbacks[state][i];
			fprintf(out, "%s\"%s\":{\"count\":%" PRIu64 ",\"elapsed_ns\":%" PRIu64 "}",
				i ? "," : "", domains[i], atomic_load(&c->count), atomic_load(&c->nanos));
		}
		fputc('}', out);
	}
	fprintf(out, "},\"flush_thread_cpu_ns\":");
	if (atomic_load(&overhead_flush_cpu_measured)) fprintf(out, "%" PRIu64, atomic_load(&overhead_flush_cpu_ns));
	else fputs("null", out);
	fputs(",\"lock_waits\":{", out);
	for (unsigned i = 0; i < OH_LOCKS; i++) {
		const struct overhead_counter *c = &overhead_locks[i];
		fprintf(out, "%s\"%s\":{\"count\":%" PRIu64 ",\"elapsed_ns\":%" PRIu64 "}",
			i ? "," : "", locks[i], atomic_load(&c->count), atomic_load(&c->nanos));
	}
	fputs("}}\n", out);
	fclose(out);
}

#ifdef CUDAPROF_TEST_HARNESS
struct overhead_test_lock {
	pthread_mutex_t *mu;
	enum overhead_lock kind;
};

static void *overhead_test_lock_worker(void *arg) {
	struct overhead_test_lock *lock = arg;
	overhead_mutex_lock(lock->mu, lock->kind);
	pthread_mutex_unlock(lock->mu);
	return NULL;
}

int cudaprof_test_overhead_lock_wait(void);
int cudaprof_test_overhead_lock_wait(void) {
	struct overhead_test_lock locks[] = {{&pending_mu, OH_PENDING}, {&journal_mu, OH_JOURNAL}};
	for (unsigned k = 0; k < sizeof(locks) / sizeof(locks[0]); k++) {
		struct overhead_test_lock *lock = &locks[k];
		pthread_t waiter;
		atomic_store(&overhead_test_contended, 0);
		pthread_mutex_lock(lock->mu);
		int rc = pthread_create(&waiter, NULL, overhead_test_lock_worker, lock);
		if (rc != 0) { pthread_mutex_unlock(lock->mu); return rc; }
		for (int i = 0; i < 1000 && !atomic_load(&overhead_test_contended); i++) {
			struct timespec ts = {0, 1000000};
			nanosleep(&ts, NULL);
		}
		pthread_mutex_unlock(lock->mu);
		rc = pthread_join(waiter, NULL);
		if (rc != 0) return rc;
	}
	return 0;
}
#endif

static int lock_pending_mu(void) {
	uint64_t began = 0;
	for (unsigned attempt = 0; attempt < 64; attempt++) {
		if (pthread_mutex_trylock(&pending_mu) == 0) {
			if (began != 0) overhead_add(&overhead_locks[OH_PENDING], began);
			return 0;
		}
		if (attempt == 0 && overhead_counters_enabled) began = now_ns();
		sched_yield();
	}
	int rc = pthread_mutex_lock(&pending_mu);
	if (rc == 0 && began != 0) overhead_add(&overhead_locks[OH_PENDING], began);
	return rc;
}

static void wait_pending_space_locked(void) {
	/* The drain owns the ring and is running, so space becomes available
	   in bounded time. Waiting here spends CUPTI callback latency instead
	   of losing the record. The wait carries an absolute deadline and is
	   abandoned once the drain is stopping, and once callbacks are closed
	   for every thread but the finalizer's (see finalize_writer), so it
	   can never block finalization. */
	uint64_t began = now_ns();
	struct timespec deadline;
	if (clock_gettime(CLOCK_REALTIME, &deadline) == 0) {
		deadline.tv_sec += ADMIT_WAIT_NANOS / 1000000000L;
		deadline.tv_nsec += ADMIT_WAIT_NANOS % 1000000000L;
		if (deadline.tv_nsec >= 1000000000L) { deadline.tv_nsec -= 1000000000L; deadline.tv_sec++; }
		while (pending_head - pending_tail >= pending_capacity && !worker_stop && (finalize_writer || !atomic_load(&callbacks_closed))) {
			if (pthread_cond_timedwait(&pending_space_cond, &pending_mu, &deadline) == ETIMEDOUT) { finalize_writer = 0; break; }
		}
	}
	uint64_t ended = now_ns(), waited = ended - began;
	diag_note(DIAG_ADMIT_WAIT, began, ended, 0, 1);
	atomic_fetch_add(&queue_backpressure_waits, 1);
	atomic_fetch_add(&queue_backpressure_nanos, waited);
	uint64_t longest = atomic_load(&queue_backpressure_max_nanos);
	while (waited > longest && !atomic_compare_exchange_weak(&queue_backpressure_max_nanos, &longest, waited)) { }
}

/* The ring is installed under pending_mu and kept for the rest of the
   process. A nonempty queue therefore always has backing storage. */
static int ensure_pending_ring_locked(void) {
	if (pending == NULL) pending = calloc(pending_capacity, sizeof(*pending));
	if (pending != NULL) return 0;
	atomic_store(&producer_failed, 1);
	return -1;
}

static int pending_init_failed;

/* Preserve dormant metadata and diagnostics if the ring could not be allocated. */
static int write_pending_direct(const struct pending_record *records, size_t count) {
	for (size_t off = 0; off < count;) {
		size_t n = count - off;
		if (n > DRAIN_BATCH) n = DRAIN_BATCH;
		if (write_batch(records, count, off, n) != 0) return -1;
		off += n;
	}
	return 0;
}

/* queue_pending_batch admits a slice of already-counted records under one
   pending_mu acquisition and wakes drain_worker once, avoiding per-record
   mutex/condvar traffic during CUPTI buffer_completed bursts. */
static int queue_pending_batch(const struct pending_record *records, size_t count) {
	if (count == 0) return 0;
	int err = lock_pending_mu();
	if (err == 0 && pending == NULL && !collection_active()) {
		pthread_mutex_unlock(&pending_mu);
		return write_pending_direct(records, count);
	}
	if (err == 0 && ensure_pending_ring_locked() != 0) {
		pthread_mutex_unlock(&pending_mu);
		err = -1;
	}
	if (err != 0) {
		for (size_t i = 0; i < count; i++) {
			atomic_fetch_add(&dropped_count, 1);
			atomic_fetch_add(&queue_dropped_count, 1);
			atomic_fetch_add(&queue_contention_dropped, 1);
			count_kind(dropped_by_kind, records[i].kind, 1);
		}
		atomic_store(&producer_failed, 1);
		return -1;
	}
	size_t off = 0;
	while (off < count) {
		if (pending_head - pending_tail >= pending_capacity) {
			wait_pending_space_locked();
		}
		size_t avail = pending_capacity - (pending_head - pending_tail);
		if (avail == 0) {
			for (size_t i = off; i < count; i++) {
				atomic_fetch_add(&dropped_count, 1);
				atomic_fetch_add(&queue_dropped_count, 1);
				atomic_fetch_add(&queue_capacity_dropped, 1);
				count_kind(dropped_by_kind, records[i].kind, 1);
			}
			atomic_store(&producer_failed, 1);
			err = -1;
			break;
		}
		size_t take = count - off;
		if (take > avail) take = avail;
		for (size_t i = 0; i < take; i++) {
			struct pending_record *dst = &pending[(pending_head + i) % pending_capacity];
			const struct pending_record *src = &records[off + i];
			dst->kind = src->kind;
			dst->timestamp = src->timestamp;
			dst->length = src->length;
			memcpy(dst->payload, src->payload, src->length);
		}
		pending_head += take;
		off += take;
	}
	if (off > 0) pthread_cond_signal(&pending_cond);
	pthread_mutex_unlock(&pending_mu);
	return err;
}

static int flush_enqueue_batch(struct pending_batch *b) {
	if (b == NULL || b->count == 0) return 0;
	size_t n = b->count;
	b->count = 0;
	return queue_pending_batch(b->slots, n);
}

static int queue_pending(uint16_t kind, uint64_t timestamp, const char *payload, size_t length) {
	atomic_fetch_add(&offered_count, 1);
	count_kind(offered_by_kind, kind, 1);
	if (length > MAX_PAYLOAD) { atomic_fetch_add(&dropped_count, 1); atomic_fetch_add(&queue_dropped_count, 1); atomic_fetch_add(&queue_oversize_dropped, 1); count_kind(dropped_by_kind, kind, 1); atomic_store(&producer_failed, 1); return -1; }
	struct pending_batch *b = active_enqueue_batch;
	if (b != NULL && b->slots != NULL && b->cap > 0) {
		struct pending_record *slot = &b->slots[b->count++];
		slot->kind = kind;
		slot->timestamp = timestamp;
		slot->length = length;
		memcpy(slot->payload, payload, length);
		if (b->count >= b->cap) return flush_enqueue_batch(b);
		return 0;
	}
	/* Active callbacks do not write to the transport: every
	   holder of this mutex does a bounded payload copy or a pair of index
	   updates, and the drain releases it before its write. A brief spin
	   absorbs the common contention, then admission waits rather than
	   refusing, because refusing here loses a record that the queue had room
	   for. queue_contention_dropped is retained in the finalized record for
	   receipt continuity across producer versions and is now structurally
	   zero. */
	int err = lock_pending_mu();
	if (err == 0 && pending == NULL && !collection_active()) {
		pthread_mutex_unlock(&pending_mu);
		struct pending_record record;
		record.kind = kind;
		record.timestamp = timestamp;
		record.length = length;
		memcpy(record.payload, payload, length);
		return write_pending_direct(&record, 1);
	}
	if (err == 0 && ensure_pending_ring_locked() != 0) {
		pthread_mutex_unlock(&pending_mu);
		err = -1;
	}
	if (err != 0) { atomic_fetch_add(&dropped_count, 1); atomic_fetch_add(&queue_dropped_count, 1); atomic_fetch_add(&queue_contention_dropped, 1); count_kind(dropped_by_kind, kind, 1); atomic_store(&producer_failed, 1); return -1; }
	if (pending_head - pending_tail >= pending_capacity) {
		wait_pending_space_locked();
	}
	if (pending_head - pending_tail >= pending_capacity) { atomic_fetch_add(&dropped_count, 1); atomic_fetch_add(&queue_dropped_count, 1); atomic_fetch_add(&queue_capacity_dropped, 1); count_kind(dropped_by_kind, kind, 1); atomic_store(&producer_failed, 1); pthread_mutex_unlock(&pending_mu); return -1; }
	struct pending_record *r = &pending[pending_head % pending_capacity];
	r->kind = kind; r->timestamp = timestamp; r->length = length; memcpy(r->payload, payload, length);
	pending_head++; pthread_cond_signal(&pending_cond); pthread_mutex_unlock(&pending_mu); return 0;
}

/* args_waiting reports whether the args queue or its drop list holds
   anything the drain has not taken. */
static int args_waiting(void) {
	return args_ring != NULL && (atomic_load(&args_published) != atomic_load(&args_taken) || atomic_load(&drops_published) != atomic_load(&drops_taken));
}

/* wake_drain is how a launch that published to the args queue gets the
   drain's attention. A busy drain looks at the queue on every pass, so only
   an idle one, about to wait or waiting on pending_cond, needs a signal. The
   drain stores drain_idle before it last checks the queue and the launch
   publishes before it loads drain_idle, so one of them sees the other: a
   launch that reads 0 published before the drain's check, and one that reads
   1 takes pending_mu, which the drain holds until its wait releases it. */
static void wake_drain(void) {
	if (!atomic_load(&drain_idle)) return;
	overhead_mutex_lock(&pending_mu, OH_PENDING);
	pthread_cond_signal(&pending_cond);
	pthread_mutex_unlock(&pending_mu);
}

#ifdef CUDAPROF_TEST_HARNESS
/* Lets a control stop the drain between batches, so the args queue fills
   at a count it chooses. */
static _Atomic int test_drain_held;
static _Atomic unsigned test_dormant_flush_ticks;
unsigned cudaprof_test_dormant_flush_ticks(void);
unsigned cudaprof_test_dormant_flush_ticks(void) {
	return atomic_load(&test_dormant_flush_ticks);
}

void cudaprof_test_hold_drain(int held);
void cudaprof_test_hold_drain(int held) { atomic_store(&test_drain_held, held); }

/* cudaprof_test_pending returns the records the ring holds and sets
   *capacity to its size. */
size_t cudaprof_test_pending(size_t *capacity);
size_t cudaprof_test_pending(size_t *capacity) {
	overhead_mutex_lock(&pending_mu, OH_PENDING);
	size_t n = pending_head - pending_tail;
	pthread_mutex_unlock(&pending_mu);
	*capacity = pending_capacity;
	return n;
}

int cudaprof_test_pending_ring_allocated(void);
int cudaprof_test_pending_ring_allocated(void) {
	overhead_mutex_lock(&pending_mu, OH_PENDING);
	int allocated = pending != NULL;
	pthread_mutex_unlock(&pending_mu);
	return allocated;
}

/* cudaprof_test_args_idle waits until the drain has taken everything in the
   args queue and its drop list. */
int cudaprof_test_args_idle(unsigned timeout_ms);
int cudaprof_test_args_idle(unsigned timeout_ms) {
	for (unsigned i = 0; i < timeout_ms; i++) {
		if (!args_waiting()) return 0;
		struct timespec ts = {0, 1000000};
		nanosleep(&ts, NULL);
	}
	return -1;
}
#endif

/* The drain thread is the only consumer, so slots in [tail, head) are its own
   until it publishes a new tail. It may therefore serialize and write them
   without holding the admission mutex, which keeps producers admitting while
   a batch is in flight. Each pass writes a batch from the ring and a batch
   from the args queue, so neither waits on the other's backlog. */
static void *drain_worker(void *arg) {
	(void)arg;
#ifdef CUDAPROF_TEST_HARNESS
	/* Lets a control hold each batch back, so the ring fills and admission
	   waits as it does behind a slow journal. */
	unsigned long delay_us = 0;
	const char *delay = getenv("CUDAPROF_TEST_DRAIN_DELAY_US");
	if (delay != NULL) delay_us = strtoul(delay, NULL, 10);
#endif
	for (;;) {
#ifdef CUDAPROF_TEST_HARNESS
		while (atomic_load(&test_drain_held)) {
			struct timespec ts = {0, 1000000};
			nanosleep(&ts, NULL);
		}
#endif
		overhead_mutex_lock(&pending_mu, OH_PENDING);
		while (pending_head == pending_tail && !worker_stop) {
			atomic_store(&drain_idle, 1);
			if (args_waiting()) break;
			pthread_cond_wait(&pending_cond, &pending_mu);
		}
		atomic_store(&drain_idle, 0);
		size_t head = pending_head, tail = pending_tail;
		pthread_mutex_unlock(&pending_mu);
		int args = args_waiting();
		if (head == tail && !args) return NULL; /* stopping with nothing left */
#ifdef CUDAPROF_TEST_HARNESS
		/* A drain idle when the hold began is woken by the next record
		   and must not take it. Read after the counts, the hold covers
		   every record they include. */
		if (atomic_load(&test_drain_held)) continue;
#endif
		if (head != tail) {
			size_t n = head - tail;
			if (n > DRAIN_BATCH) n = DRAIN_BATCH;
#ifdef CUDAPROF_TEST_HARNESS
			if (delay_us) {
				struct timespec ts = {(time_t)(delay_us / 1000000), (long)(delay_us % 1000000) * 1000L};
				nanosleep(&ts, NULL);
			}
#endif
			int err = write_batch(pending, pending_capacity, tail, n);
			overhead_mutex_lock(&pending_mu, OH_PENDING);
			pending_tail = tail + n;
			pthread_cond_broadcast(&pending_space_cond);
			pthread_mutex_unlock(&pending_mu);
			if (err != 0) atomic_store(&producer_failed, 1);
		}
		if (args && drain_args() != 0) atomic_store(&producer_failed, 1);
	}
}

/* drain_args writes one batch from the args queue and one of drop records,
   and gives their slots back. A record's parts are published together, so
   a batch that ends between two parts leaves the rest for the next pass,
   never a part missing. */
static int drain_args(void) {
	int err = 0;
	size_t taken = atomic_load(&args_taken), n = atomic_load(&args_published) - taken;
	size_t drops = atomic_load(&drops_taken), dn = atomic_load(&drops_published) - drops;
#ifdef CUDAPROF_TEST_HARNESS
	/* As in drain_worker: a hold read after the counts covers them. */
	if (atomic_load(&test_drain_held)) return 0;
#endif
	if (n > 0) {
		if (n > DRAIN_BATCH) n = DRAIN_BATCH;
		err |= write_batch(args_ring, args_capacity, taken, n);
		atomic_store(&args_taken, taken + n);
	}
	taken = drops;
	n = dn;
	if (n > 0) {
		if (n > ARGS_DROP_BATCH) n = ARGS_DROP_BATCH;
		uint64_t now = now_ns();
		for (size_t i = 0; i < n; i++) {
			struct pending_record *r = &args_drop_batch[i];
			int len = arg_drop_record(r->payload, sizeof(r->payload), &args_drops[(taken + i) % args_capacity]);
			r->kind = KIND_ARGS;
			r->timestamp = now;
			r->length = len > 0 && (size_t)len < sizeof(r->payload) ? (size_t)len : MAX_PAYLOAD + 1;
		}
		atomic_store(&drops_taken, taken + n);
		atomic_fetch_add(&arg_records, n);
		atomic_fetch_add(&offered_count, n);
		count_kind(offered_by_kind, KIND_ARGS, n);
		err |= write_batch(args_drop_batch, ARGS_DROP_BATCH, 0, n);
	}
	return err;
}

#ifdef CUDAPROF_TEST_HARNESS
/* cudaprof_test_wait_drain is a test-control acknowledgement. Unlike a sleep,
   it lets a producer scenario submit its next buffer only after this one has
   reached the journal, keeping the bounded-retention test independent of
   scheduler delays. */
int cudaprof_test_wait_drain(uint64_t records, unsigned timeout_ms) {
	struct timespec deadline;
	if (clock_gettime(CLOCK_REALTIME, &deadline) != 0) return -1;
	deadline.tv_sec += timeout_ms / 1000;
	deadline.tv_nsec += (long)(timeout_ms % 1000) * 1000000L;
	if (deadline.tv_nsec >= 1000000000L) {
		deadline.tv_nsec -= 1000000000L;
		deadline.tv_sec++;
	}

	overhead_mutex_lock(&pending_mu, OH_PENDING);
	while (atomic_load(&drain_records) < records) {
		int err = pthread_cond_timedwait(&pending_space_cond, &pending_mu, &deadline);
		if (err != 0) {
			pthread_mutex_unlock(&pending_mu);
			return -1;
		}
	}
	pthread_mutex_unlock(&pending_mu);
	return 0;
}
#endif

/* emit_window offers one window record. Every count in it is cumulative and
   counted at admission, so the final window, written once callbacks have
   closed, holds the same totals as the finalized record; retained counts are
   left out because the drain may still hold records the window has already
   counted. idle says no activity was offered during the window: a reader can
   then tell a quiet stretch from a gap in the journal. Only the window writer
   and, after it has been joined, finalization call this. */
static void emit_window(int final) {
	uint64_t now = now_ns();
	uint64_t offered = atomic_load(&offered_by_kind[KIND_ACTIVITY]);
	char payload[1024];
	int n = snprintf(payload, sizeof(payload),
		"{\"kind\":\"window\",\"window\":%" PRIu64 ",\"final\":%s,\"idle\":%s,\"start\":%" PRIu64 ",\"end\":%" PRIu64
		",\"activity_offered\":%" PRIu64 ",\"activity_dropped\":%" PRIu64 ",\"api_offered\":%" PRIu64 ",\"api_dropped\":%" PRIu64
		",\"external_offered\":%" PRIu64 ",\"external_dropped\":%" PRIu64 ",\"native_dropped\":%" PRIu64
		",\"api_unreferenced\":{\"runtime\":%" PRIu64 ",\"driver\":%" PRIu64 "}"
		",\"buffers_exhausted\":%" PRIu64 ",\"buffers_high_water\":%" PRIu64
		",\"launch_slots\":{\"capacity\":%u,\"launches\":%" PRIu64 ",\"hits\":%" PRIu64 ",\"overwritten\":%" PRIu64 ",\"unfilled\":%" PRIu64 ",\"exit_misses\":%" PRIu64 "}}",
		++window_seq, final ? "true" : "false", offered == window_last_offered ? "true" : "false", window_start_ns, now,
		offered, atomic_load(&dropped_by_kind[KIND_ACTIVITY]), atomic_load(&offered_by_kind[KIND_API]), atomic_load(&dropped_by_kind[KIND_API]),
		atomic_load(&offered_by_kind[KIND_EXTERNAL]), atomic_load(&dropped_by_kind[KIND_EXTERNAL]), atomic_load(&native_dropped_count),
		atomic_load(&api_unreferenced[API_RUNTIME]), atomic_load(&api_unreferenced[API_DRIVER]),
		atomic_load(&buffers_exhausted), atomic_load(&buffers_high_water),
		(unsigned)LAUNCH_SLOTS, atomic_load(&launch_slot_launches), atomic_load(&launch_slot_hits), atomic_load(&launch_slot_overwritten),
		atomic_load(&launch_slot_unfilled), atomic_load(&launch_slot_exit_misses));
	/* With argument capture on, the launches the args queue had no room
	   for so far, and the bytes they would have carried. */
	if (args_enabled && n > 0 && (size_t)n < sizeof(payload))
		n += snprintf(payload + n - 1, sizeof(payload) - (size_t)n + 1, ",\"args_queue_full\":%" PRIu64 ",\"args_queue_full_bytes\":%" PRIu64 ",\"args_queue_full_unlisted\":%" PRIu64 "}",
			atomic_load(&arg_queue_full), atomic_load(&arg_queue_full_bytes), atomic_load(&arg_queue_unlisted)) - 1;
	/* With all-API callbacks on, the callback records so far and the ones
	   the ring had no room for. */
	if (api_callbacks_enabled && n > 0 && (size_t)n < sizeof(payload))
		n += snprintf(payload + n - 1, sizeof(payload) - (size_t)n + 1, ",\"api_callback_offered\":%" PRIu64 ",\"api_callback_dropped\":%" PRIu64 "}",
			atomic_load(&offered_by_kind[KIND_API_CALLBACK]), atomic_load(&dropped_by_kind[KIND_API_CALLBACK])) - 1;
	window_start_ns = now;
	window_last_offered = offered;
	if (n > 0 && (size_t)n < sizeof(payload)) (void)queue_pending(KIND_WINDOW, now, payload, (size_t)n);
}

/* emit_api_calls offers the per-cbid counts of the API calls whose records
   were not kept, one domain at a time, as cumulative counts. window names the
   window they were taken with, 0 when windows are off; final marks the set
   written once callbacks have closed, whose sums are the finalized record's
   api_calls totals. A domain whose counts outgrow one payload is split into
   parts numbered from 0, the last marked last, so a reader merges every part
   of one (window, final) set. A domain with no counts still gets one empty
   part: an absent set and an empty one are different statements. Only the
   window writer and, after it has been joined, finalization call this. */
static void emit_api_calls(int final) {
	if (api_record_mode != API_RECORDS_REFERENCED) return;
	static const char *const names[2] = {"runtime", "driver"};
	for (int domain = 0; domain < 2; domain++) {
		char payload[MAX_PAYLOAD];
		unsigned part = 0;
		uint32_t cbid = 0;
		do {
			uint64_t now = now_ns();
			int n = snprintf(payload, sizeof(payload), "{\"kind\":\"api_calls\",\"window\":%" PRIu64 ",\"final\":%s,\"domain\":\"%s\",\"part\":%u,\"calls\":{",
				window_seq, final ? "true" : "false", names[domain], part);
			if (n < 0 || (size_t)n >= sizeof(payload)) return;
			int first = 1;
			for (; cbid < API_CBID_LIMIT; cbid++) {
				uint64_t c = atomic_load(&api_calls[domain][cbid]);
				if (c == 0) continue;
				char entry[48];
				int e = snprintf(entry, sizeof(entry), "%s\"%u\":%" PRIu64, first ? "" : ",", (unsigned)cbid, c);
				/* Leave room for the closing },"last":false}. */
				if (e < 0 || (size_t)(n + e) + 32 >= sizeof(payload)) break;
				memcpy(payload + n, entry, (size_t)e);
				n += e;
				first = 0;
			}
			int last = cbid >= API_CBID_LIMIT;
			int t = snprintf(payload + n, sizeof(payload) - (size_t)n, "},\"last\":%s}", last ? "true" : "false");
			if (t < 0 || (size_t)(n + t) >= sizeof(payload)) return;
			(void)queue_pending(KIND_API_CALLS, now, payload, (size_t)(n + t));
			part++;
		} while (cbid < API_CBID_LIMIT);
	}
}

/* Writes a window every window_ms until finalization stops it. It makes no
   CUPTI call; it stops writing once shutdown begins, and finalization joins
   it before writing the final window. */
static void *window_worker(void *arg) {
	(void)arg;
	finalize_writer = 1;
	for (;;) {
		struct timespec deadline;
		if (clock_gettime(CLOCK_REALTIME, &deadline) != 0) return NULL;
		deadline.tv_sec += window_ms / 1000;
		deadline.tv_nsec += (window_ms % 1000) * 1000000L;
		if (deadline.tv_nsec >= 1000000000L) { deadline.tv_nsec -= 1000000000L; deadline.tv_sec++; }
		pthread_mutex_lock(&flush_mu);
		while (!window_stop) {
			if (pthread_cond_timedwait(&flush_cond, &flush_mu, &deadline) == ETIMEDOUT) break;
		}
		int stop = window_stop;
		pthread_mutex_unlock(&flush_mu);
		if (stop) return NULL;
		/* Same ordering rule as the flusher: nothing ahead of the bootstrap
		   and capability records. */
		if (!atomic_load(&journal_ready) || atomic_load(&shutdown_started)) continue;
		emit_window(0);
		emit_api_calls(0);
	}
}

static void stop_window_worker(void) {
	if (!window_started) return;
	pthread_mutex_lock(&flush_mu);
	window_stop = 1;
	pthread_cond_broadcast(&flush_cond);
	pthread_mutex_unlock(&flush_mu);
	if (pthread_join(windower, NULL) != 0) atomic_store(&producer_failed, 1);
	window_started = 0;
}

static void *flush_worker(void *arg);

static void *overhead_flush_worker(void *arg) {
#ifdef CLOCK_THREAD_CPUTIME_ID
	struct timespec start, end;
	int measured = overhead_counters_enabled && clock_gettime(CLOCK_THREAD_CPUTIME_ID, &start) == 0;
#endif
	void *result = flush_worker(arg);
#ifdef CLOCK_THREAD_CPUTIME_ID
	if (measured && clock_gettime(CLOCK_THREAD_CPUTIME_ID, &end) == 0) {
		uint64_t began = (uint64_t)start.tv_sec * 1000000000ull + (uint64_t)start.tv_nsec;
		uint64_t ended = (uint64_t)end.tv_sec * 1000000000ull + (uint64_t)end.tv_nsec;
		atomic_store(&overhead_flush_cpu_ns, ended - began);
		atomic_store(&overhead_flush_cpu_measured, 1);
	}
#endif
	return result;
}

/* Flushes CUPTI every flush_interval_ms until finalization stops it. CUPTI
   delivers the buffers on this thread, so the records take the ordinary
   buffer_completed path and the drain -- a different thread -- keeps emptying
   the ring underneath. A flush is skipped once shutdown has begun: finalize
   owns the ordered CUPTI sequence from that point and a second thread inside
   CUPTI would race it. */
static void *flush_worker(void *arg) {
	(void)arg;
	for (;;) {
		struct timespec deadline;
		if (clock_gettime(CLOCK_REALTIME, &deadline) != 0) return NULL;
		deadline.tv_sec += flush_interval_ms / 1000;
		deadline.tv_nsec += (flush_interval_ms % 1000) * 1000000L;
		if (deadline.tv_nsec >= 1000000000L) { deadline.tv_nsec -= 1000000000L; deadline.tv_sec++; }
		pthread_mutex_lock(&flush_mu);
		while (!flush_stop) {
			if (pthread_cond_timedwait(&flush_cond, &flush_mu, &deadline) == ETIMEDOUT) break;
		}
		int stop = flush_stop;
		pthread_mutex_unlock(&flush_mu);
		if (stop) return NULL;
		if (atomic_load(&shutdown_started)) continue;
		/* The thread is created before the bootstrap and capability records
		   are written, because the capability record reports whether creating
		   it worked. A flush before those two would hand the consumer an
		   activity record ahead of them, and it refuses the whole journal for
		   that. journal_ready is stored once both are down. */
		if (!atomic_load(&journal_ready)) continue;
		if (is_range_gated() &&
		    !atomic_load_explicit(&collecting, memory_order_relaxed) &&
		    !atomic_load_explicit(&range_draining, memory_order_relaxed)) {
#ifdef CUDAPROF_TEST_HARNESS
			atomic_fetch_add(&test_dormant_flush_ticks, 1);
#endif
			continue;
		}
		(void)flush_all(0);
	}
}

/* Stops the interval flusher and waits for it to leave. Finalization calls
   this before its own CUPTI sequence, so that from there on exactly one thread
   is inside CUPTI, and before it stops the drain, because a flush still in
   flight is offering records that the drain has to be alive to accept. */
static void stop_flush_worker(void) {
	if (!flush_started) return;
	pthread_mutex_lock(&flush_mu);
	flush_stop = 1;
	pthread_cond_broadcast(&flush_cond);
	pthread_mutex_unlock(&flush_mu);
	if (pthread_join(flusher, NULL) != 0) atomic_store(&producer_failed, 1);
	flush_started = 0;
}

static const char *cupti_library_path(void) {
	Dl_info info;
	/* dladdr takes an object pointer, which ISO C does not let a function
	   pointer convert to directly. On every ELF platform this producer builds
	   for the two are the same width and the union carries the value without
	   the diagnostic, which keeps the controls buildable under gcc -pedantic
	   as well as clang. */
	union {
		CUptiResult (*fn)(CUpti_ActivityKind);
		void *obj;
	} symbol = {cuptiActivityEnable};
	if (dladdr(symbol.obj, &info) != 0 && info.dli_fname != NULL) return info.dli_fname;
	return "unknown";
}

/* Finalize on request. The exit, SIGTERM and profiler-stop routes all need
   something of the target: a libc exit path, a signal it lets through, a call
   it makes. A serving framework that ends its workers with SIGKILL gives none
   of them, and nothing a process can install survives that signal. So the
   capture is finalized before the kill, by whoever owns the capture:
   CUDAPROF_FINALIZE_REQUEST names a file, and this thread finalizes the
   journal when the file appears. The controller creates it; every process of
   the capture watches the same path, so one request finalizes them all.

   A file rather than a signal because the signals are the target's: SIGUSR1
   and SIGUSR2 are taken in any process running a Python or JVM runtime, and a
   signal reaches one process where the request is for every one. The poll is
   an access(2) every FINALIZE_REQUEST_POLL_NANOS on a thread that touches
   nothing else, and the thread does not exist unless the variable is set.

   The process keeps running after it: finalizing closes collection, not the
   target, exactly as a finalize on cudaProfilerStop does. What the target does
   afterwards is not in the capture, and a SIGKILL after it costs nothing. */
#define FINALIZE_REQUEST_POLL_NANOS 20000000L
static char finalize_request_path[PATH_MAX];
static int finalize_request_armed;
static pthread_t finalize_requester;

static void *finalize_request_worker(void *arg) {
	(void)arg;
	for (;;) {
		struct timespec ts = {0, FINALIZE_REQUEST_POLL_NANOS};
		nanosleep(&ts, NULL);
		/* Another route got there first, or this is a forked child, which
		   stores both flags and has no such thread anyway. */
		if (atomic_load(&finalize_started)) return NULL;
		/* See flush_worker: no record may precede bootstrap and capability. */
		if (!atomic_load(&journal_ready)) continue;
#ifndef CUDAPROF_TEST_IGNORE_FINALIZE_REQUEST
		if (access(finalize_request_path, F_OK) != 0) continue;
#else
		continue;
#endif
		cudaprof_cupti_finalize("controller", 0);
		return NULL;
	}
}

/* Tells the controller this generation's journal is finalized without making
   it decode the journal to find out: an empty finalize.done beside it, written
   after the finalized record is on disk. Only a run that armed the request
   writes one, whichever route finalized it. */
static void publish_finalize_done(void) {
	if (!finalize_request_armed || worker_dir[0] == '\0') return;
	char path[PATH_MAX];
	if (snprintf(path, sizeof(path), "%s/finalize.done", worker_dir) >= (int)sizeof(path)) return;
	int fd = open(path, O_WRONLY | O_CREAT | O_CLOEXEC, 0600);
	if (fd >= 0) (void)close(fd);
}

/* NVTX loads the library NVTX_INJECTION64_PATH names, at the target's first
   NVTX call, and calls its InitializeInjectionNvtx2, or InitializeInjectionNvtx
   for an NVTX older than version 3. The launchers name this agent, so NVTX
   reaches the object LD_PRELOAD or the driver already loaded, and these hand
   NVTX to the libcupti the agent itself loaded, from whatever directory the
   dynamic loader found it in. This is how CUPTI's guide ("Initialization to
   Receive NVTX Callbacks or Activity Records") has a CUPTI-based profiling
   library receive NVTX activity records. No CUPTI header declares the two
   initializers; the guide declares them as here. */
CUptiResult CUPTIAPI cuptiNvtxInitialize(void *pfnGetExportTable);
CUptiResult CUPTIAPI cuptiNvtxInitialize2(void *pfnGetExportTable);

__attribute__((visibility("default"))) int InitializeInjectionNvtx(void *p);
int InitializeInjectionNvtx(void *p) {
	if (ablated[ABLATE_INIT]) return 0;
	return cuptiNvtxInitialize(p) == CUPTI_SUCCESS ? 1 : 0;
}

__attribute__((visibility("default"))) int InitializeInjectionNvtx2(void *p);
int InitializeInjectionNvtx2(void *p) {
	if (ablated[ABLATE_INIT]) return 0;
	return cuptiNvtxInitialize2(p) == CUPTI_SUCCESS ? 1 : 0;
}

/* nvtx_injection_state says what NVTX_INJECTION64_PATH, as the agent was
   started with it, does with the target's NVTX calls: "armed" when it names
   this agent or the libcupti the agent loaded, so ranges reach this CUPTI;
   "unset" when NVTX has nothing to load and every call is a no-op; "other"
   when it names any other file, which then receives them, if anything does,
   apart from this agent. Without it, nvtx_markers says only that marker
   activity was enabled, and reads the same when no range can arrive. */
static const char *nvtx_injection_state(void) {
	const char *v = getenv("NVTX_INJECTION64_PATH");
	if (v == NULL || v[0] == '\0') return "unset";
	char want[PATH_MAX], have[PATH_MAX];
	if (realpath(v, want) == NULL) return "other";
	Dl_info info;
	union {
		int (*fn)(void *);
		void *obj;
	} self = {InitializeInjectionNvtx2};
	if (dladdr(self.obj, &info) != 0 && info.dli_fname != NULL && realpath(info.dli_fname, have) != NULL && strcmp(want, have) == 0) return "armed";
	if (realpath(cupti_library_path(), have) != NULL && strcmp(want, have) == 0) return "armed";
	return "other";
}

static void record_cupti_failure(const char *operation, CUptiResult result) {
	const char *message = "unknown";
	(void)cuptiGetResultString(result, &message);
	char payload[MAX_PAYLOAD];
	int n = snprintf(payload, sizeof(payload), "{\"state\":\"cupti_unavailable\",\"operation\":\"%s\",\"result\":%d,\"message\":\"%s\"}", operation, (int)result, message ? message : "unknown");
	if (n > 0 && (size_t)n < sizeof(payload)) (void)write_record(KIND_FAILURE, now_ns(), payload, (size_t)n);
}

static uint32_t crc32_ieee(const unsigned char *p, size_t n) {
	uint32_t crc = 0xffffffffu;
	while (n--) {
		crc ^= *p++;
		for (int i = 0; i < 8; i++) crc = (crc >> 1) ^ (0xedb88320u & -(crc & 1));
	}
	return ~crc;
}

static void put16(unsigned char *p, uint16_t v) { p[0] = (unsigned char)(v >> 8); p[1] = (unsigned char)v; }
static void put32(unsigned char *p, uint32_t v) { p[0] = (unsigned char)(v >> 24); p[1] = (unsigned char)(v >> 16); p[2] = (unsigned char)(v >> 8); p[3] = (unsigned char)v; }
static void put64(unsigned char *p, uint64_t v) { for (int i = 7; i >= 0; i--) { p[i] = (unsigned char)v; v >>= 8; } }

/* Socket writes are nonblocking, bounded per batch, and never raise SIGPIPE
   in the target. After one failure the stream is unusable: retrying a partial
   frame would corrupt it, and waiting once per later batch would hold exit. */
static ssize_t output_writev(int fd, struct iovec *iov, size_t n, uint64_t deadline) {
	if (!output_is_socket) return writev(fd, iov, (int)n);
	if (atomic_load(&output_failed)) { errno = EPIPE; return -1; }
	struct msghdr msg = {0};
	msg.msg_iov = iov;
	msg.msg_iovlen = n;
	for (;;) {
		if (now_ns() >= deadline) { atomic_store(&output_failed, 1); errno = ETIMEDOUT; return -1; }
		int flags = MSG_DONTWAIT;
#ifdef MSG_NOSIGNAL
		flags |= MSG_NOSIGNAL;
#endif
		ssize_t wrote = sendmsg(fd, &msg, flags);
		if (wrote > 0) return wrote;
		if (wrote < 0 && errno == EINTR) continue;
		if (wrote < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
			uint64_t now = now_ns();
			if (now < deadline) {
				struct pollfd p = {fd, POLLOUT, 0};
				int ms = (int)((deadline - now + 999999) / 1000000);
				int ready = poll(&p, 1, ms);
				if (ready > 0 && (p.revents & POLLOUT)) continue;
				if (ready < 0 && errno == EINTR) continue;
			}
		}
		atomic_store(&output_failed, 1);
		return -1;
	}
}

static int write_all(int fd, const unsigned char *p, size_t n) {
	uint64_t deadline = now_ns() + output_timeout_ns;
	while (n) {
		struct iovec iov = {(void *)(uintptr_t)p, n};
		ssize_t m = output_writev(fd, &iov, 1, deadline);
		if (m > 0) { p += m; n -= (size_t)m; continue; }
		if (m < 0 && errno == EINTR) continue;
		return -1;
	}
	return 0;
}

static int write_all_v(int fd, struct iovec *iov, size_t n) {
	uint64_t deadline = now_ns() + output_timeout_ns;
	while (n) {
		size_t count = n;
#ifdef IOV_MAX
		if (count > IOV_MAX) count = IOV_MAX;
#endif
		ssize_t m = output_writev(fd, iov, count, deadline);
		if (m < 0) { if (errno == EINTR) continue; return -1; }
		if (m == 0) return -1;
		size_t advance = (size_t)m;
		while (n && advance >= iov->iov_len) { advance -= iov->iov_len; iov++; n--; }
		if (n && advance) { iov->iov_base = (char *)iov->iov_base + advance; iov->iov_len -= advance; }
	}
	return 0;
}

/* Serialize n consumer-owned ring slots into one gathered write. The journal
   mutex is held across serialization because the sequence number is part of
   the header and the header checksum covers it; it is one acquisition and one
   syscall for the whole batch. */
static int write_batch(const struct pending_record *ring, size_t capacity, size_t tail, size_t n) {
	if (journal_fd < 0 || n == 0) return -1;
	uint64_t activity = 0;
	uint64_t retained[KIND_COUNT] = {0};
	size_t iov = 0;
	uint64_t began = now_ns();
	overhead_mutex_lock(&journal_mu, OH_JOURNAL);
	/* Read the cumulative drop count under the journal lock, as the
	   single-record path does. Sampling it outside would let a concurrent
	   write_record publish a higher count first and leave this batch
	   reporting a decreasing one, which the decoder rejects. */
	uint64_t dropped = atomic_load(&dropped_count);
	uint64_t locked = diag_enabled ? now_ns() : 0, bytes = 0;
	for (size_t i = 0; i < n; i++) {
		const struct pending_record *r = &ring[(tail + i) % capacity];
		if (r->length > MAX_PAYLOAD) { pthread_mutex_unlock(&journal_mu); return -1; }
		unsigned char *h = batch_headers[i];
		memcpy(h, "CDW1", 4);
		put16(h + 4, 1);
		put16(h + 6, r->kind);
		put32(h + 8, (uint32_t)r->length);
		memcpy(h + 12, session_id, sizeof(session_id));
		put64(h + 28, self_pid);
		put64(h + 36, generation);
		put64(h + 44, sequence++);
		put64(h + 52, dropped);
		put64(h + 60, r->timestamp);
		put32(h + 72, crc32_ieee((const unsigned char *)r->payload, r->length));
		memset(h + 76, 0, WIRE_HEADER - 76);
		put32(h + 68, crc32_ieee(h, 68));
		batch_iov[iov].iov_base = h;
		batch_iov[iov].iov_len = WIRE_HEADER;
		iov++;
		if (r->length) {
			batch_iov[iov].iov_base = (void *)(uintptr_t)r->payload;
			batch_iov[iov].iov_len = r->length;
			iov++;
		}
		bytes += WIRE_HEADER + r->length;
		if (r->kind == KIND_ACTIVITY) activity++;
		if (r->kind < KIND_COUNT) retained[r->kind]++;
	}
	int result = write_all_v(journal_fd, batch_iov, iov);
	if (result == 0) diag_note(DIAG_WRITE, locked, diag_enabled ? now_ns() : 0, bytes, (uint32_t)n);
	pthread_mutex_unlock(&journal_mu);
	if (result != 0) { atomic_store(&producer_failed, 1); return -1; }
	uint64_t wrote = now_ns() - began;
	atomic_fetch_add(&drain_write_nanos, wrote);
	uint64_t slowest = atomic_load(&drain_write_max_nanos);
	while (wrote > slowest && !atomic_compare_exchange_weak(&drain_write_max_nanos, &slowest, wrote)) { }
	atomic_fetch_add(&drain_batches, 1);
	atomic_fetch_add(&drain_records, (uint64_t)n);
	uint64_t observed = atomic_load(&drain_max_batch);
	while (n > observed && !atomic_compare_exchange_weak(&drain_max_batch, &observed, (uint64_t)n)) { }
	if (activity) atomic_fetch_add(&activity_count, activity);
	/* Published only after the batch reached the journal, so retained means
	   written rather than merely drained. */
	for (uint16_t kind = 0; kind < KIND_COUNT; kind++) if (retained[kind]) count_kind(retained_by_kind, kind, retained[kind]);
	return 0;
}

static int write_record(uint16_t kind, uint64_t timestamp, const char *payload, size_t payload_len) {
	if (journal_fd < 0 || payload_len > MAX_PAYLOAD) return -1;
	unsigned char frame[WIRE_HEADER + MAX_PAYLOAD];
	/* Only WIRE_HEADER + payload_len bytes are written. Every header byte
	   below 76 is assigned before the write, so bytes 76-79 are the only
	   padding that needs zeroing; the rest of the buffer never reaches the
	   journal. Zeroing the whole frame costs 4176 bytes per record in the
	   drain path. */
	memset(frame + 76, 0, WIRE_HEADER - 76);
	memcpy(frame, "CDW1", 4);
	put16(frame + 4, 1);
	put16(frame + 6, kind);
	put32(frame + 8, (uint32_t)payload_len);
	memcpy(frame + 12, session_id, sizeof(session_id));
	put64(frame + 28, self_pid);
	put64(frame + 36, generation);
	put64(frame + 60, timestamp);
	memcpy(frame + WIRE_HEADER, payload, payload_len);
	put32(frame + 68, crc32_ieee(frame, 68));
	put32(frame + 72, crc32_ieee(frame + WIRE_HEADER, payload_len));
	overhead_mutex_lock(&journal_mu, OH_JOURNAL);
	uint64_t locked = diag_enabled ? now_ns() : 0;
	put64(frame + 44, sequence++);
	put64(frame + 52, atomic_load(&dropped_count));
	/* Recompute the header checksum after assigning serialized fields. */
	put32(frame + 68, crc32_ieee(frame, 68));
	int result = write_all(journal_fd, frame, WIRE_HEADER + payload_len);
	if (result == 0) diag_note(DIAG_WRITE_RECORD, locked, diag_enabled ? now_ns() : 0, WIRE_HEADER + payload_len, 1);
	pthread_mutex_unlock(&journal_mu);
	if (result != 0) atomic_store(&producer_failed, 1);
	return result;
}

static uint64_t now_ns(void) {
	struct timespec ts;
	if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
	return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

/* The timestamp source handed to CUPTI. It must be now_ns itself and not
   merely another monotonic reading: the point of the callback is that a
   record's CUPTI timestamp and the record header this agent stamps around it
   come from one clock, and any second source reintroduces the offset the
   callback exists to remove. CUPTI calls this from its own threads and, for
   GPU-side activities, during post-processing while it interpolates device
   timestamps into the CPU base. It is safe in both: clock_gettime is
   reentrant and this function takes no lock, allocates nothing and writes no
   journal. */
static uint64_t CUPTIAPI cupti_timestamp(void) {
	return now_ns();
}

static int parse_session(const char *s) {
	if (s == NULL || strlen(s) != 32) return -1;
	for (size_t i = 0; i < sizeof(session_id); i++) {
		unsigned int x;
		if (sscanf(s + i * 2, "%2x", &x) != 1) return -1;
		session_id[i] = (unsigned char)x;
	}
	return 0;
}

static void write_handshake(void) {
	if (worker_dir[0] == '\0' || journal_fd < 0) return;
	char path[PATH_MAX];
	if (snprintf(path, sizeof(path), "%s/handshake.json", worker_dir) >= (int)sizeof(path)) return;
	char receipt[256];
	int n = snprintf(receipt, sizeof(receipt), "{\"protocol\":1,\"session\":\"%s\",\"process\":%" PRIu64 ",\"generation\":%" PRIu64 ",\"transport_ready\":true}\n",
		getenv("CUDAPROF_SESSION"), (uint64_t)getpid(), generation);
	if (n < 0 || (size_t)n >= sizeof(receipt)) return;
	int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0666);
	if (fd < 0) return;
	(void)write_all(fd, (const unsigned char *)receipt, (size_t)n);
	(void)close(fd);
}

/* Module capture. CUPTI's resource callback hands over the cubin the driver
   loaded, which is the only place device code is available to an
   out-of-process profiler: the workload compiles or embeds its kernels and the
   driver loads them, and nothing in the activity stream says what the code was.

   This is deliberately outside the capture-range gate. Modules are
   instantiated during warm-up, before a target opens its profiler range, so
   collecting them the way activity collection is collected -- off at
   bootstrap, on at cuProfilerStart -- would miss exactly the workloads that
   build their code early, and would miss them silently. A module is a fact
   about the process, not about the range.

   Images are written beside the journal rather than through it. The journal is
   a bounded ring of small fixed records sized for activity; a multi-megabyte
   cubin pushed through it would evict real records and read downstream as
   missing kernels. The record carries the file name, so the journal stays the
   index and the bytes stay out of it. */
#define MODULE_SEEN_MAX 256

static pthread_mutex_t module_mu = PTHREAD_MUTEX_INITIALIZER;
static int modules_enabled;
static unsigned module_seq;
static unsigned module_omitted;
static uint64_t module_total_bytes;
static uint64_t module_file_limit = 16ull * 1024 * 1024;
static uint64_t module_total_limit = 128ull * 1024 * 1024;
static struct {
	uint32_t id;
	char image[65];
	char ptx[65];
} module_seen[MODULE_SEEN_MAX];
static unsigned module_seen_count;
/* module_unchecked counts the loads that arrived once module_seen was full.
   Each was written without a duplicate check, so a capture past the bound
   may hold one image several times; the count is what says so. */
static unsigned module_unchecked;

/* env_bytes reads a byte budget from the environment, keeping the default when
   the variable is absent or does not parse. A budget that silently became zero
   would omit every module and leave a capture indistinguishable from a target
   that loaded none. */
static uint64_t env_bytes(const char *name, uint64_t fallback) {
	const char *v = getenv(name);
	if (v == NULL || *v == '\0') return fallback;
	char *end = NULL;
	unsigned long long n = strtoull(v, &end, 10);
	if (end == v || *end != '\0' || n == 0) return fallback;
	return (uint64_t)n;
}

/* module_first_load reports whether this module ID and code identity have not been written
   yet, recording it when it has not. A module loaded once per context arrives
   once per load with identical bytes, and writing every copy would multiply
   the capture by the context count for nothing. Past the table's bound every
   load counts as new: writing a duplicate costs size, where refusing a
   distinct module would cost correctness. *unchecked is set for such a load,
   so its record can say it may repeat an earlier one. */
static int module_first_load(uint32_t id, const char *image, const char *ptx, int *unchecked) {
	*unchecked = 0;
	for (unsigned i = 0; i < module_seen_count; i++)
		if (module_seen[i].id == id && strcmp(module_seen[i].image, image) == 0 && strcmp(module_seen[i].ptx, ptx) == 0) return 0;
	if (module_seen_count < MODULE_SEEN_MAX) {
		module_seen[module_seen_count].id = id;
		memcpy(module_seen[module_seen_count].image, image, 65);
		memcpy(module_seen[module_seen_count].ptx, ptx, 65);
		module_seen_count++;
	} else {
		*unchecked = 1;
		module_unchecked++;
	}
	return 1;
}

/* sha256_hex writes the SHA-256 of p[0:n] to out as 64 lowercase hex digits
   and a NUL. It is the module's identity: the driver's module id is reused
   across processes and a CRC is a sampling key, but a digest is what names
   the same image in another capture, in a build's output, or in a receipt. */
static void sha256_hex(const unsigned char *p, size_t n, char out[65]) {
	static const uint32_t k[64] = {
		0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
		0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
		0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
		0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
		0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
		0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
		0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
		0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
	};
	uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
	unsigned char tail[128];
	/* The message is processed in place up to its last whole block; the rest,
	   the 0x80 marker and the bit length go through tail, which holds one
	   block or two when fewer than 9 bytes of the last one are free. */
	size_t whole = n - n % 64, rest = n - whole;
	size_t tailn = rest < 56 ? 64 : 128;
	memset(tail, 0, sizeof tail);
	memcpy(tail, p + whole, rest);
	tail[rest] = 0x80;
	uint64_t bits = (uint64_t)n * 8;
	for (int i = 0; i < 8; i++) tail[tailn - 1 - i] = (unsigned char)(bits >> (8 * i));
	for (size_t off = 0; off < whole + tailn; off += 64) {
		const unsigned char *b = off < whole ? p + off : tail + (off - whole);
		uint32_t w[64];
		for (int i = 0; i < 16; i++)
			w[i] = (uint32_t)b[4 * i] << 24 | (uint32_t)b[4 * i + 1] << 16 | (uint32_t)b[4 * i + 2] << 8 | b[4 * i + 3];
		for (int i = 16; i < 64; i++) {
			uint32_t s0 = (w[i - 15] >> 7 | w[i - 15] << 25) ^ (w[i - 15] >> 18 | w[i - 15] << 14) ^ (w[i - 15] >> 3);
			uint32_t s1 = (w[i - 2] >> 17 | w[i - 2] << 15) ^ (w[i - 2] >> 19 | w[i - 2] << 13) ^ (w[i - 2] >> 10);
			w[i] = w[i - 16] + s0 + w[i - 7] + s1;
		}
		uint32_t a = h[0], bb = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
		for (int i = 0; i < 64; i++) {
			uint32_t s1 = (e >> 6 | e << 26) ^ (e >> 11 | e << 21) ^ (e >> 25 | e << 7);
			uint32_t t1 = hh + s1 + ((e & f) ^ (~e & g)) + k[i] + w[i];
			uint32_t s0 = (a >> 2 | a << 30) ^ (a >> 13 | a << 19) ^ (a >> 22 | a << 10);
			uint32_t t2 = s0 + ((a & bb) ^ (a & c) ^ (bb & c));
			hh = g; g = f; f = e; e = d + t1; d = c; c = bb; bb = a; a = t1 + t2;
		}
		h[0] += a; h[1] += bb; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
	}
	static const char hex[] = "0123456789abcdef";
	for (int i = 0; i < 32; i++) {
		unsigned char v = (unsigned char)(h[i / 4] >> (24 - 8 * (i % 4)));
		out[2 * i] = hex[v >> 4];
		out[2 * i + 1] = hex[v & 15];
	}
	out[64] = '\0';
}

/* Attribute a module to the first frame outside the CUDA driver after
   traversing the driver's resource callback frames. */
#ifdef __linux__
struct module_caller {
	int in_driver;
	char *name;
	size_t capacity;
};

static _Unwind_Reason_Code module_caller_frame(struct _Unwind_Context *frame, void *arg) {
	struct module_caller *caller = arg;
	uintptr_t pc = _Unwind_GetIP(frame);
	Dl_info info;
	if (pc == 0 || dladdr((void *)(pc - 1), &info) == 0 || info.dli_fname == NULL) return _URC_NO_REASON;
	const char *name = strrchr(info.dli_fname, '/');
	name = name == NULL ? info.dli_fname : name + 1;
	if (strncmp(name, "libcuda.so", sizeof("libcuda.so") - 1) == 0) {
		caller->in_driver = 1;
		return _URC_NO_REASON;
	}
	if (!caller->in_driver || strncmp(name, "libcupti.so", sizeof("libcupti.so") - 1) == 0) return _URC_NO_REASON;
	size_t n = strlen(name);
	if (n >= caller->capacity) return _URC_END_OF_STACK;
	/* Restrict the JSON field to ordinary ELF basenames. */
	for (size_t i = 0; i < n; i++) {
		unsigned char c = (unsigned char)name[i];
		if (!(c >= 'A' && c <= 'Z') && !(c >= 'a' && c <= 'z') && !(c >= '0' && c <= '9') &&
		    c != '-' && c != '.' && c != '_' && c != '+') return _URC_END_OF_STACK;
	}
	memcpy(caller->name, name, n + 1);
	return _URC_END_OF_STACK;
}
#endif

/* One driver load can issue several resource notifications. Retain the PTX
   digest until the corresponding load exits; a missed read leaves it empty. */
static _Thread_local char loading_ptx_digest[65];

static void note_module_load_ptx(const void *image) {
	loading_ptx_digest[0] = '\0';
#ifdef __linux__
	if (image == NULL) return;
	const size_t limit = 16u * 1024u * 1024u;
	unsigned char first[4096];
	struct iovec local = {first, sizeof(first)};
	struct iovec remote = {(void *)image, sizeof(first)};
	ssize_t n = process_vm_readv(getpid(), &local, 1, &remote, 1, 0);
	if (n <= 0) return;
	const unsigned char *nul = memchr(first, 0, (size_t)n);
	size_t size = nul == NULL ? (size_t)n : (size_t)(nul - first);
	/* ELF and fatbin inputs are binary, not NUL-terminated PTX. */
	for (size_t i = 0; i < size; i++) {
		if (first[i] < ' ' && first[i] != '\n' && first[i] != '\r' && first[i] != '\t') return;
	}
	if (memmem(first, size, ".version ", 9) == NULL || memmem(first, size, ".target ", 8) == NULL) return;
	if (nul != NULL) {
		sha256_hex(first, size, loading_ptx_digest);
		return;
	}
	unsigned char *buf = malloc(limit);
	if (buf == NULL) return;
	memcpy(buf, first, size);
	while (size < limit && (uintptr_t)image <= UINTPTR_MAX - size) {
		size_t chunk = limit - size;
		if (chunk > sizeof(first)) chunk = sizeof(first);
		local = (struct iovec){buf + size, chunk};
		remote = (struct iovec){(void *)((uintptr_t)image + size), chunk};
		n = process_vm_readv(getpid(), &local, 1, &remote, 1, 0);
		if (n <= 0) break;
		nul = memchr(buf + size, 0, (size_t)n);
		if (nul != NULL) {
			sha256_hex(buf, (size_t)(nul - buf), loading_ptx_digest);
			break;
		}
		size += (size_t)n;
	}
	free(buf);
#else
	(void)image;
#endif
}

/* write_module writes one cubin beside the journal and records what happened to
   it. A module the budget refuses is recorded with its size rather than
   dropped: "the target loaded no such module" and "the agent declined to keep
   one this large" are different facts, and silence reads as the first. */
static void write_module(uint32_t module_id, const char *cubin, size_t size) {
	if (worker_dir[0] == '\0' || journal_fd < 0 || cubin == NULL || size == 0) return;
	const char *reason = "";
	int omit = 0, unchecked;
	unsigned seq;
	/* Name every observed image, even when the storage budget omits it. */
	char digest[65];
	sha256_hex((const unsigned char *)cubin, size, digest);
	pthread_mutex_lock(&module_mu);
	if (!module_first_load(module_id, digest, loading_ptx_digest, &unchecked)) { pthread_mutex_unlock(&module_mu); return; }
	if ((uint64_t)size > module_file_limit) { omit = 1; reason = "over per-module budget"; }
	else if (module_total_bytes + (uint64_t)size > module_total_limit) { omit = 1; reason = "over total module budget"; }
	seq = module_seq++;
	if (omit) module_omitted++;
	else module_total_bytes += (uint64_t)size;
	pthread_mutex_unlock(&module_mu);

	char name[64];
	if (snprintf(name, sizeof(name), "module-%04u-id%" PRIu32 ".cubin", seq, module_id) >= (int)sizeof(name)) return;
	if (!omit) {
		char dir[PATH_MAX], path[PATH_MAX];
		if (snprintf(dir, sizeof(dir), "%s/modules", worker_dir) >= (int)sizeof(dir)) return;
		if (mkdir(dir, 0700) != 0 && errno != EEXIST) { omit = 1; reason = "module directory unavailable"; }
		else if (snprintf(path, sizeof(path), "%s/%s", dir, name) >= (int)sizeof(path)) return;
		else {
			uint64_t began = diag_enabled ? now_ns() : 0;
			int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
			if (fd < 0) { omit = 1; reason = "module file unavailable"; }
			else {
				size_t off = 0;
				while (off < size) {
					ssize_t w = write(fd, cubin + off, size - off);
					if (w <= 0) { omit = 1; reason = "module write failed"; break; }
					off += (size_t)w;
				}
				if (close(fd) != 0 && !omit) { omit = 1; reason = "module close failed"; }
				diag_note(DIAG_MODULE_FILE, began, diag_enabled ? now_ns() : 0, off, 1);
			}
		}
		/* The budget counted these bytes before the write was attempted. An
		   I/O failure has to give them back, or a run that cannot write at all
		   reports a total it never stored. */
		if (omit) {
			pthread_mutex_lock(&module_mu);
			module_total_bytes -= (uint64_t)size;
			module_omitted++;
			pthread_mutex_unlock(&module_mu);
		}
	}
	/* The field names are module-prefixed because the consumer decodes every
	   record kind into one flat structure: an unprefixed "retained" or "size"
	   would land on a field another kind already owns, and a type that
	   disagrees fails the whole journal rather than this record. */
	char library[256] = "";
#ifdef __linux__
	struct module_caller caller = {0, library, sizeof(library)};
	_Unwind_Backtrace(module_caller_frame, &caller);
#endif
	char payload[MAX_PAYLOAD];
	int n = snprintf(payload, sizeof(payload),
		"{\"kind\":\"module\",\"module_id\":%" PRIu32 ",\"module_size\":%zu,\"module_file\":\"%s\",\"module_stored\":%s,\"module_reason\":\"%s\",\"module_unchecked\":%s,\"module_sha256\":\"%s\",\"module_loading_library\":\"%s\",\"module_ptx_sha256\":\"%s\"}",
		module_id, size, omit ? "" : name, omit ? "false" : "true", reason, unchecked ? "true" : "false", digest, library, loading_ptx_digest);
	if (n > 0 && (size_t)n < sizeof(payload)) (void)write_record(KIND_MODULE, now_ns(), payload, (size_t)n);
}

/* Which module a kernel came from. A CUPTI kernel activity record names the
   kernel and nothing else: two modules holding a kernel of the same name --
   a default and a fast-math build of one graph, say -- produce records a
   consumer cannot tell apart, so `cudaprof lines` has no way to charge a
   sample to the build that ran.

   The driver does say, in pieces, and the pieces arrive on the thread that
   loads the code. CUPTI's module-loaded resource callback fires inside the
   load call with the module id; the load's own exit callback hands back the
   CUmodule that id belongs to; cuModuleGetFunction pairs a CUfunction with
   that module; and a launch callback names the CUfunction alongside the
   correlation id the kernel record will carry. Following that chain leaves a
   correlation-to-module answer waiting by the time the activity record is
   decoded.

   A target that launches through the CUDA runtime's own loader never calls
   cuModuleGetFunction; its kernels are placed by resolve_function_module
   below, and one that cannot be placed keeps a zero module id, which the
   consumer reads as unknown rather than as module zero. The tables are
   split only for a capture that holds more than one module, so the cost of
   not knowing is the same note the consumer printed before any of this. */
#define MODULE_HANDLE_SLOTS 256
#define FUNCTION_HANDLE_SLOTS 1024

static pthread_mutex_t handle_mu = PTHREAD_MUTEX_INITIALIZER;
/* Images are CUmodule and CUlibrary handles; code is CUfunction and CUkernel
   handles and the host stubs the runtime launches by. The driver accepts a
   CUkernel wherever it takes a CUfunction, so a launch looks both up in one
   table. Handles are opaque and only ever compared, never dereferenced. */
static struct { const void *handle; uint32_t id; } module_handles[MODULE_HANDLE_SLOTS];
static int module_handle_count;
/* A function entry's id is the module, which is a fact about the handle
   whichever API launched it. failed is the domains (DOMAIN_BIT) whose
   resolution of the handle failed: a runtime launch and a driver launch ask
   different questions of it, so one's failure says nothing of the other's. */
static struct { const void *handle; uint32_t id; uint8_t failed; } function_handles[FUNCTION_HANDLE_SLOTS];
#define FUNCTION_HANDLE_INDEX_SLOTS (2u * FUNCTION_HANDLE_SLOTS)
static unsigned function_handle_index[FUNCTION_HANDLE_INDEX_SLOTS];
#define DOMAIN_BIT(runtime) ((uint8_t)(1u << ((runtime) != 0)))
static int function_handle_count;

/* Called with handle_mu held. At most half the buckets can be occupied. */
static unsigned *function_handle_slot_locked(const void *fn) {
	uint64_t key = (uint64_t)(uintptr_t)fn;
	uint64_t hash = (key ^ (key >> 32)) * UINT64_C(0x9e3779b97f4a7c15);
	unsigned i = (unsigned)((hash ^ (hash >> 32)) % FUNCTION_HANDLE_INDEX_SLOTS);
	while (function_handle_index[i] != 0 &&
	       function_handles[function_handle_index[i] - 1].handle != fn) {
		if (++i == FUNCTION_HANDLE_INDEX_SLOTS) i = 0;
	}
	return &function_handle_index[i];
}
/* Correlation ids rise monotonically, so the slot is the id itself modulo the
   table size. A launch whose slot is taken before its record is decoded is
   one the reader loses the module of, and the counters below say how many:
   without them that loss reads exactly like a kernel that named no module.

   A slot is one 64-bit word, the correlation id above the module id, so a
   reader never pairs one launch's id with another's module. Two launching
   threads can reach the same slot, and a writer stores only over an older
   correlation, so the slot ends holding the newest launch whatever order the
   threads ran in; that is what makes the overwrite count a function of the
   ids alone. */
static _Atomic uint64_t launch_slots[LAUNCH_SLOTS];
/* The module id of a load running on this thread, published by the resource
   callback and taken by the exit callback of the call it fired inside. The
   driver loads lazily, so that call can be a library load, a function lookup
   or a launch; every tracked call clears it on entry, so an id published
   inside an untracked call is never charged to a later one. */
static _Thread_local uint32_t loading_module_id;

static uint32_t take_loaded_module(void) {
	uint32_t id = loading_module_id;
	loading_module_id = 0;
	return id;
}

static void bind_module_handle(const void *handle, uint32_t id) {
	if (handle == NULL || id == 0) return;
	pthread_mutex_lock(&handle_mu);
	for (int i = 0; i < module_handle_count; i++) {
		if (module_handles[i].handle == handle) { module_handles[i].id = id; pthread_mutex_unlock(&handle_mu); return; }
	}
	if (module_handle_count < MODULE_HANDLE_SLOTS) {
		module_handles[module_handle_count].handle = handle;
		module_handles[module_handle_count].id = id;
		module_handle_count++;
	}
	pthread_mutex_unlock(&handle_mu);
}

/* bind_function_handle records that code came from the image with handle, or
   from module id when the image is not known; id wins when both are given,
   because it is what the driver just loaded for this very call. */
static void bind_function_handle(const void *fn, const void *handle, uint32_t id) {
	if (fn == NULL) return;
	pthread_mutex_lock(&handle_mu);
	for (int i = 0; id == 0 && handle != NULL && i < module_handle_count; i++) {
		if (module_handles[i].handle == handle) id = module_handles[i].id;
	}
	if (id != 0) {
		unsigned *slot = function_handle_slot_locked(fn);
		if (*slot != 0) {
			function_handles[*slot - 1].id = id;
		} else if (function_handle_count < FUNCTION_HANDLE_SLOTS) {
			function_handles[function_handle_count].handle = fn;
			function_handles[function_handle_count].id = id;
			function_handles[function_handle_count].failed = 0;
			*slot = (unsigned)function_handle_count + 1u;
			function_handle_count++;
		}
	}
	pthread_mutex_unlock(&handle_mu);
}

/* function_module returns the module id bound to fn, or zero. */
static uint32_t function_module(const void *fn) {
	if (fn == NULL) return 0;
	uint32_t id = 0;
	pthread_mutex_lock(&handle_mu);
	unsigned slot = *function_handle_slot_locked(fn);
	if (slot != 0) id = function_handles[slot - 1].id;
	pthread_mutex_unlock(&handle_mu);
	return id;
}

/* function_known reports whether a launch in the given domain has nothing
   left to ask about fn: its module is bound, or that domain's resolution of
   it already failed and is not to be repeated. */
static int function_known(const void *fn, int runtime) {
	if (fn == NULL) return 0;
	int known = 0;
	pthread_mutex_lock(&handle_mu);
	unsigned slot = *function_handle_slot_locked(fn);
	if (slot != 0) {
		known = function_handles[slot - 1].id != 0 || (function_handles[slot - 1].failed & DOMAIN_BIT(runtime)) != 0;
	}
	pthread_mutex_unlock(&handle_mu);
	return known;
}

/* Code the chain above never bound. The driver loads lazily by default
   (CUDA_MODULE_LOADING=LAZY): a module loads inside the first launch of any
   of its kernels, so the load is charged to that kernel alone, and every
   other kernel of the module reaches its first launch with nothing in the
   table. The runtime makes that the common case, since its own loads and
   lookups raise no callback the agent sees.

   Such a handle is resolved once, at the exit of the launch that missed,
   by asking the driver which image holds it: cuKernelGetLibrary for a
   CUkernel, cuFuncGetModule for a CUfunction, and for a runtime host stub
   first cudaGetFuncBySymbol, from the runtime the stub was registered with,
   to get its CUfunction. A runtime launch can name a CUkernel as well as a
   stub, and runtime_handle says which before either question is asked. The image handle is then looked up among the ones
   the load chain bound, so the answer is the driver's and never a name
   match. A launch that loaded a module binds that module's handle the same
   way (a seed), which is what lets the rest of its kernels resolve.

   Every outcome is counted. A failed resolution is remembered, so a handle
   costs at most one attempt per domain, and its kernels carry no module id,
   which the counters below keep from reading as a kernel that named none. The calls
   made here are ordinary API calls: CUPTI records them like any other, and
   the callbacks they raise on this thread are ignored. */
enum {
	RESOLVE_OK,
	RESOLVE_NO_DRIVER,      /* the driver entry points are not there */
	RESOLVE_NO_RUNTIME,     /* no cudaGetFuncBySymbol for the stub's runtime */
	RESOLVE_RUNTIME_ERROR,  /* the runtime refused the stub */
	RESOLVE_DRIVER_ERROR,   /* the driver named no image for the handle */
	RESOLVE_UNKNOWN_MODULE, /* it named one whose load the agent never bound */
	RESOLVE_TABLE_FULL,     /* the function table had no room for the answer */
	RESOLVE_UNCLASSIFIED,   /* a runtime launch's handle that is neither a stub nor a CUkernel */
	RESOLVE_REASONS
};
static const char *const resolve_reason_names[RESOLVE_REASONS] = {
	"resolved", "no_driver", "no_runtime", "runtime_error", "driver_error", "unknown_module", "table_full", "unclassified",
};
static _Atomic uint64_t resolve_attempts;
static _Atomic uint64_t resolve_outcomes[RESOLVE_REASONS];
static _Atomic uint64_t resolve_seeded;
static _Atomic uint64_t resolve_seed_failed;
static _Thread_local int resolving;

typedef CUresult (*func_get_module_fn)(CUmodule *, CUfunction);
typedef CUresult (*kernel_get_library_fn)(CUlibrary *, CUkernel);
typedef CUresult (*library_get_module_fn)(CUmodule *, CUlibrary);
/* cudaGetFuncBySymbol; cudaError_t is an enum whose success value is 0. */
typedef int (*func_by_symbol_fn)(CUfunction *, const void *);

static pthread_once_t driver_entries_once = PTHREAD_ONCE_INIT;
static func_get_module_fn fn_func_get_module;
static kernel_get_library_fn fn_kernel_get_library;
static library_get_module_fn fn_library_get_module;

static void *driver_symbol(const char *name) {
	void *p = dlsym(RTLD_DEFAULT, name);
	if (p == NULL) {
		void *h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
		if (h != NULL) {
			p = dlsym(h, name);
			dlclose(h);
		}
	}
	return p;
}

static void load_driver_entries(void) {
	*(void **)(&fn_func_get_module) = driver_symbol("cuFuncGetModule");
	*(void **)(&fn_kernel_get_library) = driver_symbol("cuKernelGetLibrary");
	*(void **)(&fn_library_get_module) = driver_symbol("cuLibraryGetModule");
}

/* The runtime a stub belongs to is the one in the stub's own object or among
   its dependencies: a process can hold several (a static runtime in the
   executable, a shared one behind a Python extension), and only the one that
   registered the stub can answer for it. The answer is kept per object. */
#define RUNTIME_OBJECTS 32
static struct { const void *base; func_by_symbol_fn fn; } runtime_objects[RUNTIME_OBJECTS];
static int runtime_object_count;
static pthread_mutex_t runtime_mu = PTHREAD_MUTEX_INITIALIZER;

#ifdef __linux__
struct stub_object {
	uintptr_t addr;
	uintptr_t base;
	const char *name;
	int found;
};

static int find_stub_object(struct dl_phdr_info *info, size_t size, void *arg) {
	(void)size;
	struct stub_object *s = arg;
	for (int i = 0; i < info->dlpi_phnum; i++) {
		const ElfW(Phdr) *ph = &info->dlpi_phdr[i];
		uintptr_t lo = (uintptr_t)(info->dlpi_addr + ph->p_vaddr);
		if (ph->p_type != PT_LOAD || s->addr < lo || s->addr - lo >= ph->p_memsz) continue;
		s->base = (uintptr_t)info->dlpi_addr;
		s->name = info->dlpi_name;
		s->found = 1;
		return 1;
	}
	return 0;
}

/* symtab_function finds a function by name in the static symbol table of the
   ELF file at path, loaded at base. A runtime linked statically into an
   executable exports nothing to dlsym, but the executable's own symbol table
   still names it, unless the file was stripped. */
static void *symtab_function(const char *path, uintptr_t base, const char *want) {
	int fd = open(path, O_RDONLY | O_CLOEXEC);
	if (fd < 0) return NULL;
	struct stat st;
	if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(ElfW(Ehdr))) { close(fd); return NULL; }
	size_t size = (size_t)st.st_size;
	const unsigned char *m = mmap(NULL, size, PROT_READ, MAP_PRIVATE, fd, 0);
	close(fd);
	if (m == MAP_FAILED) return NULL;
	void *found = NULL;
	const ElfW(Ehdr) *eh = (const void *)m;
	size_t wantlen = strlen(want);
	if (memcmp(eh->e_ident, ELFMAG, SELFMAG) == 0 && eh->e_shentsize == sizeof(ElfW(Shdr)) &&
		eh->e_shoff < size && eh->e_shnum <= (size - eh->e_shoff) / sizeof(ElfW(Shdr))) {
		const ElfW(Shdr) *sh = (const void *)(m + eh->e_shoff);
		for (unsigned i = 0; i < eh->e_shnum && found == NULL; i++) {
			if (sh[i].sh_type != SHT_SYMTAB || sh[i].sh_entsize != sizeof(ElfW(Sym)) || sh[i].sh_link >= eh->e_shnum) continue;
			const ElfW(Shdr) *str = &sh[sh[i].sh_link];
			if (sh[i].sh_offset > size || sh[i].sh_size > size - sh[i].sh_offset ||
				str->sh_offset > size || str->sh_size > size - str->sh_offset) continue;
			const ElfW(Sym) *sym = (const void *)(m + sh[i].sh_offset);
			const char *names = (const char *)(m + str->sh_offset);
			for (size_t j = 0; j < sh[i].sh_size / sizeof(ElfW(Sym)); j++) {
				if (ELF64_ST_TYPE(sym[j].st_info) != STT_FUNC || sym[j].st_shndx == SHN_UNDEF || sym[j].st_value == 0) continue;
				if (sym[j].st_name >= str->sh_size || str->sh_size - sym[j].st_name <= wantlen) continue;
				if (memcmp(names + sym[j].st_name, want, wantlen + 1) != 0) continue;
				found = (void *)((eh->e_type == ET_DYN ? base : 0) + (uintptr_t)sym[j].st_value);
				break;
			}
		}
	}
	munmap((void *)m, size);
	return found;
}
#endif

/* code_object finds the loaded object one of whose mapped segments holds
   addr, and reports whether there is one. The executable is the object with
   no path. */
static int code_object(const void *addr, const void **base, const char **path) {
#ifdef __linux__
	struct stub_object so = {(uintptr_t)addr, 0, NULL, 0};
	(void)dl_iterate_phdr(find_stub_object, &so);
	if (!so.found) return 0;
	*base = (const void *)so.base;
	*path = so.name != NULL && so.name[0] != '\0' ? so.name : NULL;
#else
	Dl_info info;
	if (dladdr(addr, &info) == 0) return 0;
	*base = info.dli_fbase;
	*path = info.dli_fname;
#endif
	return 1;
}

/* A runtime launch names its kernel by one of two kinds of handle: a host
   stub, the address of a function in a loaded object, or a cudaKernel_t,
   which is a CUkernel the driver allocated. nvcc 13 compiles <<<>>> to the
   second: its __cudaLaunch gets the kernel once with __cudaGetKernel and
   passes that to cudaLaunchKernel. Only a stub lies inside a loaded object,
   so that is how the two are told apart, before either is handed to a call
   that takes only one of them. */
enum { RUNTIME_STUB, RUNTIME_KERNEL, RUNTIME_UNCLASSIFIED };

/* runtime_handle classifies the handle a runtime launch named. A handle
   outside every loaded object is a CUkernel only if the driver says so, and
   then *lib is its library. */
static int runtime_handle(const void *handle, CUlibrary *lib) {
	const void *base;
	const char *path;
	*lib = NULL;
	if (code_object(handle, &base, &path)) return RUNTIME_STUB;
	if (fn_kernel_get_library != NULL && fn_kernel_get_library(lib, (CUkernel)(uintptr_t)handle) == CUDA_SUCCESS && *lib != NULL) return RUNTIME_KERNEL;
	*lib = NULL;
	return RUNTIME_UNCLASSIFIED;
}

/* stub_runtime returns the cudaGetFuncBySymbol that answers for stub, or NULL
   when its object has none the agent can reach. */
static func_by_symbol_fn stub_runtime(const void *stub) {
	const void *base = NULL;
	const char *path = NULL;
	if (!code_object(stub, &base, &path)) return NULL;
	func_by_symbol_fn fn = NULL;
	pthread_mutex_lock(&runtime_mu);
	for (int i = 0; i < runtime_object_count; i++) {
		if (runtime_objects[i].base == base) { fn = runtime_objects[i].fn; pthread_mutex_unlock(&runtime_mu); return fn; }
	}
	pthread_mutex_unlock(&runtime_mu);
	int dynamic = 1;
#ifdef CUDAPROF_TEST_HARNESS
	/* Lets a control reach the symbol-table path in a build whose runtime
	   dlsym would otherwise find. */
	const char *lookup = getenv("CUDAPROF_TEST_RUNTIME_LOOKUP");
	dynamic = lookup == NULL || strcmp(lookup, "symtab") != 0;
#endif
	if (dynamic) {
		void *h = dlopen(path, RTLD_LAZY | RTLD_NOLOAD);
		/* The executable, under a loader that does not reopen it by name. */
		if (h == NULL && path != NULL) h = dlopen(NULL, RTLD_LAZY);
		if (h != NULL) {
			*(void **)(&fn) = dlsym(h, "cudaGetFuncBySymbol");
			dlclose(h);
		}
	}
#ifdef __linux__
	if (fn == NULL) *(void **)(&fn) = symtab_function(path != NULL ? path : "/proc/self/exe", (uintptr_t)base, "cudaGetFuncBySymbol");
#endif
	pthread_mutex_lock(&runtime_mu);
	if (runtime_object_count < RUNTIME_OBJECTS) {
		runtime_objects[runtime_object_count].base = base;
		runtime_objects[runtime_object_count].fn = fn;
		runtime_object_count++;
	}
	pthread_mutex_unlock(&runtime_mu);
	return fn;
}

/* image_module returns the id bound to an image handle, or zero. */
static uint32_t image_module(const void *image) {
	uint32_t id = 0;
	if (image == NULL) return 0;
	pthread_mutex_lock(&handle_mu);
	for (int i = 0; i < module_handle_count; i++) {
		if (module_handles[i].handle == image) { id = module_handles[i].id; break; }
	}
	pthread_mutex_unlock(&handle_mu);
	return id;
}

/* code_images asks the driver for the images holding handle: a CUmodule
   and, for a CUkernel, its CUlibrary. runtime says a runtime launch named
   handle, so it is a host stub or a CUkernel (runtime_handle). */
static int code_images(const void *handle, int runtime, CUmodule *mod, CUlibrary *lib) {
	*mod = NULL;
	*lib = NULL;
	pthread_once(&driver_entries_once, load_driver_entries);
	if (fn_func_get_module == NULL && fn_kernel_get_library == NULL) return RESOLVE_NO_DRIVER;
	CUfunction f = (CUfunction)(uintptr_t)handle;
	int kernel;
	if (runtime) {
		switch (runtime_handle(handle, lib)) {
		case RUNTIME_STUB: {
			func_by_symbol_fn by_symbol = stub_runtime(handle);
			if (by_symbol == NULL) return RESOLVE_NO_RUNTIME;
			f = NULL;
			if (by_symbol(&f, handle) != 0 || f == NULL) return RESOLVE_RUNTIME_ERROR;
			kernel = 0;
			break;
		}
		case RUNTIME_KERNEL:
			kernel = 1;
			break;
		default:
			return fn_kernel_get_library == NULL ? RESOLVE_NO_DRIVER : RESOLVE_UNCLASSIFIED;
		}
	} else {
		/* A driver launch takes a CUfunction or a CUkernel cast to one, and
		   only the driver can say which. */
		kernel = fn_kernel_get_library != NULL && fn_kernel_get_library(lib, (CUkernel)(uintptr_t)handle) == CUDA_SUCCESS && *lib != NULL;
		if (!kernel) *lib = NULL;
	}
	if (kernel) {
		/* Its module in this context is the one the driver loaded for the
		   library, which a seed may have bound. */
		if (fn_library_get_module != NULL && fn_library_get_module(mod, *lib) != CUDA_SUCCESS) *mod = NULL;
		return RESOLVE_OK;
	}
	if (fn_func_get_module == NULL || fn_func_get_module(mod, f) != CUDA_SUCCESS || *mod == NULL) return RESOLVE_DRIVER_ERROR;
	return RESOLVE_OK;
}

/* resolve_function_module resolves a handle the table missed and records the
   answer, a module or a failure, so it is asked once. */
static uint32_t resolve_function_module(const void *handle, int runtime) {
	if (handle == NULL) return 0;
	atomic_fetch_add(&resolve_attempts, 1);
	CUmodule mod;
	CUlibrary lib;
	resolving = 1;
	int r = code_images(handle, runtime, &mod, &lib);
	resolving = 0;
	uint32_t id = 0;
	if (r == RESOLVE_OK) {
		id = image_module(lib);
		if (id == 0) id = image_module(mod);
		if (id == 0) r = RESOLVE_UNKNOWN_MODULE;
	}
	uint8_t failed = id == 0 ? DOMAIN_BIT(runtime) : 0;
	pthread_mutex_lock(&handle_mu);
	int found = 0;
	unsigned *slot = function_handle_slot_locked(handle);
	if (*slot != 0) {
		if (id != 0) function_handles[*slot - 1].id = id;
		function_handles[*slot - 1].failed |= failed;
		found = 1;
	} else if (function_handle_count < FUNCTION_HANDLE_SLOTS) {
		function_handles[function_handle_count].handle = handle;
		function_handles[function_handle_count].id = id;
		function_handles[function_handle_count].failed = failed;
		*slot = (unsigned)function_handle_count + 1u;
		function_handle_count++;
		found = 1;
	}
	pthread_mutex_unlock(&handle_mu);
	/* A handle with no room is attempted again at every launch; that is the
	   cost, and the count is how a reader sees it. */
	if (!found) {
		r = RESOLVE_TABLE_FULL;
		id = 0;
	}
	atomic_fetch_add(&resolve_outcomes[r], 1);
	return id;
}

/* seed_module_handle binds the images holding handle to a module the launch
   of handle just loaded, so the module's other kernels resolve to it. */
static void seed_module_handle(const void *handle, int runtime, uint32_t loaded) {
	CUmodule mod;
	CUlibrary lib;
	resolving = 1;
	int r = code_images(handle, runtime, &mod, &lib);
	resolving = 0;
	if (r != RESOLVE_OK) { atomic_fetch_add(&resolve_seed_failed, 1); return; }
	bind_module_handle(mod, loaded);
	bind_module_handle(lib, loaded);
	atomic_fetch_add(&resolve_seeded, 1);
}

/* format_resolution writes the resolution counters as a JSON object: the
   attempts, the outcome of each, and the seeds. The outcomes partition the
   attempts. */
static void format_resolution(char *buf, size_t size) {
	int n = snprintf(buf, size, "{\"attempts\":%" PRIu64, atomic_load(&resolve_attempts));
	for (int r = 0; r < RESOLVE_REASONS && n > 0 && (size_t)n < size; r++)
		n += snprintf(buf + n, size - (size_t)n, ",\"%s\":%" PRIu64, resolve_reason_names[r], atomic_load(&resolve_outcomes[r]));
	if (n > 0 && (size_t)n < size)
		n += snprintf(buf + n, size - (size_t)n, ",\"seeded\":%" PRIu64 ",\"seed_failed\":%" PRIu64 "}", atomic_load(&resolve_seeded), atomic_load(&resolve_seed_failed));
	if (n < 0 || (size_t)n >= size) snprintf(buf, size, "null");
}

static void note_launch_module(const void *fn, uint32_t correlation, int entering);

/* launch_exit finishes the module of one launch at its exit callback. */
static void launch_exit(const void *fn, uint32_t correlation, int runtime) {
	uint32_t loaded = take_loaded_module();
	if (fn == NULL) return;
	if (loaded != 0) {
		if (function_module(fn) == 0) {
			bind_function_handle(fn, NULL, loaded);
			note_launch_module(fn, correlation, 0);
		}
		seed_module_handle(fn, runtime, loaded);
		return;
	}
	if (!function_known(fn, runtime) && resolve_function_module(fn, runtime) != 0) note_launch_module(fn, correlation, 0);
}

/* note_launch_module fills the slot of a launch, with the module of fn or
   zero when that is not known yet: a filled slot with no module is a launch
   the agent saw, which a reader must be able to tell from one it missed. The
   exit callback of the same launch may fill it again once the call loaded
   the module, so an equal correlation replaces as well. */
static void note_launch_module_id(uint32_t mod, uint32_t correlation, int entering) {
	if (correlation == 0) return;
	if (entering) atomic_fetch_add(&launch_slot_launches, 1);
	uint64_t want = (uint64_t)correlation << 32 | mod;
	_Atomic uint64_t *slot = &launch_slots[correlation % LAUNCH_SLOTS];
	uint64_t held = atomic_load(slot);
	for (;;) {
		if (held != 0 && (int32_t)(correlation - (uint32_t)(held >> 32)) < 0) return;
		if (atomic_compare_exchange_weak(slot, &held, want)) break;
	}
}

static void note_launch_module(const void *fn, uint32_t correlation, int entering) {
	note_launch_module_id(fn != NULL ? function_module(fn) : 0, correlation, entering);
}

/* launch_module answers for one kernel record, or zero when the chain above
   was never completed for it. A miss is counted only while the launch
   callbacks are armed, because otherwise every record would be one. */
static uint32_t launch_module(uint32_t correlation) {
	if (correlation == 0) return 0;
	uint64_t held = atomic_load(&launch_slots[correlation % LAUNCH_SLOTS]);
	uint32_t held_correlation = (uint32_t)(held >> 32);
	if (held_correlation == correlation) {
		atomic_fetch_add(&launch_slot_hits, 1);
		return (uint32_t)held;
	}
	if (!modules_enabled) return 0;
	if (held != 0 && (int32_t)(held_correlation - correlation) > 0)
		atomic_fetch_add(&launch_slot_overwritten, 1);
	else
		atomic_fetch_add(&launch_slot_unfilled, 1);
	if (atomic_load(&shutdown_started)) atomic_fetch_add(&launch_slot_exit_misses, 1);
	return 0;
}

/* Graph replay correlations name cuGraphLaunch, not a CUfunction. Retain
   the CUPTI node identity when an explicit or stream-captured kernel node is
   added, and copy it when instantiation clones the node. Never infer an image
   from a symbol. Node-targeted parameter updates rebind only the affected
   node (and its clones); whole-graph executable updates refresh cloned node
   bindings from their template nodes without wiping unaffected nodes. */
#ifndef GRAPH_MODULE_SLOTS
#define GRAPH_MODULE_SLOTS 4096
#endif
static uint64_t graph_module_matched;
static uint64_t graph_module_unbound;
static uint64_t graph_module_missing;
static uint64_t graph_module_full;
struct graph_module_binding {
	uint64_t node;
	uint64_t original;
	uint32_t module;
};
static struct graph_module_binding graph_modules[GRAPH_MODULE_SLOTS];
/* Index buckets store the dense record offset plus one; zero is empty.
   Neither records nor buckets move until the table is cleared. */
#define GRAPH_MODULE_INDEX_SLOTS (2u * GRAPH_MODULE_SLOTS)
static unsigned graph_module_index[GRAPH_MODULE_INDEX_SLOTS];
static unsigned graph_module_count;
static _Atomic unsigned graph_module_entries;
static _Thread_local uint32_t active_launch_module;
static _Thread_local CUgraphNode active_captured_node;

/* Called with handle_mu held. At most half the buckets can be occupied. */
static unsigned *graph_module_slot_locked(uint64_t node) {
	uint64_t hash = (node ^ (node >> 32)) * UINT64_C(0x9e3779b97f4a7c15);
	unsigned i = (unsigned)((hash ^ (hash >> 32)) % GRAPH_MODULE_INDEX_SLOTS);
	while (graph_module_index[i] != 0 &&
	       graph_modules[graph_module_index[i] - 1].node != node) {
		if (++i == GRAPH_MODULE_INDEX_SLOTS) i = 0;
	}
	return &graph_module_index[i];
}

static void clear_graph_modules_locked(void) {
	graph_module_count = 0;
	atomic_store_explicit(&graph_module_entries, 0, memory_order_relaxed);
	memset(graph_module_index, 0, sizeof graph_module_index);
}

static void append_graph_module_locked(unsigned *slot, uint64_t node, uint64_t original, uint32_t module) {
	if (graph_module_count == GRAPH_MODULE_SLOTS) {
		graph_module_full++;
		return;
	}
	graph_modules[graph_module_count] = (struct graph_module_binding){node, original, module};
	*slot = ++graph_module_count;
	atomic_store_explicit(&graph_module_entries, graph_module_count, memory_order_relaxed);
}

static uint32_t graph_module(uint64_t node, int activity) {
	pthread_mutex_lock(&handle_mu);
	unsigned entry = *graph_module_slot_locked(node);
	uint32_t module = entry == 0 ? 0 : graph_modules[entry - 1].module;
	if (activity && modules_enabled) {
		if (module != 0) graph_module_matched++;
		else if (entry != 0) graph_module_unbound++;
		else graph_module_missing++;
	}
	pthread_mutex_unlock(&handle_mu);
	return module;
}

static void bind_graph_module_origin(CUgraphNode node, uint64_t original, uint32_t module) {
	uint64_t id = 0;
	if (module == 0 || node == NULL || cuptiGetGraphNodeId(node, &id) != CUPTI_SUCCESS || id == 0) return;
	pthread_mutex_lock(&handle_mu);
	unsigned *slot = graph_module_slot_locked(id);
	if (*slot != 0) {
		struct graph_module_binding *binding = &graph_modules[*slot - 1];
		if (original != 0) binding->original = original;
		if (binding->module != module) binding->module = 0;
	} else {
		append_graph_module_locked(slot, id, original, module);
	}
	pthread_mutex_unlock(&handle_mu);
}

static void bind_graph_module(CUgraphNode node, uint32_t module) {
	bind_graph_module_origin(node, 0, module);
}

static void note_graph_function(CUgraphNode node, const void *fn) {
	bind_graph_module(node, function_module(fn));
}

static void rebind_graph_node_function(CUgraphNode node, const void *fn) {
	uint64_t id = 0;
	if (node == NULL || cuptiGetGraphNodeId(node, &id) != CUPTI_SUCCESS || id == 0) {
		pthread_mutex_lock(&handle_mu);
		clear_graph_modules_locked();
		pthread_mutex_unlock(&handle_mu);
		return;
	}
	uint32_t module = fn != NULL ? function_module(fn) : 0;
	pthread_mutex_lock(&handle_mu);
	int found = 0;
	for (unsigned i = 0; i < graph_module_count; i++) {
		if (graph_modules[i].node == id || graph_modules[i].original == id) {
			graph_modules[i].module = module;
			if (graph_modules[i].node == id) found = 1;
		}
	}
	if (!found && module != 0) {
		append_graph_module_locked(graph_module_slot_locked(id), id, 0, module);
	}
	pthread_mutex_unlock(&handle_mu);
}

static void sync_graph_exec_modules(void) {
	pthread_mutex_lock(&handle_mu);
	for (unsigned i = 0; i < graph_module_count; i++) {
		uint64_t orig = graph_modules[i].original;
		if (orig == 0) continue;
		unsigned entry = *graph_module_slot_locked(orig);
		if (entry != 0) graph_modules[i].module = graph_modules[entry - 1].module;
	}
	pthread_mutex_unlock(&handle_mu);
}

struct cudaprof_kernel_node_params_prefix {
	const void *func;
};

struct cudaprof_rt_add_kernel_node_params {
	CUgraphNode *pGraphNode;
	CUgraph graph;
	const CUgraphNode *pDependencies;
	size_t numDependencies;
	const struct cudaprof_kernel_node_params_prefix *pNodeParams;
};

struct cudaprof_rt_kernel_node_set_params {
	CUgraphNode node;
	const struct cudaprof_kernel_node_params_prefix *pNodeParams;
};

struct cudaprof_rt_exec_kernel_node_set_params {
	CUgraphExec hGraphExec;
	CUgraphNode node;
	const struct cudaprof_kernel_node_params_prefix *pNodeParams;
};

struct cudaprof_graph_exec_update_prefix {
	CUgraphExec hGraphExec;
	CUgraph hGraph;
};

static int invalidate_runtime_graph(CUpti_CallbackDomain domain, CUpti_CallbackId cbid, const CUpti_CallbackData *data) {
	if (domain != CUPTI_CB_DOMAIN_RUNTIME_API) return 0;
	switch (cbid) {
	case CUPTI_RUNTIME_TRACE_CBID_cudaGraphAddKernelNode_v10000: {
		if (data == NULL || data->callbackSite != CUPTI_API_EXIT || data->functionParams == NULL || data->functionReturnValue == NULL || *(const int *)data->functionReturnValue != 0) return 1;
		const struct cudaprof_rt_add_kernel_node_params *p = (const struct cudaprof_rt_add_kernel_node_params *)data->functionParams;
		if (p->pGraphNode != NULL && p->pNodeParams != NULL) note_graph_function(*p->pGraphNode, p->pNodeParams->func);
		return 1;
	}
	case CUPTI_RUNTIME_TRACE_CBID_cudaGraphKernelNodeSetParams_v10000: {
		if (data != NULL && data->functionParams != NULL) {
			const struct cudaprof_rt_kernel_node_set_params *p = (const struct cudaprof_rt_kernel_node_set_params *)data->functionParams;
			if (p->node != NULL && p->pNodeParams != NULL) {
				rebind_graph_node_function(p->node, p->pNodeParams->func);
				return 1;
			}
		}
		pthread_mutex_lock(&handle_mu);
		clear_graph_modules_locked();
		pthread_mutex_unlock(&handle_mu);
		return 1;
	}
	case CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecKernelNodeSetParams_v10010: {
		if (data != NULL && data->functionParams != NULL) {
			const struct cudaprof_rt_exec_kernel_node_set_params *p = (const struct cudaprof_rt_exec_kernel_node_set_params *)data->functionParams;
			if (p->hGraphExec != NULL && p->node != NULL && p->pNodeParams != NULL) {
				rebind_graph_node_function(p->node, p->pNodeParams->func);
				return 1;
			}
		}
		pthread_mutex_lock(&handle_mu);
		clear_graph_modules_locked();
		pthread_mutex_unlock(&handle_mu);
		return 1;
	}
	case CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecUpdate_v10020: {
		if (data != NULL && data->functionParams != NULL) {
			const struct cudaprof_graph_exec_update_prefix *p = (const struct cudaprof_graph_exec_update_prefix *)data->functionParams;
			if (p->hGraphExec != NULL && p->hGraph != NULL) {
				sync_graph_exec_modules();
				return 1;
			}
		}
		pthread_mutex_lock(&handle_mu);
		clear_graph_modules_locked();
		pthread_mutex_unlock(&handle_mu);
		return 1;
	}
	case CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecChildGraphNodeSetParams_v11010:
	case CUPTI_RUNTIME_TRACE_CBID_cudaGraphNodeSetParams_v12020:
	case CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecNodeSetParams_v12020:
		pthread_mutex_lock(&handle_mu);
		clear_graph_modules_locked();
		pthread_mutex_unlock(&handle_mu);
		return 1;
	default:
		return 0;
	}
}

/* A record that did not fit its buffer is a record nothing downstream will
   ever hear about: queue_pending never sees it, so it is not counted as
   dropped either, and the journal reads as if the work never happened. Say
   so, on the same rule the name guards apply -- exact or a failure, never a
   quiet loss. what names the record that overflowed. */
static int payload_overflow(const char *what) {
	char failure[192];
	int n = snprintf(failure, sizeof(failure), "{\"state\":\"producer_failure\",\"error\":\"%s record does not fit its buffer\"}", what);
	if (n > 0 && (size_t)n < sizeof(failure)) (void)queue_pending(KIND_FAILURE, now_ns(), failure, (size_t)n);
	return -1;
}

/* Kernel argument capture. A kernel record names the kernel and its geometry;
   it does not say what the kernel was asked to do, which for a GEMM or a
   reduction is the M, N and K it was launched with. Those are the launch's
   parameter bytes, and they exist only while the launch call is on the stack:
   kernelParams points into the caller's frame. So they are copied at the
   launch's API entry callback, and nothing else happens to them there. They
   are written as hex, laid out as the device sees them, and decoding by type
   is left to the reader, after the capture.

   Off unless CUDAPROF_ARGS asks for it. The record kind is new, the copy is
   on the target's launch path, and argument bytes are the target's data.

   Both ways of passing arguments are covered. kernelParams is an array of
   pointers, one per parameter, so copying it needs each parameter's size,
   which only the driver knows: cuFuncGetParamInfo (CUDA 12.4) or
   cuKernelGetParamInfo gives each one's offset and size in the device-side
   layout. A runtime launch names a host stub, which is first turned into its
   CUfunction with cudaGetFuncBySymbol from the runtime that registered it,
   or a CUkernel, which is asked directly; runtime_handle tells them apart,
   as module resolution does. The layout is asked for once per handle and
   domain and kept. extra (CU_LAUNCH_PARAM_BUFFER_POINTER and _SIZE) already
   is that layout, so it is copied as it stands.

   A size the agent cannot learn is not guessed. The parameter, or the whole
   launch, is recorded as absent with the reason, and every reason is counted.
   Only parameter bytes are copied: a pointer parameter is its own 8 bytes and
   is never followed. A launch's image is bounded by arg_launch_bytes and the
   capture's by arg_total_bytes; what a bound cuts is counted, never dropped
   quietly. */
#define ARG_LAUNCH_BYTES 4096
/* The largest parameter layout CUDA accepts: 32,764 bytes on Volta and later
   since CUDA 12.1, per the CUDA C++ Programming Guide. 4096 is the limit
   before that, and the default. */
#define ARG_LAUNCH_BYTES_MAX 32764
#define ARG_TOTAL_BYTES (64ull << 20)
#define ARG_PARAMS_MAX 128
#define ARG_LAYOUT_SLOTS 1024
#define ARG_POOL 16384
#define ARG_EXTRA_PAIRS 16
#define ARG_SIZE_UNKNOWN UINT32_MAX

enum {
	ARG_NO_PARAM_INFO,    /* the driver does not export cuFuncGetParamInfo */
	ARG_UNRESOLVED,       /* a runtime stub with no CUfunction the agent could get */
	ARG_PARAM_INFO_ERROR, /* the driver refused a parameter query */
	ARG_NULL_PARAM,       /* kernelParams[i] is NULL */
	ARG_LAUNCH_BOUND,     /* the parameter lies past arg_launch_bytes */
	ARG_PARAM_LIMIT,      /* parameters past ARG_PARAMS_MAX */
	ARG_NO_ARGS,          /* neither kernelParams nor extra, for a kernel that takes some */
	ARG_EXTRA_MALFORMED,  /* extra without a buffer pointer and size */
	ARG_UNCLASSIFIED,     /* NULL, or a runtime launch's handle that is neither a stub nor a CUkernel */
	ARG_QUEUE_FULL,       /* the args queue had no room for the launch's record */
	ARG_REASONS
};
static const char *const arg_reason_names[ARG_REASONS] = {
	"no_param_info", "unresolved", "param_info_error", "null_param", "launch_bound", "param_limit", "no_args", "extra_malformed", "unclassified", "queue_full",
};
#define ARG_KNOWN (-1)

static int args_requested;
static uint64_t arg_launch_bytes = ARG_LAUNCH_BYTES;
static uint64_t arg_total_bytes = ARG_TOTAL_BYTES;
static _Atomic uint64_t arg_bytes;
static _Atomic uint64_t arg_launches;      /* launches seen, nested ones excluded */
static _Atomic uint64_t arg_recorded;      /* launches given a record */
static _Atomic uint64_t arg_paths[2];      /* recorded by path: params, extra */
static _Atomic uint64_t arg_nested;        /* driver launches inside a runtime launch */
static _Atomic uint64_t arg_nested_captured; /* runtime launches recorded by their driver launch */
static _Atomic uint64_t arg_nested_absent;   /* those whose driver launch had no layout either */
static _Atomic uint64_t arg_truncated;     /* recorded launches cut by arg_launch_bytes */
static _Atomic uint64_t arg_capture_bound; /* launches left unrecorded by arg_total_bytes */
static _Atomic uint64_t arg_uncached;      /* layouts queried with no room to keep them */
static _Atomic uint64_t arg_absent[ARG_REASONS];
/* Set inside a runtime launch: the driver launch the runtime makes for it
   is the same launch, with the same arguments. */
static _Thread_local unsigned arg_runtime_depth;

/* arg_capture is the capture state of the stream a launch names, asked of
   cuStreamIsCapturing at the launch's API entry. A launch into a stream that
   is capturing adds a node to the graph being captured and runs nothing, and
   one into a stream whose capture was invalidated fails, so no kernel record
   will carry either's correlation id: its args record is capture-only. The
   record says "capture":"active" or "invalidated"; "unknown" with the
   driver's "capture_result" if the query failed, or with none if the driver
   has no cuStreamIsCapturing; nothing if the stream is not capturing. */
enum { ARG_CAPTURE_NONE, ARG_CAPTURE_ACTIVE, ARG_CAPTURE_INVALIDATED, ARG_CAPTURE_UNKNOWN };
static const char *const arg_capture_names[] = {"none", "active", "invalidated", "unknown"};
struct arg_capture {
	uint8_t state;
	CUresult result;
};

/* arg_deferred is a runtime launch whose handle gave no layout: a stub of a
   statically linked runtime, as cuBLASLt's cudaLaunchKernelExC passes, that
   cudaGetFuncBySymbol cannot resolve, or a handle that is neither stub nor
   CUkernel. The runtime resolves it itself and launches the CUfunction
   through the driver, so the launch is recorded by that nested driver
   launch, whose CUfunction cuFuncGetParamInfo can answer for; failing that,
   it is recorded as absent at the runtime launch's exit. Either way it is
   recorded once, under the runtime launch's correlation id: that is the id
   its kernel activity carries, and CUPTI emits no activity record for the
   nested driver call. */
static _Thread_local struct {
	int on;
	CUpti_CallbackId cbid;
	uint32_t correlation;
	int reason;
	struct arg_capture capture;
} arg_deferred;

/* arg_nest describes a runtime launch recorded through its nested driver
   launch: the runtime launch's cbid and why its own handle gave no layout,
   the nested callback's correlation id, and nested_reason, ARG_KNOWN when
   the driver gave a layout, else why not, with nested_result the CUresult. */
struct arg_nest {
	CUpti_CallbackId runtime_cbid;
	int runtime_reason;
	uint32_t nested_correlation;
	int nested_reason;
	int nested_result;
};

typedef CUresult (*func_get_param_info_fn)(CUfunction, size_t, size_t *, size_t *);
typedef CUresult (*kernel_get_param_info_fn)(CUkernel, size_t, size_t *, size_t *);
typedef CUresult (*stream_is_capturing_fn)(CUstream, CUstreamCaptureStatus *);
static pthread_once_t arg_entries_once = PTHREAD_ONCE_INIT;
static func_get_param_info_fn fn_func_get_param_info;
static kernel_get_param_info_fn fn_kernel_get_param_info;
static stream_is_capturing_fn fn_stream_is_capturing;

static void load_arg_entries(void) {
#ifdef CUDAPROF_TEST_HARNESS
	/* Lets a control run against a driver older than CUDA 12.4. */
	if (getenv("CUDAPROF_TEST_NO_PARAM_INFO") != NULL) return;
#endif
	*(void **)(&fn_func_get_param_info) = driver_symbol("cuFuncGetParamInfo");
	*(void **)(&fn_kernel_get_param_info) = driver_symbol("cuKernelGetParamInfo");
	*(void **)(&fn_stream_is_capturing) = driver_symbol("cuStreamIsCapturing");
}

/* arg_capture_of asks whether stream s is capturing; see arg_capture. A NULL
   stream is the per-thread default stream for a _ptsz launch and the legacy
   one otherwise. The legacy stream cannot be captured and is not asked:
   asked while another stream on its device captures, cuStreamIsCapturing
   returns CUDA_ERROR_STREAM_CAPTURE_IMPLICIT. The query is a driver call
   like any other, so with CUDAPROF_API_RECORDS=all it has API records of its
   own; the default, referenced, keeps none. */
static struct arg_capture arg_capture_of(CUstream s, int ptsz) {
	struct arg_capture c = {ARG_CAPTURE_NONE, CUDA_SUCCESS};
	if (s == NULL) s = ptsz ? CU_STREAM_PER_THREAD : CU_STREAM_LEGACY;
	if (s == CU_STREAM_LEGACY) return c;
	pthread_once(&arg_entries_once, load_arg_entries);
	if (fn_stream_is_capturing == NULL) {
		c.state = ARG_CAPTURE_UNKNOWN;
		return c;
	}
	CUstreamCaptureStatus status = CU_STREAM_CAPTURE_STATUS_NONE;
	/* The agent's own call: its callbacks are ignored, or marked the
	   agent's under CUDAPROF_API_CALLBACKS. */
	int was = resolving;
	resolving = 1;
	c.result = fn_stream_is_capturing(s, &status);
	resolving = was;
	if (c.result != CUDA_SUCCESS) c.state = ARG_CAPTURE_UNKNOWN;
	else if (status == CU_STREAM_CAPTURE_STATUS_ACTIVE) c.state = ARG_CAPTURE_ACTIVE;
	else if (status == CU_STREAM_CAPTURE_STATUS_INVALIDATED) c.state = ARG_CAPTURE_INVALIDATED;
	return c;
}

/* arg_capture_field is the field arg_capture adds to a launch's record. */
static int arg_capture_field(char *buf, size_t size, struct arg_capture c) {
	if (c.state == ARG_CAPTURE_NONE) return snprintf(buf, size, "%s", "");
	if (c.state == ARG_CAPTURE_UNKNOWN && c.result != CUDA_SUCCESS)
		return snprintf(buf, size, ",\"capture\":\"unknown\",\"capture_result\":%d", (int)c.result);
	return snprintf(buf, size, ",\"capture\":\"%s\"", arg_capture_names[c.state]);
}

struct arg_param { uint32_t offset, size; };

/* arg_layout is one handle's parameter layout as the driver gave it: reason
   is ARG_KNOWN, or why the layout is unknown, and result the CUresult of the
   query that failed, if one did. A parameter whose query failed has size
   ARG_SIZE_UNKNOWN. beyond says the handle has more than ARG_PARAMS_MAX
   parameters. */
struct arg_layout {
	int reason;
	int result;
	unsigned count;
	int beyond;
	struct arg_param p[ARG_PARAMS_MAX];
};

/* The layout cache: open addressing on the handle, entries in arg_pool. A
   handle is opaque and only compared. An entry is keyed by the domain too:
   a runtime launch and a driver launch resolve a handle differently, so a
   layout one could not learn must not stand in for the other's. */
static pthread_mutex_t arg_mu = PTHREAD_MUTEX_INITIALIZER;
static struct { const void *handle; uint8_t runtime; int reason, result; uint16_t count; uint8_t beyond; uint32_t first; } arg_layouts[ARG_LAYOUT_SLOTS];
static struct arg_param arg_pool[ARG_POOL];
static uint32_t arg_pool_used;

static size_t arg_slot(const void *handle) {
	return (size_t)(((uintptr_t)handle >> 4) * UINT64_C(0x9e3779b97f4a7c15) >> 40) & (ARG_LAYOUT_SLOTS - 1);
}

static int arg_cached(const void *handle, int runtime, struct arg_layout *l) {
	int found = 0;
	pthread_mutex_lock(&arg_mu);
	for (size_t i = arg_slot(handle), n = 0; n < ARG_LAYOUT_SLOTS && arg_layouts[i].handle != NULL; i = (i + 1) & (ARG_LAYOUT_SLOTS - 1), n++) {
		if (arg_layouts[i].handle != handle || arg_layouts[i].runtime != (runtime != 0)) continue;
		l->reason = arg_layouts[i].reason;
		l->result = arg_layouts[i].result;
		l->count = arg_layouts[i].count;
		l->beyond = arg_layouts[i].beyond;
		memcpy(l->p, &arg_pool[arg_layouts[i].first], l->count * sizeof(l->p[0]));
		found = 1;
		break;
	}
	pthread_mutex_unlock(&arg_mu);
	return found;
}

static void arg_keep(const void *handle, int runtime, const struct arg_layout *l) {
	int kept = 0;
	pthread_mutex_lock(&arg_mu);
	if (arg_pool_used + l->count <= ARG_POOL) {
		for (size_t i = arg_slot(handle), n = 0; n < ARG_LAYOUT_SLOTS; i = (i + 1) & (ARG_LAYOUT_SLOTS - 1), n++) {
			if (arg_layouts[i].handle == handle && arg_layouts[i].runtime == (runtime != 0)) { kept = 1; break; }
			if (arg_layouts[i].handle != NULL) continue;
			arg_layouts[i].handle = handle;
			arg_layouts[i].runtime = runtime != 0;
			arg_layouts[i].reason = l->reason;
			arg_layouts[i].result = l->result;
			arg_layouts[i].count = (uint16_t)l->count;
			arg_layouts[i].beyond = (uint8_t)l->beyond;
			arg_layouts[i].first = arg_pool_used;
			memcpy(&arg_pool[arg_pool_used], l->p, l->count * sizeof(l->p[0]));
			arg_pool_used += l->count;
			kept = 1;
			break;
		}
	}
	pthread_mutex_unlock(&arg_mu);
	if (!kept) atomic_fetch_add(&arg_uncached, 1);
}

/* arg_query asks the driver for handle's layout. runtime says a runtime
   launch named handle, so it is a host stub or a CUkernel (runtime_handle).
   The calls it makes raise callbacks of their own, which range_callback
   ignores while resolving is set. */
static void arg_query(const void *handle, int runtime, struct arg_layout *l) {
	l->reason = ARG_KNOWN;
	l->result = CUDA_SUCCESS;
	l->count = 0;
	l->beyond = 0;
	pthread_once(&arg_entries_once, load_arg_entries);
	pthread_once(&driver_entries_once, load_driver_entries);
	if (fn_func_get_param_info == NULL && fn_kernel_get_param_info == NULL) { l->reason = ARG_NO_PARAM_INFO; return; }
	resolving = 1;
	CUfunction f = (CUfunction)(uintptr_t)handle;
	CUkernel k = NULL;
	CUlibrary lib = NULL;
	if (runtime) {
		switch (runtime_handle(handle, &lib)) {
		case RUNTIME_STUB: {
			func_by_symbol_fn by_symbol = stub_runtime(handle);
			f = NULL;
			if (by_symbol == NULL || by_symbol(&f, handle) != 0 || f == NULL) l->reason = ARG_UNRESOLVED;
			break;
		}
		case RUNTIME_KERNEL:
			k = (CUkernel)(uintptr_t)handle;
			break;
		default:
			l->reason = ARG_UNCLASSIFIED;
		}
	} else if (fn_kernel_get_library != NULL && fn_kernel_get_library(&lib, (CUkernel)(uintptr_t)handle) == CUDA_SUCCESS) {
		/* The driver takes a CUkernel wherever it takes a CUfunction; its
		   parameters are asked of the kernel. */
		k = (CUkernel)(uintptr_t)handle;
	}
	if (l->reason == ARG_KNOWN && (k != NULL ? fn_kernel_get_param_info == NULL : fn_func_get_param_info == NULL)) l->reason = ARG_NO_PARAM_INFO;
	if (l->reason != ARG_KNOWN) { resolving = 0; return; }
	/* The driver numbers parameters from zero and refuses the first index
	   past the last with CUDA_ERROR_INVALID_VALUE. */
	for (size_t i = 0; i <= ARG_PARAMS_MAX; i++) {
		size_t offset = 0, size = 0;
		CUresult r = k != NULL ? fn_kernel_get_param_info(k, i, &offset, &size) : fn_func_get_param_info(f, i, &offset, &size);
		if (r == CUDA_ERROR_INVALID_VALUE) break;
		if (r != CUDA_SUCCESS || offset > ARG_LAUNCH_BYTES_MAX || size > ARG_LAUNCH_BYTES_MAX) {
			if (i == 0) { l->reason = ARG_PARAM_INFO_ERROR; l->result = (int)r; }
			else if (i < ARG_PARAMS_MAX) { l->p[i].offset = 0; l->p[i].size = ARG_SIZE_UNKNOWN; l->count = (unsigned)i + 1; }
			break;
		}
		if (i == ARG_PARAMS_MAX) { l->beyond = 1; break; }
		l->p[i].offset = (uint32_t)offset;
		l->p[i].size = (uint32_t)size;
		l->count = (unsigned)i + 1;
	}
	resolving = 0;
}

/* arg_layout_of finds handle's layout, and reports whether it had to ask
   the driver for it. */
static int arg_layout_of(const void *handle, int runtime, struct arg_layout *l) {
	if (handle == NULL) { l->reason = ARG_UNCLASSIFIED; l->result = CUDA_SUCCESS; l->count = 0; l->beyond = 0; return 0; }
	if (arg_cached(handle, runtime, l)) return 0;
	arg_query(handle, runtime, l);
	arg_keep(handle, runtime, l);
	return 1;
}

/* arg_writer streams one launch's image as hex across as many records as it
   takes. The first carries the layout; every record carries its byte offset
   into the image, and the last says so.
   Its parts go to args queue slots from head on, at most room of them; a
   part with no slot, or that cannot be formatted, marks the record torn,
   and a torn record is never published. */
struct arg_writer {
	char buf[MAX_PAYLOAD];
	size_t n;
	uint32_t correlation;
	uint64_t snapshot; /* nonzero for a graph node snapshot, which parts carry instead */
	unsigned part;
	uint64_t offset;
	size_t head, room, parts;
	int torn;
};

/* Room for ","last":false} after the hex. */
#define ARG_TAIL 24
/* The head of every part after the first, of a launch's record and of a
   graph node snapshot's. */
#define ARG_PART_HEAD "{\"kind\":\"args\",\"correlation\":%u,\"part\":%u,\"offset\":%" PRIu64 ",\"hex\":\""
#define GRAPH_PART_HEAD "{\"kind\":\"graph_args\",\"snapshot\":%" PRIu64 ",\"part\":%u,\"offset\":%" PRIu64 ",\"hex\":\""

/* arg_parts_bound is the most parts a record of size image bytes can take.
   The first part may carry none of them, after a long layout; every later
   one carries at least per, its head being no longer than ARG_PART_HEAD with
   the widest numbers, and arg_put fills a part until two more hex digits
   and ARG_TAIL would not fit. */
static size_t arg_parts_bound(uint64_t size, int graph) {
	int h = graph ? snprintf(NULL, 0, GRAPH_PART_HEAD, UINT64_MAX, UINT_MAX, UINT64_MAX) : snprintf(NULL, 0, ARG_PART_HEAD, UINT32_MAX, UINT_MAX, UINT64_MAX);
	size_t per = (MAX_PAYLOAD - ARG_TAIL - 2 - (size_t)h) / 2;
	return 1 + (size_t)((size + per - 1) / per);
}

static void arg_flush(struct arg_writer *w, int last) {
	int t = snprintf(w->buf + w->n, sizeof(w->buf) - w->n, "\",\"last\":%s}", last ? "true" : "false");
	if (t > 0 && w->n + (size_t)t < sizeof(w->buf) && w->parts < w->room) {
		struct pending_record *r = &args_ring[(w->head + w->parts) % args_capacity];
		r->kind = KIND_ARGS;
		r->timestamp = now_ns();
		r->length = w->n + (size_t)t;
		memcpy(r->payload, w->buf, r->length);
		w->parts++;
	} else {
		w->torn = 1;
	}
	w->part++;
	int n = w->snapshot != 0 ? snprintf(w->buf, sizeof(w->buf), GRAPH_PART_HEAD, w->snapshot, w->part, w->offset)
		: snprintf(w->buf, sizeof(w->buf), ARG_PART_HEAD, w->correlation, w->part, w->offset);
	w->n = n > 0 ? (size_t)n : 0;
}

/* A graph node snapshot is a record of the parameters a graph's kernel node
   will launch with, taken where the host sets them; see "Graph kernel-node
   arguments" below. It is written by the same writer as a launch's record,
   through the same queue and under the same bounds, with a head of its own.
   graph_events names what set them. */
enum { GRAPH_INSTANTIATE, GRAPH_SET_PARAMS, GRAPH_NODE_SET_PARAMS, GRAPH_EXEC_UPDATE, GRAPH_EVENTS };
static const char *const graph_events[GRAPH_EVENTS] = {"instantiate", "set_params", "node_set_params", "exec_update"};

/* arg_graph is a snapshot's head. node_id is the exec node's CUPTI id, the
   one its kernel records carry as graphNodeId; template_node_id the id of
   the node it was instantiated from. absent, if set, says the snapshot holds
   no arguments, and why: the reader then knows the node's are unknown from
   its correlation on, which is what keeps a lost or unreadable update from
   reading as the parameters before it. */
struct arg_graph {
	uint64_t snapshot;
	int event;
	uint32_t exec_id;
	uint64_t node_id, template_node_id, tools_id;
	int tools_known;
	const void *function;
	uint32_t module;
	unsigned grid[3], block[3], shared;
	int device_updatable, device_launch;
	const char *absent;
};
/* Every snapshot is numbered from 1 as it is offered, so a reader can count
   the ones it never saw. */
static _Atomic uint64_t graph_snapshots;
static _Atomic uint64_t graph_recorded;      /* written with a layout */
static _Atomic uint64_t graph_capture_bound; /* written without bytes: the capture's budget was spent */
static _Atomic uint64_t graph_queue_full, graph_queue_unlisted;
static _Atomic uint64_t graph_layout_absent[ARG_REASONS]; /* parameters and layouts, as arg_absent counts a launch's */

/* arg_refuse counts a record the args queue had no room for and, if the
   drop list has room, lists it for the drain to record. Called with args_mu
   held. */
static void arg_refuse(const char *domain, CUpti_CallbackId cbid, uint32_t correlation, int path, uint64_t full, uint64_t size, const struct arg_graph *g, struct arg_capture cap) {
	if (g != NULL) {
		atomic_fetch_add(&graph_queue_full, 1);
	} else {
		atomic_fetch_add(&arg_queue_full, 1);
		atomic_fetch_add(&arg_queue_full_bytes, size);
	}
	size_t head = atomic_load(&drops_published);
	if (head - atomic_load(&drops_taken) >= args_capacity) {
		atomic_fetch_add(g != NULL ? &graph_queue_unlisted : &arg_queue_unlisted, 1);
		return;
	}
	struct arg_drop d = {.full_size = full, .correlation = correlation, .cbid = (uint32_t)cbid, .driver = (uint8_t)(strcmp(domain, "driver") == 0), .extra = (uint8_t)path, .capture = cap.state};
	if (g != NULL) {
		d.snapshot = g->snapshot;
		d.node_id = g->node_id;
		d.template_node_id = g->template_node_id;
		d.exec_id = g->exec_id;
		d.event = (uint8_t)(g->event + 1);
	}
	args_drops[head % args_capacity] = d;
	atomic_store(&drops_published, head + 1);
}

/* arg_drop_record formats the record of a launch or snapshot the queue had
   no room for: no bytes, absent queue_full. Only the drain calls this. */
static int arg_drop_record(char *buf, size_t size, const struct arg_drop *d) {
	if (d->event != 0)
		return snprintf(buf, size, "{\"kind\":\"graph_args\",\"snapshot\":%" PRIu64 ",\"event\":\"%s\",\"correlation\":%u,\"domain\":\"%s\",\"cbid\":%u,\"exec_id\":%u,\"node_id\":%" PRIu64 ",\"template_node_id\":%" PRIu64
			",\"path\":\"%s\",\"size\":0,\"full_size\":%" PRIu64 ",\"params\":null,\"absent\":\"%s\",\"part\":0,\"offset\":0,\"hex\":\"\",\"last\":true}",
			d->snapshot, graph_events[d->event - 1], d->correlation, d->driver ? "driver" : "runtime", d->cbid, d->exec_id, d->node_id, d->template_node_id,
			d->extra ? "extra" : "params", d->full_size, arg_reason_names[ARG_QUEUE_FULL]);
	char capture[64];
	struct arg_capture c = {d->capture, CUDA_SUCCESS};
	(void)arg_capture_field(capture, sizeof capture, c);
	return snprintf(buf, size, "{\"kind\":\"args\",\"correlation\":%u,\"domain\":\"%s\",\"cbid\":%u,\"path\":\"%s\",\"size\":0,\"full_size\":%" PRIu64
		"%s,\"params\":null,\"absent\":\"%s\",\"part\":0,\"offset\":0,\"hex\":\"\",\"last\":true}",
		d->correlation, d->driver ? "driver" : "runtime", d->cbid, d->extra ? "extra" : "params", d->full_size, capture, arg_reason_names[ARG_QUEUE_FULL]);
}

static void arg_put(struct arg_writer *w, const unsigned char *p, size_t len) {
	static const char digits[] = "0123456789abcdef";
	for (size_t i = 0; i < len; i++) {
		if (w->n + 2 + ARG_TAIL >= sizeof(w->buf)) arg_flush(w, 0);
		unsigned char b = p != NULL ? p[i] : 0;
		w->buf[w->n++] = digits[b >> 4];
		w->buf[w->n++] = digits[b & 15];
		w->offset++;
	}
}

static int arg_reserve(uint64_t n) {
	uint64_t used = atomic_load(&arg_bytes);
	do {
		if (n > arg_total_bytes - used) return 0;
	} while (!atomic_compare_exchange_weak(&arg_bytes, &used, used + n));
	return 1;
}

static int arg_append(struct arg_writer *w, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static int arg_append(struct arg_writer *w, const char *fmt, ...) {
	va_list ap;
	va_start(ap, fmt);
	int n = vsnprintf(w->buf + w->n, sizeof(w->buf) - w->n, fmt, ap);
	va_end(ap);
	if (n < 0 || w->n + (size_t)n + ARG_TAIL >= sizeof(w->buf)) return -1;
	w->n += (size_t)n;
	return 0;
}

/* arg_dispositions decides, once per launch, which parameters' bytes are in
   the image: why[i] is ARG_KNOWN or the reason parameter i is absent. The
   params path passes have, the kernelParams array, so a NULL entry is absent;
   both paths call a parameter past arg_launch_bytes absent. A parameter that
   overlaps the one before it is recorded as a query error: the driver lays
   parameters out in declaration order, and the image is streamed in that
   order. It returns the end of the last parameter in the image, which is the
   params path's image length, and sets *full to that length unbounded. */
static uint64_t arg_dispositions(const struct arg_layout *l, void *const *have, signed char *why, uint64_t *full) {
	uint64_t size = 0, cursor = 0;
	*full = 0;
	for (unsigned i = 0; i < l->count; i++) {
		const struct arg_param *p = &l->p[i];
		uint64_t end = (uint64_t)p->offset + p->size;
		if (p->size == ARG_SIZE_UNKNOWN || p->offset < cursor) { why[i] = ARG_PARAM_INFO_ERROR; continue; }
		cursor = end;
		if (have != NULL && have[i] == NULL) { why[i] = ARG_NULL_PARAM; continue; }
		if (end > *full) *full = end;
		if (end > arg_launch_bytes) { why[i] = ARG_LAUNCH_BOUND; continue; }
		why[i] = ARG_KNOWN;
		if (end > size) size = end;
	}
	return size;
}

/* arg_layout_json writes the layout as "params":[...]: each parameter's
   index, device offset and size, and its reason when its bytes are not in the
   image. It counts each absence in absent. */
static int arg_layout_json(struct arg_writer *w, const struct arg_layout *l, const signed char *why, _Atomic uint64_t *absent) {
	if (arg_append(w, ",\"params\":[") != 0) return -1;
	for (unsigned i = 0; i < l->count; i++) {
		const struct arg_param *p = &l->p[i];
		const char *sep = i ? "," : "";
		int r;
		if (p->size == ARG_SIZE_UNKNOWN) r = arg_append(w, "%s{\"index\":%u,\"absent\":\"%s\"}", sep, i, arg_reason_names[why[i]]);
		else if (why[i] != ARG_KNOWN) r = arg_append(w, "%s{\"index\":%u,\"offset\":%u,\"size\":%u,\"absent\":\"%s\"}", sep, i, p->offset, p->size, arg_reason_names[why[i]]);
		else r = arg_append(w, "%s{\"index\":%u,\"offset\":%u,\"size\":%u}", sep, i, p->offset, p->size);
		if (r != 0) return -1;
		if (why[i] != ARG_KNOWN) atomic_fetch_add(&absent[why[i]], 1);
	}
	if (l->beyond) atomic_fetch_add(&absent[ARG_PARAM_LIMIT], 1);
	return arg_append(w, "],\"params_beyond\":%s", l->beyond ? "true" : "false");
}

/* arg_extra finds the buffer in an extra array, or reports it malformed. */
static int arg_extra(void **extra, const unsigned char **buffer, size_t *size) {
	const void *pointer = NULL;
	const size_t *sizep = NULL;
	for (int i = 0; i < 2 * ARG_EXTRA_PAIRS; i += 2) {
		if (extra[i] == CU_LAUNCH_PARAM_END) {
			if (pointer == NULL || sizep == NULL) return -1;
			*buffer = pointer;
			*size = *sizep;
			return 0;
		}
		if (extra[i] == CU_LAUNCH_PARAM_BUFFER_POINTER) pointer = extra[i + 1];
		else if (extra[i] == CU_LAUNCH_PARAM_BUFFER_SIZE) sizep = extra[i + 1];
		else return -1;
	}
	return -1;
}

/* arg_launch records one launch's arguments by the layout l. The
   kernelParams path is path 0, extra path 1; a launch with both is one the
   driver refuses, and is recorded by its kernelParams. nest, if not NULL,
   says the record stands for a deferred runtime launch; see arg_deferred.
   cap is the launch's capture state, written on an args record and ignored
   on a snapshot.
   g, if not NULL, says the record is a graph node snapshot and gives its
   head; correlation is then the API call that set the parameters. The
   caller counts the launch.

   The record goes to the args queue, never the ring, and the launch never
   waits for room: with too few free slots for every part the record could
   take, it is queue_full, decided before the capture's budget is charged.
   A snapshot the budget has no room for is still written, without bytes,
   because its absence would let the reader apply the snapshot before it. */
static void arg_launch(const char *domain, CUpti_CallbackId cbid, uint32_t correlation, const struct arg_layout *l, void **params, void **extra, const struct arg_nest *nest, const struct arg_graph *g, struct arg_capture cap) {
	int path = params == NULL && extra != NULL;
	const char *gabsent = g != NULL ? g->absent : NULL;
	const unsigned char *buffer = NULL;
	size_t buffer_size = 0;
	int malformed = gabsent == NULL && path == 1 && arg_extra(extra, &buffer, &buffer_size) != 0;
	/* The image is the device-side parameter layout: the extra buffer as
	   given, or each parameter at its offset. full is its length unbounded,
	   size the bytes copied. */
	signed char why[ARG_PARAMS_MAX] = {0};
	uint64_t full = 0, size = 0;
	if (gabsent == NULL && l->reason == ARG_KNOWN && (path == 1 || params != NULL)) size = arg_dispositions(l, path == 0 ? params : NULL, why, &full);
	if (gabsent != NULL) {
		full = size = 0;
	} else if (path == 1) {
		full = buffer_size;
		size = full < arg_launch_bytes ? full : arg_launch_bytes;
	} else if (l->reason != ARG_KNOWN || params == NULL) {
		full = size = 0;
	}
	_Atomic uint64_t *absent = g != NULL ? graph_layout_absent : arg_absent;
	pthread_mutex_lock(&args_mu);
	size_t head = atomic_load(&args_published), used = head - atomic_load(&args_taken);
	size_t need = arg_parts_bound(size, g != NULL);
	if (args_capacity - used < need) {
		arg_refuse(domain, cbid, correlation, path, full, size, g, cap);
		pthread_mutex_unlock(&args_mu);
		return;
	}
	if (!arg_reserve(size)) {
		if (g == NULL) {
			pthread_mutex_unlock(&args_mu);
			atomic_fetch_add(&arg_capture_bound, 1);
			return;
		}
		atomic_fetch_add(&graph_capture_bound, 1);
		gabsent = "capture_bound";
		size = 0;
	}
	struct arg_writer w;
	w.correlation = correlation;
	w.snapshot = g != NULL ? g->snapshot : 0;
	w.part = 0;
	w.offset = 0;
	w.head = head;
	w.room = need;
	w.parts = 0;
	w.torn = 0;
	int n;
	if (g != NULL) {
		n = snprintf(w.buf, sizeof(w.buf), "{\"kind\":\"graph_args\",\"snapshot\":%" PRIu64 ",\"event\":\"%s\",\"correlation\":%u,\"domain\":\"%s\",\"cbid\":%u,\"exec_id\":%u,\"node_id\":%" PRIu64 ",\"template_node_id\":%" PRIu64,
			g->snapshot, graph_events[g->event], correlation, domain, (unsigned)cbid, g->exec_id, g->node_id, g->template_node_id);
		if (n > 0 && (size_t)n < sizeof(w.buf)) {
			w.n = (size_t)n;
			int ok = (!g->tools_known || arg_append(&w, ",\"tools_id\":%" PRIu64, g->tools_id) == 0) &&
				arg_append(&w, ",\"function\":%" PRIu64 ",\"module_id\":%u,\"grid\":[%u,%u,%u],\"block\":[%u,%u,%u],\"shared_memory\":%u,\"device_updatable\":%s,\"device_launch\":%s,\"path\":\"%s\",\"size\":%" PRIu64 ",\"full_size\":%" PRIu64,
					(uint64_t)(uintptr_t)g->function, g->module, g->grid[0], g->grid[1], g->grid[2], g->block[0], g->block[1], g->block[2], g->shared,
					g->device_updatable ? "true" : "false", g->device_launch ? "true" : "false", path ? "extra" : "params", size, full) == 0;
			n = ok ? (int)w.n : -1;
		}
	} else {
		char capture[64];
		(void)arg_capture_field(capture, sizeof capture, cap);
		n = snprintf(w.buf, sizeof(w.buf), "{\"kind\":\"args\",\"correlation\":%u,\"domain\":\"%s\",\"cbid\":%u,\"path\":\"%s\",\"size\":%" PRIu64 ",\"full_size\":%" PRIu64 "%s",
			correlation, domain, (unsigned)cbid, path ? "extra" : "params", size, full, capture);
	}
	if (n < 0 || (size_t)n >= sizeof(w.buf)) {
		pthread_mutex_unlock(&args_mu);
		(void)payload_overflow("args");
		return;
	}
	w.n = (size_t)n;
	int ok = 1;
	if (nest != NULL) {
		ok = arg_append(&w, ",\"runtime_cbid\":%u,\"runtime_absent\":\"%s\"", (unsigned)nest->runtime_cbid, arg_reason_names[nest->runtime_reason]) == 0;
		if (ok && nest->nested_correlation != correlation)
			ok = arg_append(&w, ",\"nested_correlation\":%u", nest->nested_correlation) == 0;
		if (ok && nest->nested_reason != ARG_KNOWN)
			ok = arg_append(&w, ",\"nested_absent\":\"%s\",\"nested_result\":%d", arg_reason_names[nest->nested_reason], nest->nested_result) == 0;
	}
	if (!ok) {
		pthread_mutex_unlock(&args_mu);
		(void)payload_overflow("args");
		return;
	}
	if (gabsent != NULL) {
		ok = arg_append(&w, ",\"params\":null,\"absent\":\"%s\"", gabsent) == 0;
	} else if (malformed) {
		atomic_fetch_add(&absent[ARG_EXTRA_MALFORMED], 1);
		ok = arg_append(&w, ",\"params\":null,\"absent\":\"%s\"", arg_reason_names[ARG_EXTRA_MALFORMED]) == 0;
	} else if (l->reason != ARG_KNOWN) {
		/* No layout. The params path then has no bytes; extra still has its
		   buffer, and only decoding it by parameter waits on a layout from
		   elsewhere. */
		atomic_fetch_add(&absent[l->reason], 1);
		ok = arg_append(&w, path ? ",\"params\":null,\"layout_absent\":\"%s\"" : ",\"params\":null,\"absent\":\"%s\"", arg_reason_names[l->reason]) == 0;
	} else if (path == 0 && params == NULL && l->count > 0) {
		atomic_fetch_add(&absent[ARG_NO_ARGS], 1);
		ok = arg_append(&w, ",\"params\":null,\"absent\":\"%s\"", arg_reason_names[ARG_NO_ARGS]) == 0;
	} else {
		ok = arg_layout_json(&w, l, why, absent) == 0;
	}
	if (!ok || arg_append(&w, ",\"part\":0,\"offset\":0,\"hex\":\"") != 0) {
		pthread_mutex_unlock(&args_mu);
		(void)payload_overflow("args");
		return;
	}
	if (g != NULL) {
		if (gabsent == NULL) atomic_fetch_add(&graph_recorded, 1);
	} else {
		atomic_fetch_add(&arg_recorded, 1);
		atomic_fetch_add(&arg_paths[path], 1);
		if (full > size) atomic_fetch_add(&arg_truncated, 1);
	}
	if (gabsent != NULL) {
		/* No bytes. */
	} else if (path == 1) {
		arg_put(&w, buffer, (size_t)size);
	} else if (params != NULL && l->reason == ARG_KNOWN) {
		/* Padding, and the bytes of an absent parameter inside the image,
		   are zero: the layout says which bytes are real. */
		for (unsigned i = 0; i < l->count; i++) {
			if (why[i] != ARG_KNOWN) continue;
			arg_put(&w, NULL, l->p[i].offset - w.offset);
			arg_put(&w, params[i], l->p[i].size);
		}
	}
	arg_flush(&w, 1);
	if (w.torn) {
		pthread_mutex_unlock(&args_mu);
		(void)payload_overflow("args");
		return;
	}
	atomic_store(&args_published, head + w.parts);
	if (used + w.parts > args_high_water) args_high_water = used + w.parts;
	pthread_mutex_unlock(&args_mu);
	atomic_fetch_add(&arg_records, w.parts);
	atomic_fetch_add(&offered_count, w.parts);
	count_kind(offered_by_kind, KIND_ARGS, w.parts);
	wake_drain();
}

/* arg_absent_at_exit records a deferred runtime launch no nested driver
   launch recorded, as absent for its own reason. */
static void arg_absent_at_exit(void) {
	struct arg_layout l = {.reason = arg_deferred.reason, .result = CUDA_SUCCESS};
	arg_deferred.on = 0;
	arg_launch("runtime", arg_deferred.cbid, arg_deferred.correlation, &l, NULL, NULL, NULL, NULL, arg_deferred.capture);
}

/* args_callback copies the arguments of a launch at its API entry. It
   returns nothing and reports nothing: a launch it does not recognize is not
   one it was armed for. */
static void args_callback(CUpti_CallbackDomain domain, CUpti_CallbackId cbid, const CUpti_CallbackData *data) {
	const void *fn = NULL;
	void **params = NULL, **extra = NULL;
	CUstream stream = NULL;
	if (domain == CUPTI_CB_DOMAIN_RUNTIME_API) {
		switch (cbid) {
		case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000:
		case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_ptsz_v7000:
		case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_v9000:
		case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_ptsz_v9000:
		case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_v11060:
		case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_ptsz_v11060:
			break;
		default:
			return;
		}
		if (data->callbackSite == CUPTI_API_EXIT) {
			if (arg_runtime_depth > 0 && --arg_runtime_depth == 0 && arg_deferred.on) arg_absent_at_exit();
			return;
		}
		if (arg_runtime_depth++ > 0 || data->functionParams == NULL) return;
		if (cbid == CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_v11060 || cbid == CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_ptsz_v11060) {
			const cudaLaunchKernelExC_v11060_params *p = data->functionParams;
			fn = p->func;
			params = p->args;
			if (p->config != NULL) stream = (CUstream)p->config->stream;
		} else if (cbid == CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_v9000 || cbid == CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_ptsz_v9000) {
			const cudaLaunchCooperativeKernel_v9000_params *p = data->functionParams;
			fn = p->func;
			params = p->args;
			stream = (CUstream)p->stream;
		} else {
			const cudaLaunchKernel_v7000_params *p = data->functionParams;
			fn = p->func;
			params = p->args;
			stream = (CUstream)p->stream;
		}
		int ptsz = cbid == CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_ptsz_v7000 || cbid == CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_ptsz_v9000 ||
			cbid == CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_ptsz_v11060;
		uint64_t enter = diag_enabled ? now_ns() : 0;
		struct arg_layout l;
		int queried = arg_layout_of(fn, 1, &l);
		struct arg_capture cap = arg_capture_of(stream, ptsz);
		atomic_fetch_add(&arg_launches, 1);
		if (l.reason == ARG_UNRESOLVED || l.reason == ARG_UNCLASSIFIED) {
			arg_deferred.on = 1;
			arg_deferred.cbid = cbid;
			arg_deferred.correlation = data->correlationId;
			arg_deferred.reason = l.reason;
			arg_deferred.capture = cap;
		} else {
			arg_launch("runtime", cbid, data->correlationId, &l, params, NULL, NULL, NULL, cap);
		}
		if (diag_enabled) diag_copy_note(enter, now_ns(), data->correlationId, queried);
		return;
	}
	if (domain != CUPTI_CB_DOMAIN_DRIVER_API || data->callbackSite != CUPTI_API_ENTER) return;
	switch (cbid) {
	case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel:
	case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz:
	case CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel:
	case CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz:
	case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx:
	case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz:
		break;
	default:
		return;
	}
	if (arg_runtime_depth > 0) atomic_fetch_add(&arg_nested, 1);
	if (arg_runtime_depth > 0 && !arg_deferred.on) return;
	if (data->functionParams == NULL) return;
	if (cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx || cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz) {
		const cuLaunchKernelEx_params *p = data->functionParams;
		fn = p->f;
		params = p->kernelParams;
		extra = p->extra;
		if (p->config != NULL) stream = p->config->hStream;
	} else if (cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel || cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz) {
		const cuLaunchCooperativeKernel_params *p = data->functionParams;
		fn = p->f;
		params = p->kernelParams;
		stream = p->hStream;
	} else {
		const cuLaunchKernel_params *p = data->functionParams;
		fn = p->f;
		params = p->kernelParams;
		extra = p->extra;
		stream = p->hStream;
	}
	uint64_t enter = diag_enabled ? now_ns() : 0;
	struct arg_layout l;
	int queried = arg_layout_of(fn, 0, &l);
	uint32_t correlation = data->correlationId;
	if (arg_runtime_depth == 0) {
		int ptsz = cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz || cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz ||
			cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz;
		atomic_fetch_add(&arg_launches, 1);
		arg_launch("driver", cbid, correlation, &l, params, extra, NULL, NULL, arg_capture_of(stream, ptsz));
	} else {
		/* The deferred runtime launch, recorded here and only here. A
		   driver that cannot give this CUfunction's layout leaves it absent
		   for its own reason, the driver's error alongside: its sizes are
		   never guessed. */
		struct arg_nest nest = {arg_deferred.cbid, arg_deferred.reason, correlation, l.reason, l.result};
		correlation = arg_deferred.correlation;
		arg_deferred.on = 0;
		if (l.reason == ARG_KNOWN) {
			atomic_fetch_add(&arg_nested_captured, 1);
			arg_launch("driver", cbid, correlation, &l, params, extra, &nest, NULL, arg_deferred.capture);
		} else {
			struct arg_layout rl = {.reason = nest.runtime_reason, .result = CUDA_SUCCESS};
			atomic_fetch_add(&arg_nested_absent, 1);
			arg_launch("runtime", nest.runtime_cbid, correlation, &rl, NULL, NULL, &nest, NULL, arg_deferred.capture);
		}
	}
	if (diag_enabled) diag_copy_note(enter, now_ns(), correlation, queried);
}

/* Graph kernel-node arguments. A graph's kernels launch with no launch call
   on the stack: a replay is one cuGraphLaunch, and each kernel record of it
   carries that call's correlation id, its graphId and the graphNodeId of the
   node that launched it. The node's arguments were set earlier, by the host,
   when the graph was instantiated and at each later update of the executable
   graph, so that is where they are copied: each such call records a
   snapshot of the node's parameters, and the reader gives a replayed kernel
   the snapshot of its node that was in effect when the replay was launched.

   Identity. A kernel record's graphNodeId is the id CUPTI gives the node of
   the executable graph, the one cuptiGetGraphNodeId reports for that node's
   handle; cupti_activity.h calls both "the unique ID of the graph node".
   The CUDA API never returns an executable node. CUPTI hands each one to the
   GRAPHNODE_CLONED resource callback as instantiation copies it from a node
   of the template graph, which it names as originalNode. graph_nodes keeps
   that pair, keyed by the executable graph and the template node, because
   that is what an update names: cuGraphExecKernelNodeSetParams takes "a
   kernel node from the graph from which graphExec was instantiated".

   Order. A snapshot carries the correlation id of the call that took it.
   CUPTI numbers API calls in the order they are made, the order the launch
   slots rely on too, so a snapshot holds for the replays whose correlation
   is greater, until the node's next snapshot.

   What stays unknown is said so and counted, never guessed:
   - cuGraphExecUpdate pairs the new graph's nodes with the executable's by
     a rule the API does not document, so it records one snapshot for the
     whole executable graph, absent exec_update, and the reader holds each
     of its nodes unknown until that node's next snapshot;
   - a node that may be updated from the device
     (CU_LAUNCH_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE) can change with no
     host call at all, and a graph instantiated for device launch can be
     replayed by a kernel, with no host correlation to order the replay by.
     Snapshots say so, as device_updatable and device_launch, and with CUDA
     13 so does a kernel record CUPTI marks as device launched;
   - a node the table had no room for, an update of a node the table does
     not hold, and parameters the driver would not return are recorded
     without bytes.

   The parameters are read from the template node with
   cuGraphKernelNodeGetParams in the instantiation's exit callback, and the
   bytes copied as a launch's are: by the layout of the node's function,
   only the parameters, never what they point at, through the args queue and
   under the same bounds. All of it rides on argument capture; with that off
   none of these callbacks is enabled. */
#ifndef GRAPH_NODES
#define GRAPH_NODES 8192
#endif
enum { GRAPH_FREE, GRAPH_PENDING, GRAPH_LIVE };
struct graph_node {
	const void *exec, *tmpl, *node; /* executable graph, template node, executable node */
	const void *owner;              /* the instantiating thread, while pending */
	uint64_t node_id;
	uint8_t state, device_updatable, device_launch;
};
static pthread_mutex_t graph_mu = PTHREAD_MUTEX_INITIALIZER;
static struct graph_node graph_nodes[GRAPH_NODES];
static unsigned graph_node_count, graph_node_high_water, graph_node_hint; /* under graph_mu */
static int graph_args_enabled;
static _Atomic uint64_t graph_instantiates;  /* instantiations that succeeded */
static _Atomic uint64_t graph_kernel_nodes;  /* kernel nodes they cloned */
static _Atomic uint64_t graph_table_full;    /* of those, the ones the table had no room for */
static _Atomic uint64_t graph_updates;       /* host updates of a node the table holds */
static _Atomic uint64_t graph_unmapped;      /* and of one it does not */
static _Atomic uint64_t graph_exec_updates;  /* whole-graph updates, which leave every node unknown */
static _Atomic uint64_t graph_device_updatable, graph_device_launch;
static _Atomic uint64_t graph_params_error;  /* nodes whose parameters the driver would not return */
static _Atomic uint64_t graph_runtime_unread; /* runtime cudaGraphExecNodeSetParams not seen at the driver */

/* The instantiation on this thread's stack, as its outermost call named it,
   and the runtime update on it, which its nested driver call records when
   there is one. */
static _Thread_local struct { unsigned depth; uint32_t correlation; CUpti_CallbackId cbid; int runtime; } graph_instantiating;
static _Thread_local struct { unsigned depth; uint32_t correlation; int recorded; } graph_updating;

typedef CUresult (*graph_node_params_fn)(CUgraphNode, CUDA_KERNEL_NODE_PARAMS_v2 *);
typedef CUresult (*graph_node_attribute_fn)(CUgraphNode, CUkernelNodeAttrID, CUkernelNodeAttrValue *);
typedef CUresult (*graph_tools_id_fn)(CUgraphNode, unsigned long long *);
static pthread_once_t graph_entries_once = PTHREAD_ONCE_INIT;
static graph_node_params_fn fn_graph_node_params;
static graph_node_attribute_fn fn_graph_node_attribute;
static graph_tools_id_fn fn_graph_tools_id;

static void load_graph_entries(void) {
	/* cuda.h has named cuGraphKernelNodeGetParams _v2 since CUDA 12.0.
	   cuGraphNodeGetToolsId is new in CUDA 13.1; it is a cross-check of
	   the CUPTI node id, recorded where the driver has it. */
	*(void **)(&fn_graph_node_params) = driver_symbol("cuGraphKernelNodeGetParams_v2");
	*(void **)(&fn_graph_node_attribute) = driver_symbol("cuGraphKernelNodeGetAttribute");
	*(void **)(&fn_graph_tools_id) = driver_symbol("cuGraphNodeGetToolsId");
}

static uint64_t graph_number(void) { return atomic_fetch_add(&graph_snapshots, 1) + 1; }

static uint32_t graph_exec_id(const void *exec) {
	uint32_t id = 0;
	if (exec == NULL || cuptiGetGraphExecId((CUgraphExec)(uintptr_t)exec, &id) != CUPTI_SUCCESS) return 0;
	return id;
}

static uint64_t graph_node_id(const void *node) {
	uint64_t id = 0;
	if (node == NULL || cuptiGetGraphNodeId((CUgraphNode)(uintptr_t)node, &id) != CUPTI_SUCCESS) return 0;
	return id;
}

/* graph_unknown records snapshot g without arguments, for reason why. */
static void graph_unknown(const char *domain, CUpti_CallbackId cbid, uint32_t correlation, struct arg_graph *g, const char *why) {
	struct arg_layout l = {.reason = ARG_KNOWN, .result = CUDA_SUCCESS};
	g->absent = why;
	arg_launch(domain, cbid, correlation, &l, NULL, NULL, NULL, g, (struct arg_capture){0});
}

/* graph_params is a kernel node's parameters, from whichever struct the
   call that set them takes. */
struct graph_params {
	const void *function;
	unsigned grid[3], block[3], shared;
	void **kernel_params, **extra;
};

/* _v2 and _v3 have the same members: a node launches kern only when func
   is NULL. */
#define KERNEL_NODE_PARAMS(k) ((struct graph_params){(k)->func != NULL ? (const void *)(k)->func : (const void *)(k)->kern, \
	{(k)->gridDimX, (k)->gridDimY, (k)->gridDimZ}, {(k)->blockDimX, (k)->blockDimY, (k)->blockDimZ}, (k)->sharedMemBytes, (k)->kernelParams, (k)->extra})

/* graph_snapshot records snapshot g of a kernel node's parameters p: the
   function, its module, the geometry and, by the function's layout, the
   argument bytes. runtime says p's function is a runtime handle, a host
   stub or a cudaKernel_t, as cudaGraphExecKernelNodeSetParams passes. */
static void graph_snapshot(const char *domain, CUpti_CallbackId cbid, uint32_t correlation, struct arg_graph *g, const struct graph_params *p, int runtime) {
	g->function = p->function;
	memcpy(g->grid, p->grid, sizeof(g->grid));
	memcpy(g->block, p->block, sizeof(g->block));
	g->shared = p->shared;
	g->module = 0;
	if (modules_enabled && p->function != NULL) {
		g->module = function_module(p->function);
		if (g->module == 0 && !function_known(p->function, runtime)) g->module = resolve_function_module(p->function, runtime);
	}
	struct arg_layout l;
	(void)arg_layout_of(p->function, runtime, &l);
	arg_launch(domain, cbid, correlation, &l, p->kernel_params, p->extra, NULL, g, (struct arg_capture){0});
}

/* graph_cloned keeps an executable kernel node an instantiation on this
   thread just cloned, until the instantiation returns. A node with no room
   is recorded now, as table_full. */
static void graph_cloned(const CUpti_GraphData *g) {
	if (graph_instantiating.depth == 0 || g == NULL || g->node == NULL || g->originalNode == NULL || g->nodeType != CU_GRAPH_NODE_TYPE_KERNEL) return;
	atomic_fetch_add(&graph_kernel_nodes, 1);
	uint64_t id = graph_node_id(g->node);
	pthread_mutex_lock(&graph_mu);
	unsigned i = GRAPH_NODES;
	if (graph_node_count < GRAPH_NODES) {
		for (unsigned n = 0; n < GRAPH_NODES; n++) {
			unsigned j = (graph_node_hint + n) % GRAPH_NODES;
			if (graph_nodes[j].state == GRAPH_FREE) { i = j; break; }
		}
	}
	if (i < GRAPH_NODES) {
		graph_nodes[i] = (struct graph_node){g->graphExec, g->originalNode, g->node, &graph_instantiating, id, GRAPH_PENDING, 0, 0};
		graph_node_hint = (i + 1) % GRAPH_NODES;
		if (++graph_node_count > graph_node_high_water) graph_node_high_water = graph_node_count;
	}
	pthread_mutex_unlock(&graph_mu);
	if (i < GRAPH_NODES) return;
	atomic_fetch_add(&graph_table_full, 1);
	struct arg_graph a = {.snapshot = graph_number(), .event = GRAPH_INSTANTIATE, .node_id = id, .template_node_id = graph_node_id(g->originalNode)};
	graph_unknown(graph_instantiating.runtime ? "runtime" : "driver", graph_instantiating.cbid, graph_instantiating.correlation, &a, "table_full");
}

/* graph_instantiated records a snapshot of each kernel node the
   instantiation on this thread cloned, now that it has returned. ok says it
   succeeded, exec is the executable graph it made, if its parameters say,
   and flags its instantiation flags. outer says this is the exit of the
   outermost call, a runtime call's exit after its driver call's. */
static void graph_instantiated(int ok, const void *exec, uint64_t flags, int outer) {
	const void *me = &graph_instantiating;
	const char *domain = graph_instantiating.runtime ? "runtime" : "driver";
	CUpti_CallbackId cbid = graph_instantiating.cbid;
	uint32_t correlation = graph_instantiating.correlation;
	int device_launch = (flags & CUDA_GRAPH_INSTANTIATE_FLAG_DEVICE_LAUNCH) != 0;
	pthread_once(&graph_entries_once, load_graph_entries);
	pthread_mutex_lock(&graph_mu);
	for (unsigned i = 0; i < GRAPH_NODES; i++) {
		struct graph_node *e = &graph_nodes[i];
		if (e->state != GRAPH_PENDING || e->owner != me) continue;
		if (!ok) {
			e->state = GRAPH_FREE;
			graph_node_count--;
			continue;
		}
		if (exec != NULL) e->exec = exec;
		e->state = GRAPH_LIVE;
		e->owner = NULL;
		e->device_launch = (uint8_t)device_launch;
		struct graph_node n = *e;
		pthread_mutex_unlock(&graph_mu);

		struct arg_graph g = {.snapshot = graph_number(), .event = GRAPH_INSTANTIATE, .exec_id = graph_exec_id(n.exec), .node_id = n.node_id, .template_node_id = graph_node_id(n.tmpl), .device_launch = device_launch};
		CUDA_KERNEL_NODE_PARAMS_v2 kp;
		memset(&kp, 0, sizeof(kp));
		CUresult r = CUDA_SUCCESS;
		resolving = 1;
		unsigned long long tools = 0;
		if (fn_graph_tools_id != NULL && fn_graph_tools_id((CUgraphNode)(uintptr_t)n.node, &tools) == CUDA_SUCCESS) {
			g.tools_id = tools;
			g.tools_known = 1;
		}
		if (fn_graph_node_params != NULL) r = fn_graph_node_params((CUgraphNode)(uintptr_t)n.tmpl, &kp);
		CUkernelNodeAttrValue v;
		memset(&v, 0, sizeof(v));
		if (fn_graph_node_attribute != NULL && fn_graph_node_attribute((CUgraphNode)(uintptr_t)n.tmpl, CU_LAUNCH_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE, &v) == CUDA_SUCCESS)
			g.device_updatable = v.deviceUpdatableKernelNode.deviceUpdatable != 0;
		resolving = 0;
		if (g.device_updatable) atomic_fetch_add(&graph_device_updatable, 1);
		if (device_launch) atomic_fetch_add(&graph_device_launch, 1);
		if (fn_graph_node_params == NULL) {
			atomic_fetch_add(&graph_params_error, 1);
			graph_unknown(domain, cbid, correlation, &g, "no_node_params");
		} else if (r != CUDA_SUCCESS) {
			atomic_fetch_add(&graph_params_error, 1);
			graph_unknown(domain, cbid, correlation, &g, "node_params_error");
		} else {
			struct graph_params p = KERNEL_NODE_PARAMS(&kp);
			graph_snapshot(domain, cbid, correlation, &g, &p, 0);
		}

		pthread_mutex_lock(&graph_mu);
		if (e->state == GRAPH_LIVE && e->node == n.node) e->device_updatable = (uint8_t)g.device_updatable;
	}
	pthread_mutex_unlock(&graph_mu);
	if (ok && outer) atomic_fetch_add(&graph_instantiates, 1);
}

/* graph_destroyed forgets the nodes of an executable graph. */
static void graph_destroyed(const void *exec) {
	pthread_mutex_lock(&graph_mu);
	for (unsigned i = 0; i < GRAPH_NODES; i++) {
		if (graph_nodes[i].state != GRAPH_LIVE || graph_nodes[i].exec != exec) continue;
		graph_nodes[i].state = GRAPH_FREE;
		graph_node_count--;
	}
	pthread_mutex_unlock(&graph_mu);
}

/* graph_set_params records a host update of one kernel node of exec, named
   by its template node, to parameters p; p is NULL for a runtime call whose
   parameters the agent does not read, which leaves the node unknown. */
static void graph_set_params(int runtime, CUpti_CallbackId cbid, uint32_t correlation, int event, const void *exec, const void *tmpl, const struct graph_params *p) {
	const char *domain = runtime ? "runtime" : "driver";
	struct arg_graph g = {.event = event, .exec_id = graph_exec_id(exec), .template_node_id = graph_node_id(tmpl)};
	int found = 0;
	pthread_mutex_lock(&graph_mu);
	for (unsigned i = 0; i < GRAPH_NODES; i++) {
		const struct graph_node *e = &graph_nodes[i];
		if (e->state != GRAPH_LIVE || e->exec != exec || e->tmpl != tmpl) continue;
		g.node_id = e->node_id;
		g.device_updatable = e->device_updatable;
		g.device_launch = e->device_launch;
		found = 1;
		break;
	}
	pthread_mutex_unlock(&graph_mu);
	if (!found && p == NULL) return; /* not a kernel node this agent holds, as far as it can tell */
	g.snapshot = graph_number();
	if (!found) {
		atomic_fetch_add(&graph_unmapped, 1);
		graph_unknown(domain, cbid, correlation, &g, "unmapped");
		return;
	}
	atomic_fetch_add(&graph_updates, 1);
	if (p == NULL) {
		atomic_fetch_add(&graph_runtime_unread, 1);
		graph_unknown(domain, cbid, correlation, &g, "runtime_node_params");
		return;
	}
	graph_snapshot(domain, cbid, correlation, &g, p, runtime);
}

/* graph_exec_updated records that every node of exec now has parameters
   the agent cannot pair with a node; see "What stays unknown" above. */
static void graph_exec_updated(int runtime, CUpti_CallbackId cbid, uint32_t correlation, const void *exec) {
	struct arg_graph g = {.snapshot = graph_number(), .event = GRAPH_EXEC_UPDATE, .exec_id = graph_exec_id(exec)};
	atomic_fetch_add(&graph_exec_updates, 1);
	graph_unknown(runtime ? "runtime" : "driver", cbid, correlation, &g, "exec_update");
}

static struct graph_params kernel_node_params_v1(const CUDA_KERNEL_NODE_PARAMS_v1 *k) {
	return (struct graph_params){k->func, {k->gridDimX, k->gridDimY, k->gridDimZ}, {k->blockDimX, k->blockDimY, k->blockDimZ}, k->sharedMemBytes, k->kernelParams, k->extra};
}


/* graph_args_callback follows the host calls that set graph kernel nodes'
   parameters. Instantiation keeps its depth on entry, so the nodes its
   GRAPHNODE_CLONED callbacks report are known to be its, and records them
   at its first exit, which for a runtime call is the driver call inside
   it. A runtime update is recorded by its nested driver call when there is
   one, under the runtime call's correlation id, and at its own exit
   otherwise: once either way. */
static void graph_args_callback(CUpti_CallbackDomain domain, CUpti_CallbackId cbid, const CUpti_CallbackData *data) {
	if (resolving) return;
	int runtime = domain == CUPTI_CB_DOMAIN_RUNTIME_API;
	if (!runtime && domain != CUPTI_CB_DOMAIN_DRIVER_API) return;
	int enter = data->callbackSite == CUPTI_API_ENTER;
	int ok = !enter && data->functionReturnValue != NULL && *(const int *)data->functionReturnValue == 0;
	const void *params = data->functionParams;
	const void *exec = NULL;
	uint64_t flags = 0;
	enum { NONE, INSTANTIATE, DESTROY, SET, UPDATE } call = NONE;
	if (runtime) {
		switch (cbid) {
		case CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiate_v10000:
			call = INSTANTIATE; /* CUDA 12 headers no longer describe its parameters */
			break;
		case CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiate_v12000:
			call = INSTANTIATE;
			if (ok && params != NULL) {
				const cudaGraphInstantiate_v12000_params *p = params;
				if (p->pGraphExec != NULL) exec = *p->pGraphExec;
				flags = p->flags;
			}
			break;
		case CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiateWithFlags_v11040:
			call = INSTANTIATE;
			if (ok && params != NULL) {
				const cudaGraphInstantiateWithFlags_v11040_params *p = params;
				if (p->pGraphExec != NULL) exec = *p->pGraphExec;
				flags = p->flags;
			}
			break;
		case CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiateWithParams_v12000:
		case CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiateWithParams_ptsz_v12000:
			call = INSTANTIATE;
			if (ok && params != NULL) {
				const cudaGraphInstantiateWithParams_v12000_params *p = params;
				if (p->pGraphExec != NULL) exec = *p->pGraphExec;
				if (p->instantiateParams != NULL) flags = p->instantiateParams->flags;
			}
			break;
		case CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecDestroy_v10000:
			call = DESTROY;
			if (params != NULL) exec = ((const cudaGraphExecDestroy_v10000_params *)params)->graphExec;
			break;
		case CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecKernelNodeSetParams_v10010:
		case CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecNodeSetParams_v12020:
		case CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecUpdate_v10020:
			call = SET;
			break;
		default:
			return;
		}
	} else {
		switch (cbid) {
		case CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiate:
		case CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiate_v2:
			call = INSTANTIATE;
			if (ok && params != NULL) {
				const cuGraphInstantiate_v2_params *p = params;
				if (p->phGraphExec != NULL) exec = *p->phGraphExec;
			}
			break;
		case CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithFlags:
			call = INSTANTIATE;
			if (ok && params != NULL) {
				const cuGraphInstantiateWithFlags_params *p = params;
				if (p->phGraphExec != NULL) exec = *p->phGraphExec;
				flags = p->flags;
			}
			break;
		case CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithParams:
		case CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithParams_ptsz:
			call = INSTANTIATE;
			if (ok && params != NULL) {
				const cuGraphInstantiateWithParams_params *p = params;
				if (p->phGraphExec != NULL) exec = *p->phGraphExec;
				if (p->instantiateParams != NULL) flags = p->instantiateParams->flags;
			}
			break;
		case CUPTI_DRIVER_TRACE_CBID_cuGraphExecDestroy:
			call = DESTROY;
			if (params != NULL) exec = ((const cuGraphExecDestroy_params *)params)->hGraphExec;
			break;
		case CUPTI_DRIVER_TRACE_CBID_cuGraphExecKernelNodeSetParams:
		case CUPTI_DRIVER_TRACE_CBID_cuGraphExecKernelNodeSetParams_v2:
		case CUPTI_DRIVER_TRACE_CBID_cuGraphExecNodeSetParams:
		case CUPTI_DRIVER_TRACE_CBID_cuGraphExecUpdate:
		case CUPTI_DRIVER_TRACE_CBID_cuGraphExecUpdate_v2:
			call = UPDATE;
			break;
		default:
			return;
		}
	}
	switch (call) {
	case INSTANTIATE:
		if (enter) {
			if (graph_instantiating.depth++ == 0) {
				graph_instantiating.correlation = data->correlationId;
				graph_instantiating.cbid = cbid;
				graph_instantiating.runtime = runtime;
			}
			return;
		}
		if (graph_instantiating.depth == 0) return;
		graph_instantiated(ok, exec, flags, graph_instantiating.depth == 1);
		graph_instantiating.depth--;
		return;
	case DESTROY:
		if (ok && exec != NULL) graph_destroyed(exec);
		return;
	case SET:
		/* A runtime update. */
		if (enter) {
			if (graph_updating.depth++ == 0) {
				graph_updating.correlation = data->correlationId;
				graph_updating.recorded = 0;
			}
			return;
		}
		/* A failed update leaves the parameters as they were, except that a
		   failed whole-graph update is held unknown as well: what it left
		   is not documented. */
		if (graph_updating.depth == 0 || --graph_updating.depth > 0 || graph_updating.recorded || params == NULL) return;
		if (!ok && cbid != CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecUpdate_v10020) return;
		if (cbid == CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecKernelNodeSetParams_v10010) {
			const cudaGraphExecKernelNodeSetParams_v10010_params *p = params;
			if (p->pNodeParams == NULL) return;
			const struct cudaKernelNodeParams *k = p->pNodeParams;
			struct graph_params gp = {k->func, {k->gridDim.x, k->gridDim.y, k->gridDim.z}, {k->blockDim.x, k->blockDim.y, k->blockDim.z}, k->sharedMemBytes, k->kernelParams, k->extra};
			graph_set_params(1, cbid, data->correlationId, GRAPH_SET_PARAMS, p->hGraphExec, p->node, &gp);
		} else if (cbid == CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecNodeSetParams_v12020) {
			/* Its struct names the function three ways by a type field
			   that changed in CUDA 13; the agent does not read it. */
			const cudaGraphExecNodeSetParams_v12020_params *p = params;
			graph_set_params(1, cbid, data->correlationId, GRAPH_NODE_SET_PARAMS, p->graphExec, p->node, NULL);
		} else {
			graph_exec_updated(1, cbid, data->correlationId, ((const cudaGraphExecUpdate_v10020_params *)params)->hGraphExec);
		}
		return;
	case UPDATE: {
		if (enter || params == NULL) return;
		if (!ok && cbid != CUPTI_DRIVER_TRACE_CBID_cuGraphExecUpdate && cbid != CUPTI_DRIVER_TRACE_CBID_cuGraphExecUpdate_v2) return;
		/* Inside a runtime update, this is it. */
		uint32_t correlation = data->correlationId;
		if (graph_updating.depth > 0) {
			if (graph_updating.recorded) return;
			graph_updating.recorded = 1;
			correlation = graph_updating.correlation;
		}
		if (cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphExecKernelNodeSetParams) {
			const cuGraphExecKernelNodeSetParams_params *p = params;
			if (p->nodeParams == NULL) return;
			struct graph_params gp = kernel_node_params_v1(p->nodeParams);
			graph_set_params(0, cbid, correlation, GRAPH_SET_PARAMS, p->hGraphExec, p->hNode, &gp);
		} else if (cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphExecKernelNodeSetParams_v2) {
			const cuGraphExecKernelNodeSetParams_v2_params *p = params;
			if (p->nodeParams == NULL) return;
			struct graph_params gp = KERNEL_NODE_PARAMS(p->nodeParams);
			graph_set_params(0, cbid, correlation, GRAPH_SET_PARAMS, p->hGraphExec, p->hNode, &gp);
		} else if (cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphExecNodeSetParams) {
			const cuGraphExecNodeSetParams_params *p = params;
			if (p->nodeParams == NULL || p->nodeParams->type != CU_GRAPH_NODE_TYPE_KERNEL) return;
			struct graph_params gp = KERNEL_NODE_PARAMS(&p->nodeParams->kernel);
			graph_set_params(0, cbid, correlation, GRAPH_NODE_SET_PARAMS, p->hGraphExec, p->hNode, &gp);
		} else if (cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphExecUpdate) {
			graph_exec_updated(0, cbid, correlation, ((const cuGraphExecUpdate_params *)params)->hGraphExec);
		} else {
			graph_exec_updated(0, cbid, correlation, ((const cuGraphExecUpdate_v2_params *)params)->hGraphExec);
		}
		return;
	}
	default:
		return;
	}
}

/* format_graph_args writes the graph counters as a JSON object. snapshots
   is every snapshot numbered; recorded those with a layout, and the rest
   are absent for a reason the reader sees on the record, except
   queue_full_unlisted, which have no record. */
static int format_graph_args(char *buf, size_t size) {
	pthread_mutex_lock(&graph_mu);
	unsigned high_water = graph_node_high_water;
	pthread_mutex_unlock(&graph_mu);
	int n = snprintf(buf, size, "{\"instantiates\":%" PRIu64 ",\"kernel_nodes\":%" PRIu64 ",\"snapshots\":%" PRIu64 ",\"recorded\":%" PRIu64
		",\"updates\":%" PRIu64 ",\"unmapped\":%" PRIu64 ",\"exec_updates\":%" PRIu64 ",\"table\":%u,\"table_high_water\":%u,\"table_full\":%" PRIu64
		",\"device_updatable\":%" PRIu64 ",\"device_launch\":%" PRIu64 ",\"params_error\":%" PRIu64 ",\"runtime_unread\":%" PRIu64
		",\"capture_bound\":%" PRIu64 ",\"queue_full\":%" PRIu64 ",\"queue_full_unlisted\":%" PRIu64 ",\"absent\":{",
		atomic_load(&graph_instantiates), atomic_load(&graph_kernel_nodes), atomic_load(&graph_snapshots), atomic_load(&graph_recorded),
		atomic_load(&graph_updates), atomic_load(&graph_unmapped), atomic_load(&graph_exec_updates), (unsigned)GRAPH_NODES, high_water, atomic_load(&graph_table_full),
		atomic_load(&graph_device_updatable), atomic_load(&graph_device_launch), atomic_load(&graph_params_error), atomic_load(&graph_runtime_unread),
		atomic_load(&graph_capture_bound), atomic_load(&graph_queue_full), atomic_load(&graph_queue_unlisted));
	for (int r = 0; r < ARG_REASONS && n > 0 && (size_t)n < size; r++) {
		if (r == ARG_QUEUE_FULL) continue;
		n += snprintf(buf + n, size - (size_t)n, "%s\"%s\":%" PRIu64, r ? "," : "", arg_reason_names[r], atomic_load(&graph_layout_absent[r]));
	}
	if (n > 0 && (size_t)n < size) n += snprintf(buf + n, size - (size_t)n, "}}");
	return n;
}

/* format_args writes the argument counters as a JSON object, or null when
   capture is off. recorded, capture_bound and absent.queue_full partition
   launches; queue_full_unlisted of the queue_full launches have no record. */
static void format_args(char *buf, size_t size) {
	if (!args_enabled) { snprintf(buf, size, "null"); return; }
	pthread_mutex_lock(&args_mu);
	size_t high_water = args_high_water;
	pthread_mutex_unlock(&args_mu);
	int n = snprintf(buf, size, "{\"launches\":%" PRIu64 ",\"recorded\":%" PRIu64 ",\"params\":%" PRIu64 ",\"extra\":%" PRIu64
		",\"nested\":%" PRIu64 ",\"nested_captured\":%" PRIu64 ",\"nested_absent\":%" PRIu64 ",\"bytes\":%" PRIu64 ",\"truncated\":%" PRIu64 ",\"capture_bound\":%" PRIu64 ",\"records\":%" PRIu64 ",\"uncached\":%" PRIu64
		",\"queue\":%zu,\"queue_high_water\":%zu,\"queue_full_bytes\":%" PRIu64 ",\"queue_full_unlisted\":%" PRIu64 ",\"absent\":{",
		atomic_load(&arg_launches), atomic_load(&arg_recorded), atomic_load(&arg_paths[0]), atomic_load(&arg_paths[1]),
		atomic_load(&arg_nested), atomic_load(&arg_nested_captured), atomic_load(&arg_nested_absent), atomic_load(&arg_bytes), atomic_load(&arg_truncated), atomic_load(&arg_capture_bound), atomic_load(&arg_records), atomic_load(&arg_uncached),
		args_capacity, high_water, atomic_load(&arg_queue_full_bytes), atomic_load(&arg_queue_unlisted));
	for (int r = 0; r < ARG_REASONS && n > 0 && (size_t)n < size; r++)
		n += snprintf(buf + n, size - (size_t)n, "%s\"%s\":%" PRIu64, r ? "," : "", arg_reason_names[r], atomic_load(r == ARG_QUEUE_FULL ? &arg_queue_full : &arg_absent[r]));
	if (n > 0 && (size_t)n < size) n += snprintf(buf + n, size - (size_t)n, "},\"graph\":");
	if (n > 0 && (size_t)n < size) {
		if (!graph_args_enabled) n += snprintf(buf + n, size - (size_t)n, "null");
		else n += format_graph_args(buf + n, size - (size_t)n);
	}
	if (n > 0 && (size_t)n < size) n += snprintf(buf + n, size - (size_t)n, "}");
	if (n < 0 || (size_t)n >= size) snprintf(buf, size, "null");
}

/* append_args_capability states whether argument capture ran, and under
   which bounds, in the capability record. */
static int append_args_capability(char *dst, size_t cap, int len) {
	if (len <= 0 || (size_t)len >= cap || dst[len - 1] != '}') return len;
	int n = snprintf(dst + len - 1, cap - (size_t)len + 1, ",\"arg_capture\":\"%s\",\"arg_launch_bytes\":%" PRIu64 ",\"arg_total_bytes\":%" PRIu64 "}",
		args_enabled ? "collected" : args_requested ? "requested_unavailable" : "off", arg_launch_bytes, arg_total_bytes);
	if (n < 0 || !args_requested) return n < 0 ? n : len - 1 + n;
	len = len - 1 + n;
	if ((size_t)len >= cap) return len;
	n = snprintf(dst + len - 1, cap - (size_t)len + 1, ",\"arg_queue\":%zu,\"graph_arg_capture\":\"%s\",\"graph_nodes\":%u}", args_capacity,
		graph_args_enabled ? "collected" : "requested_unavailable", (unsigned)GRAPH_NODES);
	return n < 0 ? n : len - 1 + n;
}

/* diag_emit offers the spans noted since the last call as kind 15 records of
   type io, as many parts of one seq as they take, and, while argument
   capture is on, the period's argument-copy fold as one record of type
   args_copy. Each io event is [kind, start, end, bytes, count, tid], times
   in CLOCK_MONOTONIC nanoseconds and tid the thread that did the work (see
   thread_id); each slowest copy is [enter, exit, correlation, queried, tid],
   tid the launching thread. overflow is the running total of spans that
   found their buffer full. Only the diag writer and, after it has been
   joined, finalization call this. */
static void diag_emit(int final) {
	if (!diag_enabled) return;
	pthread_mutex_lock(&diag_mu);
	int full = diag_active;
	size_t n = diag_fill[full];
	diag_active ^= 1;
	diag_fill[diag_active] = 0;
	uint64_t overflow = 0;
	for (int k = 0; k < DIAG_KINDS; k++) overflow += diag_overflow[k];
	pthread_mutex_unlock(&diag_mu);
	const struct diag_event *e = diag_buf[full];
	uint64_t seq = ++diag_seq;
	char payload[MAX_PAYLOAD];
	size_t i = 0;
	unsigned part = 0;
	do {
		int len = snprintf(payload, sizeof(payload), "{\"kind\":\"diag\",\"type\":\"io\",\"seq\":%" PRIu64 ",\"final\":%s,\"part\":%u,\"output\":\"%s\",\"overflow\":%" PRIu64 ",\"events\":[",
			seq, final ? "true" : "false", part, output_is_socket ? "socket" : "file", overflow);
		if (len < 0 || (size_t)len >= sizeof(payload)) return;
		for (int first = 1; i < n; i++, first = 0) {
			char entry[192];
			int k = snprintf(entry, sizeof(entry), "%s[\"%s\",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu32 ",%" PRIu64 "]",
				first ? "" : ",", diag_kind_names[e[i].kind], e[i].start, e[i].end, e[i].bytes, e[i].count, e[i].tid);
			/* Leave room for the closing ],"last":false}. */
			if (k < 0 || (size_t)(len + k) + 24 >= sizeof(payload)) break;
			memcpy(payload + len, entry, (size_t)k);
			len += k;
			diag_emitted[e[i].kind]++;
		}
		int t = snprintf(payload + len, sizeof(payload) - (size_t)len, "],\"last\":%s}", i >= n ? "true" : "false");
		if (t < 0 || (size_t)(len + t) >= sizeof(payload)) return;
		diag_records++;
		(void)queue_pending(KIND_DIAG, now_ns(), payload, (size_t)(len + t));
		part++;
	} while (i < n);
	if (!args_enabled) return;
	uint64_t now = now_ns();
	pthread_mutex_lock(&diag_copy_mu);
	struct diag_copy c = diag_copy;
	memset(&diag_copy, 0, sizeof(diag_copy));
	diag_copy.start = now;
	pthread_mutex_unlock(&diag_copy_mu);
	/* Slowest first. */
	for (unsigned a = 1; a < c.slow; a++)
		for (unsigned b = a; b > 0 && c.slowest[b].exit - c.slowest[b].enter > c.slowest[b - 1].exit - c.slowest[b - 1].enter; b--) {
			struct diag_slow x = c.slowest[b];
			c.slowest[b] = c.slowest[b - 1];
			c.slowest[b - 1] = x;
		}
	int len = snprintf(payload, sizeof(payload), "{\"kind\":\"diag\",\"type\":\"args_copy\",\"seq\":%" PRIu64 ",\"final\":%s,\"start\":%" PRIu64 ",\"end\":%" PRIu64
		",\"count\":%" PRIu64 ",\"sum_ns\":%" PRIu64 ",\"max_ns\":%" PRIu64 ",\"queried\":%" PRIu64 ",\"hist\":[",
		seq, final ? "true" : "false", c.start, now, c.count, c.sum, c.max, c.queried);
	for (unsigned b = 0; b < DIAG_BUCKETS && len > 0 && (size_t)len < sizeof(payload); b++)
		len += snprintf(payload + len, sizeof(payload) - (size_t)len, "%s%" PRIu64, b ? "," : "", c.hist[b]);
	if (len > 0 && (size_t)len < sizeof(payload)) len += snprintf(payload + len, sizeof(payload) - (size_t)len, "],\"slowest\":[");
	for (unsigned b = 0; b < c.slow && len > 0 && (size_t)len < sizeof(payload); b++)
		len += snprintf(payload + len, sizeof(payload) - (size_t)len, "%s[%" PRIu64 ",%" PRIu64 ",%" PRIu32 ",%u,%" PRIu64 "]", b ? "," : "",
			c.slowest[b].enter, c.slowest[b].exit, c.slowest[b].correlation, (unsigned)c.slowest[b].queried, c.slowest[b].tid);
	if (len > 0 && (size_t)len < sizeof(payload)) len += snprintf(payload + len, sizeof(payload) - (size_t)len, "]}");
	if (len < 0 || (size_t)len >= sizeof(payload)) return;
	diag_records++;
	(void)queue_pending(KIND_DIAG, now, payload, (size_t)len);
}

static pthread_t diag_writer;
static int diag_started;
static int diag_stop;

/* Writes the diag records every DIAG_PERIOD_MS until finalization stops it.
   It makes no CUPTI call and stops writing once shutdown begins. */
static void *diag_worker(void *arg) {
	(void)arg;
	finalize_writer = 1;
	for (;;) {
		struct timespec deadline;
		if (clock_gettime(CLOCK_REALTIME, &deadline) != 0) return NULL;
		deadline.tv_nsec += (DIAG_PERIOD_MS % 1000) * 1000000L;
		deadline.tv_sec += DIAG_PERIOD_MS / 1000;
		if (deadline.tv_nsec >= 1000000000L) { deadline.tv_nsec -= 1000000000L; deadline.tv_sec++; }
		pthread_mutex_lock(&flush_mu);
		while (!diag_stop) {
			if (pthread_cond_timedwait(&flush_cond, &flush_mu, &deadline) == ETIMEDOUT) break;
		}
		int stop = diag_stop;
		pthread_mutex_unlock(&flush_mu);
		if (stop) return NULL;
		if (!atomic_load(&journal_ready) || atomic_load(&shutdown_started)) continue;
		diag_emit(0);
	}
}

static void stop_diag_worker(void) {
	if (!diag_started) return;
	pthread_mutex_lock(&flush_mu);
	diag_stop = 1;
	pthread_cond_broadcast(&flush_cond);
	pthread_mutex_unlock(&flush_mu);
	if (pthread_join(diag_writer, NULL) != 0) atomic_store(&producer_failed, 1);
	diag_started = 0;
}

/* format_diag writes the diagnostics' accounting as a JSON object, or null
   when they are off: for each kind, the spans noted, those offered in diag
   records, those that found their buffer full, and those noted since the
   last record, which sum to noted; and the run's argument-copy totals. */
static void format_diag(char *buf, size_t size) {
	if (!diag_enabled) { snprintf(buf, size, "null"); return; }
	uint64_t unemitted[DIAG_KINDS] = {0}, noted[DIAG_KINDS], overflow[DIAG_KINDS];
	pthread_mutex_lock(&diag_mu);
	for (size_t i = 0; i < diag_fill[diag_active]; i++) unemitted[diag_buf[diag_active][i].kind]++;
	memcpy(noted, diag_noted, sizeof(noted));
	memcpy(overflow, diag_overflow, sizeof(overflow));
	pthread_mutex_unlock(&diag_mu);
	int n = snprintf(buf, size, "{\"period_ms\":%d,\"events_capacity\":%d,\"records\":%" PRIu64 ",\"kinds\":{", DIAG_PERIOD_MS, DIAG_EVENTS, diag_records);
	for (int k = 0; k < DIAG_KINDS && n > 0 && (size_t)n < size; k++)
		n += snprintf(buf + n, size - (size_t)n, "%s\"%s\":{\"noted\":%" PRIu64 ",\"emitted\":%" PRIu64 ",\"overflow\":%" PRIu64 ",\"unemitted\":%" PRIu64 "}",
			k ? "," : "", diag_kind_names[k], noted[k], diag_emitted[k], overflow[k], unemitted[k]);
	pthread_mutex_lock(&diag_copy_mu);
	if (n > 0 && (size_t)n < size)
		n += snprintf(buf + n, size - (size_t)n, "},\"args_copy\":{\"count\":%" PRIu64 ",\"sum_ns\":%" PRIu64 ",\"max_ns\":%" PRIu64 ",\"queried\":%" PRIu64 "}}",
			diag_copy_count, diag_copy_sum, diag_copy_max, diag_copy_queried);
	pthread_mutex_unlock(&diag_copy_mu);
	if (n < 0 || (size_t)n >= size) snprintf(buf, size, "null");
}

/* append_diag_capability states whether timing diagnostics ran, and their
   clock and bounds, in the capability record. */
static int append_diag_capability(char *dst, size_t cap, int len) {
	if (len <= 0 || (size_t)len >= cap || dst[len - 1] != '}') return len;
	int n = snprintf(dst + len - 1, cap - (size_t)len + 1, ",\"diag_timing\":\"%s\",\"diag_clock\":\"monotonic\",\"diag_period_ms\":%d,\"diag_events\":%d,\"diag_slowest\":%d,\"diag_tid\":\"%s\"}",
		diag_enabled ? "on" : diag_requested ? "requested_unavailable" : "off", DIAG_PERIOD_MS, DIAG_EVENTS, DIAG_SLOWEST, DIAG_TID_SOURCE);
	return n < 0 ? n : len - 1 + n;
}

static int append_activity(const char *kind, const char *name, uint64_t start, uint64_t end, uint64_t bytes,
	uint64_t queued, uint64_t submitted, uint8_t copy_kind, uint32_t memset_value,
	uint32_t runtime_correlation, uint32_t device, uint32_t context, uint32_t stream, uint32_t correlation,
	uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
	uint32_t block_x, uint32_t block_y, uint32_t block_z,
	uint32_t registers_per_thread, uint32_t dynamic_shared_memory, uint32_t static_shared_memory,
	uint32_t graph_id, uint64_t graph_node_id, uint32_t module_id, const char *extra) {
	char payload[MAX_PAYLOAD];
	int n = snprintf(payload, sizeof(payload), "{\"kind\":\"activity\",\"subtype\":\"%s\",\"name\":\"", kind);
	if (n < 0 || n >= (int)sizeof(payload)) return -1;
	for (const unsigned char *p = (const unsigned char *)(name ? name : ""); *p; p++) {
		if (n + 8 >= (int)sizeof(payload)) {
			const char *failure = "{\"state\":\"producer_failure\",\"error\":\"activity name too long\"}";
			(void)queue_pending(KIND_FAILURE, now_ns(), failure, strlen(failure));
			return -1;
		}
		if (*p == '"' || *p == '\\') payload[n++] = '\\';
		if (*p < 0x20) { const char *failure = "{\"state\":\"producer_failure\",\"error\":\"activity name contains control byte\"}"; (void)queue_pending(KIND_FAILURE, now_ns(), failure, strlen(failure)); return -1; }
		payload[n++] = (char)*p;
	}
	int valid = start != 0 && end != 0 && start != ~(uint64_t)0 && end != ~(uint64_t)0 && start != CUPTI_TIMESTAMP_UNKNOWN && end != CUPTI_TIMESTAMP_UNKNOWN && end >= start;
	n += snprintf(payload + n, sizeof(payload) - (size_t)n,
		"\",\"valid\":%s,\"start\":%" PRIu64 ",\"end\":%" PRIu64 ",\"bytes\":%" PRIu64 ",\"queued\":%" PRIu64 ",\"submitted\":%" PRIu64 ",\"copy_kind\":%u,\"value\":%u,\"runtime_correlation\":%u,\"device\":%u,\"context\":%u,\"stream\":%u,\"correlation\":%u,\"grid\":[%u,%u,%u],\"block\":[%u,%u,%u],\"grid_x\":%u,\"grid_y\":%u,\"grid_z\":%u,\"block_x\":%u,\"block_y\":%u,\"block_z\":%u,\"registers_per_thread\":%u,\"dynamic_shared_memory\":%u,\"static_shared_bytes\":%u,\"graph_id\":%u,\"graph_node_id\":%" PRIu64 ",\"module_id\":%u%s}",
		valid ? "true" : "false", start, end, bytes, queued, submitted, copy_kind, memset_value, runtime_correlation, device, context, stream, correlation,
		grid_x, grid_y, grid_z, block_x, block_y, block_z,
		grid_x, grid_y, grid_z, block_x, block_y, block_z,
		registers_per_thread, dynamic_shared_memory, static_shared_memory, graph_id, graph_node_id, module_id, extra ? extra : "");
	/* The name guard above reserves one escaped byte, not the several hundred
	   the fields below take, so a name within a tail's length of the buffer
	   passes it and overflows here. */
	if (n < 0 || n >= (int)sizeof(payload)) return payload_overflow("activity");
	return queue_pending(KIND_ACTIVITY, start, payload, (size_t)n);
}

/* CUPTI's own cost, as a span. This is the one tier here that is not the
   target's work at all: a buffer flush, an instrumentation pause, a lazily
   loaded module. Until it was collected, every one of those intervals was
   indistinguishable from the device being idle, so the tool's headline idle
   number carried the tool.

   An overhead record names an object, not a device, and the object is usually
   a host thread. The device/context/stream fields are filled only when CUPTI
   actually scoped the overhead that way; otherwise they stay zero and
   object_kind is what says so. Writing a zero device as though it meant
   "device 0" is the failure this tier exists to avoid, not one to repeat. */
static int append_overhead(const CUpti_ActivityOverhead *o) {
	uint32_t process_id = 0, thread_id = 0, device = 0, context = 0, stream = 0;
	switch (o->objectKind) {
	case CUPTI_ACTIVITY_OBJECT_PROCESS:
		process_id = o->objectId.pt.processId;
		break;
	case CUPTI_ACTIVITY_OBJECT_THREAD:
		process_id = o->objectId.pt.processId;
		thread_id = o->objectId.pt.threadId;
		break;
	case CUPTI_ACTIVITY_OBJECT_STREAM:
		stream = o->objectId.dcs.streamId;
		/* fallthrough */
	case CUPTI_ACTIVITY_OBJECT_CONTEXT:
		context = o->objectId.dcs.contextId;
		/* fallthrough */
	case CUPTI_ACTIVITY_OBJECT_DEVICE:
		device = o->objectId.dcs.deviceId;
		break;
	default:
		break;
	}
	int valid = o->start != CUPTI_TIMESTAMP_UNKNOWN && o->end != CUPTI_TIMESTAMP_UNKNOWN && o->end >= o->start;
	char payload[MAX_PAYLOAD];
	int n = snprintf(payload, sizeof(payload),
		"{\"kind\":\"activity\",\"subtype\":\"overhead\",\"name\":\"\",\"valid\":%s,\"start\":%" PRIu64 ",\"end\":%" PRIu64 ",\"overhead_kind\":%u,\"object_kind\":%u,\"device\":%u,\"context\":%u,\"stream\":%u,\"process_id\":%u,\"thread_id\":%u}",
		valid ? "true" : "false", o->start, o->end, (unsigned)o->overheadKind, (unsigned)o->objectKind,
		device, context, stream, process_id, thread_id);
	if (n < 0 || (size_t)n >= sizeof(payload)) return -1;
	return queue_pending(KIND_ACTIVITY, o->start, payload, (size_t)n);
}

/* graph_trace_requested reports whether CUDAPROF_GRAPH_TRACE asks for graph
   trace mode. Default is "graph" (replay envelope); only explicit "node"
   switches to per-node kernel tracing. */
static int graph_trace_requested(void) {
	if (graph_sample_every > 1) return 0;
	const char *v = getenv("CUDAPROF_GRAPH_TRACE");
	return v == NULL || *v == '\0' || (strcmp(v, "node") != 0 && strcmp(v, "node-sampled") != 0);
}

/* The graph replay envelope: one record per graph launch, spanning the whole
   replay. It is recorded only in graph trace mode (CUDAPROF_GRAPH_TRACE=graph).

   It is not a complement to per-node records. cupti_activity.h describes
   CUpti_ActivityGraphTrace as execution "for a graph without giving
   visibility about the execution of its nodes. This is intended to reduce
   overheads in tracing each node." (CUDA 13.4 cupti_activity.h:9897-9903;
   the same text in 12.8, 13.0 and 13.2). With the kind enabled, the kernels
   inside a replay were not delivered as kernel records: a ds4 prefill capture
   had 86 envelopes and 0 of 8,686 kernel records carrying a graph node id.
   Node mode, the default, leaves the kind off so each node kernel arrives as
   a kernel record carrying graphId and graphNodeId.

   Unlike an overhead or a synchronization, a graph trace does carry a device
   id, so nothing downstream has to resolve one for it. */
static int append_graph_trace(const CUpti_ActivityGraphTrace *g) {
	if (is_range_gated() && !atomic_load(&collecting) && !atomic_load(&range_draining)) return 0;
	int valid = g->start != 0 && g->end != 0 && g->start != ~(uint64_t)0 && g->end != ~(uint64_t)0 && g->start != CUPTI_TIMESTAMP_UNKNOWN && g->end != CUPTI_TIMESTAMP_UNKNOWN && g->end >= g->start;
	char payload[MAX_PAYLOAD];
	int n = snprintf(payload, sizeof(payload),
		"{\"kind\":\"activity\",\"subtype\":\"graph_trace\",\"name\":\"\",\"valid\":%s,\"start\":%" PRIu64 ",\"end\":%" PRIu64 ",\"device\":%u,\"context\":%u,\"stream\":%u,\"correlation\":%u,\"graph_id\":%u}",
		valid ? "true" : "false", g->start, g->end, g->deviceId, g->contextId, g->streamId, g->correlationId, g->graphId);
	if (n < 0 || (size_t)n >= sizeof(payload)) return -1;
	return queue_pending(KIND_ACTIVITY, g->start, payload, (size_t)n);
}

/* A synchronization span: the window a cudaStreamSynchronize, an event wait or
   a context synchronize was open. It is host time, not device work, and its
   value is that it explains device idle rather than adding to device busy.

   The record carries a context and a stream and no device at all. The device
   is left at zero here deliberately -- the producer has no map from contexts
   to devices, and a guess written into the journal is indistinguishable from a
   measurement once it is there. Resolving it is the consumer's job, and so is
   saying when it could not be resolved. */
static int append_sync(const CUpti_ActivitySynchronization *y) {
	int valid = y->start != CUPTI_TIMESTAMP_UNKNOWN && y->end != CUPTI_TIMESTAMP_UNKNOWN && y->end >= y->start;
	char payload[MAX_PAYLOAD];
	int n = snprintf(payload, sizeof(payload),
		"{\"kind\":\"activity\",\"subtype\":\"sync\",\"name\":\"\",\"valid\":%s,\"start\":%" PRIu64 ",\"end\":%" PRIu64 ",\"sync_type\":%u,\"cuda_event_id\":%u,\"context\":%u,\"stream\":%u,\"correlation\":%u}",
		valid ? "true" : "false", y->start, y->end, (unsigned)y->type, y->cudaEventId, y->contextId, y->streamId, y->correlationId);
	if (n < 0 || (size_t)n >= sizeof(payload)) return -1;
	return queue_pending(KIND_ACTIVITY, y->start, payload, (size_t)n);
}

static int append_external(uint32_t external_kind, uint64_t external_id, uint32_t correlation) {
	char payload[MAX_PAYLOAD];
	int n = snprintf(payload, sizeof(payload), "{\"kind\":\"external_correlation\",\"external_kind\":%u,\"external_id\":%" PRIu64 ",\"correlation\":%u}", external_kind, external_id, correlation);
	if (n < 0 || (size_t)n >= sizeof(payload)) return -1;
	return queue_pending(KIND_EXTERNAL, 0, payload, (size_t)n);
}

/* Appends text at payload[n] as the body of a JSON string, quotes excluded,
   and returns the new length. A name that cannot be transcribed exactly is a
   producer failure rather than a silently truncated one, on the same rule
   append_activity applies to a kernel name: a truncated symbol resolves to a
   different symbol, and nothing downstream can tell that happened. what names
   the field in the failure record.
*/
static int append_escaped(char *payload, size_t cap, int n, const char *text, const char *what) {
	for (const unsigned char *p = (const unsigned char *)(text ? text : ""); *p; p++) {
		if (n < 0 || (size_t)(n + 8) >= cap) {
			char failure[192];
			int fn = snprintf(failure, sizeof(failure), "{\"state\":\"producer_failure\",\"error\":\"%s too long\"}", what);
			if (fn > 0 && (size_t)fn < sizeof(failure)) (void)queue_pending(KIND_FAILURE, now_ns(), failure, (size_t)fn);
			return -1;
		}
		if (*p < 0x20) {
			char failure[192];
			int fn = snprintf(failure, sizeof(failure), "{\"state\":\"producer_failure\",\"error\":\"%s contains control byte\"}", what);
			if (fn > 0 && (size_t)fn < sizeof(failure)) (void)queue_pending(KIND_FAILURE, now_ns(), failure, (size_t)fn);
			return -1;
		}
		if (*p == '"' || *p == '\\') payload[n++] = '\\';
		payload[n++] = (char)*p;
	}
	return n;
}

/* Transcribes one NVTX marker. CUPTI reports a range as two records -- a
   START and an END sharing an id -- so this emits exactly what it received
   and leaves the pairing to a consumer that can afford a map. start and end
   both carry the single timestamp the record reported: it is a point in
   time, and "valid" says that timestamp is usable, not that a duration was
   measured. Reading a duration off one marker reads zero, which is the
   truth about one marker and a lie about the range it belongs to.

   The object identity is recorded under the keys the union arm actually
   names. A marker attributed to a thread has no stream, and filling one in
   from the wrong arm of the union would put a host range on a device track. */
static int append_marker(const CUpti_ActivityMarker2 *m) {
	char payload[MAX_PAYLOAD];
	int n = snprintf(payload, sizeof(payload), "{\"kind\":\"activity\",\"subtype\":\"marker\",\"name\":\"");
	if (n < 0 || n >= (int)sizeof(payload)) return -1;
	if ((n = append_escaped(payload, sizeof(payload), n, m->name, "marker name")) < 0) return -1;
	int w = snprintf(payload + n, sizeof(payload) - (size_t)n, "\",\"marker_domain\":\"");
	if (w < 0 || (size_t)(n + w) >= sizeof(payload)) return payload_overflow("marker");
	n += w;
	if ((n = append_escaped(payload, sizeof(payload), n, m->domain, "marker domain")) < 0) return -1;
	uint32_t process_id = 0, thread_id = 0, device = 0, context = 0, stream = 0;
	switch (m->objectKind) {
	case CUPTI_ACTIVITY_OBJECT_PROCESS:
		process_id = m->objectId.pt.processId;
		break;
	case CUPTI_ACTIVITY_OBJECT_THREAD:
		process_id = m->objectId.pt.processId;
		thread_id = m->objectId.pt.threadId;
		break;
	case CUPTI_ACTIVITY_OBJECT_STREAM:
		stream = m->objectId.dcs.streamId;
		/* fallthrough */
	case CUPTI_ACTIVITY_OBJECT_CONTEXT:
		context = m->objectId.dcs.contextId;
		/* fallthrough */
	case CUPTI_ACTIVITY_OBJECT_DEVICE:
		device = m->objectId.dcs.deviceId;
		break;
	default:
		break;
	}
	w = snprintf(payload + n, sizeof(payload) - (size_t)n,
		"\",\"valid\":%s,\"start\":%" PRIu64 ",\"end\":%" PRIu64 ",\"marker_id\":%u,\"marker_flags\":%u,\"object_kind\":%u,\"process_id\":%u,\"thread_id\":%u,\"device\":%u,\"context\":%u,\"stream\":%u}",
		m->timestamp != CUPTI_TIMESTAMP_UNKNOWN ? "true" : "false", m->timestamp, m->timestamp,
		(unsigned)m->id, (unsigned)m->flags, (unsigned)m->objectKind,
		process_id, thread_id, device, context, stream);
	if (w < 0 || (size_t)(n + w) >= sizeof(payload)) return payload_overflow("marker");
	n += w;
	return queue_pending(KIND_ACTIVITY, m->timestamp, payload, (size_t)n);
}

#include "api_referenced.h"

/* configure_api_records reads CUDAPROF_API_RECORDS -- all, referenced or
   off, referenced when unset -- and fills the referenced table. The older
   CUDAPROF_API_ACTIVITY=0 still means off when CUDAPROF_API_RECORDS is unset;
   any other value of it leaves the default, so a caller who set it to 1 to
   ask for API attribution gets the attribution activity records join to and
   not the full stream it can no longer afford by accident. It returns a
   failure record for a value it does not recognize, which runs as the
   default. */
static const char *configure_api_records(void) {
	for (size_t i = 0; i < sizeof(api_referenced_runtime) / sizeof(api_referenced_runtime[0]); i++)
		if (api_referenced_runtime[i] < API_CBID_LIMIT && !api_referenced[API_RUNTIME][api_referenced_runtime[i]]++) api_referenced_count[API_RUNTIME]++;
	for (size_t i = 0; i < sizeof(api_referenced_driver) / sizeof(api_referenced_driver[0]); i++)
		if (api_referenced_driver[i] < API_CBID_LIMIT && !api_referenced[API_DRIVER][api_referenced_driver[i]]++) api_referenced_count[API_DRIVER]++;
	api_record_mode = API_RECORDS_REFERENCED;
	const char *mode = getenv("CUDAPROF_API_RECORDS");
	if (mode == NULL || *mode == '\0') {
		const char *legacy = getenv("CUDAPROF_API_ACTIVITY");
		if (legacy != NULL && strcmp(legacy, "0") == 0) api_record_mode = API_RECORDS_OFF;
		return NULL;
	}
	if (strcmp(mode, "all") == 0) api_record_mode = API_RECORDS_ALL;
	else if (strcmp(mode, "off") == 0) api_record_mode = API_RECORDS_OFF;
	else if (strcmp(mode, "referenced") != 0) return "{\"state\":\"producer_failure\",\"error\":\"CUDAPROF_API_RECORDS is not all, referenced or off; collecting referenced\"}";
	return NULL;
}

static int append_api(const char *domain, const CUpti_ActivityAPI *api) {
	char payload[MAX_PAYLOAD];
	int n = snprintf(payload, sizeof(payload),
		"{\"kind\":\"api\",\"domain\":\"%s\",\"callback_id\":%u,\"start\":%" PRIu64 ",\"end\":%" PRIu64 ",\"process_id\":%u,\"thread_id\":%u,\"correlation\":%u,\"return_value\":%u}",
		domain, (unsigned)api->cbid, api->start, api->end, api->processId, api->threadId, api->correlationId, api->returnValue);
	if (n < 0 || (size_t)n >= sizeof(payload)) return -1;
	return queue_pending(KIND_API, api->start, payload, (size_t)n);
}

/* ------------------------------------------------------------------------
   cuBLASLt calls.

   A kernel record names the kernel cuBLASLt chose and nothing about the call
   that chose it: not the shape, the types, beta or the algorithm. No CUPTI
   domain covers cuBLAS, and interposing its entry points misses a target that
   resolves them with dlsym on its own handle -- a purego binding does exactly
   that, and a lookup through a handle never reaches a preloaded library.
   cuBLASLt's logger reaches every caller, because it is a setting of the
   library itself: at mask 2 ("performance trace") it hands the callback one
   line per matmul, on the calling thread and before the launch, naming the
   layouts, the compute descriptor, the algorithm and beta. cuBLAS's own GEMMs
   arrive there too, as the internal Lt entry they are routed through.

   The line is forwarded as written and parsed by the reader. cublasLt.h calls
   the logger experimental, and a reader can be fixed after the fact where an
   agent that dropped a field cannot.

   The call is joined to its kernels here, because only here is the call still
   on the stack. The line arrives before the launch and nothing marks the
   call's return, so the callback leaves the call pending on its thread and
   each driver launch on that thread asks whether it is still inside
   libcublasLt: a return address inside the library's code means the launch is
   the call's (a split-K GEMM launches twice), and none means the call has
   returned. The walk follows frame records, which AArch64 code keeps. The
   x86-64 driver and libraries omit them, so a walk that misses the library
   is retried with the unwinder, which reads the libraries' .eh_frame tables
   instead. A stack neither can walk leaves the call with no launches, which
   the reader reports rather than guesses at.

   The library is loaded when the target decides, so it is looked for at
   start and then on each callback until it appears. dl_iterate_phdr's
   load counter keeps the look to one object when nothing new was loaded. */
static int gemms_requested;
static _Atomic int gemm_hooked;
static pthread_mutex_t gemm_mu = PTHREAD_MUTEX_INITIALIZER;
static unsigned long long gemm_adds;
static uintptr_t gemm_text_lo, gemm_text_hi;
static char gemm_library[PATH_MAX];
static _Atomic uint64_t gemm_next_id;
static _Atomic uint64_t gemm_calls;
static _Atomic uint64_t gemm_launches;
static _Atomic uint64_t gemm_oversize;
/* The call this thread is inside, or zero. */
static _Thread_local uint64_t gemm_pending;
/* This thread's stack, which bounds the frame walk: 1 known, -1 unavailable. */
static _Thread_local int gemm_stack_state;
static _Thread_local uintptr_t gemm_stack_lo, gemm_stack_hi;

typedef void (*gemm_logger_fn)(int, const char *, const char *);

struct gemm_scan {
	unsigned long long adds;
	int first;
	uintptr_t lo, hi;
	char path[PATH_MAX];
};

#ifdef __linux__
static int gemm_scan_object(struct dl_phdr_info *info, size_t size, void *arg) {
	(void)size;
	struct gemm_scan *s = arg;
	if (s->first) {
		s->first = 0;
		if (info->dlpi_adds == s->adds) return 1;
		s->adds = info->dlpi_adds;
	}
	const char *name = info->dlpi_name ? info->dlpi_name : "";
	const char *base = strrchr(name, '/');
	base = base ? base + 1 : name;
	if (strncmp(base, "libcublasLt.so", 14) != 0) return 0;
	uintptr_t lo = UINTPTR_MAX, hi = 0;
	for (int i = 0; i < info->dlpi_phnum; i++) {
		const ElfW(Phdr) *ph = &info->dlpi_phdr[i];
		if (ph->p_type != PT_LOAD || !(ph->p_flags & PF_X)) continue;
		uintptr_t a = (uintptr_t)(info->dlpi_addr + ph->p_vaddr);
		if (a < lo) lo = a;
		if (a + ph->p_memsz > hi) hi = a + ph->p_memsz;
	}
	if (hi <= lo || strlen(name) >= sizeof(s->path)) return 0;
	s->lo = lo;
	s->hi = hi;
	strcpy(s->path, name);
	return 1;
}
#endif

static void gemm_log(int level, const char *function, const char *message);

/* gemm_probe installs the logger once libcublasLt is mapped. */
static void gemm_probe(void) {
	if (!gemms_requested || atomic_load(&gemm_hooked)) return;
	/* A thread that finds another probing leaves: the other will finish. */
	if (pthread_mutex_trylock(&gemm_mu) != 0) return;
	if (atomic_load(&gemm_hooked)) { pthread_mutex_unlock(&gemm_mu); return; }
	struct gemm_scan s;
	memset(&s, 0, sizeof(s));
	s.adds = gemm_adds;
	s.first = 1;
#ifdef __linux__
	(void)dl_iterate_phdr(gemm_scan_object, &s);
#endif
	gemm_adds = s.adds;
	if (s.path[0] != '\0') {
		/* The handle is kept: it holds the library, and with it the logger
		   setting, for the rest of the process. */
		void *h = dlopen(s.path, RTLD_NOW | RTLD_NOLOAD);
		int (*set_callback)(gemm_logger_fn) = NULL;
		int (*set_file)(FILE *) = NULL;
		int (*set_mask)(int) = NULL;
		if (h != NULL) {
			*(void **)(&set_callback) = dlsym(h, "cublasLtLoggerSetCallback");
			*(void **)(&set_file) = dlsym(h, "cublasLtLoggerSetFile");
			*(void **)(&set_mask) = dlsym(h, "cublasLtLoggerSetMask");
		}
		if (set_callback != NULL && set_mask != NULL) {
			gemm_text_lo = s.lo;
			gemm_text_hi = s.hi;
			strcpy(gemm_library, s.path);
			/* The callback replaces the log file only once the file is
			   cleared; left alone, every line also goes to the target's
			   stdout. */
			if (set_file != NULL && set_file(NULL) != 0) {
				FILE *null = fopen("/dev/null", "w");
				if (null != NULL) set_file(null);
			}
			if (set_callback(gemm_log) == 0 && set_mask(2) == 0) {
				atomic_store(&gemm_hooked, 1);
			} else {
				record_cupti_failure("cublasLtLogger", CUPTI_ERROR_UNKNOWN);
				gemms_requested = 0;
			}
		}
	}
	pthread_mutex_unlock(&gemm_mu);
}

/* gemm_append copies a log line into a JSON string body. The logger's text
   is not a symbol, so unlike append_escaped a control byte becomes a space
   rather than a failure; a line that does not fit is counted and skipped. */
static int gemm_append(char *payload, size_t cap, int n, const char *text) {
	for (const unsigned char *p = (const unsigned char *)text; *p; p++) {
		if (n < 0 || (size_t)n + 8 >= cap) return -1;
		unsigned char c = *p < 0x20 ? ' ' : *p;
		if (c == '"' || c == '\\') payload[n++] = '\\';
		payload[n++] = (char)c;
	}
	return n;
}

static void gemm_log(int level, const char *function, const char *message) {
	(void)level;
	if (function == NULL || message == NULL) return;
	size_t fl = strlen(function);
	if (fl < 6 || strcmp(function + fl - 6, "Matmul") != 0) return;
	atomic_fetch_add(&callback_active, 1);
	gemm_pending = 0;
	if (atomic_load(&shutdown_started) || !atomic_load(&collecting)) {
		atomic_fetch_sub(&callback_active, 1);
		return;
	}
	uint64_t id = atomic_fetch_add(&gemm_next_id, 1) + 1;
	uint64_t ts = now_ns();
#ifdef __linux__
	long thread = (long)syscall(SYS_gettid);
#else
	long thread = (long)(uintptr_t)pthread_self();
#endif
	char payload[MAX_PAYLOAD];
	int n = snprintf(payload, sizeof(payload), "{\"kind\":\"gemm\",\"id\":%" PRIu64 ",\"thread\":%ld,\"api\":\"", id, thread);
	n = gemm_append(payload, sizeof(payload), n, function);
	if (n >= 0) {
		int w = snprintf(payload + n, sizeof(payload) - (size_t)n, "\",\"log\":\"");
		n = w < 0 || (size_t)(n + w) >= sizeof(payload) ? -1 : n + w;
	}
	n = n < 0 ? -1 : gemm_append(payload, sizeof(payload), n, message);
	if (n < 0 || (size_t)n + 2 >= sizeof(payload)) {
		atomic_fetch_add(&gemm_oversize, 1);
	} else {
		payload[n++] = '"';
		payload[n++] = '}';
		if (queue_pending(KIND_GEMM, ts, payload, (size_t)n) == 0) {
			atomic_fetch_add(&gemm_calls, 1);
			gemm_pending = id;
		}
	}
	atomic_fetch_sub(&callback_active, 1);
}

#ifdef __linux__
struct gemm_unwind {
	int found;
	int depth;
};

static _Unwind_Reason_Code gemm_unwind_frame(struct _Unwind_Context *ctx, void *arg) {
	struct gemm_unwind *u = arg;
	uintptr_t pc = (uintptr_t)_Unwind_GetIP(ctx);
	if (pc >= gemm_text_lo && pc < gemm_text_hi) {
		u->found = 1;
		return _URC_END_OF_STACK;
	}
	return ++u->depth < 64 ? _URC_NO_REASON : _URC_END_OF_STACK;
}
#endif

/* gemm_frames_in_library reports whether a caller of gemm_in_library is
   code in libcublasLt, by the return addresses in this thread's frame
   records. */
__attribute__((always_inline)) static inline int gemm_frames_in_library(void) {
	if (gemm_stack_state == 0) {
		gemm_stack_state = -1;
#ifdef __linux__
		pthread_attr_t attr;
		if (pthread_getattr_np(pthread_self(), &attr) == 0) {
			void *addr;
			size_t size;
			if (pthread_attr_getstack(&attr, &addr, &size) == 0) {
				gemm_stack_lo = (uintptr_t)addr;
				gemm_stack_hi = (uintptr_t)addr + size;
				gemm_stack_state = 1;
			}
			pthread_attr_destroy(&attr);
		}
#endif
	}
	if (gemm_stack_state < 0) return 0;
	const uintptr_t *fp = __builtin_frame_address(0);
	for (int depth = 0; depth < 64; depth++) {
		uintptr_t p = (uintptr_t)fp;
		if (p < gemm_stack_lo || p > gemm_stack_hi - 2 * sizeof(uintptr_t) || (p & (sizeof(uintptr_t) - 1)) != 0) return 0;
		if (fp[1] >= gemm_text_lo && fp[1] < gemm_text_hi) return 1;
		if (fp[0] <= p) return 0;
		fp = (const uintptr_t *)fp[0];
	}
	return 0;
}

/* gemm_in_library reports whether a caller of this function is code in
   libcublasLt: by frame records, or else by the unwinder. */
__attribute__((noinline)) static int gemm_in_library(void) {
	if (gemm_frames_in_library()) return 1;
#ifdef __linux__
	struct gemm_unwind u = {0, 0};
	_Unwind_Backtrace(gemm_unwind_frame, &u);
	return u.found;
#else
	return 0;
#endif
}

static int gemm_launch_cbid(CUpti_CallbackId cbid) {
	switch (cbid) {
	case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel:
	case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz:
	case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx:
	case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz:
	case CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel:
	case CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz:
		return 1;
	}
	return 0;
}

/* gemm_launch links a driver launch to the call pending on this thread, or
   ends that call when the launch is not the library's. */
static void gemm_launch(uint32_t correlation) {
	uint64_t id = gemm_pending;
	if (id == 0 || correlation == 0) return;
	if (!gemm_in_library()) {
		gemm_pending = 0;
		return;
	}
	atomic_fetch_add(&callback_active, 1);
	if (!atomic_load(&shutdown_started)) {
		char payload[128];
		int n = snprintf(payload, sizeof(payload), "{\"kind\":\"gemm_launch\",\"id\":%" PRIu64 ",\"correlation\":%u}", id, correlation);
		if (n > 0 && (size_t)n < sizeof(payload) && queue_pending(KIND_GEMM, now_ns(), payload, (size_t)n) == 0) atomic_fetch_add(&gemm_launches, 1);
	}
	atomic_fetch_sub(&callback_active, 1);
}

/* ------------------------------------------------------------------------
   Host run-state sampling.
   ------------------------------------------------------------------------ */

/* One thread's host run state, as its /proc stat file reported it. The CPU
   counters are in clock ticks, which is the unit the kernel writes and the
   unit this agent forwards: converting here would bake sysconf(_SC_CLK_TCK)
   from the producing host into a number the consumer cannot re-derive, so the
   tick rate travels in the capability record instead. */
#define HOST_SAMPLE_WCHAN_MAX 48

struct host_thread {
	uint64_t tid;
	uint64_t utime_ticks;
	uint64_t stime_ticks;
	uint64_t minflt;
	uint64_t majflt;
	uint64_t vol_ctxt;
	uint64_t nonvol_ctxt;
	uint64_t runq_wait_ns;
	int cpu;
	char state;
	uint8_t has_cpu;
	uint8_t has_ctxt;
	uint8_t has_schedstat;
	char wchan[HOST_SAMPLE_WCHAN_MAX];
};

static int host_sample_hz;
static char host_sample_root[PATH_MAX];
static int host_sample_root_override;
/* "off", "sampling", "root_unavailable", "root_rejected" or "thread_failed".
   A reader must never have to infer from an absent record whether sampling was
   asked for, was refused, or simply found nothing. */
static const char *host_sample_disposition = "off";
static long host_sample_clk_tck = 100;
static int host_sample_running;
static pthread_t host_sampler;
static pthread_mutex_t host_sample_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t host_sample_cond = PTHREAD_COND_INITIALIZER;
static int host_sample_stop;
static _Atomic uint64_t host_samples_taken;
static _Atomic uint64_t host_sample_records;
static struct host_thread host_sample_threads[HOST_SAMPLE_MAX_THREADS];

/*
 * Parses the four fields of a /proc/<pid>/stat line this sampler reports: the
 * thread id, the run state, and the utime and stime counters.
 *
 * The comm field is the trap in this format. It is the thread's name, the
 * kernel does not escape it, and it can hold spaces and parentheses -- systemd
 * ships a process literally named "(sd-pam)", and any program may prctl its
 * own name to "a ) b". So scanning "%d (%s) %c", splitting the line on
 * whitespace, and searching for the first ')' all read the wrong fields for a
 * whole class of ordinary names, and read them as plausible numbers rather
 * than failing. The one guarantee the kernel does make is that comm is
 * bracketed and that the LAST ')' on the line closes it; that is what is used
 * here.
 *
 * Returns 0 on success and -1 on any malformed line, which the caller counts
 * rather than guesses at.
 */
static int parse_proc_stat(const char *buf, size_t len, struct host_thread *out) {
	if (buf == NULL || out == NULL || len == 0) return -1;
	memset(out, 0, sizeof(*out));
	out->cpu = -1;
	size_t i = 0;
	while (i < len && buf[i] == ' ') i++;
	if (i >= len || buf[i] < '0' || buf[i] > '9') return -1;
	uint64_t tid = 0;
	for (; i < len && buf[i] >= '0' && buf[i] <= '9'; i++) {
		if (tid > (UINT64_MAX - (uint64_t)(buf[i] - '0')) / 10) return -1;
		tid = tid * 10 + (uint64_t)(buf[i] - '0');
	}
	size_t close = len;
	for (size_t j = len; j-- > 0;) if (buf[j] == ')') { close = j; break; }
	if (close == len) return -1;
	i = close + 1;
	while (i < len && buf[i] == ' ') i++;
	if (i >= len) return -1;
	char state = buf[i];
	if (!((state >= 'A' && state <= 'Z') || (state >= 'a' && state <= 'z'))) return -1;
	i++;
	/* Fields after state (field 3):
	   k=6:  field 10 (minflt)
	   k=8:  field 12 (majflt)
	   k=10: field 14 (utime)
	   k=11: field 15 (stime)
	   k=35: field 39 (processor / last CPU, optional if stat line is shorter). */
	uint64_t minflt = 0, majflt = 0, utime = 0, stime = 0;
	int cpu = -1;
	uint8_t has_cpu = 0;
	for (int k = 0; k < 36; k++) {
		while (i < len && (buf[i] == ' ' || buf[i] == '\t')) i++;
		if (i >= len || buf[i] == '\n' || buf[i] == '\r') {
			if (k < 12) return -1;
			break;
		}
		int negative = 0;
		if (buf[i] == '-') { negative = 1; i++; }
		if (i >= len || buf[i] < '0' || buf[i] > '9') {
			if (k < 12) return -1;
			break;
		}
		uint64_t v = 0;
		for (; i < len && buf[i] >= '0' && buf[i] <= '9'; i++) {
			if (v > (UINT64_MAX - (uint64_t)(buf[i] - '0')) / 10) {
				if (k < 12) return -1;
				v = UINT64_MAX;
				break;
			}
			v = v * 10 + (uint64_t)(buf[i] - '0');
		}
		if (k == 6) {
			if (negative) return -1;
			minflt = v;
		} else if (k == 8) {
			if (negative) return -1;
			majflt = v;
		} else if (k == 10) {
			if (negative) return -1;
			utime = v;
		} else if (k == 11) {
			if (negative) return -1;
			stime = v;
		} else if (k == 35) {
			if (!negative && v <= (uint64_t)INT_MAX) {
				cpu = (int)v;
				has_cpu = 1;
			}
		}
	}
	out->tid = tid;
	out->state = state;
	out->utime_ticks = utime;
	out->stime_ticks = stime;
	out->minflt = minflt;
	out->majflt = majflt;
	out->cpu = cpu;
	out->has_cpu = has_cpu;
	return 0;
}

static size_t read_small_proc_file(const char *path, char *buf, size_t cap) {
	int fd = open(path, O_RDONLY | O_CLOEXEC);
	if (fd < 0) return 0;
	size_t n = 0;
	for (;;) {
		ssize_t m = read(fd, buf + n, cap - n);
		if (m < 0 && errno == EINTR) continue;
		if (m <= 0) break;
		n += (size_t)m;
		if (n == cap) break;
	}
	(void)close(fd);
	return n;
}

static void read_task_wchan(const char *dir, const char *name, struct host_thread *out) {
	char path[PATH_MAX];
	if (snprintf(path, sizeof(path), "%s/%s/wchan", dir, name) >= (int)sizeof(path)) return;
	char buf[128];
	size_t n = read_small_proc_file(path, buf, sizeof(buf));
	if (n == 0) return;
	size_t start = 0;
	while (start < n && (buf[start] == ' ' || buf[start] == '\t' || buf[start] == '\n' || buf[start] == '\r')) start++;
	size_t end = n;
	while (end > start && (buf[end - 1] == ' ' || buf[end - 1] == '\t' || buf[end - 1] == '\n' || buf[end - 1] == '\r')) end--;
	if (end <= start) return;
	if (end - start == 1 && buf[start] == '0') return;
	size_t dst = 0;
	for (size_t i = start; i < end && dst + 1 < sizeof(out->wchan); i++) {
		unsigned char c = (unsigned char)buf[i];
		if (c < 0x20 || c > 0x7e || c == '"' || c == '\\') break;
		out->wchan[dst++] = (char)c;
	}
	out->wchan[dst] = '\0';
}

static int parse_u64_after_prefix(const char *line, size_t len, const char *prefix, uint64_t *val) {
	size_t plen = strlen(prefix);
	if (len <= plen || memcmp(line, prefix, plen) != 0) return 0;
	size_t i = plen;
	while (i < len && (line[i] == ' ' || line[i] == '\t')) i++;
	if (i >= len || line[i] < '0' || line[i] > '9') return 0;
	uint64_t v = 0;
	for (; i < len && line[i] >= '0' && line[i] <= '9'; i++) {
		if (v > (UINT64_MAX - (uint64_t)(line[i] - '0')) / 10) return 0;
		v = v * 10 + (uint64_t)(line[i] - '0');
	}
	*val = v;
	return 1;
}

static void read_task_status(const char *dir, const char *name, struct host_thread *out) {
	char path[PATH_MAX];
	if (snprintf(path, sizeof(path), "%s/%s/status", dir, name) >= (int)sizeof(path)) return;
	char buf[4096];
	size_t n = read_small_proc_file(path, buf, sizeof(buf));
	if (n == 0) return;
	size_t i = 0;
	while (i < n) {
		size_t ls = i;
		while (i < n && buf[i] != '\n') i++;
		size_t llen = i - ls;
		if (i < n && buf[i] == '\n') i++;
		uint64_t v = 0;
		if (parse_u64_after_prefix(buf + ls, llen, "voluntary_ctxt_switches:", &v)) {
			out->vol_ctxt = v;
			out->has_ctxt = 1;
		} else if (parse_u64_after_prefix(buf + ls, llen, "nonvoluntary_ctxt_switches:", &v)) {
			out->nonvol_ctxt = v;
			out->has_ctxt = 1;
		}
	}
}

static void read_task_schedstat(const char *dir, const char *name, struct host_thread *out) {
	char path[PATH_MAX];
	if (snprintf(path, sizeof(path), "%s/%s/schedstat", dir, name) >= (int)sizeof(path)) return;
	char buf[256];
	size_t n = read_small_proc_file(path, buf, sizeof(buf));
	if (n == 0) return;
	size_t i = 0;
	uint64_t vals[2] = {0, 0};
	for (int k = 0; k < 2; k++) {
		while (i < n && (buf[i] == ' ' || buf[i] == '\t')) i++;
		if (i >= n || buf[i] < '0' || buf[i] > '9') return;
		uint64_t v = 0;
		for (; i < n && buf[i] >= '0' && buf[i] <= '9'; i++) {
			if (v > (UINT64_MAX - (uint64_t)(buf[i] - '0')) / 10) return;
			v = v * 10 + (uint64_t)(buf[i] - '0');
		}
		vals[k] = v;
	}
	out->runq_wait_ns = vals[1];
	out->has_schedstat = 1;
}

/* Reads one task's stat file, plus optional sibling wchan/status/schedstat
   files. Returns 0 on success, -1 if stat could not be read or did not parse
   -- a thread that exits between the directory scan and this open is the
   ordinary case and is counted, not reported as a failure. */
static int read_task_stat(const char *dir, const char *name, struct host_thread *out) {
	char path[PATH_MAX];
	if (snprintf(path, sizeof(path), "%s/%s/stat", dir, name) >= (int)sizeof(path)) return -1;
	char buf[1024];
	size_t n = read_small_proc_file(path, buf, sizeof(buf));
	if (n == 0) return -1;
	if (parse_proc_stat(buf, n, out) != 0) return -1;
	read_task_wchan(dir, name, out);
	read_task_status(dir, name, out);
	read_task_schedstat(dir, name, out);
	return 0;
}

/* Emits one sample as one or more KIND_HOST records. A payload is capped at
   MAX_PAYLOAD and a process can have more threads than fit, so the thread
   array is split across parts rather than truncated: every part carries its
   sample index and its part index, the last part says so, and the totals ride
   on every part so a consumer that receives a partial set can tell. Truncating
   silently would report a subset of threads as the whole process, which is the
   shape of error this stream exists to remove. */
static void emit_host_sample(uint64_t index, uint64_t wall, size_t n,
	uint64_t unreadable, uint64_t overflowed) {
	size_t i = 0;
	unsigned part = 0;
	do {
		char payload[MAX_PAYLOAD];
		int p = snprintf(payload, sizeof(payload),
			"{\"kind\":\"host_sample\",\"sample\":%" PRIu64 ",\"part\":%u,\"wall\":%" PRIu64 ",\"threads\":[",
			index, part, wall);
		if (p < 0 || (size_t)p >= sizeof(payload)) return;
		size_t first = i;
		while (i < n) {
			char entry[384];
			const struct host_thread *th = &host_sample_threads[i];
			int e = snprintf(entry, sizeof(entry),
				"%s{\"tid\":%" PRIu64 ",\"state\":\"%c\",\"utime_ticks\":%" PRIu64 ",\"stime_ticks\":%" PRIu64 ",\"minflt\":%" PRIu64 ",\"majflt\":%" PRIu64,
				i > first ? "," : "", th->tid, th->state,
				th->utime_ticks, th->stime_ticks, th->minflt, th->majflt);
			if (e < 0 || (size_t)e >= sizeof(entry)) { i++; overflowed++; continue; }
			if (th->has_cpu) {
				int w2 = snprintf(entry + e, sizeof(entry) - (size_t)e, ",\"cpu\":%d", th->cpu);
				if (w2 < 0 || (size_t)(e + w2) >= sizeof(entry)) { i++; overflowed++; continue; }
				e += w2;
			}
			if (th->wchan[0] != '\0') {
				int w2 = snprintf(entry + e, sizeof(entry) - (size_t)e, ",\"wchan\":\"%s\"", th->wchan);
				if (w2 < 0 || (size_t)(e + w2) >= sizeof(entry)) { i++; overflowed++; continue; }
				e += w2;
			}
			if (th->has_ctxt) {
				int w2 = snprintf(entry + e, sizeof(entry) - (size_t)e, ",\"vol_ctxt\":%" PRIu64 ",\"nonvol_ctxt\":%" PRIu64,
					th->vol_ctxt, th->nonvol_ctxt);
				if (w2 < 0 || (size_t)(e + w2) >= sizeof(entry)) { i++; overflowed++; continue; }
				e += w2;
			}
			if (th->has_schedstat) {
				int w2 = snprintf(entry + e, sizeof(entry) - (size_t)e, ",\"runq_wait_ns\":%" PRIu64, th->runq_wait_ns);
				if (w2 < 0 || (size_t)(e + w2) >= sizeof(entry)) { i++; overflowed++; continue; }
				e += w2;
			}
			if ((size_t)e + 1 >= sizeof(entry)) { i++; overflowed++; continue; }
			entry[e++] = '}';
			entry[e] = '\0';
			if ((size_t)p + (size_t)e + HOST_SAMPLE_SUFFIX_RESERVE >= sizeof(payload)) break;
			memcpy(payload + p, entry, (size_t)e);
			p += e;
			i++;
		}
		/* A part that admitted nothing while threads remain cannot make
		   progress; charge the entry that does not fit and move on rather
		   than spin. Unreachable at the current entry and reserve sizes, and
		   kept so a future widening of either cannot hang the sampler. */
		if (i == first && i < n) { i++; overflowed++; }
		int w = snprintf(payload + p, sizeof(payload) - (size_t)p,
			"],\"last\":%s,\"in_part\":%zu,\"threads_total\":%zu,\"unreadable\":%" PRIu64 ",\"overflowed\":%" PRIu64 "}",
			i >= n ? "true" : "false", i - first, n, unreadable, overflowed);
		if (w < 0 || (size_t)(p + w) >= sizeof(payload)) return;
		p += w;
		if (queue_pending(KIND_HOST, wall, payload, (size_t)p) == 0) atomic_fetch_add(&host_sample_records, 1);
		part++;
	} while (i < n);
}

/* Takes one sample of every task under the configured root. The sampler thread
   is itself one of those tasks and is reported like any other: it is a real
   thread of this process consuming real time, and omitting it would make the
   sample disagree with the process it describes. */
static int take_host_sample(uint64_t index) {
	DIR *d = opendir(host_sample_root);
	if (d == NULL) return -1;
	size_t n = 0;
	uint64_t unreadable = 0, overflowed = 0;
	struct dirent *e;
	while ((e = readdir(d)) != NULL) {
		if (e->d_name[0] == '.') continue;
		if (n == HOST_SAMPLE_MAX_THREADS) { overflowed++; continue; }
		if (read_task_stat(host_sample_root, e->d_name, &host_sample_threads[n]) != 0) { unreadable++; continue; }
		n++;
	}
	(void)closedir(d);
	emit_host_sample(index, now_ns(), n, unreadable, overflowed);
	atomic_fetch_add(&host_samples_taken, 1);
	return 0;
}

static void *host_sample_worker(void *arg) {
	(void)arg;
	finalize_writer = 1;
	long period = 1000000000L / host_sample_hz;
	for (uint64_t index = 0;; index++) {
		if (take_host_sample(index) != 0) {
			/* The root went away mid-run. Say so once and stop, rather than
			   fail every interval for the rest of the process. */
			const char *failure = "{\"state\":\"producer_failure\",\"error\":\"host sample root became unreadable\"}";
			(void)queue_pending(KIND_FAILURE, now_ns(), failure, strlen(failure));
			return NULL;
		}
		pthread_mutex_lock(&host_sample_mu);
		if (!host_sample_stop) {
			struct timespec deadline;
			if (clock_gettime(CLOCK_REALTIME, &deadline) == 0) {
				deadline.tv_nsec += period;
				if (deadline.tv_nsec >= 1000000000L) { deadline.tv_nsec -= 1000000000L; deadline.tv_sec++; }
				while (!host_sample_stop) {
					if (pthread_cond_timedwait(&host_sample_cond, &host_sample_mu, &deadline) == ETIMEDOUT) break;
				}
			}
		}
		int stop = host_sample_stop;
		pthread_mutex_unlock(&host_sample_mu);
		if (stop) return NULL;
	}
}

/* Reads the sampler's configuration and settles its disposition. Called before
   the capability record is built so that record states the outcome. */
static void configure_host_sampler(void) {
	const char *rate = getenv("CUDAPROF_HOST_SAMPLE");
	if (rate == NULL || *rate == '\0') return;
	char *end = NULL;
	long hz = strtol(rate, &end, 10);
	if (end == rate || (end != NULL && *end != '\0') || hz <= 0) return;
	if (hz > HOST_SAMPLE_MAX_HZ) hz = HOST_SAMPLE_MAX_HZ;
	host_sample_hz = (int)hz;
#if defined(_SC_CLK_TCK)
	long tck = sysconf(_SC_CLK_TCK);
	if (tck > 0) host_sample_clk_tck = tck;
#endif
	/* The root is overridable so the controls can drive the shipping sampler
	   against a fixture tree on a host with no /proc. An overridden root is
	   reported in the capability record: a fixture run and a real one must
	   never be indistinguishable to a reader. */
	const char *root = getenv("CUDAPROF_HOST_SAMPLE_ROOT");
	if (root != NULL && *root != '\0') {
		size_t len = strlen(root);
		int printable = len <= HOST_SAMPLE_ROOT_MAX;
		for (size_t i = 0; printable && i < len; i++) {
			unsigned char c = (unsigned char)root[i];
			if (c < 0x20 || c == '"' || c == '\\') printable = 0;
		}
		if (!printable) { host_sample_hz = 0; host_sample_disposition = "root_rejected"; return; }
		memcpy(host_sample_root, root, len + 1);
		host_sample_root_override = 1;
	} else {
		/* /proc is where this tier's data lives and it exists only on Linux.
		   Elsewhere the sampler compiles and is inert, and the capability
		   record says which. */
#ifdef __linux__
		memcpy(host_sample_root, "/proc/self/task", sizeof("/proc/self/task"));
#else
		host_sample_hz = 0;
		host_sample_disposition = "root_unavailable";
		return;
#endif
	}
	DIR *probe = opendir(host_sample_root);
	if (probe == NULL) { host_sample_hz = 0; host_sample_disposition = "root_unavailable"; return; }
	(void)closedir(probe);
	host_sample_disposition = "sampling";
}

static void start_host_sampler(void) {
	if (host_sample_hz <= 0) return;
	if (pthread_create(&host_sampler, NULL, host_sample_worker, NULL) != 0) {
		host_sample_disposition = "thread_failed";
		const char *failure = "{\"state\":\"producer_failure\",\"error\":\"host sampler thread creation failed\"}";
		(void)write_record(KIND_FAILURE, now_ns(), failure, strlen(failure));
		return;
	}
	host_sample_running = 1;
}

/* Stopped and joined before the drain, so its last record is in the ring
   before worker_stop and reaches the journal ahead of the finalized record. */
static void stop_host_sampler(void) {
	if (!host_sample_running) return;
	pthread_mutex_lock(&host_sample_mu);
	host_sample_stop = 1;
	pthread_cond_signal(&host_sample_cond);
	pthread_mutex_unlock(&host_sample_mu);
	if (pthread_join(host_sampler, NULL) != 0) atomic_store(&producer_failed, 1);
	host_sample_running = 0;
}

/* device_active records that CUPTI asked this process for an activity buffer,
   which it does only when there is device work to store. It is the one piece
   of evidence a journal that never finalizes still carries: activity and API
   records stay inside CUPTI until a flush, so a target that exits through
   exit_group leaves a journal holding bootstrap and capability and nothing
   else -- byte for byte what a process that never touched CUDA leaves. A
   consumer reading that cannot tell a lost capture from a wrapper script, and
   refusing both costs a shell-wrapped run every record its children collected.

   Written once, directly rather than through the queue, because the drain that
   empties the queue is exactly what the exiting target does not reach. The
   constructor publishes it if the request arrives before the capability record
   is down, since a consumer refuses an activity record that precedes one. */
static void rechain_sigterm(void);

static void publish_device_active(void) {
	int expected = 0;
	if (!atomic_compare_exchange_strong(&device_active_written, &expected, 1)) return;
	static const char record[] = "{\"kind\":\"activity\",\"subtype\":\"device_active\"}";
	(void)write_record(KIND_ACTIVITY, now_ns(), record, sizeof(record) - 1);
}

static void note_device_active(void) {
	if (atomic_load_explicit(&device_active, memory_order_relaxed)) return;
	if (sigterm_rechain) rechain_sigterm();
	if (atomic_exchange_explicit(&device_active, 1, memory_order_relaxed)) return;
	if (atomic_load_explicit(&journal_ready, memory_order_acquire)) publish_device_active();
}

static void buffer_requested_impl(uint8_t **buffer, size_t *size, size_t *max_records);

static void CUPTIAPI buffer_requested(uint8_t **buffer, size_t *size, size_t *max_records) {
	if (!overhead_counters_enabled) {
		buffer_requested_impl(buffer, size, max_records);
		return;
	}
	unsigned active = collection_active();
	uint64_t began = now_ns();
	buffer_requested_impl(buffer, size, max_records);
	overhead_add(&overhead_callbacks[active][OH_REQUEST], began);
}

static void buffer_requested_impl(uint8_t **buffer, size_t *size, size_t *max_records) {
	*buffer = NULL; *size = 0;
	if (atomic_load_explicit(&shutdown_started, memory_order_relaxed)) { *max_records = 0; return; }
	note_device_active();
	for (int i = 0; i < buffer_count; i++) {
		if (atomic_load_explicit(&buffer_busy[i], memory_order_relaxed) != 0) continue;
		int expected = 0;
		if (atomic_compare_exchange_strong_explicit(&buffer_busy[i], &expected, 1, memory_order_acquire, memory_order_relaxed)) {
			*buffer = buffer_pool[i];
			*size = BUFFER_BYTES;
			atomic_fetch_add_explicit(&buffers_granted, 1, memory_order_relaxed);
			if (!atomic_load_explicit(&buffer_touched[i], memory_order_relaxed) &&
			    !atomic_exchange_explicit(&buffer_touched[i], 1, memory_order_relaxed)) {
				atomic_fetch_add_explicit(&buffers_touched, 1, memory_order_relaxed);
			}
			uint64_t held = atomic_fetch_add_explicit(&buffers_held, 1, memory_order_relaxed) + 1;
			uint64_t high = atomic_load_explicit(&buffers_high_water, memory_order_relaxed);
			while (held > high && !atomic_compare_exchange_weak_explicit(&buffers_high_water, &high, held, memory_order_relaxed, memory_order_relaxed)) { }
			break;
		}
	}
	if (*buffer == NULL) atomic_fetch_add_explicit(&buffers_exhausted, 1, memory_order_relaxed);
	*max_records = 0;
}

/* configure_buffer_pool reads CUDAPROF_BUFFER_POOL, the number of buffers
   CUPTI may hold at once, 1 to BUFFER_POOL_MAX. It returns a failure record
   for a value outside that range, which runs with the default. */
static const char *configure_buffer_pool(void) {
	const char *v = getenv("CUDAPROF_BUFFER_POOL");
	if (v == NULL || *v == '\0') return NULL;
	char *end = NULL;
	long n = strtol(v, &end, 10);
	if (end == v || *end != '\0' || n < 1 || n > BUFFER_POOL_MAX) return "{\"state\":\"producer_failure\",\"error\":\"CUDAPROF_BUFFER_POOL is not a buffer count from 1 to " CUDAPROF_XSTR(BUFFER_POOL_MAX) "; using " CUDAPROF_XSTR(BUFFER_POOL) "\"}";
	buffer_count = (int)n;
	return NULL;
}

/* configure_args_queue reads CUDAPROF_ARGS_QUEUE, the args queue's slots, 1
   to ARGS_QUEUE_MAX, and allocates the queue, its drop list and the drain's
   scratch for drop records. A value outside that range is reported in a
   failure record and the default used. It returns -1 if the queue cannot be
   allocated, and argument capture is then unavailable. */
static int configure_args_queue(void) {
	const char *v = getenv("CUDAPROF_ARGS_QUEUE");
	if (v != NULL && *v != '\0') {
		char *end = NULL;
		long n = strtol(v, &end, 10);
		if (end == v || *end != '\0' || n < 1 || n > ARGS_QUEUE_MAX) {
			static const char failure[] = "{\"state\":\"producer_failure\",\"error\":\"CUDAPROF_ARGS_QUEUE is not a slot count from 1 to " CUDAPROF_XSTR(ARGS_QUEUE_MAX) "; using " CUDAPROF_XSTR(ARGS_QUEUE) "\"}";
			(void)write_record(KIND_FAILURE, now_ns(), failure, sizeof(failure) - 1);
		} else {
			args_capacity = (size_t)n;
		}
	}
	args_ring = calloc(args_capacity, sizeof(*args_ring));
	args_drops = calloc(args_capacity, sizeof(*args_drops));
	args_drop_batch = calloc(ARGS_DROP_BATCH, sizeof(*args_drop_batch));
	if (args_ring != NULL && args_drops != NULL && args_drop_batch != NULL) return 0;
	free(args_ring);
	free(args_drops);
	free(args_drop_batch);
	args_ring = NULL;
	args_drops = NULL;
	args_drop_batch = NULL;
	static const char failure[] = "{\"state\":\"producer_failure\",\"error\":\"args queue allocation failed\"}";
	(void)write_record(KIND_FAILURE, now_ns(), failure, sizeof(failure) - 1);
	return -1;
}

/* format_buffer_pool writes the pool's accounting as a JSON object. */
static void format_buffer_pool(char *buf, size_t size) {
	int n = snprintf(buf, size, "{\"buffers\":%d,\"buffer_bytes\":%u,\"granted\":%" PRIu64 ",\"exhausted\":%" PRIu64 ",\"high_water\":%" PRIu64 ",\"touched\":%" PRIu64 "}",
		buffer_count, (unsigned)BUFFER_BYTES, atomic_load(&buffers_granted), atomic_load(&buffers_exhausted), atomic_load(&buffers_high_water), atomic_load(&buffers_touched));
	if (n < 0 || (size_t)n >= size) snprintf(buf, size, "null");
}

static int buffer_pool_index(const uint8_t *buffer) {
	if (buffer == NULL) return -1;
	uintptr_t base = (uintptr_t)buffer_pool[0];
	uintptr_t ptr = (uintptr_t)buffer;
	if (ptr < base) return -1;
	uintptr_t off = ptr - base;
	if (off >= (uintptr_t)buffer_count * (uintptr_t)BUFFER_BYTES) return -1;
	if ((off % BUFFER_BYTES) != 0) return -1;
	return (int)(off / BUFFER_BYTES);
}

static void release_buffer_slot(int slot) {
	atomic_fetch_sub_explicit(&buffers_held, 1, memory_order_relaxed);
	atomic_store_explicit(&buffer_busy[slot], 0, memory_order_release);
}

static void release_buffer(uint8_t *buffer) {
	int slot = buffer_pool_index(buffer);
	if (slot >= 0) release_buffer_slot(slot);
}

static int buffers_in_use(void) {
	for (int i = 0; i < buffer_count; i++) if (atomic_load(&buffer_busy[i])) return 1;
	return 0;
}

/* Records how long one buffer-completed callback owned the CUPTI buffer.
   Callback latency is the cost backpressure trades loss for, so it is
   measured on every exit path rather than inferred. bytes is the buffer's
   valid size and records the activity records decoded from it. */
static void note_callback_latency(uint64_t began, uint64_t bytes, uint32_t records) {
	uint64_t ended = now_ns(), elapsed = ended - began;
	diag_note(DIAG_BUFFER_COMPLETE, began, ended, bytes, records);
	atomic_fetch_add(&callback_count, 1);
	atomic_fetch_add(&callback_total_nanos, elapsed);
	uint64_t observed = atomic_load(&callback_max_nanos);
	while (elapsed > observed && !atomic_compare_exchange_weak(&callback_max_nanos, &observed, elapsed)) { }
}

#include "cupti_memory.h"

#define BATCH_POOL_SLOTS 4
static struct pending_record batch_pool[BATCH_POOL_SLOTS][ENQUEUE_BATCH];
static atomic_int batch_pool_busy[BATCH_POOL_SLOTS];

static struct pending_record *acquire_batch_slots(int *pool_idx) {
	for (int i = 0; i < BATCH_POOL_SLOTS; i++) {
		int expected = 0;
		if (atomic_compare_exchange_strong(&batch_pool_busy[i], &expected, 1)) {
			*pool_idx = i;
			return batch_pool[i];
		}
	}
	*pool_idx = -1;
	return malloc(ENQUEUE_BATCH * sizeof(struct pending_record));
}

static void release_batch_slots(struct pending_record *slots, int pool_idx) {
	if (pool_idx >= 0) {
		atomic_store(&batch_pool_busy[pool_idx], 0);
	} else {
		free(slots);
	}
}

static void buffer_completed_impl(CUcontext context, uint32_t stream_id, uint8_t *buffer, size_t size, size_t valid_size);

static void CUPTIAPI buffer_completed(CUcontext context, uint32_t stream_id, uint8_t *buffer, size_t size, size_t valid_size) {
	if (!overhead_counters_enabled) {
		buffer_completed_impl(context, stream_id, buffer, size, valid_size);
		return;
	}
	unsigned active = collection_active();
	uint64_t began = now_ns();
	buffer_completed_impl(context, stream_id, buffer, size, valid_size);
	overhead_add(&overhead_callbacks[active][OH_COMPLETE], began);
}

#ifdef CUDAPROF_TEST_HARNESS
static _Atomic unsigned test_dormant_buffer_fast_discards;
unsigned cudaprof_test_dormant_buffer_fast_discards(void);
unsigned cudaprof_test_dormant_buffer_fast_discards(void) {
	return atomic_load_explicit(&test_dormant_buffer_fast_discards, memory_order_relaxed);
}
#endif

static void buffer_completed_impl(CUcontext context, uint32_t stream_id, uint8_t *buffer, size_t size, size_t valid_size) {
	uintptr_t begin = (uintptr_t)buffer, end, rp;
	int buffer_slot = buffer_pool_index(buffer);
	/* Minimal fast-path discard when dormant (outside an open capture range,
	   not draining a closing range, not capturing a CUDA graph, and timing
	   diagnostics off): avoids clock_gettime, callback_active RMWs, latency
	   counters, scratch allocation, and CUPTI dropped-record queries for
	   sticky GRAPH_TRACE buffers while dormant. Finalize quiescence still
	   waits on buffers_in_use() until release_buffer_slot clears buffer_busy. */
	if (buffer_slot >= 0 && buffer != NULL && valid_size <= size && size <= BUFFER_BYTES && begin <= UINTPTR_MAX - valid_size &&
	    is_range_gated() &&
	    !diag_enabled &&
	    !atomic_load_explicit(&collecting, memory_order_relaxed) &&
	    !atomic_load_explicit(&range_draining, memory_order_relaxed) &&
	    atomic_load_explicit(&in_graph_capture, memory_order_relaxed) == 0) {
#ifdef CUDAPROF_TEST_HARNESS
		atomic_fetch_add_explicit(&test_dormant_buffer_fast_discards, 1, memory_order_relaxed);
#endif
		release_buffer_slot(buffer_slot);
		return;
	}
	uint64_t callback_began = now_ns();
	atomic_fetch_add(&callback_active, 1);
	if (atomic_load(&callbacks_closed)) {
		if (buffer_slot >= 0) release_buffer_slot(buffer_slot);
		atomic_fetch_sub(&callback_active, 1);
		note_callback_latency(callback_began, 0, 0);
		return;
	}
	if (buffer_slot < 0 || buffer == NULL || valid_size > size || size > BUFFER_BYTES || begin > UINTPTR_MAX - valid_size) {
		const char *failure = "{\"state\":\"producer_failure\",\"error\":\"invalid CUPTI callback buffer span\"}";
		(void)queue_pending(KIND_FAILURE, now_ns(), failure, strlen(failure));
		if (buffer_slot >= 0) release_buffer_slot(buffer_slot);
		atomic_fetch_sub(&callback_active, 1);
		note_callback_latency(callback_began, 0, 0);
		return;
	}
	if (is_range_gated() &&
	     !atomic_load_explicit(&collecting, memory_order_relaxed) &&
	     !atomic_load_explicit(&range_draining, memory_order_relaxed) &&
	     atomic_load_explicit(&in_graph_capture, memory_order_relaxed) == 0) {
		release_buffer_slot(buffer_slot);
		atomic_fetch_sub(&callback_active, 1);
		note_callback_latency(callback_began, valid_size, 0);
		return;
	}
	end = begin + valid_size;
	int batch_pool_idx = -1;
	struct pending_record *batch_slots = acquire_batch_slots(&batch_pool_idx);
	struct pending_batch batch = {batch_slots, 0, batch_slots != NULL ? ENQUEUE_BATCH : 0};
	struct pending_batch *prev_batch = active_enqueue_batch;
	if (batch_slots != NULL) active_enqueue_batch = &batch;
	CUpti_Activity *record = NULL;
	CUptiResult next = CUPTI_SUCCESS;
	uint32_t decoded = 0;
	while (valid_size != 0 && (next = cuptiActivityGetNextRecord(buffer, valid_size, &record)) == CUPTI_SUCCESS && record != NULL) {
		decoded++;
		rp = (uintptr_t)record;
		if (rp < begin || rp + sizeof(CUpti_Activity) < rp || rp + sizeof(CUpti_Activity) > end) {
			const char *failure = "{\"state\":\"producer_failure\",\"error\":\"CUPTI record header outside returned buffer\"}";
			(void)queue_pending(KIND_FAILURE, now_ns(), failure, strlen(failure));
			break;
		}
		if (record->kind == CUPTI_ACTIVITY_KIND_KERNEL || record->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
			if (rp + sizeof(CUDAPROF_KERNEL_TYPE) < rp || rp + sizeof(CUDAPROF_KERNEL_TYPE) > end) { const char *failure = "{\"state\":\"producer_failure\",\"error\":\"short kernel record\"}"; (void)queue_pending(KIND_FAILURE, now_ns(), failure, strlen(failure)); break; }
			const CUDAPROF_KERNEL_TYPE *k = (const CUDAPROF_KERNEL_TYPE *)record;
			if (hw_trace_requested && (k->start == 0 || k->end == 0)) {
				atomic_fetch_add(&hw_trace_zero_ts_kernels, 1);
			}
			/* The rest of the launch geometry. A cluster of 0x0x0 is CUPTI's
			   answer for a launch that set no cluster, which a reader must not
			   confuse with a 1x1x1 cluster that was asked for, so the dims are
			   written as CUPTI gave them. */
			char geometry[256];
			int gn = snprintf(geometry, sizeof(geometry),
				",\"cluster\":[%u,%u,%u],\"static_shared_memory\":%u,\"local_memory_per_thread\":%u,\"local_memory_total\":%" PRIu64 ",\"launch_type\":%u,\"shared_memory_executed\":%u",
				(unsigned)k->clusterX, (unsigned)k->clusterY, (unsigned)k->clusterZ,
				(unsigned)(k->staticSharedMemory > 0 ? k->staticSharedMemory : 0),
				(unsigned)k->localMemoryPerThread, (uint64_t)k->localMemoryTotal_v2,
				(unsigned)k->launchType, (unsigned)k->sharedMemoryExecuted);
#ifdef CUDAPROF_DEVICE_LAUNCHED
			/* Only with argument capture, whose graph snapshots it qualifies. */
			if (args_enabled && gn > 0 && (size_t)gn < sizeof(geometry))
				gn += snprintf(geometry + gn, sizeof(geometry) - (size_t)gn, ",\"device_launched\":%s", k->isDeviceLaunched ? "true" : "false");
#endif
			if (gn < 0 || (size_t)gn >= sizeof(geometry)) geometry[0] = '\0';
			if (atomic_load(&pmsampling_seen_device) < 0) {
				atomic_store(&pmsampling_seen_device, (int32_t)k->deviceId);
			}
			(void)append_activity("kernel", k->name, k->start, k->end, 0, k->queued, k->submitted, 0, 0, 0, k->deviceId, k->contextId, k->streamId, k->correlationId,
				(uint32_t)(k->gridX > 0 ? k->gridX : 0),
				(uint32_t)(k->gridY > 0 ? k->gridY : 0),
				(uint32_t)(k->gridZ > 0 ? k->gridZ : 0),
				(uint32_t)(k->blockX > 0 ? k->blockX : 0),
				(uint32_t)(k->blockY > 0 ? k->blockY : 0),
				(uint32_t)(k->blockZ > 0 ? k->blockZ : 0),
				(uint32_t)k->registersPerThread,
				(uint32_t)(k->dynamicSharedMemory > 0 ? k->dynamicSharedMemory : 0),
				(uint32_t)(k->staticSharedMemory > 0 ? k->staticSharedMemory : 0),
				CUDAPROF_GRAPH_ID(k), CUDAPROF_GRAPH_NODE_ID(k), CUDAPROF_GRAPH_NODE_ID(k) ? graph_module(CUDAPROF_GRAPH_NODE_ID(k), 1) : launch_module(k->correlationId), geometry);
		} else if (record->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
			if (rp + sizeof(CUpti_ActivityMemcpy6) < rp || rp + sizeof(CUpti_ActivityMemcpy6) > end) { const char *failure = "{\"state\":\"producer_failure\",\"error\":\"short Memcpy6 record\"}"; (void)queue_pending(KIND_FAILURE, now_ns(), failure, strlen(failure)); break; }
			const CUpti_ActivityMemcpy6 *m6 = (const CUpti_ActivityMemcpy6 *)record;
			(void)append_activity("memcpy", "", m6->start, m6->end, m6->bytes, 0, 0, m6->copyKind, 0, m6->runtimeCorrelationId, m6->deviceId, m6->contextId, m6->streamId, m6->correlationId,
				0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, NULL);
		} else if (record->kind == CUPTI_ACTIVITY_KIND_MEMCPY2) {
			if (rp + sizeof(CUpti_ActivityMemcpyPtoP4) < rp || rp + sizeof(CUpti_ActivityMemcpyPtoP4) > end) { const char *failure = "{\"state\":\"producer_failure\",\"error\":\"short MemcpyPtoP4 record\"}"; (void)queue_pending(KIND_FAILURE, now_ns(), failure, strlen(failure)); break; }
			const CUpti_ActivityMemcpyPtoP4 *m2 = (const CUpti_ActivityMemcpyPtoP4 *)record;
			char peer[96];
			int pn = snprintf(peer, sizeof(peer), ",\"src_device\":%u,\"dst_device\":%u", m2->srcDeviceId, m2->dstDeviceId);
			if (pn < 0 || (size_t)pn >= sizeof(peer)) peer[0] = '\0';
			(void)append_activity("memcpy", "", m2->start, m2->end, m2->bytes, 0, 0, m2->copyKind, 0, 0, m2->deviceId, m2->contextId, m2->streamId, m2->correlationId,
				0, 0, 0, 0, 0, 0, 0, 0, 0, m2->graphId, m2->graphNodeId, 0, peer);
		} else if (record->kind == CUPTI_ACTIVITY_KIND_MEMSET) {
			if (rp + sizeof(CUpti_ActivityMemset4) < rp || rp + sizeof(CUpti_ActivityMemset4) > end) { const char *failure = "{\"state\":\"producer_failure\",\"error\":\"short Memset4 record\"}"; (void)queue_pending(KIND_FAILURE, now_ns(), failure, strlen(failure)); break; }
			const CUpti_ActivityMemset4 *ms = (const CUpti_ActivityMemset4 *)record;
			(void)append_activity("memset", "", ms->start, ms->end, ms->bytes, 0, 0, 0, ms->value, 0, ms->deviceId, ms->contextId, ms->streamId, ms->correlationId,
				0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, NULL);
		} else if (record->kind == CUPTI_ACTIVITY_KIND_UNIFIED_MEMORY_COUNTER) {
			if (rp + sizeof(CUpti_ActivityUnifiedMemoryCounter3) < rp || rp + sizeof(CUpti_ActivityUnifiedMemoryCounter3) > end) { const char *failure = "{\"state\":\"producer_failure\",\"error\":\"short UnifiedMemoryCounter3 record\"}"; (void)queue_pending(KIND_FAILURE, now_ns(), failure, strlen(failure)); break; }
			(void)append_unified_memory((const CUpti_ActivityUnifiedMemoryCounter3 *)record);
		} else if (record->kind == CUPTI_ACTIVITY_KIND_DRIVER || record->kind == CUPTI_ACTIVITY_KIND_RUNTIME) {
			if (rp + sizeof(CUpti_ActivityAPI) < rp || rp + sizeof(CUpti_ActivityAPI) > end) { const char *failure = "{\"state\":\"producer_failure\",\"error\":\"short API record\"}"; (void)queue_pending(KIND_FAILURE, now_ns(), failure, strlen(failure)); break; }
			if (api_record_mode != API_RECORDS_OFF) {
				const CUpti_ActivityAPI *api = (const CUpti_ActivityAPI *)record;
				int driver = record->kind == CUPTI_ACTIVITY_KIND_DRIVER;
				if (api_keep(driver ? API_DRIVER : API_RUNTIME, (uint32_t)api->cbid)) (void)append_api(driver ? "driver" : "runtime", api);
			}
		} else if (record->kind == CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION) {
			if (rp + sizeof(CUpti_ActivityExternalCorrelation) < rp || rp + sizeof(CUpti_ActivityExternalCorrelation) > end) { const char *failure = "{\"state\":\"producer_failure\",\"error\":\"short external correlation record\"}"; (void)queue_pending(KIND_FAILURE, now_ns(), failure, strlen(failure)); break; }
			const CUpti_ActivityExternalCorrelation *x = (const CUpti_ActivityExternalCorrelation *)record;
			(void)append_external((uint32_t)x->externalKind, x->externalId, x->correlationId);
		} else if (record->kind == CUPTI_ACTIVITY_KIND_OVERHEAD) {
			if (rp + sizeof(CUpti_ActivityOverhead) < rp || rp + sizeof(CUpti_ActivityOverhead) > end) { const char *failure = "{\"state\":\"producer_failure\",\"error\":\"short Overhead record\"}"; (void)queue_pending(KIND_FAILURE, now_ns(), failure, strlen(failure)); break; }
			(void)append_overhead((const CUpti_ActivityOverhead *)record);
		} else if (record->kind == CUPTI_ACTIVITY_KIND_GRAPH_TRACE) {
			if (rp + sizeof(CUpti_ActivityGraphTrace) < rp || rp + sizeof(CUpti_ActivityGraphTrace) > end) { const char *failure = "{\"state\":\"producer_failure\",\"error\":\"short GraphTrace record\"}"; (void)queue_pending(KIND_FAILURE, now_ns(), failure, strlen(failure)); break; }
			if (!is_range_gated() || atomic_load(&collecting) || atomic_load(&range_draining)) {
				(void)append_graph_trace((const CUpti_ActivityGraphTrace *)record);
			}
		} else if (record->kind == CUPTI_ACTIVITY_KIND_SYNCHRONIZATION) {
			if (rp + sizeof(CUpti_ActivitySynchronization) < rp || rp + sizeof(CUpti_ActivitySynchronization) > end) { const char *failure = "{\"state\":\"producer_failure\",\"error\":\"short Synchronization record\"}"; (void)queue_pending(KIND_FAILURE, now_ns(), failure, strlen(failure)); break; }
			(void)append_sync((const CUpti_ActivitySynchronization *)record);
		} else if (record->kind == CUPTI_ACTIVITY_KIND_MARKER) {
			if (rp + sizeof(CUpti_ActivityMarker2) < rp || rp + sizeof(CUpti_ActivityMarker2) > end) { const char *failure = "{\"state\":\"producer_failure\",\"error\":\"short Marker2 record\"}"; (void)queue_pending(KIND_FAILURE, now_ns(), failure, strlen(failure)); break; }
			if (!is_range_gated() || atomic_load_explicit(&collecting, memory_order_relaxed) || atomic_load_explicit(&range_draining, memory_order_relaxed) || atomic_load_explicit(&in_graph_capture, memory_order_relaxed) > 0) {
				(void)append_marker((const CUpti_ActivityMarker2 *)record);
			}
		} else {
			/* Every other anomaly in this loop is recorded; a kind nobody
			   decodes was not. That silence is what let an unenabled MEMSET
			   read as idle device time for as long as it did: the consumer
			   cannot tell a kind that produced no records from a kind whose
			   records were dropped here. The record is skipped either way --
			   there is nothing to decode -- but the reader is told. */
			char failure[128];
			int fn = snprintf(failure, sizeof(failure), "{\"state\":\"producer_failure\",\"error\":\"undecoded CUPTI activity kind %u\"}", (unsigned)record->kind);
			if (fn > 0 && fn < (int)sizeof(failure)) (void)queue_pending(KIND_FAILURE, now_ns(), failure, (size_t)fn);
		}
	}
	if (next != CUPTI_ERROR_MAX_LIMIT_REACHED && next != CUPTI_SUCCESS) {
		const char *failure = "{\"state\":\"producer_failure\",\"error\":\"malformed CUPTI activity record\"}";
		(void)queue_pending(KIND_FAILURE, now_ns(), failure, strlen(failure));
	}
	size_t dropped = 0;
	if (cuptiActivityGetNumDroppedRecords(context, stream_id, &dropped) == CUPTI_SUCCESS) { atomic_fetch_add(&dropped_count, (uint64_t)dropped); atomic_fetch_add(&native_dropped_count, (uint64_t)dropped); }
	else { const char *failure = "{\"state\":\"producer_failure\",\"error\":\"CUPTI dropped-record query failed\"}"; (void)queue_pending(KIND_FAILURE, now_ns(), failure, strlen(failure)); }
	if (batch_slots != NULL) {
		(void)flush_enqueue_batch(&batch);
		active_enqueue_batch = prev_batch;
		release_batch_slots(batch_slots, batch_pool_idx);
	}
	release_buffer(buffer);
	(void)size;
	atomic_fetch_sub(&callback_active, 1);
	note_callback_latency(callback_began, valid_size, decoded);
}

/* Async-signal-safe by construction: an atomic store and one byte on the
   self-pipe, nothing else. No CUPTI call, no malloc, no lock, and no journal
   I/O happens in signal context; the terminator thread does all of that in a
   normal execution context. */
static void cudaprof_sigterm_handler(int signo, siginfo_t *info, void *context) {
	(void)signo;
	(void)info;
	(void)context;
	int saved = errno;
	atomic_store(&term_signalled, 1);
	if (term_pipe[1] >= 0) {
		const unsigned char byte = 1;
		ssize_t n;
		do { n = write(term_pipe[1], &byte, 1); } while (n < 0 && errno == EINTR);
		(void)n;
	}
	errno = saved;
	/* The target's own disposition is NOT run here. It used to be, inline,
	   and that made SIGTERM useless as a finalization route for any target
	   that installs a handler of its own -- which is every Go program, since
	   the Go runtime always installs one, and most C++ servers. The target's
	   handler would terminate the process while the terminator thread was
	   still waiting to be scheduled, and the journal would end unfinalized.
	   The terminator restores the previous disposition and re-raises once the
	   journal is closed, which is what the default-disposition case always
	   did; this is only the same thing for the rest. */
}

static void *terminator_thread(void *arg) {
	(void)arg;
	for (;;) {
		if (sigterm_rechain && !atomic_load_explicit(&shutdown_started, memory_order_relaxed)) {
			struct pollfd pfd = {term_pipe[0], POLLIN, 0};
			int pr = poll(&pfd, 1, 1000);
			if (pr == 0) {
				rechain_sigterm();
				continue;
			}
			if (pr < 0) {
				if (errno == EINTR) continue;
				return NULL;
			}
		}
		unsigned char byte;
		ssize_t n = read(term_pipe[0], &byte, 1);
		if (n > 0) break;
		if (n == 0) return NULL; /* write end closed: nothing to finalize */
		if (errno == EINTR) continue;
		return NULL;
	}
	if (!atomic_load(&term_signalled)) return NULL;
	cudaprof_cupti_finalize("signal", 0);
	/* Finalization is complete, so put back whatever disposition the target
	   had and deliver the signal again. One path covers both cases because
	   prev_sigterm IS the previous disposition: SIG_DFL for a target with
	   none, and the target's own handler otherwise. install_sigterm refuses to
	   install over SIG_IGN, so it is never that.

	   kill rather than raise: raise delivers to the calling thread, and this
	   thread belongs to the agent rather than to the target's runtime. A Go
	   runtime handles a process-directed SIGTERM through its normal path and
	   exits; a signal raised on a thread it does not know takes its
	   foreign-thread path instead.

	   The cost of doing this after finalization rather than before is that the
	   target's termination is delayed by the flush, and a finalize that hangs
	   leaves the target alive where it would previously have died. That
	   exposure is not new -- it is what the default-disposition case has
	   always had -- and the alternative is a route that silently collects
	   nothing. */
	pthread_mutex_lock(&sigterm_mu);
	struct sigaction prev = prev_sigterm;
	(void)sigaction(SIGTERM, &prev, NULL);
	pthread_mutex_unlock(&sigterm_mu);
	sigset_t set;
	sigemptyset(&set);
	sigaddset(&set, SIGTERM);
	(void)pthread_sigmask(SIG_BLOCK, &set, NULL);
	(void)kill(getpid(), SIGTERM);
	struct timespec ts = {0, 20000000};
	nanosleep(&ts, NULL);
	(void)pthread_sigmask(SIG_UNBLOCK, &set, NULL);
	return NULL;
}

/* pipe2 is the Linux path this producer ships on; the portable fallback keeps
   the controls runnable on a development host. */
static int open_term_pipe(void) {
#ifdef __linux__
	return pipe2(term_pipe, O_CLOEXEC);
#else
	if (pipe(term_pipe) != 0) return -1;
	for (int i = 0; i < 2; i++) (void)fcntl(term_pipe[i], F_SETFD, FD_CLOEXEC);
	return 0;
#endif
}

static void install_sigterm(void) {
	const char *rechain_env = getenv("CUDAPROF_SIGTERM_RECHAIN");
	sigterm_rechain = rechain_env != NULL && strcmp(rechain_env, "1") == 0;
	struct sigaction current;
	if (sigaction(SIGTERM, NULL, &current) != 0) return;
	/* A target that ignores SIGTERM is not terminating; do not resurrect the
	   signal just to finalize. */
	if (current.sa_handler == SIG_IGN) return;
	if (open_term_pipe() != 0) { term_pipe[0] = term_pipe[1] = -1; return; }
	if (pthread_create(&terminator, NULL, terminator_thread, NULL) != 0) {
		close(term_pipe[0]); close(term_pipe[1]); term_pipe[0] = term_pipe[1] = -1;
		return;
	}
	prev_sigterm = current;
	struct sigaction sa;
	memset(&sa, 0, sizeof(sa));
	sa.sa_sigaction = cudaprof_sigterm_handler;
	sa.sa_flags = SA_SIGINFO | SA_RESTART | SA_ONSTACK;
	sigfillset(&sa.sa_mask);
	if (sigaction(SIGTERM, &sa, NULL) == 0) sigterm_installed = 1;
}

/* Runtime environments such as Go and Python install their own SIGTERM
   handler after the ELF constructor runs. Re-chaining at InitializeInjection,
   CUPTI callbacks, and activity buffer requests preserves the runtime's
   handler in prev_sigterm while keeping the agent's self-pipe finalizer ahead
   of process termination. */
static void rechain_sigterm(void) {
	if (!sigterm_installed || atomic_load(&term_signalled) || atomic_load(&shutdown_started)) return;
	if (pthread_mutex_trylock(&sigterm_mu) != 0) return;
	struct sigaction current;
	if (sigaction(SIGTERM, NULL, &current) == 0 &&
	    current.sa_sigaction != cudaprof_sigterm_handler &&
	    current.sa_handler != SIG_IGN) {
		prev_sigterm = current;
		struct sigaction sa;
		memset(&sa, 0, sizeof(sa));
		sa.sa_sigaction = cudaprof_sigterm_handler;
		sa.sa_flags = SA_SIGINFO | SA_RESTART | SA_ONSTACK;
		sigfillset(&sa.sa_mask);
		(void)sigaction(SIGTERM, &sa, NULL);
	}
	pthread_mutex_unlock(&sigterm_mu);
}

/* Crash trace. With CUDAPROF_CRASH_TRACE=N the agent keeps the last API
   callbacks the target made in a ring and, when the target dies of a fault,
   writes the last N of them to standard error before the process goes. A
   capture that ends in a crash otherwise ends before any finalization: the
   records still inside CUPTI are lost, and which call the target was in when
   it died takes a debugger to find out.

   The ring holds what a callback can record without allocating or locking:
   the time, the thread, the callback id and site, the correlation id and
   CUPTI's own name for the function, which is a string CUPTI keeps for the
   life of the process. A slot is claimed with one fetch-add and published by
   storing its sequence number last, so the handler can tell a slot that was
   being written when the fault arrived from a finished one. */
#define CRASH_RING 4096
struct crash_slot {
	_Atomic uint64_t seq; /* claim index + 1 once written, 0 while empty */
	uint64_t ns;
	uint64_t tid;
	const char *name;
	uint32_t cbid;
	uint32_t correlation;
	uint16_t domain;
	uint16_t site;
};
static struct crash_slot crash_ring[CRASH_RING];
static _Atomic uint64_t crash_next;
static unsigned crash_depth; /* 0: crash trace off */
static int crash_installed;
static _Atomic int crash_dumped;
static const int crash_signals[] = {SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGABRT};
#define NCRASH_SIGNALS (sizeof(crash_signals) / sizeof(crash_signals[0]))
static struct sigaction prev_crash[NCRASH_SIGNALS];

static uint64_t crash_tid(void) {
#ifdef __linux__
	return (uint64_t)syscall(SYS_gettid);
#else
	return (uint64_t)(uintptr_t)pthread_self();
#endif
}

static void crash_note(CUpti_CallbackDomain domain, CUpti_CallbackId cbid, const CUpti_CallbackData *data) {
	uint64_t i = atomic_fetch_add_explicit(&crash_next, 1, memory_order_relaxed);
	struct crash_slot *s = &crash_ring[i % CRASH_RING];
	atomic_store_explicit(&s->seq, 0, memory_order_relaxed);
	s->ns = now_ns();
	s->tid = crash_tid();
	s->domain = (uint16_t)domain;
	s->cbid = (uint32_t)cbid;
	s->site = data != NULL ? (uint16_t)data->callbackSite : 0;
	s->correlation = data != NULL ? data->correlationId : 0;
	s->name = data != NULL ? data->functionName : NULL;
	atomic_store_explicit(&s->seq, i + 1, memory_order_release);
}

/* The dump runs in a signal handler, so it formats by hand and writes with
   write(2): printf and its relatives are not async-signal-safe. */
struct crash_line {
	char b[512];
	size_t n;
};

static void crash_str(struct crash_line *l, const char *s) {
	while (s != NULL && *s != '\0' && l->n < sizeof(l->b) - 1) l->b[l->n++] = *s++;
}

static void crash_uint(struct crash_line *l, uint64_t v, unsigned base) {
	char tmp[24];
	int n = 0;
	do {
		tmp[n++] = "0123456789abcdef"[v % base];
		v /= base;
	} while (v != 0);
	while (n > 0 && l->n < sizeof(l->b) - 1) l->b[l->n++] = tmp[--n];
}

static void crash_flush(struct crash_line *l) {
	l->b[l->n++] = '\n';
	for (size_t off = 0; off < l->n;) {
		ssize_t w = write(STDERR_FILENO, l->b + off, l->n - off);
		if (w > 0) off += (size_t)w;
		else if (w < 0 && errno == EINTR) continue;
		else break;
	}
	l->n = 0;
}

static const char *crash_domain_name(uint16_t domain) {
	switch (domain) {
	case CUPTI_CB_DOMAIN_DRIVER_API: return "driver";
	case CUPTI_CB_DOMAIN_RUNTIME_API: return "runtime";
	case CUPTI_CB_DOMAIN_RESOURCE: return "resource";
	}
	return "domain?";
}

static void crash_dump(int sig, const siginfo_t *si) {
	int saved = errno;
	uint64_t end = atomic_load(&crash_next);
	uint64_t n = end < crash_depth ? end : crash_depth;
	uint64_t now = now_ns();
	struct crash_line l = {.n = 0};
	crash_str(&l, "cudaprof: signal ");
	crash_uint(&l, (uint64_t)sig, 10);
	/* si_addr means something only for a fault the kernel raised. */
	if (si != NULL && si->si_code > 0 && (sig == SIGSEGV || sig == SIGBUS)) {
		crash_str(&l, " at 0x");
		crash_uint(&l, (uint64_t)(uintptr_t)si->si_addr, 16);
	}
	crash_str(&l, " on thread ");
	crash_uint(&l, crash_tid(), 10);
	crash_str(&l, "; last ");
	crash_uint(&l, n, 10);
	crash_str(&l, " of ");
	crash_uint(&l, end, 10);
	crash_str(&l, " CUDA API callbacks, oldest first:");
	crash_flush(&l);
	for (uint64_t i = end - n; i < end; i++) {
		const struct crash_slot *s = &crash_ring[i % CRASH_RING];
		crash_str(&l, "cudaprof:   ");
		if (atomic_load_explicit(&s->seq, memory_order_acquire) != i + 1) {
			crash_str(&l, "(overwritten or being written)");
			crash_flush(&l);
			continue;
		}
		crash_uint(&l, now > s->ns ? (now - s->ns) / 1000 : 0, 10);
		crash_str(&l, "us before, tid ");
		crash_uint(&l, s->tid, 10);
		crash_str(&l, " ");
		crash_str(&l, crash_domain_name(s->domain));
		crash_str(&l, " cbid ");
		crash_uint(&l, s->cbid, 10);
		crash_str(&l, s->site == CUPTI_API_ENTER ? " enter" : " exit");
		crash_str(&l, " correlation ");
		crash_uint(&l, s->correlation, 10);
		if (s->name != NULL) {
			crash_str(&l, " ");
			crash_str(&l, s->name);
		}
		crash_flush(&l);
	}
	errno = saved;
}

/* crash_handler dumps the ring once and hands the signal back to whatever
   disposition the target had before the agent loaded -- for most targets the
   default, which ends the process with the signal. A fault raised by the
   instruction that caused it is simply returned into: the instruction runs
   again and faults under the restored disposition. A signal someone sent
   (kill, raise, abort) would not recur, so it is raised again.

   A Go runtime installs its own handlers after this one and forwards to it a
   fault raised outside Go code, which is where a CUDA crash happens; SA_ONSTACK
   is what the runtime requires of a handler it forwards to. */
static void crash_handler(int sig, siginfo_t *si, void *uc) {
	(void)uc;
	if (atomic_exchange(&crash_dumped, 1) == 0) crash_dump(sig, si);
	for (size_t i = 0; i < NCRASH_SIGNALS; i++) {
		if (crash_signals[i] == sig) (void)sigaction(sig, &prev_crash[i], NULL);
	}
	if (sig == SIGABRT || si == NULL || si->si_code <= 0) (void)raise(sig);
}

static void install_crash_trace(void) {
	for (size_t i = 0; i < NCRASH_SIGNALS; i++) {
		struct sigaction sa;
		memset(&sa, 0, sizeof(sa));
		sa.sa_sigaction = crash_handler;
		sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
		sigemptyset(&sa.sa_mask);
		if (sigaction(crash_signals[i], &sa, &prev_crash[i]) != 0) continue;
		/* A target that ignores the signal keeps ignoring it. */
		if (prev_crash[i].sa_handler == SIG_IGN) {
			(void)sigaction(crash_signals[i], &prev_crash[i], NULL);
			continue;
		}
		crash_installed = 1;
	}
}

/* exit_group finalization, for a target whose runtime leaves by issuing the
   exit_group syscall itself -- every Go program -- and so never reaches the
   destructor, atexit or cudaprof_finalize. A seccomp filter hands each
   exit_group to a user-space listener instead of running it. The calling
   thread waits in the kernel while every other thread, this agent's among
   them, keeps running; exit_watcher finalizes and then tells the kernel to
   continue the syscall, so the process exits exactly as it would have, with
   its own status, once the finalized record is on disk.

   The filter is the one piece of this agent that outlives it, which is what
   makes the mode opt-in:

   - Installing a filter without CAP_SYS_ADMIN needs no_new_privs, which this
     sets for the process: from here on an exec cannot gain privileges, so a
     setuid program the target runs runs as the target's user.
   - Filters survive fork and exec, so every descendant's exit_group reaches
     this listener too, and the kernel allows no second listener in the chain.
     A descendant that loads its own agent therefore listens on a unix socket
     named for the session and its pid instead (exit_rendezvous_main), and
     exit_watcher, holding that descendant's exit_group, asks it to finalize
     there before continuing the syscall. A descendant without an agent is
     continued at once. A descendant that outlives this process finds the
     listener gone, and its exit_group fails with ENOSYS; a C child then falls
     back to exit, a Go child crashes.

   A finalize that hangs holds the exit, as it does for SIGTERM. */
#ifdef __linux__
#if defined(__aarch64__)
#define EXIT_GROUP_AUDIT_ARCH AUDIT_ARCH_AARCH64
#elif defined(__x86_64__)
#define EXIT_GROUP_AUDIT_ARCH AUDIT_ARCH_X86_64
#endif
#ifndef SECCOMP_FILTER_FLAG_TSYNC_ESRCH
#define SECCOMP_FILTER_FLAG_TSYNC_ESRCH (1UL << 4)
#endif
#ifndef SECCOMP_USER_NOTIF_FLAG_CONTINUE
#define SECCOMP_USER_NOTIF_FLAG_CONTINUE (1UL << 0)
#endif
#endif

#if defined(__linux__) && defined(EXIT_GROUP_AUDIT_ARCH) && defined(SECCOMP_IOCTL_NOTIF_RECV)
/* owns_thread reports whether a notification's thread id names a thread of
   this process rather than of a child that inherited the filter. */
static int owns_thread(uint32_t tid) {
	char path[64];
	if ((uint64_t)tid == self_pid) return 1;
	if (snprintf(path, sizeof(path), "/proc/self/task/%u", tid) >= (int)sizeof(path)) return 0;
	return access(path, F_OK) == 0;
}

/* rendezvous_address fills addr with the abstract socket name of process
   pid's rendezvous and returns its length, or 0 if there is no session. */
static socklen_t rendezvous_address(struct sockaddr_un *addr, uint64_t pid) {
	const char *session = getenv("CUDAPROF_SESSION");
	if (session == NULL || session[0] == '\0') return 0;
	memset(addr, 0, sizeof(*addr));
	addr->sun_family = AF_UNIX;
	/* sun_path[0] stays 0: an abstract name, which leaves nothing behind. */
	int n = snprintf(addr->sun_path + 1, sizeof(addr->sun_path) - 1, "cudaprof-exit-%s-%" PRIu64, session, pid);
	if (n <= 0 || (size_t)n >= sizeof(addr->sun_path) - 1) return 0;
	return (socklen_t)(offsetof(struct sockaddr_un, sun_path) + 1 + (size_t)n);
}

/* thread_group returns the process that thread tid belongs to, or 0. */
static uint64_t thread_group(uint32_t tid) {
	char path[64], line[128];
	if (snprintf(path, sizeof(path), "/proc/%u/status", tid) >= (int)sizeof(path)) return 0;
	FILE *f = fopen(path, "re");
	if (f == NULL) return 0;
	uint64_t tgid = 0;
	while (fgets(line, sizeof(line), f) != NULL) {
		if (sscanf(line, "Tgid: %" SCNu64, &tgid) == 1) break;
	}
	fclose(f);
	return tgid;
}

/* finalize_descendant asks the process containing thread tid to finalize,
   and waits for it to answer or give up. A process with no rendezvous has no
   agent of its own to finalize. */
static void finalize_descendant(uint32_t tid) {
	struct sockaddr_un addr;
	uint64_t tgid = thread_group(tid);
	socklen_t len = tgid != 0 ? rendezvous_address(&addr, tgid) : 0;
	if (len == 0) return;
	int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
	if (fd < 0) return;
	/* Longer than finalize's own 10 s wait for a concurrent finalize, so a
	   descendant that answers at all is heard. */
	struct timeval tv = {30, 0};
	(void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
	(void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
	char b = 'f';
	if (connect(fd, (struct sockaddr *)&addr, len) == 0 && write(fd, &b, 1) == 1) {
		ssize_t n = read(fd, &b, 1);
		(void)n;
	}
	(void)close(fd);
}

static void *exit_rendezvous_main(void *arg) {
	(void)arg;
	for (;;) {
		int fd = accept4(exit_rendezvous, NULL, NULL, SOCK_CLOEXEC);
		if (fd < 0) {
			if (errno == EINTR || errno == ECONNABORTED) continue;
			return NULL;
		}
		/* Only this user's processes may end the capture. */
		struct ucred cred;
		socklen_t cl = sizeof(cred);
		char b;
		if (getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &cred, &cl) == 0 && cred.uid == getuid() && read(fd, &b, 1) == 1) {
			cudaprof_cupti_finalize("exit_group", 0);
			/* The answer only ends the watcher's wait; a watcher that gave
			   up has nothing to be told. */
			ssize_t n = write(fd, &b, 1);
			(void)n;
		}
		(void)close(fd);
	}
}

/* install_exit_rendezvous starts the rendezvous a descendant uses when an
   ancestor already holds the listener. It returns NULL or the step that
   failed with errno set. */
static const char *install_exit_rendezvous(void) {
	struct sockaddr_un addr;
	socklen_t len = rendezvous_address(&addr, self_pid);
	if (len == 0) { errno = EINVAL; return "rendezvous name"; }
	int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
	if (fd < 0) return "socket(rendezvous)";
	if (bind(fd, (struct sockaddr *)&addr, len) != 0 || listen(fd, 4) != 0) {
		int e = errno;
		(void)close(fd);
		errno = e;
		return "bind(rendezvous)";
	}
	exit_rendezvous = fd;
	pthread_t id;
	int rc = pthread_create(&id, NULL, exit_rendezvous_main, NULL);
	if (rc != 0) {
		(void)close(exit_rendezvous);
		exit_rendezvous = -1;
		errno = rc;
		return "pthread_create(exit rendezvous)";
	}
	(void)pthread_detach(id);
	return NULL;
}

/* exit_watcher serves exit_listener. */
static pthread_t exit_watcher;

static void *exit_watcher_main(void *arg) {
	(void)arg;
	for (;;) {
		struct seccomp_notif req;
		memset(&req, 0, sizeof(req));
		if (ioctl(exit_listener, SECCOMP_IOCTL_NOTIF_RECV, &req) != 0) {
			/* ENOENT: the caller died before its notification was read. */
			if (errno == EINTR || errno == ENOENT) continue;
			return NULL;
		}
		if (owns_thread(req.pid)) cudaprof_cupti_finalize("exit_group", 0);
		else finalize_descendant(req.pid);
		struct seccomp_notif_resp resp;
		memset(&resp, 0, sizeof(resp));
		resp.id = req.id;
		resp.flags = SECCOMP_USER_NOTIF_FLAG_CONTINUE;
		/* ENOENT again means the caller is already gone; nothing to answer. */
		(void)ioctl(exit_listener, SECCOMP_IOCTL_NOTIF_SEND, &resp);
	}
}

/* install_exit_group returns NULL on success, or the step that failed with
   errno set. */
static const char *install_exit_group(void) {
	struct sock_filter code[] = {
		BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, arch)),
		BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, EXIT_GROUP_AUDIT_ARCH, 0, 2),
		BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, nr)),
		BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_exit_group, 1, 0),
		BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
		BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_USER_NOTIF),
	};
	struct sock_fprog prog = {.len = sizeof(code) / sizeof(code[0]), .filter = code};
	if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0) return "prctl(PR_SET_NO_NEW_PRIVS)";
	/* TSYNC because a CUDA_INJECTION64_PATH load runs this constructor inside
	   cuInit, on whichever thread got there, with the rest of the target's
	   threads already running. TSYNC_ESRCH lets the call return the listener
	   rather than the id of a thread it could not synchronize. */
	long fd = syscall(SYS_seccomp, SECCOMP_SET_MODE_FILTER, SECCOMP_FILTER_FLAG_NEW_LISTENER | SECCOMP_FILTER_FLAG_TSYNC | SECCOMP_FILTER_FLAG_TSYNC_ESRCH, &prog);
	/* EBUSY: an ancestor's filter already has the listener, and its watcher
	   will serve this process's exit_group through the rendezvous. */
	if (fd < 0 && errno == EBUSY) return install_exit_rendezvous();
	if (fd < 0) return "seccomp(SECCOMP_FILTER_FLAG_NEW_LISTENER)";
	exit_listener = (int)fd;
	/* The filter is installed and cannot be removed. Without a watcher every
	   exit_group would wait on a listener nobody reads, so closing it is the
	   fallback: the kernel then fails those calls with ENOSYS, and a libc exit
	   falls back to exit. */
	int rc = pthread_create(&exit_watcher, NULL, exit_watcher_main, NULL);
	if (rc != 0) {
		(void)close(exit_listener);
		exit_listener = -1;
		errno = rc;
		return "pthread_create(exit watcher)";
	}
	return NULL;
}
#else
static const char *install_exit_group(void) { errno = ENOSYS; return "unsupported platform"; }
#endif

/* fork(2) copies only the calling thread, so a child inherits the producer's
   initialized state, its descriptors and its signal disposition, but none of
   its threads. Every remaining entry point is harmful there. Finalizing joins a
   pthread_t that names no thread in the child and hangs. A record it wrote would
   interleave with the parent's into one journal and break the decoder's
   per-stream sequence. A CUPTI call would reach a subsystem the child does not
   own. Worst, the inherited SIGTERM handler writes the parent's self-pipe: the
   parent's terminator wakes with its own term_signalled still clear and returns,
   so the parent loses its termination service for the rest of its life. The
   child therefore disowns the agent outright rather than merely declining to
   finalize.

   This is inertness for fork-without-exec, not fork capture: such a child is
   not profiled. A child that execs runs the constructor again and gets a real
   agent of its own. */
static void cudaprof_fork_child_disarm(void);
static void cudaprof_after_fork_child(void) {
	/* Close every entry point first, so a signal or callback arriving during
	   the rest of this function already finds the agent shut. shutdown_started
	   is what buffer_requested and the external wrappers test. */
	atomic_store(&shutdown_started, 1);
	atomic_store(&callbacks_closed, 1);
	atomic_store(&finalize_started, 1);
	atomic_store(&finalize_done, 1);
	external_enabled = 0;
	marker_enabled = 0;
	callback_registered = 0;
	flush_started = 0;
	window_started = 0;
	initialized = 0;
	/* fork(2) copies only the calling thread, so the sampler does not exist
	   here. Clearing this keeps any later finalize from joining a pthread_t
	   that names no thread in the child. */
	host_sample_running = 0;

	/* Give the child back the disposition the target had before the producer
	   installed its handler, so the child terminates on the target's own terms
	   rather than through a terminator that does not exist here. prev_sigterm
	   is SIG_DFL exactly when the producer installed over a default.

	   Restore only if the producer's handler is still the one installed. A
	   target may replace it after load -- CPython does -- and that handler is
	   the application's, not the producer's to undo; overwriting it in the
	   child would change how the child terminates, which is the one thing the
	   producer promises never to do. In that case the child already has no
	   inherited path into the parent's pipe, so there is nothing to restore. */
	if (sigterm_installed) {
#ifdef CUDAPROF_TEST_FORCE_UNCONDITIONAL_SIGTERM_RESTORE
		(void)sigaction(SIGTERM, &prev_sigterm, NULL);
#else
		struct sigaction current;
		if (sigaction(SIGTERM, NULL, &current) == 0 && current.sa_sigaction == cudaprof_sigterm_handler) {
			(void)sigaction(SIGTERM, &prev_sigterm, NULL);
		}
#endif
		sigterm_installed = 0;
	}

	/* Close these, do not merely forget them: they are the parent's. The write
	   end matters most -- while it stays open here, a signal in the child can
	   still reach the parent's terminator. O_CLOEXEC covers a later exec, not a
	   child that lives on without one. */
	if (term_pipe[1] >= 0) { (void)close(term_pipe[1]); term_pipe[1] = -1; }
	if (term_pipe[0] >= 0) { (void)close(term_pipe[0]); term_pipe[0] = -1; }
	if (journal_fd >= 0) { (void)close(journal_fd); journal_fd = -1; }
	/* The parent's watcher still serves this child's exit_group. A child that
	   kept the listener open would hold it open past the parent, and its own
	   exit_group would then wait on it forever. */
	if (exit_listener >= 0) { (void)close(exit_listener); exit_listener = -1; }
	/* The rendezvous names the parent's pid, and its thread stayed there. */
	if (exit_rendezvous >= 0) { (void)close(exit_rendezvous); exit_rendezvous = -1; }
	worker_dir[0] = '\0';
	transport_dir[0] = '\0';
	range_control_armed = 0;
	cudaprof_fork_child_disarm();
}

/* set_activity_collection turns every kind this agent owns on or off in one
   step and reports how many CUPTI refused. The set is taken from the *_enabled
   flags rather than from a fixed list so a kind that was never enabled -- an
   optional one like MARKER, or one whose enable failed -- is never disabled,
   and so this stays correct when a kind is added above.

   Teardown and capture-range gating share it because they want exactly the
   same operation; keeping one copy is what stops a kind from being added to
   the range path and forgotten in the teardown path. */
static int enable_profiler_range_triggers(int *opens_armed, int *closes_armed) {
	static const struct { CUpti_CallbackDomain domain; CUpti_CallbackId cbid; int opens; const char *what; } triggers[] = {
		{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaProfilerStart_v4000, 1, "cuptiEnableCallback(cudaProfilerStart)"},
		{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaProfilerStop_v4000, 0, "cuptiEnableCallback(cudaProfilerStop)"},
		{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuProfilerStart, 1, "cuptiEnableCallback(cuProfilerStart)"},
		{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuProfilerStop, 0, "cuptiEnableCallback(cuProfilerStop)"},
	};
	int opens = 0, closes = 0, failures = 0;
	for (size_t i = 0; i < sizeof(triggers) / sizeof(triggers[0]); i++) {
		if (!ablation_allows_domain(triggers[i].domain)) continue;
		CUptiResult r = set_cupti_callback(1, range_subscriber, triggers[i].domain, triggers[i].cbid);
		if (r == CUPTI_SUCCESS) {
			if (triggers[i].opens) opens++;
			else closes++;
			continue;
		}
		failures++;
		if (opens_armed != NULL || closes_armed != NULL) {
			record_cupti_failure(triggers[i].what, r);
		}
	}
	if (opens_armed != NULL) *opens_armed = opens;
	if (closes_armed != NULL) *closes_armed = closes;
	return failures;
}

static int set_dormant_api_callbacks(int on);
static int pcsampling_set_range(int on);
static int pmsampling_set_range(int on);

static int initialize_activity(void);
static int activity_markers_requested(void);
static int activity_init_attempted;
static int activity_init_failed;

static int set_activity_collection_mode(int on, int teardown) {
	int first_open = on && dormant_active && !activity_init_attempted;
	int failures = on && pending_init_failed;
	if (first_open) {
		activity_init_failed = initialize_activity() != 0;
		if (activity_init_failed) atomic_store(&producer_failed, 1);
	}
	if (on) failures += activity_init_failed;
	static const CUpti_ActivityKind owned[] = {
		CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL,
		CUPTI_ACTIVITY_KIND_KERNEL,
		CUPTI_ACTIVITY_KIND_MEMCPY,
		CUPTI_ACTIVITY_KIND_MEMCPY2,
		CUPTI_ACTIVITY_KIND_MEMSET,
		CUPTI_ACTIVITY_KIND_OVERHEAD,
		CUPTI_ACTIVITY_KIND_GRAPH_TRACE,
		CUPTI_ACTIVITY_KIND_SYNCHRONIZATION,
		CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION,
		CUPTI_ACTIVITY_KIND_MARKER,
		CUPTI_ACTIVITY_KIND_RUNTIME,
		CUPTI_ACTIVITY_KIND_DRIVER,
		CUPTI_ACTIVITY_KIND_UNIFIED_MEMORY_COUNTER,
	};
	const int flags[] = {
		concurrent_enabled, legacy_enabled, memcpy_enabled, memcpy2_enabled, memset_enabled,
		overhead_enabled, graph_trace_enabled, sync_enabled, external_enabled,
		marker_enabled, runtime_enabled, driver_enabled, um_enabled,
	};
	/* Keep NVTX markers enabled while a capture-range is closed ONLY during
	   active CUDA graph capture (in_graph_capture > 0), so startup graph
	   captures retain their module NVTX labels without paying per-marker CUPTI
	   activity overhead during steady-state dormant serving. Finalization
	   teardown still disables every kind including MARKER. */
	int keep_markers = !teardown && (graph_lifecycle_requested || annotate_graphs_requested) &&
		atomic_load_explicit(&in_graph_capture, memory_order_relaxed) > 0;
	if (dormant_active && range_subscribed && !teardown && on) {
		failures += set_dormant_api_callbacks(1);
	}
	for (size_t i = 0; i < sizeof(owned) / sizeof(owned[0]); i++) {
		if (!flags[i] || first_open) continue;
		/* CUPTI_ACTIVITY_KIND_GRAPH_TRACE is session-sticky: disabling it while
		   a capture range is closed and re-enabling it after CUDA graphs are
		   instantiated leaves CUPTI's per-graph state mismatched and faults in
		   cuGraphLaunch (CUDAGraph::replay()). Keep it enabled across range
		   edges and disable it only at finalization teardown; out-of-range
		   records are discarded in buffer_completed. */
		if (!teardown && owned[i] == CUPTI_ACTIVITY_KIND_GRAPH_TRACE) continue;
		if (!on && keep_markers && owned[i] == CUPTI_ACTIVITY_KIND_MARKER) continue;
		CUptiResult r = on ? cuptiActivityEnable(owned[i]) : cuptiActivityDisable(owned[i]);
		if (r != CUPTI_SUCCESS) failures++;
	}
	if (on && !teardown) {
		atomic_store(&range_kinds_enabled, 1);
	}
	atomic_store(&collecting, on ? 1 : 0);
	if (is_range_gated() && !teardown) {
		failures += pcsampling_set_range(on);
		failures += pmsampling_set_range(on);
	}
	if (dormant_active && range_subscribed && !teardown && !on) {
		failures += set_dormant_api_callbacks(0);
	}
	return failures;
}

static int set_activity_collection(int on) {
	return set_activity_collection_mode(on, 0);
}

/* Records a capture-range edge. The consumer needs these to state what the
   journal covers: without them an empty journal from a target that never
   called cudaProfilerStart is indistinguishable from one whose work produced
   no activity, which is the "complete means nothing dropped" trap this
   producer already has elsewhere. */
static void write_range_edge(const char *edge, const char *api, unsigned index, int failures, uint64_t ts, uint64_t flush_ns) {
	char payload[MAX_PAYLOAD];
	int n = snprintf(payload, sizeof(payload),
		"{\"kind\":\"activity\",\"subtype\":\"capture_range\",\"edge\":\"%s\",\"api\":\"%s\",\"index\":%u,\"toggle_failures\":%d,\"flush_nanos\":%llu}",
		edge, api, index, failures, (unsigned long long)flush_ns);
	if (n > 0 && (size_t)n < sizeof(payload)) (void)write_record(KIND_ACTIVITY, ts, payload, (size_t)n);
}

static void write_range_edge_global(const char *edge, const char *api, unsigned index, int failures, uint64_t ts, uint64_t flush_ns, uint64_t trigger_pid, uint64_t trigger_ts) {
	char payload[MAX_PAYLOAD];
	int n = snprintf(payload, sizeof(payload),
		"{\"kind\":\"activity\",\"subtype\":\"capture_range\",\"edge\":\"%s\",\"api\":\"%s\",\"index\":%u,\"toggle_failures\":%d,\"flush_nanos\":%llu,\"trigger_pid\":%llu,\"trigger_timestamp\":%llu,\"global\":true}",
		edge, api, index, failures, (unsigned long long)flush_ns, (unsigned long long)trigger_pid, (unsigned long long)trigger_ts);
	if (n > 0 && (size_t)n < sizeof(payload)) (void)write_record(KIND_ACTIVITY, ts, payload, (size_t)n);
}

/* track_module_callback follows the driver's own words about where a kernel
   came from and reports whether cbid was one of them. Nearly every value it
   needs is already in the callback's parameter block, so the callback is a
   read of memory the driver handed over; the exception is the one call into
   CUDA that resolves a handle the table missed or binds a module a launch
   loaded (launch_exit).

   Three chains reach a launch. The module API binds a CUmodule at load and a
   CUfunction at cuModuleGetFunction. The library API binds a CUlibrary at
   load, a CUkernel at cuLibraryGetKernel and a CUfunction at
   cuKernelGetFunction. The runtime launches by host stub and exposes no
   handle at all, so a stub is bound directly only when the module it needs
   is loaded inside its launch -- the first launch from each lazily loaded
   module. Every other handle the table misses is resolved once at its
   launch's exit; see resolve_function_module. A module loaded eagerly,
   outside any launch, binds no image handle, so its kernels fail that
   resolution as unknown_module and the reader attributes them by symbol. */
static int track_module_callback(CUpti_CallbackDomain domain, CUpti_CallbackId cbid, const CUpti_CallbackData *data) {
	if (domain == CUPTI_CB_DOMAIN_RUNTIME_API) {
		const void *func;
		switch (cbid) {
		case CUPTI_RUNTIME_TRACE_CBID_cudaGraphAddKernelNode_v10000: {
			if (data->callbackSite != CUPTI_API_EXIT || data->functionParams == NULL) return 1;
			if (data->functionReturnValue != NULL && *(int *)data->functionReturnValue != 0) return 1;
			const cudaGraphAddKernelNode_v10000_params *p = (const cudaGraphAddKernelNode_v10000_params *)data->functionParams;
			if (p->pGraphNode != NULL && p->pNodeParams != NULL) note_graph_function(*p->pGraphNode, p->pNodeParams->func);
			return 1;
		}
		case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000:
		case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_ptsz_v7000:
		case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_v9000:
		case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_ptsz_v9000:
			/* The host stub is the first parameter of all four. */
			if (data->functionParams == NULL) return 1;
			func = ((const cudaLaunchKernel_v7000_params *)data->functionParams)->func;
			break;
		case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_v11060:
		case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_ptsz_v11060:
			if (data->functionParams == NULL) return 1;
			func = ((const cudaLaunchKernelExC_v11060_params *)data->functionParams)->func;
			break;
		default:
			return 0;
		}
		if (data->callbackSite == CUPTI_API_ENTER) {
			loading_module_id = 0;
			active_captured_node = 0;
			if (is_range_gated() && !atomic_load_explicit(&collecting, memory_order_relaxed) &&
			    atomic_load_explicit(&in_graph_capture, memory_order_relaxed) == 0) {
				active_launch_module = 0;
				return 1;
			}
			active_launch_module = function_module(func);
			note_launch_module_id(active_launch_module, data->correlationId, 1);
			return 1;
		}
		if (is_range_gated() && !atomic_load_explicit(&collecting, memory_order_relaxed)) {
			if (active_captured_node != 0 || loading_module_id != 0) {
				launch_exit(func, 0, 1);
				if (active_captured_node != 0) {
					uint32_t mod = function_module(func);
					if (mod != 0) bind_graph_module_origin(active_captured_node, 0, mod);
				}
			}
			active_launch_module = 0;
			active_captured_node = 0;
			return 1;
		}
		launch_exit(func, data->correlationId, 1);
		if (active_captured_node != 0) {
			uint32_t mod = function_module(func);
			if (mod != 0) bind_graph_module_origin(active_captured_node, 0, mod);
		}
		active_launch_module = 0;
		active_captured_node = 0;
		return 1;
	}
	if (domain != CUPTI_CB_DOMAIN_DRIVER_API) return 0;
	switch (cbid) {
	case CUPTI_DRIVER_TRACE_CBID_cuGraphAddKernelNode: {
		if (data->callbackSite != CUPTI_API_EXIT || data->functionParams == NULL || data->functionReturnValue == NULL || *(CUresult *)data->functionReturnValue != CUDA_SUCCESS) return 1;
		const cuGraphAddKernelNode_params *p = data->functionParams;
		if (p->phGraphNode != NULL && p->nodeParams != NULL) note_graph_function(*p->phGraphNode, p->nodeParams->func);
		return 1;
	}
	case CUPTI_DRIVER_TRACE_CBID_cuGraphAddKernelNode_v2: {
		if (data->callbackSite != CUPTI_API_EXIT || data->functionParams == NULL || data->functionReturnValue == NULL || *(CUresult *)data->functionReturnValue != CUDA_SUCCESS) return 1;
		const cuGraphAddKernelNode_v2_params *p = data->functionParams;
		if (p->phGraphNode != NULL && p->nodeParams != NULL) note_graph_function(*p->phGraphNode, p->nodeParams->func);
		return 1;
	}
	case CUPTI_DRIVER_TRACE_CBID_cuGraphKernelNodeSetParams:
	case CUPTI_DRIVER_TRACE_CBID_cuGraphKernelNodeSetParams_v2:
		if (data != NULL && data->functionParams != NULL) {
			if (data->callbackSite == CUPTI_API_EXIT && (data->functionReturnValue == NULL || *(CUresult *)data->functionReturnValue == CUDA_SUCCESS)) {
				const cuGraphKernelNodeSetParams_params *p = (const cuGraphKernelNodeSetParams_params *)data->functionParams;
				rebind_graph_node_function(p->hNode, p->nodeParams != NULL ? p->nodeParams->func : NULL);
			}
			return 1;
		}
		pthread_mutex_lock(&handle_mu);
		clear_graph_modules_locked();
		pthread_mutex_unlock(&handle_mu);
		return 1;
	case CUPTI_DRIVER_TRACE_CBID_cuGraphExecKernelNodeSetParams:
	case CUPTI_DRIVER_TRACE_CBID_cuGraphExecKernelNodeSetParams_v2:
		if (data != NULL && data->functionParams != NULL) {
			if (data->callbackSite == CUPTI_API_EXIT && (data->functionReturnValue == NULL || *(CUresult *)data->functionReturnValue == CUDA_SUCCESS)) {
				const cuGraphExecKernelNodeSetParams_params *p = (const cuGraphExecKernelNodeSetParams_params *)data->functionParams;
				rebind_graph_node_function(p->hNode, p->nodeParams != NULL ? p->nodeParams->func : NULL);
			}
			return 1;
		}
		pthread_mutex_lock(&handle_mu);
		clear_graph_modules_locked();
		pthread_mutex_unlock(&handle_mu);
		return 1;
	case CUPTI_DRIVER_TRACE_CBID_cuGraphExecUpdate:
	case CUPTI_DRIVER_TRACE_CBID_cuGraphExecUpdate_v2:
		if (data != NULL && data->functionParams != NULL) {
			if (data->callbackSite == CUPTI_API_EXIT && (data->functionReturnValue == NULL || *(CUresult *)data->functionReturnValue == CUDA_SUCCESS)) {
				sync_graph_exec_modules();
			}
			return 1;
		}
		pthread_mutex_lock(&handle_mu);
		clear_graph_modules_locked();
		pthread_mutex_unlock(&handle_mu);
		return 1;
	case CUPTI_DRIVER_TRACE_CBID_cuGraphNodeSetParams:
	case CUPTI_DRIVER_TRACE_CBID_cuGraphExecNodeSetParams:
	case CUPTI_DRIVER_TRACE_CBID_cuGraphExecChildGraphNodeSetParams:
		pthread_mutex_lock(&handle_mu);
		clear_graph_modules_locked();
		pthread_mutex_unlock(&handle_mu);
		return 1;
	case CUPTI_DRIVER_TRACE_CBID_cuModuleLoad:
	case CUPTI_DRIVER_TRACE_CBID_cuModuleLoadData:
	case CUPTI_DRIVER_TRACE_CBID_cuModuleLoadDataEx:
	case CUPTI_DRIVER_TRACE_CBID_cuModuleLoadFatBinary: {
		if (data->callbackSite == CUPTI_API_ENTER) {
			loading_module_id = 0;
			const void *image = NULL;
			if ((cbid == CUPTI_DRIVER_TRACE_CBID_cuModuleLoadData || cbid == CUPTI_DRIVER_TRACE_CBID_cuModuleLoadDataEx) && data->functionParams != NULL) {
				/* These layouts both start with { CUmodule *, const void * }. */
				memcpy(&image, (const char *)data->functionParams + sizeof(CUmodule *), sizeof(image));
			}
			note_module_load_ptx(image);
			return 1;
		}
		loading_ptx_digest[0] = '\0';
		uint32_t loaded = take_loaded_module();
		if (data->functionParams == NULL) return 1;
		/* Every load takes CUmodule* first, so one layout reads all four. */
		const cuModuleLoad_params *p = (const cuModuleLoad_params *)data->functionParams;
		if (p->module != NULL) bind_module_handle(*p->module, loaded);
		return 1;
	}
	case CUPTI_DRIVER_TRACE_CBID_cuLibraryLoadData:
	case CUPTI_DRIVER_TRACE_CBID_cuLibraryLoadFromFile: {
		/* A library loaded lazily announces no module here; its kernels
		   are bound when a later call loads it. */
		if (data->callbackSite == CUPTI_API_ENTER) {
			loading_module_id = 0;
			const cuLibraryLoadData_params *p = data->functionParams;
			note_module_load_ptx(cbid == CUPTI_DRIVER_TRACE_CBID_cuLibraryLoadData && p != NULL ? p->code : NULL);
			return 1;
		}
		loading_ptx_digest[0] = '\0';
		uint32_t loaded = take_loaded_module();
		if (data->functionParams == NULL) return 1;
		/* Both take CUlibrary* first. */
		const cuLibraryLoadData_params *p = (const cuLibraryLoadData_params *)data->functionParams;
		if (p->library != NULL) bind_module_handle(*p->library, loaded);
		return 1;
	}
	case CUPTI_DRIVER_TRACE_CBID_cuModuleGetFunction: {
		if (data->callbackSite == CUPTI_API_ENTER) { loading_module_id = 0; return 1; }
		uint32_t loaded = take_loaded_module();
		if (data->functionParams == NULL) return 1;
		const cuModuleGetFunction_params *p = (const cuModuleGetFunction_params *)data->functionParams;
		if (p->hfunc != NULL) bind_function_handle(*p->hfunc, p->hmod, loaded);
		return 1;
	}
	case CUPTI_DRIVER_TRACE_CBID_cuLibraryGetKernel: {
		if (data->callbackSite == CUPTI_API_ENTER) { loading_module_id = 0; return 1; }
		uint32_t loaded = take_loaded_module();
		if (data->functionParams == NULL) return 1;
		const cuLibraryGetKernel_params *p = (const cuLibraryGetKernel_params *)data->functionParams;
		if (p->pKernel != NULL) bind_function_handle(*p->pKernel, p->library, loaded);
		return 1;
	}
	case CUPTI_DRIVER_TRACE_CBID_cuKernelGetFunction: {
		if (data->callbackSite == CUPTI_API_ENTER) { loading_module_id = 0; return 1; }
		uint32_t loaded = take_loaded_module();
		if (data->functionParams == NULL) return 1;
		const cuKernelGetFunction_params *p = (const cuKernelGetFunction_params *)data->functionParams;
		/* The kernel's module is known from cuLibraryGetKernel, or from
		   the load this call just caused; either binds both handles. */
		if (loaded == 0) loaded = function_module(p->kernel);
		else bind_function_handle(p->kernel, NULL, loaded);
		if (p->pFunc != NULL) bind_function_handle(*p->pFunc, NULL, loaded);
		return 1;
	}
	case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel:
	case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz:
	case CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel:
	case CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz:
	case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx:
	case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz: {
		if (data->functionParams == NULL) return 1;
		/* CUfunction is the first parameter of the first four and the
		   second of the Ex pair. It may be a CUkernel. */
		const void *f = cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx || cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz
			? (const void *)((const cuLaunchKernelEx_params *)data->functionParams)->f
			: (const void *)((const cuLaunchKernel_params *)data->functionParams)->f;
		if (data->callbackSite == CUPTI_API_ENTER) {
			loading_module_id = 0;
			active_captured_node = 0;
			if (is_range_gated() && !atomic_load_explicit(&collecting, memory_order_relaxed) &&
			    atomic_load_explicit(&in_graph_capture, memory_order_relaxed) == 0) {
				active_launch_module = 0;
				return 1;
			}
			active_launch_module = function_module(f);
			note_launch_module_id(active_launch_module, data->correlationId, 1);
			return 1;
		}
		if (is_range_gated() && !atomic_load_explicit(&collecting, memory_order_relaxed)) {
			if (active_captured_node != 0 || loading_module_id != 0) {
				launch_exit(f, 0, 0);
				if (active_captured_node != 0) {
					uint32_t mod = function_module(f);
					if (mod != 0) bind_graph_module_origin(active_captured_node, 0, mod);
				}
			}
			active_launch_module = 0;
			active_captured_node = 0;
			return 1;
		}
		/* A CUkernel launched before any cuKernelGetFunction loads its
		   module here, inside the launch. */
		launch_exit(f, data->correlationId, 0);
		if (active_captured_node != 0) {
			uint32_t mod = function_module(f);
			if (mod != 0) bind_graph_module_origin(active_captured_node, 0, mod);
		}
		active_launch_module = 0;
		active_captured_node = 0;
		return 1;
	}
	default:
		return 0;
	}
}

/* PC sampling. The activity records above say how long a kernel ran; nothing
   in them says which of its instructions the warps were sitting on. CUPTI's
   continuous PC sampler does, and it is off unless CUDAPROF_PCSAMPLING asks
   for it, because it is not free: measured on a GB10 it costs a roughly
   constant 25 to 27 microseconds of host drain per launch, 3% of a kernel
   that runs for 0.8 ms and triple the cost of one that runs for 14
   microseconds.

   A sample arrives as a cubin CRC, a function name and a function-relative
   byte offset. The CRC is what joins it to a stored module: cuptiGetCubinCrc
   over the image the module-loaded callback hands us computes the same number
   CUPTI stamps on the samples, so the two meet without matching names, which
   two builds of one graph would make ambiguous -- the same reason the kernel
   records above follow handles rather than names.

   Samples fold into a fixed table keyed by module, function and offset. When
   the table reaches its load limit during a run, it flushes its rows to the
   journal and resets so memory stays bounded while no PC is dropped; whatever
   remains is flushed at finalize. The consumer folds duplicate (module,
   function, offset) records across flushes. */

#define PCSAMPLE_NAME_BYTES 256
#define PCSAMPLE_SLOTS 65536
#define PCSAMPLE_MAX_REASONS 64
#define MODULE_CRC_SLOTS 256

static int pcsampling_requested;
static int pcsampling_configured;
static int pcsampling_running;
static uint32_t pcsampling_period = 14;
static uint32_t pcsampling_sleep_ms = 5;
static uint64_t pcsampling_scratch_bytes = 128ull << 20;
static uint64_t pcsampling_hardware_bytes = 512ull << 20;
static uint64_t pcsampling_hardware_used;
static size_t pcsampling_pcs = 65536;
static unsigned pc_table_limit = PCSAMPLE_SLOTS;
static int pcsampling_no_flush;
static unsigned pcsampling_emitted_rows;
static unsigned pcsampling_written_rows;
static CUcontext pcsampling_context;
static CUcontext pcsampling_pending_ctx;
static CUptiResult pcsampling_pending_result;
static const char *pcsampling_pending_op;
static int pcsampling_deferred;
static int pcsampling_nvperf_preloaded;
static pthread_mutex_t pcsampling_init_mu = PTHREAD_MUTEX_INITIALIZER;
static CUpti_PCSamplingData *pcsampling_output;
static CUpti_PCSamplingData *pcsampling_drain;
static uint32_t *pcsampling_reasons;
static char pcsampling_reason_names[PCSAMPLE_MAX_REASONS][CUPTI_STALL_REASON_STRING_SIZE];
static size_t pcsampling_reason_count;
static pthread_t pcsampling_thread;
static int pcsampling_thread_started;
static _Atomic int pcsampling_stop;
static _Atomic uint64_t pcsampling_folded;
static _Atomic uint64_t pcsampling_total;
/* pcsampling_non_user is what CUPTI counted and attributed to no user kernel.
   It is kept apart from pcsampling_total, which stays the user total, so that
   a capture whose every sample was non-user is not written as an idle one. */
static _Atomic uint64_t pcsampling_non_user;
static _Atomic uint64_t pcsampling_hw_dropped;
static _Atomic uint64_t pcsampling_unkeyed;
static _Atomic uint64_t pcsampling_overflows;
static _Atomic uint64_t pcsampling_start_calls;
static _Atomic uint64_t pcsampling_stop_calls;
static _Atomic uint64_t pcsampling_start_nanos;
static _Atomic uint64_t pcsampling_stop_nanos;
static pthread_mutex_t pcsampling_mu = PTHREAD_MUTEX_INITIALIZER;
static struct pc_row {
	char name[PCSAMPLE_NAME_BYTES];
	uint64_t offset;
	uint64_t samples;
	uint64_t reasons[PCSAMPLE_MAX_REASONS];
	uint64_t crc;
} pc_table[PCSAMPLE_SLOTS];
static unsigned pc_table_used;
static struct { uint64_t crc; uint32_t id; } module_crcs[MODULE_CRC_SLOTS];
static unsigned module_crc_count;

/* bind_module_crc records the CRC CUPTI will stamp on this module's samples
   against the number the agent stored the image under, so a sample can name
   the file a reader can disassemble. A module whose CRC will not compute
   still samples; its PCs name module 0, which reads downstream as kernel work
   belonging to no stored image. */
static void bind_module_crc(const void *cubin, size_t size, uint32_t id) {
	if (!pcsampling_requested || cubin == NULL || size == 0) return;
	CUpti_GetCubinCrcParams p;
	memset(&p, 0, sizeof(p));
	p.size = CUpti_GetCubinCrcParamsSize;
	p.cubinSize = size;
	p.cubin = cubin;
	CUptiResult r = cuptiGetCubinCrc(&p);
	if (r != CUPTI_SUCCESS) { record_cupti_failure("cuptiGetCubinCrc", r); return; }
	pthread_mutex_lock(&pcsampling_mu);
	for (unsigned i = 0; i < module_crc_count; i++) {
		if (module_crcs[i].crc == p.cubinCrc) { pthread_mutex_unlock(&pcsampling_mu); return; }
	}
	if (module_crc_count < MODULE_CRC_SLOTS) {
		module_crcs[module_crc_count].crc = p.cubinCrc;
		module_crcs[module_crc_count].id = id;
		module_crc_count++;
	}
	pthread_mutex_unlock(&pcsampling_mu);
}

/* module_for_crc returns the module id bound to crc, or 0 when no load has
   bound it. The caller holds pcsampling_mu. */
static uint32_t module_for_crc(uint64_t crc) {
	for (unsigned i = 0; i < module_crc_count; i++) {
		if (module_crcs[i].crc == crc) return module_crcs[i].id;
	}
	return 0;
}

/* emit_pc_row names the row's module when it writes the row, not when the
   row was folded: the drain thread can fold a sample before the load
   callback that binds its CRC has run, and an id taken at fold time would
   then read 0 for a module the journal does hold. The caller holds
   pcsampling_mu. */
static int emit_pc_row(const struct pc_row *row) {
	char payload[MAX_PAYLOAD];
	int n = snprintf(payload, sizeof(payload), "{\"kind\":\"pcsample\",\"module_id\":%" PRIu32 ",\"pc_offset\":%" PRIu64 ",\"pc_samples\":%" PRIu64 ",\"pc_function\":\"", module_for_crc(row->crc), row->offset, row->samples);
	if (n < 0 || (size_t)n >= sizeof(payload)) { (void)payload_overflow("pcsample"); return -1; }
	if ((n = append_escaped(payload, sizeof(payload), n, row->name, "pc sample function")) < 0) return -1;
	int w = snprintf(payload + n, sizeof(payload) - (size_t)n, "\",\"pc_reasons\":{");
	if (w < 0 || (size_t)(n + w) >= sizeof(payload)) { (void)payload_overflow("pcsample"); return -1; }
	n += w;
	int first_reason = 1, overflow = 0;
	for (size_t k = 0; k < pcsampling_reason_count && k < PCSAMPLE_MAX_REASONS; k++) {
		if (row->reasons[k] == 0) continue;
		if (!first_reason) {
			if ((size_t)n + 2 >= sizeof(payload)) { overflow = 1; break; }
			payload[n++] = ',';
		}
		if ((size_t)n + 2 >= sizeof(payload)) { overflow = 1; break; }
		payload[n++] = '"';
		if ((n = append_escaped(payload, sizeof(payload), n, pcsampling_reason_names[k], "pc sample stall reason")) < 0) { overflow = 1; break; }
		w = snprintf(payload + n, sizeof(payload) - (size_t)n, "\":%" PRIu64, row->reasons[k]);
		if (w < 0 || (size_t)(n + w) >= sizeof(payload)) { overflow = 1; break; }
		n += w;
		first_reason = 0;
	}
	if (overflow || (size_t)n + 3 >= sizeof(payload)) { (void)payload_overflow("pcsample"); return -1; }
	payload[n++] = '}';
	payload[n++] = '}';
	payload[n] = '\0';
	pcsampling_emitted_rows++;
	if (queue_pending(KIND_PCSAMPLE, now_ns(), payload, (size_t)n) == 0) {
		pcsampling_written_rows++;
		return 0;
	}
	return -1;
}

static void flush_pc_table_locked(void) {
	if (pc_table_used == 0) return;
	for (unsigned i = 0; i < PCSAMPLE_SLOTS; i++) {
		struct pc_row *row = &pc_table[i];
		if (row->name[0] == '\0' || row->samples == 0) continue;
		(void)emit_pc_row(row);
	}
	memset(pc_table, 0, sizeof(pc_table));
	pc_table_used = 0;
}

/* pcsampling_fold adds one PC's samples and per-reason counts to the table. A
   name too long for a row is counted as unkeyed rather than truncated: a
   truncated symbol reads as a different symbol, and two kernels sharing a
   prefix would silently merge, which is the rule the kernel records follow too.
   When the table reaches its load limit, it flushes to the journal and resets
   so no PC is dropped from the fold table. Returns 1 when the sample was folded
   and 0 when it could not be keyed or the table was configured not to flush. */
static int pcsampling_fold(uint64_t crc, const char *name, uint64_t offset, uint64_t samples, const uint64_t *reasons) {
	if (samples == 0) return 0;
	if (name == NULL || *name == '\0' || strnlen(name, PCSAMPLE_NAME_BYTES) >= PCSAMPLE_NAME_BYTES) {
		atomic_fetch_add(&pcsampling_unkeyed, samples);
		return 0;
	}
	uint64_t h = 1469598103934665603ull;
	for (const unsigned char *p = (const unsigned char *)name; *p; p++) { h ^= *p; h *= 1099511628211ull; }
	h ^= offset; h *= 1099511628211ull;
	h ^= crc; h *= 1099511628211ull;
	pthread_mutex_lock(&pcsampling_mu);
	unsigned flush_threshold = pc_table_limit;
	if (flush_threshold == PCSAMPLE_SLOTS && !pcsampling_no_flush) {
		flush_threshold = (PCSAMPLE_SLOTS * 3) / 4;
	}
	for (unsigned probe = 0; probe < PCSAMPLE_SLOTS; probe++) {
		struct pc_row *row = &pc_table[(h + probe) % PCSAMPLE_SLOTS];
		if (row->name[0] == '\0') {
			if (pc_table_used >= flush_threshold) {
				if (pcsampling_no_flush || !atomic_load(&journal_ready)) {
					if (pcsampling_no_flush || pc_table_used >= pc_table_limit) {
						pthread_mutex_unlock(&pcsampling_mu);
						atomic_fetch_add(&pcsampling_unkeyed, samples);
						return 0;
					}
				} else {
					flush_pc_table_locked();
					row = &pc_table[h % PCSAMPLE_SLOTS];
				}
			}
			memcpy(row->name, name, strlen(name) + 1);
			row->offset = offset;
			row->crc = crc;
			row->samples = samples;
			for (size_t k = 0; k < pcsampling_reason_count && k < PCSAMPLE_MAX_REASONS; k++) {
				row->reasons[k] = reasons[k];
			}
			pc_table_used++;
			pthread_mutex_unlock(&pcsampling_mu);
			return 1;
		}
		if (row->offset == offset && row->crc == crc && strcmp(row->name, name) == 0) {
			row->samples += samples;
			for (size_t k = 0; k < pcsampling_reason_count && k < PCSAMPLE_MAX_REASONS; k++) {
				row->reasons[k] += reasons[k];
			}
			pthread_mutex_unlock(&pcsampling_mu);
			return 1;
		}
	}
	pthread_mutex_unlock(&pcsampling_mu);
	atomic_fetch_add(&pcsampling_unkeyed, samples);
	return 0;
}

/* pcsampling_collect folds a filled buffer and empties it for reuse. Only the
   selected reasons are summed, and the selection leaves out the _not_issued
   companions, each of which counts a subset of the cycles its base reason
   already counted: including them doubles the total against CUPTI's own. */
static void pcsampling_collect(CUpti_PCSamplingData *d) {
	if (d == NULL) return;
	uint64_t user_total = d->totalSamples >= d->nonUsrKernelsTotalSamples
		? d->totalSamples - d->nonUsrKernelsTotalSamples
		: d->totalSamples;
	atomic_fetch_add(&pcsampling_total, user_total);
	atomic_fetch_add(&pcsampling_non_user, d->totalSamples - user_total);
	atomic_fetch_add(&pcsampling_hw_dropped, d->droppedSamples);
	if (d->hardwareBufferFull) {
		atomic_fetch_add(&pcsampling_overflows, 1);
	}
	if (d->totalNumPcs > d->collectNumPcs) {
		atomic_fetch_add(&pcsampling_overflows, 1);
	}
	size_t n = d->totalNumPcs < d->collectNumPcs ? d->totalNumPcs : d->collectNumPcs;
	for (size_t i = 0; i < n; i++) {
		CUpti_PCSamplingPCData *pc = &d->pPcData[i];
		uint64_t samples = 0;
		uint64_t reasons[PCSAMPLE_MAX_REASONS];
		memset(reasons, 0, sizeof(reasons));
		for (size_t j = 0; j < pc->stallReasonCount; j++) {
			uint32_t s = pc->stallReason[j].samples;
			if (s == 0) continue;
			uint32_t idx = pc->stallReason[j].pcSamplingStallReasonIndex;
			size_t slot = PCSAMPLE_MAX_REASONS;
			if (j < pcsampling_reason_count && j < PCSAMPLE_MAX_REASONS && pcsampling_reasons[j] == idx) {
				slot = j;
			} else {
				for (size_t k = 0; k < pcsampling_reason_count && k < PCSAMPLE_MAX_REASONS; k++) {
					if (pcsampling_reasons[k] == idx) {
						slot = k;
						break;
					}
				}
			}
			if (slot < PCSAMPLE_MAX_REASONS) {
				reasons[slot] += s;
				samples += s;
			}
		}
		if (pcsampling_fold(pc->cubinCrc, pc->functionName, pc->pcOffset, samples, reasons)) {
			atomic_fetch_add(&pcsampling_folded, samples);
		}
	}
	d->totalNumPcs = 0;
	d->totalSamples = 0;
	d->droppedSamples = 0;
	d->remainingNumPcs = 0;
	d->nonUsrKernelsTotalSamples = 0;
	d->hardwareBufferFull = 0;
}

/* pcsampling_drain_once reads one buffer's worth and reports whether CUPTI
   still holds PCs, so a caller can drain to empty. A full hardware buffer is
   counted rather than failed: the samples in it are lost, the ones after it
   are not, and the count is what tells a reader the period was too short for
   the run. */
static int pcsampling_drain_once(void) {
	if (!pcsampling_running || pcsampling_drain == NULL) return 0;
	CUpti_PCSamplingGetDataParams p;
	memset(&p, 0, sizeof(p));
	p.size = CUpti_PCSamplingGetDataParamsSize;
	p.ctx = pcsampling_context;
	p.pcSamplingData = pcsampling_drain;
	CUptiResult r = cuptiPCSamplingGetData(&p);
	if (r == CUPTI_ERROR_OUT_OF_MEMORY) {
		atomic_fetch_add(&pcsampling_overflows, 1);
	} else if (r != CUPTI_SUCCESS) {
		record_cupti_failure("cuptiPCSamplingGetData", r);
		return 0;
	}
	int more = pcsampling_drain->remainingNumPcs > 0;
	pcsampling_collect(pcsampling_drain);
	return more;
}

/* The drain thread. CUPTI parses the hardware buffer on its own workers and
   holds the result until it is read; nothing on the target's threads reads
   it, so this one wakes on a fixed span and empties whatever is there.
   Finalize joins it before it touches CUPTI itself. */
static void *pcsampling_worker_main(void *arg) {
	(void)arg;
	while (!atomic_load(&pcsampling_stop)) {
		struct timespec ts = {pcsampling_sleep_ms / 1000, (long)(pcsampling_sleep_ms % 1000) * 1000000L};
		nanosleep(&ts, NULL);
		for (int i = 0; i < 256 && !atomic_load(&pcsampling_stop); i++) {
			if (!pcsampling_drain_once()) break;
		}
	}
	return NULL;
}

/* pcsampling_alloc_buffer builds one parsed-data buffer: the header, the PC
   array, and one stall-reason array per PC. CUPTI writes into all three. */
static CUpti_PCSamplingData *pcsampling_alloc_buffer(size_t pcs, size_t reasons) {
	if (pcs == 0 || reasons == 0) return NULL;
	CUpti_PCSamplingData *d = calloc(1, sizeof(*d));
	if (d == NULL) return NULL;
	d->size = sizeof(CUpti_PCSamplingData);
	d->collectNumPcs = pcs;
	d->pPcData = calloc(pcs, sizeof(CUpti_PCSamplingPCData));
	if (d->pPcData == NULL) { free(d); return NULL; }
	CUpti_PCSamplingStallReason *block = calloc(pcs * reasons, sizeof(CUpti_PCSamplingStallReason));
	if (block == NULL) { free(d->pPcData); free(d); return NULL; }
	for (size_t i = 0; i < pcs; i++) {
		d->pPcData[i].size = sizeof(CUpti_PCSamplingPCData);
		d->pPcData[i].stallReason = &block[i * reasons];
	}
	return d;
}

/* pcsampling_apply writes the whole configuration for one hardware buffer
   size. It is a function because that size is retried: CUPTI allocates the
   hardware buffer on the device, and a device with a resident model on it
   refuses the default. */
static CUptiResult pcsampling_apply(CUcontext ctx, uint64_t hardware_bytes) {
	CUpti_PCSamplingConfigurationInfo info[9];
	memset(info, 0, sizeof(info));
	info[0].attributeType = CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_SAMPLING_PERIOD;
	info[0].attributeData.samplingPeriodData.samplingPeriod = pcsampling_period;
	info[1].attributeType = CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_STALL_REASON;
	info[1].attributeData.stallReasonData.stallReasonCount = pcsampling_reason_count;
	info[1].attributeData.stallReasonData.pStallReasonIndex = pcsampling_reasons;
	info[2].attributeType = CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_SCRATCH_BUFFER_SIZE;
	info[2].attributeData.scratchBufferSizeData.scratchBufferSize = pcsampling_scratch_bytes;
	info[3].attributeType = CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_HARDWARE_BUFFER_SIZE;
	info[3].attributeData.hardwareBufferSizeData.hardwareBufferSize = hardware_bytes;
	info[4].attributeType = CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_COLLECTION_MODE;
	info[4].attributeData.collectionModeData.collectionMode = CUPTI_PC_SAMPLING_COLLECTION_MODE_CONTINUOUS;
	info[5].attributeType = CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_ENABLE_START_STOP_CONTROL;
	info[5].attributeData.enableStartStopControlData.enableStartStopControl = 1;
	info[6].attributeType = CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_OUTPUT_DATA_FORMAT;
	info[6].attributeData.outputDataFormatData.outputDataFormat = CUPTI_PC_SAMPLING_OUTPUT_DATA_FORMAT_PARSED;
	info[7].attributeType = CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_SAMPLING_DATA_BUFFER;
	info[7].attributeData.samplingDataBufferData.samplingDataBuffer = pcsampling_output;
	info[8].attributeType = CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_WORKER_THREAD_PERIODIC_SLEEP_SPAN;
	info[8].attributeData.workerThreadPeriodicSleepSpanData.workerThreadPeriodicSleepSpan = pcsampling_sleep_ms;
	CUpti_PCSamplingConfigurationInfoParams params;
	memset(&params, 0, sizeof(params));
	params.size = CUpti_PCSamplingConfigurationInfoParamsSize;
	params.ctx = ctx;
	params.numAttributes = sizeof(info) / sizeof(info[0]);
	params.pPCSamplingConfigurationInfo = info;
	return cuptiPCSamplingSetConfigurationAttribute(&params);
}

/* pcsampling_preload_dir loads Perfworks host/target libraries from the
   directory containing path, if present. */
static void pcsampling_preload_dir(const char *path) {
	if (path == NULL || path[0] == '\0') return;
	const char *slash = strrchr(path, '/');
	if (slash == NULL) return;
	size_t dir_len = (size_t)(slash - path);
	char candidate[PATH_MAX];
	static const char *const libs[] = {
		"libnvperf_host.so",
		"libnvperf_target.so",
	};
	for (size_t i = 0; i < sizeof(libs) / sizeof(libs[0]); i++) {
		int n = snprintf(candidate, sizeof(candidate), "%.*s/%s", (int)dir_len, path, libs[i]);
		if (n > 0 && (size_t)n < sizeof(candidate)) (void)dlopen(candidate, RTLD_LAZY | RTLD_GLOBAL);
	}
}

/* CUPTI 13's cuptiProfilerInitialize and cuptiPmSamplingEnable pass
   libcupti.so's directory to NVPW_SetLibraryLoadPaths before calling
   NVPW_InitializeHost, but cuptiPCSamplingEnable's internal constructor does
   not, leaving NVPW_InitializeHost to call bare dlopen("libnvperf_host.so").
   Because ELF DT_RUNPATH on the agent does not apply transitively to dlopen
   inside libcupti.so, preloading libnvperf_host.so from libcupti.so's own
   directory (and its resolved realpath directory when libcupti.so is a
   symlink) places DT_SONAME in the dynamic linker's global map before
   cuptiPCSamplingEnable runs. */
static void pcsampling_preload_nvperf(void) {
	if (pcsampling_nvperf_preloaded) return;
	pcsampling_nvperf_preloaded = 1;
	const char *cupti_path = cupti_library_path();
	pcsampling_preload_dir(cupti_path);
	char resolved[PATH_MAX];
	if (cupti_path != NULL && cupti_path[0] == '/' && realpath(cupti_path, resolved) != NULL) {
		pcsampling_preload_dir(resolved);
	}
}

static void stop_pcsampling_worker(void) {
	if (!pcsampling_thread_started) return;
	atomic_store(&pcsampling_stop, 1);
	if (pthread_join(pcsampling_thread, NULL) != 0) atomic_store(&producer_failed, 1);
	pcsampling_thread_started = 0;
}

static int pcsampling_start_locked(void) {
	if (!pcsampling_configured || pcsampling_running || pcsampling_context == NULL) return 0;
	CUpti_PCSamplingStartParams start;
	memset(&start, 0, sizeof(start));
	start.size = CUpti_PCSamplingStartParamsSize;
	start.ctx = pcsampling_context;
	uint64_t t0 = now_ns();
	CUptiResult r = cuptiPCSamplingStart(&start);
	uint64_t t1 = now_ns();
	if (t1 > t0) atomic_fetch_add(&pcsampling_start_nanos, t1 - t0);
	if (r != CUPTI_SUCCESS) {
		record_cupti_failure("cuptiPCSamplingStart", r);
		return 1;
	}
	atomic_fetch_add(&pcsampling_start_calls, 1);
	pcsampling_running = 1;
	atomic_store(&pcsampling_stop, 0);
	if (!pcsampling_thread_started) {
		if (pthread_create(&pcsampling_thread, NULL, pcsampling_worker_main, NULL) == 0) {
			pcsampling_thread_started = 1;
		}
	}
	return 0;
}

static int pcsampling_stop_locked(void) {
	if (!pcsampling_running || pcsampling_context == NULL) return 0;
	stop_pcsampling_worker();
	if (pcsampling_output != NULL && (pcsampling_output->totalNumPcs > 0 || pcsampling_output->totalSamples > 0 || pcsampling_output->droppedSamples > 0 || pcsampling_output->hardwareBufferFull)) {
		pcsampling_collect(pcsampling_output);
	}
	CUpti_PCSamplingStopParams stop;
	memset(&stop, 0, sizeof(stop));
	stop.size = CUpti_PCSamplingStopParamsSize;
	stop.ctx = pcsampling_context;
	uint64_t t0 = now_ns();
	CUptiResult r = cuptiPCSamplingStop(&stop);
	uint64_t t1 = now_ns();
	if (t1 > t0) atomic_fetch_add(&pcsampling_stop_nanos, t1 - t0);
	int failed = 0;
	if (r != CUPTI_SUCCESS) {
		record_cupti_failure("cuptiPCSamplingStop", r);
		failed = 1;
	} else {
		atomic_fetch_add(&pcsampling_stop_calls, 1);
	}
	if (pcsampling_output != NULL && (pcsampling_output->totalNumPcs > 0 || pcsampling_output->totalSamples > 0 || pcsampling_output->droppedSamples > 0 || pcsampling_output->hardwareBufferFull)) {
		pcsampling_collect(pcsampling_output);
	}
	for (int i = 0; i < 4096; i++) {
		if (!pcsampling_drain_once()) break;
	}
	pcsampling_running = 0;
	return failed;
}

static void pcsampling_disable_context(CUcontext ctx) {
	CUpti_PCSamplingDisableParams disable;
	memset(&disable, 0, sizeof(disable));
	disable.size = CUpti_PCSamplingDisableParamsSize;
	disable.ctx = ctx;
	(void)cuptiPCSamplingDisable(&disable);
}

/* pcsampling_try_begin configures and starts sampling on the first context the
   target creates. A second context is left alone and recorded: CUPTI
   configures per context, and sampling two would need two buffers, two drains
   and a way for a record to say which context a PC came from, none of which
   the record shape carries.

   When defer_on_zero is non-zero (inside CUPTI_CBID_RESOURCE_CONTEXT_CREATED
   or a context-activation exit callback before the first kernel launch), a
   zero-reason answer or premature enable refusal tears down CUPTI's cached
   per-context state via cuptiPCSamplingDisable and defers initialization to
   context activation or the first launch on that context.

   The reason selection drops the _not_issued companions, so the buffer holds
   what pcsampling_collect is allowed to sum. */
static void pcsampling_try_begin(CUcontext ctx, int defer_on_zero) {
	if (!pcsampling_requested || ctx == NULL) return;
	/* Under a capture range the activity kinds are off until the range opens.
	   When sampling began first, on a context the target created before
	   cuProfilerStart, the start edge's CONCURRENT_KERNEL enable was refused:
	   lane 87 measured toggle_failures=1 and no kernel records on an L4 with
	   CUDA 12.9. Outside a range the kinds are enabled at load, before any
	   context exists, and that order collects both. So under a range sampling
	   waits for the first launch after a start edge has enabled the kinds.
	   A later range re-enables the kinds with sampling on; whether CUPTI
	   accepts that is unmeasured, and a refusal is counted in the edge's
	   toggle_failures. */
	if (is_range_gated() && !atomic_load(&range_kinds_enabled)) {
		/* Remember the first context so the first range open can configure
		   and start PC sampling immediately after CONCURRENT_KERNEL is
		   enabled, without violating the L4/CUDA 12.9 ordering constraint. */
		pthread_mutex_lock(&pcsampling_init_mu);
		if (pcsampling_pending_ctx == NULL && pcsampling_context == NULL) {
			pcsampling_pending_ctx = ctx;
		}
		pthread_mutex_unlock(&pcsampling_init_mu);
		return;
	}
	pthread_mutex_lock(&pcsampling_init_mu);
	if (pcsampling_running || pcsampling_context != NULL) {
		if (ctx != pcsampling_context) record_cupti_failure("pc sampling covers the first context only", CUPTI_ERROR_NOT_SUPPORTED);
		pthread_mutex_unlock(&pcsampling_init_mu);
		return;
	}
	if (pcsampling_pending_ctx != NULL && ctx != pcsampling_pending_ctx) {
		record_cupti_failure("pc sampling covers the first context only", CUPTI_ERROR_NOT_SUPPORTED);
		pthread_mutex_unlock(&pcsampling_init_mu);
		return;
	}
	pcsampling_preload_nvperf();
	CUpti_PCSamplingEnableParams enable;
	memset(&enable, 0, sizeof(enable));
	enable.size = CUpti_PCSamplingEnableParamsSize;
	enable.ctx = ctx;
	CUptiResult r = cuptiPCSamplingEnable(&enable);
	if (r != CUPTI_SUCCESS) {
		if (defer_on_zero) {
			pcsampling_pending_ctx = ctx;
			pcsampling_pending_result = r;
			pcsampling_pending_op = "cuptiPCSamplingEnable";
			pcsampling_deferred = 1;
		} else {
			pcsampling_context = ctx;
			pcsampling_deferred = 0;
			record_cupti_failure("cuptiPCSamplingEnable", r);
		}
		pthread_mutex_unlock(&pcsampling_init_mu);
		return;
	}

	size_t count = 0;
	CUpti_PCSamplingGetNumStallReasonsParams num;
	memset(&num, 0, sizeof(num));
	num.size = CUpti_PCSamplingGetNumStallReasonsParamsSize;
	num.ctx = ctx;
	num.numStallReasons = &count;
	r = cuptiPCSamplingGetNumStallReasons(&num);
	if (r != CUPTI_SUCCESS || count == 0) {
		/* CUPTI caches its per-context PC sampling state on the first
		   cuptiPCSamplingEnable call and returns that cached zero-reason
		   state on subsequent calls unless cuptiPCSamplingDisable tears
		   it down first. */
		pcsampling_disable_context(ctx);
		if (defer_on_zero) {
			pcsampling_pending_ctx = ctx;
			pcsampling_pending_result = r;
			pcsampling_pending_op = "cuptiPCSamplingGetNumStallReasons";
			pcsampling_deferred = 1;
		} else {
			pcsampling_context = ctx;
			pcsampling_deferred = 0;
			record_cupti_failure("cuptiPCSamplingGetNumStallReasons", r);
		}
		pthread_mutex_unlock(&pcsampling_init_mu);
		return;
	}

	uint32_t *indexes = calloc(count, sizeof(*indexes));
	char **names = calloc(count, sizeof(*names));
	if (indexes == NULL || names == NULL) {
		free(indexes);
		free(names);
		pcsampling_disable_context(ctx);
		pthread_mutex_unlock(&pcsampling_init_mu);
		return;
	}
	for (size_t i = 0; i < count; i++) {
		names[i] = calloc(CUPTI_STALL_REASON_STRING_SIZE, 1);
		if (names[i] == NULL) {
			for (size_t j = 0; j < i; j++) free(names[j]);
			free(names);
			free(indexes);
			pcsampling_disable_context(ctx);
			pthread_mutex_unlock(&pcsampling_init_mu);
			return;
		}
	}
	CUpti_PCSamplingGetStallReasonsParams reasons;
	memset(&reasons, 0, sizeof(reasons));
	reasons.size = CUpti_PCSamplingGetStallReasonsParamsSize;
	reasons.ctx = ctx;
	reasons.numStallReasons = count;
	reasons.stallReasonIndex = indexes;
	reasons.stallReasons = names;
	r = cuptiPCSamplingGetStallReasons(&reasons);
	if (r != CUPTI_SUCCESS) {
		for (size_t i = 0; i < count; i++) free(names[i]);
		free(names);
		free(indexes);
		pcsampling_disable_context(ctx);
		pcsampling_context = ctx;
		pcsampling_deferred = 0;
		record_cupti_failure("cuptiPCSamplingGetStallReasons", r);
		pthread_mutex_unlock(&pcsampling_init_mu);
		return;
	}
	pcsampling_reasons = calloc(count, sizeof(*pcsampling_reasons));
	if (pcsampling_reasons == NULL) {
		for (size_t i = 0; i < count; i++) free(names[i]);
		free(names);
		free(indexes);
		pcsampling_disable_context(ctx);
		pthread_mutex_unlock(&pcsampling_init_mu);
		return;
	}
	pcsampling_reason_count = 0;
	for (size_t i = 0; i < count && pcsampling_reason_count < PCSAMPLE_MAX_REASONS; i++) {
		const char *companion = "_not_issued";
		size_t n = strlen(names[i]), c = strlen(companion);
		if (n > c && strcmp(names[i] + n - c, companion) == 0) continue;
		snprintf(pcsampling_reason_names[pcsampling_reason_count], sizeof(pcsampling_reason_names[0]), "%s", names[i]);
		pcsampling_reasons[pcsampling_reason_count++] = indexes[i];
	}
	for (size_t i = 0; i < count; i++) free(names[i]);
	free(names);
	free(indexes);
	if (pcsampling_reason_count == 0) {
		free(pcsampling_reasons);
		pcsampling_reasons = NULL;
		pcsampling_disable_context(ctx);
		if (defer_on_zero) {
			pcsampling_pending_ctx = ctx;
			pcsampling_pending_result = CUPTI_SUCCESS;
			pcsampling_pending_op = "cuptiPCSamplingGetNumStallReasons";
			pcsampling_deferred = 1;
		} else {
			pcsampling_context = ctx;
			pcsampling_deferred = 0;
			record_cupti_failure("cuptiPCSamplingGetNumStallReasons", CUPTI_SUCCESS);
		}
		pthread_mutex_unlock(&pcsampling_init_mu);
		return;
	}

	pcsampling_context = ctx;
	pcsampling_deferred = 0;
	pcsampling_output = pcsampling_alloc_buffer(pcsampling_pcs, pcsampling_reason_count);
	pcsampling_drain = pcsampling_alloc_buffer(pcsampling_pcs, pcsampling_reason_count);
	if (pcsampling_output == NULL || pcsampling_drain == NULL) {
		pcsampling_disable_context(ctx);
		pthread_mutex_unlock(&pcsampling_init_mu);
		return;
	}

	uint64_t bytes = pcsampling_hardware_bytes;
	for (;;) {
		r = pcsampling_apply(ctx, bytes);
		if (r != CUPTI_ERROR_OUT_OF_MEMORY || bytes <= (1ull << 20)) break;
		record_cupti_failure("cuptiPCSamplingSetConfigurationAttribute(hardware buffer)", r);
		bytes /= 2;
	}
	if (r != CUPTI_SUCCESS) {
		pcsampling_disable_context(ctx);
		record_cupti_failure("cuptiPCSamplingSetConfigurationAttribute", r);
		pthread_mutex_unlock(&pcsampling_init_mu);
		return;
	}
	pcsampling_hardware_used = bytes;
	pcsampling_configured = 1;

	if (!is_range_gated() || atomic_load(&collecting)) {
		if (pcsampling_start_locked() != 0) {
			pcsampling_disable_context(ctx);
			pcsampling_configured = 0;
			pthread_mutex_unlock(&pcsampling_init_mu);
			return;
		}
	}
	pthread_mutex_unlock(&pcsampling_init_mu);
}

static int pcsampling_set_range(int on) {
	if (!pcsampling_requested) return 0;
	if (!on) {
		pthread_mutex_lock(&pcsampling_init_mu);
		int failed = pcsampling_stop_locked();
		pthread_mutex_unlock(&pcsampling_init_mu);
		return failed;
	}
	pthread_mutex_lock(&pcsampling_init_mu);
	if (pcsampling_configured) {
		int failed = pcsampling_start_locked();
		pthread_mutex_unlock(&pcsampling_init_mu);
		return failed;
	}
	CUcontext pending = pcsampling_context == NULL ? pcsampling_pending_ctx : NULL;
	pthread_mutex_unlock(&pcsampling_init_mu);
	if (pending != NULL) {
		pcsampling_try_begin(pending, 1);
	}
	return 0;
}

static void pcsampling_begin(CUcontext ctx) {
	pcsampling_try_begin(ctx, 1);
}

static void pcsampling_callback(CUpti_CallbackDomain domain, CUpti_CallbackId cbid, const CUpti_CallbackData *data) {
	if (!pcsampling_requested || pcsampling_running || pcsampling_context != NULL || data == NULL) return;
	int defer_on_zero = 0;
	if (domain == CUPTI_CB_DOMAIN_DRIVER_API && data->callbackSite == CUPTI_API_EXIT) {
		switch (cbid) {
		case CUPTI_DRIVER_TRACE_CBID_cuCtxCreate:
		case CUPTI_DRIVER_TRACE_CBID_cuCtxCreate_v2:
		case CUPTI_DRIVER_TRACE_CBID_cuCtxCreate_v3:
		case CUPTI_DRIVER_TRACE_CBID_cuCtxSetCurrent:
		case CUPTI_DRIVER_TRACE_CBID_cuCtxPushCurrent:
		case CUPTI_DRIVER_TRACE_CBID_cuCtxPushCurrent_v2:
		case CUPTI_DRIVER_TRACE_CBID_cuDevicePrimaryCtxRetain:
			defer_on_zero = 1;
			break;
		default:
			return;
		}
	} else if (domain == CUPTI_CB_DOMAIN_DRIVER_API && data->callbackSite == CUPTI_API_ENTER) {
		switch (cbid) {
		case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel:
		case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz:
		case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx:
		case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz:
		case CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel:
		case CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz:
		case CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch:
		case CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz:
			defer_on_zero = 0;
			break;
		default:
			return;
		}
	} else if (domain == CUPTI_CB_DOMAIN_RUNTIME_API && data->callbackSite == CUPTI_API_ENTER) {
		switch (cbid) {
		case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000:
		case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_ptsz_v7000:
		case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_v9000:
		case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_ptsz_v9000:
		case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_v11060:
		case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_ptsz_v11060:
		case CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_v10000:
		case CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_ptsz_v10000:
			defer_on_zero = 0;
			break;
		default:
			return;
		}
	} else {
		return;
	}
	CUcontext ctx = data->context != NULL ? data->context : pcsampling_pending_ctx;
	if (ctx == NULL) return;
	atomic_fetch_add(&callback_active, 1);
	if (!atomic_load(&shutdown_started)) pcsampling_try_begin(ctx, defer_on_zero);
	atomic_fetch_sub(&callback_active, 1);
}

/* flush_pcsampling ends collection and writes the table. Stop closes the
   range, the drain loop takes what CUPTI has parsed, and Disable copies what
   is left into the configured buffer -- which is why that buffer is collected
   after the disable and not before. */
static void flush_pcsampling(void) {
	pthread_mutex_lock(&pcsampling_init_mu);
	if (!pcsampling_configured) {
		if (pcsampling_deferred && pcsampling_context == NULL) {
			pcsampling_deferred = 0;
			record_cupti_failure(pcsampling_pending_op != NULL ? pcsampling_pending_op : "cuptiPCSamplingGetNumStallReasons", pcsampling_pending_result);
		}
		pthread_mutex_unlock(&pcsampling_init_mu);
		return;
	}
	if (pcsampling_running) {
		(void)pcsampling_stop_locked();
	}
	CUpti_PCSamplingDisableParams disable;
	memset(&disable, 0, sizeof(disable));
	disable.size = CUpti_PCSamplingDisableParamsSize;
	disable.ctx = pcsampling_context;
	CUptiResult r = cuptiPCSamplingDisable(&disable);
	if (r != CUPTI_SUCCESS) record_cupti_failure("cuptiPCSamplingDisable", r);
	pcsampling_configured = 0;
	pcsampling_running = 0;
	if (pcsampling_output != NULL && pcsampling_output->remainingNumPcs > 0) {
		atomic_fetch_add(&pcsampling_overflows, 1);
	}
	pcsampling_collect(pcsampling_output);
	pthread_mutex_unlock(&pcsampling_init_mu);

	pthread_mutex_lock(&pcsampling_mu);
	flush_pc_table_locked();
	unsigned emitted = pcsampling_emitted_rows;
	unsigned written = pcsampling_written_rows;
	pthread_mutex_unlock(&pcsampling_mu);

	uint64_t folded = atomic_load(&pcsampling_folded);
	uint64_t total = atomic_load(&pcsampling_total);
	uint64_t non_user = atomic_load(&pcsampling_non_user);
	uint64_t hw_dropped = atomic_load(&pcsampling_hw_dropped);
	uint64_t unkeyed = atomic_load(&pcsampling_unkeyed);
	uint64_t overflows = atomic_load(&pcsampling_overflows);
	uint64_t start_calls = atomic_load(&pcsampling_start_calls);
	uint64_t stop_calls = atomic_load(&pcsampling_stop_calls);
	uint64_t start_nanos = atomic_load(&pcsampling_start_nanos);
	uint64_t stop_nanos = atomic_load(&pcsampling_stop_nanos);
	uint64_t dropped = total > folded ? total - folded : 0;
	char payload[MAX_PAYLOAD];
	int n = snprintf(payload, sizeof(payload),
		"{\"kind\":\"pcsampling\",\"pc_period\":%" PRIu32 ",\"pc_hardware_bytes\":%" PRIu64 ",\"pc_distinct\":%u,\"pc_written\":%u,\"pc_folded\":%" PRIu64 ",\"pc_total\":%" PRIu64 ",\"pc_non_user\":%" PRIu64 ",\"pc_dropped\":%" PRIu64 ",\"pc_hw_dropped\":%" PRIu64 ",\"pc_unkeyed\":%" PRIu64 ",\"pc_overflows\":%" PRIu64 ",\"pc_start_calls\":%" PRIu64 ",\"pc_stop_calls\":%" PRIu64 ",\"pc_start_nanos\":%" PRIu64 ",\"pc_stop_nanos\":%" PRIu64 "}",
		pcsampling_period, pcsampling_hardware_used, emitted, written,
		folded, total, non_user, dropped, hw_dropped, unkeyed, overflows,
		start_calls, stop_calls, start_nanos, stop_nanos);
	if (n > 0 && (size_t)n < sizeof(payload)) (void)queue_pending(KIND_PCSAMPLE, now_ns(), payload, (size_t)n);
}

/* Periodic hardware PM sampling (opt-in via CUDAPROF_PM_SAMPLING=1).
   Default is OFF: zero allocations, zero threads, zero CUPTI PM calls unless
   explicitly requested. Symbols are resolved dynamically via dlsym so the
   agent loads cleanly against CUPTI 12.8+ and test stubs alike. */
#define PMSAMPLE_MAX_METRICS 16
#define PMSAMPLE_METRIC_NAME_MAX 160
#define PMSAMPLE_HW_BUF_BYTES (32u << 20)
#define PMSAMPLE_HW_BUF_FAST_BYTES (64u << 20)
#define PMSAMPLE_MAX_SAMPLES 4096u
#define PMSAMPLE_MAX_SAMPLES_FAST 8192u
#define PMSAMPLE_MIN_SAMPLES 256u
#define PMSAMPLE_DEFAULT_BUFFER_MB 128u
#define PMSAMPLE_MAX_BUFFER_MB 2048u
#define PMSAMPLE_DEFAULT_INTERVAL_US 1000ull
#define PMSAMPLE_DEFAULT_METRICS \
	"sm__cycles_active.avg.pct_of_peak_sustained_elapsed," \
	"sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed," \
	"nvlrx__bytes.sum.per_second," \
	"nvltx__bytes.sum.per_second"

typedef struct {
	size_t structSize;
	void *pPriv;
} pm_profiler_init_params;

typedef struct {
	size_t structSize;
	void *pPriv;
	size_t deviceIndex;
	const char *pChipName;
} pm_device_chip_name_params;

typedef struct {
	size_t structSize;
	void *pPriv;
	size_t deviceIndex;
	size_t counterAvailabilityImageSize;
	uint8_t *pCounterAvailabilityImage;
} pm_counter_avail_params;

typedef struct {
	size_t structSize;
	void *pPriv;
	int32_t profilerType;
	const char *pChipName;
	const uint8_t *pCounterAvailabilityImage;
	void *pHostObject;
	const char *pSinglePassMetricSetName;
} pm_host_init_params;

typedef struct {
	size_t structSize;
	void *pPriv;
	void *pHostObject;
} pm_host_deinit_params;

typedef struct {
	size_t structSize;
	void *pPriv;
	void *pHostObject;
	const char **ppMetricNames;
	size_t numMetrics;
} pm_host_add_metrics_params;

typedef struct {
	size_t structSize;
	void *pPriv;
	void *pHostObject;
	size_t configImageSize;
} pm_host_config_size_params;

typedef struct {
	size_t structSize;
	void *pPriv;
	void *pHostObject;
	size_t configImageSize;
	uint8_t *pConfigImage;
} pm_host_config_image_params;

typedef struct {
	size_t structSize;
	void *pPriv;
	size_t configImageSize;
	uint8_t *pConfigImage;
	size_t numOfPasses;
} pm_host_num_passes_params;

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
} pm_host_eval_params;

typedef struct {
	size_t structSize;
	void *pPriv;
	size_t deviceIndex;
	void *pPmSamplingObject;
} pm_enable_params;

typedef struct {
	size_t structSize;
	void *pPriv;
	void *pPmSamplingObject;
} pm_disable_params;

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
} pm_set_config_params;

typedef struct {
	size_t structSize;
	void *pPriv;
	void *pPmSamplingObject;
	const char **pMetricNames;
	size_t numMetrics;
	uint32_t maxSamples;
	size_t counterDataSize;
} pm_counter_data_size_params;

typedef struct {
	size_t structSize;
	void *pPriv;
	void *pPmSamplingObject;
	size_t counterDataSize;
	uint8_t *pCounterData;
} pm_counter_data_init_params;

typedef struct {
	size_t structSize;
	void *pPriv;
	void *pPmSamplingObject;
} pm_start_params;

typedef struct {
	size_t structSize;
	void *pPriv;
	void *pPmSamplingObject;
} pm_stop_params;

typedef struct {
	size_t structSize;
	void *pPriv;
	void *pPmSamplingObject;
	uint8_t *pCounterDataImage;
	size_t counterDataImageSize;
	int32_t decodeStopReason;
	uint8_t overflow;
} pm_decode_data_params;

typedef struct {
	size_t structSize;
	void *pPriv;
	const uint8_t *pCounterDataImage;
	size_t counterDataImageSize;
	size_t numTotalSamples;
	size_t numPopulatedSamples;
	size_t numCompletedSamples;
} pm_counter_data_info_params;

typedef struct {
	size_t structSize;
	void *pPriv;
	void *pPmSamplingObject;
	const uint8_t *pCounterDataImage;
	size_t counterDataImageSize;
	size_t sampleIndex;
	uint64_t startTimestamp;
	uint64_t endTimestamp;
} pm_sample_info_params;

typedef CUptiResult (*pfn_pm_profiler_init)(pm_profiler_init_params *);
typedef CUptiResult (*pfn_pm_device_chip_name)(pm_device_chip_name_params *);
typedef CUptiResult (*pfn_pm_counter_avail)(pm_counter_avail_params *);
typedef CUptiResult (*pfn_pm_host_init)(pm_host_init_params *);
typedef CUptiResult (*pfn_pm_host_deinit)(pm_host_deinit_params *);
typedef CUptiResult (*pfn_pm_host_add_metrics)(pm_host_add_metrics_params *);
typedef CUptiResult (*pfn_pm_host_config_size)(pm_host_config_size_params *);
typedef CUptiResult (*pfn_pm_host_config_image)(pm_host_config_image_params *);
typedef CUptiResult (*pfn_pm_host_num_passes)(pm_host_num_passes_params *);
typedef CUptiResult (*pfn_pm_host_eval)(pm_host_eval_params *);
typedef CUptiResult (*pfn_pm_enable)(pm_enable_params *);
typedef CUptiResult (*pfn_pm_disable)(pm_disable_params *);
typedef CUptiResult (*pfn_pm_set_config)(pm_set_config_params *);
typedef CUptiResult (*pfn_pm_counter_data_size)(pm_counter_data_size_params *);
typedef CUptiResult (*pfn_pm_counter_data_init)(pm_counter_data_init_params *);
typedef CUptiResult (*pfn_pm_start)(pm_start_params *);
typedef CUptiResult (*pfn_pm_stop)(pm_stop_params *);
typedef CUptiResult (*pfn_pm_decode_data)(pm_decode_data_params *);
typedef CUptiResult (*pfn_pm_counter_data_info)(pm_counter_data_info_params *);
typedef CUptiResult (*pfn_pm_sample_info)(pm_sample_info_params *);
typedef CUptiResult (*pfn_pm_get_timestamp)(uint64_t *);

static struct {
	pfn_pm_profiler_init profiler_init;
	pfn_pm_device_chip_name device_chip_name;
	pfn_pm_counter_avail counter_avail;
	pfn_pm_host_init host_init;
	pfn_pm_host_deinit host_deinit;
	pfn_pm_host_add_metrics host_add_metrics;
	pfn_pm_host_config_size host_config_size;
	pfn_pm_host_config_image host_config_image;
	pfn_pm_host_num_passes host_num_passes;
	pfn_pm_host_eval host_eval;
	pfn_pm_enable enable;
	pfn_pm_disable disable;
	pfn_pm_set_config set_config;
	pfn_pm_counter_data_size counter_data_size;
	pfn_pm_counter_data_init counter_data_init;
	pfn_pm_start start;
	pfn_pm_stop stop;
	pfn_pm_decode_data decode_data;
	pfn_pm_counter_data_info counter_data_info;
	pfn_pm_sample_info sample_info;
	pfn_pm_get_timestamp get_timestamp;
} pm_api;

static int pmsampling_requested;
static _Atomic int pmsampling_attempted;
static int pmsampling_host_prepared;
static int pmsampling_configured;
static int pmsampling_running;
static int pmsampling_was_active;
static const char *pmsampling_deferred_op;
static CUptiResult pmsampling_deferred_result;
static _Atomic int pmsampling_thread_started;
static int pmsampling_atexit_registered;
static uint32_t pmsampling_cupti_version;
static uint64_t pmsampling_interval_us = PMSAMPLE_DEFAULT_INTERVAL_US;
static uint64_t pmsampling_buffer_mb = PMSAMPLE_DEFAULT_BUFFER_MB;
static char pmsampling_metric_names[PMSAMPLE_MAX_METRICS][PMSAMPLE_METRIC_NAME_MAX];
static const char *pmsampling_metric_ptrs[PMSAMPLE_MAX_METRICS];
static size_t pmsampling_metric_count;
static char pmsampling_active_names[PMSAMPLE_MAX_METRICS][PMSAMPLE_METRIC_NAME_MAX];
static const char *pmsampling_active_ptrs[PMSAMPLE_MAX_METRICS];
static size_t pmsampling_active_count;
static void *pmsampling_host_obj;
static void *pmsampling_obj;
static uint8_t *pmsampling_avail_img;
static uint8_t *pmsampling_config_img;
static size_t pmsampling_config_size;
static uint8_t *pmsampling_counter_data;
static size_t pmsampling_counter_data_size;
static uint32_t pmsampling_device_index;
static int64_t pmsampling_clock_offset_ns;
static int pmsampling_clock_calibrated;
static _Atomic unsigned pmsampling_clock_calibrations;
static uint64_t pmsampling_start_ns;
static uint64_t pmsampling_collection_nanos;
static char pmsampling_error[256];
static pthread_mutex_t pmsampling_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_t pmsampling_thread;
static _Atomic int pmsampling_stop;
static _Atomic uint64_t pmsampling_samples_collected;
static _Atomic uint64_t pmsampling_samples_written;
static _Atomic uint64_t pmsampling_dropped_samples;
static _Atomic uint64_t pmsampling_overflows;
static _Atomic uint64_t pmsampling_decode_errors;
static _Atomic uint64_t pmsampling_decode_calls;
static _Atomic uint64_t pmsampling_decode_nanos;
static _Atomic uint64_t pmsampling_start_calls;
static _Atomic uint64_t pmsampling_stop_calls;
static _Atomic uint64_t pmsampling_start_nanos;
static _Atomic uint64_t pmsampling_stop_nanos;

static void pmsampling_set_error(const char *op, CUptiResult r) {
	if (pmsampling_error[0] != '\0') return;
	char raw[256];
	if (r != CUPTI_SUCCESS) {
		snprintf(raw, sizeof(raw), "%s failed (%d)", op, (int)r);
	} else {
		snprintf(raw, sizeof(raw), "%s", op);
	}
	size_t j = 0;
	for (const unsigned char *p = (const unsigned char *)raw; *p && j + 1 < sizeof(pmsampling_error); p++) {
		unsigned char c = *p;
		if (c == '"' || c == '\\') continue;
		if (c < 0x20 || c > 0x7e) c = ' ';
		pmsampling_error[j++] = (char)c;
	}
	pmsampling_error[j] = '\0';
}

static void pmsampling_parse_metrics(const char *spec) {
	pmsampling_metric_count = 0;
	if (spec == NULL || *spec == '\0') spec = PMSAMPLE_DEFAULT_METRICS;
	const char *p = spec;
	while (*p != '\0' && pmsampling_metric_count < PMSAMPLE_MAX_METRICS) {
		while (*p == ',' || *p == ' ' || *p == '\t') p++;
		if (*p == '\0') break;
		const char *start = p;
		while (*p != '\0' && *p != ',' && *p != ' ' && *p != '\t') p++;
		size_t len = (size_t)(p - start);
		if (len == 0 || len >= PMSAMPLE_METRIC_NAME_MAX) continue;
		int valid = 1;
		for (size_t i = 0; i < len; i++) {
			unsigned char c = (unsigned char)start[i];
			if (c == '"' || c == '\\' || c < 0x21 || c > 0x7e) { valid = 0; break; }
		}
		if (!valid) continue;
		memcpy(pmsampling_metric_names[pmsampling_metric_count], start, len);
		pmsampling_metric_names[pmsampling_metric_count][len] = '\0';
		pmsampling_metric_ptrs[pmsampling_metric_count] = pmsampling_metric_names[pmsampling_metric_count];
		pmsampling_metric_count++;
	}
	if (pmsampling_metric_count == 0) {
		pmsampling_parse_metrics(PMSAMPLE_DEFAULT_METRICS);
	}
}

static int pmsampling_resolve_symbols(void) {
	*(void **)(&pm_api.profiler_init) = dlsym(RTLD_DEFAULT, "cuptiProfilerInitialize");
	*(void **)(&pm_api.device_chip_name) = dlsym(RTLD_DEFAULT, "cuptiDeviceGetChipName");
	*(void **)(&pm_api.counter_avail) = dlsym(RTLD_DEFAULT, "cuptiPmSamplingGetCounterAvailability");
	*(void **)(&pm_api.host_init) = dlsym(RTLD_DEFAULT, "cuptiProfilerHostInitialize");
	*(void **)(&pm_api.host_deinit) = dlsym(RTLD_DEFAULT, "cuptiProfilerHostDeinitialize");
	*(void **)(&pm_api.host_add_metrics) = dlsym(RTLD_DEFAULT, "cuptiProfilerHostConfigAddMetrics");
	*(void **)(&pm_api.host_config_size) = dlsym(RTLD_DEFAULT, "cuptiProfilerHostGetConfigImageSize");
	*(void **)(&pm_api.host_config_image) = dlsym(RTLD_DEFAULT, "cuptiProfilerHostGetConfigImage");
	*(void **)(&pm_api.host_num_passes) = dlsym(RTLD_DEFAULT, "cuptiProfilerHostGetNumOfPasses");
	*(void **)(&pm_api.host_eval) = dlsym(RTLD_DEFAULT, "cuptiProfilerHostEvaluateToGpuValues");
	*(void **)(&pm_api.enable) = dlsym(RTLD_DEFAULT, "cuptiPmSamplingEnable");
	*(void **)(&pm_api.disable) = dlsym(RTLD_DEFAULT, "cuptiPmSamplingDisable");
	*(void **)(&pm_api.set_config) = dlsym(RTLD_DEFAULT, "cuptiPmSamplingSetConfig");
	*(void **)(&pm_api.counter_data_size) = dlsym(RTLD_DEFAULT, "cuptiPmSamplingGetCounterDataSize");
	*(void **)(&pm_api.counter_data_init) = dlsym(RTLD_DEFAULT, "cuptiPmSamplingCounterDataImageInitialize");
	*(void **)(&pm_api.start) = dlsym(RTLD_DEFAULT, "cuptiPmSamplingStart");
	*(void **)(&pm_api.stop) = dlsym(RTLD_DEFAULT, "cuptiPmSamplingStop");
	*(void **)(&pm_api.decode_data) = dlsym(RTLD_DEFAULT, "cuptiPmSamplingDecodeData");
	*(void **)(&pm_api.counter_data_info) = dlsym(RTLD_DEFAULT, "cuptiPmSamplingGetCounterDataInfo");
	*(void **)(&pm_api.sample_info) = dlsym(RTLD_DEFAULT, "cuptiPmSamplingCounterDataGetSampleInfo");
	*(void **)(&pm_api.get_timestamp) = dlsym(RTLD_DEFAULT, "cuptiGetTimestamp");
	return pm_api.profiler_init && pm_api.device_chip_name && pm_api.host_init &&
	       pm_api.host_deinit && pm_api.host_add_metrics && pm_api.host_config_size &&
	       pm_api.host_config_image && pm_api.host_num_passes && pm_api.host_eval &&
	       pm_api.enable && pm_api.disable && pm_api.set_config &&
	       pm_api.counter_data_size && pm_api.counter_data_init && pm_api.start &&
	       pm_api.stop && pm_api.decode_data && pm_api.counter_data_info &&
	       pm_api.sample_info;
}

typedef CUptiResult (*pfn_cupti_get_device_id)(CUcontext, uint32_t *);
typedef CUresult (*pfn_cu_ctx_get_device)(int *);
typedef int (*pfn_cuda_get_device)(int *);

static uint32_t pmsampling_resolve_device(CUcontext ctx) {
	pfn_cupti_get_device_id fn_cupti_dev = NULL;
	*(void **)(&fn_cupti_dev) = dlsym(RTLD_DEFAULT, "cuptiGetDeviceId");
	if (ctx != NULL && fn_cupti_dev != NULL) {
		uint32_t dev = 0;
		if (fn_cupti_dev(ctx, &dev) == CUPTI_SUCCESS) {
			return dev;
		}
	}
	pfn_cu_ctx_get_device fn_ctx_dev = NULL;
	*(void **)(&fn_ctx_dev) = dlsym(RTLD_DEFAULT, "cuCtxGetDevice");
	if (fn_ctx_dev != NULL) {
		int dev = -1;
		if (fn_ctx_dev(&dev) == CUDA_SUCCESS && dev >= 0) {
			return (uint32_t)dev;
		}
	}
	pfn_cuda_get_device fn_rt_dev = NULL;
	*(void **)(&fn_rt_dev) = dlsym(RTLD_DEFAULT, "cudaGetDevice");
	if (fn_rt_dev != NULL) {
		int dev = -1;
		if (fn_rt_dev(&dev) == 0 && dev >= 0) {
			return (uint32_t)dev;
		}
	}
	int32_t seen = atomic_load(&pmsampling_seen_device);
	if (seen >= 0) {
		return (uint32_t)seen;
	}
	return 0;
}

static void pmsampling_reinit_counter_data_locked(void) {
	if (pmsampling_obj == NULL || pmsampling_counter_data == NULL || pm_api.counter_data_init == NULL) {
		return;
	}
	pm_counter_data_init_params reinit;
	memset(&reinit, 0, sizeof(reinit));
	reinit.structSize = offsetof(pm_counter_data_init_params, pCounterData) + sizeof(reinit.pCounterData);
	reinit.pPmSamplingObject = pmsampling_obj;
	reinit.counterDataSize = pmsampling_counter_data_size;
	reinit.pCounterData = pmsampling_counter_data;
	(void)pm_api.counter_data_init(&reinit);
}

static uint64_t pmsampling_align_ts(uint64_t raw_ts) {
	if (raw_ts == 0 || pmsampling_clock_offset_ns == 0) return raw_ts;
	if (pmsampling_clock_offset_ns < 0) {
		uint64_t mag = (uint64_t)(-(pmsampling_clock_offset_ns + 1)) + 1u;
		return raw_ts > mag ? raw_ts - mag : 0;
	}
	uint64_t offset = (uint64_t)pmsampling_clock_offset_ns;
	return raw_ts <= UINT64_MAX - offset ? raw_ts + offset : 0;
}

static void pmsampling_drain_locked(int reinit_after) {
	if (!pmsampling_running || pmsampling_obj == NULL || pmsampling_host_obj == NULL || pmsampling_counter_data == NULL) {
		return;
	}
	uint64_t t0 = now_ns();
	for (int iter = 0; iter < 64; iter++) {
		pm_decode_data_params dec;
		memset(&dec, 0, sizeof(dec));
		dec.structSize = offsetof(pm_decode_data_params, overflow) + sizeof(dec.overflow);
		dec.pPmSamplingObject = pmsampling_obj;
		dec.pCounterDataImage = pmsampling_counter_data;
		dec.counterDataImageSize = pmsampling_counter_data_size;
		CUptiResult r = pm_api.decode_data(&dec);
		atomic_fetch_add(&pmsampling_decode_calls, 1);
		if (r != CUPTI_SUCCESS) {
			pmsampling_set_error("cuptiPmSamplingDecodeData", r);
			atomic_fetch_add(&pmsampling_decode_errors, 1);
			atomic_fetch_add(&pmsampling_overflows, 1);
			if (reinit_after) {
				pmsampling_reinit_counter_data_locked();
			}
			break;
		}
		if (dec.overflow != 0) {
			atomic_fetch_add(&pmsampling_overflows, 1);
		}
		pm_counter_data_info_params info;
		memset(&info, 0, sizeof(info));
		info.structSize = offsetof(pm_counter_data_info_params, numCompletedSamples) + sizeof(info.numCompletedSamples);
		info.pCounterDataImage = pmsampling_counter_data;
		info.counterDataImageSize = pmsampling_counter_data_size;
		r = pm_api.counter_data_info(&info);
		if (r != CUPTI_SUCCESS) {
			atomic_fetch_add(&pmsampling_decode_errors, 1);
			if (reinit_after) {
				pmsampling_reinit_counter_data_locked();
			}
			break;
		}
		if (info.numCompletedSamples == 0) {
			if (dec.overflow != 0 && reinit_after) {
				pmsampling_reinit_counter_data_locked();
			}
			break;
		}
		double values[PMSAMPLE_MAX_METRICS];
		for (size_t idx = 0; idx < info.numCompletedSamples; idx++) {
			pm_sample_info_params si;
			memset(&si, 0, sizeof(si));
			si.structSize = offsetof(pm_sample_info_params, endTimestamp) + sizeof(si.endTimestamp);
			si.pPmSamplingObject = pmsampling_obj;
			si.pCounterDataImage = pmsampling_counter_data;
			si.counterDataImageSize = pmsampling_counter_data_size;
			si.sampleIndex = idx;
			if (pm_api.sample_info(&si) != CUPTI_SUCCESS) {
				atomic_fetch_add(&pmsampling_dropped_samples, 1);
				continue;
			}
			for (size_t m = 0; m < pmsampling_active_count; m++) values[m] = 0.0;
			pm_host_eval_params ev;
			memset(&ev, 0, sizeof(ev));
			ev.structSize = offsetof(pm_host_eval_params, pMetricValues) + sizeof(ev.pMetricValues);
			ev.pHostObject = pmsampling_host_obj;
			ev.pCounterDataImage = pmsampling_counter_data;
			ev.counterDataImageSize = pmsampling_counter_data_size;
			ev.rangeIndex = idx;
			ev.ppMetricNames = pmsampling_active_ptrs;
			ev.numMetrics = pmsampling_active_count;
			ev.pMetricValues = values;
			if (pm_api.host_eval(&ev) != CUPTI_SUCCESS) {
				atomic_fetch_add(&pmsampling_dropped_samples, 1);
				continue;
			}
			atomic_fetch_add(&pmsampling_samples_collected, 1);
			uint64_t start_ts = pmsampling_align_ts(si.startTimestamp);
			uint64_t end_ts = pmsampling_align_ts(si.endTimestamp);
			if (end_ts < start_ts) end_ts = start_ts;
			char payload[MAX_PAYLOAD];
			int pos = snprintf(payload, sizeof(payload),
				"{\"kind\":\"pmsample\",\"device\":%u,\"start\":%" PRIu64 ",\"end\":%" PRIu64 ",\"collection_window_required\":true,\"metrics\":{",
				pmsampling_device_index, start_ts, end_ts);
			if (pos <= 0 || (size_t)pos >= sizeof(payload)) {
				atomic_fetch_add(&pmsampling_dropped_samples, 1);
				continue;
			}
			int first = 1;
			for (size_t m = 0; m < pmsampling_active_count; m++) {
				double v = values[m];
				if (v != v || (v - v != 0.0)) continue;
				int w = snprintf(payload + pos, sizeof(payload) - (size_t)pos,
					"%s\"%s\":%.6g", first ? "" : ",", pmsampling_active_names[m], v);
				if (w <= 0 || (size_t)(pos + w) >= sizeof(payload) - 4) break;
				pos += w;
				first = 0;
			}
			int tail = snprintf(payload + pos, sizeof(payload) - (size_t)pos, "}}");
			if (tail > 0 && (size_t)(pos + tail) < sizeof(payload)) {
				uint64_t rec_ts = start_ts != 0 ? start_ts : now_ns();
				if (queue_pending(KIND_PMSAMPLE, rec_ts, payload, (size_t)(pos + tail)) == 0) {
					atomic_fetch_add(&pmsampling_samples_written, 1);
				} else {
					atomic_fetch_add(&pmsampling_dropped_samples, 1);
				}
			} else {
				atomic_fetch_add(&pmsampling_dropped_samples, 1);
			}
		}
		if (reinit_after || dec.decodeStopReason == 1) {
			pmsampling_reinit_counter_data_locked();
		}
		/* DecodeStopReason: 1 = COUNTER_DATA_FULL, 2 = END_OF_RECORDS */
		if (dec.decodeStopReason != 1) break;
	}
	uint64_t t1 = now_ns();
	if (t1 > t0) atomic_fetch_add(&pmsampling_decode_nanos, t1 - t0);
}

static void *pmsampling_worker_main(void *arg) {
	(void)arg;
	long sleep_ns = 20000000L; /* 20 ms periodic drain for >= 100 us intervals */
	if (pmsampling_interval_us < 25ull) {
		sleep_ns = 2000000L; /* 2 ms drain cadence for < 25 us intervals */
	} else if (pmsampling_interval_us < 100ull) {
		sleep_ns = 5000000L; /* 5 ms drain cadence for 25..99 us intervals */
	}
	while (!atomic_load(&pmsampling_stop) && !atomic_load(&shutdown_started)) {
		struct timespec ts = {0, sleep_ns};
		nanosleep(&ts, NULL);
		if (atomic_load(&pmsampling_stop) || atomic_load(&shutdown_started)) break;
		pthread_mutex_lock(&pmsampling_mu);
		pmsampling_drain_locked(1);
		pthread_mutex_unlock(&pmsampling_mu);
	}
	return NULL;
}

static void pmsampling_host_deinit_locked(void) {
	if (pmsampling_host_obj != NULL && pm_api.host_deinit != NULL) {
		pm_host_deinit_params deinit;
		memset(&deinit, 0, sizeof(deinit));
		deinit.structSize = offsetof(pm_host_deinit_params, pHostObject) + sizeof(deinit.pHostObject);
		deinit.pHostObject = pmsampling_host_obj;
		(void)pm_api.host_deinit(&deinit);
		pmsampling_host_obj = NULL;
	}
}

static CUptiResult pmsampling_host_init_locked(const char *chip_name) {
	pmsampling_host_deinit_locked();
	pm_host_init_params hinit;
	memset(&hinit, 0, sizeof(hinit));
	hinit.structSize = pmsampling_cupti_version >= 130200
		? (offsetof(pm_host_init_params, pSinglePassMetricSetName) + sizeof(hinit.pSinglePassMetricSetName))
		: (offsetof(pm_host_init_params, pHostObject) + sizeof(hinit.pHostObject));
	hinit.profilerType = 1; /* CUPTI_PROFILER_TYPE_PM_SAMPLING */
	hinit.pChipName = chip_name;
	hinit.pCounterAvailabilityImage = pmsampling_avail_img;
	CUptiResult r = pm_api.host_init(&hinit);
	if (r != CUPTI_SUCCESS || hinit.pHostObject == NULL) {
		return r != CUPTI_SUCCESS ? r : CUPTI_ERROR_UNKNOWN;
	}
	pmsampling_host_obj = hinit.pHostObject;
	return CUPTI_SUCCESS;
}

static void pmsampling_cleanup_locked(void) {
	pmsampling_configured = 0;
	pmsampling_host_prepared = 0;
	if (pmsampling_obj != NULL && pm_api.disable != NULL) {
		pm_disable_params dis;
		memset(&dis, 0, sizeof(dis));
		dis.structSize = offsetof(pm_disable_params, pPmSamplingObject) + sizeof(dis.pPmSamplingObject);
		dis.pPmSamplingObject = pmsampling_obj;
		(void)pm_api.disable(&dis);
		pmsampling_obj = NULL;
	}
	pmsampling_host_deinit_locked();
	free(pmsampling_avail_img);
	pmsampling_avail_img = NULL;
	free(pmsampling_counter_data);
	pmsampling_counter_data = NULL;
	pmsampling_counter_data_size = 0;
	free(pmsampling_config_img);
	pmsampling_config_img = NULL;
	pmsampling_config_size = 0;
}

static void pmsampling_fail_or_defer_locked(const char *op, CUptiResult r, int defer_on_error) {
	if (defer_on_error) {
		pmsampling_deferred_op = op;
		pmsampling_deferred_result = r;
		pmsampling_cleanup_locked();
		atomic_store_explicit(&pmsampling_attempted, 0, memory_order_release);
	} else {
		pmsampling_set_error(op, r);
		pmsampling_cleanup_locked();
	}
}

static int pmsampling_start_locked(int defer_on_error) {
	if (!pmsampling_configured || pmsampling_running || pmsampling_obj == NULL || pm_api.start == NULL) return 0;
	pm_start_params st;
	memset(&st, 0, sizeof(st));
	st.structSize = offsetof(pm_start_params, pPmSamplingObject) + sizeof(st.pPmSamplingObject);
	st.pPmSamplingObject = pmsampling_obj;
	uint64_t t0 = now_ns();
	CUptiResult r = pm_api.start(&st);
	uint64_t t1 = now_ns();
	if (t1 > t0) atomic_fetch_add(&pmsampling_start_nanos, t1 - t0);
	if (r != CUPTI_SUCCESS) {
		if (defer_on_error) {
			pmsampling_deferred_op = "cuptiPmSamplingStart";
			pmsampling_deferred_result = r;
		} else {
			pmsampling_set_error("cuptiPmSamplingStart", r);
		}
		return 1;
	}
	atomic_fetch_add(&pmsampling_start_calls, 1);
	pmsampling_start_ns = t0;
	pmsampling_running = 1;
	pmsampling_was_active = 1;
	atomic_store(&pmsampling_stop, 0);
	if (!atomic_load(&pmsampling_thread_started)) {
		if (pthread_create(&pmsampling_thread, NULL, pmsampling_worker_main, NULL) == 0) {
			atomic_store(&pmsampling_thread_started, 1);
		}
	}
	return 0;
}

static const char *const pmsampling_l2_fallbacks[] = {
	"lts__t_sectors.avg.pct_of_peak_sustained_elapsed",
	"lts__t_sector_hit_rate.pct",
};

static int pmsampling_is_l2_throughput_metric(const char *name) {
	return name != NULL && strncmp(name, "lts__throughput", 15) == 0;
}

static int pmsampling_has_active_metric(const char *name) {
	for (size_t i = 0; i < pmsampling_active_count; i++) {
		if (strcmp(pmsampling_active_names[i], name) == 0) return 1;
	}
	return 0;
}

/* Re-initializes the profiler host object and builds a config image for the
   supplied metric list, returning CUPTI_SUCCESS and setting *out_passes when
   the config image builds cleanly. A failed call leaves pmsampling_config_img
   NULL. */
static CUptiResult pmsampling_build_config_locked(const char *chip_name,
	const char **names, size_t count, size_t *out_passes, const char **out_op) {
	*out_passes = 0;
	free(pmsampling_config_img);
	pmsampling_config_img = NULL;
	pmsampling_config_size = 0;

	CUptiResult r = pmsampling_host_init_locked(chip_name);
	if (r != CUPTI_SUCCESS) {
		*out_op = "cuptiProfilerHostInitialize";
		return r;
	}
	pm_host_add_metrics_params add;
	memset(&add, 0, sizeof(add));
	add.structSize = offsetof(pm_host_add_metrics_params, numMetrics) + sizeof(add.numMetrics);
	add.pHostObject = pmsampling_host_obj;
	add.ppMetricNames = names;
	add.numMetrics = count;
	r = pm_api.host_add_metrics(&add);
	if (r != CUPTI_SUCCESS) {
		*out_op = "cuptiProfilerHostConfigAddMetrics";
		return r;
	}
	pm_host_config_size_params csz;
	memset(&csz, 0, sizeof(csz));
	csz.structSize = offsetof(pm_host_config_size_params, configImageSize) + sizeof(csz.configImageSize);
	csz.pHostObject = pmsampling_host_obj;
	r = pm_api.host_config_size(&csz);
	if (r != CUPTI_SUCCESS || csz.configImageSize == 0 || csz.configImageSize > (16u << 20)) {
		*out_op = "cuptiProfilerHostGetConfigImageSize";
		return r != CUPTI_SUCCESS ? r : CUPTI_ERROR_UNKNOWN;
	}
	pmsampling_config_img = calloc(1, csz.configImageSize);
	if (pmsampling_config_img == NULL) {
		*out_op = "alloc config image";
		return CUPTI_ERROR_UNKNOWN;
	}
	pmsampling_config_size = csz.configImageSize;
	pm_host_config_image_params cimg;
	memset(&cimg, 0, sizeof(cimg));
	cimg.structSize = offsetof(pm_host_config_image_params, pConfigImage) + sizeof(cimg.pConfigImage);
	cimg.pHostObject = pmsampling_host_obj;
	cimg.configImageSize = pmsampling_config_size;
	cimg.pConfigImage = pmsampling_config_img;
	r = pm_api.host_config_image(&cimg);
	if (r != CUPTI_SUCCESS) {
		free(pmsampling_config_img);
		pmsampling_config_img = NULL;
		pmsampling_config_size = 0;
		*out_op = "cuptiProfilerHostGetConfigImage";
		return r;
	}
	pm_host_num_passes_params passes;
	memset(&passes, 0, sizeof(passes));
	passes.structSize = offsetof(pm_host_num_passes_params, numOfPasses) + sizeof(passes.numOfPasses);
	passes.configImageSize = pmsampling_config_size;
	passes.pConfigImage = pmsampling_config_img;
	r = pm_api.host_num_passes(&passes);
	if (r != CUPTI_SUCCESS) {
		free(pmsampling_config_img);
		pmsampling_config_img = NULL;
		pmsampling_config_size = 0;
		*out_op = "cuptiProfilerHostGetNumOfPasses";
		return r;
	}
	*out_passes = passes.numOfPasses;
	return CUPTI_SUCCESS;
}

static void pmsampling_atexit(void);

/* Calibrates the monotonic-vs-CUPTI timestamp offset once per process, off the
   first burst hot path. Safe to call at init or CONTEXT_CREATED without any
   hardware PM object or context synchronization. */
static void pmsampling_calibrate_clock_locked(void) {
	if (pmsampling_clock_calibrated) return;
	pmsampling_clock_offset_ns = 0;
	if (clock_state != AGENT_CLOCK_UNIFIED) return;
	if (pm_api.get_timestamp == NULL) {
		*(void **)(&pm_api.get_timestamp) = dlsym(RTLD_DEFAULT, "cuptiGetTimestamp");
	}
	if (pm_api.get_timestamp == NULL) return;
	uint64_t cupti_ts = 0;
	uint64_t mono_before = now_ns();
	if (pm_api.get_timestamp(&cupti_ts) == CUPTI_SUCCESS && cupti_ts != 0) {
		uint64_t mono_after = now_ns();
		if (mono_before != 0 && mono_after >= mono_before &&
		    mono_after <= INT64_MAX && cupti_ts <= INT64_MAX) {
			uint64_t mono_mid = mono_before + (mono_after - mono_before) / 2;
			pmsampling_clock_offset_ns = (int64_t)mono_mid - (int64_t)cupti_ts;
			pmsampling_clock_calibrated = 1;
			atomic_fetch_add_explicit(&pmsampling_clock_calibrations, 1, memory_order_relaxed);
		}
	}
}

/* Runs host-only PM sampling preparation (library preload, symbol resolution,
   chip/availability lookup, single-pass metric config image build, and clock
   calibration) before any capture burst so the first burst hot path only
   enables and starts the hardware sampler. Returns 0 on success. */
static int pmsampling_prepare_host_locked(CUcontext ctx, int defer_on_error) {
	if (pmsampling_host_prepared) return 0;
	pmsampling_device_index = pmsampling_resolve_device(ctx);
	pcsampling_preload_nvperf();
	if (!pmsampling_resolve_symbols()) {
		if (!defer_on_error) {
			pmsampling_set_error("CUPTI PM sampling symbols unavailable in libcupti.so", CUPTI_SUCCESS);
		}
		return -1;
	}
	pm_profiler_init_params pinit;
	memset(&pinit, 0, sizeof(pinit));
	pinit.structSize = offsetof(pm_profiler_init_params, pPriv) + sizeof(pinit.pPriv);
	CUptiResult r = pm_api.profiler_init(&pinit);
	if (r != CUPTI_SUCCESS) {
		if (!defer_on_error) pmsampling_set_error("cuptiProfilerInitialize", r);
		return -1;
	}
	pm_device_chip_name_params chip;
	memset(&chip, 0, sizeof(chip));
	chip.structSize = offsetof(pm_device_chip_name_params, pChipName) + sizeof(chip.pChipName);
	chip.deviceIndex = pmsampling_device_index;
	r = pm_api.device_chip_name(&chip);
	if (r != CUPTI_SUCCESS || chip.pChipName == NULL || chip.pChipName[0] == '\0') {
		if (!defer_on_error) pmsampling_set_error("cuptiDeviceGetChipName", r);
		return -1;
	}
	uint8_t *avail_img = NULL;
	if (pm_api.counter_avail != NULL) {
		pm_counter_avail_params av;
		memset(&av, 0, sizeof(av));
		av.structSize = offsetof(pm_counter_avail_params, pCounterAvailabilityImage) + sizeof(av.pCounterAvailabilityImage);
		av.deviceIndex = pmsampling_device_index;
		if (pm_api.counter_avail(&av) == CUPTI_SUCCESS && av.counterAvailabilityImageSize > 0 && av.counterAvailabilityImageSize <= (16u << 20)) {
			avail_img = calloc(1, av.counterAvailabilityImageSize);
			if (avail_img != NULL) {
				av.pCounterAvailabilityImage = avail_img;
				if (pm_api.counter_avail(&av) != CUPTI_SUCCESS) {
					free(avail_img);
					avail_img = NULL;
				}
			}
		}
	}
	/* Keep avail_img alive for the full lifetime of pmsampling_host_obj:
	   cuptiProfilerHostInitialize retains the pCounterAvailabilityImage
	   pointer rather than copying it, so freeing it early causes a
	   use-after-free SIGSEGV inside libnvperf_host.so during
	   cuptiProfilerHostConfigAddMetrics. Freed in pmsampling_cleanup_locked
	   after cuptiProfilerHostDeinitialize. */
	pmsampling_avail_img = avail_img;
	r = pmsampling_host_init_locked(chip.pChipName);
	if (r != CUPTI_SUCCESS) {
		free(pmsampling_avail_img);
		pmsampling_avail_img = NULL;
		if (!defer_on_error) pmsampling_set_error("cuptiProfilerHostInitialize", r);
		return -1;
	}

	/* Try adding all requested metrics as a single-pass config first. If any
	   metric is unsupported (e.g. NVLink on a single-GPU host) or pushes the
	   config beyond one pass (e.g. lts__throughput on sm_103), build the
	   largest single-pass subset greedily, trying fallback L2 metrics before
	   dropping only the conflicting metric(s). */
	pmsampling_active_count = 0;
	size_t num_passes = 0;
	const char *fail_op = "cuptiProfilerHostConfigAddMetrics";
	r = pmsampling_build_config_locked(chip.pChipName, pmsampling_metric_ptrs, pmsampling_metric_count, &num_passes, &fail_op);
	if (r == CUPTI_SUCCESS && num_passes == 1) {
		for (size_t i = 0; i < pmsampling_metric_count; i++) {
			memcpy(pmsampling_active_names[i], pmsampling_metric_names[i], sizeof(pmsampling_active_names[0]));
			pmsampling_active_names[i][sizeof(pmsampling_active_names[0]) - 1] = '\0';
			pmsampling_active_ptrs[i] = pmsampling_active_names[i];
		}
		pmsampling_active_count = pmsampling_metric_count;
	} else {
		int saw_multipass = (r == CUPTI_SUCCESS && num_passes != 1);
		for (size_t i = 0; i < pmsampling_metric_count; i++) {
			if (pmsampling_active_count >= PMSAMPLE_MAX_METRICS) break;
			if (pmsampling_has_active_metric(pmsampling_metric_names[i])) continue;
			const char *trial[PMSAMPLE_MAX_METRICS];
			for (size_t j = 0; j < pmsampling_active_count; j++) {
				trial[j] = pmsampling_active_ptrs[j];
			}
			trial[pmsampling_active_count] = pmsampling_metric_names[i];
			size_t trial_passes = 0;
			const char *trial_op = fail_op;
			CUptiResult tr = pmsampling_build_config_locked(chip.pChipName, trial, pmsampling_active_count + 1, &trial_passes, &trial_op);
			if (tr == CUPTI_SUCCESS && trial_passes == 1) {
				snprintf(pmsampling_active_names[pmsampling_active_count], sizeof(pmsampling_active_names[0]), "%s", pmsampling_metric_names[i]);
				pmsampling_active_ptrs[pmsampling_active_count] = pmsampling_active_names[pmsampling_active_count];
				pmsampling_active_count++;
				continue;
			}
			if (tr == CUPTI_SUCCESS && trial_passes != 1) {
				saw_multipass = 1;
			}
			if (pmsampling_is_l2_throughput_metric(pmsampling_metric_names[i])) {
				size_t nfb = sizeof(pmsampling_l2_fallbacks) / sizeof(pmsampling_l2_fallbacks[0]);
				for (size_t f = 0; f < nfb; f++) {
					const char *fb = pmsampling_l2_fallbacks[f];
					if (pmsampling_has_active_metric(fb)) break;
					trial[pmsampling_active_count] = fb;
					trial_passes = 0;
					tr = pmsampling_build_config_locked(chip.pChipName, trial, pmsampling_active_count + 1, &trial_passes, &trial_op);
					if (tr == CUPTI_SUCCESS && trial_passes == 1) {
						snprintf(pmsampling_active_names[pmsampling_active_count], sizeof(pmsampling_active_names[0]), "%s", fb);
						pmsampling_active_ptrs[pmsampling_active_count] = pmsampling_active_names[pmsampling_active_count];
						pmsampling_active_count++;
						break;
					}
					if (tr == CUPTI_SUCCESS && trial_passes != 1) {
						saw_multipass = 1;
					}
				}
			}
		}
		if (pmsampling_active_count == 0) {
			if (!defer_on_error) {
				if (saw_multipass) {
					pmsampling_set_error("PM sampling metrics require single pass", CUPTI_SUCCESS);
				} else {
					pmsampling_set_error(fail_op, r);
				}
			}
			pmsampling_cleanup_locked();
			return -1;
		}
		/* Rebuild the final config image for the exact accepted subset. */
		num_passes = 0;
		r = pmsampling_build_config_locked(chip.pChipName, pmsampling_active_ptrs, pmsampling_active_count, &num_passes, &fail_op);
		if (r != CUPTI_SUCCESS || num_passes != 1) {
			if (!defer_on_error) {
				if (r == CUPTI_SUCCESS) {
					pmsampling_set_error("PM sampling metrics require single pass", CUPTI_SUCCESS);
				} else {
					pmsampling_set_error(fail_op, r);
				}
			}
			pmsampling_cleanup_locked();
			return -1;
		}
	}

	pmsampling_calibrate_clock_locked();
	pmsampling_host_prepared = 1;
	return 0;
}

static void pmsampling_quiesce_context(void) {
	typedef int (*pfn_cu_ctx_get_current)(void **);
	typedef int (*pfn_cu_ctx_sync)(void);
	pfn_cu_ctx_get_current fn_ctx_get = NULL;
	pfn_cu_ctx_sync fn_ctx_sync = NULL;
	*(void **)(&fn_ctx_get) = dlsym(RTLD_DEFAULT, "cuCtxGetCurrent");
	*(void **)(&fn_ctx_sync) = dlsym(RTLD_DEFAULT, "cuCtxSynchronize");
	void *cur_ctx = NULL;
	if (fn_ctx_get != NULL && fn_ctx_get(&cur_ctx) == 0 && cur_ctx != NULL && fn_ctx_sync != NULL) {
		(void)fn_ctx_sync();
	}
}

#ifdef CUDAPROF_TEST_HARNESS
unsigned cudaprof_test_pmsampling_clock_calibrations(void);
unsigned cudaprof_test_pmsampling_clock_calibrations(void) {
	return atomic_load_explicit(&pmsampling_clock_calibrations, memory_order_relaxed);
}
int cudaprof_test_pmsampling_clock_calibrated(void);
int cudaprof_test_pmsampling_clock_calibrated(void) {
	pthread_mutex_lock(&pmsampling_mu);
	int v = pmsampling_clock_calibrated;
	pthread_mutex_unlock(&pmsampling_mu);
	return v;
}
int cudaprof_test_pmsampling_host_prepared(void);
int cudaprof_test_pmsampling_host_prepared(void) {
	pthread_mutex_lock(&pmsampling_mu);
	int v = pmsampling_host_prepared;
	pthread_mutex_unlock(&pmsampling_mu);
	return v;
}
#endif

static void pmsampling_try_begin(CUcontext ctx, int defer_on_error, CUstream stream, int ptsz) {
	if (!pmsampling_requested) return;
	/* Configuration can synchronize the context, which invalidates CUDA graph capture. */
	if (atomic_load_explicit(&in_graph_capture, memory_order_relaxed) > 0) return;
	if (is_range_gated() && (!atomic_load(&range_kinds_enabled) || !atomic_load(&collecting))) {
		/* Under a capture range, pre-build the host metric config and calibrate
		   the PM clock during CONTEXT_CREATED so neither runs on the first burst
		   hot path, while deferring cuptiPmSamplingEnable/SetConfig until a
		   launch runs inside an open range (calling SetConfig inside
		   CONTEXT_CREATED or cudaProfilerStart returns CUPTI_ERROR_UNKNOWN (999)
		   on GB10). */
		if (defer_on_error && !atomic_load_explicit(&pmsampling_attempted, memory_order_acquire)) {
			pthread_mutex_lock(&pmsampling_mu);
			if (!pmsampling_host_prepared && !atomic_load_explicit(&pmsampling_attempted, memory_order_relaxed)) {
				(void)pmsampling_prepare_host_locked(ctx, 1);
			}
			pthread_mutex_unlock(&pmsampling_mu);
		}
		return;
	}
	/* The subscriber may have missed the stream's BeginCapture callback. */
	if (stream != NULL || ptsz) {
		struct arg_capture capture = arg_capture_of(stream, ptsz);
		if (capture.state == ARG_CAPTURE_ACTIVE || capture.state == ARG_CAPTURE_INVALIDATED) return;
	}
	pthread_mutex_lock(&pmsampling_mu);
	if (atomic_load_explicit(&pmsampling_attempted, memory_order_relaxed)) {
		pthread_mutex_unlock(&pmsampling_mu);
		return;
	}
	atomic_store_explicit(&pmsampling_attempted, 1, memory_order_release);
	if (pmsampling_prepare_host_locked(ctx, defer_on_error) != 0) {
		if (defer_on_error) atomic_store_explicit(&pmsampling_attempted, 0, memory_order_release);
		pthread_mutex_unlock(&pmsampling_mu);
		return;
	}

	pm_enable_params en;
	memset(&en, 0, sizeof(en));
	en.structSize = offsetof(pm_enable_params, pPmSamplingObject) + sizeof(en.pPmSamplingObject);
	en.deviceIndex = pmsampling_device_index;
	CUptiResult r = pm_api.enable(&en);
	if (r != CUPTI_SUCCESS || en.pPmSamplingObject == NULL) {
		pmsampling_fail_or_defer_locked("cuptiPmSamplingEnable", r, defer_on_error);
		pthread_mutex_unlock(&pmsampling_mu);
		return;
	}
	pmsampling_obj = en.pPmSamplingObject;

	size_t pm_buf_cap = (size_t)pmsampling_buffer_mb << 20;
	size_t hw_buf_bytes = pmsampling_interval_us < 100ull ? PMSAMPLE_HW_BUF_FAST_BYTES : PMSAMPLE_HW_BUF_BYTES;
	if (hw_buf_bytes > pm_buf_cap) {
		hw_buf_bytes = pm_buf_cap;
	}
	pm_set_config_params cfg;
	memset(&cfg, 0, sizeof(cfg));
	cfg.structSize = offsetof(pm_set_config_params, hwBufferAppendMode) + sizeof(cfg.hwBufferAppendMode);
	cfg.pPmSamplingObject = pmsampling_obj;
	cfg.configSize = pmsampling_config_size;
	cfg.pConfig = pmsampling_config_img;
	cfg.hardwareBufferSize = hw_buf_bytes;
	cfg.samplingInterval = pmsampling_interval_us * 1000ull;
	cfg.triggerMode = 1; /* CUPTI_PM_SAMPLING_TRIGGER_MODE_GPU_TIME_INTERVAL */
	cfg.hwBufferAppendMode = 0; /* CUPTI_PM_SAMPLING_HARDWARE_BUFFER_APPEND_MODE_KEEP_OLDEST */
	r = pm_api.set_config(&cfg);
	/* Only quiesce in-flight GPU work when cuptiPmSamplingSetConfig reports
	   CUPTI_ERROR_UNKNOWN (GB10 with warmup kernels in flight), avoiding an
	   unconditional cuCtxSynchronize() stall on the first burst hot path. */
	if (r == CUPTI_ERROR_UNKNOWN && !defer_on_error) {
		pmsampling_quiesce_context();
		r = pm_api.set_config(&cfg);
	}
	if (r != CUPTI_SUCCESS) {
		pmsampling_fail_or_defer_locked("cuptiPmSamplingSetConfig", r, defer_on_error);
		pthread_mutex_unlock(&pmsampling_mu);
		return;
	}

	uint32_t max_samples = pmsampling_interval_us < 100ull ? PMSAMPLE_MAX_SAMPLES_FAST : PMSAMPLE_MAX_SAMPLES;
	pm_counter_data_size_params cdsz;
	memset(&cdsz, 0, sizeof(cdsz));
	cdsz.structSize = offsetof(pm_counter_data_size_params, counterDataSize) + sizeof(cdsz.counterDataSize);
	cdsz.pPmSamplingObject = pmsampling_obj;
	cdsz.pMetricNames = pmsampling_active_ptrs;
	cdsz.numMetrics = pmsampling_active_count;
	cdsz.maxSamples = max_samples;
	r = pm_api.counter_data_size(&cdsz);
	if (r == CUPTI_SUCCESS && cdsz.counterDataSize > pm_buf_cap && max_samples > PMSAMPLE_MIN_SAMPLES) {
		uint64_t scaled = ((uint64_t)max_samples * (uint64_t)pm_buf_cap) / (uint64_t)cdsz.counterDataSize;
		if (scaled >= PMSAMPLE_MIN_SAMPLES && scaled < max_samples) {
			max_samples = (uint32_t)scaled;
			memset(&cdsz, 0, sizeof(cdsz));
			cdsz.structSize = offsetof(pm_counter_data_size_params, counterDataSize) + sizeof(cdsz.counterDataSize);
			cdsz.pPmSamplingObject = pmsampling_obj;
			cdsz.pMetricNames = pmsampling_active_ptrs;
			cdsz.numMetrics = pmsampling_active_count;
			cdsz.maxSamples = max_samples;
			r = pm_api.counter_data_size(&cdsz);
		}
	}
	if (r != CUPTI_SUCCESS) {
		pmsampling_set_error("cuptiPmSamplingGetCounterDataSize", r);
		pmsampling_cleanup_locked();
		pthread_mutex_unlock(&pmsampling_mu);
		return;
	}
	if (cdsz.counterDataSize == 0 || cdsz.counterDataSize > pm_buf_cap) {
		char detail[256];
		if (cdsz.counterDataSize == 0) {
			snprintf(detail, sizeof(detail),
				"cuptiPmSamplingGetCounterDataSize returned 0 bytes (cap %zu MiB, max_samples %u, metrics %zu)",
				(size_t)pmsampling_buffer_mb, max_samples, pmsampling_active_count);
		} else {
			snprintf(detail, sizeof(detail),
				"cuptiPmSamplingGetCounterDataSize returned %zu bytes (exceeds %zu MiB cap; set CUDAPROF_PM_BUFFER_MB, max_samples %u, metrics %zu)",
				cdsz.counterDataSize, (size_t)pmsampling_buffer_mb, max_samples, pmsampling_active_count);
		}
		pmsampling_set_error(detail, CUPTI_SUCCESS);
		pmsampling_cleanup_locked();
		pthread_mutex_unlock(&pmsampling_mu);
		return;
	}
	pmsampling_counter_data = calloc(1, cdsz.counterDataSize);
	if (pmsampling_counter_data == NULL) {
		pmsampling_set_error("alloc counter data image", CUPTI_SUCCESS);
		pmsampling_cleanup_locked();
		pthread_mutex_unlock(&pmsampling_mu);
		return;
	}
	pmsampling_counter_data_size = cdsz.counterDataSize;

	pm_counter_data_init_params cdinit;
	memset(&cdinit, 0, sizeof(cdinit));
	cdinit.structSize = offsetof(pm_counter_data_init_params, pCounterData) + sizeof(cdinit.pCounterData);
	cdinit.pPmSamplingObject = pmsampling_obj;
	cdinit.counterDataSize = pmsampling_counter_data_size;
	cdinit.pCounterData = pmsampling_counter_data;
	r = pm_api.counter_data_init(&cdinit);
	if (r != CUPTI_SUCCESS) {
		pmsampling_set_error("cuptiPmSamplingCounterDataImageInitialize", r);
		pmsampling_cleanup_locked();
		pthread_mutex_unlock(&pmsampling_mu);
		return;
	}

	if (!pmsampling_clock_calibrated) {
		pmsampling_calibrate_clock_locked();
	}

	pmsampling_configured = 1;
	/* Register an atexit handler AFTER libnvperf_host.so, libnvperf_target.so,
	   libcupti.so, and libcudart.so have all been initialized. Because atexit
	   is LIFO, pmsampling_atexit runs BEFORE those libraries' static
	   destructors tear down their global state, preventing the background
	   decode thread and cuptiPmSamplingDisable from racing with library
	   teardown and corrupting the heap on exit. */
	if (!pmsampling_atexit_registered) {
		pmsampling_atexit_registered = 1;
		(void)atexit(pmsampling_atexit);
	}
	if (!is_range_gated() || atomic_load(&collecting)) {
		if (pmsampling_start_locked(defer_on_error) != 0) {
			pmsampling_cleanup_locked();
			if (defer_on_error) atomic_store_explicit(&pmsampling_attempted, 0, memory_order_release);
			pthread_mutex_unlock(&pmsampling_mu);
			return;
		}
	}
	pmsampling_deferred_op = NULL;
	pmsampling_deferred_result = CUPTI_SUCCESS;
	pthread_mutex_unlock(&pmsampling_mu);
}

static void pmsampling_callback(CUpti_CallbackDomain domain, CUpti_CallbackId cbid, const CUpti_CallbackData *data) {
	if (!pmsampling_requested || atomic_load_explicit(&pmsampling_attempted, memory_order_acquire) || data == NULL || data->callbackSite != CUPTI_API_ENTER) return;
	const void *params = data->functionParams;
	CUstream stream = NULL;
	int ptsz = 0;
	if (domain == CUPTI_CB_DOMAIN_DRIVER_API) {
		switch (cbid) {
		case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel:
		case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz:
			if (params != NULL) stream = ((const cuLaunchKernel_params *)params)->hStream;
			ptsz = cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz;
			break;
		case CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel:
		case CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz:
			if (params != NULL) stream = ((const cuLaunchCooperativeKernel_params *)params)->hStream;
			ptsz = cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz;
			break;
		case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx:
		case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz: {
			const cuLaunchKernelEx_params *p = params;
			if (p != NULL && p->config != NULL) stream = p->config->hStream;
			ptsz = cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz;
			break;
		}
		case CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch:
		case CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz:
			if (params != NULL) stream = ((const cuGraphLaunch_params *)params)->hStream;
			ptsz = cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz;
			break;
		default:
			return;
		}
	} else if (domain == CUPTI_CB_DOMAIN_RUNTIME_API) {
		switch (cbid) {
		case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000:
		case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_ptsz_v7000:
			if (params != NULL) stream = (CUstream)((const cudaLaunchKernel_v7000_params *)params)->stream;
			ptsz = cbid == CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_ptsz_v7000;
			break;
		case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_v9000:
		case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_ptsz_v9000:
			if (params != NULL) stream = (CUstream)((const cudaLaunchCooperativeKernel_v9000_params *)params)->stream;
			ptsz = cbid == CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_ptsz_v9000;
			break;
		case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_v11060:
		case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_ptsz_v11060: {
			const cudaLaunchKernelExC_v11060_params *p = params;
			if (p != NULL && p->config != NULL) stream = (CUstream)p->config->stream;
			ptsz = cbid == CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_ptsz_v11060;
			break;
		}
		case CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_v10000:
		case CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_ptsz_v10000:
			if (params != NULL) stream = (CUstream)((const cudaGraphLaunch_v10000_params *)params)->stream;
			ptsz = cbid == CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_ptsz_v10000;
			break;
		default:
			return;
		}
	} else {
		return;
	}
	atomic_fetch_add(&callback_active, 1);
	if (!atomic_load(&shutdown_started)) pmsampling_try_begin(data->context, 0, stream, ptsz && params != NULL);
	atomic_fetch_sub(&callback_active, 1);
}

static void stop_pmsampling_worker(void) {
	if (!atomic_exchange(&pmsampling_thread_started, 0)) return;
	atomic_store(&pmsampling_stop, 1);
	if (pthread_join(pmsampling_thread, NULL) != 0) atomic_store(&producer_failed, 1);
}

/* A PM window brackets the successful hardware sampler start and stop.
   Activity envelopes describe device work, which may occupy only part of it. */
static void pmsampling_write_window(uint64_t end_ns) {
	if (!pmsampling_clock_calibrated || pmsampling_start_ns == 0 || end_ns <= pmsampling_start_ns) return;
	char payload[192];
	int n = snprintf(payload, sizeof(payload),
		"{\"kind\":\"pmsample_window\",\"device\":%u,\"start\":%" PRIu64 ",\"end\":%" PRIu64 "}",
		pmsampling_device_index, pmsampling_start_ns, end_ns);
	if (n > 0 && (size_t)n < sizeof(payload))
		(void)queue_pending(KIND_PMSAMPLE, end_ns, payload, (size_t)n);
}

static int pmsampling_set_range(int on) {
	if (!pmsampling_requested) return 0;
	if (!on) {
		stop_pmsampling_worker();
		pthread_mutex_lock(&pmsampling_mu);
		int failed = 0;
		if (pmsampling_running && pmsampling_obj != NULL) {
			if (pm_api.stop != NULL) {
				pm_stop_params sp;
				memset(&sp, 0, sizeof(sp));
				sp.structSize = offsetof(pm_stop_params, pPmSamplingObject) + sizeof(sp.pPmSamplingObject);
				sp.pPmSamplingObject = pmsampling_obj;
				uint64_t t0 = now_ns();
				CUptiResult r = pm_api.stop(&sp);
				uint64_t t1 = now_ns();
				if (t1 > t0) atomic_fetch_add(&pmsampling_stop_nanos, t1 - t0);
				if (r != CUPTI_SUCCESS) {
					pmsampling_set_error("cuptiPmSamplingStop", r);
					failed = 1;
				} else {
					atomic_fetch_add(&pmsampling_stop_calls, 1);
					pmsampling_write_window(t1);
				}
			}
			uint64_t end_ns = now_ns();
			if (end_ns > pmsampling_start_ns) pmsampling_collection_nanos += end_ns - pmsampling_start_ns;
			pmsampling_drain_locked(1);
			pmsampling_running = 0;
		}
		pthread_mutex_unlock(&pmsampling_mu);
		return failed;
	}
	pthread_mutex_lock(&pmsampling_mu);
	if (pmsampling_configured) {
		int failed = pmsampling_start_locked(0);
		pthread_mutex_unlock(&pmsampling_mu);
		return failed;
	}
	pthread_mutex_unlock(&pmsampling_mu);
	/* Do not call cuptiPmSamplingEnable/SetConfig from inside cudaProfilerStart:
	   on GB10 (CUDA 13.5), calling SetConfig inside cudaProfilerStart returns
	   CUPTI_ERROR_UNKNOWN (999) and leaves the PM unit unable to configure on
	   subsequent launches. Let the first kernel/graph launch inside the open
	   range (pmsampling_callback) perform initial Enable+SetConfig+Start. */
	return 0;
}

static void pmsampling_stop_and_drain_once(void) {
	stop_pmsampling_worker();
	pthread_mutex_lock(&pmsampling_mu);
	if (pmsampling_running && pmsampling_obj != NULL) {
		if (pm_api.stop != NULL) {
			pm_stop_params sp;
			memset(&sp, 0, sizeof(sp));
			sp.structSize = offsetof(pm_stop_params, pPmSamplingObject) + sizeof(sp.pPmSamplingObject);
			sp.pPmSamplingObject = pmsampling_obj;
			uint64_t t0 = now_ns();
			CUptiResult r = pm_api.stop(&sp);
			uint64_t t1 = now_ns();
			if (t1 > t0) atomic_fetch_add(&pmsampling_stop_nanos, t1 - t0);
			if (r != CUPTI_SUCCESS) pmsampling_set_error("cuptiPmSamplingStop", r);
			else {
				atomic_fetch_add(&pmsampling_stop_calls, 1);
				pmsampling_write_window(t1);
			}
		}
		uint64_t end_ns = now_ns();
		if (end_ns > pmsampling_start_ns) pmsampling_collection_nanos += end_ns - pmsampling_start_ns;
		pmsampling_drain_locked(0);
		pmsampling_running = 0;
	}
	if (pmsampling_configured || pmsampling_obj != NULL || pmsampling_host_obj != NULL ||
	    pmsampling_avail_img != NULL || pmsampling_counter_data != NULL || pmsampling_config_img != NULL) {
		pmsampling_cleanup_locked();
	}
	pthread_mutex_unlock(&pmsampling_mu);
}

static void pmsampling_atexit(void) {
	if (!pmsampling_requested) return;
	pmsampling_stop_and_drain_once();
}

static void flush_pmsampling(void) {
	if (!pmsampling_requested) return;
	pmsampling_stop_and_drain_once();
	pthread_mutex_lock(&pmsampling_mu);
	int was_active = pmsampling_was_active;
	if (!was_active && pmsampling_error[0] == '\0' && pmsampling_deferred_op != NULL) {
		pmsampling_set_error(pmsampling_deferred_op, pmsampling_deferred_result);
	}
	char metrics_json[1024];
	int mpos = snprintf(metrics_json, sizeof(metrics_json), "[");
	for (size_t i = 0; i < pmsampling_active_count && mpos > 0 && (size_t)mpos < sizeof(metrics_json) - 4; i++) {
		int w = snprintf(metrics_json + mpos, sizeof(metrics_json) - (size_t)mpos,
			"%s\"%s\"", i == 0 ? "" : ",", pmsampling_active_names[i]);
		if (w <= 0 || (size_t)(mpos + w) >= sizeof(metrics_json) - 2) break;
		mpos += w;
	}
	if (mpos > 0 && (size_t)mpos < sizeof(metrics_json) - 1) {
		metrics_json[mpos++] = ']';
		metrics_json[mpos] = '\0';
	} else {
		snprintf(metrics_json, sizeof(metrics_json), "[]");
	}
	char payload[MAX_PAYLOAD];
	int n = snprintf(payload, sizeof(payload),
		"{\"kind\":\"pmsampling\",\"requested\":true,\"active\":%s,\"device\":%u,\"interval_us\":%" PRIu64 ",\"samples\":%" PRIu64 ",\"written\":%" PRIu64 ",\"dropped\":%" PRIu64 ",\"overflows\":%" PRIu64 ",\"decode_errors\":%" PRIu64 ",\"decode_calls\":%" PRIu64 ",\"decode_nanos\":%" PRIu64 ",\"collection_nanos\":%" PRIu64 ",\"start_calls\":%" PRIu64 ",\"stop_calls\":%" PRIu64 ",\"start_nanos\":%" PRIu64 ",\"stop_nanos\":%" PRIu64 ",\"metrics\":%s,\"error\":\"%s\"}",
		was_active ? "true" : "false",
		pmsampling_device_index,
		pmsampling_interval_us,
		atomic_load(&pmsampling_samples_collected),
		atomic_load(&pmsampling_samples_written),
		atomic_load(&pmsampling_dropped_samples),
		atomic_load(&pmsampling_overflows),
		atomic_load(&pmsampling_decode_errors),
		atomic_load(&pmsampling_decode_calls),
		atomic_load(&pmsampling_decode_nanos),
		pmsampling_collection_nanos,
		atomic_load(&pmsampling_start_calls),
		atomic_load(&pmsampling_stop_calls),
		atomic_load(&pmsampling_start_nanos),
		atomic_load(&pmsampling_stop_nanos),
		metrics_json,
		pmsampling_error);
	pthread_mutex_unlock(&pmsampling_mu);
	if (n > 0 && (size_t)n < sizeof(payload)) {
		(void)queue_pending(KIND_PMSAMPLE, now_ns(), payload, (size_t)n);
	}
}



#include "cupti_dependency.h"

static void graph_lifecycle_resource(CUpti_CallbackId cbid, const void *cbdata) {
 if (!graph_lifecycle_enabled || cbdata == NULL || !((cbid >= 9 && cbid <= 20) || cbid == 22 || cbid == 23)) return;
 const CUpti_ResourceData *r=cbdata;
 const CUpti_GraphData *g=r->resourceDescriptor;
 if (!g) return;
 uint64_t node_id=0, source_node_id=0;
 if(g->node) (void)cuptiGetGraphNodeId(g->node,&node_id);
 if(g->originalNode) (void)cuptiGetGraphNodeId(g->originalNode,&source_node_id);
 uint64_t ts=now_ns();
 char payload[MAX_PAYLOAD];
 int n=snprintf(payload,sizeof(payload),"{\"kind\":\"graph_lifecycle\",\"timestamp_domain\":\"%s\",\"domain\":\"resource\",\"lifecycle_event\":\"resource\",\"callback_id\":%u,\"process_id\":%" PRIu64 ",\"thread_id\":%" PRIu64 ",\"graph_handle\":%" PRIu64 ",\"executable_handle\":%" PRIu64 ",\"node_handle\":%" PRIu64 ",\"source_graph_handle\":%" PRIu64 ",\"source_node_handle\":%" PRIu64 ",\"node_id\":%" PRIu64 ",\"source_node_id\":%" PRIu64 ",\"start\":%" PRIu64 ",\"end\":%" PRIu64 "}",clock_state == AGENT_CLOCK_UNIFIED ? "monotonic" : "unknown",(unsigned)cbid,self_pid,thread_id(),(uint64_t)(uintptr_t)g->graph,(uint64_t)(uintptr_t)g->graphExec,(uint64_t)(uintptr_t)g->node,(uint64_t)(uintptr_t)g->originalGraph,(uint64_t)(uintptr_t)g->originalNode,node_id,source_node_id,ts,ts);
 if (n>0 && (size_t)n<sizeof(payload)) (void)queue_pending(KIND_API,ts,payload,(size_t)n);
}


/* driver_types.h defines cudaGraphExec_t as CUgraphExec_st*, exactly the
   driver's CUgraphExec opaque handle type. Retain that observed handle; do
   not map a membership id or choose a nearby driver launch. */
_Static_assert(_Generic((cudaGraphExec_t)0, CUgraphExec: 1, default: 0), "runtime graph exec handle differs from driver handle");
static void graph_lifecycle_runtime_replay(CUpti_CallbackId cbid, const CUpti_CallbackData *data) {
 if (!graph_lifecycle_enabled || data == NULL || data->callbackSite != CUPTI_API_EXIT) return;
 if (is_range_gated() && !atomic_load_explicit(&collecting, memory_order_relaxed) && !atomic_load_explicit(&range_draining, memory_order_relaxed)) return;
 uint64_t exec=0;
 if (!data->functionParams) return;
 if (cbid == CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_v10000) {
  const cudaGraphLaunch_v10000_params *p=data->functionParams; exec=(uintptr_t)p->graphExec;
 } else if (cbid == CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_ptsz_v10000) {
  const cudaGraphLaunch_ptsz_v10000_params *p=data->functionParams; exec=(uintptr_t)p->graphExec;
 } else return;
 uint64_t ts=now_ns();
 const char *success=data->functionReturnValue ? (*(const int *)data->functionReturnValue == 0 ? "true" : "false") : "null";
 char payload[MAX_PAYLOAD];
 int n=snprintf(payload,sizeof(payload),"{\"kind\":\"graph_lifecycle\",\"timestamp_domain\":\"%s\",\"domain\":\"runtime\",\"lifecycle_event\":\"replay\",\"executable_handle\":%" PRIu64 ",\"correlation\":%u,\"callback_id\":%u,\"context\":%u,\"start\":%" PRIu64 ",\"end\":%" PRIu64 ",\"success\":%s}",clock_state == AGENT_CLOCK_UNIFIED ? "monotonic" : "unknown",exec,data->correlationId,(unsigned)cbid,data->contextUid,ts,ts,success);
 if(n>0 && (size_t)n<sizeof(payload)) (void)queue_pending(KIND_API,ts,payload,(size_t)n);
}

/* Opt-in driver graph handle observations. These do not infer an executable
   from a graph membership id. Unhandled graph APIs are retained explicitly. */
static void graph_lifecycle_callback(CUpti_CallbackDomain domain, CUpti_CallbackId cbid, const CUpti_CallbackData *data) {
 if (!graph_lifecycle_enabled || domain != CUPTI_CB_DOMAIN_DRIVER_API || data == NULL || data->callbackSite != CUPTI_API_EXIT) return;
 if ((cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch || cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz) &&
     is_range_gated() && !atomic_load_explicit(&collecting, memory_order_relaxed) && !atomic_load_explicit(&range_draining, memory_order_relaxed)) return;
 const char *name = data->functionName;
 if (name == NULL || (strncmp(name, "cuGraph", 7) != 0 && strncmp(name, "cuStreamEndCapture", 18) != 0)) return;
 const char *event = "unsupported";
 if (strstr(name,"Get") || strstr(name,"Find") || strstr(name,"Debug") || strstr(name,"Upload")) event="observe";
 uint64_t graph = 0, exec = 0, source = 0, node = 0;
 int known = data->functionReturnValue != NULL;
 int success = known && *(const CUresult *)data->functionReturnValue == CUDA_SUCCESS;
 const void *params = data->functionParams;
 if (params != NULL) {
  switch (cbid) {
  case 529: { const cuGraphChildGraphNodeGetGraph_params *p=params; event="child_copy"; node=(uintptr_t)p->hNode; if(success && p->phGraph) graph=(uintptr_t)*p->phGraph; break; }
  case 523: { const cuGraphClone_params *p=params; event="clone"; source=(uintptr_t)p->originalGraph; if(success && p->phGraphClone) graph=(uintptr_t)*p->phGraphClone; break; }
  case 525: { const cuGraphAddChildGraphNode_params *p=params; event="child"; graph=(uintptr_t)p->hGraph; source=(uintptr_t)p->childGraph; if(success && p->phGraphNode) node=(uintptr_t)*p->phGraphNode; break; }
  case CUPTI_DRIVER_TRACE_CBID_cuGraphCreate: { const cuGraphCreate_params *p=params; event="create"; if (success && p->phGraph) graph=(uintptr_t)*p->phGraph; break; }
  case CUPTI_DRIVER_TRACE_CBID_cuStreamEndCapture: { const cuStreamEndCapture_params *p=params; event="create"; if (success && p->phGraph) graph=(uintptr_t)*p->phGraph; break; }
  case CUPTI_DRIVER_TRACE_CBID_cuStreamEndCapture_ptsz: { const cuStreamEndCapture_ptsz_params *p=params; event="create"; if (success && p->phGraph) graph=(uintptr_t)*p->phGraph; break; }
  case CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiate: { const cuGraphInstantiate_params *p=params; event="instantiate"; graph=(uintptr_t)p->hGraph; if (success && p->phGraphExec) exec=(uintptr_t)*p->phGraphExec; break; }
  case CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiate_v2: { const cuGraphInstantiate_v2_params *p=params; event="instantiate"; graph=(uintptr_t)p->hGraph; if (success && p->phGraphExec) exec=(uintptr_t)*p->phGraphExec; break; }
  case CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithFlags: { const cuGraphInstantiateWithFlags_params *p=params; event="instantiate"; graph=(uintptr_t)p->hGraph; if (success && p->phGraphExec) exec=(uintptr_t)*p->phGraphExec; break; }
  case CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithParams: { const cuGraphInstantiateWithParams_params *p=params; event="instantiate"; graph=(uintptr_t)p->hGraph; if (success && p->phGraphExec) exec=(uintptr_t)*p->phGraphExec; break; }
  case CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithParams_ptsz: { const cuGraphInstantiateWithParams_ptsz_params *p=params; event="instantiate"; graph=(uintptr_t)p->hGraph; if (success && p->phGraphExec) exec=(uintptr_t)*p->phGraphExec; break; }
  case CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch: { const cuGraphLaunch_params *p=params; event="replay"; exec=(uintptr_t)p->hGraph; break; }
  case CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz: { const cuGraphLaunch_ptsz_params *p=params; event="replay"; exec=(uintptr_t)p->hGraphExec; break; }
  case CUPTI_DRIVER_TRACE_CBID_cuGraphExecDestroy: { const cuGraphExecDestroy_params *p=params; event="destroy_exec"; exec=(uintptr_t)p->hGraphExec; break; }
  case CUPTI_DRIVER_TRACE_CBID_cuGraphDestroy: { const cuGraphDestroy_params *p=params; event="destroy_graph"; graph=(uintptr_t)p->hGraph; break; }
  case CUPTI_DRIVER_TRACE_CBID_cuGraphExecUpdate: { const cuGraphExecUpdate_params *p=params; event="update"; graph=(uintptr_t)p->hGraph; exec=(uintptr_t)p->hGraphExec; if (success) { if (!p->updateResult_out) known=0; else success=*p->updateResult_out == 0; } break; }
  case CUPTI_DRIVER_TRACE_CBID_cuGraphExecUpdate_v2: { const cuGraphExecUpdate_v2_params *p=params; event="update"; graph=(uintptr_t)p->hGraph; exec=(uintptr_t)p->hGraphExec; if (success) { if (!p->resultInfo) known=0; else success=p->resultInfo->result == 0; } break; }
  case CUPTI_DRIVER_TRACE_CBID_cuGraphExecKernelNodeSetParams: { const cuGraphExecKernelNodeSetParams_params *p=params; event="update_exec"; exec=(uintptr_t)p->hGraphExec; break; }
  case CUPTI_DRIVER_TRACE_CBID_cuGraphExecKernelNodeSetParams_v2: { const cuGraphExecKernelNodeSetParams_v2_params *p=params; event="update_exec"; exec=(uintptr_t)p->hGraphExec; break; }
  case CUPTI_DRIVER_TRACE_CBID_cuGraphAddKernelNode: case CUPTI_DRIVER_TRACE_CBID_cuGraphAddKernelNode_v2: { const cuGraphAddKernelNode_params *p=params; event="update_graph"; graph=(uintptr_t)p->hGraph; break; }
  }
 }
 /* These observation callbacks add timestamped evidence, not an API timing
    estimate. The activity API record supplies the full interval. */
 uint64_t ts=now_ns();
 char payload[MAX_PAYLOAD];
 int n=snprintf(payload,sizeof(payload), "{\"kind\":\"graph_lifecycle\",\"timestamp_domain\":\"%s\",\"domain\":\"driver\",\"lifecycle_event\":\"%s\",\"source_graph_handle\":%" PRIu64 ",\"node_handle\":%" PRIu64 ",\"graph_handle\":%" PRIu64 ",\"executable_handle\":%" PRIu64 ",\"correlation\":%u,\"callback_id\":%u,\"context\":%u,\"start\":%" PRIu64 ",\"end\":%" PRIu64 ",\"success\":%s}",clock_state == AGENT_CLOCK_UNIFIED ? "monotonic" : "unknown",event,source,node,graph,exec,data->correlationId,(unsigned)cbid,data->contextUid,ts,ts,known ? (success ? "true" : "false") : "null");
 if (n>0 && (size_t)n<sizeof(payload)) (void)queue_pending(KIND_API,ts,payload,(size_t)n);
}

static void sanitize_json_str(char *dst, size_t cap, const char *src) {
	if (cap == 0) return;
	size_t j = 0;
	for (const unsigned char *p = (const unsigned char *)(src ? src : ""); *p && j + 1 < cap; p++) {
		unsigned char c = *p;
		if (c == '"' || c == '\\') continue;
		if (c < 0x20 || c > 0x7e) c = ' ';
		dst[j++] = (char)c;
	}
	dst[j] = '\0';
}

static const char *hw_trace_result_name(CUptiResult r) {
	const char *s = NULL;
	if (fn_get_result_string != NULL && fn_get_result_string(r, &s) == CUPTI_SUCCESS && s != NULL && *s != '\0') {
		return s;
	}
	switch ((int)r) {
	case 0: return "CUPTI_SUCCESS";
	case 1: return "CUPTI_ERROR_INVALID_PARAMETER";
	case 14: return "CUPTI_ERROR_NOT_COMPATIBLE";
	case 15: return "CUPTI_ERROR_NOT_INITIALIZED";
	case 27: return "CUPTI_ERROR_NOT_SUPPORTED";
	default: return "CUPTI_ERROR";
	}
}

static void hw_trace_resolve_symbols(void) {
	*(void **)(&fn_set_attr_v2) = dlsym(RTLD_DEFAULT, "cuptiActivitySetAttribute_v2");
	*(void **)(&fn_set_attr) = dlsym(RTLD_DEFAULT, "cuptiActivitySetAttribute");
	*(void **)(&fn_get_attr_v2) = dlsym(RTLD_DEFAULT, "cuptiActivityGetAttribute_v2");
	*(void **)(&fn_get_attr) = dlsym(RTLD_DEFAULT, "cuptiActivityGetAttribute");
	*(void **)(&fn_enable_hw_trace) = dlsym(RTLD_DEFAULT, "cuptiActivityEnableHWTrace");
	*(void **)(&fn_get_result_string) = dlsym(RTLD_DEFAULT, "cuptiGetResultString");
}

/* Configures activity defaults. Device buffer sizes apply to new allocations:
   1. CUPTI_ACTIVITY_ATTR_PER_THREAD_ACTIVITY_BUFFER (CUDA 12.3+) eliminates
      cross-thread lock contention inside CUPTI's activity buffer path.
   2. CUPTI_ACTIVITY_ATTR_DEVICE_BUFFER_SIZE defaults to 32 MiB (overridable
      via CUDAPROF_DEVICE_BUFFER_MB) so dense CUDA-graph bursts avoid
      mid-burst device buffer reallocations and forced flushes.
   Unsupported attributes on older CUPTI versions or stubs are ignored. */
static int activity_attributes_configured;

static void configure_activity_attributes(int before_registration) {
	activity_attributes_configured = 1;
	hw_trace_resolve_symbols();
	if (fn_set_attr_v2 == NULL && fn_set_attr == NULL) return;
	if (before_registration) {
		uint8_t per_thread = 1;
		size_t sz = sizeof(per_thread);
		CUptiResult r = (CUptiResult)27;
		if (fn_set_attr_v2 != NULL && range_subscribed) {
			r = fn_set_attr_v2(range_subscriber, CUPTI_ACTIVITY_ATTR_PER_THREAD_ACTIVITY_BUFFER, &sz, &per_thread);
		}
		if (r != CUPTI_SUCCESS && fn_set_attr != NULL) {
			sz = sizeof(per_thread);
			(void)fn_set_attr(CUPTI_ACTIVITY_ATTR_PER_THREAD_ACTIVITY_BUFFER, &sz, &per_thread);
		}
	}
	{
		unsigned long mb = 32;
		const char *dev_mb_env = getenv("CUDAPROF_DEVICE_BUFFER_MB");
		if (dev_mb_env != NULL && *dev_mb_env != '\0') {
			char *end = NULL;
			unsigned long parsed = strtoul(dev_mb_env, &end, 10);
			if (end != dev_mb_env && *end == '\0') mb = parsed;
		}
		if (mb > 0) {
			size_t bytes = (size_t)mb << 20;
			size_t sz = sizeof(bytes);
			CUptiResult dr = (CUptiResult)27;
			if (fn_set_attr_v2 != NULL && range_subscribed) {
				dr = fn_set_attr_v2(range_subscriber, CUPTI_ACTIVITY_ATTR_DEVICE_BUFFER_SIZE, &sz, &bytes);
			}
			if (dr != CUPTI_SUCCESS && fn_set_attr != NULL) {
				sz = sizeof(bytes);
				(void)fn_set_attr(CUPTI_ACTIVITY_ATTR_DEVICE_BUFFER_SIZE, &sz, &bytes);
			}
		}
	}
}

/* Configures CUPTI_ACTIVITY_ATTR_HES_BUFFER_SIZE (24, in MB, default 128 MB)
   when CUDAPROF_HW_TRACE_BUFFER_MB is set. Note: on CUPTI 2026.4.0 / sm_121a,
   zero-timestamp failures are invariant to HES buffer size (1/3 pass rate at
   each of 128, 512, and 1024 MB on tiny-5tok; 0/5 on llama3.2-1b). */
static void hw_trace_configure_buffers(void) {
	const char *hes_mb_env = getenv("CUDAPROF_HW_TRACE_BUFFER_MB");
	if (hes_mb_env != NULL && *hes_mb_env != '\0') {
		char *end = NULL;
		unsigned long mb = strtoul(hes_mb_env, &end, 10);
		if (end != hes_mb_env && *end == '\0' && mb > 0) {
			hw_trace_buffer_mb_requested = (size_t)mb;
			size_t val = (size_t)mb;
			size_t sz = sizeof(val);
			CUptiResult r = (CUptiResult)27;
			if (fn_set_attr_v2 != NULL && range_subscribed) {
				r = fn_set_attr_v2(range_subscriber, CUPTI_ACTIVITY_ATTR_HES_BUFFER_SIZE, &sz, &val);
			}
			if (r != CUPTI_SUCCESS && fn_set_attr != NULL) {
				sz = sizeof(val);
				r = fn_set_attr(CUPTI_ACTIVITY_ATTR_HES_BUFFER_SIZE, &sz, &val);
			}
			hw_trace_buffer_set_result = (int)r;
		}
	}
	size_t read_mb = 0;
	size_t rsz = sizeof(read_mb);
	if (fn_get_attr_v2 != NULL && range_subscribed &&
	    fn_get_attr_v2(range_subscriber, CUPTI_ACTIVITY_ATTR_HES_BUFFER_SIZE, &rsz, &read_mb) == CUPTI_SUCCESS) {
		hw_trace_buffer_mb_active = read_mb;
	} else if (fn_get_attr != NULL) {
		rsz = sizeof(read_mb);
		if (fn_get_attr(CUPTI_ACTIVITY_ATTR_HES_BUFFER_SIZE, &rsz, &read_mb) == CUPTI_SUCCESS) {
			hw_trace_buffer_mb_active = read_mb;
		}
	}
	const char *dev_mb_env = getenv("CUDAPROF_DEVICE_BUFFER_MB");
	if (dev_mb_env != NULL && *dev_mb_env != '\0') {
		char *end = NULL;
		unsigned long mb = strtoul(dev_mb_env, &end, 10);
		if (end != dev_mb_env && *end == '\0' && mb > 0) {
			size_t bytes = (size_t)mb << 20;
			size_t sz = sizeof(bytes);
			CUptiResult dr = (CUptiResult)27;
			if (fn_set_attr_v2 != NULL && range_subscribed) {
				dr = fn_set_attr_v2(range_subscriber, CUPTI_ACTIVITY_ATTR_DEVICE_BUFFER_SIZE, &sz, &bytes);
			}
			if (dr != CUPTI_SUCCESS && fn_set_attr != NULL) {
				sz = sizeof(bytes);
				(void)fn_set_attr(CUPTI_ACTIVITY_ATTR_DEVICE_BUFFER_SIZE, &sz, &bytes);
			}
		}
	}
}

static void hw_trace_try_enable(int is_cu_init_finished) {
	if (!hw_trace_requested) return;
	pthread_mutex_lock(&hw_trace_mu);
	if (is_cu_init_finished) atomic_store(&hw_trace_cu_init_seen, 1);
	if (atomic_load(&hw_trace_state_fallback_seen)) {
		atomic_store(&hw_trace_active, 0);
		pthread_mutex_unlock(&hw_trace_mu);
		return;
	}
	int was_collecting = 0;
	if (is_cu_init_finished && atomic_load(&collecting)) {
		was_collecting = 1;
		(void)set_activity_collection(0);
	}
	int enable_ok = 0;
	CUptiResult last_r = (CUptiResult)27;
	const char *chosen_method = hw_trace_method;
	const char *force_method = getenv("CUDAPROF_HW_TRACE_METHOD");
	int prefer_legacy = force_method != NULL && strcmp(force_method, "enable_hw_trace") == 0;
	if (!prefer_legacy && fn_set_attr_v2 != NULL && range_subscribed) {
		uint8_t val = 1;
		size_t sz = sizeof(val);
		CUptiResult r = fn_set_attr_v2(range_subscriber, CUPTI_ACTIVITY_ATTR_ENABLE_HES, &sz, &val);
		if (r == CUPTI_SUCCESS) {
			enable_ok = 1;
			last_r = r;
			chosen_method = "attr_v2";
		} else {
			last_r = r;
		}
	}
	if (!enable_ok && !prefer_legacy && fn_set_attr != NULL) {
		uint8_t val = 1;
		size_t sz = sizeof(val);
		CUptiResult r = fn_set_attr(CUPTI_ACTIVITY_ATTR_ENABLE_HES, &sz, &val);
		if (r == CUPTI_SUCCESS) {
			enable_ok = 1;
			last_r = r;
			chosen_method = "attr_v2";
		} else {
			last_r = r;
		}
	}
	if (!enable_ok && hw_trace_enable_ok) {
		enable_ok = 1;
		last_r = CUPTI_SUCCESS;
	}
	if (fn_enable_hw_trace != NULL && (!enable_ok || prefer_legacy || (is_cu_init_finished && strcmp(hw_trace_method, "enable_hw_trace") == 0))) {
		CUptiResult r_hw = fn_enable_hw_trace(1);
		if (r_hw == CUPTI_SUCCESS) {
			enable_ok = 1;
			last_r = r_hw;
			if (chosen_method[0] == '\0' || prefer_legacy) chosen_method = "enable_hw_trace";
		} else if (is_cu_init_finished || !enable_ok) {
			enable_ok = 0;
			last_r = r_hw;
			chosen_method = "enable_hw_trace";
		}
	} else if (!enable_ok && fn_set_attr_v2 == NULL && fn_set_attr == NULL && fn_enable_hw_trace == NULL) {
		chosen_method = "";
		last_r = (CUptiResult)27;
		sanitize_json_str(hw_trace_enable_error, sizeof(hw_trace_enable_error), "CUPTI_ERROR_NOT_SUPPORTED");
		sanitize_json_str(hw_trace_fallback_reason, sizeof(hw_trace_fallback_reason),
			"neither cuptiActivitySetAttribute_v2 nor cuptiActivityEnableHWTrace exported by libcupti.so");
	}
	hw_trace_enable_ok = enable_ok;
	if (enable_ok) {
		hw_trace_configure_buffers();
	}
	if (chosen_method != hw_trace_method && chosen_method[0] != '\0') {
		sanitize_json_str(hw_trace_method, sizeof(hw_trace_method), chosen_method);
	}
	if (is_cu_init_finished) {
		if (enable_ok) {
			uint8_t read_val = 1;
			size_t sz = sizeof(read_val);
			CUptiResult gr = (CUptiResult)27;
			if (fn_get_attr_v2 != NULL && range_subscribed) {
				gr = fn_get_attr_v2(range_subscriber, CUPTI_ACTIVITY_ATTR_ENABLE_HES, &sz, &read_val);
			} else if (fn_get_attr != NULL) {
				gr = fn_get_attr(CUPTI_ACTIVITY_ATTR_ENABLE_HES, &sz, &read_val);
			}
			if (gr == CUPTI_SUCCESS && read_val == 0) {
				enable_ok = 0;
				hw_trace_enable_ok = 0;
				last_r = (CUptiResult)27;
				sanitize_json_str(hw_trace_enable_error, sizeof(hw_trace_enable_error), "CUPTI_ERROR_NOT_SUPPORTED");
				sanitize_json_str(hw_trace_fallback_reason, sizeof(hw_trace_fallback_reason),
					"CUPTI_ACTIVITY_ATTR_ENABLE_HES readback is 0 after cuInit (HES unsupported)");
			}
		}
		if (atomic_load(&hw_trace_state_fallback_seen)) {
			enable_ok = 0;
			hw_trace_enable_ok = 0;
		}
		if (enable_ok) {
			atomic_store(&hw_trace_active, 1);
			atomic_store(&hw_trace_enable_result, 0);
			hw_trace_enable_error[0] = '\0';
			hw_trace_fallback_reason[0] = '\0';
		} else {
			atomic_store(&hw_trace_active, 0);
			atomic_store(&hw_trace_enable_result, (int)last_r);
			const char *rname = hw_trace_result_name(last_r);
			if (hw_trace_enable_error[0] == '\0') {
				sanitize_json_str(hw_trace_enable_error, sizeof(hw_trace_enable_error), rname);
			}
			if (hw_trace_fallback_reason[0] == '\0') {
				char raw_reason[256];
				snprintf(raw_reason, sizeof(raw_reason), "%s: %s (%d)",
					hw_trace_method[0] != '\0' ? hw_trace_method : "hw_trace", rname, (int)last_r);
				sanitize_json_str(hw_trace_fallback_reason, sizeof(hw_trace_fallback_reason), raw_reason);
			}
		}
	}
	if (was_collecting) {
		(void)set_activity_collection(1);
	}
	pthread_mutex_unlock(&hw_trace_mu);
}

static void hw_trace_state_callback(CUpti_CallbackId cbid, const void *cbdata) {
	if (!hw_trace_requested || cbdata == NULL) return;
	const CUpti_StateData *sd = (const CUpti_StateData *)cbdata;
	pthread_mutex_lock(&hw_trace_mu);
	atomic_store(&hw_trace_state_fallback_seen, 1);
	atomic_store(&hw_trace_active, 0);
	atomic_store(&hw_trace_enable_result, (int)sd->notification.result);
	const char *rname = hw_trace_result_name(sd->notification.result);
	sanitize_json_str(hw_trace_enable_error, sizeof(hw_trace_enable_error), rname);
	char raw_reason[256];
	snprintf(raw_reason, sizeof(raw_reason), "CUPTI_CB_DOMAIN_STATE (cbid=%u): %s (%d): %s",
		(unsigned)cbid, rname, (int)sd->notification.result,
		sd->notification.message != NULL ? sd->notification.message : "state fallback");
	sanitize_json_str(hw_trace_fallback_reason, sizeof(hw_trace_fallback_reason), raw_reason);
	pthread_mutex_unlock(&hw_trace_mu);
}

static void hw_trace_drain_before_forced_flush(void) {
	if (!hw_trace_requested || !atomic_load(&hw_trace_active)) return;
	/* Synchronize active device contexts before nanosleep and cuptiActivityFlushAll(0)
	   so in-flight graph replays finish on the GPU before the HES worker thread
	   drains its hardware event buffer. When finalization runs on a background
	   thread (e.g., exit_watcher under --finalize exit-group or terminator_thread
	   under SIGTERM), that thread has no CUDA context bound; only synchronize
	   devices that already have an active primary context (via
	   cuDevicePrimaryCtxGetState) so we never create a ~300MB context on an idle
	   GPU, and release every primary context we retain. */
	const char *bind_ctx_env = getenv("CUDAPROF_HW_TRACE_BIND_CTX_ON_DRAIN");
	int allow_bind = bind_ctx_env == NULL || strcmp(bind_ctx_env, "0") != 0;
	typedef int (*pfn_cu_ctx_get_current)(void **);
	typedef int (*pfn_cu_device_get_count)(int *);
	typedef int (*pfn_cu_device_get)(int *, int);
	typedef int (*pfn_cu_primary_ctx_get_state)(int, unsigned int *, int *);
	typedef int (*pfn_cu_primary_ctx_retain)(void **, int);
	typedef int (*pfn_cu_primary_ctx_release)(int);
	typedef int (*pfn_cu_ctx_set_current)(void *);
	typedef int (*pfn_cu_ctx_sync)(void);
	typedef int (*pfn_cuda_dev_sync)(void);
	pfn_cu_ctx_get_current fn_ctx_get = NULL;
	pfn_cu_device_get_count fn_dev_count = NULL;
	pfn_cu_device_get fn_dev_get = NULL;
	pfn_cu_primary_ctx_get_state fn_ctx_get_state = NULL;
	pfn_cu_primary_ctx_retain fn_ctx_retain = NULL;
	pfn_cu_primary_ctx_release fn_ctx_release = NULL;
	pfn_cu_ctx_set_current fn_ctx_set = NULL;
	pfn_cu_ctx_sync fn_ctx_sync = NULL;
	pfn_cuda_dev_sync fn_cuda_sync = NULL;
	*(void **)(&fn_ctx_get) = dlsym(RTLD_DEFAULT, "cuCtxGetCurrent");
	*(void **)(&fn_dev_count) = dlsym(RTLD_DEFAULT, "cuDeviceGetCount");
	*(void **)(&fn_dev_get) = dlsym(RTLD_DEFAULT, "cuDeviceGet");
	*(void **)(&fn_ctx_get_state) = dlsym(RTLD_DEFAULT, "cuDevicePrimaryCtxGetState");
	*(void **)(&fn_ctx_retain) = dlsym(RTLD_DEFAULT, "cuDevicePrimaryCtxRetain");
	*(void **)(&fn_ctx_release) = dlsym(RTLD_DEFAULT, "cuDevicePrimaryCtxRelease_v2");
	if (fn_ctx_release == NULL) {
		*(void **)(&fn_ctx_release) = dlsym(RTLD_DEFAULT, "cuDevicePrimaryCtxRelease");
	}
	*(void **)(&fn_ctx_set) = dlsym(RTLD_DEFAULT, "cuCtxSetCurrent");
	*(void **)(&fn_ctx_sync) = dlsym(RTLD_DEFAULT, "cuCtxSynchronize");
	*(void **)(&fn_cuda_sync) = dlsym(RTLD_DEFAULT, "cudaDeviceSynchronize");
	int synced = 0;
	int checked_devices = 0;
	void *cur_ctx = NULL;
	if (fn_ctx_get != NULL && fn_ctx_get(&cur_ctx) == 0 && cur_ctx != NULL && fn_ctx_sync != NULL) {
		if (fn_ctx_sync() == 0) synced = 1;
	}
	if (allow_bind) {
		if (fn_dev_count != NULL && fn_dev_get != NULL && fn_ctx_get_state != NULL &&
		    fn_ctx_retain != NULL && fn_ctx_release != NULL && fn_ctx_set != NULL &&
		    fn_ctx_sync != NULL) {
			int dev_count = 0;
			if (fn_dev_count(&dev_count) == 0) {
				checked_devices = 1;
				for (int i = 0; i < dev_count; i++) {
					int dev = 0;
					unsigned int flags = 0;
					int active = 0;
					if (fn_dev_get(&dev, i) != 0) continue;
					if (fn_ctx_get_state(dev, &flags, &active) != 0 || !active) continue;
					void *ctx = NULL;
					if (fn_ctx_retain(&ctx, dev) == 0 && ctx != NULL) {
						if (!(synced && ctx == cur_ctx)) {
							(void)fn_ctx_set(ctx);
							if (fn_ctx_sync() == 0) synced = 1;
							(void)fn_ctx_set(cur_ctx);
						}
						(void)fn_ctx_release(dev);
					}
				}
			}
		} else if (!synced && fn_ctx_sync != NULL && fn_ctx_sync() == 0) {
			synced = 1;
		}
	}
	if (!synced && allow_bind && !checked_devices && fn_cuda_sync != NULL) {
		(void)fn_cuda_sync();
	}
	/* Under HES, CUPTI's background HES worker thread triggers the GPU hardware
	   HES buffer DMA flush after poll() during a flush request (sem_request).
	   A single forced flush (cuptiActivityFlushAll(1)) can race that async DMA
	   and return incomplete kernel records with start=0, end=0. Sleeping before
	   and between non-forced flushes (cuptiActivityFlushAll(0)) lets the HES
	   worker thread finish its poll/semaphore cycle and correlate hardware
	   timestamps into the activity records without prematurely evicting
	   incomplete activity buffers. */
	struct timespec initial_wait = {0, 15000000};
	nanosleep(&initial_wait, NULL);
	for (int i = 0; i < 3; i++) {
		(void)cuptiActivityFlushAll(0);
		struct timespec ts = {0, 5000000};
		nanosleep(&ts, NULL);
	}
	(void)cuptiActivityFlushAll(0);
}

static void hw_trace_settle_before_finalize(void) {
	if (!hw_trace_requested) return;
	pthread_mutex_lock(&hw_trace_mu);
	if (atomic_load(&hw_trace_state_fallback_seen)) {
		atomic_store(&hw_trace_active, 0);
	}
	int zero_ts = atomic_load(&hw_trace_zero_ts_kernels);
	if (zero_ts > 0) {
		atomic_store(&hw_trace_active, 0);
		if (hw_trace_fallback_reason[0] == '\0') {
			char raw_reason[256];
			snprintf(raw_reason, sizeof(raw_reason),
				"CUPTI emitted %d kernel activity record(s) with zero hardware timestamps (start=0, end=0)", zero_ts);
			sanitize_json_str(hw_trace_fallback_reason, sizeof(hw_trace_fallback_reason), raw_reason);
		}
	}
	if (!atomic_load(&hw_trace_active) && hw_trace_fallback_reason[0] == '\0') {
		if (!atomic_load(&hw_trace_cu_init_seen)) {
			sanitize_json_str(hw_trace_fallback_reason, sizeof(hw_trace_fallback_reason),
				"CU_INIT_FINISHED callback never fired (CUDA driver not initialized)");
		} else {
			sanitize_json_str(hw_trace_fallback_reason, sizeof(hw_trace_fallback_reason),
				"hardware event system (HES) tracing did not become active");
		}
	}
	pthread_mutex_unlock(&hw_trace_mu);
}

/* api_callback records one runtime or driver call for CUDAPROF_API_CALLBACKS.
   The enter callback leaves its time in correlationData, which CUPTI keeps
   for the exit callback of the same call; the exit writes the record. A
   call made while resolving is set is the agent's own. Records go through
   the ring like every other kind, so a full ring counts them as dropped
   under by_kind.api_callback. */
static void api_callback(CUpti_CallbackDomain domain, CUpti_CallbackId cbid, const CUpti_CallbackData *data) {
	if (data == NULL) return;
	if (data->callbackSite == CUPTI_API_ENTER) {
		if (data->correlationData != NULL) *data->correlationData = now_ns();
		return;
	}
	if (data->callbackSite != CUPTI_API_EXIT || !atomic_load(&collecting)) return;
	atomic_fetch_add(&callback_active, 1);
	if (atomic_load(&shutdown_started)) {
		atomic_fetch_sub(&callback_active, 1);
		return;
	}
	uint64_t end = now_ns();
	uint64_t start = data->correlationData != NULL ? *data->correlationData : 0;
	if (start == 0) atomic_fetch_add(&api_callback_no_enter, 1);
	int runtime = domain == CUPTI_CB_DOMAIN_RUNTIME_API;
	atomic_fetch_add(resolving ? &api_callback_agent[runtime ? API_RUNTIME : API_DRIVER] : &api_callback_app[runtime ? API_RUNTIME : API_DRIVER], 1);
	/* CUPTI's names are C identifiers; anything else is left out rather
	   than escaped. */
	char name[128];
	size_t n = 0;
	for (const char *p = data->functionName; p != NULL && *p != '\0' && n < sizeof(name) - 1; p++) {
		if ((*p >= 'a' && *p <= 'z') || (*p >= 'A' && *p <= 'Z') || (*p >= '0' && *p <= '9') || *p == '_') name[n++] = *p;
	}
	name[n] = '\0';
	char result[24] = "null";
	if (data->functionReturnValue != NULL) snprintf(result, sizeof(result), "%d", *(const int *)data->functionReturnValue);
	char payload[512];
	int len = snprintf(payload, sizeof(payload),
		"{\"kind\":\"api_callback\",\"domain\":\"%s\",\"cbid\":%u,\"name\":\"%s\",\"correlation\":%u,\"tid\":%" PRIu64 ",\"start\":%" PRIu64 ",\"end\":%" PRIu64 ",\"result\":%s%s}",
		runtime ? "runtime" : "driver", (unsigned)cbid, name, data->correlationId, thread_id(), start, end, result, resolving ? ",\"agent\":true" : "");
	if (len > 0 && (size_t)len < sizeof(payload)) (void)queue_pending(KIND_API_CALLBACK, end, payload, (size_t)len);
	atomic_fetch_sub(&callback_active, 1);
}

static int append_api_callback_capability(char *dst, size_t cap, int len) {
	if (len <= 0 || (size_t)len >= cap || dst[len - 1] != '}') return len;
	int n = snprintf(dst + len - 1, cap - (size_t)len + 1, ",\"api_callback_mode\":\"%s\",\"api_callback_tid\":\"%s\"}",
		api_callbacks_enabled ? "all" : api_callbacks_requested ? "requested_unavailable" : "off", DIAG_TID_SOURCE);
	return n < 0 ? n : len - 1 + n;
}

static int append_dormant_capability(char *dst, size_t cap, int len) {
	if (len <= 0 || (size_t)len >= cap || dst[len - 1] != '}') return len;
	const char *mode = dormant_active ? "armed" : dormant_requested ? "requested_no_range" : "off";
	int n = snprintf(dst + len - 1, cap - (size_t)len + 1, ",\"dormant\":\"%s\"}", mode);
	return n < 0 ? n : len - 1 + n;
}

/* enable_stream_capture_callbacks arms only the rare StreamBeginCapture and
   StreamEndCapture callbacks so in_graph_capture stays accurate even in
   dormant mode without enabling high-rate launch callbacks. */
static void enable_stream_capture_callbacks(CUpti_SubscriberHandle sub) {
	static const struct { CUpti_CallbackDomain domain; CUpti_CallbackId cbid; } caps[] = {
		{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture},
		{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture_ptsz},
		{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture_v2},
		{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture_v2_ptsz},
		{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCaptureToGraph},
		{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCaptureToGraph_ptsz},
		{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuStreamEndCapture},
		{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuStreamEndCapture_ptsz},
		{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaStreamBeginCapture_v10000},
		{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaStreamBeginCapture_ptsz_v10000},
		{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaStreamBeginCaptureToGraph_v12030},
		{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaStreamBeginCaptureToGraph_ptsz_v12030},
		{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaStreamEndCapture_v10000},
		{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaStreamEndCapture_ptsz_v10000},
	};
	for (size_t i = 0; i < sizeof(caps) / sizeof(caps[0]); i++) {
		(void)set_cupti_callback(1, sub, caps[i].domain, caps[i].cbid);
	}
}

static void track_graph_capture_callback(CUpti_CallbackDomain domain, CUpti_CallbackId cbid, const CUpti_CallbackData *data) {
	if (data == NULL) return;
	int begin = 0, end = 0;
	if (domain == CUPTI_CB_DOMAIN_DRIVER_API) {
		switch (cbid) {
		case CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture:
		case CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture_ptsz:
		case CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture_v2:
		case CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture_v2_ptsz:
		case CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCaptureToGraph:
		case CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCaptureToGraph_ptsz:
			begin = 1;
			break;
		case CUPTI_DRIVER_TRACE_CBID_cuStreamEndCapture:
		case CUPTI_DRIVER_TRACE_CBID_cuStreamEndCapture_ptsz:
			end = 1;
			break;
		}
	} else if (domain == CUPTI_CB_DOMAIN_RUNTIME_API) {
		switch (cbid) {
		case CUPTI_RUNTIME_TRACE_CBID_cudaStreamBeginCapture_v10000:
		case CUPTI_RUNTIME_TRACE_CBID_cudaStreamBeginCapture_ptsz_v10000:
		case CUPTI_RUNTIME_TRACE_CBID_cudaStreamBeginCaptureToGraph_v12030:
		case CUPTI_RUNTIME_TRACE_CBID_cudaStreamBeginCaptureToGraph_ptsz_v12030:
			begin = 1;
			break;
		case CUPTI_RUNTIME_TRACE_CBID_cudaStreamEndCapture_v10000:
		case CUPTI_RUNTIME_TRACE_CBID_cudaStreamEndCapture_ptsz_v10000:
			end = 1;
			break;
		}
	}
	if (begin && data->callbackSite == CUPTI_API_EXIT &&
	    data->functionReturnValue != NULL && *(const int *)data->functionReturnValue == 0) {
		int prev = atomic_fetch_add_explicit(&in_graph_capture, 1, memory_order_relaxed);
		if (prev == 0 && dormant_active && modules_enabled) {
			/* Launch callbacks resolve the function before its node is bound. */
			if (set_dormant_api_callbacks(-1) != 0) atomic_store(&producer_failed, 1);
		}
		if (prev == 0 && dormant_active && callback_registered &&
		    activity_markers_requested() && !atomic_load_explicit(&collecting, memory_order_relaxed)) {
			if (cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MARKER) == CUPTI_SUCCESS) marker_enabled = 1;
		}
	} else if (end && data->callbackSite == CUPTI_API_EXIT) {
		int cur = atomic_load_explicit(&in_graph_capture, memory_order_relaxed);
		while (cur > 0 && !atomic_compare_exchange_weak_explicit(&in_graph_capture, &cur, cur - 1, memory_order_relaxed, memory_order_relaxed)) { }
		if (cur == 1 && dormant_active && modules_enabled) {
			if (set_dormant_api_callbacks(-1) != 0) atomic_store(&producer_failed, 1);
		}
		if (cur == 1 && dormant_active && marker_enabled && !atomic_load_explicit(&collecting, memory_order_relaxed)) {
			(void)cuptiActivityDisable(CUPTI_ACTIVITY_KIND_MARKER);
		}
	}
	mem_track_stream_capture(domain, cbid, data);
}

/* enable_graph_lifecycle_resource_callbacks enables only the graph-related
   CUPTI_CB_DOMAIN_RESOURCE cbids handled by graph_lifecycle_resource (9..20,
   22, 23), avoiding wholesale resource domain overhead while dormant. */
static CUptiResult enable_graph_lifecycle_resource_callbacks(CUpti_SubscriberHandle sub) {
	static const CUpti_CallbackId cbids[] = {
		9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22, 23,
	};
	CUptiResult first_err = CUPTI_SUCCESS;
	for (size_t i = 0; i < sizeof(cbids) / sizeof(cbids[0]); i++) {
		CUptiResult r = set_cupti_callback(1, sub, CUPTI_CB_DOMAIN_RESOURCE, cbids[i]);
		if (r != CUPTI_SUCCESS && first_err == CUPTI_SUCCESS) first_err = r;
	}
	return first_err;
}

/* set_dormant_api_callbacks enables or disables high-rate driver and runtime
   API callbacks in --dormant (armed) mode while keeping the 4 profiler-API
   range triggers and all CUPTI_CB_DOMAIN_RESOURCE callbacks active. */
static int set_dormant_api_callbacks_locked(int want) {
	if (dormant_api_callbacks_armed == want) return 0;
	int failures = 0;
	if (!want) {
		if (set_cupti_domain(0, range_subscriber, CUPTI_CB_DOMAIN_DRIVER_API) != CUPTI_SUCCESS) failures++;
		if (set_cupti_domain(0, range_subscriber, CUPTI_CB_DOMAIN_RUNTIME_API) != CUPTI_SUCCESS) failures++;
		failures += enable_profiler_range_triggers(NULL, NULL);
		if (graph_lifecycle_enabled || annotate_graphs_requested || pmsampling_requested || modules_enabled || memory_timeline_requested) {
			enable_stream_capture_callbacks(range_subscriber);
		}
		dormant_api_callbacks_armed = 0;
		dormant_domains_armed = 0;
		return failures;
	}
	int driver_domain = 0, runtime_domain = 0;
	if (api_callbacks_enabled) {
		if (set_cupti_domain(1, range_subscriber, CUPTI_CB_DOMAIN_DRIVER_API) == CUPTI_SUCCESS) driver_domain = 1;
		else failures++;
		if (set_cupti_domain(1, range_subscriber, CUPTI_CB_DOMAIN_RUNTIME_API) == CUPTI_SUCCESS) runtime_domain = 1;
		else failures++;
	}
	if (dependency_enabled && !driver_domain) {
		if (set_cupti_domain(1, range_subscriber, CUPTI_CB_DOMAIN_DRIVER_API) == CUPTI_SUCCESS) driver_domain = 1;
		else failures++;
	}
	if (graph_lifecycle_enabled) {
		if (!driver_domain) {
			if (set_cupti_domain(1, range_subscriber, CUPTI_CB_DOMAIN_DRIVER_API) == CUPTI_SUCCESS) driver_domain = 1;
			else failures++;
		}
		if (!runtime_domain) {
			if (set_cupti_callback(1, range_subscriber, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_v10000) != CUPTI_SUCCESS) failures++;
			if (set_cupti_callback(1, range_subscriber, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_ptsz_v10000) != CUPTI_SUCCESS) failures++;
		}
	}
	if (crash_depth > 0) {
		if (!driver_domain) {
			if (set_cupti_domain(1, range_subscriber, CUPTI_CB_DOMAIN_DRIVER_API) == CUPTI_SUCCESS) driver_domain = 1;
			else failures++;
		}
		if (!runtime_domain) {
			if (set_cupti_domain(1, range_subscriber, CUPTI_CB_DOMAIN_RUNTIME_API) == CUPTI_SUCCESS) runtime_domain = 1;
			else failures++;
		}
	}
	if (dormant_metrics_callbacks && !driver_domain) {
		static const CUpti_CallbackId launches[] = {
			CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz,
			CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz,
			CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel, CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz,
		};
		for (size_t i = 0; i < sizeof(launches) / sizeof(launches[0]); i++) {
			if (set_cupti_callback(1, range_subscriber, CUPTI_CB_DOMAIN_DRIVER_API, launches[i]) != CUPTI_SUCCESS) failures++;
		}
	}
	if (memory_policy_requested && !driver_domain) {
		enable_memory_policy(range_subscriber);
	}
	if (memory_timeline_requested) {
		enable_memory_timeline(range_subscriber);
	}
	if (gemms_requested && !driver_domain) {
		static const CUpti_CallbackId gemm_trace[] = {
			CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz,
			CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz,
			CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel, CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz,
		};
		for (size_t i = 0; i < sizeof(gemm_trace) / sizeof(gemm_trace[0]); i++) {
			if (set_cupti_callback(1, range_subscriber, CUPTI_CB_DOMAIN_DRIVER_API, gemm_trace[i]) != CUPTI_SUCCESS) failures++;
		}
	}
	if (pcsampling_requested) {
		static const struct { CUpti_CallbackDomain domain; CUpti_CallbackId cbid; } pcsampling_trace[] = {
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuCtxCreate},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuCtxCreate_v2},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuCtxCreate_v3},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuCtxSetCurrent},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuCtxPushCurrent},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuCtxPushCurrent_v2},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuDevicePrimaryCtxRetain},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz},
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000},
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_ptsz_v7000},
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_v9000},
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_ptsz_v9000},
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_v11060},
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_ptsz_v11060},
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_v10000},
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_ptsz_v10000},
		};
		for (size_t i = 0; i < sizeof(pcsampling_trace) / sizeof(pcsampling_trace[0]); i++) {
			if ((pcsampling_trace[i].domain == CUPTI_CB_DOMAIN_DRIVER_API && driver_domain) ||
			    (pcsampling_trace[i].domain == CUPTI_CB_DOMAIN_RUNTIME_API && runtime_domain)) continue;
			if (set_cupti_callback(1, range_subscriber, pcsampling_trace[i].domain, pcsampling_trace[i].cbid) != CUPTI_SUCCESS) failures++;
		}
	}
	if (pmsampling_requested && !atomic_load_explicit(&pmsampling_attempted, memory_order_acquire)) {
		static const struct { CUpti_CallbackDomain domain; CUpti_CallbackId cbid; } pmsampling_trace[] = {
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz},
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000},
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_ptsz_v7000},
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_v9000},
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_ptsz_v9000},
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_v11060},
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_ptsz_v11060},
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_v10000},
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_ptsz_v10000},
		};
		for (size_t i = 0; i < sizeof(pmsampling_trace) / sizeof(pmsampling_trace[0]); i++) {
			if ((pmsampling_trace[i].domain == CUPTI_CB_DOMAIN_DRIVER_API && driver_domain) ||
			    (pmsampling_trace[i].domain == CUPTI_CB_DOMAIN_RUNTIME_API && runtime_domain)) continue;
			if (set_cupti_callback(1, range_subscriber, pmsampling_trace[i].domain, pmsampling_trace[i].cbid) != CUPTI_SUCCESS) failures++;
		}
	}
	if (modules_enabled) {
		static const struct { CUpti_CallbackDomain domain; CUpti_CallbackId cbid; } module_trace[] = {
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphAddKernelNode_v10000},
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphKernelNodeSetParams_v10000},
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecKernelNodeSetParams_v10010},
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecUpdate_v10020},
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecChildGraphNodeSetParams_v11010},
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphNodeSetParams_v12020},
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecNodeSetParams_v12020},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphAddKernelNode},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphAddKernelNode_v2},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphKernelNodeSetParams},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphKernelNodeSetParams_v2},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphExecKernelNodeSetParams},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphExecKernelNodeSetParams_v2},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphNodeSetParams},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphExecNodeSetParams},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphExecChildGraphNodeSetParams},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphExecUpdate},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphExecUpdate_v2},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuModuleLoad},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuModuleLoadData},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuModuleLoadDataEx},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuModuleLoadFatBinary},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuModuleGetFunction},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLibraryLoadData},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLibraryLoadFromFile},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLibraryGetKernel},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuKernelGetFunction},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz},
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000},
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_ptsz_v7000},
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_v9000},
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_ptsz_v9000},
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_v11060},
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_ptsz_v11060},
		};
		for (size_t i = 0; i < sizeof(module_trace) / sizeof(module_trace[0]); i++) {
			if ((module_trace[i].domain == CUPTI_CB_DOMAIN_DRIVER_API && driver_domain) ||
			    (module_trace[i].domain == CUPTI_CB_DOMAIN_RUNTIME_API && runtime_domain)) continue;
			if (set_cupti_callback(1, range_subscriber, module_trace[i].domain, module_trace[i].cbid) != CUPTI_SUCCESS) failures++;
		}
	}
	if (args_enabled) {
		static const struct { CUpti_CallbackDomain domain; CUpti_CallbackId cbid; } arg_trace[] = {
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz},
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000},
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_ptsz_v7000},
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_v9000},
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_ptsz_v9000},
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_v11060},
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_ptsz_v11060},
		};
		for (size_t i = 0; i < sizeof(arg_trace) / sizeof(arg_trace[0]); i++) {
			if ((arg_trace[i].domain == CUPTI_CB_DOMAIN_DRIVER_API && driver_domain) ||
			    (arg_trace[i].domain == CUPTI_CB_DOMAIN_RUNTIME_API && runtime_domain)) continue;
			if (set_cupti_callback(1, range_subscriber, arg_trace[i].domain, arg_trace[i].cbid) != CUPTI_SUCCESS) failures++;
		}
	}
	if (graph_args_enabled) {
		static const struct { CUpti_CallbackDomain domain; CUpti_CallbackId cbid; } graph_arg_trace[] = {
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiate},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiate_v2},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithFlags},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithParams},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithParams_ptsz},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphExecDestroy},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphExecKernelNodeSetParams},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphExecKernelNodeSetParams_v2},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphExecNodeSetParams},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphExecUpdate},
			{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphExecUpdate_v2},
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiate_v10000},
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiate_v12000},
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiateWithFlags_v11040},
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiateWithParams_v12000},
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiateWithParams_ptsz_v12000},
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecDestroy_v10000},
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecKernelNodeSetParams_v10010},
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecNodeSetParams_v12020},
			{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecUpdate_v10020},
		};
		for (size_t i = 0; i < sizeof(graph_arg_trace) / sizeof(graph_arg_trace[0]); i++) {
			if ((graph_arg_trace[i].domain == CUPTI_CB_DOMAIN_DRIVER_API && driver_domain) ||
			    (graph_arg_trace[i].domain == CUPTI_CB_DOMAIN_RUNTIME_API && runtime_domain)) continue;
			if (set_cupti_callback(1, range_subscriber, graph_arg_trace[i].domain, graph_arg_trace[i].cbid) != CUPTI_SUCCESS) failures++;
		}
	}
	dormant_domains_armed = (driver_domain ? 1 : 0) | (runtime_domain ? 2 : 0);
	dormant_api_callbacks_armed = 1;
	return failures;
}

/* A range or a module-attributed graph capture needs launch callbacks.
   A negative on refreshes capture demand without changing range demand. */
static int set_dormant_api_callbacks(int on) {
	if (!range_subscribed || !dormant_active) return 0;
	pthread_mutex_lock(&dormant_callback_mu);
	if (on >= 0) dormant_range_callbacks_wanted = on;
	int want = dormant_range_callbacks_wanted ||
		(modules_enabled && atomic_load_explicit(&in_graph_capture, memory_order_relaxed) > 0);
	int failures = set_dormant_api_callbacks_locked(want);
	pthread_mutex_unlock(&dormant_callback_mu);
	return failures;
}


/* format_api_callbacks is the finalized record's api_callbacks: null when
   the mode was off. app and agent count the calls whose exits were
   recorded; by_kind.api_callback says how many of them the ring kept. */
static void format_api_callbacks(char *buf, size_t size) {
	if (!api_callbacks_enabled) { snprintf(buf, size, "null"); return; }
	snprintf(buf, size, "{\"mode\":\"all\",\"app\":{\"runtime\":%" PRIu64 ",\"driver\":%" PRIu64 "},\"agent\":{\"runtime\":%" PRIu64 ",\"driver\":%" PRIu64 "},\"no_enter\":%" PRIu64 "}",
		atomic_load(&api_callback_app[API_RUNTIME]), atomic_load(&api_callback_app[API_DRIVER]),
		atomic_load(&api_callback_agent[API_RUNTIME]), atomic_load(&api_callback_agent[API_DRIVER]),
		atomic_load(&api_callback_no_enter));
}

#include "cupti_metrics.h"
#include "cupti_plan.h"

/* cudaprof_fork_child_disarm clears sampler and plan state that names threads
   and descriptors of the parent, which do not exist in a forked child. */
static void cudaprof_fork_child_disarm(void) {
	pmsampling_requested = 0;
	atomic_store(&pmsampling_thread_started, 0);
	pmsampling_running = 0;
	pmsampling_configured = 0;
	pmsampling_obj = NULL;
	diag_started = 0;
	pcsampling_requested = 0;
	pcsampling_running = 0;
	pcsampling_configured = 0;
	if (plan_fd >= 0) { (void)close(plan_fd); plan_fd = -1; }
}

/* Global capture-range coordination (--capture-range=cudaProfilerApi:global).
   When any selected process calls cudaProfilerStart / cuProfilerStart (or Stop),
   it writes a trigger file into the shared transport directory. The controller
   broadcasts the open/close transition through range.control, and every live
   agent polls that file (just like finalize.request) to toggle CUPTI activity
   collection and emit a capture_range edge carrying the opener/closer PID. */
static void write_global_range_trigger(int start, const char *api, uint64_t ts) {
	if (transport_dir[0] == '\0') return;
	unsigned seq = atomic_fetch_add(&range_trigger_seq, 1) + 1;
	char tmp[PATH_MAX], dst[PATH_MAX];
	if (snprintf(dst, sizeof(dst), "%s/range-trigger-%" PRIu64 "-%" PRIu64 "-%u.json",
		transport_dir, self_pid, generation, seq) >= (int)sizeof(dst)) return;
	if (snprintf(tmp, sizeof(tmp), "%s.tmp", dst) >= (int)sizeof(tmp)) return;
	char buf[512];
	int n = snprintf(buf, sizeof(buf),
		"{\"action\":\"%s\",\"api\":\"%s\",\"pid\":%" PRIu64 ",\"generation\":%" PRIu64 ",\"seq\":%u,\"timestamp\":%" PRIu64 "}\n",
		start ? "start" : "stop", api, self_pid, generation, seq, ts);
	if (n <= 0 || (size_t)n >= sizeof(buf)) return;
	int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
	if (fd < 0) return;
	size_t off = 0;
	int ok = 1;
	while (off < (size_t)n) {
		ssize_t w = write(fd, buf + off, (size_t)n - off);
		if (w < 0) {
			if (errno == EINTR) continue;
			ok = 0;
			break;
		}
		off += (size_t)w;
	}
	if (close(fd) != 0) ok = 0;
	if (!ok || rename(tmp, dst) != 0) (void)unlink(tmp);
}

static int poll_global_range_control(void) {
	if (!range_control_armed || range_control_path[0] == '\0') return 0;
	if (!atomic_load(&journal_ready) || atomic_load(&finalize_started)) return 0;
	pthread_mutex_lock(&range_control_mu);
	if (atomic_load(&finalize_started)) {
		pthread_mutex_unlock(&range_control_mu);
		return 0;
	}
	int fd = open(range_control_path, O_RDONLY | O_CLOEXEC);
	if (fd < 0) {
		pthread_mutex_unlock(&range_control_mu);
		return 0;
	}
	char buf[512];
	ssize_t n = read(fd, buf, sizeof(buf) - 1);
	(void)close(fd);
	if (n <= 0) {
		pthread_mutex_unlock(&range_control_mu);
		return 0;
	}
	buf[n] = '\0';
	uint64_t epoch = 0, trigger_pid = 0, trigger_ts = 0;
	unsigned index = 0;
	int open_state = -1;
	char api[64] = "";
	char *saveptr = NULL;
	for (char *line = strtok_r(buf, "\n", &saveptr); line != NULL; line = strtok_r(NULL, "\n", &saveptr)) {
		if (strncmp(line, "epoch=", 6) == 0) epoch = strtoull(line + 6, NULL, 10);
		else if (strncmp(line, "state=", 6) == 0) {
			if (strcmp(line + 6, "open") == 0) open_state = 1;
			else if (strcmp(line + 6, "closed") == 0) open_state = 0;
		} else if (strncmp(line, "index=", 6) == 0) index = (unsigned)strtoul(line + 6, NULL, 10);
		else if (strncmp(line, "pid=", 4) == 0) trigger_pid = strtoull(line + 4, NULL, 10);
		else if (strncmp(line, "ts=", 3) == 0) trigger_ts = strtoull(line + 3, NULL, 10);
		else if (strncmp(line, "api=", 4) == 0) {
			size_t alen = strlen(line + 4);
			if (alen >= sizeof(api)) alen = sizeof(api) - 1;
			memcpy(api, line + 4, alen);
			api[alen] = '\0';
		}
	}
	if (epoch == 0 || epoch <= range_control_epoch || open_state < 0) {
		pthread_mutex_unlock(&range_control_mu);
		return 0;
	}
	if (api[0] == '\0') {
		const char *fallback = open_state ? "cudaProfilerStart" : "cudaProfilerStop";
		memcpy(api, fallback, strlen(fallback) + 1);
	}
	atomic_fetch_add(&callback_active, 1);
	if (!atomic_load(&shutdown_started)) {
		int expected = open_state ? 0 : 1;
		if (atomic_compare_exchange_strong(&collecting, &expected, open_state)) {
			uint64_t ts = open_state ? 0 : now_ns();
			uint64_t flush_ns = 0;
			if (!open_state) {
				atomic_store(&range_draining, 1);
				if (hw_trace_requested) {
					uint64_t t0 = now_ns();
					hw_trace_drain_before_forced_flush();
					flush_ns += now_ns() - t0;
				}
			}
			int failures = set_activity_collection(open_state);
			if (open_state) atomic_store(&range_kinds_enabled, 1);
			if (!open_state) {
				uint64_t t0 = now_ns();
				(void)flush_all(0);
				flush_ns += now_ns() - t0;
				atomic_store(&range_draining, 0);
			} else {
				ts = now_ns();
			}
			write_range_edge_global(open_state ? "start" : "stop", api, index, failures, ts, flush_ns, trigger_pid, trigger_ts);
		}
		range_control_epoch = epoch;
	}
	atomic_fetch_sub(&callback_active, 1);
	pthread_mutex_unlock(&range_control_mu);
	return 1;
}

static void *range_control_worker(void *arg) {
	(void)arg;
	for (;;) {
		struct timespec ts = {0, RANGE_CONTROL_POLL_NANOS};
		nanosleep(&ts, NULL);
		if (atomic_load(&finalize_started) || atomic_load(&shutdown_started)) return NULL;
		if (!atomic_load(&journal_ready)) continue;
		(void)poll_global_range_control();
	}
}

static void range_callback_impl(void *userdata, CUpti_CallbackDomain domain, CUpti_CallbackId cbid, const void *cbdata);

static void CUPTIAPI range_callback(void *userdata, CUpti_CallbackDomain domain, CUpti_CallbackId cbid, const void *cbdata) {
	if (!overhead_counters_enabled) {
		range_callback_impl(userdata, domain, cbid, cbdata);
		return;
	}
	enum overhead_domain kind = OH_DOMAINS;
	switch (domain) {
	case CUPTI_CB_DOMAIN_DRIVER_API: kind = OH_DRIVER; break;
	case CUPTI_CB_DOMAIN_RUNTIME_API: kind = OH_RUNTIME; break;
	case CUPTI_CB_DOMAIN_RESOURCE: kind = OH_RESOURCE; break;
	case CUPTI_CB_DOMAIN_NVTX: kind = OH_NVTX; break;
	case CUPTI_CB_DOMAIN_SYNCHRONIZE: kind = OH_SYNC; break;
	default: break;
	}
	if (kind == OH_DOMAINS) {
		range_callback_impl(userdata, domain, cbid, cbdata);
		return;
	}
	unsigned active = collection_active();
	uint64_t began = now_ns();
	range_callback_impl(userdata, domain, cbid, cbdata);
	overhead_add(&overhead_callbacks[active][kind], began);
}

/* Count each callback before it touches state finalize may tear down.
   The shutdown recheck closes the race with its quiescence wait. */
static int enter_range_callback(int *guarded) {
	if (*guarded) return 1;
	atomic_fetch_add(&callback_active, 1);
	*guarded = 1;
	return !atomic_load(&shutdown_started);
}

/* Driver graph launch is the canonical entry; counting runtime callbacks as
   well would count a nested runtime/driver launch twice. Activity transitions
   are process-wide and launch admission is never blocked behind an edge. */
static void graph_sample_launch(const CUpti_CallbackData *data) {
	if (data->callbackSite != CUPTI_API_ENTER ||
	    !atomic_load_explicit(&journal_ready, memory_order_acquire) ||
	    atomic_load_explicit(&finalize_started, memory_order_relaxed)) return;
	uint64_t ticket = atomic_fetch_add_explicit(&graph_sample_launches, 1, memory_order_relaxed);
	uint64_t period = graph_sample_every * graph_sample_window;
	uint64_t phase = ticket % period;
	if (phase != 0 && phase != graph_sample_window) return;
	if (pthread_mutex_trylock(&graph_sample_mu) != 0) return;
	/* A later callback may already have advanced out of this window. */
	uint64_t latest = atomic_load_explicit(&graph_sample_launches, memory_order_relaxed);
	int on = (latest - 1) % period < graph_sample_window;
	if (on != graph_sample_on && !atomic_load(&finalize_started)) {
		CUptiResult r = on ? cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) :
			cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
		if (r == CUPTI_SUCCESS) graph_sample_on = on;
		else {
			record_cupti_failure("graph node sampling activity transition", r);
			atomic_store(&producer_failed, 1);
		}
	}
	pthread_mutex_unlock(&graph_sample_mu);
}

static void range_callback_impl(void *userdata, CUpti_CallbackDomain domain, CUpti_CallbackId cbid, const void *cbdata) {
	(void)userdata;
	if (atomic_load_explicit(&shutdown_started, memory_order_relaxed)) return;
	int guarded = 0;
	int dormant = dormant_active && !atomic_load_explicit(&collecting, memory_order_relaxed);
	int capturing = modules_enabled && atomic_load_explicit(&in_graph_capture, memory_order_relaxed) > 0;
	if (domain == CUPTI_CB_DOMAIN_STATE ||
	    (domain == CUPTI_CB_DOMAIN_RESOURCE && cbid == CUPTI_CBID_RESOURCE_CU_INIT_FINISHED)) {
		if (domain == CUPTI_CB_DOMAIN_STATE && cbdata == NULL) return;
		if (!enter_range_callback(&guarded)) goto done;
		if (domain == CUPTI_CB_DOMAIN_STATE) {
			hw_trace_state_callback(cbid, cbdata);
		} else {
			if (dormant_active && !callback_registered) note_device_active();
			if (hw_trace_requested) hw_trace_try_enable(1);
		}
		goto done;
	}
	if (cbdata == NULL) return;
	/* Resource and API callbacks have different payload types. Handle the
	   resource domain before interpreting any API fields. */
	if (domain == CUPTI_CB_DOMAIN_RESOURCE) {
		int lifecycle = graph_lifecycle_enabled && !dormant;
		int node_created = cbid == CUPTI_CBID_RESOURCE_GRAPHNODE_CREATED &&
			modules_enabled && (!dormant || capturing);
		int node_cloned = cbid == CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED &&
			((modules_enabled && atomic_load_explicit(&graph_module_entries, memory_order_relaxed) != 0) ||
			 graph_args_enabled);
		int module_loaded = cbid == CUPTI_CBID_RESOURCE_MODULE_LOADED && modules_enabled;
		int probe_gemm = gemms_requested && !atomic_load_explicit(&gemm_hooked, memory_order_relaxed);
		if (!lifecycle && !node_created && !node_cloned && !module_loaded && !probe_gemm &&
		    cbid != CUPTI_CBID_RESOURCE_CONTEXT_CREATED) return;
		if (!enter_range_callback(&guarded)) goto done;
		if (lifecycle) graph_lifecycle_resource(cbid, cbdata);
		if (cbid == CUPTI_CBID_RESOURCE_CONTEXT_CREATED) {
			if (sigterm_rechain) rechain_sigterm();
			const CUpti_ResourceData *res = cbdata;
			pcsampling_begin(res->context);
			pmsampling_try_begin(res->context, 1, NULL, 0);
			goto done;
		}
		if (probe_gemm) gemm_probe();
		const CUpti_ResourceData *res = cbdata;
		if (node_created) {
			const CUpti_GraphData *g = res->resourceDescriptor;
			if (g == NULL || g->node == NULL) goto done;
			active_captured_node = g->node;
			if (active_launch_module != 0) bind_graph_module_origin(g->node, 0, active_launch_module);
		}
		if (node_cloned) {
			if (graph_args_enabled) graph_cloned(res->resourceDescriptor);
			if (modules_enabled) {
				const CUpti_GraphData *g = res->resourceDescriptor;
				uint64_t original = 0;
				if (g != NULL && g->node != NULL && g->originalNode != NULL &&
				    cuptiGetGraphNodeId(g->originalNode, &original) == CUPTI_SUCCESS) {
					bind_graph_module_origin(g->node, original, graph_module(original, 0));
				}
			}
		}
		if (module_loaded) {
			const CUpti_ModuleResourceData *mod = res->resourceDescriptor;
			if (mod == NULL) goto done;
			write_module(mod->moduleId, mod->pCubin, mod->cubinSize);
			bind_module_crc(mod->pCubin, mod->cubinSize, mod->moduleId);
			/* The initiating load's exit turns this id into a handle. */
			loading_module_id = mod->moduleId;
		}
		goto done;
	}
	const CUpti_CallbackData *data = cbdata;
	if (graph_sample_armed && domain == CUPTI_CB_DOMAIN_DRIVER_API &&
	    (cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch || cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz)) {
		if (!resolving) graph_sample_launch(data);
		/* With no other per-launch callback consumers, avoid the teardown
		   guard on every graph replay. Sampling guards its own window edges. */
		if (!api_callbacks_enabled && !metrics_requested && !dependency_enabled &&
		    !graph_args_enabled && !graph_lifecycle_enabled && !modules_enabled &&
		    !annotate_graphs_requested && !memory_policy_enabled && crash_depth == 0 &&
		    !gemms_requested && !pcsampling_requested && !pmsampling_requested &&
		    !args_enabled) return;
	}
	if (dormant && !atomic_load_explicit(&range_draining, memory_order_relaxed)) {
		if (resolving) return;
		if (graph_lifecycle_enabled || annotate_graphs_requested || pmsampling_requested || modules_enabled || memory_timeline_requested) {
			if (!enter_range_callback(&guarded)) goto done;
			track_graph_capture_callback(domain, cbid, data);
			if (capturing && modules_enabled && track_module_callback(domain, cbid, data)) goto done;
		}
		goto check_range_trigger;
	}
	if (!enter_range_callback(&guarded)) goto done;
	/* Record the agent's own calls before dropping them for attribution. */
	if (api_callbacks_enabled && (domain == CUPTI_CB_DOMAIN_DRIVER_API || domain == CUPTI_CB_DOMAIN_RUNTIME_API))
		api_callback(domain, cbid, data);
	if (resolving) goto done;
	if (metrics_requested && (domain == CUPTI_CB_DOMAIN_DRIVER_API || domain == CUPTI_CB_DOMAIN_RUNTIME_API))
		metrics_capture_callback(domain, cbid, data);
	if (metrics_requested && domain == CUPTI_CB_DOMAIN_DRIVER_API && gemm_launch_cbid(cbid))
		metrics_launch(cbid, data);
	if (dependency_enabled && (domain == CUPTI_CB_DOMAIN_DRIVER_API || domain == CUPTI_CB_DOMAIN_RUNTIME_API))
		dependency_callback(domain, cbid, data);
	/* Module tracking may consume a runtime graph-update callback. */
	if (graph_args_enabled) graph_args_callback(domain, cbid, cbdata);
	if (graph_lifecycle_enabled || annotate_graphs_requested || pmsampling_requested || modules_enabled || memory_timeline_requested)
		track_graph_capture_callback(domain, cbid, data);
	if (modules_enabled && invalidate_runtime_graph(domain, cbid, data)) goto done;
	if (memory_policy_enabled) memory_policy_callback(domain, cbid, data);
	if (memory_timeline_enabled) memory_timeline_callback(domain, cbid, data);
	if (graph_lifecycle_enabled) {
		graph_lifecycle_callback(domain, cbid, data);
		if (domain == CUPTI_CB_DOMAIN_RUNTIME_API) graph_lifecycle_runtime_replay(cbid, data);
	}
	if (crash_depth > 0) crash_note(domain, cbid, data);
	if (gemms_requested && domain == CUPTI_CB_DOMAIN_DRIVER_API) {
		if (!atomic_load(&gemm_hooked)) gemm_probe();
		if (data->callbackSite == CUPTI_API_ENTER && gemm_launch_cbid(cbid)) gemm_launch(data->correlationId);
	}
	if (pcsampling_requested) pcsampling_callback(domain, cbid, data);
	if (pmsampling_requested) pmsampling_callback(domain, cbid, data);
	/* Resolving arguments can load a module whose id the launch exit needs. */
	int tracked = modules_enabled && track_module_callback(domain, cbid, data);
	if (args_enabled) args_callback(domain, cbid, data);
	if (plan_enabled) plan_callback(domain, cbid, data);
	if (tracked) goto done;
check_range_trigger:;
	int start;
	const char *api;
	if (domain == CUPTI_CB_DOMAIN_RUNTIME_API) {
		if (cbid == CUPTI_RUNTIME_TRACE_CBID_cudaProfilerStart_v4000) { start = 1; api = "cudaProfilerStart"; }
		else if (cbid == CUPTI_RUNTIME_TRACE_CBID_cudaProfilerStop_v4000) { start = 0; api = "cudaProfilerStop"; }
		else goto done;
	} else if (domain == CUPTI_CB_DOMAIN_DRIVER_API) {
		if (cbid == CUPTI_DRIVER_TRACE_CBID_cuProfilerStart) { start = 1; api = "cuProfilerStart"; }
		else if (cbid == CUPTI_DRIVER_TRACE_CBID_cuProfilerStop) { start = 0; api = "cuProfilerStop"; }
		else goto done;
	} else {
		goto done;
	}
	/* Open on the way out of Start and close on the way in to Stop, so the
	   range covers the work between the two calls and not the calls
	   themselves. Taking both edges at the same site would put one of the two
	   profiler API calls inside every range. */
	if (data->callbackSite != (start ? CUPTI_API_EXIT : CUPTI_API_ENTER) || !atomic_load(&journal_ready)) goto done;
	if (!enter_range_callback(&guarded)) goto done;
	if (sigterm_rechain) rechain_sigterm();
	/* Gating and finalize-on-stop subscribe to the same four callbacks for
	   different reasons, so an ungated run that only wants the stop trigger
	   toggles nothing and writes no edges: there is no range for an edge to
	   bound, and a journal that reported one would claim a scope it never had.

	   A target may call Start twice, or Stop without Start. Collection is a
	   level, not a counter: a redundant edge is recorded and otherwise
	   ignored, because toggling on an already-open range would make the
	   journal claim a boundary the hardware never saw.

	   Serialize the full transition so two threads cannot race a first
	   open's activity setup against a close, or a close's drain against
	   the next open. */
	if (range_gated == RANGE_GATED) {
		pthread_mutex_lock(&local_range_mu);
		if (atomic_load(&finalize_started)) {
			pthread_mutex_unlock(&local_range_mu);
			goto done;
		}
		int expected = start ? 0 : 1;
		if (atomic_compare_exchange_strong(&collecting, &expected, start)) {
			unsigned index = start ? atomic_fetch_add(&range_opens, 1) : atomic_load(&range_opens) - 1;
			/* A stop edge is stamped before collection is disabled and the
			   buffers flushed, not after: the flush delivers every record the
			   range produced, so its cost grows with the record count, and a
			   stamp taken after it put that cost inside the range. A target
			   with three times the launches read a tail three times as long.
			   A start edge is stamped once collection is on, so the range
			   opens no earlier than the gate. */
			uint64_t ts = start ? 0 : now_ns();
			uint64_t flush_ns = 0;
			if (!start) {
				atomic_store(&range_draining, 1);
				if (hw_trace_requested) {
					uint64_t t0 = now_ns();
					hw_trace_drain_before_forced_flush();
					flush_ns += now_ns() - t0;
				}
			}
			int failures = set_activity_collection(start);
			if (start) atomic_store(&range_kinds_enabled, 1);
			if (!start) {
				uint64_t t0 = now_ns();
				(void)flush_all(0);
				flush_ns += now_ns() - t0;
				atomic_store(&range_draining, 0);
			} else {
				ts = now_ns();
			}
			write_range_edge(start ? "start" : "stop", api, index, failures, ts, flush_ns);
		} else {
			/* A redundant edge belongs to no range of its own, so it carries the
			   index of the range it was talking about: the open one for a second
			   Start, and for a Stop with nothing open the index the next Start
			   will take. Reporting the raw count instead invents a range one past
			   the end, which a consumer grouping edges by index reads as a range
			   that opened and never closed. */
			unsigned opens = atomic_load(&range_opens);
			write_range_edge(start ? "redundant_start" : "redundant_stop", api, start && opens > 0 ? opens - 1 : opens, 0, now_ns(), 0);
		}
		pthread_mutex_unlock(&local_range_mu);
	} else if (range_gated == RANGE_GATED_GLOBAL) {
		uint64_t ts = now_ns();
		write_global_range_trigger(start, api, ts);
		for (int step = 0; step < RANGE_TRIGGER_WAIT_STEPS; step++) {
			if (atomic_load(&shutdown_started)) break;
			(void)poll_global_range_control();
			if (atomic_load(&collecting) == start) break;
			struct timespec wait_ts = {0, RANGE_TRIGGER_WAIT_NANOS};
			nanosleep(&wait_ts, NULL);
		}
	}
	/* Every stop finalizes in this mode, including one the gate called
	   redundant: the target asked to stop collecting, and the mode says that
	   is where this capture ends. Leave the callback first -- finalize waits
	   for callback_active to reach zero and this callback is counted in it, so
	   staying here would make finalize wait for itself. Nothing below re-enters
	   the agent, and finalize stores shutdown_started before it waits, which
	   shuts every entry point a concurrent caller could arrive through. */
	if (!start && finalize_mode == FINALIZE_PROFILER_STOP) {
		atomic_fetch_sub(&callback_active, 1);
		cudaprof_cupti_finalize("profiler-stop", 1);
		return;
	}
done:
	if (guarded) atomic_fetch_sub(&callback_active, 1);
}

static struct activity_layout {
	int memcpy2, memset, overhead, sync;
} activity_layout;
static uint32_t activity_runtime_version;
static memory_size_query activity_memory_size_query;
static int force_serial_kernel, force_concurrent_kernel;
static int memset_requested;
static const char *kernel_mode = "deferred";

static int register_activity_callbacks(void) {
	if (callback_registered) return 0;
	CUptiResult result = cuptiActivityRegisterCallbacks(buffer_requested, buffer_completed);
	if (result != CUPTI_SUCCESS) {
		record_cupti_failure("cuptiActivityRegisterCallbacks", result);
		return -1;
	}
	callback_registered = 1;
	return 0;
}

static int activity_markers_requested(void) {
	const char *markers_env = getenv("CUDAPROF_MARKERS");
	int markers_requested = !graph_trace_enabled || annotate_graphs_requested;
	if (markers_env != NULL && strcmp(markers_env, "0") == 0) markers_requested = 0;
	if (markers_env != NULL && strcmp(markers_env, "1") == 0) markers_requested = 1;
	return !ablated[ABLATE_MARKER] && markers_requested;
}

static int initialize_activity(void) {
	activity_init_attempted = 1;
	if (!ablated[ABLATE_INIT_ATTRIBUTES] && !activity_attributes_configured)
		configure_activity_attributes(!callback_registered);
	if (register_activity_callbacks() != 0) return -1;
	configure_memory_activity(activity_runtime_version, activity_memory_size_query);
	CUptiResult result;
	int api_requested = api_record_mode != API_RECORDS_OFF;
	kernel_mode = "concurrent_kernel";
	if (!ablated[ABLATE_KERNEL]) {
		if (force_serial_kernel) {
			result = cuptiActivityEnable(CUPTI_ACTIVITY_KIND_KERNEL);
			if (result != CUPTI_SUCCESS) {
				record_cupti_failure("cuptiActivityEnable(KERNEL)", result);
				return -1;
			}
			kernel_mode = "legacy_kernel";
			legacy_enabled = 1;
		} else {
			result = cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
			if (result != CUPTI_SUCCESS) {
				if (force_concurrent_kernel) {
					record_cupti_failure("cuptiActivityEnable(CONCURRENT_KERNEL)", result);
					return -1;
				}
				CUptiResult legacy = cuptiActivityEnable(CUPTI_ACTIVITY_KIND_KERNEL);
				if (legacy != CUPTI_SUCCESS) {
					record_cupti_failure("cuptiActivityEnable(CONCURRENT_KERNEL/KERNEL)", result);
					return -1;
				}
				kernel_mode = "legacy_kernel";
				legacy_enabled = 1;
			} else {
				concurrent_enabled = 1;
			}
		}
	} else {
		kernel_mode = "off";
	}
	if (!ablated[ABLATE_MEMCPY]) {
		result = cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY);
		if (result != CUPTI_SUCCESS) {
			record_cupti_failure("cuptiActivityEnable(MEMCPY)", result);
			return -1;
		}
		memcpy_enabled = 1;
	}
	/* Peer-to-peer memcpy (CUPTI_ACTIVITY_KIND_MEMCPY2 / ActivityMemcpyPtoP4)
	   carries srcDeviceId and dstDeviceId for NVLink/PCIe P2P copies. Degrade
	   rather than fail if a single-GPU host or older CUPTI refuses the kind. */
	if (!ablated[ABLATE_MEMCPY2] && activity_layout.memcpy2) {
		result = cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY2);
		if (result == CUPTI_SUCCESS) memcpy2_enabled = 1;
	}
	/* A memset is device work with a duration, and until it was collected the
	   time a cudaMemsetAsync spent on the device was reported as idle by every
	   consumer that reads this journal. It is enabled on the MARKER policy
	   rather than the MEMCPY one: a CUPTI too old to offer the kind is a
	   supported configuration recorded in the capability record, whereas
	   failing the capture would lose the kernels and copies as well.

	   The kind is off unless CUDAPROF_MEMSETS=1. With it enabled, CUDA 13
	   cuGraphLaunch on a GB10 faulted inside libcuda, called from CUPTI, for an
	   MLX LoRA run that relaunched a cached exec updated with a captured
	   memset node (5 of 5 runs; 0 of 3 with every other kind this agent
	   enables). The fault is in the driver, and the kind is the only switch
	   this agent holds over it, so a target must ask for it. */
	if (!ablated[ABLATE_MEMSET] && memset_requested && activity_layout.memset) {
		result = cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMSET);
		if (result == CUPTI_SUCCESS) memset_enabled = 1;
	}
	/* CUPTI's own cost, the graph replay envelope and the synchronization
	   windows. None of the three is device work, and all three exist to
	   explain device idle rather than to add to device busy -- an overhead
	   interval and a sync window were previously indistinguishable from the
	   device having nothing to do. They take the MARKER policy: a CUPTI that
	   refuses one is a supported configuration recorded in the capability
	   record, not a reason to lose the kernels and copies with it. */
	if (!ablated[ABLATE_OVERHEAD] && activity_layout.overhead) {
		result = cuptiActivityEnable(CUPTI_ACTIVITY_KIND_OVERHEAD);
		if (result == CUPTI_SUCCESS) overhead_enabled = 1;
	}
	if (!ablated[ABLATE_SYNCHRONIZATION] && activity_layout.sync) {
		result = cuptiActivityEnable(CUPTI_ACTIVITY_KIND_SYNCHRONIZATION);
		if (result == CUPTI_SUCCESS) sync_enabled = 1;
	}
	if (!ablated[ABLATE_EXTERNAL_CORRELATION]) {
		result = cuptiActivityEnable(CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION);
		if (result != CUPTI_SUCCESS) {
			record_cupti_failure("cuptiActivityEnable(EXTERNAL_CORRELATION)", result);
			return -1;
		}
		external_enabled = 1;
	}
	/* NVTX is the only tier here the target supplies rather than the driver.
	   A target with no NVTX instrumentation is the ordinary case, and a CUPTI
	   without marker support is a supported configuration, so a refusal here
	   is recorded in the capability record and the capture continues. Every
	   other enable above is a hard failure because losing it means losing
	   activity the target did not have to ask for. */
	if (activity_markers_requested()) {
		result = cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MARKER);
		if (result == CUPTI_SUCCESS) marker_enabled = 1;
	}
	/* CUPTI's HES hardware trace decoder correlates hardware event buffer
	   entries with driver/runtime launch activity to populate kernel records.
	   Keep RUNTIME and DRIVER activity enabled inside CUPTI when hw_trace is
	   requested while suppressing KIND_API journal records when !api_requested. */
	if (!ablated[ABLATE_RUNTIME_ACTIVITY] && (api_requested || hw_trace_requested)) {
		result = cuptiActivityEnable(CUPTI_ACTIVITY_KIND_RUNTIME);
		if (result != CUPTI_SUCCESS) {
			record_cupti_failure("cuptiActivityEnable(RUNTIME)", result);
			return -1;
		}
		runtime_enabled = 1;
	}
	const char *driver_env = getenv("CUDAPROF_DRIVER_ACTIVITY");
	int driver_requested = (api_requested || hw_trace_requested) &&
		(!graph_trace_enabled || api_record_mode == API_RECORDS_ALL);
	if (driver_env != NULL && strcmp(driver_env, "0") == 0) driver_requested = 0;
	if (driver_env != NULL && strcmp(driver_env, "1") == 0) driver_requested = 1;
	if (!ablated[ABLATE_DRIVER_ACTIVITY] && driver_requested) {
		result = cuptiActivityEnable(CUPTI_ACTIVITY_KIND_DRIVER);
		if (result != CUPTI_SUCCESS) {
			record_cupti_failure("cuptiActivityEnable(DRIVER)", result);
			return -1;
		}
		driver_enabled = 1;
	}
	cupti_ready = 1;
	return 0;
}

/* GRAPH_TRACE must be enabled before graph instantiation and stays enabled
   across range edges. Its buffer callbacks must be registered here too, and
   activity attributes (PER_THREAD_ACTIVITY_BUFFER, DEVICE_BUFFER_SIZE) must
   precede registration so concurrent dormant graph replays avoid CUPTI's
   global activity buffer lock and small default device buffer. */
static int prepare_activity(int graph_trace_layout_ok) {
	CUptiResult result;
	/* Graph replays are traced one of two ways, and the reader chooses. In
	   graph mode, the default, GRAPH_TRACE is enabled and CUPTI reports one
	   envelope per replay instead of per-node kernel records (see
	   append_graph_trace), avoiding per-node graph instrumentation overhead.
	   In node mode (CUDAPROF_GRAPH_TRACE=node), GRAPH_TRACE stays off so every
	   kernel node of a replay arrives as a kernel record carrying graphId and
	   graphNodeId. A graph request CUPTI refuses leaves node mode in effect,
	   and the capability record says the request went unmet. */
	if (!ablated[ABLATE_GRAPH_TRACE] && graph_trace_requested()) {
		graph_trace_mode = "requested_unavailable";
		if (graph_trace_layout_ok) {
			if (!ablated[ABLATE_INIT_ATTRIBUTES])
				configure_activity_attributes(1);
			if (register_activity_callbacks() != 0) return -1;
			result = cuptiActivityEnable(CUPTI_ACTIVITY_KIND_GRAPH_TRACE);
			if (result == CUPTI_SUCCESS) {
				graph_trace_enabled = 1;
				graph_trace_mode = "graph";
			}
		}
	} else {
		graph_trace_mode = "node";
	}
	if (!dormant_active) return initialize_activity();
	/* Explicit graph annotation may precede the range, in node mode too.
	   Register the sink now. Enable MARKER only on a graph capture or open. */
	if ((annotate_graphs_requested || graph_lifecycle_requested) &&
	    activity_markers_requested() && register_activity_callbacks() != 0) return -1;
	if (ablated[ABLATE_KERNEL]) kernel_mode = "off";
	else if (force_serial_kernel) kernel_mode = "legacy_kernel";
	else if (force_concurrent_kernel) kernel_mode = "concurrent_kernel";
	return 0;
}

__attribute__((constructor)) static void cudaprof_cupti_init(void) {
	const char *dir = getenv("CUDAPROF_TRANSPORT");
	const char *stream = getenv("CUDAPROF_STREAM");
	if (stream != NULL && *stream == '\0') stream = NULL;
	const char *session = getenv("CUDAPROF_SESSION");
	if ((dir == NULL && stream == NULL) || parse_session(session) != 0) return;
	for (int i = 0; i < ABLATE_COUNT; i++) {
		const char *value = getenv(ablation_env[i]);
		ablated[i] = value != NULL && strcmp(value, "0") == 0;
	}
	char path[PATH_MAX];
	self_pid = (uint64_t)getpid();
	generation = now_ns() ^ self_pid;
	if (generation == 0) generation = 1;
	if (stream != NULL) {
		struct sockaddr_un addr = {0};
		addr.sun_family = AF_UNIX;
		if (*stream == '\0' || strlen(stream) >= sizeof(addr.sun_path)) return;
		memcpy(addr.sun_path, stream, strlen(stream) + 1);
		journal_fd = socket(AF_UNIX, SOCK_STREAM, 0);
		if (journal_fd < 0) return;
		uint64_t ms = env_bytes("CUDAPROF_STREAM_TIMEOUT_MS", 1000);
		if (ms > 0 && ms <= 10000) output_timeout_ns = ms * 1000000;
		if (fcntl(journal_fd, F_SETFD, FD_CLOEXEC) != 0 || fcntl(journal_fd, F_SETFL, O_NONBLOCK) != 0) {
			(void)close(journal_fd); journal_fd = -1; return;
		}
#ifdef SO_NOSIGPIPE
		int no_sigpipe = 1;
		(void)setsockopt(journal_fd, SOL_SOCKET, SO_NOSIGPIPE, &no_sigpipe, sizeof(no_sigpipe));
#endif
		if (connect(journal_fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
			int err = errno;
			if (err == EINPROGRESS) {
				struct pollfd p = {journal_fd, POLLOUT, 0};
				int ready = poll(&p, 1, (int)(output_timeout_ns / 1000000));
				socklen_t len = sizeof(err);
				if (ready <= 0 || getsockopt(journal_fd, SOL_SOCKET, SO_ERROR, &err, &len) != 0) err = ETIMEDOUT;
			}
			if (err != 0) { (void)close(journal_fd); journal_fd = -1; return; }
		}
		output_is_socket = 1;
	} else {
		if (strlen(dir) < sizeof(transport_dir)) {
			memcpy(transport_dir, dir, strlen(dir) + 1);
		}
		if (snprintf(worker_dir, sizeof(worker_dir), "%s/process-%" PRIu64 "-%" PRIu64, dir, self_pid, generation) >= (int)sizeof(worker_dir)) return;
		if (mkdir(worker_dir, 0700) != 0 && errno != EEXIST) { worker_dir[0] = '\0'; return; }
		if (snprintf(path, sizeof(path), "%s/capture.journal", worker_dir) >= (int)sizeof(path)) return;
		journal_fd = open(path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0600);
	}
	if (journal_fd < 0) { worker_dir[0] = '\0'; return; }
	if (ablated[ABLATE_INIT]) {
		/* Report the preload control through the transport without starting
		   workers, allocating activity buffers, or entering CUPTI. */
		const char bootstrap[] = "{\"kind\":\"bootstrap\"}";
		const char finalized[] = "{\"state\":\"init_ablated\",\"trigger\":\"init-probe\"}";
		char capability[1024] = "{\"kind\":\"capability\",\"activity\":false}";
		int n = append_ablation_capability(capability, sizeof(capability), (int)strlen(capability));
		(void)write_record(KIND_BOOTSTRAP, now_ns(), bootstrap, sizeof(bootstrap) - 1);
		if (n > 0 && (size_t)n < sizeof(capability))
			(void)write_record(KIND_CAPABILITY, now_ns(), capability, (size_t)n);
		(void)write_record(KIND_FINALIZED, now_ns(), finalized, sizeof(finalized) - 1);
		write_handshake();
		(void)close(journal_fd);
		journal_fd = -1;
		return;
	}
	initialized = 1;
	(void)atexit(cudaprof_cupti_atexit);
	/* Timing diagnostics: off unless asked for. Decided here, before the
	   drain thread exists, so every thread sees one answer; the writer
	   waits for journal_ready before its first record. */
	const char *overhead_env = getenv("CUDAPROF_OVERHEAD_COUNTERS");
	overhead_counters_enabled = overhead_env != NULL && strcmp(overhead_env, "1") == 0;
	const char *diag_env = getenv("CUDAPROF_DIAG_TIMING");
	diag_requested = diag_env != NULL && *diag_env != '\0' && strcmp(diag_env, "0") != 0 && strcmp(diag_env, "off") != 0;
	if (diag_requested) {
		diag_copy.start = now_ns();
		diag_started = pthread_create(&diag_writer, NULL, diag_worker, NULL) == 0;
		diag_enabled = diag_started;
	}
#ifdef CUDAPROF_TEST_FORCE_ATFORK_FAILURE
	/* Fault injection for the control that asks what a run looks like when the
	   guard cannot be registered. Never defined in a shipping build. */
	const int atfork_rc = 1;
	(void)cudaprof_after_fork_child;
#else
	const int atfork_rc = pthread_atfork(NULL, NULL, cudaprof_after_fork_child);
#endif
	if (atfork_rc != 0) {
		/* Without this handler a forked child keeps a live-looking agent. That is
		   a property of the run, so it is recorded rather than assumed: the
		   capability record carries atfork_guard and a failure record names it. */
		atfork_guard = 0;
		const char *failure = "{\"state\":\"producer_failure\",\"error\":\"pthread_atfork registration failed\"}";
		(void)write_record(KIND_FAILURE, now_ns(), failure, strlen(failure));
	} else {
		atfork_guard = 1;
	}
	const char *pending_env = getenv("CUDAPROF_PENDING_RECORDS");
	if (pending_env != NULL && *pending_env != '\0') {
		char *end;
		long n = strtol(pending_env, &end, 10);
		if (*end == '\0' && n > 0 && n <= PENDING_RECORDS_MAX) {
			pending_capacity = (size_t)n;
		} else {
			const char *failure = "{\"state\":\"producer_failure\",\"error\":\"invalid CUDAPROF_PENDING_RECORDS\"}";
			(void)write_record(KIND_FAILURE, now_ns(), failure, strlen(failure));
		}
	}
	/* No queue producers or drain worker are running yet. */
	pending_init_failed = ensure_pending_ring_locked() != 0;
	if (pthread_create(&worker, NULL, drain_worker, NULL) != 0) { close(journal_fd); journal_fd = -1; return; }
	install_sigterm();
	/* Unify the clocks before the first cuptiActivityEnable below. NVIDIA's
	   documentation makes that an ordering requirement, not a preference:
	   records produced before the callback is installed keep CUPTI's previous
	   timestamp method, so a late registration yields a journal straddling two
	   bases -- worse than never registering, because nothing in the record
	   says which base it is on. This is placed ahead of every CUPTI activity
	   call rather than immediately before the first enable so that an enable
	   added later cannot land in front of it.

	   The API is resolved through dlsym rather than called directly. A direct
	   call makes the symbol a load-time dependency of this library, so a
	   runtime libcupti that does not export it would fail to load the agent
	   into the target process at all -- losing the whole capture to gain a
	   clock. Same reason and same shape as the cuptiActivityGetStructSize
	   probe further down. The typedef is local rather than CUPTI's own
	   because a toolkit whose headers predate the API would not compile a
	   reference to it. */
	typedef uint64_t (CUPTIAPI *pfn_timestamp_callback)(void);
	typedef CUptiResult (*pfn_register_timestamp)(pfn_timestamp_callback);
	pfn_register_timestamp fn_register_timestamp = NULL;
	if (!ablated[ABLATE_CLOCK_UNIFY])
		*(void **)(&fn_register_timestamp) = dlsym(RTLD_DEFAULT, "cuptiActivityRegisterTimestampCallback");
	if (fn_register_timestamp == NULL) {
		clock_state = AGENT_CLOCK_UNSUPPORTED;
	} else {
		CUptiResult clock_result = fn_register_timestamp(cupti_timestamp);
		if (clock_result == CUPTI_SUCCESS) {
			clock_state = AGENT_CLOCK_UNIFIED;
		} else {
			/* A refusal is CUPTI answering a call this agent made, so it is
			   recorded the way every other refused CUPTI call is. Absence is
			   not: there is no call and no result, only a runtime older than
			   the API, which the capability record states. */
			clock_state = AGENT_CLOCK_REFUSED;
			record_cupti_failure("cuptiActivityRegisterTimestampCallback", clock_result);
		}
	}
	/* The pool size is settled before CUPTI can ask for a buffer. */
	const char *pool_failure = configure_buffer_pool();
	if (pool_failure != NULL) (void)write_record(KIND_FAILURE, now_ns(), pool_failure, strlen(pool_failure));
	uint32_t runtime_version = 0;
	if (cuptiGetVersion(&runtime_version) != CUPTI_SUCCESS) {
		const char *failure = "{\"state\":\"cupti_unavailable\",\"error\":\"cuptiGetVersion failed\"}";
		(void)write_record(KIND_FAILURE, now_ns(), failure, strlen(failure));
		write_handshake();
		return;
	}
#ifdef CUDAPROF_TEST_OVERRIDE_RUNTIME_VERSION
	runtime_version = (uint32_t)(CUDAPROF_TEST_OVERRIDE_RUNTIME_VERSION);
#endif
	/* Major layout family must match:
	   - CUDA 13+ uses version format xxyyzz (major = version / 10000).
	   - CUDA 12 uses legacy versions 19..28.
	   Cross-major execution (CUDA 12 Kernel9 vs CUDA 13 Kernel10) is rejected. */
	int compile_is_cu13 = (CUPTI_API_VERSION >= 130000);
	int runtime_is_cu13 = (runtime_version >= 130000);
	if (compile_is_cu13 != runtime_is_cu13) {
		char failure[256];
		snprintf(failure, sizeof(failure),
			"{\"state\":\"cupti_unavailable\",\"error\":\"CUPTI major version mismatch (compile %u, runtime %u)\"}",
			CUPTI_API_VERSION, runtime_version);
		(void)write_record(KIND_FAILURE, now_ns(), failure, strlen(failure));
		write_handshake();
		return;
	}
	if (compile_is_cu13 && (CUPTI_API_VERSION / 10000 != runtime_version / 10000)) {
		char failure[256];
		snprintf(failure, sizeof(failure),
			"{\"state\":\"cupti_unavailable\",\"error\":\"CUPTI major version mismatch (compile %u, runtime %u)\"}",
			CUPTI_API_VERSION / 10000, runtime_version / 10000);
		(void)write_record(KIND_FAILURE, now_ns(), failure, strlen(failure));
		write_handshake();
		return;
	}
	/* Feature-detect cuptiActivityGetStructSize (exported in CUDA 13.2+) to verify
	   that runtime activity record sizes satisfy the compiled layout requirements. */
	typedef CUptiResult (*pfn_get_struct_size)(CUpti_ActivityKind, uint32_t, size_t *);
#ifdef CUDAPROF_TEST_STRUCT_SIZE_FN
	extern CUptiResult CUDAPROF_TEST_STRUCT_SIZE_FN(CUpti_ActivityKind, uint32_t, size_t *);
	pfn_get_struct_size fn_get_struct_size = CUDAPROF_TEST_STRUCT_SIZE_FN;
#else
	/* ISO C forbids a direct object-to-function pointer cast, which -pedantic
	   rejects. POSIX sanctions assigning through an object pointer instead. */
	pfn_get_struct_size fn_get_struct_size = NULL;
	*(void **)(&fn_get_struct_size) = dlsym(RTLD_DEFAULT, "cuptiActivityGetStructSize");
#ifdef CUDAPROF_REQUIRE_STRUCT_SIZE_FN
	/* A build that links a CUPTI exporting the symbol is a different case from
	   a runtime too old to have it: there the resolution failing says the
	   build is wrong, not that the runtime is old, and a configuration that
	   knows the symbol is present refuses rather than skipping every check
	   below. Production keeps the degrading path, where an old runtime is
	   real. */
	if (fn_get_struct_size == NULL) {
		const char *failure = "{\"state\":\"cupti_unavailable\",\"error\":\"cuptiActivityGetStructSize did not resolve in a build that requires it\"}";
		(void)write_record(KIND_FAILURE, now_ns(), failure, strlen(failure));
		write_handshake();
		return;
	}
#endif
#endif
	/* Whether the runtime layouts were checked at all is a separate fact from
	   what they were checked against: without the symbol every check below is
	   skipped, and a capability record that reported only the compiled layout
	   names would read identically whether they were verified or assumed. */
	const char *layout_check = fn_get_struct_size != NULL ? "cuptiActivityGetStructSize" : "unavailable";
	/* CUDAPROF_AGENT_REVISION names the source this agent was built from. The
	   build recipe in README.md defines it; a build that does not leaves it
	   empty, and an empty string is written as an absent field rather than as
	   "unknown", because a reader will treat any value as an answer.

	   The agent and the cudaprof that reads it are separate artifacts resolved
	   separately -- the .so is found next to the executable -- so either can be
	   older than the other, and a capability record identifying only one of
	   them still cannot say what it describes. cudaprof stamps the other half
	   under "producer". */
	const char *agent_revision = CUDAPROF_AGENT_REVISION;
	char agent_revision_buf[128];
	const char *agent_revision_field = "";
	if (agent_revision[0] != '\0') {
		int rev_len = snprintf(agent_revision_buf, sizeof(agent_revision_buf), "\"agent_revision\":\"%s\",", agent_revision);
		/* A truncated revision is the failure this field exists to prevent: it
		   would name a different commit and still look like an answer. Drop the
		   field instead, so the record says it does not know. */
		if (rev_len > 0 && (size_t)rev_len < sizeof(agent_revision_buf)) {
			agent_revision_field = agent_revision_buf;
		}
	}

	/* A runtime whose memset record is shorter than the layout this agent
	   reads would be read past its end. That is a reason not to collect the
	   kind, not a reason to fail the capture, so unlike the kernel and memcpy
	   checks below it degrades: the capability record says memsets are off. */
	int memset_layout_ok = 1;
	if (fn_get_struct_size != NULL) {
		size_t memset_sz = 0;
		if (fn_get_struct_size(CUPTI_ACTIVITY_KIND_MEMSET, 0, &memset_sz) != CUPTI_SUCCESS || memset_sz < sizeof(CUpti_ActivityMemset4)) memset_layout_ok = 0;
	}
	/* The same degrade-rather-than-fail policy for the three tiers below. Each
	   is read as a prefix of the record the runtime delivers, so a runtime
	   whose record is shorter than the prefix would be read past its end. */
	int memcpy2_layout_ok = 1;
	int overhead_layout_ok = 1, graph_trace_layout_ok = 1, sync_layout_ok = 1;
	if (fn_get_struct_size != NULL) {
		size_t sz = 0;
		if (fn_get_struct_size(CUPTI_ACTIVITY_KIND_MEMCPY2, 0, &sz) != CUPTI_SUCCESS || sz < sizeof(CUpti_ActivityMemcpyPtoP4)) memcpy2_layout_ok = 0;
		sz = 0;
		if (fn_get_struct_size(CUPTI_ACTIVITY_KIND_OVERHEAD, 0, &sz) != CUPTI_SUCCESS || sz < sizeof(CUpti_ActivityOverhead)) overhead_layout_ok = 0;
		sz = 0;
		if (fn_get_struct_size(CUPTI_ACTIVITY_KIND_GRAPH_TRACE, 0, &sz) != CUPTI_SUCCESS || sz < sizeof(CUpti_ActivityGraphTrace)) graph_trace_layout_ok = 0;
		sz = 0;
		if (fn_get_struct_size(CUPTI_ACTIVITY_KIND_SYNCHRONIZATION, 0, &sz) != CUPTI_SUCCESS || sz < sizeof(CUpti_ActivitySynchronization)) sync_layout_ok = 0;
	}
	if (fn_get_struct_size != NULL) {
		size_t kernel_sz = 0, memcpy_sz = 0;
		if (fn_get_struct_size(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL, 0, &kernel_sz) != CUPTI_SUCCESS ||
		    kernel_sz < sizeof(CUDAPROF_KERNEL_TYPE)) {
			const char *failure = "{\"state\":\"cupti_unavailable\",\"error\":\"CUPTI runtime kernel activity layout incompatible\"}";
			(void)write_record(KIND_FAILURE, now_ns(), failure, strlen(failure));
			write_handshake();
			return;
		}
		if (fn_get_struct_size(CUPTI_ACTIVITY_KIND_MEMCPY, 0, &memcpy_sz) != CUPTI_SUCCESS ||
		    memcpy_sz < sizeof(CUpti_ActivityMemcpy6)) {
			const char *failure = "{\"state\":\"cupti_unavailable\",\"error\":\"CUPTI runtime memcpy activity layout incompatible\"}";
			(void)write_record(KIND_FAILURE, now_ns(), failure, strlen(failure));
			write_handshake();
			return;
		}
	}
	/* CUPTI_ACTIVITY_ATTR_ENABLE_HES must be set before enabling any activity
	   kind by any subscriber (cupti_activity.h). Subscribe and enable HES here
	   before cuptiActivityEnable(CONCURRENT_KERNEL), then reuse range_subscriber
	   below for the remaining callback domains. */
	const char *hw_trace_env = getenv("CUDAPROF_HW_TRACE");
	hw_trace_requested = hw_trace_env != NULL && strcmp(hw_trace_env, "0") != 0 && strcmp(hw_trace_env, "off") != 0 && strcmp(hw_trace_env, "false") != 0;
	if (hw_trace_requested && !ablated[ABLATE_SUBSCRIBE]) {
		hw_trace_resolve_symbols();
		CUptiResult sub = cuptiSubscribe(&range_subscriber, range_callback, NULL);
		if (sub != CUPTI_SUCCESS) {
			record_cupti_failure("cuptiSubscribe(hw_trace)", sub);
			atomic_store(&hw_trace_enable_result, (int)sub);
			sanitize_json_str(hw_trace_enable_error, sizeof(hw_trace_enable_error), hw_trace_result_name(sub));
			sanitize_json_str(hw_trace_fallback_reason, sizeof(hw_trace_fallback_reason), "cuptiSubscribe failed for HW trace callbacks");
		} else {
			range_subscribed = 1;
			CUptiResult sr = set_cupti_domain(1, range_subscriber, CUPTI_CB_DOMAIN_STATE);
			if (sr != CUPTI_SUCCESS) record_cupti_failure("cuptiEnableDomain(state)", sr);
			CUptiResult ir = set_cupti_callback(1, range_subscriber, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_CU_INIT_FINISHED);
			if (ir != CUPTI_SUCCESS) record_cupti_failure("cuptiEnableCallback(cuInit finished)", ir);
			hw_trace_try_enable(0);
		}
	}
	const char *kernel_mode_env = getenv("CUDAPROF_KERNEL_MODE");
	if (kernel_mode_env != NULL && *kernel_mode_env != '\0') {
		if (strcmp(kernel_mode_env, "serial") == 0) {
			force_serial_kernel = 1;
			ablation_kernel_mode = "serial";
		} else if (strcmp(kernel_mode_env, "concurrent") == 0) {
			force_concurrent_kernel = 1;
			ablation_kernel_mode = "concurrent";
		} else {
			const char *failure = "{\"state\":\"producer_failure\",\"error\":\"invalid CUDAPROF_KERNEL_MODE\"}";
			(void)write_record(KIND_FAILURE, now_ns(), failure, strlen(failure));
		}
	}
	const char *annotate_env = getenv("CUDAPROF_ANNOTATE_GRAPHS");
	annotate_graphs_requested = annotate_env != NULL && (strcmp(annotate_env, "1") == 0 || strcmp(annotate_env, "on") == 0 || strcmp(annotate_env, "true") == 0);
	/* Runtime and driver API attribution dominates journal volume: it was 92%
	   of the records in the measured Dynamo worker journals. Now that the
	   drain retains everything offered, that volume is real bytes on disk, so
	   API attribution is a configured choice and an activity-only run is a
	   separate, explicitly recorded configuration rather than a silent
	   degradation. */
	const char *api_failure = configure_api_records();
	if (api_failure != NULL) (void)write_record(KIND_FAILURE, now_ns(), api_failure, strlen(api_failure));
	const char *callback_failure = configure_api_callbacks();
	if (callback_failure != NULL) (void)write_record(KIND_FAILURE, now_ns(), callback_failure, strlen(callback_failure));
	int api_requested = api_record_mode != API_RECORDS_OFF;
	const char *memset_setting = getenv("CUDAPROF_MEMSETS");
	memset_requested = memset_setting != NULL && strcmp(memset_setting, "1") == 0;
	const char *bootstrap = "{\"kind\":\"bootstrap\"}";
	// 4096 was outgrown once already: the record gained agent_revision, and
	// every field added to it costs bytes that nothing was counting. Truncation
	// used to drop the record with no trace, which reaches the reader as
	// "untyped or out-of-order activity" -- a complaint about the next record,
	// naming neither this buffer nor the field that overflowed it.
	char capability[CUDAPROF_CAPABILITY_BUFFER];
	activity_layout = (struct activity_layout){
		.memcpy2 = memcpy2_layout_ok, .memset = memset_layout_ok,
		.overhead = overhead_layout_ok, .sync = sync_layout_ok,
	};
	activity_runtime_version = runtime_version;
	activity_memory_size_query = fn_get_struct_size;
	const char *memory_policy = getenv("CUDAPROF_MEMORY_POLICY");
	memory_policy_requested = memory_policy != NULL && strcmp(memory_policy, "1") == 0;
	const char *mt = getenv("CUDAPROF_MEMORY_TIMELINE");
	memory_timeline_requested = mt != NULL && strcmp(mt, "1") == 0;
	/* Resolve the range gate before enabling non-sticky activity kinds.

	   If gating was asked for and cannot be established, collection stays ON
	   and the capability record says so. The alternative, failing closed,
	   would produce an empty journal that looks exactly like a target that
	   never opened a range; the alternative of staying silent would hand the
	   consumer an unscoped journal it believes is scoped. Neither is a state
	   the reader can tell apart without being told, so it is told.

	   Gating is one of two reasons to watch the profiler API. Finalizing on a
	   stop is the other, and it is a separate request: a target that calls
	   only cudaProfilerStop, to hand the agent the flush its exit path will
	   never run, has no range to gate and gating it would collect nothing. One
	   subscription serves both, because CUPTI allows one subscriber. */
	const char *range_env = getenv("CUDAPROF_CAPTURE_RANGE");
	const char *dormant_env = getenv("CUDAPROF_DORMANT");
	int dormant_explicit_off = dormant_env != NULL && (strcmp(dormant_env, "0") == 0 || strcmp(dormant_env, "off") == 0 || strcmp(dormant_env, "false") == 0);
	dormant_requested = dormant_env != NULL && strcmp(dormant_env, "1") == 0;
	const char *graph_env = getenv("CUDAPROF_GRAPH_LIFECYCLE");
	graph_lifecycle_requested = graph_env != NULL && strcmp(graph_env,"1") == 0;
	int range_global_requested = range_env != NULL && strcmp(range_env, "cudaProfilerApi:global") == 0;
	int range_requested = range_global_requested || (range_env != NULL && strcmp(range_env, "cudaProfilerApi") == 0);
	const char *finalize_env = getenv("CUDAPROF_FINALIZE");
	int stop_requested = finalize_env != NULL && strcmp(finalize_env, "profiler-stop") == 0;
	int exit_group_requested = finalize_env != NULL && strcmp(finalize_env, "exit-group") == 0;
	/* Module capture rides the same subscription, because CUPTI allows one
	   subscriber per process and the profiler-API triggers already hold it.

	   It is off unless the reader asks for it. The journal's record kinds are
	   closed -- a consumer that meets a kind it does not know refuses the whole
	   journal, not the record -- so an agent that emitted module records by
	   default would break every cudaprof built before this kind existed, on a
	   capture that otherwise had nothing wrong with it. The component that
	   knows it can decode the kind is the one that turns it on, and cudaprof
	   capture exports it, so a user still gets modules without asking. */
	const char *modules_env = getenv("CUDAPROF_MODULES");
	modules_enabled = modules_env != NULL && strcmp(modules_env, "0") != 0 && strcmp(modules_env, "off") != 0;
	if (output_is_socket && modules_enabled) {
		const char *failure = "{\"state\":\"producer_failure\",\"error\":\"module images require file capture\"}";
		(void)write_record(KIND_FAILURE, now_ns(), failure, strlen(failure));
		atomic_store(&producer_failed, 1);
		modules_enabled = 0;
	}
	module_file_limit = env_bytes("CUDAPROF_MODULE_FILE_BYTES", module_file_limit);
	module_total_limit = env_bytes("CUDAPROF_MODULE_TOTAL_BYTES", module_total_limit);
	/* PC sampling is gated the same way and for the same two reasons: the
	   record kind is new, and the collector is not free. The period is the
	   knob that decides both how fine the profile is and whether the hardware
	   buffer survives the run. */
	const char *pcsampling_env = getenv("CUDAPROF_PCSAMPLING");
	pcsampling_requested = pcsampling_env != NULL && strcmp(pcsampling_env, "0") != 0 && strcmp(pcsampling_env, "off") != 0;
	uint64_t period = env_bytes("CUDAPROF_PCSAMPLING_PERIOD", pcsampling_period);
	if (period >= 5 && period <= 31) pcsampling_period = (uint32_t)period;
	pcsampling_hardware_bytes = env_bytes("CUDAPROF_PCSAMPLING_HARDWARE_BYTES", pcsampling_hardware_bytes);
	pcsampling_scratch_bytes = env_bytes("CUDAPROF_PCSAMPLING_SCRATCH_BYTES", pcsampling_scratch_bytes);
	uint64_t pcs_limit = env_bytes("CUDAPROF_PCSAMPLING_PCS", pcsampling_pcs);
	if (pcs_limit >= 1 && pcs_limit <= (1ull << 20)) pcsampling_pcs = (size_t)pcs_limit;
	uint64_t table_slots = env_bytes("CUDAPROF_PCSAMPLING_TABLE_SLOTS", PCSAMPLE_SLOTS);
	if (table_slots >= 1 && table_slots <= PCSAMPLE_SLOTS) pc_table_limit = (unsigned)table_slots;
	const char *no_flush_env = getenv("CUDAPROF_PCSAMPLING_NO_FLUSH");
	pcsampling_no_flush = no_flush_env != NULL && strcmp(no_flush_env, "1") == 0;
	const char *pmsampling_env = getenv("CUDAPROF_PM_SAMPLING");
	pmsampling_requested = pmsampling_env != NULL && *pmsampling_env != '\0' && strcmp(pmsampling_env, "0") != 0 && strcmp(pmsampling_env, "off") != 0 && strcmp(pmsampling_env, "false") != 0;
	int pmsampling_requested_at_start = pmsampling_requested;
	pmsampling_cupti_version = runtime_version;
	uint64_t pm_interval = env_bytes("CUDAPROF_PM_SAMPLING_INTERVAL_US", PMSAMPLE_DEFAULT_INTERVAL_US);
	if (pm_interval >= 1 && pm_interval <= 1000000ull) pmsampling_interval_us = pm_interval;
	uint64_t pm_buf_mb = env_bytes("CUDAPROF_PM_BUFFER_MB", PMSAMPLE_DEFAULT_BUFFER_MB);
	if (pm_buf_mb >= 1 && pm_buf_mb <= PMSAMPLE_MAX_BUFFER_MB) pmsampling_buffer_mb = pm_buf_mb;
	const char *pm_metrics_env = getenv("CUDAPROF_PM_METRICS");
	if (pmsampling_requested) {
		pmsampling_parse_metrics(pm_metrics_env);
		pthread_mutex_lock(&pmsampling_mu);
		pmsampling_calibrate_clock_locked();
		pthread_mutex_unlock(&pmsampling_mu);
	}
	/* cuBLASLt calls: gated for the same reason as modules, and not free --
	   the library formats a line per call. */
	const char *gemms_env = getenv("CUDAPROF_GEMMS");
	gemms_requested = gemms_env != NULL && strcmp(gemms_env, "0") != 0 && strcmp(gemms_env, "off") != 0;
	int gemms_requested_at_start = gemms_requested;
	int modules_requested = modules_enabled;
	int pcsampling_requested_at_start = pcsampling_requested;
	uint64_t depth = env_bytes("CUDAPROF_CRASH_TRACE", 0);
	crash_depth = depth > CRASH_RING ? CRASH_RING : (unsigned)depth;
	unsigned crash_requested = crash_depth;
	const char *dependency_env = getenv("CUDAPROF_DEPENDENCIES");
	dependency_requested = dependency_env != NULL && strcmp(dependency_env, "1") == 0;
	/* Kernel arguments: off unless asked for, with both bounds settable. A
	   launch bound past what CUDA accepts is held to it. */
	const char *args_env = getenv("CUDAPROF_ARGS");
	args_requested = args_env != NULL && *args_env != '\0' && strcmp(args_env, "0") != 0 && strcmp(args_env, "off") != 0;
	arg_launch_bytes = env_bytes("CUDAPROF_ARGS_LAUNCH_BYTES", arg_launch_bytes);
	if (arg_launch_bytes > ARG_LAUNCH_BYTES_MAX) arg_launch_bytes = ARG_LAUNCH_BYTES_MAX;
	arg_total_bytes = env_bytes("CUDAPROF_ARGS_TOTAL_BYTES", arg_total_bytes);
	const char *graph_mode = getenv("CUDAPROF_GRAPH_TRACE");
	graph_sample_every = env_bytes("CUDAPROF_GRAPH_NODE_SAMPLE_EVERY",
		graph_mode != NULL && strcmp(graph_mode, "node-sampled") == 0 ? 32 : 0);
	/* Zero is an explicit opt-out even when the alias supplied a default. */
	const char *sample_every = getenv("CUDAPROF_GRAPH_NODE_SAMPLE_EVERY");
	if (sample_every != NULL && strcmp(sample_every, "0") == 0) graph_sample_every = 0;
	graph_sample_window = env_bytes("CUDAPROF_GRAPH_NODE_SAMPLE_WINDOW", 4);
	if (graph_sample_every > 1 && (graph_sample_window > UINT64_MAX / graph_sample_every ||
	    range_requested || stop_requested || force_serial_kernel || ablated[ABLATE_KERNEL])) {
		record_cupti_failure("graph node sampling configuration", CUPTI_ERROR_NOT_SUPPORTED);
		atomic_store(&producer_failed, 1);
		write_handshake();
		return;
	}
	plan_configure();
	metrics_init();
	int metrics_callbacks = metrics_requested && metrics_reason[0] == '\0';
	if (graph_sample_every > 1 || metrics_callbacks || range_requested || stop_requested || modules_enabled || pcsampling_requested || pmsampling_requested || crash_depth > 0 || gemms_requested || graph_lifecycle_requested || dependency_requested || memory_policy_requested || memory_timeline_requested || sigterm_rechain || hw_trace_requested || args_requested || plan_requested || api_callbacks_requested) {
		CUptiResult sub = CUPTI_SUCCESS;
		if (!ablated[ABLATE_SUBSCRIBE] && !range_subscribed)
			sub = cuptiSubscribe(&range_subscriber, range_callback, NULL);
		if (ablated[ABLATE_SUBSCRIBE] || sub != CUPTI_SUCCESS) {
			if (!ablated[ABLATE_SUBSCRIBE]) record_cupti_failure("cuptiSubscribe(profiler API)", sub);
			if (range_requested) range_gated = RANGE_UNAVAILABLE;
			if (stop_requested) finalize_mode = FINALIZE_UNAVAILABLE;
			modules_enabled = 0;
			pcsampling_requested = 0;
			pmsampling_requested = 0;
			crash_depth = 0;
			gemms_requested = 0;
			if (hw_trace_requested && ablated[ABLATE_SUBSCRIBE]) {
				sanitize_json_str(hw_trace_fallback_reason, sizeof(hw_trace_fallback_reason), "CUPTI subscriber ablated");
			} else if (hw_trace_requested) {
				atomic_store(&hw_trace_enable_result, (int)sub);
				sanitize_json_str(hw_trace_enable_error, sizeof(hw_trace_enable_error), hw_trace_result_name(sub));
				sanitize_json_str(hw_trace_fallback_reason, sizeof(hw_trace_fallback_reason), "cuptiSubscribe failed for HW trace callbacks");
			}
		} else {
			range_subscribed = 1;
			/* Arm the 4 profiler-API range triggers first so dormant mode knows
			   whether capture-range gating succeeded before deciding whether to
			   enable high-rate driver/runtime API callbacks at startup. */
			int opens_armed = 0, closes_armed = 0;
			(void)enable_profiler_range_triggers(&opens_armed, &closes_armed);
			if (range_requested) {
				if (opens_armed > 0 && closes_armed > 0) {
					if (range_global_requested) {
						if (transport_dir[0] != '\0' &&
							snprintf(range_control_path, sizeof(range_control_path), "%s/range.control", transport_dir) < (int)sizeof(range_control_path) &&
							pthread_create(&range_controller, NULL, range_control_worker, NULL) == 0) {
							(void)pthread_detach(range_controller);
							range_control_armed = 1;
							range_gated = RANGE_GATED_GLOBAL;
						} else {
							range_gated = RANGE_UNAVAILABLE;
						}
					} else {
						range_gated = RANGE_GATED;
					}
				} else {
					range_gated = RANGE_UNAVAILABLE;
				}
			}
			if (stop_requested) finalize_mode = closes_armed > 0 ? FINALIZE_PROFILER_STOP : FINALIZE_UNAVAILABLE;
			dormant_active = is_range_gated() && !dormant_explicit_off;
			if (prepare_activity(graph_trace_layout_ok) != 0) {
				write_handshake();
				return;
			}
			if (graph_sample_every > 1 && concurrent_enabled) {
				CUptiResult launch = set_cupti_callback(1, range_subscriber, CUPTI_CB_DOMAIN_DRIVER_API,
					CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch);
				CUptiResult ptsz = set_cupti_callback(1, range_subscriber, CUPTI_CB_DOMAIN_DRIVER_API,
					CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz);
				graph_sample_armed = launch == CUPTI_SUCCESS && ptsz == CUPTI_SUCCESS;
				if (graph_sample_armed) graph_trace_mode = "node-sampled";
			}
			dormant_metrics_callbacks = metrics_callbacks;
			if (dormant_active) {
				/* Dormant (armed) mode: keep ONLY CUPTI_CB_DOMAIN_RESOURCE
				   callbacks and the 4 profiler-API triggers enabled while the
				   capture range is closed. High-rate driver/runtime API
				   callbacks are armed in set_dormant_api_callbacks(1) when the
				   range opens and disarmed immediately when it closes. */
				if (!callback_registered && !hw_trace_requested) {
					CUptiResult r = set_cupti_callback(1, range_subscriber, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_CU_INIT_FINISHED);
					if (r != CUPTI_SUCCESS) record_cupti_failure("cuptiEnableCallback(cuInit finished)", r);
				}
				if (api_callbacks_requested) api_callbacks_enabled = 1;
				if (dependency_requested) dependency_enabled = 1;
				if (graph_lifecycle_requested) {
					CUptiResult gr = enable_graph_lifecycle_resource_callbacks(range_subscriber);
					if (gr == CUPTI_SUCCESS) {
						graph_lifecycle_enabled = 1;
						graph_runtime_replay_enabled = 3;
					} else {
						record_cupti_failure("cuptiEnableCallback(graph resource)", gr);
					}
				}
				if (graph_lifecycle_enabled || annotate_graphs_requested || pmsampling_requested || modules_enabled || memory_timeline_requested) {
					enable_stream_capture_callbacks(range_subscriber);
				}
				if (crash_depth > 0) {
					install_crash_trace();
					if (!crash_installed) crash_depth = 0;
				}
				if (sigterm_rechain || pcsampling_requested || pmsampling_requested) {
					CUptiResult cr = set_cupti_callback(1, range_subscriber, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_CONTEXT_CREATED);
					if (cr != CUPTI_SUCCESS) {
						if (pcsampling_requested) {
							record_cupti_failure("cuptiEnableCallback(context created)", cr);
							pcsampling_requested = 0;
						}
						if (pmsampling_requested) {
							record_cupti_failure("cuptiEnableCallback(pm context created)", cr);
							pmsampling_requested = 0;
						}
					}
				}
				if (modules_enabled) {
					CUptiResult mr = set_cupti_callback(1, range_subscriber, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_MODULE_LOADED);
					if (mr != CUPTI_SUCCESS) {
						record_cupti_failure("cuptiEnableCallback(module loaded)", mr);
						modules_enabled = 0;
					} else if (!graph_trace_enabled) {
						CUptiResult gcr = set_cupti_callback(1, range_subscriber, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_GRAPHNODE_CREATED);
						if (gcr != CUPTI_SUCCESS) record_cupti_failure("cuptiEnableCallback(graph node create)", gcr);
						CUptiResult gr = set_cupti_callback(1, range_subscriber, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED);
						if (gr != CUPTI_SUCCESS) record_cupti_failure("cuptiEnableCallback(graph node clone)", gr);
					}
				}
				if (args_requested) {
					int queued = configure_args_queue() == 0;
					args_enabled = queued;
					if (queued) {
						CUptiResult gr = set_cupti_callback(1, range_subscriber, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED);
						if (gr != CUPTI_SUCCESS) {
							record_cupti_failure("cuptiEnableCallback(graph kernel arguments)", gr);
							graph_args_enabled = 0;
						} else {
							graph_args_enabled = 1;
						}
					}
				}
			} else {
			/* First, so a failure can disable both domains before any
			   other switch enables its own cbids in them. */
			if (api_callbacks_requested) {
				CUptiResult r = set_cupti_domain(1, range_subscriber, CUPTI_CB_DOMAIN_DRIVER_API);
				if (r == CUPTI_SUCCESS) r = set_cupti_domain(1, range_subscriber, CUPTI_CB_DOMAIN_RUNTIME_API);
				if (r == CUPTI_SUCCESS) api_callbacks_enabled = 1;
				else {
					record_cupti_failure("cuptiEnableDomain(api callbacks)", r);
					(void)set_cupti_domain(0, range_subscriber, CUPTI_CB_DOMAIN_DRIVER_API);
					(void)set_cupti_domain(0, range_subscriber, CUPTI_CB_DOMAIN_RUNTIME_API);
				}
			}
			if (sigterm_rechain) {
				(void)set_cupti_callback(1, range_subscriber, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_CONTEXT_CREATED);
			}
			if (graph_lifecycle_requested || annotate_graphs_requested || pmsampling_requested || memory_timeline_requested) {
				enable_stream_capture_callbacks(range_subscriber);
			}
			if (metrics_callbacks) {
				static const CUpti_CallbackId launches[] = {
					CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz,
					CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz,
					CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel, CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz,
				};
				for (size_t i = 0; i < sizeof(launches) / sizeof(launches[0]); i++) {
					CUptiResult r = set_cupti_callback(1, range_subscriber, CUPTI_CB_DOMAIN_DRIVER_API, launches[i]);
					if (r != CUPTI_SUCCESS) metrics_refuse_callbacks(r);
				}
				/* The sampler must not run while any stream captures; see
				   metrics_capture_callback. Without these it cannot know. */
				static const CUpti_CallbackId driver_captures[] = {
					CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture, CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture_ptsz,
					CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture_v2, CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture_v2_ptsz,
					CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCaptureToGraph, CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCaptureToGraph_ptsz,
					CUPTI_DRIVER_TRACE_CBID_cuStreamEndCapture, CUPTI_DRIVER_TRACE_CBID_cuStreamEndCapture_ptsz,
				};
				static const CUpti_CallbackId runtime_captures[] = {
					CUPTI_RUNTIME_TRACE_CBID_cudaStreamBeginCapture_v10000, CUPTI_RUNTIME_TRACE_CBID_cudaStreamBeginCapture_ptsz_v10000,
					CUPTI_RUNTIME_TRACE_CBID_cudaStreamBeginCaptureToGraph_v12030, CUPTI_RUNTIME_TRACE_CBID_cudaStreamBeginCaptureToGraph_ptsz_v12030,
					CUPTI_RUNTIME_TRACE_CBID_cudaStreamEndCapture_v10000, CUPTI_RUNTIME_TRACE_CBID_cudaStreamEndCapture_ptsz_v10000,
				};
				for (size_t i = 0; i < sizeof(driver_captures) / sizeof(driver_captures[0]); i++) {
					CUptiResult r = set_cupti_callback(1, range_subscriber, CUPTI_CB_DOMAIN_DRIVER_API, driver_captures[i]);
					if (r != CUPTI_SUCCESS) metrics_refuse_callbacks(r);
				}
				for (size_t i = 0; i < sizeof(runtime_captures) / sizeof(runtime_captures[0]); i++) {
					CUptiResult r = set_cupti_callback(1, range_subscriber, CUPTI_CB_DOMAIN_RUNTIME_API, runtime_captures[i]);
					if (r != CUPTI_SUCCESS) metrics_refuse_callbacks(r);
				}
			}
			if (memory_policy_requested) enable_memory_policy(range_subscriber);
			if (memory_timeline_requested) enable_memory_timeline(range_subscriber);
			if (dependency_requested) {
				CUptiResult dr = set_cupti_domain(1, range_subscriber, CUPTI_CB_DOMAIN_DRIVER_API);
				if (dr == CUPTI_SUCCESS) dependency_enabled = 1;
				else record_cupti_failure("cuptiEnableDomain(dependencies)", dr);
			}
			if (graph_lifecycle_requested) {
				CUptiResult gr = set_cupti_domain(1,range_subscriber,CUPTI_CB_DOMAIN_DRIVER_API);
				if (gr == CUPTI_SUCCESS) {
					graph_lifecycle_enabled=1;
					CUptiResult rr=set_cupti_callback(1,range_subscriber,CUPTI_CB_DOMAIN_RUNTIME_API,CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_v10000);
                    if (rr != CUPTI_SUCCESS) record_cupti_failure("cuptiEnableCallback(runtime graph replay)",rr);
                    else graph_runtime_replay_enabled |= 1;
                    rr=set_cupti_callback(1,range_subscriber,CUPTI_CB_DOMAIN_RUNTIME_API,CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_ptsz_v10000);
                    if (rr != CUPTI_SUCCESS) record_cupti_failure("cuptiEnableCallback(runtime graph replay ptsz)",rr);
                    else graph_runtime_replay_enabled |= 2;
                    gr=set_cupti_domain(1,range_subscriber,CUPTI_CB_DOMAIN_RESOURCE);
					if (gr != CUPTI_SUCCESS) record_cupti_failure("cuptiEnableDomain(graph resource)",gr);
				}
				else record_cupti_failure("cuptiEnableDomain(graph lifecycle)",gr);
			}
			/* Every API call rather than a chosen few: which call a target
			   died in is not known in advance. */
			if (crash_depth > 0) {
				CUptiResult dr = set_cupti_domain(1, range_subscriber, CUPTI_CB_DOMAIN_DRIVER_API);
				if (dr == CUPTI_SUCCESS) dr = set_cupti_domain(1, range_subscriber, CUPTI_CB_DOMAIN_RUNTIME_API);
				if (dr != CUPTI_SUCCESS) {
					record_cupti_failure("cuptiEnableDomain(crash trace)", dr);
					if (!api_callbacks_enabled) (void)set_cupti_domain(0, range_subscriber, CUPTI_CB_DOMAIN_DRIVER_API);
					crash_depth = 0;
				} else {
					install_crash_trace();
					if (!crash_installed) crash_depth = 0;
				}
			}
			/* The launches a cuBLASLt call makes, which join it to its
			   kernels; the same callbacks give the library a chance to be
			   found once the target loads it. */
			if (gemms_requested) {
				static const CUpti_CallbackId gemm_trace[] = {
					CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel,
					CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz,
					CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx,
					CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz,
					CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel,
					CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz,
				};
				for (size_t i = 0; i < sizeof(gemm_trace) / sizeof(gemm_trace[0]); i++) {
					CUptiResult r = set_cupti_callback(1, range_subscriber, CUPTI_CB_DOMAIN_DRIVER_API, gemm_trace[i]);
					if (r != CUPTI_SUCCESS) record_cupti_failure("cuptiEnableCallback(gemm launch)", r);
				}
			}
			if (pcsampling_requested) {
				CUptiResult cr = set_cupti_callback(1, range_subscriber, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_CONTEXT_CREATED);
				if (cr != CUPTI_SUCCESS) {
					record_cupti_failure("cuptiEnableCallback(context created)", cr);
					pcsampling_requested = 0;
				} else {
					static const struct { CUpti_CallbackDomain domain; CUpti_CallbackId cbid; } pcsampling_trace[] = {
						{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuCtxCreate},
						{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuCtxCreate_v2},
						{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuCtxCreate_v3},
						{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuCtxSetCurrent},
						{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuCtxPushCurrent},
						{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuCtxPushCurrent_v2},
						{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuDevicePrimaryCtxRetain},
						{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel},
						{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz},
						{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx},
						{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz},
						{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel},
						{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz},
						{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch},
						{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz},
						{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000},
						{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_ptsz_v7000},
						{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_v9000},
						{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_ptsz_v9000},
						{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_v11060},
						{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_ptsz_v11060},
						{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_v10000},
						{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_ptsz_v10000},
					};
					for (size_t i = 0; i < sizeof(pcsampling_trace) / sizeof(pcsampling_trace[0]); i++) {
						CUptiResult r = set_cupti_callback(1, range_subscriber, pcsampling_trace[i].domain, pcsampling_trace[i].cbid);
						if (r != CUPTI_SUCCESS) record_cupti_failure("cuptiEnableCallback(pc sampling retry)", r);
					}
				}
			}
			if (pmsampling_requested) {
				CUptiResult cr = set_cupti_callback(1, range_subscriber, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_CONTEXT_CREATED);
				if (cr != CUPTI_SUCCESS) {
					record_cupti_failure("cuptiEnableCallback(pm context created)", cr);
					pmsampling_requested = 0;
				} else {
					static const struct { CUpti_CallbackDomain domain; CUpti_CallbackId cbid; } pmsampling_trace[] = {
						{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel},
						{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz},
						{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx},
						{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz},
						{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel},
						{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz},
						{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch},
						{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz},
						{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000},
						{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_ptsz_v7000},
						{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_v9000},
						{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_ptsz_v9000},
						{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_v11060},
						{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_ptsz_v11060},
						{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_v10000},
						{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_ptsz_v10000},
					};
					for (size_t i = 0; i < sizeof(pmsampling_trace) / sizeof(pmsampling_trace[0]); i++) {
						CUptiResult r = set_cupti_callback(1, range_subscriber, pmsampling_trace[i].domain, pmsampling_trace[i].cbid);
						if (r != CUPTI_SUCCESS) record_cupti_failure("cuptiEnableCallback(pm sampling launch)", r);
					}
				}
			}
			if (modules_enabled) {
				CUptiResult mr = set_cupti_callback(1, range_subscriber, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_MODULE_LOADED);
				if (mr != CUPTI_SUCCESS) {
					record_cupti_failure("cuptiEnableCallback(module loaded)", mr);
					modules_enabled = 0;
				}
			}
			/* The chain that tells a kernel record which module it came
			   from. A refusal here costs the module id on the affected
			   records and nothing else, so each is recorded and the capture
			   continues: the consumer already says how many records named
			   no module. */
			if (modules_enabled) {
				static const CUpti_CallbackId runtime_graph_updates[] = {
					CUPTI_RUNTIME_TRACE_CBID_cudaGraphAddKernelNode_v10000,
					CUPTI_RUNTIME_TRACE_CBID_cudaGraphKernelNodeSetParams_v10000,
					CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecKernelNodeSetParams_v10010,
					CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecUpdate_v10020,
					CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecChildGraphNodeSetParams_v11010,
					CUPTI_RUNTIME_TRACE_CBID_cudaGraphNodeSetParams_v12020,
					CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecNodeSetParams_v12020,
				};
				for (size_t i = 0; i < sizeof(runtime_graph_updates)/sizeof(runtime_graph_updates[0]); i++) {
					CUptiResult r = set_cupti_callback(1, range_subscriber, CUPTI_CB_DOMAIN_RUNTIME_API, runtime_graph_updates[i]);
					if (r != CUPTI_SUCCESS) record_cupti_failure("cuptiEnableCallback(graph update)", r);
				}
				if (!graph_trace_enabled) {
					CUptiResult gcr = set_cupti_callback(1, range_subscriber, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_GRAPHNODE_CREATED);
					if (gcr != CUPTI_SUCCESS) record_cupti_failure("cuptiEnableCallback(graph node create)", gcr);
					CUptiResult gr = set_cupti_callback(1, range_subscriber, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED);
					if (gr != CUPTI_SUCCESS) record_cupti_failure("cuptiEnableCallback(graph node clone)", gr);
				}
				static const struct { CUpti_CallbackDomain domain; CUpti_CallbackId cbid; } module_trace[] = {
					{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphAddKernelNode},
					{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphAddKernelNode_v2},
					{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphKernelNodeSetParams},
					{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphKernelNodeSetParams_v2},
					{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphExecKernelNodeSetParams},
					{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphExecKernelNodeSetParams_v2},
					{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphNodeSetParams},
					{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphExecNodeSetParams},
					{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphExecChildGraphNodeSetParams},
					{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphExecUpdate},
					{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphExecUpdate_v2},

					{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuModuleLoad},
					{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuModuleLoadData},
					{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuModuleLoadDataEx},
					{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuModuleLoadFatBinary},
					{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuModuleGetFunction},
					{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLibraryLoadData},
					{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLibraryLoadFromFile},
					{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLibraryGetKernel},
					{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuKernelGetFunction},
					{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel},
					{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz},
					{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx},
					{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz},
					{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel},
					{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz},
					{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000},
					{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_ptsz_v7000},
					{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_v9000},
					{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_ptsz_v9000},
					{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_v11060},
					{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_ptsz_v11060},
				};
				for (size_t i = 0; i < sizeof(module_trace) / sizeof(module_trace[0]); i++) {
					CUptiResult r = set_cupti_callback(1, range_subscriber, module_trace[i].domain, module_trace[i].cbid);
					if (r != CUPTI_SUCCESS) record_cupti_failure("cuptiEnableCallback(module attribution)", r);
				}
			}
			/* Every launch call that takes kernelParams, extra or a runtime
			   args array, and the runtime launches' exits, which close the
			   window in which the runtime's own driver launch is ignored. A
			   launch call that cannot be armed would be missing from every
			   capture without a trace, so capture runs only with all of them. */
			if (!args_requested) plan_enabled = plan_arm(range_subscriber, 0);
			if (args_requested) {
				static const struct { CUpti_CallbackDomain domain; CUpti_CallbackId cbid; } arg_trace[] = {
					{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel},
					{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz},
					{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx},
					{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz},
					{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel},
					{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz},
					{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000},
					{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_ptsz_v7000},
					{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_v9000},
					{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_ptsz_v9000},
					{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_v11060},
					{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_ptsz_v11060},
				};
				int queued = configure_args_queue() == 0, armed = queued;
				for (size_t i = 0; queued && i < sizeof(arg_trace) / sizeof(arg_trace[0]); i++) {
					CUptiResult r = set_cupti_callback(1, range_subscriber, arg_trace[i].domain, arg_trace[i].cbid);
					if (r != CUPTI_SUCCESS) { record_cupti_failure("cuptiEnableCallback(kernel arguments)", r); armed = 0; }
				}
				args_enabled = armed;
				plan_enabled = plan_arm(range_subscriber, args_enabled);
				/* A graph's kernel nodes, under the same switch. Without
				   all of these a replayed kernel could take a snapshot an
				   update had replaced, so the agent then records none, and
				   says so in its capability record. */
				static const struct { CUpti_CallbackDomain domain; CUpti_CallbackId cbid; } graph_trace[] = {
					{CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED},
					{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiate},
					{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiate_v2},
					{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithFlags},
					{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithParams},
					{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithParams_ptsz},
					{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphExecDestroy},
					{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphExecKernelNodeSetParams},
					{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphExecKernelNodeSetParams_v2},
					{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphExecNodeSetParams},
					{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphExecUpdate},
					{CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphExecUpdate_v2},
					{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiate_v10000},
					{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiate_v12000},
					{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiateWithFlags_v11040},
					{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiateWithParams_v12000},
					{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiateWithParams_ptsz_v12000},
					{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecDestroy_v10000},
					{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecKernelNodeSetParams_v10010},
					{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecNodeSetParams_v12020},
					{CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecUpdate_v10020},
				};
				int graph_armed = armed;
				for (size_t i = 0; armed && i < sizeof(graph_trace) / sizeof(graph_trace[0]); i++) {
					CUptiResult r = set_cupti_callback(1, range_subscriber, graph_trace[i].domain, graph_trace[i].cbid);
					if (r != CUPTI_SUCCESS) { record_cupti_failure("cuptiEnableCallback(graph kernel arguments)", r); graph_armed = 0; }
				}
				graph_args_enabled = graph_armed;
			}
			} /* !dormant_active */
			if (is_range_gated()) (void)set_activity_collection(0);
			else if (graph_sample_every <= 1 && finalize_mode != FINALIZE_PROFILER_STOP && !modules_enabled && !pcsampling_requested && !pmsampling_requested && crash_depth == 0 && !gemms_requested && !graph_lifecycle_enabled && !dependency_enabled && !memory_policy_enabled && !memory_timeline_enabled && !sigterm_rechain && !hw_trace_requested && !args_enabled && !api_callbacks_enabled) {
				(void)cuptiUnsubscribe(range_subscriber);
				range_subscribed = 0;
			}
		}
	}
	if (graph_sample_every > 1 && !graph_sample_armed) {
		record_cupti_failure("graph node sampling requires concurrent activity and graph launch callbacks", CUPTI_ERROR_NOT_SUPPORTED);
		atomic_store(&producer_failed, 1);
		write_handshake();
		return;
	}
	if (!range_subscribed && !activity_init_attempted && prepare_activity(graph_trace_layout_ok) != 0) {
		write_handshake();
		return;
	}
	if (!is_range_gated()) atomic_store(&collecting, 1);
	gemm_probe();
	configure_host_sampler();
	/* An interval flush is the last resort for a target that cooperates with
	   nothing: it neither fills a CUPTI buffer nor reaches a trigger, so
	   without one its records are still inside CUPTI when the process ends.
	   Default off, because a flush the run does not need costs CUPTI callback
	   latency on the target's own threads for nothing. The thread starts here,
	   after every kind that can deliver a record has been enabled. */
	/* The request watcher, off unless the controller names a file; "0" is
	   off too, which is how a launcher pins it. Created here so the
	   capability record below can say whether it exists; it does nothing
	   until journal_ready. */
	const char *request_env = getenv("CUDAPROF_FINALIZE_REQUEST");
	if (request_env != NULL && *request_env != '\0' && strcmp(request_env, "0") != 0) {
		if (strlen(request_env) < sizeof(finalize_request_path)) {
			memcpy(finalize_request_path, request_env, strlen(request_env) + 1);
			if (pthread_create(&finalize_requester, NULL, finalize_request_worker, NULL) == 0) {
				(void)pthread_detach(finalize_requester);
				finalize_request_armed = 1;
			}
		}
		if (!finalize_request_armed) {
			const char *failure = "{\"state\":\"producer_failure\",\"error\":\"finalize request watcher could not be started\"}";
			(void)write_record(KIND_FAILURE, now_ns(), failure, strlen(failure));
		}
	}
	const char *flush_env = getenv("CUDAPROF_FLUSH_INTERVAL_MS");
	if (flush_env != NULL) {
		char *end = NULL;
		long ms = strtol(flush_env, &end, 10);
		if (end != flush_env && *end == '\0' && ms > 0) flush_interval_ms = ms;
	}
	if (flush_interval_ms > 0) {
		if (pthread_create(&flusher, NULL, overhead_counters_enabled ? overhead_flush_worker : flush_worker, NULL) == 0) {
			flush_started = 1;
		} else {
			/* The capture still runs; it just holds its records until a
			   trigger. Reporting zero here is what keeps the capability record
			   a statement about this process rather than about the request. */
			flush_interval_ms = 0;
			const char *failure = "{\"state\":\"producer_failure\",\"error\":\"flush thread creation failed\"}";
			(void)write_record(KIND_FAILURE, now_ns(), failure, strlen(failure));
		}
	}
	/* Window records, off by default for the flusher's reason: a thread the
	   run did not ask for. The capability record states the period in force. */
	const char *window_env = getenv("CUDAPROF_WINDOW_MS");
	if (output_is_socket) window_ms = 1000;
	if (window_env != NULL) {
		char *end = NULL;
		long ms = strtol(window_env, &end, 10);
		if (end != window_env && *end == '\0' && ms > 0) window_ms = ms;
	}
	if (window_ms > 0) {
		window_start_ns = now_ns();
		if (pthread_create(&windower, NULL, window_worker, NULL) == 0) {
			window_started = 1;
		} else {
			window_ms = 0;
			const char *failure = "{\"state\":\"producer_failure\",\"error\":\"window thread creation failed\"}";
			(void)write_record(KIND_FAILURE, now_ns(), failure, strlen(failure));
		}
	}
	/* Last, so the capture is collecting before the target's exits are held
	   for it. */
	if (exit_group_requested) {
		const char *failed = install_exit_group();
		if (failed == NULL) {
			finalize_mode = FINALIZE_EXIT_GROUP;
		} else {
			finalize_mode = FINALIZE_UNAVAILABLE;
			char failure[256];
			int n = snprintf(failure, sizeof(failure), "{\"state\":\"producer_failure\",\"error\":\"exit-group finalize: %s: %s\"}", failed, strerror(errno));
			if (n > 0 && (size_t)n < sizeof(failure)) (void)write_record(KIND_FAILURE, now_ns(), failure, (size_t)n);
		}
	}
	int capability_len = snprintf(capability, sizeof(capability), "{\"kind\":\"capability\",\"activity\":true,\"activity_init_deferred\":%s,\"api_records\":%s,\"api_record_mode\":\"%s\",\"api_referenced_cbids\":{\"runtime\":%u,\"driver\":%u},\"driver_api\":%s,\"runtime_api\":%s,\"external_correlation\":%s,\"nvtx_markers\":%s,\"nvtx_injection\":\"%s\",\"capture_range\":\"%s\",\"compile_cupti\":%d,\"runtime_cupti\":%u,%s\"layout_check\":\"%s\",\"kernel_mode\":\"%s\",\"kernel_layout\":\"%s\",\"memcpy_layout\":\"Memcpy6\",\"memcpy2\":%s,\"memsets\":%s,\"memsets_requested\":%s,\"overheads\":%s,\"graph_traces\":%s,\"graph_trace_mode\":\"%s\",\"graph_lifecycle\":\"%s\",\"graph_lifecycle_coverage\":\"driver_partial\",\"graph_runtime_replay\":%s,\"synchronization\":%s,\"clocks_unified\":%s,\"cupti_clock\":\"%s\",\"device_active_note\":true,\"sigterm_finalize\":%s,\"finalize\":\"%s\",\"finalize_request\":%s,\"flush_interval_ms\":%ld,\"window_ms\":%ld,\"launch_slot_capacity\":%u,\"atfork_guard\":%s,\"buffer_bytes\":%u,\"buffer_count\":%d,\"drain_batch\":%d,\"queue_capacity\":%zu,\"admit_wait_nanos\":%ld,\"host_sample\":\"%s\",\"host_sample_hz\":%d,\"host_sample_root\":\"%s\",\"host_sample_root_override\":%s,\"clock_ticks_per_second\":%ld,\"modules\":\"%s\",\"module_file_bytes\":%" PRIu64 ",\"module_total_bytes\":%" PRIu64 ",\"pc_sampling\":\"%s\",\"pc_sampling_period\":%u,\"pm_sampling\":\"%s\",\"pm_sampling_interval_us\":%" PRIu64 ",\"crash_trace\":\"%s\",\"crash_trace_depth\":%u,\"gemms\":\"%s\",\"hw_trace_requested\":%s,\"library\":\"%s\"}", dormant_active ? "true" : "false", api_requested ? "true" : "false", api_record_mode_name(), api_referenced_count[API_RUNTIME], api_referenced_count[API_DRIVER], driver_enabled ? "true" : "false", (api_requested && runtime_enabled) ? "true" : "false", external_enabled ? "true" : "false", marker_enabled ? "true" : "false", nvtx_injection_state(), range_gated == RANGE_GATED_GLOBAL ? "cudaProfilerApi:global" : range_gated == RANGE_GATED ? "cudaProfilerApi" : range_gated == RANGE_UNAVAILABLE ? "requested_unavailable" : "none", CUPTI_API_VERSION, runtime_version, agent_revision_field, layout_check, kernel_mode, CUDAPROF_KERNEL_LAYOUT, memcpy2_enabled ? "true" : "false", memset_enabled ? "true" : "false", memset_requested ? "true" : "false", overhead_enabled ? "true" : "false", graph_trace_enabled ? "true" : "false", graph_trace_mode, graph_lifecycle_enabled ? "collected" : graph_lifecycle_requested ? "requested_unavailable" : "off", (graph_runtime_replay_enabled == 3 && !ablated[ABLATE_RUNTIME_CB]) ? "true" : "false", sync_enabled ? "true" : "false", clock_state == AGENT_CLOCK_UNIFIED ? "true" : "false", clock_state == AGENT_CLOCK_UNIFIED ? "monotonic" : ablated[ABLATE_CLOCK_UNIFY] ? "platform_default_callback_ablated" : clock_state == AGENT_CLOCK_REFUSED ? "platform_default_callback_refused" : "platform_default_callback_unsupported", sigterm_installed ? "true" : "false", finalize_mode == FINALIZE_PROFILER_STOP ? "profiler-stop" : finalize_mode == FINALIZE_EXIT_GROUP ? "exit-group" : finalize_mode == FINALIZE_UNAVAILABLE ? "requested_unavailable" : "exit", finalize_request_armed ? "true" : "false", flush_interval_ms, window_ms, (unsigned)LAUNCH_SLOTS, atfork_guard ? "true" : "false", (unsigned)BUFFER_BYTES, buffer_count, DRAIN_BATCH, pending_capacity, (long)ADMIT_WAIT_NANOS, host_sample_disposition, host_sample_hz, host_sample_root, host_sample_root_override ? "true" : "false", host_sample_clk_tck, modules_enabled ? "collected" : modules_requested ? "requested_unavailable" : "off", module_file_limit, module_total_limit, pcsampling_requested ? "requested" : pcsampling_requested_at_start ? "requested_unavailable" : "off", pcsampling_period, pmsampling_requested ? "requested" : pmsampling_requested_at_start ? "requested_unavailable" : "off", pmsampling_interval_us, crash_depth > 0 ? "armed" : crash_requested > 0 ? "requested_unavailable" : "off", crash_depth, gemms_requested ? "requested" : gemms_requested_at_start ? "requested_unavailable" : "off", hw_trace_requested ? "true" : "false", cupti_library_path());
	(void)write_record(KIND_BOOTSTRAP, now_ns(), bootstrap, strlen(bootstrap));
	capability_len = append_memory_capability(capability, sizeof(capability), capability_len);
	capability_len = append_dependency_capability(capability, sizeof(capability), capability_len);
	capability_len = append_args_capability(capability, sizeof(capability), capability_len);
	capability_len = append_diag_capability(capability, sizeof(capability), capability_len);
	capability_len = append_api_callback_capability(capability, sizeof(capability), capability_len);
	capability_len = append_dormant_capability(capability, sizeof(capability), capability_len);
	capability_len = append_ablation_capability(capability, sizeof(capability), capability_len);
	int capability_written = 0;
	if (capability_len > 0 && (size_t)capability_len < sizeof(capability))
		capability_written = write_record(KIND_CAPABILITY, now_ns(), capability, (size_t)capability_len) == 0;
	else {
		/* Say so. Without this the capture fails several records later, in
		   words that describe the wrong record: the reader refuses an activity
		   for arriving before a capability that was never written. snprintf
		   returns the length it WANTED, so the message can name the size the
		   record needs rather than leaving it to be guessed. */
		char failure[256];
		int fn = capability_len < 0
			? snprintf(failure, sizeof(failure), "{\"state\":\"producer_failure\",\"error\":\"capability record could not be formatted\"}")
			: snprintf(failure, sizeof(failure), "{\"state\":\"producer_failure\",\"error\":\"capability record needs %d bytes, buffer holds %zu\"}", capability_len + 1, sizeof(capability));
		if (fn > 0 && (size_t)fn < sizeof(failure)) (void)write_record(KIND_FAILURE, now_ns(), failure, (size_t)fn);
	}
	/* The sampler starts here and nowhere earlier. A consumer rejects any
	   record that arrives before bootstrap and capability, and both of those
	   took their sequence numbers under the journal lock above, so a sampler
	   created after this point cannot get ahead of them. Starting it at
	   configure time instead would make the ordering a question of thread
	   scheduling, and the failure would be a rejected capture rather than a
	   missing sample. */
	if (capability_written) {
		atomic_store(&journal_ready, 1);
		if (atomic_load(&device_active)) publish_device_active();
		start_host_sampler();
	}
	write_handshake();
}

/* Finalization may be triggered by the ELF destructor, by atexit, by the
   terminator thread after SIGTERM, by a capture-range stop under
   CUDAPROF_FINALIZE=profiler-stop, or by a host program calling
   cudaprof_finalize. Exactly one caller runs the ordered sequence and names
   itself in the finalized record; the others wait for it to publish that
   record, so the process cannot exit over a half-written journal.

   in_range_callback says the caller is range_callback, which reaches here from
   inside a callback the range subscriber is dispatching. */
static void cudaprof_cupti_finalize(const char *trigger, int in_range_callback) {
	if (!initialized || journal_fd < 0) return;
	int expected = 0;
	if (!atomic_compare_exchange_strong(&finalize_started, &expected, 1)) {
		for (int i = 0; i < 10000 && !atomic_load(&finalize_done); i++) { struct timespec ts = {0, 1000000}; nanosleep(&ts, NULL); }
		return;
	}
	finalize_trigger = trigger;
	if (graph_sample_armed) {
		pthread_mutex_lock(&graph_sample_mu);
		pthread_mutex_unlock(&graph_sample_mu);
	}
	/* No new range transitions can enter after finalize_started. Wait for
	   one already in progress before inspecting lazily initialized kinds. */
	if (range_gated == RANGE_GATED || range_gated == RANGE_GATED_GLOBAL) {
		pthread_mutex_t *mu = range_gated == RANGE_GATED ? &local_range_mu : &range_control_mu;
		pthread_mutex_lock(mu);
		pthread_mutex_unlock(mu);
	}
	/* Before any of the sequence below, so that from here on this thread is
	   the only one inside CUPTI, and while the drain is still running to take
	   whatever a flush in flight is delivering. */
	stop_flush_worker();
	/* Joined here for the same reason: from this point this thread is the
	   only one inside CUPTI. */
	stop_pcsampling_worker();
	stop_pmsampling_worker();
	int flush_error = 0;
	if (callback_registered && (concurrent_enabled || legacy_enabled || memcpy_enabled || memcpy2_enabled || memset_enabled || overhead_enabled || graph_trace_enabled || sync_enabled || external_enabled || marker_enabled || runtime_enabled || driver_enabled)) {
		hw_trace_drain_before_forced_flush();
		if (flush_all(1) != CUPTI_SUCCESS) flush_error = 1;
		/* A gated run whose range is still open is disabled here exactly as an
		   ungated one is; a gated run already closed disables nothing, which
		   CUPTI accepts and which set_activity_collection reports as zero
		   failures because it skips kinds that were never enabled. */
		if (set_activity_collection_mode(0, 1) != 0) flush_error = 1;
		/* Unsubscribing from inside a callback that this subscriber is
		   dispatching asks CUPTI to retire a callback that has not returned,
		   so a finalize on the stop edge leaves the subscription in place. It
		   is inert either way: shutdown_started is stored below and
		   range_callback tests it before it touches anything. Disabling the
		   activity kinds from inside the same callback is already how a gated
		   stop closes its range, so only the unsubscribe waits. */
		if (range_subscribed && !in_range_callback) {
			if (cuptiUnsubscribe(range_subscriber) != CUPTI_SUCCESS) flush_error = 1;
			range_subscribed = 0;
		}
		atomic_store(&shutdown_started, 1);
		/* Disabling may release another CUPTI buffer; drain it before the
		 * callback quiescence check. */
		if (flush_all(1) != CUPTI_SUCCESS) flush_error = 1;
	}
	atomic_store(&shutdown_started, 1);
	if (range_subscribed && !in_range_callback) {
		if (cuptiUnsubscribe(range_subscriber) != CUPTI_SUCCESS) flush_error = 1;
		range_subscribed = 0;
	}
	/* A begin capture waiting for a sample whose exit callback will not
	   come now goes on. */
	metrics_capture_wake();
	for (int i = 0; i < 1000 && (atomic_load(&callback_active) != 0 || buffers_in_use()); i++) { struct timespec ts = {0, 1000000}; nanosleep(&ts, NULL); }
	if (atomic_load(&callback_active) != 0 || buffers_in_use()) flush_error = 1;
	atomic_store(&callbacks_closed, 1);
	for (int i = 0; i < 1000 && (atomic_load(&callback_active) != 0 || buffers_in_use()); i++) { struct timespec ts = {0, 1000000}; nanosleep(&ts, NULL); }
	if (atomic_load(&callback_active) != 0 || buffers_in_use()) flush_error = 1;
	if (flush_error) atomic_store(&producer_failed, 1);
	/* From here this thread's records wait for ring space as a callback's
	   did during the run. Before this, the final api_calls set and the PC
	   sampling table were dropped whenever the last CUPTI buffer had just
	   filled the ring: on GB10 one api_calls record of 294,931 offered, in
	   one capture of 24, turned an otherwise complete run into a failure. */
	finalize_writer = 1;
	plan_close();
	stop_host_sampler();
	/* After every callback has left: this stops the range profiler and
	   writes the counter images beside the journal. */
	metrics_finish();
	/* Before the ring is closed: the folded table is written as ordinary
	   records and needs the drain to still be taking them. */
	flush_pcsampling();
	flush_pmsampling();
	/* The final window, after every callback has left, so its totals are the
	   finalized record's. */
	if (window_ms > 0) { stop_window_worker(); emit_window(1); }
	emit_api_calls(1);
	/* Last of the ring's writers, so its final records hold every span
	   noted until now. */
	stop_diag_worker();
	diag_emit(1);
	overhead_mutex_lock(&pending_mu, OH_PENDING); worker_stop = 1; pthread_cond_signal(&pending_cond); pthread_cond_broadcast(&pending_space_cond); pthread_mutex_unlock(&pending_mu);
	if (pthread_join(worker, NULL) != 0) atomic_store(&producer_failed, 1);
	hw_trace_settle_before_finalize();
	char hw_trace_json[768];
	hw_trace_json[0] = '\0';
	if (hw_trace_requested) {
		pthread_mutex_lock(&hw_trace_mu);
		(void)snprintf(hw_trace_json, sizeof(hw_trace_json),
			",\"hw_trace\":{\"requested\":true,\"active\":%s,\"method\":\"%s\",\"enable_result\":%d,\"enable_error\":\"%s\",\"fallback_reason\":\"%s\",\"buffer_mb\":%zu,\"buffer_mb_requested\":%zu,\"buffer_set_result\":%d,\"zero_ts_kernels\":%d}",
			atomic_load(&hw_trace_active) ? "true" : "false",
			hw_trace_method,
			atomic_load(&hw_trace_enable_result),
			hw_trace_enable_error,
			hw_trace_fallback_reason,
			hw_trace_buffer_mb_active,
			hw_trace_buffer_mb_requested,
			hw_trace_buffer_set_result,
			atomic_load(&hw_trace_zero_ts_kernels));
		pthread_mutex_unlock(&hw_trace_mu);
	}
	char payload[MAX_PAYLOAD];
	char resolution[512];
	format_resolution(resolution, sizeof(resolution));
	char sample_json[256] = "";
	if (graph_sample_armed) {
		pthread_mutex_lock(&graph_sample_mu);
		(void)snprintf(sample_json, sizeof(sample_json),
			",\"graph_node_sampling\":{\"sample_every\":%" PRIu64
			",\"sample_window\":%" PRIu64 ",\"total_launches\":%" PRIu64 "}",
			graph_sample_every, graph_sample_window,
			atomic_load_explicit(&graph_sample_launches, memory_order_relaxed));
		pthread_mutex_unlock(&graph_sample_mu);
	}
	char graph_modules_json[384] = "";
	if (modules_enabled) {
		pthread_mutex_lock(&handle_mu);
		(void)snprintf(graph_modules_json, sizeof(graph_modules_json),
			",\"graph_modules\":{\"matched\":%" PRIu64 ",\"unbound\":%" PRIu64 ",\"missing\":%" PRIu64 ",\"table_full\":%" PRIu64 "}",
			graph_module_matched, graph_module_unbound, graph_module_missing, graph_module_full);
		pthread_mutex_unlock(&handle_mu);
	}
	char pool[256];
	format_buffer_pool(pool, sizeof(pool));
	char args[2048];
	format_args(args, sizeof(args));
	char diag[1024];
	format_diag(diag, sizeof(diag));
	char callbacks[512];
	format_api_callbacks(callbacks, sizeof(callbacks));
	char gemm_lib_json[256];
	sanitize_json_str(gemm_lib_json, sizeof gemm_lib_json, gemm_library);
	const char *state = atomic_load(&producer_failed) ? "producer_failure" : (atomic_load(&activity_count) ? "collected" : "initialized_no_activity");
	int n = snprintf(payload, sizeof(payload), "{\"state\":\"%s\",\"trigger\":\"%s\",\"activity\":%" PRIu64 ",\"dropped\":%" PRIu64 ",\"native_dropped\":%" PRIu64 ",\"queue_dropped\":%" PRIu64 ",\"queue_oversize_dropped\":%" PRIu64 ",\"queue_contention_dropped\":%" PRIu64 ",\"queue_capacity_dropped\":%" PRIu64 ",\"offered\":%" PRIu64 ",\"retained\":%" PRIu64 ",\"backpressure_waits\":%" PRIu64 ",\"backpressure_nanos\":%" PRIu64 ",\"backpressure_max_nanos\":%" PRIu64 ",\"drain_batches\":%" PRIu64 ",\"drain_max_batch\":%" PRIu64 ",\"drain_write_nanos\":%" PRIu64 ",\"drain_write_max_nanos\":%" PRIu64 ",\"callbacks\":%" PRIu64 ",\"callback_nanos\":%" PRIu64 ",\"callback_max_nanos\":%" PRIu64 ",\"flushes\":%" PRIu64 ",\"flush_nanos\":%" PRIu64 ",\"flush_max_nanos\":%" PRIu64 ",\"by_kind\":{\"activity\":{\"offered\":%" PRIu64 ",\"retained\":%" PRIu64 ",\"dropped\":%" PRIu64 "},\"api\":{\"offered\":%" PRIu64 ",\"retained\":%" PRIu64 ",\"dropped\":%" PRIu64 "},\"external\":{\"offered\":%" PRIu64 ",\"retained\":%" PRIu64 ",\"dropped\":%" PRIu64 "},\"failure\":{\"offered\":%" PRIu64 ",\"retained\":%" PRIu64 ",\"dropped\":%" PRIu64 "},\"host\":{\"offered\":%" PRIu64 ",\"retained\":%" PRIu64 ",\"dropped\":%" PRIu64 "},\"module\":{\"offered\":%" PRIu64 ",\"retained\":%" PRIu64 ",\"dropped\":%" PRIu64 "},\"pcsample\":{\"offered\":%" PRIu64 ",\"retained\":%" PRIu64 ",\"dropped\":%" PRIu64 "},\"gemm\":{\"offered\":%" PRIu64 ",\"retained\":%" PRIu64 ",\"dropped\":%" PRIu64 "},\"window\":{\"offered\":%" PRIu64 ",\"retained\":%" PRIu64 ",\"dropped\":%" PRIu64 "},\"api_calls\":{\"offered\":%" PRIu64 ",\"retained\":%" PRIu64 ",\"dropped\":%" PRIu64 "},\"args\":{\"offered\":%" PRIu64 ",\"retained\":%" PRIu64 ",\"dropped\":%" PRIu64 "},\"diag\":{\"offered\":%" PRIu64 ",\"retained\":%" PRIu64 ",\"dropped\":%" PRIu64 "},\"api_callback\":{\"offered\":%" PRIu64 ",\"retained\":%" PRIu64 ",\"dropped\":%" PRIu64 "},\"pmsample\":{\"offered\":%" PRIu64 ",\"retained\":%" PRIu64 ",\"dropped\":%" PRIu64 "}},\"api_calls\":{\"mode\":\"%s\",\"runtime\":%" PRIu64 ",\"driver\":%" PRIu64 "},\"launch_slots\":{\"capacity\":%u,\"launches\":%" PRIu64 ",\"hits\":%" PRIu64 ",\"overwritten\":%" PRIu64 ",\"unfilled\":%" PRIu64 ",\"exit_misses\":%" PRIu64 "},\"windows\":%" PRIu64 ",\"modules_written\":%u,\"modules_omitted\":%u,\"module_bytes\":%" PRIu64 ",\"module_seen_max\":%u,\"modules_unchecked\":%u,\"module_resolution\":%s,\"buffer_pool\":%s,\"args\":%s,\"diag\":%s,\"api_callbacks\":%s,\"host_samples\":%" PRIu64 ",\"host_sample_records\":%" PRIu64 ",\"gemm_calls\":%" PRIu64 ",\"gemm_launches\":%" PRIu64 ",\"gemm_oversize\":%" PRIu64 ",\"gemm_library\":\"%s\"%s%s%s}", state, finalize_trigger, atomic_load(&activity_count), atomic_load(&dropped_count), atomic_load(&native_dropped_count), atomic_load(&queue_dropped_count), atomic_load(&queue_oversize_dropped), atomic_load(&queue_contention_dropped), atomic_load(&queue_capacity_dropped), atomic_load(&offered_count), atomic_load(&drain_records), atomic_load(&queue_backpressure_waits), atomic_load(&queue_backpressure_nanos), atomic_load(&queue_backpressure_max_nanos), atomic_load(&drain_batches), atomic_load(&drain_max_batch), atomic_load(&drain_write_nanos), atomic_load(&drain_write_max_nanos), atomic_load(&callback_count), atomic_load(&callback_total_nanos), atomic_load(&callback_max_nanos), atomic_load(&flush_count), atomic_load(&flush_total_nanos), atomic_load(&flush_max_nanos),
		atomic_load(&offered_by_kind[KIND_ACTIVITY]), atomic_load(&retained_by_kind[KIND_ACTIVITY]), atomic_load(&dropped_by_kind[KIND_ACTIVITY]),
		atomic_load(&offered_by_kind[KIND_API]), atomic_load(&retained_by_kind[KIND_API]), atomic_load(&dropped_by_kind[KIND_API]),
		atomic_load(&offered_by_kind[KIND_EXTERNAL]), atomic_load(&retained_by_kind[KIND_EXTERNAL]), atomic_load(&dropped_by_kind[KIND_EXTERNAL]),
		atomic_load(&offered_by_kind[KIND_FAILURE]), atomic_load(&retained_by_kind[KIND_FAILURE]), atomic_load(&dropped_by_kind[KIND_FAILURE]),
		atomic_load(&offered_by_kind[KIND_HOST]), atomic_load(&retained_by_kind[KIND_HOST]), atomic_load(&dropped_by_kind[KIND_HOST]),
		atomic_load(&offered_by_kind[KIND_MODULE]), atomic_load(&retained_by_kind[KIND_MODULE]), atomic_load(&dropped_by_kind[KIND_MODULE]),
		atomic_load(&offered_by_kind[KIND_PCSAMPLE]), atomic_load(&retained_by_kind[KIND_PCSAMPLE]), atomic_load(&dropped_by_kind[KIND_PCSAMPLE]),
		atomic_load(&offered_by_kind[KIND_GEMM]), atomic_load(&retained_by_kind[KIND_GEMM]), atomic_load(&dropped_by_kind[KIND_GEMM]),
		atomic_load(&offered_by_kind[KIND_WINDOW]), atomic_load(&retained_by_kind[KIND_WINDOW]), atomic_load(&dropped_by_kind[KIND_WINDOW]),
		atomic_load(&offered_by_kind[KIND_API_CALLS]), atomic_load(&retained_by_kind[KIND_API_CALLS]), atomic_load(&dropped_by_kind[KIND_API_CALLS]),
		atomic_load(&offered_by_kind[KIND_ARGS]), atomic_load(&retained_by_kind[KIND_ARGS]), atomic_load(&dropped_by_kind[KIND_ARGS]),
		atomic_load(&offered_by_kind[KIND_DIAG]), atomic_load(&retained_by_kind[KIND_DIAG]), atomic_load(&dropped_by_kind[KIND_DIAG]),
		atomic_load(&offered_by_kind[KIND_API_CALLBACK]), atomic_load(&retained_by_kind[KIND_API_CALLBACK]), atomic_load(&dropped_by_kind[KIND_API_CALLBACK]),
		atomic_load(&offered_by_kind[KIND_PMSAMPLE]), atomic_load(&retained_by_kind[KIND_PMSAMPLE]), atomic_load(&dropped_by_kind[KIND_PMSAMPLE]),
		api_record_mode_name(), atomic_load(&api_unreferenced[API_RUNTIME]), atomic_load(&api_unreferenced[API_DRIVER]),
		(unsigned)LAUNCH_SLOTS, atomic_load(&launch_slot_launches), atomic_load(&launch_slot_hits), atomic_load(&launch_slot_overwritten),
		atomic_load(&launch_slot_unfilled), atomic_load(&launch_slot_exit_misses), window_seq,
		module_seq - module_omitted, module_omitted, module_total_bytes, (unsigned)MODULE_SEEN_MAX, module_unchecked, resolution, pool, args, diag, callbacks,
		atomic_load(&host_samples_taken), atomic_load(&host_sample_records),
		atomic_load(&gemm_calls), atomic_load(&gemm_launches), atomic_load(&gemm_oversize), gemm_lib_json, hw_trace_json, graph_modules_json, sample_json);
	/* Publish the sidecar before the finalized frame makes the capture
	   eligible for packaging. The drain and periodic flushers have joined. */
	dump_overhead_counters();
	if (n < 0 || (size_t)n >= sizeof(payload)) {
		/* The full frame does not fit. Emit a minimal one so the capture is
		   still marked finalized rather than silently omitted. */
		atomic_store(&producer_failed, 1);
		n = snprintf(payload, sizeof(payload), "{\"state\":\"producer_failure\",\"trigger\":\"%s\",\"activity\":%" PRIu64 ",\"dropped\":%" PRIu64 ",\"truncated\":true}", finalize_trigger, atomic_load(&activity_count), atomic_load(&dropped_count));
	}
	if (n < 0 || (size_t)n >= sizeof(payload) || write_record(KIND_FINALIZED, now_ns(), payload, (size_t)n) != 0) atomic_store(&producer_failed, 1);
	if (!output_is_socket && fsync(journal_fd) != 0) atomic_store(&producer_failed, 1);
	if (close(journal_fd) != 0) atomic_store(&producer_failed, 1);
	journal_fd = -1;
	publish_finalize_done();
	atomic_store(&finalize_done, 1);
}

__attribute__((destructor)) static void cudaprof_cupti_fini(void) { cudaprof_cupti_finalize("exit", 0); }

/* cudaprof_finalize is the route a target takes for itself, and it exists
   because the other three are all reachable only through libc.

   The ELF destructor and atexit both run from libc's exit(3), and the SIGTERM
   terminator needs a signal nobody sends. A runtime that issues the exit_group
   syscall directly reaches none of them: Go does exactly this -- runtime.exit
   is SYS_exit_group in sys_linux_arm64.s, no libc on the path -- and a runtime
   that installs its own SIGTERM disposition after this agent's constructor has
   run has taken the third route away as well. Such a target exits 0, reports
   its own work as done, and leaves a journal with no finalized record and no
   activity, because CUPTI's buffers are flushed at finalize and die with the
   process.

   Interposing exit(3) would not help: the syscall is issued without it. So the
   target has to ask, and this is what it asks. Idempotent by the same
   compare-and-swap as every other route, so calling it and then exiting
   normally finalizes once. It returns only once the finalized record is on
   disk, whether this call ran the sequence or found another trigger already
   running it, so a caller that returns from this and then calls exit_group
   loses nothing. It reports no CUptiResult because what it finalizes is the
   journal, not a CUPTI operation: 0 means the capture is finalized, -1 that
   this process has no initialized agent to finalize -- an unconfigured run,
   or a forked child, which owns none of what it inherited. */
__attribute__((visibility("default"))) int cudaprof_finalize(void);
int cudaprof_finalize(void) {
	if (!initialized) return -1;
	cudaprof_cupti_finalize("host", 0);
	return atomic_load(&finalize_done) ? 0 : -1;
}

/* InitializeInjection is the entry point the CUDA driver calls in a library
   named by CUDA_INJECTION64_PATH, which it loads during cuInit. The ELF
   constructor has already run by then -- the driver's dlopen runs it -- so
   there is nothing left to set up, and the agent is the same one LD_PRELOAD
   loads. What differs is who loads it: only a process that initializes CUDA,
   so a shell or launcher in front of the target writes no journal at all
   rather than one that says it saw no CUDA. It returns 1, as the driver
   expects of an injection library that loaded; whether the agent is
   collecting is what its journal says, not this. */
__attribute__((visibility("default"))) int InitializeInjection(void);
int InitializeInjection(void) {
	rechain_sigterm();
	if (hw_trace_requested && !atomic_load(&hw_trace_cu_init_seen)) {
		hw_trace_try_enable(1);
	}
	return 1;
}

/* Thin opt-in wrappers for Python/operator instrumentation. The caller must
   push, dispatch synchronously, and pop on the same OS thread. */
__attribute__((visibility("default"))) CUptiResult cudaprof_push_external(uint32_t external_kind, uint64_t external_id);
CUptiResult cudaprof_push_external(uint32_t external_kind, uint64_t external_id) {
	if (!external_enabled || atomic_load(&shutdown_started)) return CUPTI_ERROR_NOT_SUPPORTED;
	return cuptiActivityPushExternalCorrelationId((CUpti_ExternalCorrelationKind)external_kind, external_id);
}

__attribute__((visibility("default"))) CUptiResult cudaprof_pop_external(uint32_t external_kind, uint64_t *external_id);
CUptiResult cudaprof_pop_external(uint32_t external_kind, uint64_t *external_id) {
	if (!external_enabled || external_id == NULL || atomic_load(&shutdown_started)) return CUPTI_ERROR_NOT_SUPPORTED;
	return cuptiActivityPopExternalCorrelationId((CUpti_ExternalCorrelationKind)external_kind, external_id);
}

static void cudaprof_cupti_atexit(void) { cudaprof_cupti_finalize("exit", 0); }
