#define _GNU_SOURCE
/*
 * Deterministic controls for the CUPTI producer. Each scenario drives the
 * real producer path -- buffer_requested, buffer_completed, the bounded ring,
 * the batched drain and the journal -- through the stub CUPTI in testcupti,
 * so no GPU and no CUDA toolkit are required. The harness asserts nothing; it
 * offers a known number of records and reports what it offered. The Go test
 * decodes the journal and owns every assertion.
 *
 * Usage: cupti-agent-control <scenario> [args...]
 */
#include "testcupti/cupti.h"

#include <errno.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/wait.h>
#include <dirent.h>
#include <fcntl.h>
#include <limits.h>
#include <stdatomic.h>
#include <stdint.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/syscall.h>
#endif

/* The producer's external-correlation wrappers, which a target calls directly.
   Declared here rather than included so the control links against the real
   symbols the shipping library exports. */
CUptiResult cudaprof_push_external(uint32_t external_kind, uint64_t external_id);
CUptiResult cudaprof_pop_external(uint32_t external_kind, uint64_t *external_id);
int cudaprof_finalize(void);
void cudaprof_test_graph_modules(int mutate);
int cudaprof_test_offer_kernels(uint32_t first, uint32_t count);
int cudaprof_test_offer_api_calls(int driver, uint32_t first, uint32_t limit);
int cudaprof_test_hold_buffers(unsigned n);
void cudaprof_test_set_native_dropped(size_t dropped);
void cudaprof_test_release_held(void);
int InitializeInjection(void);
int InitializeInjectionNvtx(void *p);
int InitializeInjectionNvtx2(void *p);
unsigned cudaprof_test_nvtx_inits(int version);
void *cudaprof_test_nvtx_init_arg(void);
void cudaprof_test_hold_drain(int held);
int cudaprof_test_args_idle(unsigned timeout_ms);
size_t cudaprof_test_pending(size_t *capacity);
int cudaprof_test_pending_ring_allocated(void);
unsigned cudaprof_test_attribute_calls(void);
unsigned cudaprof_test_registration_calls(void);
unsigned cudaprof_test_total_activity_enable_calls(void);
unsigned cudaprof_test_activity_enable_calls(CUpti_ActivityKind kind);
unsigned cudaprof_test_callback_enable_calls(CUpti_CallbackDomain domain);
unsigned cudaprof_test_subscribe_calls(void);
unsigned cudaprof_test_dormant_flush_ticks(void);
unsigned cudaprof_test_dormant_buffer_fast_discards(void);
unsigned cudaprof_test_pmsampling_clock_calibrations(void);
int cudaprof_test_pmsampling_clock_calibrated(void);
int cudaprof_test_pmsampling_host_prepared(void);
int cudaprof_test_offer_kernel(uint32_t correlation);

/* release_drain_after lets the drain go *(unsigned *)arg milliseconds
   after it starts. */
/* The stub driver's context switch, which the metrics scenario drives. */
int cuCtxSetCurrent(void *ctx);

static void *release_drain_after(void *arg) {
	unsigned ms = *(unsigned *)arg;
	struct timespec ts = {(time_t)(ms / 1000), (long)(ms % 1000) * 1000000L};
	nanosleep(&ts, NULL);
	cudaprof_test_hold_drain(0);
	return NULL;
}

/* Counts this process's open descriptors whose /proc/self/fd link matches a
   prefix or suffix, which is how the control observes that a forked child
   really closed the parent's journal and termination pipe rather than merely
   forgetting their numbers. Returns -1 where /proc is unavailable, and the
   control then reports the descriptor question as unanswered rather than
   passed. */
static int count_fds(const char *suffix, const char *prefix) {
	DIR *d = opendir("/proc/self/fd");
	if (d == NULL) return -1;
	int n = 0;
	struct dirent *e;
	while ((e = readdir(d)) != NULL) {
		char path[64], target[PATH_MAX];
		if (e->d_name[0] == '.') continue;
		if (snprintf(path, sizeof(path), "/proc/self/fd/%s", e->d_name) >= (int)sizeof(path)) continue;
		ssize_t len = readlink(path, target, sizeof(target) - 1);
		if (len < 0) continue;
		target[len] = '\0';
		if (prefix != NULL && strncmp(target, prefix, strlen(prefix)) == 0) { n++; continue; }
		if (suffix != NULL) {
			size_t tl = strlen(target), sl = strlen(suffix);
			if (tl >= sl && strcmp(target + tl - sl, suffix) == 0) n++;
		}
	}
	closedir(d);
	return n;
}

/* What the forked child observed about the agent it inherited. The child
   cannot assert; it measures and hands the numbers back through a pipe, and
   the Go control owns every assertion. */
struct child_probe {
	int buffer_granted;   /* buffer_requested handed out a buffer */
	int push_result;      /* cudaprof_push_external return */
	int pop_result;       /* cudaprof_pop_external return */
	int journal_fds;      /* open descriptors on a capture.journal */
	int pipe_fds;         /* open pipe descriptors */
};

struct offer_plan {
	unsigned buffers;       /* buffers this thread offers */
	unsigned per_buffer;    /* records per buffer */
	unsigned markers;       /* NVTX markers per buffer, above per_buffer */
	unsigned memsets;       /* memsets per buffer, above per_buffer */
	unsigned undecoded;     /* records of a kind nobody decodes, above per_buffer */
	unsigned overheads;     /* CUPTI overhead spans per buffer, above per_buffer */
	unsigned graph_traces;  /* graph replay envelopes per buffer, above per_buffer */
	unsigned syncs;         /* synchronization spans per buffer, above per_buffer */
	unsigned pause_micros;  /* pause between buffers, 0 for a burst */
	long offered;           /* out: records accepted into buffers */
	long exhausted;         /* out: offers refused because the pool was busy */
};

static void *offer_thread(void *arg) {
	struct offer_plan *plan = arg;
	unsigned kernels = plan->per_buffer / 2;
	unsigned memcpys = plan->per_buffer / 4;
	unsigned apis = plan->per_buffer - kernels - memcpys;
	for (unsigned i = 0; i < plan->buffers; i++) {
		int placed = cudaprof_test_offer_tiers(kernels, memcpys, apis, 0, plan->markers, plan->memsets, plan->undecoded, plan->overheads, plan->graph_traces, plan->syncs);
		if (placed < 0) break;
		if (placed == 0) { plan->exhausted++; continue; }
		plan->offered += placed;
		if (plan->pause_micros) {
			struct timespec ts = {0, (long)plan->pause_micros * 1000};
			nanosleep(&ts, NULL);
		}
	}
	return NULL;
}

/* Runs threads offer_plans concurrently and returns the totals. */
static void run_offers(struct offer_plan *plans, unsigned threads, long *offered, long *exhausted) {
	pthread_t ids[64];
	if (threads > 64) threads = 64;
	for (unsigned i = 1; i < threads; i++) {
		if (pthread_create(&ids[i], NULL, offer_thread, &plans[i]) != 0) { plans[i].buffers = 0; ids[i] = 0; }
	}
	offer_thread(&plans[0]);
	for (unsigned i = 1; i < threads; i++) if (ids[i]) pthread_join(ids[i], NULL);
	*offered = 0;
	*exhausted = 0;
	for (unsigned i = 0; i < threads; i++) { *offered += plans[i].offered; *exhausted += plans[i].exhausted; }
}

/* Sustained accounting waits for each buffer to reach the journal before
   offering the next one. The ordinary burst path remains concurrent and is
   what exercises batching and capacity drops. */
static int run_acked_offers(struct offer_plan *plans, unsigned threads, long *offered, long *exhausted) {
	uint64_t drained = 0;
	*offered = 0;
	*exhausted = 0;
	for (unsigned t = 0; t < threads; t++) {
		struct offer_plan *plan = &plans[t];
		unsigned kernels = plan->per_buffer / 2;
		unsigned memcpys = plan->per_buffer / 4;
		unsigned apis = plan->per_buffer - kernels - memcpys;
		for (unsigned i = 0; i < plan->buffers; i++) {
			int placed = cudaprof_test_offer_tiers(kernels, memcpys, apis, 0, plan->markers, plan->memsets, plan->undecoded, plan->overheads, plan->graph_traces, plan->syncs);
			if (placed < 0) return -1;
			if (placed == 0) {
				plan->exhausted++;
				(*exhausted)++;
				continue;
			}
			plan->offered += placed;
			*offered += placed;
			drained += (uint64_t)placed;
			if (cudaprof_test_wait_drain(drained, 30000) != 0) return -1;
		}
	}
	return 0;
}

struct trigger {
	unsigned delay_micros;
	int signo;
};

static void *trigger_thread(void *arg) {
	struct trigger *t = arg;
	struct timespec ts = {t->delay_micros / 1000000u, (long)(t->delay_micros % 1000000u) * 1000};
	nanosleep(&ts, NULL);
	kill(getpid(), t->signo);
	return NULL;
}

/* Stands in for an interpreter that installs its own SIGTERM handler after
   the producer's ELF constructor has already run, replacing it. CPython does
   exactly this, so the control exists to show what the producer still
   guarantees once its handler is gone. */
static volatile sig_atomic_t app_terminated;

static void app_sigterm(int signo) { (void)signo; app_terminated = 1; }

static void app_sigterm_exit_group(int signo) {
	(void)signo;
	_exit(128 + SIGTERM);
}

/* mono_ns is this process's CLOCK_MONOTONIC, the clock the producer's own
   timestamps are taken on. */
static uint64_t mono_ns(void) {
	struct timespec ts;
	if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
	return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

/* control_tid is the calling thread's id as the producer's diag spans name
   it: gettid on Linux, pthread_threadid_np on Darwin. */
static uint64_t control_tid(void) {
#if defined(__linux__)
	return (uint64_t)syscall(SYS_gettid);
#elif defined(__APPLE__)
	uint64_t tid = 0;
	return pthread_threadid_np(NULL, &tid) == 0 ? tid : 0;
#else
	return 0;
#endif
}

/* The args-flood scenario's launching thread: driver launches of one
   six-parameter kernel, 2000 on, until told to stop or max are done. */
struct flood_launcher {
	CUfunction f;
	unsigned max;
	_Atomic int stop;
	unsigned launched;
	int fired;
	uint64_t tid;
};

static void *flood_launch(void *arg) {
	struct flood_launcher *l = arg;
	l->tid = control_tid();
	int32_t m = 1024, n = 2048, kk = 4097;
	float alpha = 1.5f;
	int64_t big = INT64_C(0x123456789);
	void *ptr = NULL;
	void *args[6] = {&m, &n, &kk, &alpha, &big, &ptr};
	cuLaunchKernel_params launch = {0};
	launch.f = l->f;
	launch.kernelParams = args;
	while (l->launched < l->max && !atomic_load(&l->stop)) {
		uint32_t c = 2000 + l->launched++;
		l->fired += cudaprof_test_fire_api(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_ENTER, &launch, c);
		l->fired += cudaprof_test_fire_api(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_EXIT, &launch, c);
		struct timespec ts = {0, 100 * 1000L};
		nanosleep(&ts, NULL);
	}
	return NULL;
}

static unsigned arg_uint(int argc, char **argv, int index, unsigned fallback) {
	if (index >= argc) return fallback;
	unsigned long v = strtoul(argv[index], NULL, 10);
	return (unsigned)v;
}

/* The launch-slots scenario's launching threads. */
static CUfunction slot_fns[4];
struct slot_plan { unsigned index, threads, per; };

static void *slot_launcher(void *arg) {
	const struct slot_plan *p = arg;
	/* Newest first: the launches that share a slot then fill it oldest last,
	   which is the order a thread holding an old correlation id produces
	   when it is descheduled before its store. A table that let the last
	   store win would end holding the older launch. */
	for (unsigned i = p->per; i-- > 0;) {
		uint32_t c = (uint32_t)(i * p->threads + p->index + 1);
		cuLaunchKernel_params launch = {0};
		launch.f = slot_fns[c % 4];
		cudaprof_test_fire_api(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_ENTER, &launch, c);
		cudaprof_test_fire_api(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_EXIT, &launch, c);
	}
	return NULL;
}

/* The metrics race steps begin a capture on a second thread at a point
   the first thread reaches inside the agent, so the schedule a race needs
   is the one that runs. Each wait is bounded: a schedule that cannot
   resolve is counted in the result line, not a hang. */
#define RACE_STREAM ((CUstream)(uintptr_t)0x5200)
static pthread_mutex_t race_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t race_cond = PTHREAD_COND_INITIALIZER;
static int race_opened, race_go, race_done, race_waiting, race_abandoning, race_started;
static unsigned race_hooks, race_unresolved;
static uint32_t race_correlation = 900;
static pthread_t race_thread;

static void race_signal(int *flag) {
	pthread_mutex_lock(&race_mu);
	*flag = 1;
	pthread_cond_broadcast(&race_cond);
	pthread_mutex_unlock(&race_mu);
}

/* race_await waits until *a or, if b is not NULL, *b is set, at most 30 s,
   and counts a wait that times out as unresolved. */
static void race_await(int *a, int *b) {
	struct timespec deadline;
	clock_gettime(CLOCK_REALTIME, &deadline);
	deadline.tv_sec += 30;
	pthread_mutex_lock(&race_mu);
	while (!*a && (b == NULL || !*b)) {
		if (pthread_cond_timedwait(&race_cond, &race_mu, &deadline) == ETIMEDOUT) {
			race_unresolved++;
			break;
		}
	}
	pthread_mutex_unlock(&race_mu);
}

static void race_reset(void) {
	pthread_mutex_lock(&race_mu);
	race_opened = race_go = race_done = race_waiting = race_abandoning = race_started = 0;
	pthread_mutex_unlock(&race_mu);
}

/* race_begin is the driver's cuStreamBeginCapture_v2 on RACE_STREAM in the
   driver's order: the enter callback, the capture opening, the exit
   callback. With hold not NULL it waits between the last two for race_go. */
static void *race_begin(void *hold) {
	struct { CUstream stream; void *second; } params = {RACE_STREAM, NULL};
	uint32_t correlation = ++race_correlation;
	(void)cudaprof_test_fire_api_result(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture_v2, 0 /* API_ENTER */, &params, correlation, 0);
	cudaprof_test_set_capturing(RACE_STREAM, CU_STREAM_CAPTURE_STATUS_ACTIVE, 0);
	race_signal(&race_opened);
	if (hold != NULL) race_await(&race_go, NULL);
	(void)cudaprof_test_fire_api_result(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture_v2, 1 /* API_EXIT */, &params, correlation, 0);
	race_signal(&race_done);
	return NULL;
}

static void race_waiting_hook(void) { race_signal(&race_waiting); }
static void race_abandoning_hook(void) { race_signal(&race_abandoning); }

/* How race_admitted_hook ends the begin's wait: by the sample ending, by
   the begin's wait timing out, by the agent finalizing, or by the agent
   finalizing on a third thread while the sampler is inside its
   synchronize. */
enum { RACE_RELEASE, RACE_TIMEOUT, RACE_SHUTDOWN, RACE_SYNC_SHUTDOWN };
static int race_mode;
static pthread_t race_finalizer;
static int race_finalizing;

int cudaprof_finalize(void);

static void *race_finalize(void *arg) {
	(void)arg;
	(void)cudaprof_finalize();
	return NULL;
}

static void race_done_hook(void) { race_await(&race_done, NULL); }

/* race_admitted_hook runs inside a launch the sampler took. It starts a
   begin on another thread. In RACE_RELEASE it returns once that begin has
   finished or the agent holds it back until the sample is over. In
   RACE_TIMEOUT it returns once the begin, given up waiting, has finished.
   In RACE_SHUTDOWN, once the begin waits, it finalizes the agent with the
   sample still open; any synchronize the finalize makes then waits until
   the begin has finished. */
static void race_admitted_hook(void) {
	race_hooks++;
	if (pthread_create(&race_thread, NULL, race_begin, NULL) != 0) { race_unresolved++; return; }
	race_started = 1;
	if (race_mode == RACE_TIMEOUT) {
		race_await(&race_done, NULL);
		return;
	}
	race_await(&race_done, &race_waiting);
	if (race_mode == RACE_SYNC_SHUTDOWN) {
		/* The begin, released by the finalize, must not open its capture
		   before the synchronize this hook holds back has returned. */
		if (pthread_create(&race_finalizer, NULL, race_finalize, NULL) != 0) { race_unresolved++; return; }
		race_finalizing = 1;
		race_await(&race_opened, &race_abandoning);
		return;
	}
	if (race_mode == RACE_SHUTDOWN) {
		cudaprof_test_set_hook(CUDAPROF_TEST_HOOK_SYNC, race_done_hook);
		(void)cudaprof_finalize();
		cudaprof_test_set_hook(CUDAPROF_TEST_HOOK_SYNC, NULL);
	}
}

int cudaprof_test_overhead_lock_wait(void);

int main(int argc, char **argv) {
	if (argc > 1 && strcmp(argv[1], "init-probe") == 0) {
		int registered = cudaprof_test_callbacks_registered();
		int finalize = cudaprof_finalize();
		printf("{\"scenario\":\"init-probe\",\"calls\":[%d,%u,%u,%u,%u],\"finalize_rc\":%d,\"ring_after\":%d}\n",
			registered, cudaprof_test_timestamp_registered_at(), cudaprof_test_attribute_calls(),
			cudaprof_test_first_enable_at(), cudaprof_test_subscribe_calls(), finalize, cudaprof_test_pending_ring_allocated());
		return 0;
	}
	if (argc > 1 && strcmp(argv[1], "dormant-activity") == 0) {
		unsigned cycles = arg_uint(argc, argv, 2, 0);
		unsigned graph = arg_uint(argc, argv, 3, 0);
		if (cudaprof_test_registration_calls() != graph || cudaprof_test_attribute_calls() != (graph ? 2u : 0u) ||
		    cudaprof_test_activity_enable_calls(CUPTI_ACTIVITY_KIND_GRAPH_TRACE) != graph ||
		    cudaprof_test_total_activity_enable_calls() != graph || !cudaprof_test_pending_ring_allocated()) return 20;
		for (unsigned i = 0; i < cycles; i++) {
			if (!cudaprof_test_fire_callback(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuProfilerStart, CUPTI_API_EXIT)) return 21;
			if (cudaprof_test_registration_calls() != 1 || cudaprof_test_attribute_calls() != 2 ||
			    cudaprof_test_offer_kernels(1 + i, 1) != 1) return 22;
			if (!cudaprof_test_fire_callback(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuProfilerStop, CUPTI_API_ENTER)) return 23;
			if (cudaprof_test_offer_kernels(100, 1) != 0) return 24;
			if (graph) {
				if (cudaprof_test_offer_tiers(0, 0, 0, 0, 0, 0, 0, 0, 1, 0) != 1) return 27;
				if (cudaprof_test_dormant_buffer_fast_discards() <= i) return 28;
			}
		}
		if (cudaprof_test_activity_enable_calls(CUPTI_ACTIVITY_KIND_GRAPH_TRACE) != graph ||
		    cudaprof_test_activity_enable_calls(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) != cycles ||
		    cudaprof_test_activity_enable_calls(CUPTI_ACTIVITY_KIND_MEMCPY) != cycles) return 25;
		if (cudaprof_finalize() != 0 || !cudaprof_test_pending_ring_allocated()) return 26;
		printf("{\"cycles\":%u,\"offered\":%u}\n", cycles, cycles);
		return 0;
	}
	if (!cudaprof_test_callbacks_registered() && !cudaprof_test_subscribed()) {
		fprintf(stderr, "producer did not register CUPTI callbacks; CUDAPROF_TRANSPORT/CUDAPROF_SESSION unset?\n");
		return 2;
	}
	const char *scenario = argc > 1 ? argv[1] : "sustained";
	unsigned threads = arg_uint(argc, argv, 2, 1);
	unsigned buffers = arg_uint(argc, argv, 3, 8);
	unsigned per_buffer = arg_uint(argc, argv, 4, 512);
	unsigned pause_micros = arg_uint(argc, argv, 5, 0);
	/* NVTX markers are offered above per_buffer rather than carved out of it,
	   so adding them to a scenario does not change the kernel/memcpy/api mix
	   the scenario was calibrated against. */
	unsigned markers = arg_uint(argc, argv, 7, 0);
	unsigned memsets = arg_uint(argc, argv, 8, 0);
	unsigned undecoded = arg_uint(argc, argv, 9, 0);
	unsigned overheads = arg_uint(argc, argv, 10, 0);
	unsigned graph_traces = arg_uint(argc, argv, 11, 0);
	unsigned syncs = arg_uint(argc, argv, 12, 0);
	/* metrics launches kernels by symbol for the counter sampler. Each
	   later argument is one step: NAME launches it once, NAME*N launches it
	   N times, !NAME is a launch the driver fails, @N makes context N
	   current, ~N sleeps N milliseconds, and + and - drive the driver
	   profiler range edges. ^NAME launches into a stream
	   that is capturing, as a target building a CUDA graph by stream
	   capture does, and $ ends that capture. [ begins a capture on another
	   stream through the driver's begin capture call, and ] ends it, so
	   launches in between go to a stream that is not capturing while one
	   that is. Three steps race that begin, on a second thread, with a
	   launch of NAME on this one. {NAME launches while the begin is inside
	   the driver: after its enter callback and its capture opening, before
	   its exit callback. }NAME begins when the sampler, taking the launch,
	   first synchronizes the context, and |NAME between the launch's enter
	   and exit callbacks, while its sample is open. ?NAME is |NAME with the
	   begin's wait bounded at 1 ms, so it gives up while the sample is
	   open, and #NAME is |NAME that finalizes the agent while the begin
	   waits; it ends the run. &NAME is }NAME that finalizes the agent on a
	   third thread while the begin waits and the sampler is held in its
	   synchronize, until the begin either opens its capture or stops to
	   take the sampler's lock; it ends the run. The capture stays open
	   until ]. The result line counts the calls the stub saw that a
	   capture does not allow, what the emulated profiler saw done to a
	   started range, the race steps whose second thread ran, and the waits
	   in them that timed out. */
	if (strcmp(scenario, "metrics") == 0) {
		int fired = 0;
		uint32_t correlation = 100;
		CUstream capturing = (CUstream)(uintptr_t)0x5100;
		CUstream other = (CUstream)(uintptr_t)0x5200;
		(void)cuCtxSetCurrent((void *)(uintptr_t)1);
		for (int i = 2; i < argc; i++) {
			const char *step = argv[i];
			if (strcmp(step, "+") == 0) {
				if (!cudaprof_test_fire_callback(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuProfilerStart, CUPTI_API_EXIT)) return 3;
				continue;
			}
			if (strcmp(step, "-") == 0) {
				if (!cudaprof_test_fire_callback(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuProfilerStop, CUPTI_API_ENTER)) return 3;
				continue;
			}
			if (step[0] == '$') { cudaprof_test_set_capturing(capturing, CU_STREAM_CAPTURE_STATUS_NONE, 0); continue; }
			if (step[0] == '[' || step[0] == ']') {
				/* cuStreamBeginCapture_v2 and cuStreamEndCapture both take
				   the stream first. */
				struct { CUstream stream; void *second; } params = {other, NULL};
				int open = step[0] == '[';
				unsigned cbid = open ? CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture_v2 : CUPTI_DRIVER_TRACE_CBID_cuStreamEndCapture;
				(void)cudaprof_test_fire_api_result(CUPTI_CB_DOMAIN_DRIVER_API, cbid, 0 /* API_ENTER */, &params, ++correlation, 0);
				/* The driver opens the capture inside the call. */
				if (open) cudaprof_test_set_capturing(other, CU_STREAM_CAPTURE_STATUS_ACTIVE, 0);
				int result = 0;
				if (!open) {
					/* The driver ends an invalidated capture with an error. */
					CUstreamCaptureStatus st = CU_STREAM_CAPTURE_STATUS_NONE;
					(void)cuStreamIsCapturing(other, &st);
					if (st == CU_STREAM_CAPTURE_STATUS_INVALIDATED) result = CUDA_ERROR_STREAM_CAPTURE_INVALIDATED;
					cudaprof_test_set_capturing(other, CU_STREAM_CAPTURE_STATUS_NONE, 0);
				}
				(void)cudaprof_test_fire_api_result(CUPTI_CB_DOMAIN_DRIVER_API, cbid, 1 /* API_EXIT */, &params, correlation, result);
				continue;
			}
			if (step[0] == '{' || step[0] == '}' || step[0] == '|' || step[0] == '?' || step[0] == '#' || step[0] == '&') {
				const char *name = step + 1;
				race_reset();
				if (step[0] == '{') {
					race_hooks++;
					if (pthread_create(&race_thread, NULL, race_begin, &race_go) != 0) { race_unresolved++; continue; }
					race_await(&race_opened, NULL);
					fired += cudaprof_test_fire_kernel_on(name, ++correlation, 0, NULL);
					race_signal(&race_go);
					pthread_join(race_thread, NULL);
					continue;
				}
				int point = step[0] == '}' || step[0] == '&' ? CUDAPROF_TEST_HOOK_SYNC : CUDAPROF_TEST_HOOK_LAUNCH;
				race_mode = step[0] == '?' ? RACE_TIMEOUT : step[0] == '#' ? RACE_SHUTDOWN : step[0] == '&' ? RACE_SYNC_SHUTDOWN : RACE_RELEASE;
				cudaprof_test_set_hook(CUDAPROF_TEST_HOOK_CAPTURE_ABANDON, race_abandoning_hook);
				if (race_mode == RACE_TIMEOUT) cudaprof_test_set_capture_wait_ns(1000000);
				cudaprof_test_set_hook(CUDAPROF_TEST_HOOK_CAPTURE_WAIT, race_waiting_hook);
				cudaprof_test_set_hook(point, race_admitted_hook);
				fired += cudaprof_test_fire_kernel_on(name, ++correlation, 0, NULL);
				cudaprof_test_set_hook(point, NULL);
				cudaprof_test_set_hook(CUDAPROF_TEST_HOOK_CAPTURE_WAIT, NULL);
				cudaprof_test_set_capture_wait_ns(0);
				if (race_started) pthread_join(race_thread, NULL);
				if (race_finalizing) pthread_join(race_finalizer, NULL);
				race_finalizing = 0;
				cudaprof_test_set_hook(CUDAPROF_TEST_HOOK_CAPTURE_ABANDON, NULL);
				continue;
			}
			int captured = step[0] == '^';
			if (captured) {
				cudaprof_test_set_capturing(capturing, CU_STREAM_CAPTURE_STATUS_ACTIVE, 0);
				step++;
			}
			if (step[0] == '@') { (void)cuCtxSetCurrent((void *)(uintptr_t)strtoul(step + 1, NULL, 10)); continue; }
			if (step[0] == '~') {
				long ms = strtol(step + 1, NULL, 10);
				struct timespec ts = {ms / 1000, 1000000L * (ms % 1000)};
				nanosleep(&ts, NULL);
				continue;
			}
			int failed = step[0] == '!';
			char name[128];
			snprintf(name, sizeof(name), "%s", step + failed);
			unsigned long n = 1;
			char *star = strchr(name, '*');
			if (star != NULL) { *star = '\0'; n = strtoul(star + 1, NULL, 10); }
			for (unsigned long j = 0; j < n; j++) fired += cudaprof_test_fire_kernel_on(name, ++correlation, failed, captured ? capturing : NULL);
		}
		cudaprof_test_range_audit();
		printf("{\"scenario\":\"metrics\",\"fired\":%d,\"capture_violations\":%u,\"range_violations\":%u,\"race_hooks\":%u,\"race_unresolved\":%u}\n", fired, cudaprof_test_capture_violations(), cudaprof_test_range_violations(), race_hooks, race_unresolved);
		return 0;
	}
	if (threads == 0) threads = 1;
	if (threads > 64) threads = 64;

	struct offer_plan plans[64];
	memset(plans, 0, sizeof(plans));
	for (unsigned i = 0; i < threads; i++) {
		plans[i].buffers = buffers;
		plans[i].per_buffer = per_buffer;
		plans[i].markers = markers;
		plans[i].memsets = memsets;
		plans[i].undecoded = undecoded;
		plans[i].overheads = overheads;
		plans[i].graph_traces = graph_traces;
		plans[i].syncs = syncs;
		plans[i].pause_micros = pause_micros;
	}

	/* capture-range drives the gate the producer installs when
	   CUDAPROF_CAPTURE_RANGE names the profiler API. It offers the same buffer
	   three times -- before the range opens, inside it, and after it closes --
	   and reports what the producer accepted at each point along with the
	   number of activity kinds enabled there.

	   Reporting the kind count as well as the record count matters: a run that
	   collects nothing because the gate is shut and a run that collects
	   nothing because every enable failed produce the same zero, and only the
	   kind count separates them. Which cbid to trigger on is an argument so
	   one scenario covers the runtime pair and the driver pair; a target calls
	   one or the other and the gate has to open for either. */
	/* clock reports what the stub observed about the producer's timestamp
	   callback: the order of the registration against the first activity
	   enable, and what the registered callback returns read against this
	   process's own CLOCK_MONOTONIC and CLOCK_REALTIME. Both halves are
	   needed. The order alone would pass a producer that registered a
	   REALTIME callback; the value alone would pass one that registered the
	   right function too late for any record to use it.

	   The readings are taken here, after the producer's constructor has run,
	   so they bracket nothing -- they only have to name the clocks, and the
	   two are separated by boot time, which no scheduling delay approaches. */
	if (strcmp(scenario, "clock") == 0) {
		struct timespec mono, real;
		uint64_t mono_ns = 0, real_ns = 0;
		if (clock_gettime(CLOCK_MONOTONIC, &mono) == 0) mono_ns = (uint64_t)mono.tv_sec * 1000000000ull + (uint64_t)mono.tv_nsec;
		if (clock_gettime(CLOCK_REALTIME, &real) == 0) real_ns = (uint64_t)real.tv_sec * 1000000000ull + (uint64_t)real.tv_nsec;
		printf("{\"scenario\":\"clock\",\"timestamp_registered_at\":%u,\"first_enable_at\":%u,"
			"\"callback_ns\":%llu,\"monotonic_ns\":%llu,\"realtime_ns\":%llu}\n",
			cudaprof_test_timestamp_registered_at(), cudaprof_test_first_enable_at(),
			(unsigned long long)cudaprof_test_timestamp(),
			(unsigned long long)mono_ns, (unsigned long long)real_ns);
		fflush(stdout);
		return 0;
	}

	if (strncmp(scenario, "capture-range", strlen("capture-range")) == 0) {
		unsigned domain = arg_uint(argc, argv, 6, 2);  /* RUNTIME_API */
		unsigned start_cbid = domain == 2 ? 171u : 308u;
		unsigned stop_cbid = domain == 2 ? 172u : 309u;
		/* A target may stop collecting and start again, so the restart
		   variant runs the pair twice and reports the second range. A
		   producer that ends the capture at the first stop has no second
		   range to report and writes two edges where four are due. */
		int restart_abrupt = strcmp(scenario, "capture-range-restart-abrupt") == 0;
		unsigned cycles = restart_abrupt || strcmp(scenario, "capture-range-restart") == 0 ? 2u : 1u;
		unsigned before_kinds = cudaprof_test_enabled_kind_count();
		int before = cudaprof_test_offer_tiers(buffers, buffers, buffers, 0, markers, memsets, undecoded, overheads, graph_traces, syncs);
		int fired_start = 0, fired_stop = 0, inside = 0, after = 0;
		unsigned inside_kinds = 0, after_kinds = 0;
		for (unsigned c = 0; c < cycles; c++) {
			fired_start = cudaprof_test_fire_callback(domain, start_cbid, 1 /* API_EXIT */);
			inside_kinds = cudaprof_test_enabled_kind_count();
			inside = cudaprof_test_offer_tiers(buffers, buffers, buffers, 0, markers, memsets, undecoded, overheads, graph_traces, syncs);
			fired_stop = cudaprof_test_fire_callback(domain, stop_cbid, 0 /* API_ENTER */);
			after_kinds = cudaprof_test_enabled_kind_count();
			after = cudaprof_test_offer_tiers(buffers, buffers, buffers, 0, markers, memsets, undecoded, overheads, graph_traces, syncs);
		}
		printf("{\"scenario\":\"%s\",\"subscribed\":%d,\"domain\":%u,"
			"\"start_enabled\":%d,\"stop_enabled\":%d,\"fired_start\":%d,\"fired_stop\":%d,"
			"\"before\":%d,\"inside\":%d,\"after\":%d,"
			"\"before_kinds\":%u,\"inside_kinds\":%u,\"after_kinds\":%u}\n",
			scenario, cudaprof_test_subscribed(), domain,
			cudaprof_test_callback_enabled(domain, start_cbid),
			cudaprof_test_callback_enabled(domain, stop_cbid),
			fired_start, fired_stop, before, inside, after,
			before_kinds, inside_kinds, after_kinds);
		fflush(stdout);
		/* The abrupt variant leaves the way a Go runtime leaves: straight to
		   exit_group, running no ELF destructor and no atexit handler. What
		   the journal holds is what was written before this line. */
		if (restart_abrupt || strcmp(scenario, "capture-range-abrupt") == 0) _exit(0);
		return 0;
	}

	if (strcmp(scenario, "dormant") == 0) {
		unsigned cycles = arg_uint(argc, argv, 6, 1);
		unsigned before_kinds = cudaprof_test_enabled_kind_count();
		int before_driver_launch = cudaprof_test_callback_enabled(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel);
		int before_runtime_launch = cudaprof_test_callback_enabled(CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000);
		int before_runtime_graph_launch = cudaprof_test_callback_enabled(CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_v10000);
		int before_resource_node = cudaprof_test_callback_enabled(CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_GRAPHNODE_CREATED);
		int before_start_trigger = cudaprof_test_callback_enabled(CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaProfilerStart_v4000);
		int before_stop_trigger = cudaprof_test_callback_enabled(CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaProfilerStop_v4000);
		int before = cudaprof_test_offer_tiers(buffers, buffers, buffers, 0, markers, memsets, undecoded, overheads, graph_traces, syncs);

		unsigned inside_kinds = 0, after_kinds = 0;
		int inside_driver_launch = 0, inside_runtime_launch = 0, inside_runtime_graph_launch = 0;
		int after_driver_launch = 0, after_runtime_launch = 0, after_runtime_graph_launch = 0;
		int after_resource_node = 0, after_start_trigger = 0, after_stop_trigger = 0;
		int fired_start = 0, fired_stop = 0, inside = 0, after = 0;
		for (unsigned c = 0; c < cycles; c++) {
			fired_start = cudaprof_test_fire_callback(CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaProfilerStart_v4000, CUPTI_API_EXIT);
			inside_kinds = cudaprof_test_enabled_kind_count();
			inside_driver_launch = cudaprof_test_callback_enabled(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel);
			inside_runtime_launch = cudaprof_test_callback_enabled(CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000);
			inside_runtime_graph_launch = cudaprof_test_callback_enabled(CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_v10000);
			inside = cudaprof_test_offer_tiers(buffers, buffers, buffers, 0, markers, memsets, undecoded, overheads, graph_traces, syncs);

			fired_stop = cudaprof_test_fire_callback(CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaProfilerStop_v4000, CUPTI_API_ENTER);
			after_kinds = cudaprof_test_enabled_kind_count();
			after_driver_launch = cudaprof_test_callback_enabled(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel);
			after_runtime_launch = cudaprof_test_callback_enabled(CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000);
			after_runtime_graph_launch = cudaprof_test_callback_enabled(CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_v10000);
			after_resource_node = cudaprof_test_callback_enabled(CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_GRAPHNODE_CREATED);
			after_start_trigger = cudaprof_test_callback_enabled(CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaProfilerStart_v4000);
			after_stop_trigger = cudaprof_test_callback_enabled(CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaProfilerStop_v4000);
			after = cudaprof_test_offer_tiers(buffers, buffers, buffers, 0, markers, memsets, undecoded, overheads, graph_traces, syncs);
		}
		printf("{\"scenario\":\"dormant\",\"cycles\":%u,\"subscribed\":%d,"
			"\"before_kinds\":%u,\"inside_kinds\":%u,\"after_kinds\":%u,"
			"\"before_driver_launch\":%d,\"before_runtime_launch\":%d,\"before_runtime_graph_launch\":%d,"
			"\"before_resource_node\":%d,\"before_start_trigger\":%d,\"before_stop_trigger\":%d,"
			"\"inside_driver_launch\":%d,\"inside_runtime_launch\":%d,\"inside_runtime_graph_launch\":%d,"
			"\"after_driver_launch\":%d,\"after_runtime_launch\":%d,\"after_runtime_graph_launch\":%d,"
			"\"after_resource_node\":%d,\"after_start_trigger\":%d,\"after_stop_trigger\":%d,"
			"\"fired_start\":%d,\"fired_stop\":%d,\"before\":%d,\"inside\":%d,\"after\":%d}\n",
			cycles, cudaprof_test_subscribed(),
			before_kinds, inside_kinds, after_kinds,
			before_driver_launch, before_runtime_launch, before_runtime_graph_launch,
			before_resource_node, before_start_trigger, before_stop_trigger,
			inside_driver_launch, inside_runtime_launch, inside_runtime_graph_launch,
			after_driver_launch, after_runtime_launch, after_runtime_graph_launch,
			after_resource_node, after_start_trigger, after_stop_trigger,
			fired_start, fired_stop, before, inside, after);
		fflush(stdout);
		return 0;
	}

	/* graph-replay offers a graph of <nodes> kernel nodes launched <replays>
	   times, as CUPTI delivers it in whichever graph trace mode the producer
	   chose: node kernel records, or one envelope per replay. */
	if (strcmp(scenario, "memory") == 0) {
        extern int cudaprof_test_memory(void);
        extern void cudaprof_test_memory_policy(void);
        cudaprof_test_memory_policy();
        int offered=cudaprof_test_memory();
        (void)cudaprof_test_offer_kernel(1);
        printf("{\"scenario\":\"memory\",\"offered\":%d}\n",offered);
        return 0;
    }
	if (strcmp(scenario, "memory-timeline") == 0) {
		extern void cudaprof_test_memory_timeline(void);
		cudaprof_test_memory_timeline();
		(void)cudaprof_test_offer_kernel(1);
		printf("{\"scenario\":\"memory-timeline\"}\n");
		return 0;
	}
	if (strcmp(scenario, "graph-modules") == 0) {
		cudaprof_test_graph_modules(arg_uint(argc, argv, 2, 0));
		int offered = cudaprof_test_offer_graph_replays(2, 3);
		printf("{\"scenario\":\"graph-modules\",\"offered\":%d}\n", offered);
		return 0;
	}
	if (strcmp(scenario, "graph-replay-attribution") == 0) {
		unsigned mode = arg_uint(argc, argv, 2, 0);
		int offered = cudaprof_test_graph_replay_attribution(mode);
		if (mode == 5) {
			(void)cudaprof_finalize();
		}
		printf("{\"scenario\":\"graph-replay-attribution\",\"offered\":%d,\"fired\":%u}\n",
			offered, cudaprof_test_hw_trace_synced_before_flush());
		fflush(stdout);
		return 0;
	}
	if (strcmp(scenario,"graph-runtime-replay") == 0) {
        cudaprof_test_graph_runtime_replay();
        printf("{\"scenario\":\"graph-runtime-replay\",\"offered\":4}\n");
        return 0;
    }
    if (strcmp(scenario,"dependencies") == 0) {
        cudaprof_test_dependencies();
        printf("{\"scenario\":\"dependencies\",\"offered\":16}\n");
        return 0;
    }
    if (strcmp(scenario,"graph-child") == 0) {
        cudaprof_test_graph_child();
        printf("{\"scenario\":\"graph-child\",\"offered\":8}\n");
        return 0;
    }
    if (strcmp(scenario,"graph-lifecycle-updates") == 0) {
        cudaprof_test_graph_updates();
        printf("{\"scenario\":\"graph-lifecycle-updates\",\"offered\":9}\n");
        return 0;
    }
    if (strcmp(scenario,"graph-lifecycle") == 0) {
        cudaprof_test_graph_lifecycle();
        printf("{\"scenario\":\"graph-lifecycle\",\"offered\":8}\n");
        return 0;
    }
    if (strcmp(scenario, "graph-replay") == 0) {
		unsigned nodes = arg_uint(argc, argv, 2, 3);
		unsigned replays = arg_uint(argc, argv, 3, 4);
		int offered = cudaprof_test_offer_graph_replays(nodes, replays);
		printf("{\"scenario\":\"graph-replay\",\"offered\":%d}\n", offered);
		fflush(stdout);
		return 0;
	}

	/* nvtx-injection calls the entry points NVTX calls in the library
	   NVTX_INJECTION64_PATH names, as NVTX 3 and an older NVTX would, and
	   reports what the stub CUPTI received. */
	if (strcmp(scenario, "nvtx-injection") == 0) {
		static int table;
		int v2 = InitializeInjectionNvtx2(&table);
		int v1 = InitializeInjectionNvtx(&table);
		printf("{\"scenario\":\"nvtx-injection\",\"init_rc\":%d,\"init_rc_v1\":%d,\"cupti_inits\":%u,\"cupti_inits_v1\":%u,\"forwarded\":%s}\n",
			v2, v1, cudaprof_test_nvtx_inits(2), cudaprof_test_nvtx_inits(1), cudaprof_test_nvtx_init_arg() == &table ? "true" : "false");
		fflush(stdout);
		return 0;
	}

	/* injection calls the entry point the CUDA driver calls in a library
	   named by CUDA_INJECTION64_PATH, twice, as a driver initialized twice
	   would, and then offers records. The journal must be the one the
	   constructor opened, with one bootstrap and nothing lost. */
	if (strcmp(scenario, "injection") == 0) {
		int first = InitializeInjection();
		int second = InitializeInjection();
		int offered = cudaprof_test_offer(buffers, buffers, buffers, 0);
		printf("{\"scenario\":\"injection\",\"offered\":%d,\"init_rc\":%d,\"init_rc_again\":%d}\n", offered, first, second);
		fflush(stdout);
		return 0;
	}

	if (strcmp(scenario, "sigterm-rechain-worker") == 0) {
		struct sigaction sa;
		memset(&sa, 0, sizeof(sa));
		sa.sa_handler = app_sigterm_exit_group;
		sigemptyset(&sa.sa_mask);
		(void)sigaction(SIGTERM, &sa, NULL);
		(void)InitializeInjection();
		(void)cudaprof_test_offer(buffers, buffers, buffers, 0);
		unsigned char ready = 1;
		ssize_t w = write(3, &ready, 1);
		(void)w;
		(void)close(3);
		for (int i = 0; i < 1000; i++) {
			struct timespec ts = {0, 10000000L};
			nanosleep(&ts, NULL);
		}
		_exit(2);
	}

	if (strcmp(scenario, "sigterm-rechain-child") == 0) {
		unsigned kill_child = arg_uint(argc, argv, 6, 0);
		struct sigaction sa;
		memset(&sa, 0, sizeof(sa));
		sa.sa_handler = app_sigterm_exit_group;
		sigemptyset(&sa.sa_mask);
		(void)sigaction(SIGTERM, &sa, NULL);
		(void)InitializeInjection();
		int offered = cudaprof_test_offer(buffers, buffers, buffers, 0);
		int ready_pipe[2];
		if (pipe(ready_pipe) != 0) return 2;
		pid_t child = fork();
		if (child < 0) return 2;
		if (child == 0) {
			(void)close(ready_pipe[0]);
			if (ready_pipe[1] != 3) {
				if (dup2(ready_pipe[1], 3) < 0) _exit(6);
				(void)close(ready_pipe[1]);
			}
			char n[3][16];
			snprintf(n[0], sizeof n[0], "%u", threads);
			snprintf(n[1], sizeof n[1], "%u", buffers);
			snprintf(n[2], sizeof n[2], "%u", per_buffer);
			char *args[] = {argv[0], "sigterm-rechain-worker", n[0], n[1], n[2], NULL};
			execv(argv[0], args);
			_exit(6);
		}
		(void)close(ready_pipe[1]);
		unsigned char ready = 0;
		(void)read(ready_pipe[0], &ready, 1);
		(void)close(ready_pipe[0]);
		printf("{\"scenario\":\"sigterm-rechain-child\",\"offered\":%d,\"child_pid\":%d,\"kill_child\":%u}\n",
			offered, (int)child, kill_child);
		fflush(stdout);
		if (kill_child) {
			(void)kill(child, SIGKILL);
			int st = 0;
			(void)waitpid(child, &st, 0);
		} else {
			(void)kill(child, SIGTERM);
			int st = 0;
			(void)waitpid(child, &st, 0);
		}
		(void)kill(getpid(), SIGTERM);
		for (int i = 0; i < 1000; i++) {
			struct timespec ts = {0, 10000000L};
			nanosleep(&ts, NULL);
		}
		_exit(2);
	}

	/* modules loads <distinct> module images <repeats> times each, which is
	   how a target that loads one module per context looks to the producer.
	   Past the producer's duplicate table a repeat can no longer be
	   recognised, and the journal has to say so. */
	if (strcmp(scenario, "modules") == 0) {
		unsigned distinct = arg_uint(argc, argv, 2, 4);
		unsigned repeats = arg_uint(argc, argv, 3, 1);
		static const char image[16] = "\x7f" "ELF-test-cubin";
		int offered = 0;
		for (unsigned r = 0; r < repeats; r++)
			for (unsigned i = 1; i <= distinct; i++)
				offered += cudaprof_test_load_module(i, image, sizeof image);
		printf("{\"scenario\":\"modules\",\"offered\":%d}\n", offered);
		fflush(stdout);
		return 0;
	}

	/* module-digests loads one image of each length SHA-256 pads differently:
	   a partial block with room for the length, one without, an exact block,
	   and several blocks. Byte i of an image of length n is i*31+n, which the
	   Go test rebuilds to hash independently. */
	if (strcmp(scenario, "module-digests") == 0) {
		static const size_t lengths[] = {1, 55, 56, 63, 64, 65, 119, 120, 1000};
		static unsigned char image[1000];
		int offered = 0;
		for (size_t j = 0; j < sizeof lengths / sizeof lengths[0]; j++) {
			for (size_t i = 0; i < lengths[j]; i++) image[i] = (unsigned char)(i * 31 + lengths[j]);
			offered += cudaprof_test_load_module((uint32_t)(j + 1), image, lengths[j]);
		}
		printf("{\"scenario\":\"module-digests\",\"offered\":%d}\n", offered);
		fflush(stdout);
		return 0;
	}

	/* module-chains drives each way a launch reaches its module, with fake
	   handles, and completes one kernel record per launch. The correlation
	   id names the case; the Go test holds the module id each must carry:

	     101  CUkernel from an eagerly loaded library, launched directly
	     102  CUfunction from cuKernelGetFunction on that kernel
	     103  CUfunction whose lazy library loads inside cuKernelGetFunction
	     104  the CUkernel behind 103, launched directly
	     105  CUkernel whose lazy library loads inside its first launch
	     106  runtime host stub whose module loads inside its first launch
	     107  the same stub launched again, with no load
	     108  a runtime stub launched after a load in an untracked call
	     109  CUfunction from cuModuleGetFunction */
	/* launch-slots T B: T threads each fire B launches whose correlations
	   interleave across the threads (thread t takes t+1, t+1+T, ...), so the
	   threads race on the same slots. Launch c uses one of four functions in
	   modules 21-24, chosen by c%4, which is what lets the consumer check that
	   a kernel record joined the module of its own launch and not of a
	   neighbour that shared its slot. Every record is offered after every
	   launch, the worst lag a run can have. Each thread launches newest
	   first; see slot_launcher. */
	if (strcmp(scenario, "launch-slots") == 0) {
		enum { D = CUPTI_CB_DOMAIN_DRIVER_API };
		static const char image[16] = "\x7f" "ELF-test-cubin";
		struct slot_plan *plans;
		unsigned t_count = arg_uint(argc, argv, 2, 4), per = arg_uint(argc, argv, 3, 1024);
		for (uint32_t m = 0; m < 4; m++) {
			CUmodule mod = (CUmodule)(uintptr_t)(0x6000 + m);
			cuModuleLoad_params ml = {&mod, "m.cubin"};
			cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuModuleLoad, CUPTI_API_ENTER, &ml, 0);
			cudaprof_test_load_module(21 + m, image, sizeof image);
			cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuModuleLoad, CUPTI_API_EXIT, &ml, 0);
			slot_fns[m] = (CUfunction)(uintptr_t)(0x3400 + m);
			cuModuleGetFunction_params mg = {&slot_fns[m], mod, "k"};
			cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuModuleGetFunction, CUPTI_API_ENTER, &mg, 0);
			cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuModuleGetFunction, CUPTI_API_EXIT, &mg, 0);
		}
		plans = calloc(t_count, sizeof *plans);
		pthread_t *ids = calloc(t_count, sizeof *ids);
		if (plans == NULL || ids == NULL) return 2;
		for (unsigned t = 0; t < t_count; t++) {
			plans[t] = (struct slot_plan){t, t_count, per};
			if (pthread_create(&ids[t], NULL, slot_launcher, &plans[t]) != 0) return 2;
		}
		for (unsigned t = 0; t < t_count; t++) pthread_join(ids[t], NULL);
		int offered = cudaprof_test_offer_kernels(1, t_count * per);
		printf("{\"scenario\":\"launch-slots\",\"offered\":%d}\n", offered);
		fflush(stdout);
		free(plans);
		free(ids);
		return 0;
	}
	if (strcmp(scenario, "empty-buffer-drops") == 0) {
		if (cudaprof_test_hold_buffers(1) != 1) return 2;
		cudaprof_test_set_native_dropped(7);
		cudaprof_test_release_held();
		/* A later nonempty callback would mask a missed empty callback. */
		printf("{\"scenario\":\"empty-buffer-drops\"}\n");
		return 0;
	}
	if (strcmp(scenario, "overhead-counters") == 0) {
		/* Exercise callbacks outside and inside an open profiler range. */
		if (cudaprof_test_hold_buffers(1) != 1) return 2;
		cudaprof_test_release_held();
		if (!cudaprof_test_fire_callback(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuProfilerStart, CUPTI_API_EXIT)) return 3;
		if (cudaprof_test_hold_buffers(1) != 1) return 4;
		cudaprof_test_release_held();
		cudaprof_test_stage_for_flush(1, 0, 0);
		for (int i = 0; i < 1000 && cudaprof_test_flush_delivered() == 0; i++) {
			struct timespec ts = {0, 1000000};
			nanosleep(&ts, NULL);
		}
		if (cudaprof_test_flush_delivered() == 0 || cudaprof_test_overhead_lock_wait() != 0) return 5;
		if (!cudaprof_test_fire_callback(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuProfilerStop, CUPTI_API_ENTER)) return 6;
		printf("{\"scenario\":\"overhead-counters\"}\n");
		return 0;
	}
	if (strcmp(scenario, "ablation") == 0) {
		static const CUpti_ActivityKind kinds[] = {
			CUPTI_ACTIVITY_KIND_GRAPH_TRACE,
			CUPTI_ACTIVITY_KIND_MEMCPY,
			CUPTI_ACTIVITY_KIND_MEMCPY2,
			CUPTI_ACTIVITY_KIND_MEMSET,
			CUPTI_ACTIVITY_KIND_SYNCHRONIZATION,
			CUPTI_ACTIVITY_KIND_OVERHEAD,
			CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION,
			CUPTI_ACTIVITY_KIND_MARKER,
			CUPTI_ACTIVITY_KIND_DRIVER,
			CUPTI_ACTIVITY_KIND_RUNTIME,
		};
		int ring_before = cudaprof_test_pending_ring_allocated();
		cudaprof_test_fire_api_result(CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaStreamBeginCapture_v10000, CUPTI_API_EXIT, NULL, 1, 0);
		cudaprof_test_fire_api_result(CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaStreamEndCapture_v10000, CUPTI_API_EXIT, NULL, 2, 0);
		int use_driver = argc > 2 && strcmp(argv[2], "driver") == 0;
		unsigned cycles = 0;
		for (int i = 0; i < 2; i++) {
			if (!use_driver && cudaprof_test_fire_callback(CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaProfilerStart_v4000, CUPTI_API_EXIT)) {
				if (!cudaprof_test_fire_callback(CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaProfilerStop_v4000, CUPTI_API_ENTER)) return 2;
			} else if (cudaprof_test_fire_callback(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuProfilerStart, CUPTI_API_EXIT)) {
				if (!cudaprof_test_fire_callback(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuProfilerStop, CUPTI_API_ENTER)) return 3;
			} else {
				break;
			}
			cycles++;
		}
		/* Activity-only captures offer a record without opening a range. */
		if (!cudaprof_test_subscribed() && cudaprof_test_offer_kernels(1, 1) != 1) return 4;
		size_t capacity;
		(void)cudaprof_test_pending(&capacity);
		printf("{\"scenario\":\"ablation\",\"ring_before\":%d,\"ring_after\":%d,\"capacity\":%zu,\"cycles\":%u,\"calls\":[%u",
			ring_before, cudaprof_test_pending_ring_allocated(), capacity, cycles,
			cudaprof_test_activity_enable_calls(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) +
			cudaprof_test_activity_enable_calls(CUPTI_ACTIVITY_KIND_KERNEL));
		for (size_t i = 0; i < sizeof(kinds) / sizeof(kinds[0]); i++)
			printf(",%u", cudaprof_test_activity_enable_calls(kinds[i]));
		printf(",%u,%u,%u,%u]}\n",
			cudaprof_test_callback_enable_calls(CUPTI_CB_DOMAIN_DRIVER_API),
			cudaprof_test_callback_enable_calls(CUPTI_CB_DOMAIN_RUNTIME_API),
			cudaprof_test_callback_enable_calls(CUPTI_CB_DOMAIN_RESOURCE),
			cudaprof_test_subscribe_calls());
		return 0;
	}
	if (strcmp(scenario, "preallocated-pending-ring") == 0) {
		unsigned want_capacity = arg_uint(argc, argv, 2, 0);
		unsigned open_range = arg_uint(argc, argv, 3, 0);
		size_t capacity;
		(void)cudaprof_test_pending(&capacity);
		if (!cudaprof_test_pending_ring_allocated() || capacity != want_capacity) return 2;
		if (cudaprof_test_hold_buffers(1) != 1) return 3;
		cudaprof_test_release_held();
		for (int i = 0; i < 1000 && cudaprof_test_dormant_flush_ticks() < 2; i++) {
			struct timespec ts = {0, 1000000};
			nanosleep(&ts, NULL);
		}
		if (cudaprof_test_dormant_flush_ticks() < 2 || !cudaprof_test_pending_ring_allocated()) return 4;

		int offered = 0;
		if (open_range) {
			if (!cudaprof_test_fire_callback(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuProfilerStart, CUPTI_API_EXIT)) return 5;
			(void)cudaprof_test_pending(&capacity);
			if (!cudaprof_test_pending_ring_allocated() || capacity != want_capacity) return 6;
			offered = cudaprof_test_offer_kernels(1, 32);
			if (offered != 32) return 7;
		}
		if (cudaprof_finalize() != 0 || !cudaprof_test_pending_ring_allocated()) return 8;
		printf("{\"scenario\":\"preallocated-pending-ring\",\"offered\":%d}\n", offered);
		return 0;
	}
	/* buffer-pool H K: hold H buffers, as CUPTI does while its contexts fill
	   them, then offer K kernels while they are held, release them, and
	   offer K kernels again. pool_exhausted counts every request the pool
	   refused, as this side saw it. */
	if (strcmp(scenario, "buffer-pool") == 0) {
		unsigned hold = arg_uint(argc, argv, 2, 0), k = arg_uint(argc, argv, 3, 0);
		int granted = cudaprof_test_hold_buffers(hold);
		int during = cudaprof_test_offer_kernels(1, k);
		cudaprof_test_release_held();
		int after = cudaprof_test_offer_kernels(k + 1, k);
		long refused = (long)hold - granted + (during == 0 && k > 0);
		printf("{\"scenario\":\"buffer-pool\",\"offered\":%d,\"pool_exhausted\":%ld}\n", during + after, refused);
		fflush(stdout);
		return 0;
	}
	/* api-records R D P: call every runtime cbid below R and every driver cbid
	   below D, cbid c 1 + c%3 times, with a pause of P ms between the two
	   domains so a window can fall between them. The consumer holds which
	   cbids are referenced; the harness only offers. */
	if (strcmp(scenario, "api-records") == 0) {
		unsigned r = arg_uint(argc, argv, 2, 0), d = arg_uint(argc, argv, 3, 0), pause_ms = arg_uint(argc, argv, 4, 0);
		int runtime = cudaprof_test_offer_api_calls(0, 0, r);
		struct timespec ts = {pause_ms / 1000, (long)(pause_ms % 1000) * 1000000L};
		if (pause_ms) nanosleep(&ts, NULL);
		int driver = cudaprof_test_offer_api_calls(1, 0, d);
		printf("{\"scenario\":\"api-records\",\"offered\":%d}\n", runtime + driver);
		fflush(stdout);
		return 0;
	}
	/* windows A B: offer A kernels, report, and wait for one byte on stdin,
	   so the consumer can read the journal of a process it knows is still
	   running. Then stay idle for 5 windows' worth of time and offer B more. */
	if (strcmp(scenario, "windows") == 0) {
		unsigned a = arg_uint(argc, argv, 2, 64), b = arg_uint(argc, argv, 3, 64), idle_ms = arg_uint(argc, argv, 4, 200);
		int first = cudaprof_test_offer_kernels(1, a);
		printf("{\"scenario\":\"windows\",\"offered\":%d}\n", first);
		fflush(stdout);
		char go;
		if (read(0, &go, 1) != 1) return 2;
		struct timespec ts = {idle_ms / 1000, (long)(idle_ms % 1000) * 1000000L};
		nanosleep(&ts, NULL);
		int second = cudaprof_test_offer_kernels(a + 1, b);
		printf("{\"scenario\":\"windows\",\"offered\":%d}\n", first + second);
		fflush(stdout);
		return 0;
	}
	/* module-resolve drives the handles the load chain never binds, which the
	   producer resolves through the driver once per handle. The correlation
	   id names the case; the Go test holds the module each must carry.

	     201  runtime stub whose module loads inside its first launch
	     202  another stub of that module, launched after the load
	     203  a third, through cudaLaunchKernelExC
	     204  202's stub again
	     205  201's stub again
	     206  a stub whose module loaded outside any launch
	     207  206's stub again
	     208  CUfunction of a tracked module, found without cuModuleGetFunction
	     209  CUkernel of a tracked library, found without cuLibraryGetKernel
	     210  a handle the driver does not know
	     211  cudaLaunchKernel of a CUkernel of 209's library, as nvcc 13
	          compiles <<<>>>
	     212  cuLaunchKernel of that CUkernel
	     213  cuLaunchKernel of a host stub, which the driver cannot place
	     214  cudaLaunchKernel of that stub
	     215  cudaLaunchKernel of a handle that is neither a stub nor a
	          CUkernel

	   The stubs are addresses inside this program, as a runtime's are, so the
	   producer can find the runtime they belong to; the CUkernels lie outside
	   every loaded object, as the driver's do. */
	if (strcmp(scenario, "module-resolve") == 0) {
		enum { D = CUPTI_CB_DOMAIN_DRIVER_API, R = CUPTI_CB_DOMAIN_RUNTIME_API };
		static const char image[16] = "\x7f" "ELF-test-cubin";
		static const char stubs[5] = {0};
		const void *plain = &stubs[0], *smem = &stubs[1], *cluster = &stubs[2], *eager = &stubs[3], *misused = &stubs[4];
		const void *mod = (const void *)(uintptr_t)0x6500, *eager_mod = (const void *)(uintptr_t)0x6510;
		const void *fns[4] = {(const void *)(uintptr_t)0x3500, (const void *)(uintptr_t)0x3501, (const void *)(uintptr_t)0x3502, (const void *)(uintptr_t)0x3510};
		const void *stub_of[4] = {plain, smem, cluster, eager};
		for (int i = 0; i < 4; i++) {
			cudaprof_test_map_code(CUDAPROF_TEST_CODE_STUB, stub_of[i], fns[i]);
			cudaprof_test_map_code(CUDAPROF_TEST_CODE_FUNCTION, fns[i], i < 3 ? mod : eager_mod);
		}
		int fired = 0;
		cudaLaunchKernel_v7000_params rt = {0};
		cudaLaunchKernelExC_v11060_params rtex = {0};

		rt.func = plain;
		fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000, CUPTI_API_ENTER, &rt, 201);
		fired += cudaprof_test_load_module(22, image, sizeof image);
		fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000, CUPTI_API_EXIT, &rt, 201);
		rt.func = smem;
		fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000, CUPTI_API_ENTER, &rt, 202);
		fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000, CUPTI_API_EXIT, &rt, 202);
		rtex.func = cluster;
		fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_v11060, CUPTI_API_ENTER, &rtex, 203);
		fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_v11060, CUPTI_API_EXIT, &rtex, 203);
		rt.func = smem;
		fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000, CUPTI_API_ENTER, &rt, 204);
		fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000, CUPTI_API_EXIT, &rt, 204);
		rt.func = plain;
		fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000, CUPTI_API_ENTER, &rt, 205);
		fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000, CUPTI_API_EXIT, &rt, 205);

		/* An eager load: no launch is on the stack. */
		fired += cudaprof_test_load_module(23, image, sizeof image);
		rt.func = eager;
		for (uint32_t c = 206; c <= 207; c++) {
			fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000, CUPTI_API_ENTER, &rt, c);
			fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000, CUPTI_API_EXIT, &rt, c);
		}

		/* The driver: images loaded through tracked calls, code found by
		   calls the producer does not follow. */
		CUmodule m = (CUmodule)(uintptr_t)0x6600;
		cuModuleLoad_params ml = {&m, "m.cubin"};
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuModuleLoad, CUPTI_API_ENTER, &ml, 11);
		fired += cudaprof_test_load_module(24, image, sizeof image);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuModuleLoad, CUPTI_API_EXIT, &ml, 11);
		CUfunction f = (CUfunction)(uintptr_t)0x3600;
		cudaprof_test_map_code(CUDAPROF_TEST_CODE_FUNCTION, f, m);
		cuLaunchKernel_params launch = {0};
		launch.f = f;
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_ENTER, &launch, 208);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_EXIT, &launch, 208);

		CUlibrary lib = (CUlibrary)(uintptr_t)0x1600;
		cuLibraryLoadData_params load = {0};
		load.library = &lib;
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLibraryLoadData, CUPTI_API_ENTER, &load, 12);
		fired += cudaprof_test_load_module(25, image, sizeof image);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLibraryLoadData, CUPTI_API_EXIT, &load, 12);
		CUkernel k = (CUkernel)(uintptr_t)0x2600;
		cudaprof_test_map_code(CUDAPROF_TEST_CODE_KERNEL, k, lib);
		cuLaunchKernelEx_params ex = {0};
		ex.f = (CUfunction)k;
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx, CUPTI_API_ENTER, &ex, 209);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx, CUPTI_API_EXIT, &ex, 209);

		launch.f = (CUfunction)(uintptr_t)0x3700;
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_ENTER, &launch, 210);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_EXIT, &launch, 210);

		/* A runtime launch of a CUkernel, then a driver launch of it. */
		CUkernel rk = (CUkernel)(uintptr_t)0x2610;
		cudaprof_test_map_code(CUDAPROF_TEST_CODE_KERNEL, rk, lib);
		rt.func = rk;
		fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000, CUPTI_API_ENTER, &rt, 211);
		fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000, CUPTI_API_EXIT, &rt, 211);
		launch.f = (CUfunction)rk;
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_ENTER, &launch, 212);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_EXIT, &launch, 212);

		/* A driver launch of a stub fails to place it; the runtime launch
		   of the same stub must still be asked. */
		const void *misused_fn = (const void *)(uintptr_t)0x3503;
		cudaprof_test_map_code(CUDAPROF_TEST_CODE_STUB, misused, misused_fn);
		cudaprof_test_map_code(CUDAPROF_TEST_CODE_FUNCTION, misused_fn, mod);
		launch.f = (CUfunction)(uintptr_t)misused;
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_ENTER, &launch, 213);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_EXIT, &launch, 213);
		rt.func = misused;
		fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000, CUPTI_API_ENTER, &rt, 214);
		fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000, CUPTI_API_EXIT, &rt, 214);

		rt.func = (const void *)(uintptr_t)0x3800;
		fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000, CUPTI_API_ENTER, &rt, 215);
		fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000, CUPTI_API_EXIT, &rt, 215);

		int offered = 0;
		for (uint32_t c = 201; c <= 215; c++) offered += cudaprof_test_offer_kernel(c);
		printf("{\"scenario\":\"module-resolve\",\"offered\":%d,\"fired\":%d,\"resolver_calls\":%u}\n", offered, fired, cudaprof_test_resolver_calls());
		fflush(stdout);
		return 0;
	}
	/* args launches kernels with known arguments down every path the
	   producer copies them from. The correlation id names the case; the Go
	   test holds what each must decode to.

	     301  cuLaunchKernel, kernelParams
	     302  cuLaunchKernel, extra
	     303  cuLaunchKernelEx of a CUkernel, kernelParams
	     304  cuLaunchKernelEx, extra
	     305  cuLaunchCooperativeKernel, kernelParams
	     306  cudaLaunchKernel, with the runtime's own driver launch inside it
	     307  cudaLaunchKernelExC
	     308  cudaLaunchCooperativeKernel
	     309  a runtime stub the runtime cannot resolve
	     310  a function the driver will not describe
	     311  kernelParams with a NULL entry
	     312  a parameter past the per-launch bound
	     313  an extra buffer longer than the per-launch bound
	     314  extra with a buffer pointer and no size
	     315  a kernel that takes no parameters
	     316  a parameter size the driver reports past any launch
	     317  cudaLaunchKernel of a CUkernel, as nvcc 13 compiles <<<>>>
	     318  cuLaunchKernel of that CUkernel
	     319  cuLaunchKernel of a host stub, which the driver will not describe
	     320  cudaLaunchKernel of that stub
	     321  cudaLaunchKernel of a handle that is neither a stub nor a CUkernel

	   The six-parameter kernel takes M, N and K as int32, a float, an int64
	   above 2^32 and a pointer, laid out as the device sees them. The pointer
	   points at bytes the producer must never copy; the harness prints its
	   value, which is what the producer must copy instead. */
	if (strcmp(scenario, "args") == 0) {
		enum { D = CUPTI_CB_DOMAIN_DRIVER_API, R = CUPTI_CB_DOMAIN_RUNTIME_API };
		static const char stubs[3] = {0};
		const void *stub = &stubs[0], *lost = &stubs[1], *misused = &stubs[2];
		CUfunction f = (CUfunction)(uintptr_t)0x4100, refused = (CUfunction)(uintptr_t)0x4200;
		CUfunction wide = (CUfunction)(uintptr_t)0x4300, none = (CUfunction)(uintptr_t)0x4400;
		CUfunction stub_fn = (CUfunction)(uintptr_t)0x4500;
		CUkernel k = (CUkernel)(uintptr_t)0x2700;
		static const size_t offsets[6] = {0, 4, 8, 12, 16, 24}, sizes[6] = {4, 4, 4, 4, 8, 8};
		cudaprof_test_map_params(f, 6, offsets, sizes);
		cudaprof_test_map_params(k, 6, offsets, sizes);
		cudaprof_test_map_params(stub_fn, 6, offsets, sizes);
		static const size_t wide_offsets[2] = {0, 8}, wide_sizes[2] = {4, 8192};
		cudaprof_test_map_params(wide, 2, wide_offsets, wide_sizes);
		cudaprof_test_map_params(none, 0, NULL, NULL);
		/* The driver reports a second parameter larger than any launch can
		   carry: its size is not one the agent can believe. */
		CUfunction odd = (CUfunction)(uintptr_t)0x4600;
		static const size_t odd_offsets[3] = {0, 8, 40008}, odd_sizes[3] = {4, 40000, 4};
		cudaprof_test_map_params(odd, 3, odd_offsets, odd_sizes);
		cudaprof_test_map_code(CUDAPROF_TEST_CODE_STUB, stub, stub_fn);
		cudaprof_test_map_code(CUDAPROF_TEST_CODE_KERNEL, k, (const void *)(uintptr_t)0x1700);

		static unsigned char pointee[16];
		memset(pointee, 0xee, sizeof pointee);
		int32_t m = 1024, n = 2048, kk = 4097;
		float alpha = 1.5f;
		int64_t big = INT64_C(0x123456789);
		void *ptr = pointee;
		void *args[6] = {&m, &n, &kk, &alpha, &big, &ptr};
		unsigned char image[32];
		memset(image, 0, sizeof image);
		memcpy(image + 0, &m, 4);
		memcpy(image + 4, &n, 4);
		memcpy(image + 8, &kk, 4);
		memcpy(image + 12, &alpha, 4);
		memcpy(image + 16, &big, 8);
		memcpy(image + 24, &ptr, 8);
		size_t image_size = sizeof image;
		void *extra[] = {CU_LAUNCH_PARAM_BUFFER_POINTER, image, CU_LAUNCH_PARAM_BUFFER_SIZE, &image_size, CU_LAUNCH_PARAM_END};

		int fired = 0;
		cuLaunchKernel_params launch = {0};
		launch.f = f;
		launch.kernelParams = args;
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_ENTER, &launch, 301);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_EXIT, &launch, 301);
		launch.kernelParams = NULL;
		launch.extra = extra;
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_ENTER, &launch, 302);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_EXIT, &launch, 302);

		cuLaunchKernelEx_params ex = {0};
		ex.f = (CUfunction)k;
		ex.kernelParams = args;
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx, CUPTI_API_ENTER, &ex, 303);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx, CUPTI_API_EXIT, &ex, 303);
		ex.f = f;
		ex.kernelParams = NULL;
		ex.extra = extra;
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx, CUPTI_API_ENTER, &ex, 304);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx, CUPTI_API_EXIT, &ex, 304);

		cuLaunchCooperativeKernel_params coop = {0};
		coop.f = f;
		coop.kernelParams = args;
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel, CUPTI_API_ENTER, &coop, 305);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel, CUPTI_API_EXIT, &coop, 305);

		cudaLaunchKernel_v7000_params rt = {0};
		rt.func = stub;
		rt.args = args;
		fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000, CUPTI_API_ENTER, &rt, 306);
		launch.f = stub_fn;
		launch.kernelParams = args;
		launch.extra = NULL;
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_ENTER, &launch, 306);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_EXIT, &launch, 306);
		fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000, CUPTI_API_EXIT, &rt, 306);
		cudaLaunchKernelExC_v11060_params rtex = {0};
		rtex.func = stub;
		rtex.args = args;
		fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_v11060, CUPTI_API_ENTER, &rtex, 307);
		fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_v11060, CUPTI_API_EXIT, &rtex, 307);
		cudaLaunchCooperativeKernel_v9000_params rtcoop = {0};
		rtcoop.func = stub;
		rtcoop.args = args;
		fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_v9000, CUPTI_API_ENTER, &rtcoop, 308);
		fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_v9000, CUPTI_API_EXIT, &rtcoop, 308);
		rt.func = lost;
		fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000, CUPTI_API_ENTER, &rt, 309);
		fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000, CUPTI_API_EXIT, &rt, 309);

		launch.f = refused;
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_ENTER, &launch, 310);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_EXIT, &launch, 310);
		void *holed[6] = {&m, &n, &kk, NULL, &big, &ptr};
		launch.f = f;
		launch.kernelParams = holed;
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_ENTER, &launch, 311);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_EXIT, &launch, 311);
		static unsigned char huge[8192];
		memset(huge, 0x5a, sizeof huge);
		void *wide_args[2] = {&m, huge};
		launch.f = wide;
		launch.kernelParams = wide_args;
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_ENTER, &launch, 312);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_EXIT, &launch, 312);
		static unsigned char long_buffer[6000];
		for (size_t i = 0; i < sizeof long_buffer; i++) long_buffer[i] = (unsigned char)(i * 7);
		size_t long_size = sizeof long_buffer;
		void *long_extra[] = {CU_LAUNCH_PARAM_BUFFER_POINTER, long_buffer, CU_LAUNCH_PARAM_BUFFER_SIZE, &long_size, CU_LAUNCH_PARAM_END};
		launch.f = f;
		launch.kernelParams = NULL;
		launch.extra = long_extra;
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_ENTER, &launch, 313);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_EXIT, &launch, 313);
		void *bad_extra[] = {CU_LAUNCH_PARAM_BUFFER_POINTER, image, CU_LAUNCH_PARAM_END};
		launch.extra = bad_extra;
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_ENTER, &launch, 314);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_EXIT, &launch, 314);
		launch.f = none;
		launch.extra = NULL;
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_ENTER, &launch, 315);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_EXIT, &launch, 315);
		launch.f = odd;
		launch.kernelParams = args;
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_ENTER, &launch, 316);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_EXIT, &launch, 316);

		/* A CUkernel lies outside every loaded object, as the driver's do. */
		CUkernel rk = (CUkernel)(uintptr_t)0x2710;
		cudaprof_test_map_params(rk, 6, offsets, sizes);
		cudaprof_test_map_code(CUDAPROF_TEST_CODE_KERNEL, rk, (const void *)(uintptr_t)0x1700);
		rt.func = rk;
		rt.args = args;
		fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000, CUPTI_API_ENTER, &rt, 317);
		fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000, CUPTI_API_EXIT, &rt, 317);
		launch.f = (CUfunction)rk;
		launch.kernelParams = args;
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_ENTER, &launch, 318);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_EXIT, &launch, 318);
		/* The driver cannot describe a stub; the runtime launch of the
		   same stub must still be asked. */
		cudaprof_test_map_code(CUDAPROF_TEST_CODE_STUB, misused, stub_fn);
		launch.f = (CUfunction)(uintptr_t)misused;
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_ENTER, &launch, 319);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_EXIT, &launch, 319);
		rt.func = misused;
		fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000, CUPTI_API_ENTER, &rt, 320);
		fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000, CUPTI_API_EXIT, &rt, 320);
		rt.func = (const void *)(uintptr_t)0x2720;
		fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000, CUPTI_API_ENTER, &rt, 321);
		fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000, CUPTI_API_EXIT, &rt, 321);

		int offered = 0;
		for (uint32_t c = 301; c <= 321; c++) offered += cudaprof_test_offer_kernel(c);
		printf("{\"scenario\":\"args\",\"offered\":%d,\"fired\":%d,\"param_info_calls\":%u,\"pointer\":%llu}\n",
			offered, fired, cudaprof_test_param_info_calls(), (unsigned long long)(uintptr_t)ptr);
		fflush(stdout);
		return 0;
	}
	/* args-capture launches into streams the fake cuStreamIsCapturing says
	   are capturing, or not, and offers a kernel record only for 401: a
	   launch into a capturing stream runs nothing.

	     401  cuLaunchKernel, a stream not capturing, with its kernel
	     402  cuLaunchKernel, a capturing stream
	     403  cudaLaunchKernel of a resolved stub, the capturing stream
	     404  cuLaunchKernel, a stream whose query fails with 400
	     405  cuLaunchKernel_ptsz on NULL, the per-thread stream, capturing
	     406  cuLaunchKernel on NULL, the legacy stream, which the fake says
	          is capturing: the agent must not ask
	     407  cuLaunchKernel, the stream not capturing, no kernel record
	     408  cuLaunchKernelEx, a stream whose capture was invalidated
	     409  cudaLaunchKernelExC of an unresolved stub on the capturing
	          stream, recorded through its nested cuLaunchKernelEx */
	/* api-callbacks makes three calls, each outside every callback the
	   agent enables for its other switches:

	     601  cudaGetDevice, with an activity API record of its own
	     602  cuCtxGetCurrent, with none
	     603  cuLaunchKernel into a capturing stream; with argument capture
	          on, the agent asks cuStreamIsCapturing (9001), whose
	          callbacks and activity API record are the agent's own

	   and prints what the agent enabled. */
	if (strcmp(scenario, "api-callbacks") == 0) {
		enum { D = CUPTI_CB_DOMAIN_DRIVER_API, R = CUPTI_CB_DOMAIN_RUNTIME_API };
		int fired = 0;
		fired += cudaprof_test_fire_named(R, CUPTI_RUNTIME_TRACE_CBID_cudaGetDevice_v3020, "cudaGetDevice_v3020", 601, 0);
		fired += cudaprof_test_fire_named(D, CUPTI_DRIVER_TRACE_CBID_cuCtxGetCurrent, "cuCtxGetCurrent", 602, 201);

		CUfunction f = (CUfunction)(uintptr_t)0x4100;
		static const size_t offsets[1] = {0}, sizes[1] = {4};
		cudaprof_test_map_params(f, 1, offsets, sizes);
		CUstream capturing = (CUstream)(uintptr_t)0x5200;
		cudaprof_test_set_capturing(capturing, CU_STREAM_CAPTURE_STATUS_ACTIVE, 0);
		int32_t m = 7;
		void *args[1] = {&m};
		cuLaunchKernel_params launch = {0};
		launch.f = f;
		launch.hStream = capturing;
		launch.kernelParams = args;
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_ENTER, &launch, 603);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_EXIT, &launch, 603);

		int offered = cudaprof_test_offer_api(0, CUPTI_RUNTIME_TRACE_CBID_cudaGetDevice_v3020, 601);
		offered += cudaprof_test_offer_api(1, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, 603);
		offered += cudaprof_test_offer_api(1, CUPTI_DRIVER_TRACE_CBID_cuStreamIsCapturing, 9001);
		offered += cudaprof_test_offer_kernel(603);
		char enabled[4096];
		if (cudaprof_test_enabled_set(enabled, sizeof enabled) != 0) snprintf(enabled, sizeof enabled, "null");
		printf("{\"scenario\":\"api-callbacks\",\"offered\":%d,\"fired\":%d,\"capture_queries\":%u,\"enabled\":%s}\n",
			offered, fired, cudaprof_test_capture_queries(), enabled);
		fflush(stdout);
		return 0;
	}
	/* api-callbacks-flood holds the drain and makes argv[2] cudaGetDevice
	   calls, more than the ring holds. */
	if (strcmp(scenario, "api-callbacks-flood") == 0) {
		unsigned calls = arg_uint(argc, argv, 2, 4096);
		int fired = 0;
		cudaprof_test_hold_drain(1);
		for (unsigned i = 0; i < calls; i++)
			fired += cudaprof_test_fire_named(CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGetDevice_v3020, "cudaGetDevice_v3020", 1000 + i, 0);
		cudaprof_test_hold_drain(0);
		printf("{\"scenario\":\"api-callbacks-flood\",\"fired\":%d}\n", fired);
		fflush(stdout);
		return 0;
	}
	if (strcmp(scenario, "plan") == 0) {
		/* One profiler range of a plan: allocations before it, then a
		   fill, a write, two launches, an attribute, a hazard and a
		   failed copy, and a free after it. */
		enum { D = CUPTI_CB_DOMAIN_DRIVER_API };
		int fired = 0;
		CUdeviceptr a = 0x10000, b = 0x20000;
		cuMemAlloc_v2_params ma = {&a, 4096}, mb = {&b, 64};
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuMemAlloc_v2, CUPTI_API_ENTER, &ma, 501);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuMemAlloc_v2, CUPTI_API_EXIT, &ma, 501);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuMemAlloc_v2, CUPTI_API_ENTER, &mb, 502);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuMemAlloc_v2, CUPTI_API_EXIT, &mb, 502);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuProfilerStart, CUPTI_API_ENTER, NULL, 503);
		cuMemsetD8Async_params fill = {b, 0xab, 64, (CUstream)(uintptr_t)0x5100};
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuMemsetD8Async, CUPTI_API_ENTER, &fill, 504);
		static const unsigned char host[4] = {1, 2, 3, 4};
		cuMemcpyHtoDAsync_v2_params w = {a + 16, host, sizeof host, (CUstream)(uintptr_t)0x5100};
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoDAsync_v2, CUPTI_API_ENTER, &w, 505);
		CUfunction f = (CUfunction)(uintptr_t)0x4100;
		static const size_t offsets[2] = {0, 8}, sizes[2] = {8, 4};
		cudaprof_test_map_params(f, 2, offsets, sizes);
		int32_t n = 7;
		void *args[2] = {&a, &n};
		cuLaunchKernel_params launch = {0};
		launch.f = f;
		launch.gridDimX = 3, launch.gridDimY = 1, launch.gridDimZ = 1;
		launch.blockDimX = 128, launch.blockDimY = 1, launch.blockDimZ = 1;
		launch.sharedMemBytes = 4096;
		launch.hStream = (CUstream)(uintptr_t)0x5100;
		launch.kernelParams = args;
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_ENTER, &launch, 506);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_EXIT, &launch, 506);
		/* Drain each launch separately so both plan runs see the same
		   args queue high-water mark and the args precede the final API counts. */
		if (cudaprof_test_args_idle(5000) != 0) return 2;
		CUlaunchAttribute attr = {0};
		attr.id = (CUlaunchAttributeID)4;
		unsigned dims[3] = {2, 1, 1};
		memcpy(&attr.value, dims, sizeof dims);
		CUlaunchConfig config = {0};
		config.gridDimX = 4, config.gridDimY = 1, config.gridDimZ = 1;
		config.blockDimX = 64, config.blockDimY = 1, config.blockDimZ = 1;
		config.hStream = (CUstream)(uintptr_t)0x5100;
		config.attrs = &attr;
		config.numAttrs = 1;
		cuLaunchKernelEx_params ex = {&config, f, args, NULL};
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx, CUPTI_API_ENTER, &ex, 507);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx, CUPTI_API_EXIT, &ex, 507);
		if (cudaprof_test_args_idle(5000) != 0) return 2;
		cuKernelSetAttribute_params ka = {8, 65536, (CUkernel)(uintptr_t)0x4200, 0};
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuKernelSetAttribute, CUPTI_API_ENTER, &ka, 508);
		cuStreamWaitEvent_params we = {(CUstream)(uintptr_t)0x5100, (CUevent)(uintptr_t)0x6100, 0};
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuStreamWaitEvent, CUPTI_API_ENTER, &we, 509);
		unsigned char back[4];
		cuMemcpyDtoH_v2_params rb = {back, a, sizeof back};
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoH_v2, CUPTI_API_ENTER, &rb, 510);
		fired += cudaprof_test_fire_api_result(D, CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoH_v2, CUPTI_API_EXIT, &rb, 510, 1);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuProfilerStop, CUPTI_API_ENTER, NULL, 511);
		cuMemFree_v2_params fr = {a};
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuMemFree_v2, CUPTI_API_ENTER, &fr, 512);
		printf("{\"scenario\":\"plan\",\"fired\":%d}\n", fired);
		fflush(stdout);
		return 0;
	}
	if (strcmp(scenario, "args-capture") == 0) {
		enum { D = CUPTI_CB_DOMAIN_DRIVER_API, R = CUPTI_CB_DOMAIN_RUNTIME_API };
		static const char stubs[2] = {0};
		const void *stub = &stubs[0], *lost = &stubs[1];
		CUfunction f = (CUfunction)(uintptr_t)0x4100, stub_fn = (CUfunction)(uintptr_t)0x4500;
		static const size_t offsets[1] = {0}, sizes[1] = {4};
		cudaprof_test_map_params(f, 1, offsets, sizes);
		cudaprof_test_map_params(stub_fn, 1, offsets, sizes);
		cudaprof_test_map_code(CUDAPROF_TEST_CODE_STUB, stub, stub_fn);
		CUstream idle = (CUstream)(uintptr_t)0x5100, capturing = (CUstream)(uintptr_t)0x5200;
		CUstream failing = (CUstream)(uintptr_t)0x5300, invalidated = (CUstream)(uintptr_t)0x5400;
		cudaprof_test_set_capturing(idle, CU_STREAM_CAPTURE_STATUS_NONE, 0);
		cudaprof_test_set_capturing(capturing, CU_STREAM_CAPTURE_STATUS_ACTIVE, 0);
		cudaprof_test_set_capturing(failing, CU_STREAM_CAPTURE_STATUS_ACTIVE, 400);
		cudaprof_test_set_capturing(invalidated, CU_STREAM_CAPTURE_STATUS_INVALIDATED, 0);
		cudaprof_test_set_capturing(CU_STREAM_PER_THREAD, CU_STREAM_CAPTURE_STATUS_ACTIVE, 0);
		cudaprof_test_set_capturing(CU_STREAM_LEGACY, CU_STREAM_CAPTURE_STATUS_ACTIVE, 0);

		int32_t m = 7;
		void *args[1] = {&m};
		int fired = 0;
		cuLaunchKernel_params launch = {0};
		launch.f = f;
		launch.kernelParams = args;
		static const struct { uint32_t correlation; CUstream stream; unsigned cbid; } driver[] = {
			{401, (CUstream)(uintptr_t)0x5100, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel},
			{402, (CUstream)(uintptr_t)0x5200, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel},
			{404, (CUstream)(uintptr_t)0x5300, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel},
			{405, NULL, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz},
			{406, NULL, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel},
			{407, (CUstream)(uintptr_t)0x5100, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel},
		};
		for (size_t i = 0; i < sizeof driver / sizeof driver[0]; i++) {
			launch.hStream = driver[i].stream;
			fired += cudaprof_test_fire_api(D, driver[i].cbid, CUPTI_API_ENTER, &launch, driver[i].correlation);
			fired += cudaprof_test_fire_api(D, driver[i].cbid, CUPTI_API_EXIT, &launch, driver[i].correlation);
		}

		cudaLaunchKernel_v7000_params rt = {0};
		rt.func = stub;
		rt.args = args;
		rt.stream = capturing;
		fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000, CUPTI_API_ENTER, &rt, 403);
		fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000, CUPTI_API_EXIT, &rt, 403);

		CUlaunchConfig config = {0};
		config.hStream = invalidated;
		cuLaunchKernelEx_params ex = {0};
		ex.config = &config;
		ex.f = f;
		ex.kernelParams = args;
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx, CUPTI_API_ENTER, &ex, 408);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx, CUPTI_API_EXIT, &ex, 408);

		cudaLaunchConfig_t rtconfig = {0};
		rtconfig.stream = capturing;
		cudaLaunchKernelExC_v11060_params rtex = {0};
		rtex.config = &rtconfig;
		rtex.func = lost;
		rtex.args = args;
		CUlaunchConfig nested = {0};
		nested.hStream = capturing;
		ex.config = &nested;
		fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_v11060, CUPTI_API_ENTER, &rtex, 409);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx, CUPTI_API_ENTER, &ex, 409);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx, CUPTI_API_EXIT, &ex, 409);
		fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_v11060, CUPTI_API_EXIT, &rtex, 409);

		int offered = cudaprof_test_offer_kernel(401);
		printf("{\"scenario\":\"args-capture\",\"offered\":%d,\"fired\":%d,\"capture_queries\":%u,\"legacy_queried\":%d,\"idle_queried\":%d}\n",
			offered, fired, cudaprof_test_capture_queries(), cudaprof_test_capture_queried(CU_STREAM_LEGACY), cudaprof_test_capture_queried(idle));
		fflush(stdout);
		return 0;
	}
	/* args-nested launches through the runtime as cuBLASLt does: a static
	   runtime's cudaLaunchKernelExC of a stub no cudaGetFuncBySymbol can
	   resolve, inside which the runtime calls cuLaunchKernelEx with the
	   CUfunction it resolved itself.

	     401  the nested launch's callback has the runtime launch's id
	     402  the nested launch's callback has an id of its own, 9402
	     403  the driver will not describe the nested CUfunction
	     404  a stub the agent resolves: recorded at the runtime launch
	     405  no nested driver launch
	     406  two nested driver launches */
	if (strcmp(scenario, "args-nested") == 0) {
		enum { D = CUPTI_CB_DOMAIN_DRIVER_API, R = CUPTI_CB_DOMAIN_RUNTIME_API };
		static const char stubs[2] = {0};
		const void *stub = &stubs[0], *lost = &stubs[1];
		CUfunction f = (CUfunction)(uintptr_t)0x4100, refused = (CUfunction)(uintptr_t)0x4200;
		CUfunction stub_fn = (CUfunction)(uintptr_t)0x4500;
		static const size_t offsets[6] = {0, 4, 8, 12, 16, 24}, sizes[6] = {4, 4, 4, 4, 8, 8};
		cudaprof_test_map_params(f, 6, offsets, sizes);
		cudaprof_test_map_params(stub_fn, 6, offsets, sizes);
		cudaprof_test_map_code(CUDAPROF_TEST_CODE_STUB, stub, stub_fn);

		static unsigned char pointee[16];
		memset(pointee, 0xee, sizeof pointee);
		int32_t m = 1024, n = 2048, kk = 4097;
		float alpha = 1.5f;
		int64_t big = INT64_C(0x123456789);
		void *ptr = pointee;
		void *args[6] = {&m, &n, &kk, &alpha, &big, &ptr};

		struct { uint32_t correlation, nested; const void *func; CUfunction f; int launches; } cases[] = {
			{401, 401, lost, f, 1},
			{402, 9402, lost, f, 1},
			{403, 403, lost, refused, 1},
			{404, 404, stub, stub_fn, 1},
			{405, 405, lost, f, 0},
			{406, 406, lost, f, 2},
		};
		int fired = 0;
		for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
			cudaLaunchKernelExC_v11060_params rt = {0};
			rt.func = cases[i].func;
			rt.args = args;
			cuLaunchKernelEx_params ex = {0};
			ex.f = cases[i].f;
			ex.kernelParams = args;
			fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_v11060, CUPTI_API_ENTER, &rt, cases[i].correlation);
			for (int j = 0; j < cases[i].launches; j++) {
				fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx, CUPTI_API_ENTER, &ex, cases[i].nested);
				fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx, CUPTI_API_EXIT, &ex, cases[i].nested);
			}
			fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_v11060, CUPTI_API_EXIT, &rt, cases[i].correlation);
		}
		int offered = 0;
		for (uint32_t c = 401; c <= 406; c++) offered += cudaprof_test_offer_kernel(c);
		printf("{\"scenario\":\"args-nested\",\"offered\":%d,\"fired\":%d,\"param_info_calls\":%u,\"pointer\":%llu}\n",
			offered, fired, cudaprof_test_param_info_calls(), (unsigned long long)(uintptr_t)ptr);
		fflush(stdout);
		return 0;
	}
	/* graph-args instantiates and replays graphs whose kernel nodes take
	   the six-parameter kernel, M = 100 times the node's number at
	   instantiation, and updates them between replays. Ids and handles are
	   equal in the stub; executable node Xi was cloned from template node
	   Ti. The correlations:

	     10      cuGraphInstantiateWithFlags of E1: kernel nodes X1-X3 and
	             a memcpy node
	     11, 12  replays of E1
	     13      cuGraphExecKernelNodeSetParams of T1, M = 111
	     14      replay
	     15      cudaGraphExecKernelNodeSetParams of T2, M = 222, by its
	             nested cuGraphExecKernelNodeSetParams_v2 (16)
	     17      replay
	     18      cudaGraphExecKernelNodeSetParams of T3, a CUkernel, M = 333,
	             with no nested driver call
	     19      replay
	     20      cuGraphExecUpdate of E1
	     21      replay
	     22      cuGraphExecNodeSetParams of T1, M = 444
	     23      replay
	     24      cuGraphExecKernelNodeSetParams of a node E1 does not have
	     25      cudaGraphExecNodeSetParams of T2, with no nested driver call
	     26      replay
	     30      cuGraphInstantiateWithParams of E2: X4, device-updatable,
	             and X6, whose parameters the driver will not return
	     31      replay of E2, with a node no instantiation cloned, X77
	     40      cudaGraphInstantiateWithFlags of E3 for device launch, by
	             its nested cuGraphInstantiateWithFlags (41): X5
	     42      replay of E3
	     43      cudaGraphExecDestroy of E3, by cuGraphExecDestroy (44)
	     45      cuGraphExecKernelNodeSetParams of T5, now of no graph

	   Every graph-related callback reports whether the agent had it
	   enabled; the harness counts those in fired. */
	if (strcmp(scenario, "graph-args") == 0) {
		enum { D = CUPTI_CB_DOMAIN_DRIVER_API, R = CUPTI_CB_DOMAIN_RUNTIME_API, ENTER = CUPTI_API_ENTER, EXIT = CUPTI_API_EXIT };
		CUfunction f = (CUfunction)(uintptr_t)0x4100;
		CUkernel k = (CUkernel)(uintptr_t)0x2700;
		static const size_t offsets[6] = {0, 4, 8, 12, 16, 24}, sizes[6] = {4, 4, 4, 4, 8, 8};
		cudaprof_test_map_params(f, 6, offsets, sizes);
		cudaprof_test_map_params(k, 6, offsets, sizes);
		cudaprof_test_map_code(CUDAPROF_TEST_CODE_KERNEL, k, (const void *)(uintptr_t)0x1700);
#define NODE(n) ((CUgraphNode)(uintptr_t)(0x8100 + (n)))
#define TMPL(n) ((CUgraphNode)(uintptr_t)(0x7100 + (n)))
		CUgraphExec e1 = (CUgraphExec)(uintptr_t)0xe1, e2 = (CUgraphExec)(uintptr_t)0xe2, e3 = (CUgraphExec)(uintptr_t)0xe3;
		CUgraph graph = (CUgraph)(uintptr_t)0x51;

		static unsigned char pointee[16];
		memset(pointee, 0xee, sizeof pointee);
		static int32_t ms[8];
		int32_t n = 2048, kk = 4097;
		float alpha = 1.5f;
		int64_t big = INT64_C(0x123456789);
		void *ptr = pointee;
		static void *args[8][6];
		for (int i = 0; i < 8; i++) {
			ms[i] = 100 * i;
			args[i][0] = &ms[i];
			args[i][1] = &n;
			args[i][2] = &kk;
			args[i][3] = &alpha;
			args[i][4] = &big;
			args[i][5] = &ptr;
		}
		for (int i = 1; i <= 6; i++) {
			CUDA_KERNEL_NODE_PARAMS_v2 p = {0};
			p.gridDimX = (unsigned)i;
			p.gridDimY = p.gridDimZ = 1;
			p.blockDimX = 128;
			p.blockDimY = p.blockDimZ = 1;
			p.sharedMemBytes = 16u * (unsigned)i;
			p.kernelParams = args[i];
			if (i == 3) p.kern = k; else p.func = f;
			cudaprof_test_map_node(TMPL(i), &p, i == 4, i == 6 ? 400 : 0);
		}
		int fired = 0, clones = 0, kernels = 0;

		cuGraphInstantiateWithFlags_params inst1 = {&e1, graph, 0};
		fired += cudaprof_test_fire_api_result(D, CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithFlags, ENTER, &inst1, 10, 0);
		for (int i = 1; i <= 3; i++) clones += cudaprof_test_clone(e1, NODE(i), TMPL(i), CU_GRAPH_NODE_TYPE_KERNEL);
		clones += cudaprof_test_clone(e1, NODE(9), TMPL(9), CU_GRAPH_NODE_TYPE_MEMCPY);
		fired += cudaprof_test_fire_api_result(D, CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithFlags, EXIT, &inst1, 10, 0);
#define REPLAY(c) for (int i = 1; i <= 3; i++) kernels += cudaprof_test_offer_graph_kernel((c), 0x51, 0x8100 + i)
		REPLAY(11);
		REPLAY(12);

		int32_t m111 = 111, m222 = 222, m333 = 333, m444 = 444;
		void *a111[6] = {&m111, &n, &kk, &alpha, &big, &ptr}, *a222[6] = {&m222, &n, &kk, &alpha, &big, &ptr};
		void *a333[6] = {&m333, &n, &kk, &alpha, &big, &ptr}, *a444[6] = {&m444, &n, &kk, &alpha, &big, &ptr};
		CUDA_KERNEL_NODE_PARAMS_v1 v1 = {f, 7, 1, 1, 64, 1, 1, 0, a111, NULL};
		cuGraphExecKernelNodeSetParams_params set1 = {e1, TMPL(1), &v1};
		fired += cudaprof_test_fire_api_result(D, CUPTI_DRIVER_TRACE_CBID_cuGraphExecKernelNodeSetParams, ENTER, &set1, 13, 0);
		fired += cudaprof_test_fire_api_result(D, CUPTI_DRIVER_TRACE_CBID_cuGraphExecKernelNodeSetParams, EXIT, &set1, 13, 0);
		REPLAY(14);

		struct cudaKernelNodeParams rt2 = {(void *)f, {2, 1, 1}, {128, 1, 1}, 32, a222, NULL};
		cudaGraphExecKernelNodeSetParams_v10010_params rset2 = {e1, TMPL(2), &rt2};
		CUDA_KERNEL_NODE_PARAMS v2 = {0};
		v2.func = f;
		v2.gridDimX = 2; v2.gridDimY = v2.gridDimZ = 1;
		v2.blockDimX = 128; v2.blockDimY = v2.blockDimZ = 1;
		v2.sharedMemBytes = 32;
		v2.kernelParams = a222;
		cuGraphExecKernelNodeSetParams_v2_params set2 = {e1, TMPL(2), &v2};
		fired += cudaprof_test_fire_api_result(R, CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecKernelNodeSetParams_v10010, ENTER, &rset2, 15, 0);
		fired += cudaprof_test_fire_api_result(D, CUPTI_DRIVER_TRACE_CBID_cuGraphExecKernelNodeSetParams_v2, ENTER, &set2, 16, 0);
		fired += cudaprof_test_fire_api_result(D, CUPTI_DRIVER_TRACE_CBID_cuGraphExecKernelNodeSetParams_v2, EXIT, &set2, 16, 0);
		fired += cudaprof_test_fire_api_result(R, CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecKernelNodeSetParams_v10010, EXIT, &rset2, 15, 0);
		REPLAY(17);

		struct cudaKernelNodeParams rt3 = {(void *)k, {3, 1, 1}, {128, 1, 1}, 48, a333, NULL};
		cudaGraphExecKernelNodeSetParams_v10010_params rset3 = {e1, TMPL(3), &rt3};
		fired += cudaprof_test_fire_api_result(R, CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecKernelNodeSetParams_v10010, ENTER, &rset3, 18, 0);
		fired += cudaprof_test_fire_api_result(R, CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecKernelNodeSetParams_v10010, EXIT, &rset3, 18, 0);
		REPLAY(19);

		CUgraphExecUpdateResult result = 0;
		cuGraphExecUpdate_params update = {e1, graph, NULL, &result};
		fired += cudaprof_test_fire_api_result(D, CUPTI_DRIVER_TRACE_CBID_cuGraphExecUpdate, ENTER, &update, 20, 0);
		fired += cudaprof_test_fire_api_result(D, CUPTI_DRIVER_TRACE_CBID_cuGraphExecUpdate, EXIT, &update, 20, 0);
		REPLAY(21);

		CUgraphNodeParams np;
		memset(&np, 0, sizeof np);
		np.type = CU_GRAPH_NODE_TYPE_KERNEL;
		np.kernel.func = f;
		np.kernel.gridDimX = 4; np.kernel.gridDimY = np.kernel.gridDimZ = 1;
		np.kernel.blockDimX = 256; np.kernel.blockDimY = np.kernel.blockDimZ = 1;
		np.kernel.kernelParams = a444;
		cuGraphExecNodeSetParams_params nset = {e1, TMPL(1), &np};
		fired += cudaprof_test_fire_api_result(D, CUPTI_DRIVER_TRACE_CBID_cuGraphExecNodeSetParams, ENTER, &nset, 22, 0);
		fired += cudaprof_test_fire_api_result(D, CUPTI_DRIVER_TRACE_CBID_cuGraphExecNodeSetParams, EXIT, &nset, 22, 0);
		REPLAY(23);

		cuGraphExecKernelNodeSetParams_params stray = {e1, TMPL(77), &v1};
		fired += cudaprof_test_fire_api_result(D, CUPTI_DRIVER_TRACE_CBID_cuGraphExecKernelNodeSetParams, ENTER, &stray, 24, 0);
		fired += cudaprof_test_fire_api_result(D, CUPTI_DRIVER_TRACE_CBID_cuGraphExecKernelNodeSetParams, EXIT, &stray, 24, 0);
		cudaGraphExecNodeSetParams_v12020_params rnset = {e1, TMPL(2), NULL};
		fired += cudaprof_test_fire_api_result(R, CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecNodeSetParams_v12020, ENTER, &rnset, 25, 0);
		fired += cudaprof_test_fire_api_result(R, CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecNodeSetParams_v12020, EXIT, &rnset, 25, 0);
		REPLAY(26);

		CUDA_GRAPH_INSTANTIATE_PARAMS ip = {0};
		cuGraphInstantiateWithParams_params inst2 = {&e2, graph, &ip};
		fired += cudaprof_test_fire_api_result(D, CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithParams, ENTER, &inst2, 30, 0);
		clones += cudaprof_test_clone(e2, NODE(4), TMPL(4), CU_GRAPH_NODE_TYPE_KERNEL);
		clones += cudaprof_test_clone(e2, NODE(6), TMPL(6), CU_GRAPH_NODE_TYPE_KERNEL);
		fired += cudaprof_test_fire_api_result(D, CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithParams, EXIT, &inst2, 30, 0);
		kernels += cudaprof_test_offer_graph_kernel(31, 0x52, 0x8104);
		kernels += cudaprof_test_offer_graph_kernel(31, 0x52, 0x8106);
		kernels += cudaprof_test_offer_graph_kernel(31, 0x52, 0x8100 + 77);

		cudaGraphInstantiateWithFlags_v11040_params rinst3 = {&e3, graph, CUDA_GRAPH_INSTANTIATE_FLAG_DEVICE_LAUNCH};
		cuGraphInstantiateWithFlags_params inst3 = {&e3, graph, CUDA_GRAPH_INSTANTIATE_FLAG_DEVICE_LAUNCH};
		fired += cudaprof_test_fire_api_result(R, CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiateWithFlags_v11040, ENTER, &rinst3, 40, 0);
		fired += cudaprof_test_fire_api_result(D, CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithFlags, ENTER, &inst3, 41, 0);
		clones += cudaprof_test_clone(e3, NODE(5), TMPL(5), CU_GRAPH_NODE_TYPE_KERNEL);
		fired += cudaprof_test_fire_api_result(D, CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithFlags, EXIT, &inst3, 41, 0);
		fired += cudaprof_test_fire_api_result(R, CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiateWithFlags_v11040, EXIT, &rinst3, 40, 0);
		kernels += cudaprof_test_offer_graph_kernel(42, 0x53, 0x8105);
		cudaGraphExecDestroy_v10000_params rdestroy = {e3};
		cuGraphExecDestroy_params destroy = {e3};
		fired += cudaprof_test_fire_api_result(R, CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecDestroy_v10000, ENTER, &rdestroy, 43, 0);
		fired += cudaprof_test_fire_api_result(D, CUPTI_DRIVER_TRACE_CBID_cuGraphExecDestroy, ENTER, &destroy, 44, 0);
		fired += cudaprof_test_fire_api_result(D, CUPTI_DRIVER_TRACE_CBID_cuGraphExecDestroy, EXIT, &destroy, 44, 0);
		fired += cudaprof_test_fire_api_result(R, CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecDestroy_v10000, EXIT, &rdestroy, 43, 0);
		cuGraphExecKernelNodeSetParams_params gone = {e3, TMPL(5), &v1};
		fired += cudaprof_test_fire_api_result(D, CUPTI_DRIVER_TRACE_CBID_cuGraphExecKernelNodeSetParams, ENTER, &gone, 45, 0);
		fired += cudaprof_test_fire_api_result(D, CUPTI_DRIVER_TRACE_CBID_cuGraphExecKernelNodeSetParams, EXIT, &gone, 45, 0);
#undef REPLAY
#undef NODE
#undef TMPL
		printf("{\"scenario\":\"graph-args\",\"fired\":%d,\"clones\":%d,\"kernels\":%d,\"node_params_calls\":%u,\"param_info_calls\":%u,\"pointer\":%llu}\n",
			fired, clones, kernels, cudaprof_test_node_params_calls(), cudaprof_test_param_info_calls(), (unsigned long long)(uintptr_t)ptr);
		fflush(stdout);
		return 0;
	}
	/* args-queue fills the args queue at counts it chooses, with the drain
	   held so that nothing leaves the queue while it does. Run it with
	   CUDAPROF_ARGS_QUEUE=8. A 32-byte launch may take two parts and so
	   needs two free slots, and uses one; a 6000-byte extra buffer, cut to
	   4096, may take four and uses three.

	   Held:      501 big; 502-505 small; 506 big and 507-516 small find
	              no room. Of those eleven the drop list holds eight
	              (506-513), and 514-516 are unlisted.
	   Released, the drain empties the queue; held again:
	              517 and 518 big; 519 big finds no room; 520 small. */
	if (strcmp(scenario, "args-queue") == 0) {
		enum { D = CUPTI_CB_DOMAIN_DRIVER_API };
		CUfunction f = (CUfunction)(uintptr_t)0x4100;
		static const size_t offsets[6] = {0, 4, 8, 12, 16, 24}, sizes[6] = {4, 4, 4, 4, 8, 8};
		cudaprof_test_map_params(f, 6, offsets, sizes);
		int32_t m = 1024, n = 2048, kk = 4097;
		float alpha = 1.5f;
		int64_t big = INT64_C(0x123456789);
		void *ptr = NULL;
		void *args[6] = {&m, &n, &kk, &alpha, &big, &ptr};
		static unsigned char long_buffer[6000];
		for (size_t i = 0; i < sizeof long_buffer; i++) long_buffer[i] = (unsigned char)(i * 7);
		size_t long_size = sizeof long_buffer;
		void *long_extra[] = {CU_LAUNCH_PARAM_BUFFER_POINTER, long_buffer, CU_LAUNCH_PARAM_BUFFER_SIZE, &long_size, CU_LAUNCH_PARAM_END};
		cuLaunchKernel_params small = {0}, wide = {0};
		small.f = f;
		small.kernelParams = args;
		wide.f = f;
		wide.extra = long_extra;
		static const char plan[] = "BssssBssssssssss" "BBBs";
		int fired = 0;
		cudaprof_test_hold_drain(1);
		for (uint32_t i = 0; plan[i] != '\0'; i++) {
			if (i == 16) {
				cudaprof_test_hold_drain(0);
				if (cudaprof_test_args_idle(5000) != 0) return 2;
				cudaprof_test_hold_drain(1);
			}
			const cuLaunchKernel_params *p = plan[i] == 'B' ? &wide : &small;
			fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_ENTER, p, 501 + i);
			fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_EXIT, p, 501 + i);
			/* Give a drain the launch woke time to run: the hold must
			   keep it from taking anything. */
			struct timespec pause = {0, 1000000};
			nanosleep(&pause, NULL);
		}
		cudaprof_test_hold_drain(0);
		int offered = 0;
		for (uint32_t c = 501; c <= 520; c++) offered += cudaprof_test_offer_kernel(c);
		printf("{\"scenario\":\"args-queue\",\"offered\":%d,\"fired\":%d}\n", offered, fired);
		fflush(stdout);
		return 0;
	}
	/* finalize-ring-full finalizes with the ring full: it holds the drain,
	   offers kernel records one at a time until the ring holds as many as
	   it can, each admitted without a wait, then lets the drain go 20 ms
	   after finalization starts. Finalization's own records (the final
	   api_calls set) find the ring full; the drain frees it well inside
	   the admission deadline, so none needs to be dropped. */
	if (strcmp(scenario, "finalize-ring-full") == 0) {
		cudaprof_test_hold_drain(1);
		size_t capacity = 0;
		int offered = 0;
		for (uint32_t c = 1; c <= 65536 && cudaprof_test_pending(&capacity) < capacity; c++) offered += cudaprof_test_offer_kernel(c);
		size_t full = cudaprof_test_pending(&capacity);
		static unsigned delay_ms = 20;
		pthread_t releaser;
		if (pthread_create(&releaser, NULL, release_drain_after, &delay_ms) != 0) return 2;
		int rc = cudaprof_finalize();
		pthread_join(releaser, NULL);
		printf("{\"scenario\":\"finalize-ring-full\",\"offered\":%d,\"pending\":%zu,\"capacity\":%zu,\"finalize_rc\":%d}\n", offered, full, capacity, rc);
		fflush(stdout);
		return 0;
	}
	/* args-flood BUFFERS PER_BUFFER MAX floods the ring from this thread
	   with BUFFERS buffers of PER_BUFFER kernel records while a second
	   thread launches with arguments, up to MAX launches, until the flood
	   is done. Behind a held-back drain the flood waits for admission; the
	   launching thread must not. It reports both threads' ids and offers a
	   kernel record for every launch. */
	if (strcmp(scenario, "args-flood") == 0) {
		unsigned nbuf = arg_uint(argc, argv, 2, 6), per = arg_uint(argc, argv, 3, 3000), max = arg_uint(argc, argv, 4, 1500);
		uint64_t before = mono_ns();
		static const size_t offsets[6] = {0, 4, 8, 12, 16, 24}, sizes[6] = {4, 4, 4, 4, 8, 8};
		struct flood_launcher l = {.f = (CUfunction)(uintptr_t)0x4100, .max = max};
		cudaprof_test_map_params(l.f, 6, offsets, sizes);
		pthread_t launcher;
		if (pthread_create(&launcher, NULL, flood_launch, &l) != 0) return 2;
		int offered = 0, delivered = 0;
		for (unsigned i = 0; i < nbuf; i++) {
			int placed = cudaprof_test_offer(per, 0, 0, 0);
			if (placed > 0) { offered += placed; delivered++; }
		}
		atomic_store(&l.stop, 1);
		pthread_join(launcher, NULL);
		int kernels = cudaprof_test_offer_kernels(2000, l.launched);
		struct timespec pause = {0, 250 * 1000000L};
		nanosleep(&pause, NULL);
		uint64_t after = mono_ns();
		printf("{\"scenario\":\"args-flood\",\"offered\":%d,\"buffers\":%d,\"launches\":%u,\"fired\":%d,\"kernels\":%d,\"buffer_tid\":%llu,\"launch_tid\":%llu,\"mono_before\":%llu,\"mono_after\":%llu}\n",
			offered, delivered, l.launched, l.fired, kernels, (unsigned long long)control_tid(), (unsigned long long)l.tid, (unsigned long long)before, (unsigned long long)after);
		fflush(stdout);
		return 0;
	}
	/* diag BUFFERS PER_BUFFER LAUNCHES drives every span timing diagnostics
	   note: LAUNCHES driver launches of one six-parameter kernel, whose
	   arguments are copied and whose layout is asked for once; BUFFERS
	   buffers of PER_BUFFER kernel records, which a held-back drain turns
	   into admission waits; and, through the producer's interval flush, a
	   pause long enough for flushes and a periodic diag record. It reports
	   this process's CLOCK_MONOTONIC before and after, which every span of
	   the scenario's own work must lie between. */
	if (strcmp(scenario, "diag") == 0) {
		enum { D = CUPTI_CB_DOMAIN_DRIVER_API };
		unsigned nbuf = arg_uint(argc, argv, 2, 6), per = arg_uint(argc, argv, 3, 3000), launches = arg_uint(argc, argv, 4, 40);
		uint64_t before = mono_ns();
		CUfunction f = (CUfunction)(uintptr_t)0x4100;
		static const size_t offsets[6] = {0, 4, 8, 12, 16, 24}, sizes[6] = {4, 4, 4, 4, 8, 8};
		cudaprof_test_map_params(f, 6, offsets, sizes);
		int32_t m = 1024, n = 2048, kk = 4097;
		float alpha = 1.5f;
		int64_t big = INT64_C(0x123456789);
		void *ptr = NULL;
		void *args[6] = {&m, &n, &kk, &alpha, &big, &ptr};
		cuLaunchKernel_params launch = {0};
		launch.f = f;
		launch.kernelParams = args;
		int fired = 0;
		for (unsigned i = 0; i < launches; i++) {
			fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_ENTER, &launch, 1000 + i);
			fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_EXIT, &launch, 1000 + i);
		}
		int offered = 0, delivered = 0;
		for (unsigned i = 0; i < nbuf; i++) {
			int placed = cudaprof_test_offer(per, 0, 0, 0);
			if (placed > 0) { offered += placed; delivered++; }
		}
		struct timespec pause = {0, 250 * 1000000L};
		nanosleep(&pause, NULL);
		uint64_t after = mono_ns();
		printf("{\"scenario\":\"diag\",\"offered\":%d,\"buffers\":%d,\"fired\":%d,\"mono_before\":%llu,\"mono_after\":%llu}\n",
			offered, delivered, fired, (unsigned long long)before, (unsigned long long)after);
		fflush(stdout);
		return 0;
	}
	if (strcmp(scenario, "module-chains") == 0) {
		enum { D = CUPTI_CB_DOMAIN_DRIVER_API, R = CUPTI_CB_DOMAIN_RUNTIME_API };
		static const char image[16] = "\x7f" "ELF-test-cubin";
		int fired = 0;

		/* An eager library: the module loads inside cuLibraryLoadData. */
		CUlibrary lib1 = (CUlibrary)(uintptr_t)0x1000;
		cuLibraryLoadData_params load = {0};
		load.library = &lib1;
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLibraryLoadData, CUPTI_API_ENTER, &load, 1);
		fired += cudaprof_test_load_module(11, image, sizeof image);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLibraryLoadData, CUPTI_API_EXIT, &load, 1);
		CUkernel kern1 = (CUkernel)(uintptr_t)0x2000;
		cuLibraryGetKernel_params get = {&kern1, lib1, "k1"};
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLibraryGetKernel, CUPTI_API_ENTER, &get, 2);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLibraryGetKernel, CUPTI_API_EXIT, &get, 2);
		cuLaunchKernel_params launch = {0};
		launch.f = (CUfunction)kern1;
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_ENTER, &launch, 101);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_EXIT, &launch, 101);
		CUfunction fn1 = (CUfunction)(uintptr_t)0x3000;
		cuKernelGetFunction_params kf = {&fn1, kern1};
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuKernelGetFunction, CUPTI_API_ENTER, &kf, 3);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuKernelGetFunction, CUPTI_API_EXIT, &kf, 3);
		launch.f = fn1;
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_ENTER, &launch, 102);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_EXIT, &launch, 102);

		/* A lazy library: nothing loads until cuKernelGetFunction. */
		CUlibrary lib2 = (CUlibrary)(uintptr_t)0x1100;
		load.library = &lib2;
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLibraryLoadFromFile, CUPTI_API_ENTER, &load, 4);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLibraryLoadFromFile, CUPTI_API_EXIT, &load, 4);
		CUkernel kern2 = (CUkernel)(uintptr_t)0x2100;
		get.pKernel = &kern2;
		get.library = lib2;
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLibraryGetKernel, CUPTI_API_ENTER, &get, 5);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLibraryGetKernel, CUPTI_API_EXIT, &get, 5);
		CUfunction fn2 = (CUfunction)(uintptr_t)0x3100;
		kf.pFunc = &fn2;
		kf.kernel = kern2;
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuKernelGetFunction, CUPTI_API_ENTER, &kf, 6);
		fired += cudaprof_test_load_module(12, image, sizeof image);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuKernelGetFunction, CUPTI_API_EXIT, &kf, 6);
		launch.f = fn2;
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_ENTER, &launch, 103);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_EXIT, &launch, 103);
		cuLaunchKernelEx_params ex = {0};
		ex.f = (CUfunction)kern2;
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx, CUPTI_API_ENTER, &ex, 104);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx, CUPTI_API_EXIT, &ex, 104);

		/* A lazy library whose kernel is launched without a lookup. */
		CUlibrary lib3 = (CUlibrary)(uintptr_t)0x1200;
		load.library = &lib3;
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLibraryLoadData, CUPTI_API_ENTER, &load, 7);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLibraryLoadData, CUPTI_API_EXIT, &load, 7);
		CUkernel kern3 = (CUkernel)(uintptr_t)0x2200;
		get.pKernel = &kern3;
		get.library = lib3;
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLibraryGetKernel, CUPTI_API_ENTER, &get, 8);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLibraryGetKernel, CUPTI_API_EXIT, &get, 8);
		launch.f = (CUfunction)kern3;
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_ENTER, &launch, 105);
		fired += cudaprof_test_load_module(13, image, sizeof image);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_EXIT, &launch, 105);

		/* The runtime, which launches by host stub. */
		cudaLaunchKernel_v7000_params rt = {0};
		rt.func = (const void *)(uintptr_t)0x4000;
		fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000, CUPTI_API_ENTER, &rt, 106);
		fired += cudaprof_test_load_module(14, image, sizeof image);
		fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000, CUPTI_API_EXIT, &rt, 106);
		cudaLaunchKernelExC_v11060_params rtex = {0};
		rtex.func = rt.func;
		fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_v11060, CUPTI_API_ENTER, &rtex, 107);
		fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_v11060, CUPTI_API_EXIT, &rtex, 107);
		fired += cudaprof_test_load_module(15, image, sizeof image);
		rt.func = (const void *)(uintptr_t)0x5000;
		fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000, CUPTI_API_ENTER, &rt, 108);
		fired += cudaprof_test_fire_api(R, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000, CUPTI_API_EXIT, &rt, 108);

		/* The module API, unchanged. */
		CUmodule mod = (CUmodule)(uintptr_t)0x6000;
		cuModuleLoad_params ml = {&mod, "m.cubin"};
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuModuleLoad, CUPTI_API_ENTER, &ml, 9);
		fired += cudaprof_test_load_module(16, image, sizeof image);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuModuleLoad, CUPTI_API_EXIT, &ml, 9);
		CUfunction fn4 = (CUfunction)(uintptr_t)0x3300;
		cuModuleGetFunction_params mg = {&fn4, mod, "k4"};
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuModuleGetFunction, CUPTI_API_ENTER, &mg, 10);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuModuleGetFunction, CUPTI_API_EXIT, &mg, 10);
		launch.f = fn4;
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_ENTER, &launch, 109);
		fired += cudaprof_test_fire_api(D, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_EXIT, &launch, 109);

		int offered = 0;
		for (uint32_t c = 101; c <= 109; c++) offered += cudaprof_test_offer_kernel(c);
		printf("{\"scenario\":\"module-chains\",\"offered\":%d,\"fired\":%d}\n", offered, fired);
		fflush(stdout);
		return 0;
	}

	if (strcmp(scenario, "memcpy2") == 0) {
		uint32_t device = (uint32_t)arg_uint(argc, argv, 2, 0);
		uint32_t src_dev = (uint32_t)arg_uint(argc, argv, 3, 0);
		uint32_t dst_dev = (uint32_t)arg_uint(argc, argv, 4, 1);
		uint64_t bytes = argc > 5 ? strtoull(argv[5], NULL, 10) : 1048576ULL;
		const char *kname = argc > 6 && argv[6][0] != '\0' ? argv[6] : NULL;
		int offered = 0;
		if (kname != NULL) {
			offered += cudaprof_test_offer_named_kernel(kname, device, 1000000ULL, 1200000ULL, 10);
		}
		offered += cudaprof_test_offer_memcpy2(device, src_dev, dst_dev, bytes, 1210000ULL, 1310000ULL, 11);
		printf("{\"scenario\":\"memcpy2\",\"offered\":%d}\n", offered);
		fflush(stdout);
		return 0;
	}

	if (strcmp(scenario, "pcsampling") == 0) {
		unsigned ready_after = arg_uint(argc, argv, 2, 0);
		unsigned num_reasons = arg_uint(argc, argv, 3, 4);
		unsigned only_not_issued = arg_uint(argc, argv, 4, 0);
		/* load_pause_ms holds the module load back so that a sampler
		   started at context creation drains before the module, and the
		   CRC its samples carry, exist. */
		unsigned load_pause_ms = arg_uint(argc, argv, 5, 0);
		static const char image[16] = "\x7f" "ELF-test-cubin";
		CUcontext ctx = (CUcontext)(uintptr_t)0x7000;
		int fired = 0;

		cudaprof_test_configure_pcsampling((int)ready_after, (size_t)num_reasons, (int)only_not_issued);
		fired += cudaprof_test_create_context(ctx);
		if (load_pause_ms > 0) {
			struct timespec ts = {load_pause_ms / 1000, (long)(load_pause_ms % 1000) * 1000000L};
			nanosleep(&ts, NULL);
		}
		fired += cudaprof_test_load_module(22, image, sizeof image);
		fired += cudaprof_test_activate_context(ctx, CUPTI_DRIVER_TRACE_CBID_cuCtxSetCurrent);
		fired += cudaprof_test_launch_context(ctx, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel);
		int offered = cudaprof_test_offer_kernel(2);
		printf("{\"scenario\":\"pcsampling\",\"offered\":%d,\"fired\":%d,\"enable_calls\":%u,\"configured_reasons\":%zu}\n",
			offered, fired, cudaprof_test_pcsampling_enable_calls(), cudaprof_test_pcsampling_configured_reasons());
		fflush(stdout);
		return 0;
	}

	/* pcsampling-before-module starts sampling at context creation and waits
	   until the producer's drain thread has folded the stub's sample before
	   the module it belongs to loads: the order a periodic drain can take,
	   forced rather than left to scheduling. */
	if (strcmp(scenario, "pcsampling-before-module") == 0) {
		static const char image[16] = "\x7f" "ELF-test-cubin";
		CUcontext ctx = (CUcontext)(uintptr_t)0x7000;
		int fired = 0;

		cudaprof_test_configure_pcsampling(0, 4, 0);
		fired += cudaprof_test_create_context(ctx);
		fired += cudaprof_test_launch_context(ctx, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel);
		int drained = cudaprof_test_pcsampling_wait_drained(30000);
		fired += cudaprof_test_load_module(22, image, sizeof image);
		fired += cudaprof_test_activate_context(ctx, CUPTI_DRIVER_TRACE_CBID_cuCtxSetCurrent);
		fired += cudaprof_test_launch_context(ctx, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel);
		int offered = cudaprof_test_offer_kernel(2);
		printf("{\"scenario\":\"pcsampling-before-module\",\"offered\":%d,\"fired\":%d,\"enable_calls\":%u,\"configured_reasons\":%zu,\"drained_before_load\":%s}\n",
			offered, fired, cudaprof_test_pcsampling_enable_calls(), cudaprof_test_pcsampling_configured_reasons(), drained ? "true" : "false");
		fflush(stdout);
		return 0;
	}

	/* pcsampling-range creates the context before the range opens, as a
	   target that initializes CUDA and then calls cuProfilerStart does, and
	   launches inside the range. It reports how many kernel records the
	   producer accepted inside the range. */
	if (strcmp(scenario, "pcsampling-range") == 0) {
		static const char image[16] = "\x7f" "ELF-test-cubin";
		CUcontext ctx = (CUcontext)(uintptr_t)0x7000;
		int fired = 0;

		cudaprof_test_configure_pcsampling(0, 4, 0);
		fired += cudaprof_test_create_context(ctx);
		fired += cudaprof_test_load_module(22, image, sizeof image);
		fired += cudaprof_test_activate_context(ctx, CUPTI_DRIVER_TRACE_CBID_cuCtxSetCurrent);
		fired += cudaprof_test_fire_callback(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuProfilerStart, 1 /* API_EXIT */);
		fired += cudaprof_test_launch_context(ctx, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel);
		int offered = cudaprof_test_offer_kernel(2);
		fired += cudaprof_test_fire_callback(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuProfilerStop, 0 /* API_ENTER */);
		printf("{\"scenario\":\"pcsampling-range\",\"offered\":%d,\"fired\":%d,\"enable_calls\":%u,\"configured_reasons\":%zu}\n",
			offered, fired, cudaprof_test_pcsampling_enable_calls(), cudaprof_test_pcsampling_configured_reasons());
		fflush(stdout);
		return 0;
	}

	/* pcsampling-range-bursts exercises two capture-range bursts with PC
	   sampling enabled, verifying that hardware PC sampling stays stopped while
	   the range is closed, starts on burst 1 open, stops on burst 1 close, and
	   restarts cleanly on burst 2 open without re-enabling the context. */
	if (strcmp(scenario, "pcsampling-range-bursts") == 0) {
		static const char image[16] = "\x7f" "ELF-test-cubin";
		CUcontext ctx = (CUcontext)(uintptr_t)0x7000;
		int fired = 0;

		cudaprof_test_configure_pcsampling(0, 4, 0);
		fired += cudaprof_test_create_context(ctx);
		fired += cudaprof_test_load_module(22, image, sizeof image);
		fired += cudaprof_test_activate_context(ctx, CUPTI_DRIVER_TRACE_CBID_cuCtxSetCurrent);
		int started_before = cudaprof_test_pcsampling_started();
		fired += cudaprof_test_fire_callback(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuProfilerStart, 1 /* API_EXIT */);
		int started_in_burst1 = cudaprof_test_pcsampling_started();
		fired += cudaprof_test_launch_context(ctx, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel);
		int offered = cudaprof_test_offer_kernel(2);
		fired += cudaprof_test_fire_callback(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuProfilerStop, 0 /* API_ENTER */);
		int started_between = cudaprof_test_pcsampling_started();
		fired += cudaprof_test_fire_callback(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuProfilerStart, 1 /* API_EXIT */);
		int started_in_burst2 = cudaprof_test_pcsampling_started();
		fired += cudaprof_test_launch_context(ctx, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel);
		offered += cudaprof_test_offer_kernel(3);
		fired += cudaprof_test_fire_callback(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuProfilerStop, 0 /* API_ENTER */);
		int started_after = cudaprof_test_pcsampling_started();
		printf("{\"scenario\":\"pcsampling-range-bursts\",\"offered\":%d,\"fired\":%d,\"enable_calls\":%u,\"start_calls\":%u,\"stop_calls\":%u,\"started_before\":%d,\"started_in_burst1\":%d,\"started_between\":%d,\"started_in_burst2\":%d,\"started_after\":%d}\n",
			offered, fired,
			cudaprof_test_pcsampling_enable_calls(),
			cudaprof_test_pcsampling_start_calls(),
			cudaprof_test_pcsampling_stop_calls(),
			started_before, started_in_burst1, started_between, started_in_burst2, started_after);
		fflush(stdout);
		return 0;
	}

	/* pmsampling-range-bursts exercises PM sampling across two capture-range
	   bursts (or ungated when arg 2 is "ungated"): under a capture range, PM
	   sampling defers configuration until the first range open (after activity
	   kinds are enabled), starts hardware collection on range open, stops on
	   range close without tearing down the PM object, and restarts cleanly on
	   burst 2. */
	if (strcmp(scenario, "pmsampling-preexisting-graph-capture") == 0) {
		CUcontext ctx = (CUcontext)(uintptr_t)0x7000;
		CUstream stream = (CUstream)(uintptr_t)0x9000;
		cuLaunchKernel_params launch = {.hStream = stream};
		cudaprof_test_configure_pmsampling(1);
		cudaprof_test_create_context(ctx);
		cudaprof_test_fire_callback(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuProfilerStart, CUPTI_API_EXIT);
		/* Model a capture which never delivered BeginCapture to the agent. */
		cudaprof_test_set_capturing(stream, CU_STREAM_CAPTURE_STATUS_ACTIVE, 0);
		if (!cudaprof_test_fire_api_result(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_ENTER, &launch, 1, 0)) return 2;
		if (cudaprof_test_capture_queries() == 0 || cudaprof_test_capture_violations() != 0 ||
		    cudaprof_test_pmsampling_enable_calls() != 0) return 3;
		cudaprof_test_set_capturing(stream, CU_STREAM_CAPTURE_STATUS_NONE, 0);
		cudaprof_test_fire_api_result(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_ENTER, &launch, 2, 0);
		if (cudaprof_test_pmsampling_enable_calls() != 1) return 4;
		cudaprof_test_offer_kernel(1);
		cudaprof_test_fire_callback(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuProfilerStop, CUPTI_API_ENTER);
		printf("{\"scenario\":\"pmsampling-preexisting-graph-capture\"}\n");
		return 0;
	}
	if (strcmp(scenario, "pmsampling-graph-capture") == 0) {
		CUcontext ctx = (CUcontext)(uintptr_t)0x7000;
		cudaprof_test_configure_pmsampling(1);
		cudaprof_test_create_context(ctx);
		cudaprof_test_fire_callback(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuProfilerStart, CUPTI_API_EXIT);
		const unsigned begin = CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture_v2;
		const unsigned end = CUPTI_DRIVER_TRACE_CBID_cuStreamEndCapture;
		cudaprof_test_fire_api_result(CUPTI_CB_DOMAIN_DRIVER_API, begin, CUPTI_API_ENTER, NULL, 1, 0);
		cudaprof_test_fire_api_result(CUPTI_CB_DOMAIN_DRIVER_API, begin, CUPTI_API_EXIT, NULL, 1, 1);
		cudaprof_test_fire_api_result(CUPTI_CB_DOMAIN_DRIVER_API, begin, CUPTI_API_ENTER, NULL, 2, 0);
		cudaprof_test_fire_api_result(CUPTI_CB_DOMAIN_DRIVER_API, begin, CUPTI_API_EXIT, NULL, 2, 0);
		cudaprof_test_launch_context(ctx, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel);
		if (cudaprof_test_pmsampling_enable_calls() != 0) return 3;
		cudaprof_test_fire_api_result(CUPTI_CB_DOMAIN_DRIVER_API, end, CUPTI_API_EXIT, NULL, 3, 0);
		cudaprof_test_launch_context(ctx, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel);
		if (cudaprof_test_pmsampling_enable_calls() != 1) return 4;
		cudaprof_test_offer_kernel(1);
		cudaprof_test_fire_callback(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuProfilerStop, CUPTI_API_ENTER);
		printf("{\"scenario\":\"pmsampling-graph-capture\"}\n");
		return 0;
	}
	if (strcmp(scenario, "pmsampling-range-bursts") == 0) {
		int ungated = argc > 2 && strcmp(argv[2], "ungated") == 0;
		CUcontext ctx = (CUcontext)(uintptr_t)0x7000;
		int fired = 0;

		cudaprof_test_configure_pmsampling(1);
		fired += cudaprof_test_create_context(ctx);
		int host_prepared_before = cudaprof_test_pmsampling_host_prepared();
		int clock_calibrated_before = cudaprof_test_pmsampling_clock_calibrated();
		unsigned clock_calibrations_before = cudaprof_test_pmsampling_clock_calibrations();
		int enabled_before = cudaprof_test_pmsampling_enabled();
		int enabled_after_start = enabled_before;
		int started_before = cudaprof_test_pmsampling_started();
		int started_in_burst1 = started_before;
		int started_between = started_before;
		int started_in_burst2 = started_before;
		int started_after = started_before;
		int offered = 0;
		if (ungated) {
			offered += cudaprof_test_offer_kernel(2);
		} else {
			fired += cudaprof_test_fire_callback(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuProfilerStart, 1 /* API_EXIT */);
			enabled_after_start = cudaprof_test_pmsampling_enabled();
			started_in_burst1 = cudaprof_test_pmsampling_started();
			fired += cudaprof_test_launch_context(ctx, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel);
			if (!started_in_burst1) started_in_burst1 = cudaprof_test_pmsampling_started();
			offered += cudaprof_test_offer_kernel(2);
			fired += cudaprof_test_fire_callback(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuProfilerStop, 0 /* API_ENTER */);
			started_between = cudaprof_test_pmsampling_started();
			fired += cudaprof_test_fire_callback(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuProfilerStart, 1 /* API_EXIT */);
			started_in_burst2 = cudaprof_test_pmsampling_started();
			fired += cudaprof_test_launch_context(ctx, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel);
			offered += cudaprof_test_offer_kernel(3);
			fired += cudaprof_test_fire_callback(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuProfilerStop, 0 /* API_ENTER */);
			started_after = cudaprof_test_pmsampling_started();
		}
		int enabled_after = cudaprof_test_pmsampling_enabled();
		unsigned clock_calibrations_after = cudaprof_test_pmsampling_clock_calibrations();
		printf("{\"scenario\":\"pmsampling-range-bursts\",\"offered\":%d,\"fired\":%d,\"enable_calls\":%u,\"start_calls\":%u,\"stop_calls\":%u,\"disable_calls\":%u,\"enabled_before\":%d,\"enabled_after_start\":%d,\"started_before\":%d,\"started_in_burst1\":%d,\"started_between\":%d,\"started_in_burst2\":%d,\"started_after\":%d,\"enabled_after\":%d,\"host_prepared_before\":%d,\"clock_calibrated_before\":%d,\"clock_calibrations_before\":%u,\"clock_calibrations_after\":%u}\n",
			offered, fired,
			cudaprof_test_pmsampling_enable_calls(),
			cudaprof_test_pmsampling_start_calls(),
			cudaprof_test_pmsampling_stop_calls(),
			cudaprof_test_pmsampling_disable_calls(),
			enabled_before, enabled_after_start, started_before, started_in_burst1, started_between, started_in_burst2, started_after, enabled_after,
			host_prepared_before, clock_calibrated_before, clock_calibrations_before, clock_calibrations_after);
		fflush(stdout);
		return 0;
	}

	/* host-sample idles while the producer's own host-state sampler runs.
	   The sampler reads whatever CUDAPROF_HOST_SAMPLE_ROOT names, so this
	   scenario deliberately does no CUPTI work: the thread set under test is
	   the fixture's, not this process's, and offering activity records here
	   would only add noise to the journal the control decodes. */
	if (strcmp(scenario, "host-sample") == 0) {
		unsigned millis = arg_uint(argc, argv, 2, 200);
		struct timespec ts = {millis / 1000u, (long)(millis % 1000u) * 1000000L};
		nanosleep(&ts, NULL);
		printf("{\"scenario\":\"host-sample\",\"slept_millis\":%u}\n", millis);
		fflush(stdout);
		return 0;
	}

	/* finalize-export drives cudaprof_finalize, the entry point a host calls
	   when its runtime will leave by exit_group. The scenario ends that way on
	   purpose, so the journal can only be complete if the call itself
	   completed it. The offers after the call must find every entry point
	   shut, and the second call must report the same finalized capture without
	   writing a second finalized record. */
	if (strcmp(scenario, "finalize-export") == 0) {
		int offered = cudaprof_test_offer_markers(buffers, buffers, buffers, 0, markers);
		int rc = cudaprof_finalize();
		int after = cudaprof_test_offer_markers(buffers, buffers, buffers, 0, markers);
		int again = cudaprof_finalize();
		printf("{\"scenario\":\"finalize-export\",\"offered\":%d,\"after\":%d,"
			"\"finalize_rc\":%d,\"finalize_rc_again\":%d}\n", offered, after, rc, again);
		fflush(stdout);
		_exit(0);
	}

	/* flush-interval is the target that cooperates with nothing: it never
	   fills a CUPTI buffer, never reaches the profiler API, and leaves by
	   exit_group. Its records sit staged inside the stub until something
	   flushes, so the journal holds them only if the producer's own interval
	   flush ran. The wait is several intervals long; the flush count says how
	   many actually happened. */
	if (strcmp(scenario, "flush-interval") == 0) {
		cudaprof_test_stage_for_flush(buffers, buffers, buffers);
		unsigned wait_ms = arg_uint(argc, argv, 6, 400);
		struct timespec ts = {wait_ms / 1000u, (long)(wait_ms % 1000u) * 1000000L};
		nanosleep(&ts, NULL);
		printf("{\"scenario\":\"flush-interval\",\"offered\":%u,\"flushes\":%u}\n",
			cudaprof_test_flush_delivered(), cudaprof_test_flush_count());
		fflush(stdout);
		_exit(0);
	}

	/* finalize-request is the worker a serving framework ends with SIGKILL.
	   Its records sit staged inside the stub, as they sit inside CUPTI in a
	   run whose buffers never fill, and it reaches no exit path at all: it
	   kills itself. The journal can therefore be finalized only by the
	   request watcher, and only if the request file appeared first. The
	   scenario stands in for the controller too, creating the file
	   request_ms in; zero never asks, which is the kill-before-finalize arm.
	   The offers after the wait must find every entry point shut. */
	if (strcmp(scenario, "finalize-request") == 0) {
		cudaprof_test_stage_for_flush(buffers, buffers, buffers);
		unsigned request_ms = arg_uint(argc, argv, 6, 0);
		unsigned wait_ms = arg_uint(argc, argv, 7, 400);
		const char *path = getenv("CUDAPROF_FINALIZE_REQUEST");
		if (request_ms != 0 && path != NULL && *path != '\0') {
			struct timespec before = {request_ms / 1000u, (long)(request_ms % 1000u) * 1000000L};
			nanosleep(&before, NULL);
			FILE *f = fopen(path, "w");
			if (f == NULL) { fprintf(stderr, "create %s: %s\n", path, strerror(errno)); return 2; }
			fclose(f);
		}
		struct timespec ts = {wait_ms / 1000u, (long)(wait_ms % 1000u) * 1000000L};
		nanosleep(&ts, NULL);
		unsigned delivered = cudaprof_test_flush_delivered();
		int after = cudaprof_test_offer_markers(buffers, buffers, buffers, 0, markers);
		printf("{\"scenario\":\"finalize-request\",\"offered\":%u,\"flushes\":%u,\"after\":%d}\n",
			delivered, cudaprof_test_flush_count(), after);
		fflush(stdout);
		kill(getpid(), SIGKILL);
		pause();
	}

	pthread_t trigger_id = 0;
	struct trigger t = {0, 0};
	if (strcmp(scenario, "clobber") == 0 || strcmp(scenario, "fork-inert-clobber") == 0 ||
	    strcmp(scenario, "runtime-exit") == 0 || strcmp(scenario, "runtime-exit-finalize") == 0) {
		struct sigaction sa;
		memset(&sa, 0, sizeof(sa));
		sa.sa_handler = app_sigterm;
		sigemptyset(&sa.sa_mask);
		if (sigaction(SIGTERM, &sa, NULL) != 0) { fprintf(stderr, "install app handler: %s\n", strerror(errno)); return 2; }
		if (strcmp(scenario, "clobber") == 0) {
			t.signo = SIGTERM;
			t.delay_micros = arg_uint(argc, argv, 6, 20000);
		}
	}
	else if (strcmp(scenario, "race") == 0) { t.signo = SIGTERM; t.delay_micros = arg_uint(argc, argv, 6, 20000); }
	else if (strcmp(scenario, "forced-kill") == 0) { t.signo = SIGKILL; t.delay_micros = arg_uint(argc, argv, 6, 20000); }
	if (t.signo != 0 && pthread_create(&trigger_id, NULL, trigger_thread, &t) != 0) {
		fprintf(stderr, "trigger thread: %s\n", strerror(errno));
		return 2;
	}

	long offered = 0, exhausted = 0;
	if (strcmp(scenario, "sustained-acked") == 0) {
		if (run_acked_offers(plans, threads, &offered, &exhausted) != 0) {
			fprintf(stderr, "drain did not acknowledge sustained offers\n");
			return 2;
		}
	} else {
		run_offers(plans, threads, &offered, &exhausted);
	}
	if (trigger_id) pthread_join(trigger_id, NULL);

	/* A forked child inherits the agent but not its drain thread. It must
	   exit on its own rather than hang finalizing, and must leave the
	   parent's journal alone. The child exits through exit(3) so the ELF
	   destructor and atexit handler both run; _exit would skip the path
	   under test. */
	int child_exited = 0, child_status = -1;
	/* runtime-exit-fork: the child leaves the way its parent will, through
	   exit_group, and with a status of its own so the control can see that
	   the status got through. */
	/* runtime-exit-exec: the child execs this harness again as a runtime-exit
	   target, so it loads an agent of its own under the filter the parent
	   installed. Its report goes nowhere; the control reads its journal. */
	if (strcmp(scenario, "fork") == 0 || strcmp(scenario, "runtime-exit-fork") == 0 || strcmp(scenario, "runtime-exit-exec") == 0) {
		pid_t pid = fork();
		if (pid == 0) {
			if (strcmp(scenario, "runtime-exit-fork") == 0) _exit(5);
			if (strcmp(scenario, "runtime-exit-exec") == 0) {
				int null = open("/dev/null", O_WRONLY);
				if (null < 0 || dup2(null, 1) < 0) _exit(6);
				char n[4][16];
				snprintf(n[0], sizeof n[0], "%u", threads);
				snprintf(n[1], sizeof n[1], "%u", buffers);
				snprintf(n[2], sizeof n[2], "%u", per_buffer);
				snprintf(n[3], sizeof n[3], "%u", pause_micros);
				char *args[] = {argv[0], "runtime-exit", n[0], n[1], n[2], n[3], NULL};
				execv("/proc/self/exe", args);
				_exit(6);
			}
			exit(0);
		}
		if (pid < 0) { fprintf(stderr, "fork: %s\n", strerror(errno)); return 2; }
		for (int i = 0; i < 500; i++) {
			pid_t got = waitpid(pid, &child_status, WNOHANG);
			if (got == pid) { child_exited = 1; break; }
			if (got < 0) break;
			struct timespec ts = {0, 10000000L};
			nanosleep(&ts, NULL);
		}
		if (!child_exited) kill(pid, SIGKILL);
	}


	/* Fork inertness, the narrow question 6DE59D5A asked. The child probes
	   every entry point it inherited and hands the numbers back, then raises
	   SIGTERM at itself. Two things are under test at once: the child must be
	   refused a buffer, refused both external wrappers, and hold neither the
	   parent's journal nor either end of its termination pipe; and the child's
	   SIGTERM must kill the child by the disposition the target had before
	   load without waking the parent's terminator. The parent proves the
	   second half by signalling itself afterwards and still finalizing, which
	   it cannot do if the child's signal already consumed its pipe byte. */
	struct child_probe probe = {-1, -1, -1, -1, -1};
	int parent_journal_fds = count_fds("/capture.journal", NULL);
	int parent_pipe_fds = count_fds(NULL, "pipe:");
	int probe_read = 0;
	int child_signaled = 0, child_termsig = -1;
	int parent_push_result = -1, parent_pop_result = -1;
	if (strcmp(scenario, "fork-inert") == 0) {
		/* Probe the wrappers in the parent first. Without this the child's
		   refusal would prove nothing: these wrappers also refuse a run that
		   never had external correlation enabled at all. */
		uint64_t parent_popped = 0;
		parent_push_result = (int)cudaprof_push_external(1, 98);
		parent_pop_result = (int)cudaprof_pop_external(1, &parent_popped);
		int report[2];
		if (pipe(report) != 0) { fprintf(stderr, "pipe: %s\n", strerror(errno)); return 2; }
		pid_t pid = fork();
		if (pid == 0) {
			close(report[0]);
			struct child_probe p;
			p.buffer_granted = cudaprof_test_request_buffer();
			uint64_t popped = 0;
			p.push_result = (int)cudaprof_push_external(1, 99);
			p.pop_result = (int)cudaprof_pop_external(1, &popped);
			p.journal_fds = count_fds("/capture.journal", NULL);
			p.pipe_fds = count_fds(NULL, "pipe:");
			/* The report pipe the child just inherited and still holds is one
			   of the pipe descriptors it counts; discount it so the number
			   means the producer's pipe alone. */
			if (p.pipe_fds > 0) p.pipe_fds--;
			ssize_t w = write(report[1], &p, sizeof(p));
			(void)w;
			close(report[1]);
			raise(SIGTERM);
			/* Only reached if SIGTERM was not restored to a disposition that
			   ends the child; the nonzero exit distinguishes that from a
			   child killed by the signal. */
			_exit(9);
		}
		if (pid < 0) { fprintf(stderr, "fork: %s\n", strerror(errno)); return 2; }
		close(report[1]);
		if (read(report[0], &probe, sizeof(probe)) == (ssize_t)sizeof(probe)) probe_read = 1;
		close(report[0]);
		if (waitpid(pid, &child_status, 0) == pid) {
			child_exited = WIFEXITED(child_status);
			child_signaled = WIFSIGNALED(child_status);
			if (child_signaled) child_termsig = WTERMSIG(child_status);
		}
	}
	/* An application handler installed after the producer loaded belongs to
	   the application. The child must inherit it untouched: restoring the
	   producer's saved disposition there would replace the target's handler
	   with SIG_DFL and change how the child terminates, which is the one thing
	   the producer promises never to do. The child raises SIGTERM at itself
	   and exits 5 only if the application's handler ran. */
	if (strcmp(scenario, "fork-inert-clobber") == 0) {
		uint64_t parent_popped = 0;
		parent_push_result = (int)cudaprof_push_external(1, 96);
		parent_pop_result = (int)cudaprof_pop_external(1, &parent_popped);
		int report[2];
		if (pipe(report) != 0) { fprintf(stderr, "pipe: %s\n", strerror(errno)); return 2; }
		pid_t pid = fork();
		if (pid == 0) {
			close(report[0]);
			struct child_probe p;
			p.buffer_granted = cudaprof_test_request_buffer();
			uint64_t popped = 0;
			p.push_result = (int)cudaprof_push_external(1, 97);
			p.pop_result = (int)cudaprof_pop_external(1, &popped);
			p.journal_fds = count_fds("/capture.journal", NULL);
			p.pipe_fds = count_fds(NULL, "pipe:");
			if (p.pipe_fds > 0) p.pipe_fds--;
			ssize_t w = write(report[1], &p, sizeof(p));
			(void)w;
			close(report[1]);
			raise(SIGTERM);
			_exit(app_terminated ? 5 : 6);
		}
		if (pid < 0) { fprintf(stderr, "fork: %s\n", strerror(errno)); return 2; }
		close(report[1]);
		if (read(report[0], &probe, sizeof(probe)) == (ssize_t)sizeof(probe)) probe_read = 1;
		close(report[0]);
		if (waitpid(pid, &child_status, 0) == pid) {
			child_exited = WIFEXITED(child_status);
			child_signaled = WIFSIGNALED(child_status);
			if (child_signaled) child_termsig = WTERMSIG(child_status);
			if (child_exited) child_status = WEXITSTATUS(child_status);
		}
	}

	printf("{\"scenario\":\"%s\",\"threads\":%u,\"buffers\":%u,\"per_buffer\":%u,\"offered\":%ld,\"pool_exhausted\":%ld,\"app_terminated\":%d,\"child_exited\":%d,\"child_status\":%d,\"child_signaled\":%d,\"child_termsig\":%d,\"probe_read\":%d,\"parent_push_result\":%d,\"parent_pop_result\":%d,\"parent_journal_fds\":%d,\"parent_pipe_fds\":%d,\"child_buffer_granted\":%d,\"child_push_result\":%d,\"child_pop_result\":%d,\"child_journal_fds\":%d,\"child_pipe_fds\":%d}\n",
		scenario, threads, buffers, per_buffer, offered, exhausted, app_terminated ? 1 : 0, child_exited, child_status,
		child_signaled, child_termsig, probe_read, parent_push_result, parent_pop_result, parent_journal_fds, parent_pipe_fds,
		probe.buffer_granted, probe.push_result, probe.pop_result, probe.journal_fds, probe.pipe_fds);
	fflush(stdout);
	if (strcmp(scenario, "fork-inert") == 0) {
		/* The parent's own termination service must have survived the child's
		   signal: this SIGTERM has to reach the producer's handler, wake its
		   terminator, and finalize the journal. */
		raise(SIGTERM);
		for (int i = 0; i < 100; i++) { struct timespec ts = {0, 100000000L}; nanosleep(&ts, NULL); }
	}
	if (strcmp(scenario, "clobber") == 0) {
		/* The target owns SIGTERM now, so it winds down the way it always
		   would and the producer finalizes from atexit. */
		for (int i = 0; i < 100 && !app_terminated; i++) { struct timespec ts = {0, 10000000L}; nanosleep(&ts, NULL); }
		return app_terminated ? 7 : 8;
	}
	/* Stands in for a language runtime: it owns SIGTERM, and it leaves through
	   the exit_group syscall rather than through exit(3), so neither the ELF
	   destructor nor atexit runs. _exit(2) is that shape -- Go reaches it by
	   issuing the syscall itself, which is not something a C control can do
	   portably, but the agent cannot tell the difference: what matters is that
	   libc's exit sequence does not run.

	   The two arms differ by one call. Without it the journal ends unfinalized
	   with no activity, which is the defect. With it the target finalizes for
	   itself, which is the only route left once the other three are gone. */
	if (strcmp(scenario, "runtime-exit") == 0 || strcmp(scenario, "runtime-exit-finalize") == 0) {
		if (strcmp(scenario, "runtime-exit-finalize") == 0) cudaprof_finalize();
		_exit(0);
	}
	/* crash-trace makes argv[2] driver API calls, enter and exit, the last
	   one left open, then dies: by a fault with argv[3] 0, which the kernel
	   raises again when the handler returns, otherwise by raise(SIGSEGV),
	   which nothing raises again unless the handler does. */
	if (strcmp(scenario, "crash-trace") == 0) {
		unsigned calls = arg_uint(argc, argv, 2, 3);
		unsigned raised = arg_uint(argc, argv, 3, 0);
		int fired = 0;
		cuLaunchKernel_params launch = {0};
		for (unsigned i = 1; i <= calls; i++) {
			fired += cudaprof_test_fire_api(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_ENTER, &launch, i);
			if (i < calls) fired += cudaprof_test_fire_api(CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_API_EXIT, &launch, i);
		}
		printf("{\"scenario\":\"crash-trace\",\"fired\":%d}\n", fired);
		fflush(stdout);
		if (raised) raise(SIGSEGV);
		else *(volatile int *)(uintptr_t)8 = 1;
		_exit(1);
	}
	/* finalize-crash finalizes its journal and then fails the way a Go target
	   that crashed under --finalize=exit-group does: with argv[6] 0 it dies by
	   SIGSEGV, otherwise it exits with that status. The journal is complete,
	   so only the target's own status says the run did not finish. */
	if (strcmp(scenario, "finalize-crash") == 0) {
		cudaprof_finalize();
		unsigned status = arg_uint(argc, argv, 6, 0);
		if (status != 0) _exit((int)status);
		signal(SIGSEGV, SIG_DFL);
		raise(SIGSEGV);
		_exit(1);
	}
	/* A status other than 0, so the control can tell the target's own status
	   from one the producer made up. */
	if (strcmp(scenario, "runtime-exit-fork") == 0 || strcmp(scenario, "runtime-exit-exec") == 0) _exit(3);
	if (strcmp(scenario, "race") == 0 || strcmp(scenario, "forced-kill") == 0) {
		/* Stay alive so the signal decides how the process ends. */
		for (int i = 0; i < 100; i++) { struct timespec ts = {0, 100000000L}; nanosleep(&ts, NULL); }
	}
	return 0;
}
