/* Hardware counters per kernel, from sampled launches.

   One profiler range per launch costs about 2 ms a launch (measured on a
   GB10), so the range profiler is enabled on the context and started only
   around a bounded number of launches of each kernel name. Enabled and not
   started it costs nothing measurable; a sampled launch costs about 9 ms:
   synchronize, start, the launch, synchronize, stop.

   A configuration that needs several passes takes one pass from each
   successive sampled launch of the same kernel, into one counter image. The
   application's own repetition is the replay, so nothing is restored and no
   kernel runs twice. That assumes the launches of one kernel name are alike;
   the reader sees how many launches each value came from.

   The profiler object keeps one pass position for the context and cycles
   through it whatever passIndex a later SetConfig names (measured: a second
   kernel's first pass came back as the last pass of the first kernel's
   set). So while one kernel's set is open no other kernel is sampled, and a
   set whose kernel does not launch again soon is abandoned by disabling and
   enabling the profiler, which returns the position to zero and costs
   about 13 ms.

   The controller builds the configuration images and evaluates the counter
   images; this file only collects. CUDAPROF_METRICS names a directory the
   controller filled before it knew the device: request.txt, and for each
   chip it could configure a directory named for the chip holding
   config.bin, names.txt and a request.txt giving the pass count. The agent
   reads its context's chip name at the first sample, when the target has
   CUDA running anyway, takes that chip's directory and reports the name;
   the controller starts no CUDA of its own to learn it. Nothing
   here writes the journal: results go to that directory as
   metrics-PID-GENERATION.json and one counter image per completed set, at
   finalization. A counter image is opaque and its evaluator does not check
   it, so each file starts with a header saying what produced it: the CUPTI
   version and the chip. The controller refuses one it cannot evaluate. A failure of any step is
   recorded there and never fails the capture.

   Included by cupti_agent.c after its helpers; not a standalone header. */

#if defined(__has_include)
#if __has_include(<cupti_range_profiler.h>)
#include <cupti_profiler_target.h>
#include <cupti_range_profiler.h>
#define CUDAPROF_METRICS_API 1
#include <regex.h>
#endif
#endif

static int metrics_requested;
static char metrics_reason[160]; /* why nothing was collected, when nothing was */
static char metrics_out[PATH_MAX];

static void metrics_refuse(const char *why) {
	if (metrics_reason[0] == '\0') snprintf(metrics_reason, sizeof(metrics_reason), "%s", why);
}

/* metrics_directory reads the request's one variable: the directory that
   holds the request and takes the results. Unset, empty, 0 and off mean
   no metrics. */
static int metrics_directory(void) {
	const char *dir = getenv("CUDAPROF_METRICS");
	if (dir == NULL || *dir == '\0' || strcmp(dir, "0") == 0 || strcmp(dir, "off") == 0) return 0;
	metrics_requested = 1;
	if (strlen(dir) >= sizeof(metrics_out) - 64) { metrics_refuse("directory name too long"); return 0; }
	snprintf(metrics_out, sizeof(metrics_out), "%s", dir);
	return 1;
}

#ifdef CUDAPROF_METRICS_API

#define METRICS_KERNELS 1024
#define METRICS_NAME 256
#define METRICS_NAMES_MAX 64
#define METRICS_PASSES_MAX 16
#define METRICS_SETS_MAX 4096
#define METRICS_FLAGGED_MAX 65536
#define METRICS_IMAGE_MAX (64u << 20)

enum { METRICS_ACTIVE, METRICS_FAILED, METRICS_EXCLUDED };

struct metrics_kernel {
	char name[METRICS_NAME];
	uint64_t launches;
	uint32_t sets;      /* completed sets */
	uint32_t pass;      /* next pass of the set in progress */
	uint32_t discarded; /* samples dropped: another launch ran inside them */
	uint32_t abandoned; /* sets given up: the kernel did not launch again in time */
	int state;
	char failed_op[48];
	int failed_result;
	uint8_t *image; /* the set in progress */
};

struct metrics_set {
	uint32_t kernel;
	uint32_t passes;
	uint64_t ranges;
	uint32_t context_uid;
	uint32_t correlation_id;
	uint64_t ns;
	uint8_t *image;
};

static int metrics_ready;        /* request loaded */
static int metrics_enabled;      /* range profiler enabled on metrics_ctx */
static uint8_t *metrics_config;
/* The profiler object keeps the counter image it was configured with, and
   a started range or a decode may reach it. An image the sampler is done
   with is freed only once the object cannot reach it: after the object is
   disabled, or configured with another image, which this code assumes
   lets go of the old one; until then it is kept as metrics_retired. An
   image whose sample was dropped with its range started is kept until a
   restart ends the range, or until the process exits.

   A teardown that fails, a disable or a stop, leaves the object in a state
   the sampler cannot know: its range may be started and it may reach any
   image it was given. The object is then poisoned. The sampler makes no
   further call on it, does not restart it, and samples nothing more, and
   metrics_configured and metrics_retired keep what the object may reach
   until the process exits; finalize does not free them either, since the
   driver is not known to be done with them. They are at most the two
   images the object last held and the one its failing sample owned,
   reported as retained_images. A pointer to an image the object may reach
   is cleared only once the call that lets go of it has succeeded. */
static void *metrics_configured;
static void *metrics_retired;
static int metrics_poisoned;
static char metrics_poisoned_by[160];
static uint64_t metrics_retained;
static size_t metrics_config_size;
/* Digests of the buffers this process actually read, before text parsing. */
static struct {
	char request[65], chip_request[65], names[65], config[65];
	int ready;
} metrics_inputs;
static char *metrics_names_buf;
static const char *metrics_names[METRICS_NAMES_MAX];
static size_t metrics_names_count;
static uint32_t metrics_passes = 1;
static uint32_t metrics_sets_wanted = 1;
static uint32_t metrics_skip = 1;
static uint64_t metrics_budget_ppm = 1000000;
static regex_t metrics_exclude;
static int metrics_exclude_set;

static pthread_mutex_t metrics_mu = PTHREAD_MUTEX_INITIALIZER;
static struct metrics_kernel *metrics_table;
static uint32_t metrics_kernels;
static struct metrics_set *metrics_done;
static uint32_t metrics_done_count;
static uint64_t *metrics_flagged; /* correlation ids of sampled launches */
static uint32_t metrics_flagged_count;
static void *metrics_ctx;
static char metrics_chip[32]; /* the profiled context's chip, once known */
static uint32_t metrics_cupti_version;

/* metrics_image_header starts every counter image file. Integers are
   little-endian, as every host the agent builds for is. */
struct metrics_image_header {
	char magic[8]; /* "CUDAPCDI" */
	uint32_t header_version;
	uint32_t cupti_version;
	char chip[32]; /* NUL padded */
	uint64_t image_bytes;
};
static void *metrics_object;
static size_t metrics_image_size;
static uint64_t metrics_first_launch_ns;
static uint64_t metrics_spent_ns;
static uint64_t metrics_first_start_ns; /* profiler setup and the first sample */
static int metrics_first_stopped;
static uint64_t metrics_launches;
static uint64_t metrics_other_context;
static uint64_t metrics_table_full;
static uint64_t metrics_budget_skips;
static uint64_t metrics_contended;
static uint64_t metrics_captured;    /* launches declined because their stream was capturing */
static uint64_t metrics_starts, metrics_stops, metrics_resets;
static uint32_t metrics_gap = 4096; /* launches a half-collected set waits for its kernel */
static int metrics_locked = -1;      /* the kernel whose set is open, or -1 */
static uint64_t metrics_locked_at;   /* metrics_launches when it last advanced */

/* The sample in progress. One at a time: the profiler is per context. */
static int metrics_open;
static uint64_t metrics_open_tid;
static uint32_t metrics_open_corr;
static uint32_t metrics_open_context_uid;
static uint32_t metrics_open_kernel;
static uint64_t metrics_open_ns;
static int metrics_open_dirty;


#define METRICS_SIZE(type_, last_) (offsetof(type_, last_) + sizeof(((type_ *)0)->last_))

static CUptiResult (*fn_profiler_initialize)(CUpti_Profiler_Initialize_Params *);
static CUptiResult (*fn_range_enable)(CUpti_RangeProfiler_Enable_Params *);
static CUptiResult (*fn_range_disable)(CUpti_RangeProfiler_Disable_Params *);
static CUptiResult (*fn_range_set_config)(CUpti_RangeProfiler_SetConfig_Params *);
static CUptiResult (*fn_range_start)(CUpti_RangeProfiler_Start_Params *);
static CUptiResult (*fn_range_stop)(CUpti_RangeProfiler_Stop_Params *);
static CUptiResult (*fn_range_decode)(CUpti_RangeProfiler_DecodeData_Params *);
static CUptiResult (*fn_range_size)(CUpti_RangeProfiler_GetCounterDataSize_Params *);
static CUptiResult (*fn_range_image)(CUpti_RangeProfiler_CounterDataImage_Initialize_Params *);
static CUptiResult (*fn_range_info)(CUpti_RangeProfiler_GetCounterDataInfo_Params *);
static int (*fn_metrics_ctx_sync)(void);
static int (*fn_metrics_ctx_get)(void **);

/* cuptiDeviceGetChipName's parameters, declared here because the header
   that carries them has moved between toolkits. */
struct metrics_chip_params {
	size_t structSize;
	void *pPriv;
	size_t deviceIndex;
	const char *pChipName;
};
static CUptiResult (*fn_chip_name)(struct metrics_chip_params *);

static void metrics_refuse_result(const char *op, CUptiResult r) {
	if (metrics_reason[0] != '\0') return;
	const char *message = "unknown";
	(void)cuptiGetResultString(r, &message);
	snprintf(metrics_reason, sizeof(metrics_reason), "%s: %s", op, message ? message : "unknown");
}

static void *metrics_read_file(const char *path, size_t max, size_t *size) {
	int fd = open(path, O_RDONLY | O_CLOEXEC);
	if (fd < 0) return NULL;
	struct stat st;
	if (fstat(fd, &st) != 0 || st.st_size <= 0 || (uint64_t)st.st_size > max) { (void)close(fd); return NULL; }
	char *buf = malloc((size_t)st.st_size + 1);
	if (buf == NULL) { (void)close(fd); return NULL; }
	size_t got = 0;
	while (got < (size_t)st.st_size) {
		ssize_t n = read(fd, buf + got, (size_t)st.st_size - got);
		if (n <= 0) { if (n < 0 && errno == EINTR) continue; break; }
		got += (size_t)n;
	}
	(void)close(fd);
	if (got != (size_t)st.st_size) { free(buf); return NULL; }
	buf[got] = '\0';
	*size = got;
	return buf;
}

static void metrics_refuse_callbacks(CUptiResult r) { metrics_refuse_result("cuptiEnableCallback(launch)", r); }

/* metrics_request reads "key value" lines from path under the request
   directory. An unknown key is refused: a controller newer than this agent
   asked for something it cannot do. */
static int metrics_request(const char *relative, char digest[65]) {
	char path[PATH_MAX + 96];
	size_t size = 0;
	snprintf(path, sizeof(path), "%s/%s", metrics_out, relative);
	char *request = metrics_read_file(path, 1u << 16, &size);
	if (request == NULL) { metrics_refuse("request unreadable"); return 0; }
	sha256_hex((const unsigned char *)request, size, digest);
	int ok = 1;
	for (char *p = request, *end = request + size; ok && p < end;) {
		char *nl = memchr(p, '\n', (size_t)(end - p));
		if (nl != NULL) *nl = '\0';
		char *value = strchr(p, ' ');
		if (value != NULL) {
			*value++ = '\0';
			if (strcmp(p, "passes") == 0) metrics_passes = (uint32_t)strtoul(value, NULL, 10);
			else if (strcmp(p, "sets") == 0) metrics_sets_wanted = (uint32_t)strtoul(value, NULL, 10);
			else if (strcmp(p, "skip") == 0) metrics_skip = (uint32_t)strtoul(value, NULL, 10);
			else if (strcmp(p, "budget_ppm") == 0) metrics_budget_ppm = strtoull(value, NULL, 10);
			else if (strcmp(p, "gap") == 0) metrics_gap = (uint32_t)strtoul(value, NULL, 10);
			else if (strcmp(p, "exclude") == 0) {
				if (metrics_exclude_set || regcomp(&metrics_exclude, value, REG_EXTENDED | REG_NOSUB) != 0) { metrics_refuse("exclude pattern is not a POSIX extended regular expression"); ok = 0; }
				else metrics_exclude_set = 1;
			} else { metrics_refuse("request names a key this agent does not know"); ok = 0; }
		} else if (*p != '\0') { metrics_refuse("malformed request line"); ok = 0; }
		if (nl == NULL) break;
		p = nl + 1;
	}
	free(request);
	return ok;
}

/* metrics_init reads the request. It runs in the constructor, before any
   callback, and decides only whether there is something to collect; the
   configuration waits for the chip. */
static void metrics_init(void) {
	if (!metrics_directory()) return;
	if (!metrics_request("request.txt", metrics_inputs.request)) return;
	if (metrics_sets_wanted == 0 || metrics_gap == 0) { metrics_refuse("request has a zero set count or gap"); return; }
	*(void **)(&fn_profiler_initialize) = dlsym(RTLD_DEFAULT, "cuptiProfilerInitialize");
	*(void **)(&fn_chip_name) = dlsym(RTLD_DEFAULT, "cuptiDeviceGetChipName");
	*(void **)(&fn_range_enable) = dlsym(RTLD_DEFAULT, "cuptiRangeProfilerEnable");
	*(void **)(&fn_range_disable) = dlsym(RTLD_DEFAULT, "cuptiRangeProfilerDisable");
	*(void **)(&fn_range_set_config) = dlsym(RTLD_DEFAULT, "cuptiRangeProfilerSetConfig");
	*(void **)(&fn_range_start) = dlsym(RTLD_DEFAULT, "cuptiRangeProfilerStart");
	*(void **)(&fn_range_stop) = dlsym(RTLD_DEFAULT, "cuptiRangeProfilerStop");
	*(void **)(&fn_range_decode) = dlsym(RTLD_DEFAULT, "cuptiRangeProfilerDecodeData");
	*(void **)(&fn_range_size) = dlsym(RTLD_DEFAULT, "cuptiRangeProfilerGetCounterDataSize");
	*(void **)(&fn_range_image) = dlsym(RTLD_DEFAULT, "cuptiRangeProfilerCounterDataImageInitialize");
	*(void **)(&fn_range_info) = dlsym(RTLD_DEFAULT, "cuptiRangeProfilerGetCounterDataInfo");
	if (!fn_profiler_initialize || !fn_chip_name || !fn_range_enable || !fn_range_disable || !fn_range_set_config || !fn_range_start || !fn_range_stop || !fn_range_decode || !fn_range_size || !fn_range_image || !fn_range_info) {
		metrics_refuse("the loaded CUPTI has no range profiler");
		return;
	}
	metrics_table = calloc(METRICS_KERNELS, sizeof(*metrics_table));
	metrics_done = calloc(METRICS_SETS_MAX, sizeof(*metrics_done));
	metrics_flagged = calloc(METRICS_FLAGGED_MAX, sizeof(*metrics_flagged));
	if (metrics_table == NULL || metrics_done == NULL || metrics_flagged == NULL) { metrics_refuse("out of memory"); return; }
	metrics_ready = 1;
}

/* metrics_chip_load names the chip of device, the profiled context's, and
   loads the configuration the controller wrote for it. The name becomes a
   directory name, so one that is not plain is refused. */
static int metrics_chip_load(int device) {
	struct metrics_chip_params chip;
	memset(&chip, 0, sizeof(chip));
	chip.structSize = sizeof(chip);
	chip.deviceIndex = (size_t)device;
	CUptiResult r = fn_chip_name(&chip);
	if (r != CUPTI_SUCCESS || chip.pChipName == NULL) { metrics_refuse_result("cuptiDeviceGetChipName", r); return 0; }
	size_t n = strlen(chip.pChipName);
	if (n == 0 || n >= sizeof(metrics_chip)) { metrics_refuse("chip name empty or too long"); return 0; }
	for (size_t i = 0; i < n; i++) {
		char c = chip.pChipName[i];
		if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_')) { metrics_refuse("chip name is not letters, digits and underscores"); return 0; }
	}
	memcpy(metrics_chip, chip.pChipName, n + 1);
	char path[PATH_MAX + 96];
	snprintf(path, sizeof(path), "%s/%s/config.bin", metrics_out, metrics_chip);
	metrics_config = metrics_read_file(path, 16u << 20, &metrics_config_size);
	if (metrics_config == NULL) { metrics_refuse("the controller wrote no configuration for this chip"); return 0; }
	sha256_hex(metrics_config, metrics_config_size, metrics_inputs.config);
	size_t names_size = 0;
	snprintf(path, sizeof(path), "%s/%s/names.txt", metrics_out, metrics_chip);
	metrics_names_buf = metrics_read_file(path, 1u << 16, &names_size);
	if (metrics_names_buf == NULL) { metrics_refuse("metric names unreadable"); return 0; }
	sha256_hex((const unsigned char *)metrics_names_buf, names_size, metrics_inputs.names);
	for (char *p = metrics_names_buf, *end = metrics_names_buf + names_size; p < end;) {
		char *nl = memchr(p, '\n', (size_t)(end - p));
		if (nl != NULL) *nl = '\0';
		if (*p != '\0') {
			if (metrics_names_count == METRICS_NAMES_MAX) { metrics_refuse("too many metric names"); return 0; }
			metrics_names[metrics_names_count++] = p;
		}
		if (nl == NULL) break;
		p = nl + 1;
	}
	if (metrics_names_count == 0) { metrics_refuse("no metric names"); return 0; }
	snprintf(path, sizeof(path), "%s/request.txt", metrics_chip);
	if (!metrics_request(path, metrics_inputs.chip_request)) return 0;
	if (metrics_passes == 0 || metrics_passes > METRICS_PASSES_MAX) { metrics_refuse("pass count out of range"); return 0; }
	metrics_inputs.ready = metrics_passes == 1;
	return 1;
}

static int metrics_object_enable(void) {
	CUpti_RangeProfiler_Enable_Params enable;
	memset(&enable, 0, sizeof(enable));
	/* Sized to the fields every range-profiler release has: the cache
	   control mode CUDA 13.4 appended stays at its default. */
	enable.structSize = METRICS_SIZE(CUpti_RangeProfiler_Enable_Params, pRangeProfilerObject);
	enable.ctx = metrics_ctx;
	CUptiResult r = fn_range_enable(&enable);
	if (r != CUPTI_SUCCESS || enable.pRangeProfilerObject == NULL) { metrics_refuse_result("cuptiRangeProfilerEnable", r); return 0; }
	metrics_object = enable.pRangeProfilerObject;
	return 1;
}

/* metrics_image_release frees a counter image the profiler object cannot
   reach. */
static void metrics_image_release(void *image) {
	if (image == NULL) return;
#ifdef CUDAPROF_TEST_HARNESS
	cudaprof_test_counter_image_released(image);
#endif
	free(image);
}

/* metrics_poison gives up the profiler object after op, a teardown, failed
   with r. Called with metrics_mu held. */
static void metrics_poison(const char *op, CUptiResult r) {
	if (metrics_poisoned) return;
	metrics_poisoned = 1;
	metrics_enabled = 0;
	const char *message = "unknown";
	(void)cuptiGetResultString(r, &message);
	snprintf(metrics_poisoned_by, sizeof(metrics_poisoned_by), "%s: %s", op, message ? message : "unknown");
	metrics_retained = (metrics_configured != NULL) + (metrics_retired != NULL && metrics_retired != metrics_configured);
}

/* metrics_object_disable disables the profiler object, which ends a range
   it left started and lets go of its image, and frees the image kept for
   it. A disable that fails poisons the object. It reports whether the
   object was disabled. */
static int metrics_object_disable(void) {
	CUpti_RangeProfiler_Disable_Params disable;
	memset(&disable, 0, sizeof(disable));
	disable.structSize = METRICS_SIZE(CUpti_RangeProfiler_Disable_Params, pRangeProfilerObject);
	disable.pRangeProfilerObject = metrics_object;
	CUptiResult r = fn_range_disable(&disable);
	if (r != CUPTI_SUCCESS) {
		metrics_poison("cuptiRangeProfilerDisable", r);
		return 0;
	}
	metrics_object = NULL;
	metrics_image_release(metrics_retired);
	metrics_retired = NULL;
	metrics_configured = NULL;
	return 1;
}

/* metrics_image_free frees image, or keeps it while the profiler object
   may still reach it. */
static void metrics_image_free(void *image) {
	if (image == NULL) return;
	if (image != metrics_configured) {
		metrics_image_release(image);
		return;
	}
	metrics_retired = image;
}

/* metrics_object_restart disables and enables the profiler object again,
   which stops a range it may have left started and lets go of its image.
   An object that will not disable is poisoned, not enabled again. Called
   with metrics_mu held and the context current. */
static void metrics_object_restart(void) {
	int was = resolving;
	resolving = 1;
	if (metrics_object_disable() && !metrics_object_enable()) metrics_enabled = 0;
	resolving = was;
}

/* metrics_reset returns the profiler's pass position to zero, dropping the
   set in progress. Called with metrics_mu held and the context current. */
static void metrics_reset(void) {
	if (metrics_locked >= 0) {
		struct metrics_kernel *k = &metrics_table[metrics_locked];
		metrics_image_free(k->image);
		k->image = NULL;
		k->pass = 0;
		metrics_locked = -1;
	}
	if (metrics_passes == 1 || !metrics_enabled) return;
	uint64_t begin = now_ns();
	metrics_object_restart();
	metrics_spent_ns += now_ns() - begin;
	metrics_resets++;
}

/* metrics_enable turns the range profiler on for ctx, the context current at
   the first launch worth sampling. Later contexts are counted, not sampled:
   the profiler object belongs to one context. */
static void metrics_enable(void *ctx) {
	if (!metrics_ready || metrics_enabled || metrics_ctx != NULL || ctx == NULL) return;
	metrics_ctx = ctx;
	*(void **)(&fn_metrics_ctx_sync) = driver_symbol("cuCtxSynchronize");
	if (!fn_metrics_ctx_sync) { metrics_refuse("cuCtxSynchronize unavailable in the loaded CUDA driver"); return; }
	CUpti_Profiler_Initialize_Params init;
	memset(&init, 0, sizeof(init));
	init.structSize = METRICS_SIZE(CUpti_Profiler_Initialize_Params, pPriv);
	CUptiResult r = fn_profiler_initialize(&init);
	if (r != CUPTI_SUCCESS) { metrics_refuse_result("cuptiProfilerInitialize", r); return; }
	int (*device_of)(int *) = NULL;
	int device = 0;
	*(void **)(&device_of) = driver_symbol("cuCtxGetDevice");
	if (device_of == NULL || device_of(&device) != 0) { metrics_refuse("the context's device is unknown"); return; }
	if (!metrics_chip_load(device)) return;
	if (cuptiGetVersion(&metrics_cupti_version) != CUPTI_SUCCESS || metrics_cupti_version == 0) { metrics_refuse("CUPTI version unknown"); return; }
	if (!metrics_object_enable()) return;
	CUpti_RangeProfiler_GetCounterDataSize_Params size;
	memset(&size, 0, sizeof(size));
	size.structSize = METRICS_SIZE(CUpti_RangeProfiler_GetCounterDataSize_Params, counterDataSize);
	size.pRangeProfilerObject = metrics_object;
	size.pMetricNames = metrics_names;
	size.numMetrics = metrics_names_count;
	size.maxNumOfRanges = 1;
	size.maxNumRangeTreeNodes = 1;
	r = fn_range_size(&size);
	if (r != CUPTI_SUCCESS || size.counterDataSize == 0 || size.counterDataSize > (1u << 22)) {
		metrics_refuse_result("cuptiRangeProfilerGetCounterDataSize", r);
		metrics_object_disable();
		return;
	}
	metrics_image_size = size.counterDataSize;
	metrics_enabled = 1;
}

static void metrics_fail(struct metrics_kernel *k, const char *op, CUptiResult r) {
	k->state = METRICS_FAILED;
	snprintf(k->failed_op, sizeof(k->failed_op), "%s", op);
	k->failed_result = (int)r;
	metrics_image_free(k->image);
	k->image = NULL;
}

/* metrics_kernel_for finds or adds name. Called with metrics_mu held. */
static struct metrics_kernel *metrics_kernel_for(const char *name) {
	uint32_t h = 2166136261u;
	for (const char *p = name; *p; p++) h = (h ^ (unsigned char)*p) * 16777619u;
	for (uint32_t i = 0; i < METRICS_KERNELS; i++) {
		struct metrics_kernel *k = &metrics_table[(h + i) % METRICS_KERNELS];
		if (k->name[0] == '\0') {
			if (metrics_kernels >= METRICS_KERNELS - METRICS_KERNELS / 4) return NULL;
			snprintf(k->name, sizeof(k->name), "%s", name);
			if (metrics_exclude_set && regexec(&metrics_exclude, name, 0, NULL, 0) == 0) k->state = METRICS_EXCLUDED;
			metrics_kernels++;
			return k;
		}
		if (strncmp(k->name, name, sizeof(k->name) - 1) == 0) return k;
	}
	return NULL;
}

/* metrics_stop ends the open sample. Called with metrics_mu held, on the
   thread that opened it, after the launch has returned. */
static void metrics_stop(int launch_failed, int matched_context_and_status) {
	struct metrics_kernel *k = &metrics_table[metrics_open_kernel];
	int was = resolving;
	resolving = 1;
	int synchronized = fn_metrics_ctx_sync() == 0;
	CUpti_RangeProfiler_Stop_Params stop;
	memset(&stop, 0, sizeof(stop));
	stop.structSize = METRICS_SIZE(CUpti_RangeProfiler_Stop_Params, isAllPassSubmitted);
	stop.pRangeProfilerObject = metrics_object;
	stop.isAllPassSubmitted = 255;
	CUptiResult r = fn_range_stop(&stop);
	metrics_stops++;
	metrics_open = 0;
	uint64_t spent = now_ns() - metrics_open_ns;
	metrics_spent_ns += spent;
	if (!metrics_first_stopped) { metrics_first_start_ns += spent; metrics_first_stopped = 1; }
	if (r != CUPTI_SUCCESS) {
		/* The range may still be started, and its image reached. */
		metrics_poison("cuptiRangeProfilerStop", r);
		metrics_fail(k, "cuptiRangeProfilerStop", r);
		metrics_locked = -1;
		resolving = was;
		return;
	}
	int last = k->pass + 1 == metrics_passes;
	if (launch_failed || metrics_open_dirty) {
		/* Not this kernel alone, or not a kernel at all: the set starts over. */
		metrics_locked = (int)metrics_open_kernel;
		metrics_reset();
		if (++k->discarded >= 8) {
			k->state = METRICS_FAILED;
			snprintf(k->failed_op, sizeof(k->failed_op), "another launch ran inside every sample");
			k->failed_result = 0;
		}
		resolving = was;
		return;
	}
	if ((stop.isAllPassSubmitted == 1) != last) {
		metrics_fail(k, last ? "passes incomplete after the configured count" : "passes complete before the configured count", CUPTI_SUCCESS);
		metrics_locked = -1;
		metrics_reset();
		resolving = was;
		return;
	}
	if (!last) {
		k->pass++;
		metrics_locked = (int)metrics_open_kernel;
		metrics_locked_at = metrics_launches;
		resolving = was;
		return;
	}
	metrics_locked = -1;
	CUpti_RangeProfiler_DecodeData_Params decode;
	memset(&decode, 0, sizeof(decode));
	decode.structSize = METRICS_SIZE(CUpti_RangeProfiler_DecodeData_Params, numOfRangeDropped);
	decode.pRangeProfilerObject = metrics_object;
	r = fn_range_decode(&decode);
	if (r != CUPTI_SUCCESS) { metrics_fail(k, "cuptiRangeProfilerDecodeData", r); resolving = was; return; }
	CUpti_RangeProfiler_GetCounterDataInfo_Params info;
	memset(&info, 0, sizeof(info));
	info.structSize = METRICS_SIZE(CUpti_RangeProfiler_GetCounterDataInfo_Params, numTotalRanges);
	info.pCounterDataImage = k->image;
	info.counterDataImageSize = metrics_image_size;
	r = fn_range_info(&info);
	resolving = was;
	if (r != CUPTI_SUCCESS) { metrics_fail(k, "cuptiRangeProfilerGetCounterDataInfo", r); return; }
	if (decode.numOfRangeDropped != 0 || info.numTotalRanges != 1) {
		/* More than this launch ran inside the range. The position is
		   already back at zero: this was the last pass. */
		k->discarded++;
		k->pass = 0;
		metrics_image_free(k->image);
		k->image = NULL;
		return;
	}
	if (metrics_done_count == METRICS_SETS_MAX || (uint64_t)(metrics_done_count + 1) * metrics_image_size > METRICS_IMAGE_MAX) {
		metrics_fail(k, "counter image store full", CUPTI_SUCCESS);
		return;
	}
	struct metrics_set *s = &metrics_done[metrics_done_count++];
	s->kernel = metrics_open_kernel;
	s->passes = metrics_passes;
	s->ranges = info.numTotalRanges;
	/* A replayed set describes multiple executions. Preserve a launch
	   identity only when this image came from one verified callback pair. */
	if (metrics_passes == 1 && matched_context_and_status && synchronized &&
	    metrics_open_context_uid != 0 && metrics_open_corr != 0) {
		s->context_uid = metrics_open_context_uid;
		s->correlation_id = metrics_open_corr;
	}
	s->ns = spent;
	s->image = k->image;
	k->image = NULL;
	k->pass = 0;
	k->sets++;
}

/* metrics_start opens a sample around the launch whose entry callback this
   is. Called with metrics_mu held. It returns with the profiler started or
   with nothing changed but the kernel's state. */
static void metrics_start(struct metrics_kernel *k, uint32_t corr, uint32_t context_uid) {
	int was = resolving;
	resolving = 1;
	uint64_t begin = now_ns();
	void *current = NULL;
	if (fn_metrics_ctx_get(&current) != 0 || current != metrics_ctx) { metrics_other_context++; resolving = was; return; }
	if (k->image == NULL) {
		k->image = calloc(1, metrics_image_size);
		if (k->image == NULL) { metrics_fail(k, "out of memory", CUPTI_SUCCESS); resolving = was; return; }
		CUpti_RangeProfiler_CounterDataImage_Initialize_Params image;
		memset(&image, 0, sizeof(image));
		image.structSize = METRICS_SIZE(CUpti_RangeProfiler_CounterDataImage_Initialize_Params, pCounterData);
		image.pRangeProfilerObject = metrics_object;
		image.counterDataSize = metrics_image_size;
		image.pCounterData = k->image;
		CUptiResult r = fn_range_image(&image);
		if (r != CUPTI_SUCCESS) { metrics_fail(k, "cuptiRangeProfilerCounterDataImageInitialize", r); resolving = was; return; }
		k->pass = 0;
	}
	int synchronized = fn_metrics_ctx_sync() == 0;
	CUpti_RangeProfiler_SetConfig_Params config;
	memset(&config, 0, sizeof(config));
	config.structSize = METRICS_SIZE(CUpti_RangeProfiler_SetConfig_Params, targetNestingLevel);
	config.pRangeProfilerObject = metrics_object;
	config.configSize = metrics_config_size;
	config.pConfig = metrics_config;
	config.counterDataImageSize = metrics_image_size;
	config.pCounterDataImage = k->image;
	config.range = CUPTI_AutoRange;
	config.replayMode = CUPTI_UserReplay;
	config.maxRangesPerPass = 1;
	config.numNestingLevels = 1;
	config.minNestingLevel = 1;
	/* Honoured only by a freshly enabled object; after that the object
	   follows its own cycle, which the lock in metrics_launch keeps equal
	   to this. */
	config.passIndex = k->pass;
	config.targetNestingLevel = 1;
	void *retired = metrics_retired;
	metrics_configured = k->image;
	CUptiResult r = fn_range_set_config(&config);
	if (r != CUPTI_SUCCESS) {
		/* Which image the object keeps is unknown, the one it had, kept
		   as retired or in a finished set, or k's: restart it, or, if it
		   will not disable, keep both. */
		metrics_object_restart();
		metrics_fail(k, "cuptiRangeProfilerSetConfig", r);
		resolving = was;
		return;
	}
	if (retired != NULL && retired != k->image) {
		metrics_image_release(retired);
		metrics_retired = NULL;
	}
	CUpti_RangeProfiler_Start_Params start;
	memset(&start, 0, sizeof(start));
	start.structSize = METRICS_SIZE(CUpti_RangeProfiler_Start_Params, pRangeProfilerObject);
	start.pRangeProfilerObject = metrics_object;
	r = fn_range_start(&start);
	resolving = was;
	if (r != CUPTI_SUCCESS) { metrics_fail(k, "cuptiRangeProfilerStart", r); return; }
	metrics_starts++;
	metrics_open = 1;
	metrics_open_tid = thread_id();
	metrics_open_corr = corr;
	metrics_open_context_uid = synchronized ? context_uid : 0;
	metrics_open_kernel = (uint32_t)(k - metrics_table);
	metrics_open_ns = begin;
	metrics_open_dirty = 0;
	if (metrics_flagged_count < METRICS_FLAGGED_MAX) metrics_flagged[metrics_flagged_count++] = corr;
}

/* metrics_launch sees both edges of every kernel launch API call. */
/* metrics_over_budget reports whether sampling k now would exceed the
   request's budget. The budget is a share of the time since the first
   launch; a kernel that already has a set waits until half of it is
   unspent, so every kernel gets one set before any gets two. The profiler's
   setup and the first sample, about 0.4 s once (measured on a GB10), are a
   fixed cost, reported as first_start_ns and not charged here, or a run
   under 40 s would get one sample at 1%. A sample is taken only with 10 ms
   a pass unspent, so at 1% nothing is sampled in the first second a pass.
   A set already open is finished whatever the budget says: stopping half
   way would waste what its first passes cost. */
static int metrics_over_budget(const struct metrics_kernel *k, uint64_t now) {
	uint64_t elapsed = now - metrics_first_launch_ns;
	uint64_t allowed = elapsed / 1000000u * metrics_budget_ppm;
	if (k->sets > 0 && k->pass == 0) allowed /= 2;
	return k->pass == 0 && metrics_budget_ppm < 1000000 && metrics_spent_ns - metrics_first_start_ns + 10000000u * metrics_passes > allowed;
}

/* The sampler and the target's captures are admitted under one mutex,
   metrics_capture_mu, which guards the streams with a capture open, the
   begin capture calls in flight and the sample in flight. While a capture
   is open on any stream the sampler takes nothing: its synchronize
   invalidates a capture in progress on any stream, not only the launch's.

   A begin counts from its enter callback, not its exit: the driver opens
   the capture inside the call, before the exit callback could report it.
   The exit callback ends the count and, if the begin succeeded, records
   the stream. The sampler is admitted to a launch only when no capture is
   open and no begin is counted, and it holds the admission from before its
   first synchronize until the sample's stop, at the launch's exit, has
   returned. A begin that finds a sample admitted waits for it in its enter
   callback, counted, so no later launch is admitted ahead of it. So either
   the begin is counted first and the sampler declines, or the sample is
   admitted first and the begin waits until it is over.

   The wait gives up after METRICS_CAPTURE_WAIT_S, or at shutdown, when the
   launch's exit callback that would end the sample is no longer delivered.
   A begin cannot be failed from its callback, so one that gives up goes on
   into the driver and the sample yields instead: before the begin leaves
   its callback it takes metrics_mu, under which the sampler makes every
   synchronize and profiler call, so a call in progress finishes first, and
   marks the sample abandoned. An abandoned sample is dropped at its
   launch's exit or at finalize without its stop's synchronize and profiler
   stop, and its range is left started, with its image kept. The sampler
   takes nothing more until a launch it is admitted to, so with no capture
   open or beginning, restarts the profiler object, which ends the range
   and frees the image. Finalize drops any sample still open the same way: a capture begun after
   shutdown is not seen at all. Waits that gave up and samples abandoned
   are counted. A runtime begin and the driver begin it makes name the same
   stream, so a stream is kept once. More open captures than slots count
   as open until all of them end. */
#define METRICS_CAPTURES 64
#define METRICS_CAPTURE_WAIT_S 30
static pthread_mutex_t metrics_capture_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t metrics_capture_cond = PTHREAD_COND_INITIALIZER;
static CUstream metrics_capture_streams[METRICS_CAPTURES];
static unsigned metrics_capture_count;
static unsigned metrics_capture_overflow;
static unsigned metrics_capture_begins; /* begins between their enter and exit callbacks */
static int metrics_sample_admitted;
static int metrics_sample_abandoned; /* a begin went on while it was admitted */
static uint64_t metrics_sample_tid;
static uint64_t metrics_capture_waits, metrics_capture_wait_timeouts;
static int metrics_left_started;          /* a sample was dropped with the profiler started; metrics_mu */
static uint64_t metrics_capture_abandons; /* samples dropped; metrics_mu */
/* The begins on this thread whose enter callback was counted, so an exit
   whose enter came before the agent subscribed is not uncounted. */
static _Thread_local unsigned metrics_begin_depth;

/* metrics_capture_wait_ns is how long a begin waits for a sample. */
static uint64_t metrics_capture_wait_ns(void) {
#ifdef CUDAPROF_TEST_HARNESS
	uint64_t ns = cudaprof_test_capture_wait_ns();
	if (ns != 0) return ns;
#endif
	return (uint64_t)METRICS_CAPTURE_WAIT_S * 1000000000u;
}

/* metrics_capture_abandon marks the admitted sample, if there is one,
   abandoned, for a begin that stopped waiting for it. Taking metrics_mu
   first waits out any synchronize or profiler call the sampler is making,
   and with it held an admitted sample is an open one. */
static void metrics_capture_abandon(void) {
#ifdef CUDAPROF_TEST_HARNESS
	cudaprof_test_hook(CUDAPROF_TEST_HOOK_CAPTURE_ABANDON);
#endif
	pthread_mutex_lock(&metrics_mu);
	pthread_mutex_lock(&metrics_capture_mu);
	if (metrics_sample_admitted) metrics_sample_abandoned = 1;
	pthread_mutex_unlock(&metrics_capture_mu);
	pthread_mutex_unlock(&metrics_mu);
}

/* metrics_capture_callback follows the target's capture calls. Every begin
   and end capture call takes the stream first. A begin that succeeded
   opens a capture; an end closes it whether it succeeded or found the
   capture invalidated, which also ends it. */
static void metrics_capture_callback(CUpti_CallbackDomain domain, CUpti_CallbackId cbid, const CUpti_CallbackData *data) {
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
	if (!begin && !end) return;
	if (begin && data->callbackSite == CUPTI_API_ENTER) {
		pthread_mutex_lock(&metrics_capture_mu);
		metrics_capture_begins++;
		metrics_begin_depth++;
		/* The sampler's thread is inside its launch until the sample
		   ends and makes no begin there; waiting on itself would hang. */
		int left = 0;
		if (metrics_sample_admitted && !metrics_sample_abandoned && metrics_sample_tid != thread_id()) {
			metrics_capture_waits++;
#ifdef CUDAPROF_TEST_HARNESS
			cudaprof_test_hook(CUDAPROF_TEST_HOOK_CAPTURE_WAIT);
#endif
			struct timespec deadline;
			clock_gettime(CLOCK_REALTIME, &deadline);
			uint64_t wait = metrics_capture_wait_ns();
			deadline.tv_sec += (time_t)(wait / 1000000000u);
			deadline.tv_nsec += (long)(wait % 1000000000u);
			if (deadline.tv_nsec >= 1000000000L) { deadline.tv_sec++; deadline.tv_nsec -= 1000000000L; }
			while (metrics_sample_admitted && !metrics_sample_abandoned) {
				if (atomic_load(&shutdown_started)) {
					left = 1;
					break;
				}
				if (pthread_cond_timedwait(&metrics_capture_cond, &metrics_capture_mu, &deadline) == ETIMEDOUT) {
					metrics_capture_wait_timeouts++;
					left = 1;
					break;
				}
			}
		}
		pthread_mutex_unlock(&metrics_capture_mu);
		if (left) metrics_capture_abandon();
		return;
	}
	if (data->callbackSite != CUPTI_API_EXIT) return;
	int result = data->functionReturnValue != NULL ? *(const int *)data->functionReturnValue : 0;
	CUstream s = data->functionParams != NULL ? *(const CUstream *)data->functionParams : NULL;
	pthread_mutex_lock(&metrics_capture_mu);
	unsigned i = 0;
	while (i < metrics_capture_count && metrics_capture_streams[i] != s) i++;
	if (begin) {
		/* A failed begin opened nothing; it only stops counting. */
		if (metrics_begin_depth > 0) {
			metrics_begin_depth--;
			metrics_capture_begins--;
		}
		if (data->functionParams != NULL && result == CUDA_SUCCESS && i == metrics_capture_count) {
			if (metrics_capture_count < METRICS_CAPTURES) metrics_capture_streams[metrics_capture_count++] = s;
			else metrics_capture_overflow++;
		}
	} else if (data->functionParams != NULL && (result == CUDA_SUCCESS || result == CUDA_ERROR_STREAM_CAPTURE_INVALIDATED)) {
		if (i < metrics_capture_count) metrics_capture_streams[i] = metrics_capture_streams[--metrics_capture_count];
		else if (metrics_capture_overflow > 0) metrics_capture_overflow--;
	}
	pthread_mutex_unlock(&metrics_capture_mu);
}

/* metrics_capture_wake wakes the begins waiting for a sample, at shutdown. */
static void metrics_capture_wake(void) {
	pthread_mutex_lock(&metrics_capture_mu);
	pthread_cond_broadcast(&metrics_capture_cond);
	pthread_mutex_unlock(&metrics_capture_mu);
}

/* metrics_release ends the sampler's admission, if it holds one, and wakes
   the begins waiting for it. */
static void metrics_release(void) {
	pthread_mutex_lock(&metrics_capture_mu);
	if (metrics_sample_admitted) {
		metrics_sample_admitted = 0;
		metrics_sample_abandoned = 0;
		pthread_cond_broadcast(&metrics_capture_cond);
	}
	pthread_mutex_unlock(&metrics_capture_mu);
}

static int metrics_capture_abandoned(void) {
	pthread_mutex_lock(&metrics_capture_mu);
	int abandoned = metrics_sample_abandoned;
	pthread_mutex_unlock(&metrics_capture_mu);
	return abandoned;
}

/* metrics_drop ends the open sample without its stop: no synchronize and
   no profiler call, which a capture may be open to forbid. The range is
   left started and its image kept, until metrics_launch restarts the
   profiler object. Called with metrics_mu held. */
static void metrics_drop(void) {
	struct metrics_kernel *k = &metrics_table[metrics_open_kernel];
	metrics_image_free(k->image);
	k->image = NULL;
	k->pass = 0;
	metrics_locked = -1;
	metrics_open = 0;
	metrics_left_started = 1;
	metrics_capture_abandons++;
}

/* metrics_launch_captured reports whether the launch data describes goes
   into a stream that is capturing, or whose capture state the driver would
   not give: a capture begun before the agent subscribed has no begin for
   metrics_capture_callback to see. Such a launch adds a node to a graph and runs nothing, so there
   is nothing to sample, and sampling it would break the capture: the
   sampler synchronizes the context and starts the range profiler around
   the launch, and a synchronize inside a capture invalidates it, so the
   target's cuStreamEndCapture fails. */
static int metrics_launch_captured(CUpti_CallbackId cbid, const CUpti_CallbackData *data) {
	CUstream s = NULL;
	int ptsz = 0;
	if (data->functionParams != NULL) {
		switch (cbid) {
		case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz:
			ptsz = 1;
			/* fall through */
		case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx: {
			const cuLaunchKernelEx_params *p = data->functionParams;
			if (p->config != NULL) s = p->config->hStream;
			break;
		}
		case CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz:
			ptsz = 1;
			/* fall through */
		case CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel:
			s = ((const cuLaunchCooperativeKernel_params *)data->functionParams)->hStream;
			break;
		case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz:
			ptsz = 1;
			/* fall through */
		default:
			s = ((const cuLaunchKernel_params *)data->functionParams)->hStream;
			break;
		}
	}
	struct arg_capture c = arg_capture_of(s, ptsz);
	return c.state == ARG_CAPTURE_ACTIVE || c.state == ARG_CAPTURE_INVALIDATED || (c.state == ARG_CAPTURE_UNKNOWN && c.result != CUDA_SUCCESS);
}

/* metrics_admit admits the sampler to the launch data describes, before
   any synchronize or profiler call for it, and reports whether it did.
   Called with metrics_mu held and no sample open. The caller ends the
   admission with metrics_release: when the launch's sample stops, or
   before metrics_mu is released if none started. */
static int metrics_admit(CUpti_CallbackId cbid, const CUpti_CallbackData *data) {
	pthread_mutex_lock(&metrics_capture_mu);
	int open = metrics_capture_begins > 0 || metrics_capture_count > 0 || metrics_capture_overflow > 0;
	if (!open) {
		metrics_sample_admitted = 1;
		metrics_sample_tid = thread_id();
	}
	pthread_mutex_unlock(&metrics_capture_mu);
	if (open) return 0;
	/* Asked once admitted, so a begin on another stream cannot start
	   between the answer and the sample. */
	if (metrics_launch_captured(cbid, data)) {
		metrics_release();
		return 0;
	}
	return 1;
}

static void metrics_launch(CUpti_CallbackId cbid, const CUpti_CallbackData *data) {
	if (!metrics_ready || metrics_reason[0] != '\0') return;
	uint64_t now = now_ns();
	pthread_mutex_lock(&metrics_mu);
	if (data->callbackSite == CUPTI_API_EXIT) {
		if (metrics_open && metrics_open_tid == thread_id() && metrics_open_corr == data->correlationId) {
			int failed = data->functionReturnValue != NULL && *(const int *)data->functionReturnValue != 0;
			if (metrics_capture_abandoned()) metrics_drop();
			else metrics_stop(failed, data->context == metrics_ctx &&
			                  data->contextUid == metrics_open_context_uid &&
			                  data->functionReturnValue != NULL);
			metrics_release();
		}
		pthread_mutex_unlock(&metrics_mu);
		return;
	}
	if (metrics_poisoned) { pthread_mutex_unlock(&metrics_mu); return; }
	if (metrics_left_started) {
		/* A dropped sample left its range started. Once the sampler is
		   admitted, so no capture is open or beginning, a restart ends the
		   range and frees its image; until then nothing is sampled. */
		void *current = NULL;
		if (!metrics_admit(cbid, data)) { pthread_mutex_unlock(&metrics_mu); return; }
		int was = resolving;
		resolving = 1;
		int here = fn_metrics_ctx_get(&current) == 0 && current == metrics_ctx;
		resolving = was;
		if (here) {
			metrics_object_restart();
			if (!metrics_poisoned) metrics_left_started = 0;
			metrics_resets++;
		}
		metrics_release();
		if (metrics_left_started) { pthread_mutex_unlock(&metrics_mu); return; }
	}
	if (metrics_open) {
		/* Another launch inside the open profiler range: the range is no
		   longer one kernel's, even if activity collection just stopped. */
		metrics_open_dirty = 1;
		metrics_contended++;
	}
	/* Do not spend the sampling budget on launches whose activity the
	   journal cannot retain. Process the exit above even if collection
	   has stopped since that launch entered. */
	if (range_gated == RANGE_GATED && !atomic_load(&collecting)) {
		pthread_mutex_unlock(&metrics_mu);
		return;
	}
	metrics_launches++;
	if (metrics_first_launch_ns == 0) metrics_first_launch_ns = now;
	const char *name = data->symbolName;
	struct metrics_kernel *k = name != NULL && *name != '\0' ? metrics_kernel_for(name) : NULL;
	if (k == NULL) { metrics_table_full++; pthread_mutex_unlock(&metrics_mu); return; }
	k->launches++;
	if (metrics_open) { pthread_mutex_unlock(&metrics_mu); return; }
	int admitted = 0;
	if (metrics_locked >= 0 && k != &metrics_table[metrics_locked]) {
		if (metrics_launches - metrics_locked_at <= metrics_gap) { pthread_mutex_unlock(&metrics_mu); return; }
		/* Restarting the profiler below is not safe inside a capture. */
		if (!metrics_admit(cbid, data)) { metrics_captured++; pthread_mutex_unlock(&metrics_mu); return; }
		admitted = 1;
		/* The kernel whose set is open has not come back. */
		struct metrics_kernel *stuck = &metrics_table[metrics_locked];
		if (++stuck->abandoned >= 3) {
			stuck->state = METRICS_FAILED;
			snprintf(stuck->failed_op, sizeof(stuck->failed_op), "launches too far apart for a multi-pass set");
			stuck->failed_result = 0;
		}
		void *current = NULL;
		int was = resolving;
		resolving = 1;
		int here = fn_metrics_ctx_get(&current) == 0 && current == metrics_ctx;
		resolving = was;
		if (!here) { metrics_other_context++; goto out; }
		metrics_reset();
		if (!metrics_enabled) goto out;
	}
	if (k->state != METRICS_ACTIVE || k->sets >= metrics_sets_wanted || k->launches <= metrics_skip) goto out;
	if (metrics_over_budget(k, now)) { metrics_budget_skips++; goto out; }
	/* Asked last, of a launch that would otherwise be sampled: it may make
	   a driver call, and most launches never get this far. */
	if (!admitted) {
		if (!metrics_admit(cbid, data)) { metrics_captured++; goto out; }
		admitted = 1;
	}
	if (!metrics_enabled) {
		/* The profiler is set up here, at the first launch about to be
		   sampled, and not before: a run the budget never lets sample pays
		   nothing, and the setup falls inside this launch, which the
		   capture sets aside. */
		if (metrics_ctx == NULL) {
			void *current = NULL;
			int was = resolving;
			resolving = 1;
			uint64_t begin = now_ns();
			*(void **)(&fn_metrics_ctx_get) = driver_symbol("cuCtxGetCurrent");
			if (fn_metrics_ctx_get == NULL) {
				metrics_refuse("cuCtxGetCurrent unavailable in the loaded CUDA driver");
			} else if (fn_metrics_ctx_get(&current) == 0) {
				metrics_enable(current);
			}
			uint64_t setup = now_ns() - begin;
			metrics_spent_ns += setup;
			metrics_first_start_ns += setup;
			resolving = was;
		}
		if (!metrics_enabled) goto out;
		/* The pass count came with the chip's configuration. */
		if (metrics_over_budget(k, now)) { metrics_budget_skips++; goto out; }
	}
	metrics_start(k, data->correlationId, data->context == metrics_ctx ? data->contextUid : 0);
out:
	/* A sample that started keeps the admission until it stops. */
	if (admitted && !metrics_open) metrics_release();
	pthread_mutex_unlock(&metrics_mu);
}

static void metrics_json_string(FILE *f, const char *s) {
	fputc('"', f);
	for (; *s; s++) {
		unsigned char c = (unsigned char)*s;
		if (c == '"' || c == '\\') fprintf(f, "\\%c", c);
		else if (c < 0x20) fprintf(f, "\\u%04x", c);
		else fputc(c, f);
	}
	fputc('"', f);
}

static void metrics_write_inputs(FILE *f) {
	if (metrics_inputs.ready)
		fprintf(f, ",\"inputs_sha256\":{\"request\":\"%s\",\"chip_request\":\"%s\",\"names\":\"%s\",\"config\":\"%s\"}",
		        metrics_inputs.request, metrics_inputs.chip_request, metrics_inputs.names, metrics_inputs.config);
}

/* metrics_finish closes the profiler and writes what was collected. It runs
   in finalization, after callbacks have closed. */
static void metrics_finish(void) {
	if (!metrics_requested || metrics_out[0] == '\0') return;
	pthread_mutex_lock(&metrics_mu);
	if (metrics_enabled) {
		void *current = NULL;
		int here = fn_metrics_ctx_get != NULL && fn_metrics_ctx_get(&current) == 0 && current == metrics_ctx;
		/* A sample whose launch exit came after shutdown is dropped, not
		   stopped: a capture begun after shutdown is not seen. */
		if (metrics_open) metrics_drop();
		if (here && !metrics_left_started) metrics_object_disable();
		metrics_enabled = 0;
	}
	metrics_release();
	pthread_mutex_lock(&metrics_capture_mu);
	uint64_t capture_waits = metrics_capture_waits, capture_wait_timeouts = metrics_capture_wait_timeouts, capture_abandons = metrics_capture_abandons;
	pthread_mutex_unlock(&metrics_capture_mu);
	char path[PATH_MAX + 96];
	char tmp[PATH_MAX + 112];
	uint32_t written = 0;
	for (uint32_t i = 0; i < metrics_done_count; i++) {
		snprintf(path, sizeof(path), "%s/metrics-%" PRIu64 "-%" PRIu64 "-%u.cdi", metrics_out, self_pid, generation, i);
		int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
		if (fd < 0) { metrics_done[i].ranges = 0; continue; }
		struct metrics_image_header header;
		memset(&header, 0, sizeof(header));
		memcpy(header.magic, "CUDAPCDI", 8);
		header.header_version = 1;
		header.cupti_version = metrics_cupti_version;
		snprintf(header.chip, sizeof(header.chip), "%s", metrics_chip);
		header.image_bytes = metrics_image_size;
		int headed = 0;
		while (!headed) {
			ssize_t n = write(fd, &header, sizeof(header));
			if (n < 0 && errno == EINTR) continue;
			headed = n == (ssize_t)sizeof(header) ? 1 : -1;
		}
		size_t put = 0;
		while (headed > 0 && put < metrics_image_size) {
			ssize_t n = write(fd, metrics_done[i].image + put, metrics_image_size - put);
			if (n <= 0) { if (n < 0 && errno == EINTR) continue; break; }
			put += (size_t)n;
		}
		int closed = close(fd) == 0;
		if (headed > 0 && put == metrics_image_size && closed) written++;
		else metrics_done[i].ranges = 0;
	}
	snprintf(path, sizeof(path), "%s/metrics-%" PRIu64 "-%" PRIu64 ".json", metrics_out, self_pid, generation);
	snprintf(tmp, sizeof(tmp), "%s.tmp", path);
	FILE *f = fopen(tmp, "w");
	if (f == NULL) { pthread_mutex_unlock(&metrics_mu); return; }
	fprintf(f, "{\"version\":1,\"pid\":%" PRIu64 ",\"generation\":%" PRIu64 ",\"reason\":", self_pid, generation);
	metrics_json_string(f, metrics_reason);
	fprintf(f, ",\"chip\":\"%s\",\"cupti_version\":%u", metrics_chip, metrics_cupti_version);
	fprintf(f, ",\"passes\":%u,\"sets_wanted\":%u,\"skip\":%u,\"budget_ppm\":%" PRIu64 ",\"image_bytes\":%zu", metrics_passes, metrics_sets_wanted, metrics_skip, metrics_budget_ppm, metrics_image_size);
	fprintf(f, ",\"launches\":%" PRIu64 ",\"starts\":%" PRIu64 ",\"stops\":%" PRIu64 ",\"resets\":%" PRIu64 ",\"gap\":%u,\"spent_ns\":%" PRIu64 ",\"first_start_ns\":%" PRIu64, metrics_launches, metrics_starts, metrics_stops, metrics_resets, metrics_gap, metrics_spent_ns, metrics_first_start_ns);
	fprintf(f, ",\"other_context\":%" PRIu64 ",\"unnamed_or_table_full\":%" PRIu64 ",\"budget_skips\":%" PRIu64 ",\"contended\":%" PRIu64 ",\"captured\":%" PRIu64 ",\"capture_waits\":%" PRIu64 ",\"capture_wait_timeouts\":%" PRIu64 ",\"capture_abandons\":%" PRIu64 ",\"images_written\":%u", metrics_other_context, metrics_table_full, metrics_budget_skips, metrics_contended, metrics_captured, capture_waits, capture_wait_timeouts, capture_abandons, written);
	fprintf(f, ",\"profiler_poisoned\":");
	metrics_json_string(f, metrics_poisoned_by);
	fprintf(f, ",\"retained_images\":%" PRIu64, metrics_retained);
	metrics_write_inputs(f);
	fprintf(f, ",\"kernels\":[");
	int first = 1;
	for (uint32_t i = 0; metrics_table != NULL && i < METRICS_KERNELS; i++) {
		const struct metrics_kernel *k = &metrics_table[i];
		if (k->name[0] == '\0') continue;
		fprintf(f, "%s{\"index\":%u,\"name\":", first ? "" : ",", i);
		metrics_json_string(f, k->name);
		fprintf(f, ",\"launches\":%" PRIu64 ",\"sets\":%u,\"partial_passes\":%u,\"discarded\":%u,\"abandoned\":%u,\"state\":\"%s\"", k->launches, k->sets, k->image != NULL ? k->pass : 0, k->discarded, k->abandoned,
			k->state == METRICS_FAILED ? "failed" : k->state == METRICS_EXCLUDED ? "excluded" : "ok");
		if (k->state == METRICS_FAILED) {
			const char *message = "";
			if (k->failed_result != 0) (void)cuptiGetResultString((CUptiResult)k->failed_result, &message);
			fprintf(f, ",\"failed_op\":");
			metrics_json_string(f, k->failed_op);
			fprintf(f, ",\"failed_result\":%d,\"failed_message\":", k->failed_result);
			metrics_json_string(f, message ? message : "");
		}
		fputc('}', f);
		first = 0;
	}
	fprintf(f, "],\"sets\":[");
	for (uint32_t i = 0; i < metrics_done_count; i++) {
		const struct metrics_set *s = &metrics_done[i];
		fprintf(f, "%s{\"image\":%u,\"kernel\":%u,\"passes\":%u,\"ranges\":%" PRIu64 ",\"ns\":%" PRIu64, i ? "," : "", i, s->kernel, s->passes, s->ranges, s->ns);
		if (s->ranges == 1 && s->correlation_id != 0)
			fprintf(f, ",\"launch\":{\"context_id\":%u,\"correlation_id\":%u}", s->context_uid, s->correlation_id);
		fputc('}', f);
	}
	fprintf(f, "],\"sampled_correlation_ids\":[");
	for (uint32_t i = 0; i < metrics_flagged_count; i++) fprintf(f, "%s%" PRIu64, i ? "," : "", metrics_flagged[i]);
	fprintf(f, "],\"sampled_ids_truncated\":%s}\n", metrics_flagged_count == METRICS_FLAGGED_MAX ? "true" : "false");
	int ok = fflush(f) == 0 && !ferror(f);
	(void)fclose(f);
	if (ok) (void)rename(tmp, path);
	pthread_mutex_unlock(&metrics_mu);
}

#else /* no range profiler header in this toolkit */

static void metrics_init(void) {
	if (!metrics_directory()) return;
	metrics_refuse("agent built against a toolkit with no range profiler");
}
static void metrics_launch(CUpti_CallbackId cbid, const CUpti_CallbackData *data) { (void)cbid; (void)data; }
static void metrics_capture_callback(CUpti_CallbackDomain domain, CUpti_CallbackId cbid, const CUpti_CallbackData *data) { (void)domain; (void)cbid; (void)data; }
static void metrics_capture_wake(void) {}
static void metrics_refuse_callbacks(CUptiResult r) { (void)r; }
static void metrics_finish(void) {
	if (!metrics_requested || metrics_out[0] == '\0') return;
	char path[PATH_MAX + 96];
	snprintf(path, sizeof(path), "%s/metrics-%" PRIu64 "-%" PRIu64 ".json", metrics_out, self_pid, generation);
	FILE *f = fopen(path, "w");
	if (f == NULL) return;
	fprintf(f, "{\"version\":1,\"pid\":%" PRIu64 ",\"generation\":%" PRIu64 ",\"reason\":\"%s\",\"kernels\":[],\"sets\":[],\"sampled_correlation_ids\":[]}\n", self_pid, generation, metrics_reason);
	(void)fclose(f);
}

#endif
