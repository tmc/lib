/* Launch-plan capture. With CUDAPROF_PLAN=1 (and CUDAPROF_ARGS on, whose
   kind 14 records carry each launch's parameter bytes) the agent writes
   plan.jsonl beside the journal: one JSON line per driver call a launch
   plan is built from, in the order the calls were made. A reader turns the
   lines, the args records and the module images into a declarative plan
   that replays without the program that made it.

   Each line has "seq", its position in the file, and "correlation", the
   API correlation id the journal's records carry. Ops:

     alloc   ptr, bytes, kind (device, pitch, async, pool, managed,
             host_mapped, vmm_reserve), at the call's exit
     free    ptr, at entry
     global  ptr, bytes, name: a module or library global's address
     pad     ptr, bytes: an allocation the agent made itself, under
             CUDAPROF_PLAN_SKEW, to move the target's allocations
     copy    dir (h2d, d2h, d2d, any), dst, src, bytes, stream, and for an
             h2d copy inside the profiler range the source bytes as hex
             unless they exceed CUDAPROF_PLAN_COPY_BYTES ("host":"absent")
     fill    dst, width (1, 2, 4), value, count, stream
     launch  function, grid, block, smem, stream, attrs (id and the
             64-byte value as hex), for every driver launch
     attr    handle, kernel (CUkernel or CUfunction), attr, value
     cache   handle, kernel, config
     mark    start or stop: the profiler range a plan is cut from
     sync    stream, context or event synchronization
     hazard  a call a strong plan cannot replay: event_record,
             wait_event, host_func, graph_launch, vmm_map, copy_2d,
             fill_2d
     failed  a recorded call that returned an error, at its exit

   Lines are written on the calling thread, under a mutex, with write(2):
   unlike the rest of the agent this mode spends the target's time, and a
   capture made with it is never timed. A line that cannot be written is
   counted in plan_lost, which the reader requires to be zero. */
#ifndef CUDAPROF_CUPTI_PLAN_H
#define CUDAPROF_CUPTI_PLAN_H

static int plan_requested, plan_enabled;
static int plan_fd = -1;
static pthread_mutex_t plan_mu = PTHREAD_MUTEX_INITIALIZER;
static uint64_t plan_seq;
static uint64_t plan_copy_bytes = 1u << 20;
static uint64_t plan_skew_seed;
static int plan_skew;
static uint64_t plan_skew_count;
static _Atomic int plan_in_range;
static _Atomic uint64_t plan_lost;

typedef CUresult (*plan_mem_alloc_fn)(CUdeviceptr *, size_t);
static plan_mem_alloc_fn fn_plan_mem_alloc;

static void plan_configure(void) {
	const char *v = getenv("CUDAPROF_PLAN");
	plan_requested = v != NULL && strcmp(v, "1") == 0;
	plan_copy_bytes = env_bytes("CUDAPROF_PLAN_COPY_BYTES", plan_copy_bytes);
	const char *s = getenv("CUDAPROF_PLAN_SKEW");
	if (s != NULL) {
		/* A decimal seed greater than zero; 0, empty or anything else
		   leaves the allocations alone. */
		char *end = NULL;
		unsigned long long v = strtoull(s, &end, 10);
		if (*s >= '0' && *s <= '9' && end != NULL && *end == '\0' && v > 0) {
			plan_skew = 1;
			plan_skew_seed = v;
		}
	}
}

/* plan_line writes one line: the head, the caller's fields, and an
   optional hex tail of n bytes from p. */
static void plan_line(const char *op, uint32_t correlation, CUpti_CallbackId cbid, const char *fields, const char *hexkey, const unsigned char *p, size_t n) {
	static const char digits[] = "0123456789abcdef";
	char head[160];
	pthread_mutex_lock(&plan_mu);
	uint64_t seq = plan_seq++;
	int h = snprintf(head, sizeof head, "{\"seq\":%" PRIu64 ",\"op\":\"%s\",\"correlation\":%u,\"cbid\":%u", seq, op, correlation, (unsigned)cbid);
	size_t fl = strlen(fields);
	size_t total = (size_t)h + fl + 4 + (hexkey != NULL ? strlen(hexkey) + 6 + 2 * n : 0);
	char small[1024];
	char *buf = total <= sizeof small ? small : malloc(total);
	if (buf == NULL || h <= 0) {
		atomic_fetch_add(&plan_lost, 1);
		pthread_mutex_unlock(&plan_mu);
		return;
	}
	size_t k = 0;
	memcpy(buf, head, (size_t)h);
	k += (size_t)h;
	memcpy(buf + k, fields, fl);
	k += fl;
	if (hexkey != NULL) {
		k += (size_t)sprintf(buf + k, ",\"%s\":\"", hexkey);
		for (size_t i = 0; i < n; i++) {
			buf[k++] = digits[p[i] >> 4];
			buf[k++] = digits[p[i] & 15];
		}
		buf[k++] = '"';
	}
	buf[k++] = '}';
	buf[k++] = '\n';
	if (plan_fd < 0 || write_all(plan_fd, (const unsigned char *)buf, k) != 0) atomic_fetch_add(&plan_lost, 1);
	pthread_mutex_unlock(&plan_mu);
	if (buf != small) free(buf);
}

static void plan_fields(const char *op, const CUpti_CallbackData *d, CUpti_CallbackId cbid, const char *fmt, ...) __attribute__((format(printf, 4, 5)));
static void plan_fields(const char *op, const CUpti_CallbackData *d, CUpti_CallbackId cbid, const char *fmt, ...) {
	char f[768];
	va_list ap;
	va_start(ap, fmt);
	int n = vsnprintf(f, sizeof f, fmt, ap);
	va_end(ap);
	if (n < 0 || (size_t)n >= sizeof f) {
		atomic_fetch_add(&plan_lost, 1);
		return;
	}
	plan_line(op, d->correlationId, cbid, f, NULL, NULL, 0);
}

static uint64_t plan_mix(uint64_t x) {
	x += 0x9e3779b97f4a7c15ull;
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
	x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
	return x ^ (x >> 31);
}

/* plan_pad allocates 1 to 15 MiB-pairs before a target allocation, so a
   second capture places the target's allocations at different distances
   from one another, not merely shifted. */
static void plan_pad(const CUpti_CallbackData *d, CUpti_CallbackId cbid) {
	if (!plan_skew || fn_plan_mem_alloc == NULL) return;
	size_t bytes = (size_t)((plan_mix(plan_skew_seed ^ plan_skew_count++) % 15) + 1) << 21;
	CUdeviceptr p = 0;
	resolving = 1;
	CUresult r = fn_plan_mem_alloc(&p, bytes);
	resolving = 0;
	plan_fields("pad", d, cbid, ",\"ptr\":%llu,\"bytes\":%zu,\"result\":%d", (unsigned long long)p, bytes, (int)r);
}

static void plan_alloc_exit(const CUpti_CallbackData *d, CUpti_CallbackId cbid, CUdeviceptr *dptr, size_t bytes, const char *kind) {
	if (dptr == NULL) return;
	plan_fields("alloc", d, cbid, ",\"ptr\":%llu,\"bytes\":%zu,\"kind\":\"%s\"", (unsigned long long)*dptr, bytes, kind);
}

static void plan_copy(const CUpti_CallbackData *d, CUpti_CallbackId cbid, const char *dir, CUdeviceptr dst, CUdeviceptr src, size_t bytes, CUstream stream, const void *host) {
	char f[256];
	int n = snprintf(f, sizeof f, ",\"dir\":\"%s\",\"dst\":%llu,\"src\":%llu,\"bytes\":%zu,\"stream\":%llu", dir,
		(unsigned long long)dst, (unsigned long long)src, bytes, (unsigned long long)(uintptr_t)stream);
	if (n < 0 || (size_t)n >= sizeof f) {
		atomic_fetch_add(&plan_lost, 1);
		return;
	}
	if (host == NULL || !atomic_load(&plan_in_range)) {
		plan_line("copy", d->correlationId, cbid, f, NULL, NULL, 0);
		return;
	}
	if (bytes > plan_copy_bytes) {
		if ((size_t)n + 20 < sizeof f) strcat(f, ",\"host\":\"absent\"");
		plan_line("copy", d->correlationId, cbid, f, NULL, NULL, 0);
		return;
	}
	plan_line("copy", d->correlationId, cbid, f, "hex", (const unsigned char *)host, bytes);
}

static void plan_launch(const CUpti_CallbackData *d, CUpti_CallbackId cbid, const void *f, const unsigned grid[3], const unsigned block[3], unsigned smem, CUstream stream, const CUlaunchAttribute *attrs, unsigned nattrs) {
	char buf[768];
	int n = snprintf(buf, sizeof buf, ",\"function\":%llu,\"grid\":[%u,%u,%u],\"block\":[%u,%u,%u],\"smem\":%u,\"stream\":%llu,\"attrs\":[",
		(unsigned long long)(uintptr_t)f, grid[0], grid[1], grid[2], block[0], block[1], block[2], smem, (unsigned long long)(uintptr_t)stream);
	if (n < 0 || (size_t)n >= sizeof buf) {
		atomic_fetch_add(&plan_lost, 1);
		return;
	}
	for (unsigned i = 0; i < nattrs && attrs != NULL; i++) {
		const unsigned char *v = (const unsigned char *)&attrs[i].value;
		int w = snprintf(buf + n, sizeof buf - (size_t)n, "%s{\"id\":%d,\"hex\":\"", i ? "," : "", (int)attrs[i].id);
		if (w < 0 || (size_t)w >= sizeof buf - (size_t)n) {
			atomic_fetch_add(&plan_lost, 1);
			return;
		}
		n += w;
		for (size_t j = 0; j < sizeof attrs[i].value; j++) {
			w = snprintf(buf + n, sizeof buf - (size_t)n, "%02x", v[j]);
			if (w < 0 || (size_t)w >= sizeof buf - (size_t)n) {
				atomic_fetch_add(&plan_lost, 1);
				return;
			}
			n += w;
		}
		w = snprintf(buf + n, sizeof buf - (size_t)n, "\"}");
		if (w < 0 || (size_t)w >= sizeof buf - (size_t)n) {
			atomic_fetch_add(&plan_lost, 1);
			return;
		}
		n += w;
	}
	if ((size_t)n + 2 >= sizeof buf) {
		atomic_fetch_add(&plan_lost, 1);
		return;
	}
	strcat(buf, "]");
	plan_line("launch", d->correlationId, cbid, buf, NULL, NULL, 0);
}

static void plan_callback(CUpti_CallbackDomain domain, CUpti_CallbackId cbid, const CUpti_CallbackData *d) {
	if (domain != CUPTI_CB_DOMAIN_DRIVER_API) return;
	/* A call with no parameters, such as cuProfilerStart, has none. */
	if (d->callbackSite == CUPTI_API_ENTER) {
		switch (cbid) {
		case CUPTI_DRIVER_TRACE_CBID_cuProfilerStart:
			atomic_store(&plan_in_range, 1);
			plan_fields("mark", d, cbid, ",\"what\":\"start\"");
			return;
		case CUPTI_DRIVER_TRACE_CBID_cuProfilerStop:
			plan_fields("mark", d, cbid, ",\"what\":\"stop\"");
			atomic_store(&plan_in_range, 0);
			return;
		case CUPTI_DRIVER_TRACE_CBID_cuCtxSynchronize:
#if !defined(CUDA_VERSION) || CUDA_VERSION >= 13000
		case CUPTI_DRIVER_TRACE_CBID_cuCtxSynchronize_v2:
#endif
			plan_fields("sync", d, cbid, ",\"what\":\"context\"");
			return;
		}
	}
	if (d->functionParams == NULL) return;
	const void *fp = d->functionParams;
	if (d->callbackSite == CUPTI_API_EXIT) {
		CUresult r = d->functionReturnValue != NULL ? *(const CUresult *)d->functionReturnValue : CUDA_SUCCESS;
		if (r != CUDA_SUCCESS) {
			plan_fields("failed", d, cbid, ",\"result\":%d", (int)r);
			return;
		}
		switch (cbid) {
		case CUPTI_DRIVER_TRACE_CBID_cuMemAlloc_v2: {
			const cuMemAlloc_v2_params *p = fp;
			plan_alloc_exit(d, cbid, p->dptr, p->bytesize, "device");
			break;
		}
		case CUPTI_DRIVER_TRACE_CBID_cuMemAllocPitch_v2: {
			const cuMemAllocPitch_v2_params *p = fp;
			plan_alloc_exit(d, cbid, p->dptr, p->pPitch != NULL ? *p->pPitch * p->Height : 0, "pitch");
			break;
		}
		case CUPTI_DRIVER_TRACE_CBID_cuMemAllocAsync:
		case CUPTI_DRIVER_TRACE_CBID_cuMemAllocAsync_ptsz: {
			const cuMemAllocAsync_params *p = fp;
			plan_alloc_exit(d, cbid, p->dptr, p->bytesize, "async");
			break;
		}
		case CUPTI_DRIVER_TRACE_CBID_cuMemAllocFromPoolAsync:
		case CUPTI_DRIVER_TRACE_CBID_cuMemAllocFromPoolAsync_ptsz: {
			const cuMemAllocFromPoolAsync_params *p = fp;
			plan_alloc_exit(d, cbid, p->dptr, p->bytesize, "pool");
			break;
		}
		case CUPTI_DRIVER_TRACE_CBID_cuMemAllocManaged: {
			const cuMemAllocManaged_params *p = fp;
			plan_alloc_exit(d, cbid, p->dptr, p->bytesize, "managed");
			break;
		}
		case CUPTI_DRIVER_TRACE_CBID_cuMemHostGetDevicePointer_v2: {
			const cuMemHostGetDevicePointer_v2_params *p = fp;
			plan_alloc_exit(d, cbid, p->pdptr, 0, "host_mapped");
			break;
		}
		case CUPTI_DRIVER_TRACE_CBID_cuMemAddressReserve: {
			const cuMemAddressReserve_params *p = fp;
			plan_alloc_exit(d, cbid, p->ptr, p->size, "vmm_reserve");
			break;
		}
		case CUPTI_DRIVER_TRACE_CBID_cuModuleGetGlobal_v2: {
			const cuModuleGetGlobal_v2_params *p = fp;
			if (p->dptr != NULL)
				plan_fields("global", d, cbid, ",\"ptr\":%llu,\"bytes\":%zu", (unsigned long long)*p->dptr, p->bytes != NULL ? *p->bytes : 0);
			break;
		}
		case CUPTI_DRIVER_TRACE_CBID_cuLibraryGetGlobal: {
			const cuLibraryGetGlobal_params *p = fp;
			if (p->dptr != NULL)
				plan_fields("global", d, cbid, ",\"ptr\":%llu,\"bytes\":%zu", (unsigned long long)*p->dptr, p->bytes != NULL ? *p->bytes : 0);
			break;
		}
		}
		return;
	}
	switch (cbid) {
	case CUPTI_DRIVER_TRACE_CBID_cuMemAlloc_v2:
	case CUPTI_DRIVER_TRACE_CBID_cuMemAllocPitch_v2:
		plan_pad(d, cbid);
		break;
	case CUPTI_DRIVER_TRACE_CBID_cuMemFree_v2: {
		const cuMemFree_v2_params *p = fp;
		plan_fields("free", d, cbid, ",\"ptr\":%llu", (unsigned long long)p->dptr);
		break;
	}
	case CUPTI_DRIVER_TRACE_CBID_cuMemFreeAsync:
	case CUPTI_DRIVER_TRACE_CBID_cuMemFreeAsync_ptsz: {
		const cuMemFreeAsync_params *p = fp;
		plan_fields("free", d, cbid, ",\"ptr\":%llu,\"stream\":%llu", (unsigned long long)p->dptr, (unsigned long long)(uintptr_t)p->hStream);
		break;
	}
	case CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoD_v2:
	case CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoD_v2_ptds: {
		const cuMemcpyHtoD_v2_params *p = fp;
		plan_copy(d, cbid, "h2d", p->dstDevice, (CUdeviceptr)(uintptr_t)p->srcHost, p->ByteCount, NULL, p->srcHost);
		break;
	}
	case CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoDAsync_v2:
	case CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoDAsync_v2_ptsz: {
		const cuMemcpyHtoDAsync_v2_params *p = fp;
		plan_copy(d, cbid, "h2d", p->dstDevice, (CUdeviceptr)(uintptr_t)p->srcHost, p->ByteCount, p->hStream, p->srcHost);
		break;
	}
	case CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoH_v2:
	case CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoH_v2_ptds: {
		const cuMemcpyDtoH_v2_params *p = fp;
		plan_copy(d, cbid, "d2h", (CUdeviceptr)(uintptr_t)p->dstHost, p->srcDevice, p->ByteCount, NULL, NULL);
		break;
	}
	case CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoHAsync_v2:
	case CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoHAsync_v2_ptsz: {
		const cuMemcpyDtoHAsync_v2_params *p = fp;
		plan_copy(d, cbid, "d2h", (CUdeviceptr)(uintptr_t)p->dstHost, p->srcDevice, p->ByteCount, p->hStream, NULL);
		break;
	}
	case CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoD_v2:
	case CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoD_v2_ptds: {
		const cuMemcpyDtoD_v2_params *p = fp;
		plan_copy(d, cbid, "d2d", p->dstDevice, p->srcDevice, p->ByteCount, NULL, NULL);
		break;
	}
	case CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoDAsync_v2:
	case CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoDAsync_v2_ptsz: {
		const cuMemcpyDtoDAsync_v2_params *p = fp;
		plan_copy(d, cbid, "d2d", p->dstDevice, p->srcDevice, p->ByteCount, p->hStream, NULL);
		break;
	}
	case CUPTI_DRIVER_TRACE_CBID_cuMemcpy:
	case CUPTI_DRIVER_TRACE_CBID_cuMemcpy_ptds: {
		const cuMemcpy_params *p = fp;
		plan_copy(d, cbid, "any", p->dst, p->src, p->ByteCount, NULL, NULL);
		break;
	}
	case CUPTI_DRIVER_TRACE_CBID_cuMemcpyAsync:
	case CUPTI_DRIVER_TRACE_CBID_cuMemcpyAsync_ptsz: {
		const cuMemcpyAsync_params *p = fp;
		plan_copy(d, cbid, "any", p->dst, p->src, p->ByteCount, p->hStream, NULL);
		break;
	}
	case CUPTI_DRIVER_TRACE_CBID_cuMemsetD8_v2:
	case CUPTI_DRIVER_TRACE_CBID_cuMemsetD8_v2_ptds: {
		const cuMemsetD8_v2_params *p = fp;
		plan_fields("fill", d, cbid, ",\"dst\":%llu,\"width\":1,\"value\":%u,\"count\":%zu,\"stream\":0", (unsigned long long)p->dstDevice, (unsigned)p->uc, p->N);
		break;
	}
	case CUPTI_DRIVER_TRACE_CBID_cuMemsetD8Async:
	case CUPTI_DRIVER_TRACE_CBID_cuMemsetD8Async_ptsz: {
		const cuMemsetD8Async_params *p = fp;
		plan_fields("fill", d, cbid, ",\"dst\":%llu,\"width\":1,\"value\":%u,\"count\":%zu,\"stream\":%llu", (unsigned long long)p->dstDevice, (unsigned)p->uc, p->N, (unsigned long long)(uintptr_t)p->hStream);
		break;
	}
	case CUPTI_DRIVER_TRACE_CBID_cuMemsetD16_v2:
	case CUPTI_DRIVER_TRACE_CBID_cuMemsetD16_v2_ptds: {
		const cuMemsetD16_v2_params *p = fp;
		plan_fields("fill", d, cbid, ",\"dst\":%llu,\"width\":2,\"value\":%u,\"count\":%zu,\"stream\":0", (unsigned long long)p->dstDevice, (unsigned)p->us, p->N);
		break;
	}
	case CUPTI_DRIVER_TRACE_CBID_cuMemsetD16Async:
	case CUPTI_DRIVER_TRACE_CBID_cuMemsetD16Async_ptsz: {
		const cuMemsetD16Async_params *p = fp;
		plan_fields("fill", d, cbid, ",\"dst\":%llu,\"width\":2,\"value\":%u,\"count\":%zu,\"stream\":%llu", (unsigned long long)p->dstDevice, (unsigned)p->us, p->N, (unsigned long long)(uintptr_t)p->hStream);
		break;
	}
	case CUPTI_DRIVER_TRACE_CBID_cuMemsetD32_v2:
	case CUPTI_DRIVER_TRACE_CBID_cuMemsetD32_v2_ptds: {
		const cuMemsetD32_v2_params *p = fp;
		plan_fields("fill", d, cbid, ",\"dst\":%llu,\"width\":4,\"value\":%u,\"count\":%zu,\"stream\":0", (unsigned long long)p->dstDevice, p->ui, p->N);
		break;
	}
	case CUPTI_DRIVER_TRACE_CBID_cuMemsetD32Async:
	case CUPTI_DRIVER_TRACE_CBID_cuMemsetD32Async_ptsz: {
		const cuMemsetD32Async_params *p = fp;
		plan_fields("fill", d, cbid, ",\"dst\":%llu,\"width\":4,\"value\":%u,\"count\":%zu,\"stream\":%llu", (unsigned long long)p->dstDevice, p->ui, p->N, (unsigned long long)(uintptr_t)p->hStream);
		break;
	}
	case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel:
	case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz:
	case CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel:
	case CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz: {
		/* The cooperative launch's parameters lead with the same fields. */
		const cuLaunchKernel_params *p = fp;
		unsigned grid[3] = {p->gridDimX, p->gridDimY, p->gridDimZ}, block[3] = {p->blockDimX, p->blockDimY, p->blockDimZ};
		plan_launch(d, cbid, p->f, grid, block, p->sharedMemBytes, p->hStream, NULL, 0);
		break;
	}
	case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx:
	case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz: {
		const cuLaunchKernelEx_params *p = fp;
		if (p->config == NULL) break;
		const CUlaunchConfig *c = p->config;
		unsigned grid[3] = {c->gridDimX, c->gridDimY, c->gridDimZ}, block[3] = {c->blockDimX, c->blockDimY, c->blockDimZ};
		plan_launch(d, cbid, p->f, grid, block, c->sharedMemBytes, c->hStream, c->attrs, c->numAttrs);
		break;
	}
	case CUPTI_DRIVER_TRACE_CBID_cuFuncSetAttribute: {
		const cuFuncSetAttribute_params *p = fp;
		plan_fields("attr", d, cbid, ",\"handle\":%llu,\"kernel\":false,\"attr\":%d,\"value\":%d", (unsigned long long)(uintptr_t)p->hfunc, (int)p->attrib, p->value);
		break;
	}
	case CUPTI_DRIVER_TRACE_CBID_cuKernelSetAttribute: {
		const cuKernelSetAttribute_params *p = fp;
		plan_fields("attr", d, cbid, ",\"handle\":%llu,\"kernel\":true,\"attr\":%d,\"value\":%d,\"dev\":%d", (unsigned long long)(uintptr_t)p->kernel, (int)p->attrib, p->val, (int)p->dev);
		break;
	}
	case CUPTI_DRIVER_TRACE_CBID_cuFuncSetCacheConfig: {
		const cuFuncSetCacheConfig_params *p = fp;
		plan_fields("cache", d, cbid, ",\"handle\":%llu,\"kernel\":false,\"config\":%d", (unsigned long long)(uintptr_t)p->hfunc, (int)p->config);
		break;
	}
	case CUPTI_DRIVER_TRACE_CBID_cuKernelSetCacheConfig: {
		const cuKernelSetCacheConfig_params *p = fp;
		plan_fields("cache", d, cbid, ",\"handle\":%llu,\"kernel\":true,\"config\":%d", (unsigned long long)(uintptr_t)p->kernel, (int)p->config);
		break;
	}
	case CUPTI_DRIVER_TRACE_CBID_cuStreamSynchronize:
	case CUPTI_DRIVER_TRACE_CBID_cuStreamSynchronize_ptsz: {
		const cuStreamSynchronize_params *p = fp;
		plan_fields("sync", d, cbid, ",\"what\":\"stream\",\"stream\":%llu", (unsigned long long)(uintptr_t)p->hStream);
		break;
	}
	case CUPTI_DRIVER_TRACE_CBID_cuEventSynchronize:
		plan_fields("sync", d, cbid, ",\"what\":\"event\"");
		break;
	case CUPTI_DRIVER_TRACE_CBID_cuEventRecord:
	case CUPTI_DRIVER_TRACE_CBID_cuEventRecord_ptsz: {
		const cuEventRecord_params *p = fp;
		plan_fields("hazard", d, cbid, ",\"what\":\"event_record\",\"stream\":%llu", (unsigned long long)(uintptr_t)p->hStream);
		break;
	}
	case CUPTI_DRIVER_TRACE_CBID_cuEventRecordWithFlags:
	case CUPTI_DRIVER_TRACE_CBID_cuEventRecordWithFlags_ptsz: {
		const cuEventRecordWithFlags_params *p = fp;
		plan_fields("hazard", d, cbid, ",\"what\":\"event_record\",\"stream\":%llu", (unsigned long long)(uintptr_t)p->hStream);
		break;
	}
	case CUPTI_DRIVER_TRACE_CBID_cuStreamWaitEvent:
	case CUPTI_DRIVER_TRACE_CBID_cuStreamWaitEvent_ptsz: {
		const cuStreamWaitEvent_params *p = fp;
		plan_fields("hazard", d, cbid, ",\"what\":\"wait_event\",\"stream\":%llu", (unsigned long long)(uintptr_t)p->hStream);
		break;
	}
	case CUPTI_DRIVER_TRACE_CBID_cuLaunchHostFunc:
	case CUPTI_DRIVER_TRACE_CBID_cuLaunchHostFunc_ptsz:
	case CUPTI_DRIVER_TRACE_CBID_cuStreamAddCallback:
	case CUPTI_DRIVER_TRACE_CBID_cuStreamAddCallback_ptsz:
		plan_fields("hazard", d, cbid, ",\"what\":\"host_func\"");
		break;
	case CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch:
	case CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz:
		plan_fields("hazard", d, cbid, ",\"what\":\"graph_launch\"");
		break;
	case CUPTI_DRIVER_TRACE_CBID_cuMemMap:
		plan_fields("hazard", d, cbid, ",\"what\":\"vmm_map\"");
		break;
	case CUPTI_DRIVER_TRACE_CBID_cuMemcpy2D_v2:
	case CUPTI_DRIVER_TRACE_CBID_cuMemcpy2DAsync_v2:
	case CUPTI_DRIVER_TRACE_CBID_cuMemcpy3D_v2:
	case CUPTI_DRIVER_TRACE_CBID_cuMemcpy3DAsync_v2:
	case CUPTI_DRIVER_TRACE_CBID_cuMemcpyPeer:
	case CUPTI_DRIVER_TRACE_CBID_cuMemcpyPeerAsync:
		plan_fields("hazard", d, cbid, ",\"what\":\"copy_2d\"");
		break;
	case CUPTI_DRIVER_TRACE_CBID_cuMemsetD2D8_v2:
	case CUPTI_DRIVER_TRACE_CBID_cuMemsetD2D16_v2:
	case CUPTI_DRIVER_TRACE_CBID_cuMemsetD2D32_v2:
	case CUPTI_DRIVER_TRACE_CBID_cuMemsetD2D8Async:
	case CUPTI_DRIVER_TRACE_CBID_cuMemsetD2D16Async:
	case CUPTI_DRIVER_TRACE_CBID_cuMemsetD2D32Async:
		plan_fields("hazard", d, cbid, ",\"what\":\"fill_2d\"");
		break;
	}
}

static const CUpti_CallbackId plan_cbids[] = {
	CUPTI_DRIVER_TRACE_CBID_cuMemAlloc_v2, CUPTI_DRIVER_TRACE_CBID_cuMemAllocPitch_v2,
	CUPTI_DRIVER_TRACE_CBID_cuMemAllocAsync, CUPTI_DRIVER_TRACE_CBID_cuMemAllocAsync_ptsz,
	CUPTI_DRIVER_TRACE_CBID_cuMemAllocFromPoolAsync, CUPTI_DRIVER_TRACE_CBID_cuMemAllocFromPoolAsync_ptsz,
	CUPTI_DRIVER_TRACE_CBID_cuMemAllocManaged, CUPTI_DRIVER_TRACE_CBID_cuMemHostGetDevicePointer_v2,
	CUPTI_DRIVER_TRACE_CBID_cuMemAddressReserve, CUPTI_DRIVER_TRACE_CBID_cuMemMap,
	CUPTI_DRIVER_TRACE_CBID_cuModuleGetGlobal_v2, CUPTI_DRIVER_TRACE_CBID_cuLibraryGetGlobal,
	CUPTI_DRIVER_TRACE_CBID_cuMemFree_v2, CUPTI_DRIVER_TRACE_CBID_cuMemFreeAsync, CUPTI_DRIVER_TRACE_CBID_cuMemFreeAsync_ptsz,
	CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoD_v2, CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoD_v2_ptds,
	CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoDAsync_v2, CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoDAsync_v2_ptsz,
	CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoH_v2, CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoH_v2_ptds,
	CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoHAsync_v2, CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoHAsync_v2_ptsz,
	CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoD_v2, CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoD_v2_ptds,
	CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoDAsync_v2, CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoDAsync_v2_ptsz,
	CUPTI_DRIVER_TRACE_CBID_cuMemcpy, CUPTI_DRIVER_TRACE_CBID_cuMemcpy_ptds,
	CUPTI_DRIVER_TRACE_CBID_cuMemcpyAsync, CUPTI_DRIVER_TRACE_CBID_cuMemcpyAsync_ptsz,
	CUPTI_DRIVER_TRACE_CBID_cuMemsetD8_v2, CUPTI_DRIVER_TRACE_CBID_cuMemsetD8_v2_ptds,
	CUPTI_DRIVER_TRACE_CBID_cuMemsetD8Async, CUPTI_DRIVER_TRACE_CBID_cuMemsetD8Async_ptsz,
	CUPTI_DRIVER_TRACE_CBID_cuMemsetD16_v2, CUPTI_DRIVER_TRACE_CBID_cuMemsetD16_v2_ptds,
	CUPTI_DRIVER_TRACE_CBID_cuMemsetD16Async, CUPTI_DRIVER_TRACE_CBID_cuMemsetD16Async_ptsz,
	CUPTI_DRIVER_TRACE_CBID_cuMemsetD32_v2, CUPTI_DRIVER_TRACE_CBID_cuMemsetD32_v2_ptds,
	CUPTI_DRIVER_TRACE_CBID_cuMemsetD32Async, CUPTI_DRIVER_TRACE_CBID_cuMemsetD32Async_ptsz,
	CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz,
	CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel, CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz,
	CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz,
	CUPTI_DRIVER_TRACE_CBID_cuFuncSetAttribute, CUPTI_DRIVER_TRACE_CBID_cuKernelSetAttribute,
	CUPTI_DRIVER_TRACE_CBID_cuFuncSetCacheConfig, CUPTI_DRIVER_TRACE_CBID_cuKernelSetCacheConfig,
	CUPTI_DRIVER_TRACE_CBID_cuProfilerStart, CUPTI_DRIVER_TRACE_CBID_cuProfilerStop,
	CUPTI_DRIVER_TRACE_CBID_cuStreamSynchronize, CUPTI_DRIVER_TRACE_CBID_cuStreamSynchronize_ptsz,
	CUPTI_DRIVER_TRACE_CBID_cuCtxSynchronize,
#if !defined(CUDA_VERSION) || CUDA_VERSION >= 13000
	CUPTI_DRIVER_TRACE_CBID_cuCtxSynchronize_v2,
#endif
	CUPTI_DRIVER_TRACE_CBID_cuEventSynchronize,
	CUPTI_DRIVER_TRACE_CBID_cuEventRecord, CUPTI_DRIVER_TRACE_CBID_cuEventRecord_ptsz,
	CUPTI_DRIVER_TRACE_CBID_cuEventRecordWithFlags, CUPTI_DRIVER_TRACE_CBID_cuEventRecordWithFlags_ptsz,
	CUPTI_DRIVER_TRACE_CBID_cuStreamWaitEvent, CUPTI_DRIVER_TRACE_CBID_cuStreamWaitEvent_ptsz,
	CUPTI_DRIVER_TRACE_CBID_cuLaunchHostFunc, CUPTI_DRIVER_TRACE_CBID_cuLaunchHostFunc_ptsz,
	CUPTI_DRIVER_TRACE_CBID_cuStreamAddCallback, CUPTI_DRIVER_TRACE_CBID_cuStreamAddCallback_ptsz,
	CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch, CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz,
	CUPTI_DRIVER_TRACE_CBID_cuMemcpy2D_v2, CUPTI_DRIVER_TRACE_CBID_cuMemcpy2DAsync_v2,
	CUPTI_DRIVER_TRACE_CBID_cuMemcpy3D_v2, CUPTI_DRIVER_TRACE_CBID_cuMemcpy3DAsync_v2,
	CUPTI_DRIVER_TRACE_CBID_cuMemcpyPeer, CUPTI_DRIVER_TRACE_CBID_cuMemcpyPeerAsync,
	CUPTI_DRIVER_TRACE_CBID_cuMemsetD2D8_v2, CUPTI_DRIVER_TRACE_CBID_cuMemsetD2D16_v2, CUPTI_DRIVER_TRACE_CBID_cuMemsetD2D32_v2,
	CUPTI_DRIVER_TRACE_CBID_cuMemsetD2D8Async, CUPTI_DRIVER_TRACE_CBID_cuMemsetD2D16Async, CUPTI_DRIVER_TRACE_CBID_cuMemsetD2D32Async,
};

/* plan_arm opens plan.jsonl and enables every callback the plan needs. It
   arms nothing unless all of them are on and kernel arguments are being
   captured: a plan missing a kind of call would read as one without it.
   The first line states the configuration. */
static int plan_arm(CUpti_SubscriberHandle sub, int args_on) {
	if (!plan_requested) return 0;
	if (!args_on || worker_dir[0] == '\0') {
		const char *why = !args_on ? "{\"protocol\":1,\"failure\":\"plan capture needs CUDAPROF_ARGS\"}" : "{\"protocol\":1,\"failure\":\"plan capture needs CUDAPROF_TRANSPORT\"}";
		(void)write_record(KIND_FAILURE, now_ns(), why, strlen(why));
		return 0;
	}
	for (size_t i = 0; i < sizeof plan_cbids / sizeof plan_cbids[0]; i++) {
		CUptiResult r = cuptiEnableCallback(1, sub, CUPTI_CB_DOMAIN_DRIVER_API, plan_cbids[i]);
		if (r != CUPTI_SUCCESS) {
			record_cupti_failure("cuptiEnableCallback(plan)", r);
			return 0;
		}
	}
	char path[PATH_MAX];
	if (snprintf(path, sizeof path, "%s/plan.jsonl", worker_dir) >= (int)sizeof path) return 0;
	plan_fd = open(path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0600);
	if (plan_fd < 0) return 0;
	*(void **)(&fn_plan_mem_alloc) = driver_symbol("cuMemAlloc_v2");
	char head[256];
	int n = snprintf(head, sizeof head, "{\"seq\":-1,\"op\":\"config\",\"protocol\":1,\"copy_bytes\":%" PRIu64 ",\"skew\":%s,\"skew_seed\":%" PRIu64 "}\n",
		plan_copy_bytes, plan_skew ? "true" : "false", plan_skew_seed);
	if (n <= 0 || write_all(plan_fd, (const unsigned char *)head, (size_t)n) != 0) return 0;
	return 1;
}

/* plan_close writes the closing line, whose "lost" a reader requires to be
   zero, and closes the file. */
static void plan_close(void) {
	if (plan_fd < 0) return;
	pthread_mutex_lock(&plan_mu);
	char tail[128];
	int n = snprintf(tail, sizeof tail, "{\"seq\":%" PRIu64 ",\"op\":\"end\",\"lost\":%" PRIu64 "}\n", plan_seq, atomic_load(&plan_lost));
	if (n > 0) (void)write_all(plan_fd, (const unsigned char *)tail, (size_t)n);
	(void)fsync(plan_fd);
	(void)close(plan_fd);
	plan_fd = -1;
	pthread_mutex_unlock(&plan_mu);
}

#endif
