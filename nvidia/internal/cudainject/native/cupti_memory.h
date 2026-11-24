/* Optional Unified Memory tracing. UM records describe migration/fault service,
   not device occupancy or current page residency. The documented record layout
   is CUpti_ActivityUnifiedMemoryCounter3 in qualified CUDA 12.9/13.x headers. */
#ifndef CUDAPROF_CUPTI_MEMORY_H
#define CUDAPROF_CUPTI_MEMORY_H

_Static_assert(offsetof(CUpti_ActivityUnifiedMemoryCounter3, value) == 8, "UM value layout");
_Static_assert(offsetof(CUpti_ActivityUnifiedMemoryCounter3, address) == 32, "UM address layout");
_Static_assert(offsetof(CUpti_ActivityUnifiedMemoryCounter3, processors) == 64, "UM processors layout");
_Static_assert(sizeof(CUpti_ActivityUnifiedMemoryCounter3) == 104, "UM record layout");
static int um_requested, um_enabled;
static int memory_policy_requested;
static unsigned memory_policy_enabled;
static int memory_policy_results[4] = {-1,-1,-1,-1};
static int memory_timeline_requested;
static int memory_timeline_enabled;
static unsigned memory_timeline_driver_enabled;
static unsigned memory_timeline_runtime_enabled;

#define MEM_CAPTURE_SLOTS 64
static pthread_mutex_t mem_capture_mu = PTHREAD_MUTEX_INITIALIZER;
static struct {
 uint64_t stream;
 uint64_t graph_id;
 int depth;
} mem_capture_slots[MEM_CAPTURE_SLOTS];
static _Atomic uint64_t mem_capture_seq;

static void mem_capture_stream_enter(uint64_t stream, uint64_t graph_hint) {
 uint64_t gid = graph_hint != 0 ? graph_hint : (atomic_fetch_add_explicit(&mem_capture_seq, 1, memory_order_relaxed) + 1);
 pthread_mutex_lock(&mem_capture_mu);
 int free_idx = -1;
 for (int i = 0; i < MEM_CAPTURE_SLOTS; i++) {
  if (mem_capture_slots[i].depth > 0 && mem_capture_slots[i].stream == stream) {
   mem_capture_slots[i].depth++;
   if (graph_hint != 0) mem_capture_slots[i].graph_id = graph_hint;
   pthread_mutex_unlock(&mem_capture_mu);
   return;
  }
  if (mem_capture_slots[i].depth == 0 && free_idx < 0) free_idx = i;
 }
 if (free_idx >= 0) {
  mem_capture_slots[free_idx].stream = stream;
  mem_capture_slots[free_idx].graph_id = gid;
  mem_capture_slots[free_idx].depth = 1;
 }
 pthread_mutex_unlock(&mem_capture_mu);
}

static void mem_capture_stream_exit(uint64_t stream) {
 pthread_mutex_lock(&mem_capture_mu);
 for (int i = 0; i < MEM_CAPTURE_SLOTS; i++) {
  if (mem_capture_slots[i].depth > 0 && mem_capture_slots[i].stream == stream) {
   mem_capture_slots[i].depth--;
   if (mem_capture_slots[i].depth <= 0) {
    mem_capture_slots[i].depth = 0;
    mem_capture_slots[i].stream = 0;
    mem_capture_slots[i].graph_id = 0;
   }
   break;
  }
 }
 pthread_mutex_unlock(&mem_capture_mu);
}

static int mem_is_stream_capturing(uint64_t stream, uint64_t *graph_id_out) {
 *graph_id_out = 0;
 if (atomic_load_explicit(&in_graph_capture, memory_order_relaxed) <= 0) return 0;
 int found = 0;
 pthread_mutex_lock(&mem_capture_mu);
 for (int i = 0; i < MEM_CAPTURE_SLOTS; i++) {
  if (mem_capture_slots[i].depth > 0 && (mem_capture_slots[i].stream == stream || stream == 0)) {
   *graph_id_out = mem_capture_slots[i].graph_id;
   found = 1;
   break;
  }
 }
 pthread_mutex_unlock(&mem_capture_mu);
 return found;
}

static void mem_track_stream_capture(CUpti_CallbackDomain domain, CUpti_CallbackId cbid, const CUpti_CallbackData *data) {
 if (!memory_timeline_requested || data == NULL || data->functionParams == NULL || data->callbackSite != CUPTI_API_EXIT) return;
 int begin = 0, end = 0;
 uint64_t stream = 0;
 if (domain == CUPTI_CB_DOMAIN_DRIVER_API) {
  switch (cbid) {
  case CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture:
  case CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture_ptsz:
  case CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture_v2:
  case CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture_v2_ptsz:
  case CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCaptureToGraph:
  case CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCaptureToGraph_ptsz:
   begin = 1;
   stream = (uint64_t)(uintptr_t)(*(const CUstream *)data->functionParams);
   break;
  case CUPTI_DRIVER_TRACE_CBID_cuStreamEndCapture:
  case CUPTI_DRIVER_TRACE_CBID_cuStreamEndCapture_ptsz:
   end = 1;
   stream = (uint64_t)(uintptr_t)(*(const CUstream *)data->functionParams);
   break;
  }
 } else if (domain == CUPTI_CB_DOMAIN_RUNTIME_API) {
  switch (cbid) {
  case CUPTI_RUNTIME_TRACE_CBID_cudaStreamBeginCapture_v10000:
  case CUPTI_RUNTIME_TRACE_CBID_cudaStreamBeginCapture_ptsz_v10000:
  case CUPTI_RUNTIME_TRACE_CBID_cudaStreamBeginCaptureToGraph_v12030:
  case CUPTI_RUNTIME_TRACE_CBID_cudaStreamBeginCaptureToGraph_ptsz_v12030:
   begin = 1;
   stream = (uint64_t)(uintptr_t)(*(const CUstream *)data->functionParams);
   break;
  case CUPTI_RUNTIME_TRACE_CBID_cudaStreamEndCapture_v10000:
  case CUPTI_RUNTIME_TRACE_CBID_cudaStreamEndCapture_ptsz_v10000:
   end = 1;
   stream = (uint64_t)(uintptr_t)(*(const CUstream *)data->functionParams);
   break;
  }
 }
 if (begin && data->functionReturnValue != NULL && *(const int *)data->functionReturnValue == 0) mem_capture_stream_enter(stream, 0);
 else if (end) mem_capture_stream_exit(stream);
}
static int um_enable_result = -1;
static int um_results[4] = {-1, -1, -1, -1};
static const char *um_state = "off";
#if defined(__aarch64__) || defined(_M_ARM64)
static const char *um_architecture_policy = "unsupported_arm";
#else
static const char *um_architecture_policy = "permitted";
#endif
static const char *um_layout_check = "unprobed";
static const CUpti_ActivityUnifiedMemoryCounterKind um_kinds[4] = {
 CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_BYTES_TRANSFER_HTOD,
 CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_BYTES_TRANSFER_DTOH,
 CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_CPU_PAGE_FAULT_COUNT,
 CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_GPU_PAGE_FAULT
};
typedef CUptiResult (*memory_size_query)(CUpti_ActivityKind, uint32_t, size_t *);

static void configure_memory_activity(uint32_t runtime_version, memory_size_query query) {
 const char *setting = getenv("CUDAPROF_UNIFIED_MEMORY");
 um_requested = setting != NULL && strcmp(setting, "1") == 0;
 if (!um_requested) return;
 if (!(runtime_version == 28 || (runtime_version >= 130000 && runtime_version < 130500))) { um_state = "unsupported_version"; return; }
 um_layout_check = "qualified_version_and_buffer_bounds";
 if (query != NULL) {
  size_t size = 0;
  if (query(CUPTI_ACTIVITY_KIND_UNIFIED_MEMORY_COUNTER, 0, &size) != CUPTI_SUCCESS || size < sizeof(CUpti_ActivityUnifiedMemoryCounter3)) { um_state = "unsupported_layout"; return; }
  um_layout_check = "cuptiActivityGetStructSize";
 }
 typedef CUptiResult (*configure_fn)(CUpti_ActivityUnifiedMemoryCounterConfig *, uint32_t);
 configure_fn configure = NULL;
 *(void **)(&configure) = dlsym(RTLD_DEFAULT, "cuptiActivityConfigureUnifiedMemoryCounter");
 if (configure == NULL) { um_state = "configuration_symbol_unavailable"; return; }
 unsigned supported = 0;
 for (unsigned i = 0; i < 4; i++) {
  CUpti_ActivityUnifiedMemoryCounterConfig config = {0};
  config.scope = CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_SCOPE_PROCESS_ALL_DEVICES;
  config.kind = um_kinds[i]; config.enable = 1;
  CUptiResult result = configure(&config, 1); um_results[i] = (int)result;
  if (result == CUPTI_SUCCESS) supported++;
 }
 if (supported == 0) { um_state = "configuration_refused"; return; }
#if (defined(__aarch64__) || defined(_M_ARM64)) && !defined(CUDAPROF_TEST_ALLOW_UM)
 /* Record measured configuration results separately from the ARM policy. */
 for (unsigned i = 0; i < 4; i++) if (um_results[i] == 0) {
  CUpti_ActivityUnifiedMemoryCounterConfig config = {0};
  config.scope = CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_SCOPE_PROCESS_ALL_DEVICES;
  config.kind = um_kinds[i]; config.enable = 0; (void)configure(&config, 1);
 }
 um_state = "architecture_unsupported"; return;
#endif
 CUptiResult enabled = cuptiActivityEnable(CUPTI_ACTIVITY_KIND_UNIFIED_MEMORY_COUNTER);
 um_enable_result = (int)enabled;
 if (enabled != CUPTI_SUCCESS) { um_state = "activity_enable_refused"; return; }
 um_enabled = 1; um_state = supported == 4 ? "collected" : "collected_partial";
}


static void enable_memory_policy(CUpti_SubscriberHandle subscriber) {
 if (!memory_policy_requested) return;
 const CUpti_CallbackId ids[4] = {CUPTI_DRIVER_TRACE_CBID_cuMemRangeGetAttribute,CUPTI_DRIVER_TRACE_CBID_cuMemAdvise_v2,CUPTI_DRIVER_TRACE_CBID_cuMemPrefetchAsync_v2,CUPTI_DRIVER_TRACE_CBID_cuMemPrefetchAsync_v2_ptsz};
 for (unsigned i=0;i<4;i++) { CUptiResult result=cuptiEnableCallback(1,subscriber,CUPTI_CB_DOMAIN_DRIVER_API,ids[i]); memory_policy_results[i]=(int)result; if(result==CUPTI_SUCCESS)memory_policy_enabled|=1u<<i; }
}

static void memory_policy_callback(CUpti_CallbackDomain domain, CUpti_CallbackId cbid, const CUpti_CallbackData *data) {
 if (!memory_policy_enabled || domain != CUPTI_CB_DOMAIN_DRIVER_API || data->callbackSite != CUPTI_API_EXIT || data->functionParams==NULL) return;
 uint64_t pointer=0,bytes=0;int attribute=0,advice=0,location_type=0,location_id=0;
 const char *event=NULL;int32_t value=0;int have_value=0;
 int known=data->functionReturnValue!=NULL;
 int result=known ? (int)*(const CUresult *)data->functionReturnValue : -1;
 if(cbid==CUPTI_DRIVER_TRACE_CBID_cuMemRangeGetAttribute){
  const cuMemRangeGetAttribute_params *p=data->functionParams;event="attribute";pointer=p->devPtr;bytes=p->count;attribute=(int)p->attribute;
  if(known && result==0 && p->data!=NULL && p->dataSize==sizeof(int32_t) && (attribute==1||attribute==2||attribute==4||attribute==5||attribute==6||attribute==7||attribute==8)){memcpy(&value,p->data,sizeof(value));have_value=1;}
 }else if(cbid==CUPTI_DRIVER_TRACE_CBID_cuMemAdvise_v2){
  const cuMemAdvise_v2_params *p=data->functionParams;event="advice";pointer=p->devPtr;bytes=p->count;advice=(int)p->advice;location_type=(int)p->location.type;location_id=p->location.id;
 }else if(cbid==CUPTI_DRIVER_TRACE_CBID_cuMemPrefetchAsync_v2||cbid==CUPTI_DRIVER_TRACE_CBID_cuMemPrefetchAsync_v2_ptsz){
  const cuMemPrefetchAsync_v2_params *p=data->functionParams;event="prefetch_request";pointer=p->devPtr;bytes=p->count;location_type=(int)p->location.type;location_id=p->location.id;
 }else return;
 char output_value[48];if(have_value)snprintf(output_value,sizeof(output_value),"%" PRId32,value);else snprintf(output_value,sizeof(output_value),"null");
 uint64_t timestamp=now_ns();char payload[MAX_PAYLOAD];
 uint32_t thread=0;
#ifdef __linux__
 thread=(uint32_t)syscall(SYS_gettid);
#endif
 int length=snprintf(payload,sizeof(payload),"{\"kind\":\"memory_policy\",\"policy_event\":\"%s\",\"timestamp_domain\":\"%s\",\"process_id\":%u,\"thread_id\":%u,\"correlation\":%u,\"callback_id\":%u,\"context\":%u,\"start\":%" PRIu64 ",\"end\":%" PRIu64 ",\"policy_pointer\":%" PRIu64 ",\"policy_bytes\":%" PRIu64 ",\"policy_attribute\":%d,\"policy_advice\":%d,\"policy_location_type\":%d,\"policy_location_id\":%d,\"policy_value\":%s,\"policy_result\":%d,\"policy_result_known\":%s}",event,clock_state==AGENT_CLOCK_UNIFIED?"monotonic":"unknown",(unsigned)getpid(),thread,data->correlationId,(unsigned)cbid,data->contextUid,timestamp,timestamp,pointer,bytes,attribute,advice,location_type,location_id,output_value,result,known?"true":"false");
 if(length>0 && (size_t)length<sizeof(payload))(void)queue_pending(KIND_API,timestamp,payload,(size_t)length);
}

static void enable_memory_timeline(CUpti_SubscriberHandle subscriber) {
 if (!memory_timeline_requested) return;
 static const CUpti_CallbackId drv_ids[] = {
  CUPTI_DRIVER_TRACE_CBID_cuMemAlloc,
  CUPTI_DRIVER_TRACE_CBID_cuMemAlloc_v2,
  CUPTI_DRIVER_TRACE_CBID_cuMemFree,
  CUPTI_DRIVER_TRACE_CBID_cuMemFree_v2,
  CUPTI_DRIVER_TRACE_CBID_cuMemCreate,
  CUPTI_DRIVER_TRACE_CBID_cuMemRelease,
  CUPTI_DRIVER_TRACE_CBID_cuMemMap,
  CUPTI_DRIVER_TRACE_CBID_cuMemUnmap,
  CUPTI_DRIVER_TRACE_CBID_cuMemAddressReserve,
  CUPTI_DRIVER_TRACE_CBID_cuMemAddressFree,
  CUPTI_DRIVER_TRACE_CBID_cuMemAllocAsync,
  CUPTI_DRIVER_TRACE_CBID_cuMemAllocAsync_ptsz,
  CUPTI_DRIVER_TRACE_CBID_cuMemAllocFromPoolAsync,
  CUPTI_DRIVER_TRACE_CBID_cuMemAllocFromPoolAsync_ptsz,
  CUPTI_DRIVER_TRACE_CBID_cuMemFreeAsync,
  CUPTI_DRIVER_TRACE_CBID_cuMemFreeAsync_ptsz,
  CUPTI_DRIVER_TRACE_CBID_cuMemPoolCreate,
  CUPTI_DRIVER_TRACE_CBID_cuMemPoolDestroy,
  CUPTI_DRIVER_TRACE_CBID_cuMemPoolTrimTo,
 };
 static const CUpti_CallbackId rt_ids[] = {
  CUPTI_RUNTIME_TRACE_CBID_cudaMalloc_v3020,
  CUPTI_RUNTIME_TRACE_CBID_cudaFree_v3020,
  CUPTI_RUNTIME_TRACE_CBID_cudaMallocAsync_v11020,
  CUPTI_RUNTIME_TRACE_CBID_cudaMallocAsync_ptsz_v11020,
  CUPTI_RUNTIME_TRACE_CBID_cudaMallocFromPoolAsync_v11020,
  CUPTI_RUNTIME_TRACE_CBID_cudaMallocFromPoolAsync_ptsz_v11020,
  CUPTI_RUNTIME_TRACE_CBID_cudaFreeAsync_v11020,
  CUPTI_RUNTIME_TRACE_CBID_cudaFreeAsync_ptsz_v11020,
  CUPTI_RUNTIME_TRACE_CBID_cudaMemPoolCreate_v11020,
  CUPTI_RUNTIME_TRACE_CBID_cudaMemPoolDestroy_v11020,
  CUPTI_RUNTIME_TRACE_CBID_cudaMemPoolTrimTo_v11020,
 };
 unsigned drv_ok = 0, rt_ok = 0;
 for (size_t i = 0; i < sizeof(drv_ids) / sizeof(drv_ids[0]); i++) {
  if (cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_DRIVER_API, drv_ids[i]) == CUPTI_SUCCESS) drv_ok++;
 }
 for (size_t i = 0; i < sizeof(rt_ids) / sizeof(rt_ids[0]); i++) {
  if (cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_RUNTIME_API, rt_ids[i]) == CUPTI_SUCCESS) rt_ok++;
 }
 memory_timeline_driver_enabled = drv_ok;
 memory_timeline_runtime_enabled = rt_ok;
 if (drv_ok > 0 || rt_ok > 0) memory_timeline_enabled = 1;
}

static void memory_timeline_callback(CUpti_CallbackDomain domain, CUpti_CallbackId cbid, const CUpti_CallbackData *data) {
 if (!memory_timeline_enabled || data == NULL || data->callbackSite != CUPTI_API_EXIT || data->functionParams == NULL) return;
 const char *op = NULL, *api = NULL, *alloc_kind = NULL;
 uint64_t bytes = 0, address = 0, handle = 0, pool = 0, stream = 0;
 int known = data->functionReturnValue != NULL;
 int result = known ? (int)*(const CUresult *)data->functionReturnValue : -1;

 if (domain == CUPTI_CB_DOMAIN_DRIVER_API) {
  switch (cbid) {
  case CUPTI_DRIVER_TRACE_CBID_cuMemAlloc: {
   const cuMemAlloc_params *p = data->functionParams;
   op = "alloc"; api = "cuMemAlloc"; alloc_kind = "sync";
   bytes = (uint64_t)p->bytesize;
   if (p->dptr != NULL) address = (uint64_t)(*p->dptr);
   break;
  }
  case CUPTI_DRIVER_TRACE_CBID_cuMemAlloc_v2: {
   const cuMemAlloc_v2_params *p = data->functionParams;
   op = "alloc"; api = "cuMemAlloc_v2"; alloc_kind = "sync";
   bytes = (uint64_t)p->bytesize;
   if (p->dptr != NULL) address = (uint64_t)(*p->dptr);
   break;
  }
  case CUPTI_DRIVER_TRACE_CBID_cuMemFree: {
   const cuMemFree_params *p = data->functionParams;
   op = "free"; api = "cuMemFree"; alloc_kind = "sync";
   address = (uint64_t)p->dptr;
   break;
  }
  case CUPTI_DRIVER_TRACE_CBID_cuMemFree_v2: {
   const cuMemFree_v2_params *p = data->functionParams;
   op = "free"; api = "cuMemFree_v2"; alloc_kind = "sync";
   address = (uint64_t)p->dptr;
   break;
  }
  case CUPTI_DRIVER_TRACE_CBID_cuMemCreate: {
   const cuMemCreate_params *p = data->functionParams;
   op = "alloc"; api = "cuMemCreate"; alloc_kind = "vmm";
   bytes = (uint64_t)p->size;
   if (p->handle != NULL) handle = (uint64_t)(*p->handle);
   break;
  }
  case CUPTI_DRIVER_TRACE_CBID_cuMemRelease: {
   const cuMemRelease_params *p = data->functionParams;
   op = "free"; api = "cuMemRelease"; alloc_kind = "vmm";
   handle = (uint64_t)p->handle;
   break;
  }
  case CUPTI_DRIVER_TRACE_CBID_cuMemMap: {
   const cuMemMap_params *p = data->functionParams;
   op = "map"; api = "cuMemMap"; alloc_kind = "vmm";
   address = (uint64_t)p->ptr;
   bytes = (uint64_t)p->size;
   handle = (uint64_t)p->handle;
   break;
  }
  case CUPTI_DRIVER_TRACE_CBID_cuMemUnmap: {
   const cuMemUnmap_params *p = data->functionParams;
   op = "unmap"; api = "cuMemUnmap"; alloc_kind = "vmm";
   address = (uint64_t)p->ptr;
   bytes = (uint64_t)p->size;
   break;
  }
  case CUPTI_DRIVER_TRACE_CBID_cuMemAddressReserve: {
   const cuMemAddressReserve_params *p = data->functionParams;
   op = "reserve"; api = "cuMemAddressReserve"; alloc_kind = "vmm";
   bytes = (uint64_t)p->size;
   if (p->ptr != NULL) address = (uint64_t)(*p->ptr);
   break;
  }
  case CUPTI_DRIVER_TRACE_CBID_cuMemAddressFree: {
   const cuMemAddressFree_params *p = data->functionParams;
   op = "unreserve"; api = "cuMemAddressFree"; alloc_kind = "vmm";
   address = (uint64_t)p->ptr;
   bytes = (uint64_t)p->size;
   break;
  }
  case CUPTI_DRIVER_TRACE_CBID_cuMemAllocAsync:
  case CUPTI_DRIVER_TRACE_CBID_cuMemAllocAsync_ptsz: {
   const cuMemAllocAsync_params *p = data->functionParams;
   op = "alloc"; api = "cuMemAllocAsync"; alloc_kind = "async";
   bytes = (uint64_t)p->bytesize;
   if (p->dptr != NULL) address = (uint64_t)(*p->dptr);
   stream = (uint64_t)(uintptr_t)p->hStream;
   break;
  }
  case CUPTI_DRIVER_TRACE_CBID_cuMemAllocFromPoolAsync:
  case CUPTI_DRIVER_TRACE_CBID_cuMemAllocFromPoolAsync_ptsz: {
   const cuMemAllocFromPoolAsync_params *p = data->functionParams;
   op = "alloc"; api = "cuMemAllocFromPoolAsync"; alloc_kind = "pool";
   bytes = (uint64_t)p->bytesize;
   if (p->dptr != NULL) address = (uint64_t)(*p->dptr);
   pool = (uint64_t)(uintptr_t)p->pool;
   stream = (uint64_t)(uintptr_t)p->hStream;
   break;
  }
  case CUPTI_DRIVER_TRACE_CBID_cuMemFreeAsync:
  case CUPTI_DRIVER_TRACE_CBID_cuMemFreeAsync_ptsz: {
   const cuMemFreeAsync_params *p = data->functionParams;
   op = "free"; api = "cuMemFreeAsync"; alloc_kind = "async";
   address = (uint64_t)p->dptr;
   stream = (uint64_t)(uintptr_t)p->hStream;
   break;
  }
  case CUPTI_DRIVER_TRACE_CBID_cuMemPoolCreate: {
   const cuMemPoolCreate_params *p = data->functionParams;
   op = "pool_create"; api = "cuMemPoolCreate"; alloc_kind = "pool";
   if (p->pool != NULL) pool = (uint64_t)(uintptr_t)(*p->pool);
   break;
  }
  case CUPTI_DRIVER_TRACE_CBID_cuMemPoolDestroy: {
   const cuMemPoolDestroy_params *p = data->functionParams;
   op = "pool_destroy"; api = "cuMemPoolDestroy"; alloc_kind = "pool";
   pool = (uint64_t)(uintptr_t)p->pool;
   break;
  }
  case CUPTI_DRIVER_TRACE_CBID_cuMemPoolTrimTo: {
   const cuMemPoolTrimTo_params *p = data->functionParams;
   op = "pool_trim"; api = "cuMemPoolTrimTo"; alloc_kind = "pool";
   pool = (uint64_t)(uintptr_t)p->pool;
   bytes = (uint64_t)p->minBytesToKeep;
   break;
  }
  default:
   return;
  }
 } else if (domain == CUPTI_CB_DOMAIN_RUNTIME_API) {
  switch (cbid) {
  case CUPTI_RUNTIME_TRACE_CBID_cudaMalloc_v3020: {
   const cudaMalloc_v3020_params *p = data->functionParams;
   op = "alloc"; api = "cudaMalloc"; alloc_kind = "sync";
   bytes = (uint64_t)p->size;
   if (p->devPtr != NULL) address = (uint64_t)(uintptr_t)(*p->devPtr);
   break;
  }
  case CUPTI_RUNTIME_TRACE_CBID_cudaFree_v3020: {
   const cudaFree_v3020_params *p = data->functionParams;
   op = "free"; api = "cudaFree"; alloc_kind = "sync";
   address = (uint64_t)(uintptr_t)p->devPtr;
   break;
  }
  case CUPTI_RUNTIME_TRACE_CBID_cudaMallocAsync_v11020:
  case CUPTI_RUNTIME_TRACE_CBID_cudaMallocAsync_ptsz_v11020: {
   const cudaMallocAsync_v11020_params *p = data->functionParams;
   op = "alloc"; api = "cudaMallocAsync"; alloc_kind = "async";
   bytes = (uint64_t)p->size;
   if (p->devPtr != NULL) address = (uint64_t)(uintptr_t)(*p->devPtr);
   stream = (uint64_t)(uintptr_t)p->hStream;
   break;
  }
  case CUPTI_RUNTIME_TRACE_CBID_cudaMallocFromPoolAsync_v11020:
  case CUPTI_RUNTIME_TRACE_CBID_cudaMallocFromPoolAsync_ptsz_v11020: {
   const cudaMallocFromPoolAsync_v11020_params *p = data->functionParams;
   op = "alloc"; api = "cudaMallocFromPoolAsync"; alloc_kind = "pool";
   bytes = (uint64_t)p->size;
   if (p->devPtr != NULL) address = (uint64_t)(uintptr_t)(*p->devPtr);
   pool = (uint64_t)(uintptr_t)p->memPool;
   stream = (uint64_t)(uintptr_t)p->stream;
   break;
  }
  case CUPTI_RUNTIME_TRACE_CBID_cudaFreeAsync_v11020:
  case CUPTI_RUNTIME_TRACE_CBID_cudaFreeAsync_ptsz_v11020: {
   const cudaFreeAsync_v11020_params *p = data->functionParams;
   op = "free"; api = "cudaFreeAsync"; alloc_kind = "async";
   address = (uint64_t)(uintptr_t)p->devPtr;
   stream = (uint64_t)(uintptr_t)p->hStream;
   break;
  }
  case CUPTI_RUNTIME_TRACE_CBID_cudaMemPoolCreate_v11020: {
   const cudaMemPoolCreate_v11020_params *p = data->functionParams;
   op = "pool_create"; api = "cudaMemPoolCreate"; alloc_kind = "pool";
   if (p->memPool != NULL) pool = (uint64_t)(uintptr_t)(*p->memPool);
   break;
  }
  case CUPTI_RUNTIME_TRACE_CBID_cudaMemPoolDestroy_v11020: {
   const cudaMemPoolDestroy_v11020_params *p = data->functionParams;
   op = "pool_destroy"; api = "cudaMemPoolDestroy"; alloc_kind = "pool";
   pool = (uint64_t)(uintptr_t)p->memPool;
   break;
  }
  case CUPTI_RUNTIME_TRACE_CBID_cudaMemPoolTrimTo_v11020: {
   const cudaMemPoolTrimTo_v11020_params *p = data->functionParams;
   op = "pool_trim"; api = "cudaMemPoolTrimTo"; alloc_kind = "pool";
   pool = (uint64_t)(uintptr_t)p->memPool;
   bytes = (uint64_t)p->minBytesToKeep;
   break;
  }
  default:
   return;
  }
 } else {
  return;
 }

 uint64_t graph_id = 0;
 int graph_capture = mem_is_stream_capturing(stream, &graph_id);
 uint64_t timestamp = now_ns();
 uint32_t thread = 0;
#ifdef __linux__
 thread = (uint32_t)syscall(SYS_gettid);
#endif
 char payload[MAX_PAYLOAD];
 int length = snprintf(payload, sizeof(payload),
  "{\"kind\":\"memory_timeline\",\"op\":\"%s\",\"api\":\"%s\",\"alloc_kind\":\"%s\",\"timestamp_domain\":\"%s\",\"process_id\":%u,\"thread_id\":%u,\"correlation\":%u,\"callback_id\":%u,\"context\":%u,\"start\":%" PRIu64 ",\"end\":%" PRIu64 ",\"bytes\":%" PRIu64 ",\"address\":%" PRIu64 ",\"handle\":%" PRIu64 ",\"pool\":%" PRIu64 ",\"stream_handle\":%" PRIu64 ",\"graph_capture\":%s,\"graph_id\":%" PRIu64 ",\"result\":%d,\"result_known\":%s}",
  op, api, alloc_kind, clock_state == AGENT_CLOCK_UNIFIED ? "monotonic" : "unknown",
  (unsigned)getpid(), thread, data->correlationId, (unsigned)cbid, data->contextUid,
  timestamp, timestamp, bytes, address, handle, pool, stream,
  graph_capture ? "true" : "false", graph_id, result, known ? "true" : "false");
 if (length > 0 && (size_t)length < sizeof(payload)) (void)queue_pending(KIND_API, timestamp, payload, (size_t)length);
}

/* Extend the existing capability object, preserving the truncation gate. */
static int append_memory_capability(char *buffer, size_t capacity, int length) {
 if (length <= 0 || (size_t)length >= capacity || buffer[length-1] != '}') return length;
 int wrote = snprintf(buffer + length-1, capacity-(size_t)length+1,
  ",\"unified_memory\":{\"requested\":%s,\"state\":\"%s\",\"layout\":\"UnifiedMemoryCounter3\",\"layout_check\":\"%s\",\"architecture_policy\":\"%s\",\"counter_kinds\":[1,2,3,4],\"native_configuration_results\":[%d,%d,%d,%d],\"native_enable_result\":%d,\"residency_observed\":false},\"memory_policy\":{\"requested\":%s,\"enabled_mask\":%u,\"native_callback_results\":[%d,%d,%d,%d],\"residency_observed\":false},\"memory_timeline\":{\"requested\":%s,\"enabled\":%s,\"driver_callbacks\":%u,\"runtime_callbacks\":%u}}",
  um_requested ? "true" : "false", um_state, um_layout_check, um_architecture_policy, um_results[0], um_results[1], um_results[2], um_results[3],um_enable_result,memory_policy_requested?"true":"false",memory_policy_enabled,memory_policy_results[0],memory_policy_results[1],memory_policy_results[2],memory_policy_results[3],memory_timeline_requested?"true":"false",memory_timeline_enabled?"true":"false",memory_timeline_driver_enabled,memory_timeline_runtime_enabled);
 return wrote < 0 ? -1 : length-1+wrote;
}

static int append_unified_memory(const CUpti_ActivityUnifiedMemoryCounter3 *record) {
 unsigned kind = (unsigned)record->counterKind;
 int end_valid = kind == 1 || kind == 2 || kind == 4 || kind == 6 || kind == 8;
 int source_valid = kind == 1 || kind == 2 || kind == 4 || kind == 5 || kind == 6 || kind == 7 || kind == 8;
 int destination_valid = kind == 1 || kind == 2 || kind == 7 || kind == 8;
 uint64_t end = end_valid ? record->end : record->start;
 int valid = record->start != CUPTI_TIMESTAMP_UNKNOWN && (!end_valid || (record->end != CUPTI_TIMESTAMP_UNKNOWN && record->end >= record->start));
 char payload[MAX_PAYLOAD];
 int length = snprintf(payload, sizeof(payload),
  "{\"kind\":\"activity\",\"subtype\":\"unified_memory\",\"valid\":%s,\"start\":%" PRIu64 ",\"end\":%" PRIu64 ",\"um_raw_end\":%" PRIu64 ",\"um_end_valid\":%s,\"um_counter_kind\":%u,\"um_value\":%" PRIu64 ",\"um_address\":%" PRIu64 ",\"um_src_id\":%u,\"um_dst_id\":%u,\"um_src_valid\":%s,\"um_dst_valid\":%s,\"um_raw_stream\":%u,\"um_flags\":%u,\"process_id\":%u}",
  valid ? "true" : "false",record->start,end,record->end,end_valid ? "true" : "false",kind,record->value,record->address,record->srcId,record->dstId,source_valid ? "true" : "false",destination_valid ? "true" : "false",record->streamId,record->flags,record->processId);
 if (length < 0 || (size_t)length >= sizeof(payload)) return payload_overflow("unified memory");
 return queue_pending(KIND_ACTIVITY, record->start, payload, (size_t)length);
}
#endif
