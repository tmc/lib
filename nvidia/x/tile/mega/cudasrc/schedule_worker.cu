
// schedule_worker walks this CTA's list in the schedule image, the words
// Schedule.Bytes encodes, one descriptor at a time and in order. Thread zero
// copies the descriptor to shared memory and spins on each of its waits; the
// CTA then performs the tile, or drains the claimer queue, and thread zero
// increments the descriptor's signal counter.
//
// completed holds task_count words and queue_head one word per queue; both
// are zeroed before every launch, and entry refuses a nonzero one.
// start_order holds 3 + descriptors words: the ticket counter, the entry
// arrivals and release words, then the ticket each descriptor started with.
extern "C" __global__ void schedule_worker(const unsigned *input, unsigned *scratch,
    unsigned *completed, unsigned *queue_head, unsigned long long *start_order,
    volatile unsigned *abort_code, const int *schedule, unsigned n, unsigned long long epoch) {
  if (gridDim.x != grid_ctas || gridDim.y != 1 || gridDim.z != 1 || blockDim.x != grid_threads || blockDim.y != 1 || blockDim.z != 1) {
    if (threadIdx.x == 0) atomicCAS((unsigned *)abort_code, 0u, %[1]du);
    return;
  }
  if (!n || !epoch || n > %[3]du) {
    if (threadIdx.x == 0) atomicCAS((unsigned *)abort_code, 0u, %[2]du);
    return;
  }
%[4]s  if (schedule[0] != schedule_magic || schedule[1] != (int)grid_ctas || schedule[2] < 0 || schedule[3] < 0) {
    if (threadIdx.x == 0) atomicCAS((unsigned *)abort_code, 0u, %[1]du);
    return;
  }
  const int queues = schedule[2];
  const int *starts = schedule + schedule_header;
  const int *queue_words = starts + grid_ctas + 1;
  const int *descs = queue_words + 2*queues;
%[5]s
  __shared__ int d[desc_words];
  __shared__ unsigned stop_word, claimed;
  const int first = starts[blockIdx.x], last = starts[blockIdx.x + 1];
  for (int g = first; g < last; ++g) {
    if (threadIdx.x == 0) {
      for (int w = 0; w < desc_words; ++w) d[w] = descs[(size_t)g*desc_words + w];
      unsigned stop = *abort_code;
      const int op = d[desc_op], task = d[desc_task], waits = d[desc_waits];
      const int signal = d[desc_signal], queue = d[desc_queue];
      if (task < 0 || task >= (int)task_count || waits < 0 || waits > max_waits ||
          signal < -1 || signal >= (int)task_count ||
          (op == op_tile && (d[desc_tiles] < 1 || d[desc_tile] < 0 || d[desc_tile] >= d[desc_tiles])) ||
          (op == op_claim && (queue < 0 || queue >= queues || queue_words[2*queue + 1] < 0 ||
                              (signal >= 0 && queue_words[2*queue + 1] == 0))) ||
          (op != op_tile && op != op_claim)) {
        atomicCAS((unsigned *)abort_code, 0u, %[1]du);
        stop = 1u;
      }
      for (int k = 0; !stop && k < waits; ++k) {
        const int slot = d[desc_wait + 2*k];
        const unsigned target = (unsigned)d[desc_wait + 2*k + 1];
        if (slot < 0 || slot >= (int)task_count) {
          atomicCAS((unsigned *)abort_code, 0u, %[1]du);
          stop = 1u;
          break;
        }
        for (unsigned long long spins = 0ull;;) {
          const unsigned published = load_completed(completed, slot);
          if (published > target) { atomicCAS((unsigned *)abort_code, 0u, %[6]du); stop = 1u; break; }
          if (published == target) break;
          if (*abort_code) { stop = 1u; break; }
          if (++spins > spin_limit) { atomicCAS((unsigned *)abort_code, 0u, %[7]du); stop = 1u; break; }
        }
      }
      if (!stop) start_order[3 + g] = atomicAdd(start_order, 1ull) + 1ull;
      stop_word = stop;
    }
    __syncthreads();
    if (stop_word) return;
    if (d[desc_op] == op_tile) {
      run_tile(input, scratch, n, d[desc_task], (unsigned)d[desc_tile], (unsigned)d[desc_tiles]);
    } else {
      const unsigned tiles = (unsigned)queue_words[2*d[desc_queue] + 1];
      for (;;) {
        if (threadIdx.x == 0) claimed = atomicAdd(queue_head + d[desc_queue], 1u);
        __syncthreads();
        const unsigned t = claimed;
        __syncthreads();
        if (t >= tiles) break;
        run_tile(input, scratch, n, d[desc_task], t, tiles);
      }
    }
    __syncthreads();
    if (threadIdx.x == 0 && d[desc_signal] >= 0) { __threadfence(); atomicAdd(completed + d[desc_signal], 1u); }
    __syncthreads();
  }
}
