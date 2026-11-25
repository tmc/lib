package timeline

// HostThreadSample is one host thread's /proc state recorded by the native
// host-state sampler (CUDAPROF_HOST_SAMPLE).
type HostThreadSample struct {
	TID           uint64  `json:"tid"`
	State         string  `json:"state"`
	UTimeTicks    uint64  `json:"utime_ticks"`
	STimeTicks    uint64  `json:"stime_ticks"`
	MinFlt        uint64  `json:"minflt,omitempty"`
	MajFlt        uint64  `json:"majflt,omitempty"`
	CPU           *int    `json:"cpu,omitempty"`
	NUMANode      *int    `json:"numa_node,omitempty"`
	Wchan         string  `json:"wchan,omitempty"`
	VolCtxt       *uint64 `json:"vol_ctxt,omitempty"`
	NonVolCtxt    *uint64 `json:"nonvol_ctxt,omitempty"`
	RunqWaitNanos *uint64 `json:"runq_wait_ns,omitempty"`
}

// HostSample is one wire.KindHost ("host_sample") record decoded from a
// capture journal. Large thread sets are split across multiple parts sharing
// the same (Journal, Sample) key.
type HostSample struct {
	Sequence     uint64             `json:"sequence,omitempty"`
	Journal      string             `json:"journal,omitempty"`
	Sample       uint64             `json:"sample"`
	Part         uint32             `json:"part,omitempty"`
	Wall         int64              `json:"wall"`
	Last         bool               `json:"last,omitempty"`
	ThreadsTotal int                `json:"threads_total,omitempty"`
	Threads      []HostThreadSample `json:"threads"`
}
