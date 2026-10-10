package cudashadow

import (
	"context"
	"fmt"
	"strconv"
	"sync"

	"github.com/tmc/lib/nvidia/x/cudaerrors"
)

// --- FIFO Eviction Policy ---

type fifoPolicy struct {
	info PolicyInfo
	mu   sync.Mutex
	// Track chunk activation order: earliest activated is first in list
	chunks []uint64
}

// NewFIFOPolicy constructs a FIFO UVM eviction policy modeled after gpu_ext eviction_fifo.bpf.c.
func NewFIFOPolicy(info PolicyInfo) (Policy, error) {
	if info.Domain != DomainEviction {
		return nil, fmt.Errorf("cudashadow: fifo policy requires domain %s, got %s: %w",
			DomainEviction, info.Domain, cudaerrors.ErrUnsupported)
	}
	return &fifoPolicy{
		info:   info,
		chunks: make([]uint64, 0),
	}, nil
}

func (p *fifoPolicy) Info() PolicyInfo { return p.info }

func (p *fifoPolicy) Evaluate(_ context.Context, in Input) (Decision, error) {
	if in.Eviction == nil {
		return Decision{}, fmt.Errorf("cudashadow fifo: missing eviction payload")
	}

	p.mu.Lock()
	defer p.mu.Unlock()

	switch in.Provenance.Hook {
	case HookBlockActivate:
		// When activated, record chunk at tail
		p.chunks = append(p.chunks, in.Eviction.ChunkAddr)
		return Decision{
			Type:   DecisionBypass,
			Reason: "fifo activate: chunk tracked in fifo list, default lru positioning",
		}, nil

	case HookBlockAccess:
		// FIFO does not promote accessed chunks to tail
		return Decision{
			Type:   DecisionBypass,
			Reason: "fifo access: retain insertion order without promoting accessed chunk",
		}, nil

	case HookEvictPrepare:
		if len(p.chunks) == 0 {
			return Decision{
				Type:   DecisionSkip,
				Reason: "fifo evict prepare: empty chunk candidate pool",
			}, nil
		}
		// Candidate is oldest chunk (head of slice)
		target := p.chunks[0]
		p.chunks = p.chunks[1:]
		return Decision{
			Type:       DecisionEvict,
			Parameters: map[string]int64{"target_chunk": int64(target)},
			Reason:     fmt.Sprintf("fifo evict prepare: proposed oldest chunk 0x%x for eviction", target),
		}, nil

	default:
		return Decision{}, fmt.Errorf("cudashadow fifo: unsupported hook %q: %w", in.Provenance.Hook, cudaerrors.ErrUnsupported)
	}
}

// --- LFU Eviction Policy ---

type lfuPolicy struct {
	info        PolicyInfo
	threshold   uint64
	priorityPID int
	mu          sync.Mutex
	accesses    map[uint64]uint64
}

// NewLFUPolicy constructs a Least-Frequently-Used eviction policy with PID priority quota.
func NewLFUPolicy(info PolicyInfo) (Policy, error) {
	if info.Domain != DomainEviction {
		return nil, fmt.Errorf("cudashadow: lfu policy requires domain %s, got %s: %w",
			DomainEviction, info.Domain, cudaerrors.ErrUnsupported)
	}
	threshold := uint64(5)
	if valStr, ok := info.Parameters["threshold"]; ok {
		if v, err := strconv.ParseUint(valStr, 10, 64); err == nil && v > 0 {
			threshold = v
		}
	}
	priorityPID := 0
	if pidStr, ok := info.Parameters["priority_pid"]; ok {
		if pid, err := strconv.Atoi(pidStr); err == nil {
			priorityPID = pid
		}
	}
	return &lfuPolicy{
		info:        info,
		threshold:   threshold,
		priorityPID: priorityPID,
		accesses:    make(map[uint64]uint64),
	}, nil
}

func (p *lfuPolicy) Info() PolicyInfo { return p.info }

func (p *lfuPolicy) Evaluate(_ context.Context, in Input) (Decision, error) {
	if in.Eviction == nil {
		return Decision{}, fmt.Errorf("cudashadow lfu: missing eviction payload")
	}

	p.mu.Lock()
	defer p.mu.Unlock()

	chunk := in.Eviction.ChunkAddr

	switch in.Provenance.Hook {
	case HookBlockActivate:
		p.accesses[chunk] = 1
		return Decision{
			Type:   DecisionBypass,
			Reason: "lfu activate: initialized access count to 1",
		}, nil

	case HookBlockAccess:
		p.accesses[chunk]++
		cnt := p.accesses[chunk]
		if in.Eviction.PID == p.priorityPID || cnt >= p.threshold {
			return Decision{
				Type:       DecisionProtect,
				Parameters: map[string]int64{"access_count": int64(cnt)},
				Reason:     fmt.Sprintf("lfu access: chunk 0x%x protected (count=%d >= threshold=%d or priority pid)", chunk, cnt, p.threshold),
			}, nil
		}
		return Decision{
			Type:       DecisionBypass,
			Parameters: map[string]int64{"access_count": int64(cnt)},
			Reason:     fmt.Sprintf("lfu access: chunk 0x%x below frequency threshold (%d < %d)", chunk, cnt, p.threshold),
		}, nil

	case HookEvictPrepare:
		if len(p.accesses) == 0 {
			return Decision{
				Type:   DecisionSkip,
				Reason: "lfu evict prepare: empty candidate pool",
			}, nil
		}
		var minChunk uint64
		var minCount uint64 = ^uint64(0)
		for c, cnt := range p.accesses {
			if cnt < minCount {
				minCount = cnt
				minChunk = c
			}
		}
		delete(p.accesses, minChunk)
		return Decision{
			Type:       DecisionEvict,
			Parameters: map[string]int64{"target_chunk": int64(minChunk), "frequency": int64(minCount)},
			Reason:     fmt.Sprintf("lfu evict prepare: chunk 0x%x has lowest frequency %d", minChunk, minCount),
		}, nil

	default:
		return Decision{}, fmt.Errorf("cudashadow lfu: unsupported hook %q: %w", in.Provenance.Hook, cudaerrors.ErrUnsupported)
	}
}

// --- MRU Eviction Policy ---

type mruPolicy struct {
	info PolicyInfo
	mu   sync.Mutex
	// Track chunk access order: latest accessed is last in slice
	stack []uint64
}

// NewMRUPolicy constructs a Most-Recently-Used eviction policy.
func NewMRUPolicy(info PolicyInfo) (Policy, error) {
	if info.Domain != DomainEviction {
		return nil, fmt.Errorf("cudashadow: mru policy requires domain %s, got %s: %w",
			DomainEviction, info.Domain, cudaerrors.ErrUnsupported)
	}
	return &mruPolicy{
		info:  info,
		stack: make([]uint64, 0),
	}, nil
}

func (p *mruPolicy) Info() PolicyInfo { return p.info }

func (p *mruPolicy) Evaluate(_ context.Context, in Input) (Decision, error) {
	if in.Eviction == nil {
		return Decision{}, fmt.Errorf("cudashadow mru: missing eviction payload")
	}

	p.mu.Lock()
	defer p.mu.Unlock()

	chunk := in.Eviction.ChunkAddr

	switch in.Provenance.Hook {
	case HookBlockActivate, HookBlockAccess:
		// Remove existing occurrence if present
		newStack := make([]uint64, 0, len(p.stack)+1)
		for _, c := range p.stack {
			if c != chunk {
				newStack = append(newStack, c)
			}
		}
		newStack = append(newStack, chunk)
		p.stack = newStack
		return Decision{
			Type:   DecisionBypass,
			Reason: fmt.Sprintf("mru update: placed chunk 0x%x at top of mru stack", chunk),
		}, nil

	case HookEvictPrepare:
		if len(p.stack) == 0 {
			return Decision{
				Type:   DecisionSkip,
				Reason: "mru evict prepare: empty candidate pool",
			}, nil
		}
		// Most recently used is at top of stack
		target := p.stack[len(p.stack)-1]
		p.stack = p.stack[:len(p.stack)-1]
		return Decision{
			Type:       DecisionEvict,
			Parameters: map[string]int64{"target_chunk": int64(target)},
			Reason:     fmt.Sprintf("mru evict prepare: proposed most-recently-used chunk 0x%x for eviction", target),
		}, nil

	default:
		return Decision{}, fmt.Errorf("cudashadow mru: unsupported hook %q: %w", in.Provenance.Hook, cudaerrors.ErrUnsupported)
	}
}

// --- Adaptive Prefetch Policy ---

type adaptivePrefetchPolicy struct {
	info       PolicyInfo
	mu         sync.Mutex
	lastFault  map[int]uint64
	lastStride map[int]int64
}

// NewAdaptivePrefetchPolicy constructs a sequential/stride prefetch policy modeled after gpu_ext prefetch.
func NewAdaptivePrefetchPolicy(info PolicyInfo) (Policy, error) {
	if info.Domain != DomainPrefetch {
		return nil, fmt.Errorf("cudashadow: adaptive prefetch requires domain %s, got %s: %w",
			DomainPrefetch, info.Domain, cudaerrors.ErrUnsupported)
	}
	return &adaptivePrefetchPolicy{
		info:       info,
		lastFault:  make(map[int]uint64),
		lastStride: make(map[int]int64),
	}, nil
}

func (p *adaptivePrefetchPolicy) Info() PolicyInfo { return p.info }

func (p *adaptivePrefetchPolicy) Evaluate(_ context.Context, in Input) (Decision, error) {
	if in.Prefetch == nil {
		return Decision{}, fmt.Errorf("cudashadow prefetch: missing prefetch payload")
	}

	p.mu.Lock()
	defer p.mu.Unlock()

	pid := in.Prefetch.PID
	addr := in.Prefetch.FaultAddr
	prevFault, hasPrev := p.lastFault[pid]
	p.lastFault[pid] = addr

	if !hasPrev {
		return Decision{
			Type:   DecisionThrottle,
			Reason: "prefetch cold start: first observed fault for pid",
		}, nil
	}

	stride := int64(addr) - int64(prevFault)
	prevStride := p.lastStride[pid]
	p.lastStride[pid] = stride

	// Constant sequential forward stride detection
	if stride > 0 && stride == prevStride {
		const pageSize = 4096
		pagesToPrefetch := uint16(8)
		outer := in.Prefetch.OuterPage + pagesToPrefetch
		if outer > 512 {
			outer = 512
		}
		return Decision{
			Type: DecisionPrefetch,
			Parameters: map[string]int64{
				"first_page":   int64(in.Prefetch.OuterPage),
				"outer_page":   int64(outer),
				"stride_bytes": stride,
			},
			Reason: fmt.Sprintf("adaptive prefetch: detected steady stride %d bytes, prefetching pages [%d, %d)",
				stride, in.Prefetch.OuterPage, outer),
		}, nil
	}

	return Decision{
		Type:   DecisionThrottle,
		Reason: fmt.Sprintf("irregular access stride (%d vs prev %d): prefetch suppressed", stride, prevStride),
	}, nil
}

// --- Priority Timeslice Scheduling Policy ---

type priorityTimeslicePolicy struct {
	info PolicyInfo
}

// NewPriorityTimeslicePolicy constructs a timeslice scheduling policy based on process priority.
func NewPriorityTimeslicePolicy(info PolicyInfo) (Policy, error) {
	if info.Domain != DomainScheduling {
		return nil, fmt.Errorf("cudashadow: scheduling policy requires domain %s, got %s: %w",
			DomainScheduling, info.Domain, cudaerrors.ErrUnsupported)
	}
	return &priorityTimeslicePolicy{info: info}, nil
}

func (p *priorityTimeslicePolicy) Info() PolicyInfo { return p.info }

func (p *priorityTimeslicePolicy) Evaluate(_ context.Context, in Input) (Decision, error) {
	if in.Scheduling == nil {
		return Decision{}, fmt.Errorf("cudashadow scheduling: missing scheduling payload")
	}

	baseTimesliceUS := uint64(1000)
	priority := in.Scheduling.Priority
	if priority < 1 {
		priority = 1
	}
	if priority > 10 {
		priority = 10
	}

	// Quantum scales with priority and queue length
	quantumUS := baseTimesliceUS * uint64(priority)
	if in.Scheduling.QueueLength > 4 {
		// Under high queue contention, reduce quantum by half to improve latency
		quantumUS /= 2
	}

	return Decision{
		Type: DecisionTimeslice,
		Parameters: map[string]int64{
			"channel_id":   int64(in.Scheduling.ChannelID),
			"timeslice_us": int64(quantumUS),
		},
		Reason: fmt.Sprintf("timeslice calculated: priority %d, queue length %d -> %d us",
			priority, in.Scheduling.QueueLength, quantumUS),
	}, nil
}

// --- PTX Shadow Policy ---

type ptxShadowPolicy struct {
	info PolicyInfo
}

// NewPTXShadowPolicy constructs an observation-only policy for inspecting PTX kernels.
// It verifies that zero PTX mutations, code injections, or rewrites are emitted.
func NewPTXShadowPolicy(info PolicyInfo) (Policy, error) {
	if info.Domain != DomainPTXInstrument {
		return nil, fmt.Errorf("cudashadow: ptx policy requires domain %s, got %s: %w",
			DomainPTXInstrument, info.Domain, cudaerrors.ErrUnsupported)
	}
	return &ptxShadowPolicy{info: info}, nil
}

func (p *ptxShadowPolicy) Info() PolicyInfo { return p.info }

func (p *ptxShadowPolicy) Evaluate(_ context.Context, in Input) (Decision, error) {
	if in.PTX == nil {
		return Decision{}, fmt.Errorf("cudashadow ptx: missing ptx payload")
	}

	// Shadow observation only: plan entry and exit telemetry without mutating PTX
	return Decision{
		Type: DecisionSkip,
		Parameters: map[string]int64{
			"observed_size": int64(in.PTX.CodeSize),
			"offset":        int64(in.PTX.FunctionOffset),
		},
		Reason: fmt.Sprintf("ptx shadow observation: kernel %q (arch %s) recorded; mutation skipped in shadow mode",
			in.PTX.KernelName, in.PTX.TargetArch),
	}, nil
}

// RegisteredCorpusPolicies returns a deterministic catalog of standard policy configurations.
func RegisteredCorpusPolicies() []PolicyInfo {
	return []PolicyInfo{
		{
			Name:    "gpu_ext-eviction-fifo",
			Version: "1.0.0",
			Domain:  DomainEviction,
			Seed:    42,
		},
		{
			Name:    "gpu_ext-eviction-lfu",
			Version: "1.0.0",
			Domain:  DomainEviction,
			Parameters: map[string]string{
				"threshold":    "3",
				"priority_pid": "1001",
			},
			Seed: 43,
		},
		{
			Name:    "gpu_ext-eviction-mru",
			Version: "1.0.0",
			Domain:  DomainEviction,
			Seed:    44,
		},
		{
			Name:    "gpu_ext-prefetch-adaptive",
			Version: "1.0.0",
			Domain:  DomainPrefetch,
			Seed:    45,
		},
		{
			Name:    "gpu_ext-sched-priority",
			Version: "1.0.0",
			Domain:  DomainScheduling,
			Seed:    46,
		},
		{
			Name:    "bpftime-ptx-shadow",
			Version: "1.0.0",
			Domain:  DomainPTXInstrument,
			Seed:    47,
		},
	}
}
