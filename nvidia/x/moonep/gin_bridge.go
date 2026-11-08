//go:build !windows

package moonep

import (
	"fmt"
	"sort"

	"github.com/tmc/lib/nvidia/nccl"
	"github.com/tmc/lib/nvidia/x/nccldev"
)

// A GINWindowPlan maps a MoonEP [Layout] or [SymmBufferManager] allocation set
// onto [nccldev.WindowTable] window sizes, [nccldev.Requirements], and per-window
// [nccldev.GinDescriptor] templates for hybrid LSA + GIN MoE dispatch/combine
// (compiled/linked; loopback-emulated; never executed over a network).
type GINWindowPlan struct {
	WindowSizes  []uint
	WindowNames  []string
	Requirements nccldev.Requirements
	Descriptors  []nccldev.GinDescriptor
}

// PlanGINWindows converts l's hidden_buf and meta_buf chunk sizes into
// symmetric window sizes, [nccldev.Requirements], and 32-byte
// [nccldev.GinDescriptor] templates for hybrid LSA + GIN execution.
func (l *Layout) PlanGINWindows(contexts int, multimem bool) (*GINWindowPlan, error) {
	if l == nil {
		return nil, fmt.Errorf("moonep: nil Layout")
	}
	if contexts < 1 {
		return nil, fmt.Errorf("moonep: contexts %d must be >= 1", contexts)
	}
	hiddenBytes := l.HiddenChunkBytes()
	metaBytes := l.MetaChunkBytes()
	if hiddenBytes == 0 || metaBytes == 0 {
		return nil, fmt.Errorf("moonep: layout chunk sizes must be positive (hidden=%d meta=%d)", hiddenBytes, metaBytes)
	}

	reqs := nccldev.Requirements{
		LsaBarriers:      2,
		Multimem:         multimem,
		GinForceEnable:   true,
		GinContexts:      contexts,
		GinSignals:       4,
		GinCounters:      2,
		GinBarriers:      1,
		WorldGinBarriers: 1,
	}
	descs := []nccldev.GinDescriptor{
		{
			WindowIndex:  0,
			Context:      0,
			Signal0:      0,
			SignalCount:  2,
			Counter0:     0,
			CounterCount: 1,
		},
		{
			WindowIndex:  1,
			Context:      1 % contexts,
			Signal0:      2,
			SignalCount:  2,
			Counter0:     1,
			CounterCount: 1,
		},
	}
	return &GINWindowPlan{
		WindowSizes:  []uint{uint(hiddenBytes), uint(metaBytes)},
		WindowNames:  []string{"hidden_buf", "meta_buf"},
		Requirements: reqs,
		Descriptors:  descs,
	}, nil
}

// PlanGINWindows consolidates the high-water communication groups registered
// in m into [nccldev.WindowTable] window sizes, [nccldev.Requirements], and
// per-group [nccldev.GinDescriptor] templates striped across contexts.
func (m *SymmBufferManager) PlanGINWindows(contexts int, multimem bool) (*GINWindowPlan, error) {
	if m == nil {
		return nil, fmt.Errorf("moonep: nil SymmBufferManager")
	}
	if contexts < 1 {
		return nil, fmt.Errorf("moonep: contexts %d must be >= 1", contexts)
	}

	m.mu.Lock()
	defer m.mu.Unlock()
	if len(m.groups) == 0 {
		return nil, fmt.Errorf("moonep: SymmBufferManager has no planned groups")
	}

	planned := make([]SymmBufferKey, 0, len(m.groups))
	for _, g := range m.groups {
		planned = append(planned, g)
	}
	sort.Slice(planned, func(i, j int) bool {
		if planned[i].MaxBytes != planned[j].MaxBytes {
			return planned[i].MaxBytes > planned[j].MaxBytes
		}
		return planned[i].GroupName < planned[j].GroupName
	})

	sizes := make([]uint, len(planned))
	names := make([]string, len(planned))
	descs := make([]nccldev.GinDescriptor, len(planned))
	for i, g := range planned {
		if g.MaxBytes <= 0 {
			return nil, fmt.Errorf("moonep: group %q has non-positive MaxBytes %d", g.GroupName, g.MaxBytes)
		}
		sizes[i] = uint(g.MaxBytes)
		names[i] = g.GroupName
		descs[i] = nccldev.GinDescriptor{
			WindowIndex:  i,
			Context:      i % contexts,
			Signal0:      nccl.GinSignal(i * 2),
			SignalCount:  2,
			Counter0:     nccl.GinCounter(i),
			CounterCount: 1,
		}
	}

	reqs := nccldev.Requirements{
		LsaBarriers:      2,
		Multimem:         multimem,
		GinForceEnable:   true,
		GinContexts:      contexts,
		GinSignals:       len(planned) * 2,
		GinCounters:      len(planned),
		GinBarriers:      1,
		WorldGinBarriers: 1,
	}
	return &GINWindowPlan{
		WindowSizes:  sizes,
		WindowNames:  names,
		Requirements: reqs,
		Descriptors:  descs,
	}, nil
}
