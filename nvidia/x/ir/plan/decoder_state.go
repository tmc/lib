package plan

import (
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/ir/graph"
)

// DecoderState contains zero-initialized mutable state for logical visits.
// Visits are indexed by DecoderVisit.StateSlot. Host allocation requires
// dense slot IDs from zero through the number of visits minus one.
type DecoderState struct {
	Visits []DecoderVisitState
}

// DecoderVisitState contains the state of one logical visit. Attention uses
// K and V; GatedDeltaNet uses ConvHistory and Recurrent.
type DecoderVisitState struct {
	Visit       DecoderVisit
	K, V        StateBuffer
	ConvHistory StateBuffer
	Recurrent   StateBuffer
}

// StateBuffer holds packed row-major elements in little-endian byte order.
// An unused buffer has no shape or data.
type StateBuffer struct {
	Shape []int
	DType string
	Data  []byte
}

// DecoderStateABI records the typed geometry and storage of a physical
// layer's mutable state, independent of visit and sequence capacities.
type DecoderStateABI struct {
	Kind       graph.LayerKind        `json:"kind"`
	KVHeads    int                    `json:"kv_heads,omitempty"`
	HeadDim    int                    `json:"head_dim,omitempty"`
	KVDType    string                 `json:"kv_dtype,omitempty"`
	GatedDelta graph.GatedDeltaLayout `json:"gated_delta"`
	ConvDType  string                 `json:"conv_dtype,omitempty"`
	StateDType string                 `json:"state_dtype,omitempty"`
}

func stateABI(m *graph.Model, l graph.Layer) (DecoderStateABI, error) {
	switch l.DecoderKind() {
	case graph.LayerAttention:
		return DecoderStateABI{Kind: graph.LayerAttention, KVHeads: l.KVHeads, HeadDim: l.HeadDim, KVDType: m.KVCache}, nil
	case graph.LayerGatedDeltaNet:
		g := l.GatedDeltaNet
		layout, err := g.Layout()
		if err != nil {
			return DecoderStateABI{}, err
		}
		return DecoderStateABI{Kind: graph.LayerGatedDeltaNet, GatedDelta: layout, ConvDType: g.ConvHistoryDType, StateDType: g.StateDType}, nil
	default:
		return DecoderStateABI{}, fmt.Errorf("unsupported layer kind %q", l.DecoderKind())
	}
}

// AllocateDecoderState reserves host reference state for batch sequences.
// Each attention cache uses [batch, tokenCapacity, KVHeads, HeadDim] in
// model KVCache format, without paging, window compaction or GPU padding.
// Recurrent buffers use the typed layer's per-sequence layout with batch prepended.
// The history axis is chronological, oldest first. Each visited layer's
// state ABI must agree with the model facts. maxBytes bounds the sum of buffer
// bytes and should be set to the caller's available memory budget.
func AllocateDecoderState(m *graph.Model, p *DecoderPlan, batch, tokenCapacity, maxBytes int) (*DecoderState, error) {
	if m == nil {
		return nil, fmt.Errorf("allocate decoder state: missing model facts")
	}
	if err := m.Validate(); err != nil {
		return nil, fmt.Errorf("allocate decoder state: %w", err)
	}
	if batch <= 0 || tokenCapacity <= 0 || maxBytes <= 0 {
		return nil, fmt.Errorf("allocate decoder state: batch, token capacity and byte limit must be positive")
	}
	if p == nil || len(p.Layers) != len(m.Layers) {
		return nil, fmt.Errorf("allocate decoder state: plan does not match model layers")
	}
	if err := checkDecoderVisits(p); err != nil {
		return nil, fmt.Errorf("allocate decoder state: %w", err)
	}
	if len(m.Visits) != 0 && len(p.Visits) != len(m.Visits) {
		return nil, fmt.Errorf("allocate decoder state: plan does not match model visits")
	}
	state := &DecoderState{Visits: make([]DecoderVisitState, len(p.Visits))}
	sizes := make([][2]int, len(p.Visits))
	total := 0
	for i, visit := range p.Visits {
		if len(m.Visits) != 0 {
			fact := m.Visits[i]
			if visit.Layer != fact.Layer || visit.StateSlot != fact.KVSlot {
				return nil, fmt.Errorf("allocate decoder state: visit %d differs from model facts", i)
			}
		} else if visit.StateSlot != i {
			return nil, fmt.Errorf("allocate decoder state: invalid visit %+v", visit)
		}
		if visit.StateSlot >= len(state.Visits) {
			return nil, fmt.Errorf("allocate decoder state: sparse state slot %d is unsupported", visit.StateSlot)
		}
		v := &state.Visits[visit.StateSlot]
		v.Visit = visit
		abi, err := stateABI(m, m.Layers[visit.Layer])
		if err != nil {
			return nil, fmt.Errorf("allocate decoder state: visit %d: %w", i, err)
		}
		if p.Layers[visit.Layer].ABI.State != abi {
			return nil, fmt.Errorf("allocate decoder state: visit %d layer %d state ABI differs from model facts", i, visit.Layer)
		}
		switch abi.Kind {
		case graph.LayerAttention:
			v.K = StateBuffer{Shape: []int{batch, tokenCapacity, abi.KVHeads, abi.HeadDim}, DType: abi.KVDType}
			v.V = StateBuffer{Shape: []int{batch, tokenCapacity, abi.KVHeads, abi.HeadDim}, DType: abi.KVDType}
		case graph.LayerGatedDeltaNet:
			v.ConvHistory = StateBuffer{Shape: append([]int{batch}, abi.GatedDelta.ConvHistory[:]...), DType: abi.ConvDType}
			v.Recurrent = StateBuffer{Shape: append([]int{batch}, abi.GatedDelta.RecurrentState[:]...), DType: abi.StateDType}
		}
		for j, buf := range v.buffers() {
			n, err := buf.byteSize()
			if err != nil {
				return nil, fmt.Errorf("allocate decoder state: visit %d: %w", i, err)
			}
			if n > maxBytes-total {
				return nil, fmt.Errorf("allocate decoder state: visit %d exceeds %d byte limit", i, maxBytes)
			}
			total += n
			sizes[visit.StateSlot][j] = n
		}
	}
	data, err := makeStateArena(total)
	if err != nil {
		return nil, err
	}
	offset := 0
	for i := range state.Visits {
		for j, buf := range state.Visits[i].buffers() {
			end := offset + sizes[i][j]
			buf.Data = data[offset:end:end]
			offset = end
		}
	}
	return state, nil
}

func makeStateArena(n int) (data []byte, err error) {
	// The runtime can reject an otherwise representable int length. A real
	// out-of-memory condition is not recoverable and requires a caller budget.
	defer func() {
		if recover() != nil {
			err = fmt.Errorf("allocate decoder state: unsupported arena size %d bytes", n)
		}
	}()
	return make([]byte, n), nil
}

func (v *DecoderVisitState) buffers() [2]*StateBuffer {
	if v.K.Shape != nil {
		return [2]*StateBuffer{&v.K, &v.V}
	}
	return [2]*StateBuffer{&v.ConvHistory, &v.Recurrent}
}

func (s StateBuffer) byteSize() (int, error) {
	var n int
	switch s.DType {
	case "e4m3":
		n = 1
	case "bf16":
		n = 2
	case "f32":
		n = 4
	default:
		return 0, fmt.Errorf("unsupported dtype %q", s.DType)
	}
	// A one-tap convolution has no history.
	for _, d := range s.Shape {
		if d == 0 {
			return 0, nil
		}
	}
	for _, d := range s.Shape {
		if d < 0 || n > math.MaxInt/d {
			return 0, fmt.Errorf("buffer size overflows int for shape %v and dtype %s", s.Shape, s.DType)
		}
		n *= d
	}
	return n, nil
}
