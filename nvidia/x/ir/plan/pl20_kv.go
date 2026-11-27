package plan

import (
	"fmt"
	"sync"

	"github.com/tmc/lib/nvidia/x/ir/graph"
)

const (
	pl20PhysicalLayers = 20
	pl20Visits         = 40
	pl20KVRowBytes     = 2 * 128 * 2
	pl20TokenLimit     = 65536
)

// PL20KV owns the host reference cache for one sequence and its 40 explicit
// visit slots. Committed rows are immutable. At most one step may stage a
// private append at a time. The cache exposes copies of committed rows so
// readers can retain them across later steps. Use [NewPL20KV] to allocate it.
type PL20KV struct {
	cache *pl20KVState
}

type pl20KVState struct {
	mu        sync.Mutex
	state     *DecoderState
	visits    [pl20Visits]DecoderVisit
	capacity  int
	committed int
	active    *PL20KVStep
}

// NewPL20KV allocates a BF16 K/V pair for each explicit PL20 visit using
// the given aggregate byte budget. It accepts any dense permutation of
// slot indices and verifies the decoder plan against the model facts.
func NewPL20KV(m *graph.Model, p *DecoderPlan, tokenCapacity, maxBytes int) (*PL20KV, error) {
	if m == nil || p == nil || m.Hidden != 960 || m.KVCache != "bf16" ||
		len(m.Layers) != pl20PhysicalLayers || len(m.Visits) != pl20Visits || len(p.Visits) != pl20Visits ||
		tokenCapacity < 1 || tokenCapacity > pl20TokenLimit {
		return nil, fmt.Errorf("pl20 kv: requires D960 BF16 cache, 20 layers, 40 explicit visits and capacity in [1,%d]", pl20TokenLimit)
	}
	for i, l := range m.Layers {
		if l.DecoderKind() != graph.LayerAttention || l.KVHeads != 2 || l.HeadDim != 128 {
			return nil, fmt.Errorf("pl20 kv: physical layer %d requires two D128 KV heads", i)
		}
	}
	for i, visit := range m.Visits {
		layer := i
		switch {
		case i >= 35:
			layer = i - 20
		case i >= 5:
			layer = 5 + (i-5)%10
		}
		if visit.Layer != layer {
			return nil, fmt.Errorf("pl20 kv: visit %d requires physical layer %d", i, layer)
		}
	}
	state, err := AllocateDecoderState(m, p, 1, tokenCapacity, maxBytes)
	if err != nil {
		return nil, fmt.Errorf("pl20 kv: %w", err)
	}
	k := &pl20KVState{state: state, capacity: tokenCapacity}
	copy(k.visits[:], p.Visits)
	return &PL20KV{cache: k}, nil
}

// PL20KVStep stages new rows for every scheduled visit. The caller runs
// each visit and submits its K/V in order, then commits after successful
// completion of the enclosing decoder step or aborts after a failure.
type PL20KVStep struct {
	cache *pl20KVState
	start int
	rows  int
	next  int
}

// Begin reserves rows immediately after the committed prefix.
func (c *PL20KV) Begin(rows int) (*PL20KVStep, error) {
	if c == nil || c.cache == nil {
		return nil, fmt.Errorf("pl20 kv: missing cache")
	}
	k := c.cache
	k.mu.Lock()
	defer k.mu.Unlock()
	if k.active != nil {
		return nil, fmt.Errorf("pl20 kv: step already active")
	}
	if rows < 1 || rows > k.capacity-k.committed {
		return nil, fmt.Errorf("pl20 kv: %d rows exceed remaining capacity %d", rows, k.capacity-k.committed)
	}
	s := &PL20KVStep{cache: k, start: k.committed, rows: rows}
	k.active = s
	return s, nil
}

// Start returns the absolute position of the first newly staged row.
func (s *PL20KVStep) Start() int { return s.start }

// StageVisit copies the completed visit's K and V rows. Each slice holds
// exactly the reserved rows in little-endian BF16 [rows,2,128]. Visit
// identity includes ordinal, physical layer, occurrence, and state slot.
func (s *PL20KVStep) StageVisit(visit DecoderVisit, key, value []byte) error {
	if s == nil || s.cache == nil {
		return fmt.Errorf("pl20 kv: missing step")
	}
	k := s.cache
	k.mu.Lock()
	defer k.mu.Unlock()
	if k.active != s {
		return fmt.Errorf("pl20 kv: step is no longer active")
	}
	if s.next == len(k.visits) {
		return fmt.Errorf("pl20 kv: all visits already staged")
	}
	if want := k.visits[s.next]; visit != want {
		return fmt.Errorf("pl20 kv: got visit %+v, want %+v", visit, want)
	}
	n := s.rows * pl20KVRowBytes
	if len(key) != n || len(value) != n {
		return fmt.Errorf("pl20 kv: visit %d needs %d bytes each for K and V", visit.Index, n)
	}
	v := &k.state.Visits[visit.StateSlot]
	offset := s.start * pl20KVRowBytes
	copy(v.K.Data[offset:offset+n], key)
	copy(v.V.Data[offset:offset+n], value)
	s.next++
	return nil
}

// Commit publishes all staged slots at once. An incomplete commit leaves
// the prefix unchanged and the step open for further visits or abort.
func (s *PL20KVStep) Commit() error {
	if s == nil || s.cache == nil {
		return fmt.Errorf("pl20 kv: missing step")
	}
	k := s.cache
	k.mu.Lock()
	defer k.mu.Unlock()
	if k.active != s {
		return fmt.Errorf("pl20 kv: step is no longer active")
	}
	if s.next != len(k.visits) {
		return fmt.Errorf("pl20 kv: staged %d of %d visits", s.next, len(k.visits))
	}
	k.committed += s.rows
	k.active = nil
	return nil
}

// Abort erases staged rows and releases the step without publishing.
func (s *PL20KVStep) Abort() error {
	if s == nil || s.cache == nil {
		return fmt.Errorf("pl20 kv: missing step")
	}
	k := s.cache
	k.mu.Lock()
	defer k.mu.Unlock()
	if k.active != s {
		return fmt.Errorf("pl20 kv: step is no longer active")
	}
	start, end := s.start*pl20KVRowBytes, (s.start+s.rows)*pl20KVRowBytes
	for _, visit := range k.visits[:s.next] {
		v := &k.state.Visits[visit.StateSlot]
		clear(v.K.Data[start:end])
		clear(v.V.Data[start:end])
	}
	k.active = nil
	return nil
}

// CommittedTokens returns the prefix length shared by every visit slot.
func (c *PL20KV) CommittedTokens() int {
	if c == nil || c.cache == nil {
		return 0
	}
	k := c.cache
	k.mu.Lock()
	defer k.mu.Unlock()
	return k.committed
}

// ReadSlot copies committed K and V for the selected slot and absolute start.
// The equal-sized destination slices must be disjoint and hold a positive
// integral number of packed BF16 [2,128] rows.
func (c *PL20KV) ReadSlot(slot, start int, key, value []byte) error {
	if c == nil || c.cache == nil {
		return fmt.Errorf("pl20 kv: missing cache")
	}
	k := c.cache
	k.mu.Lock()
	defer k.mu.Unlock()
	rows := len(key) / pl20KVRowBytes
	if slot < 0 || slot >= len(k.visits) || start < 0 || rows == 0 ||
		len(key) != len(value) || len(key)%pl20KVRowBytes != 0 {
		return fmt.Errorf("pl20 kv: invalid slot, start or destination lengths")
	}
	if start > k.committed || rows > k.committed-start {
		return fmt.Errorf("pl20 kv: slot %d read exceeds committed prefix of %d rows", slot, k.committed)
	}
	v := &k.state.Visits[slot]
	offset, end := start*pl20KVRowBytes, (start+rows)*pl20KVRowBytes
	copy(key, v.K.Data[offset:end])
	copy(value, v.V.Data[offset:end])
	return nil
}
