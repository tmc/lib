package plan

import (
	"bytes"
	"context"
	"crypto/sha256"
	"fmt"
	"math"
	"slices"
	"sync"

	"github.com/tmc/lib/nvidia/x/ir/graph"
)

// QwenPublicationFactsSHA256 pins the Qwen3.5-122B-A10B-NVFP4 facts
// used by the staged decoder deployment.
const QwenPublicationFactsSHA256 = "52ed9ce2f5ccfeb65612c06c4fcef988b55001c3999bb10e82b232536b407bcf"

const qwenPublicationVisits = 48
const qwenPublicationCapacity = 262144

// QwenPublishedState identifies the prefix readable by attention and the
// bank readable by each recurrent visit. Both fields publish together.
type QwenPublishedState struct {
	Position int
	GDNBank  int
}

// QwenVisitWork supplies the exact typed visit and current append position.
// GDN reads the published bank and must fully produce the alternate bank.
// A backend with in-place recurrent kernels first copies the published bank
// into the alternate bank on the same stream, then updates only the alternate.
// For attention, both bank fields are -1. That visit reads committed cache
// rows below Position and writes one private pending K/V pair.
type QwenVisitWork struct {
	Visit               DecoderVisit
	ABI                 DecoderStateABI
	Position            int
	ReadBank, WriteBank int
}

// QwenKVCommit copies one pending K/V pair to the unpublished tail of
// its attention slot. Offset and Bytes apply independently to K and V.
type QwenKVCommit struct {
	Visit                   DecoderVisit
	Position, Offset, Bytes int
}

// QwenPublicationBackend owns admitted stage execution and state buffers
// on one ordered execution stream. Bank zero is initially zeroed. Keep
// all storage allocated through Drain, including after partial submission.
type QwenPublicationBackend interface {
	EnqueueToken(ctx context.Context, token int32, position int) error
	EnqueueVisit(context.Context, QwenVisitWork) error
	EnqueueOutput(context.Context) error

	// Synchronize reports quiescence independently of semantic results.
	Synchronize(context.Context) error

	// CheckStatus verifies the completed embedding, attention and MoE
	// statuses and returns completed logits. It must not submit work.
	CheckStatus() ([]float32, error)

	// EnqueueKVCommit copies only to the specified unpublished row. Run
	// checks all stage statuses before calling it.
	EnqueueKVCommit(context.Context, QwenKVCommit) error
}

// QwenPublication owns publication of a single physical-order Qwen
// sequence. On an unobserved completion, Drain must establish quiescence
// before Run can reuse the alternate bank or unpublished KV tail.
type QwenPublication struct {
	owner *qwenPublicationOwner
}

type qwenPublicationOwner struct {
	mu       sync.Mutex
	backend  QwenPublicationBackend
	visits   [qwenPublicationVisits]QwenVisitWork
	kvBytes  [qwenPublicationVisits]int
	vocab    int
	capacity int
	state    QwenPublishedState
	busy     bool
	pending  bool
}

// NewQwenPublication verifies the original facts bytes and a typed plan
// for their 48-visit physical route. Capacity is the number of rows each
// backend cache can hold. This API leaves stage and allocation ownership
// with the backend, which must bind from the same admitted deployment.
func NewQwenPublication(facts []byte, p *DecoderPlan, capacity int, backend QwenPublicationBackend) (*QwenPublication, error) {
	if fmt.Sprintf("%x", sha256.Sum256(facts)) != QwenPublicationFactsSHA256 {
		return nil, fmt.Errorf("qwen publication: model facts differ from the deployment pin")
	}
	m, err := graph.Decode(bytes.NewReader(facts))
	if err != nil {
		return nil, err
	}
	return newQwenPublication(m, p, capacity, backend)
}

func newQwenPublication(m *graph.Model, p *DecoderPlan, capacity int, backend QwenPublicationBackend) (*QwenPublication, error) {
	if m == nil || p == nil || backend == nil || m.Vocab < 1 || capacity < 1 || capacity > qwenPublicationCapacity ||
		len(m.Layers) != qwenPublicationVisits || len(p.Layers) != qwenPublicationVisits || len(p.Visits) != qwenPublicationVisits {
		return nil, fmt.Errorf("qwen publication: requires a typed 48-visit physical route, backend and supported capacity")
	}
	k := &qwenPublicationOwner{backend: backend, capacity: capacity, vocab: m.Vocab}
	gdn, attention := 0, 0
	for i, visit := range p.Visits {
		abi, err := stateABI(m, m.Layers[i])
		if err != nil {
			return nil, err
		}
		if visit != (DecoderVisit{Index: i, Layer: i, StateSlot: i}) ||
			p.Layers[i].Layer != i || p.Layers[i].ABI.State != abi {
			return nil, fmt.Errorf("qwen publication: visit %d differs from pinned state ABI or physical route", i)
		}
		k.visits[i] = QwenVisitWork{Visit: visit, ABI: abi}
		switch abi.Kind {
		case graph.LayerAttention:
			width, err := (StateBuffer{Shape: []int{abi.KVHeads, abi.HeadDim}, DType: abi.KVDType}).byteSize()
			if err != nil || width < 1 || capacity > math.MaxInt/width {
				return nil, fmt.Errorf("qwen publication: invalid KV row extent at slot %d", i)
			}
			k.kvBytes[i] = width
			attention++
		case graph.LayerGatedDeltaNet:
			gdn++
		}
	}
	if gdn != 36 || attention != 12 {
		return nil, fmt.Errorf("qwen publication: requires 36 recurrent and 12 attention visits")
	}
	return &QwenPublication{owner: k}, nil
}

// Published returns one snapshot of the committed bank and prefix.
func (s *QwenPublication) Published() QwenPublishedState {
	if s == nil || s.owner == nil {
		return QwenPublishedState{}
	}
	k := s.owner
	k.mu.Lock()
	defer k.mu.Unlock()
	return k.state
}

// Run appends one token. It reads validated output after completing the
// decoder, then completes all pending KV copies before publishing. The
// caller receives its own logits copy only on success.
func (s *QwenPublication) Run(ctx context.Context, token int32) ([]float32, error) {
	if s == nil || s.owner == nil || ctx == nil {
		return nil, fmt.Errorf("qwen publication: missing session or context")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	k := s.owner
	k.mu.Lock()
	state := k.state
	switch {
	case k.busy || k.pending:
		k.mu.Unlock()
		return nil, fmt.Errorf("qwen publication: active step or outstanding work")
	case state.Position >= k.capacity:
		k.mu.Unlock()
		return nil, fmt.Errorf("qwen publication: cache capacity exceeded")
	case token < 0 || int(token) >= k.vocab:
		k.mu.Unlock()
		return nil, fmt.Errorf("qwen publication: token %d outside vocabulary", token)
	}
	k.busy = true
	k.mu.Unlock()

	pending, publish := true, false
	defer func() {
		k.mu.Lock()
		defer k.mu.Unlock()
		k.busy, k.pending = false, pending
		if publish {
			k.state = QwenPublishedState{Position: state.Position + 1, GDNBank: 1 - state.GDNBank}
		}
	}()
	if err := k.backend.EnqueueToken(ctx, token, state.Position); err != nil {
		return nil, fmt.Errorf("qwen publication: enqueue token: %w", err)
	}
	for _, visit := range k.visits {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		visit.Position = state.Position
		visit.ReadBank, visit.WriteBank = -1, -1
		if visit.ABI.Kind == graph.LayerGatedDeltaNet {
			visit.ReadBank, visit.WriteBank = state.GDNBank, 1-state.GDNBank
		}
		if err := k.backend.EnqueueVisit(ctx, visit); err != nil {
			return nil, fmt.Errorf("qwen publication: enqueue visit %d: %w", visit.Visit.Index, err)
		}
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := k.backend.EnqueueOutput(ctx); err != nil {
		return nil, fmt.Errorf("qwen publication: enqueue output: %w", err)
	}
	if err := k.backend.Synchronize(ctx); err != nil {
		return nil, fmt.Errorf("qwen publication: finish decoder: %w", err)
	}
	pending = false
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	logits, err := k.backend.CheckStatus()
	if err != nil {
		return nil, fmt.Errorf("qwen publication: decoder status: %w", err)
	}
	if len(logits) != k.vocab {
		return nil, fmt.Errorf("qwen publication: expected %d logits, got %d", k.vocab, len(logits))
	}
	logits = slices.Clone(logits)
	for i, v := range logits {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return nil, fmt.Errorf("qwen publication: nonfinite logit %d", i)
		}
	}
	for i, width := range k.kvBytes {
		if width == 0 {
			continue
		}
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		pending = true
		commit := QwenKVCommit{Visit: k.visits[i].Visit, Position: state.Position, Offset: state.Position * width, Bytes: width}
		if err := k.backend.EnqueueKVCommit(ctx, commit); err != nil {
			return nil, fmt.Errorf("qwen publication: copy slot %d: %w", i, err)
		}
	}
	if err := k.backend.Synchronize(ctx); err != nil {
		return nil, fmt.Errorf("qwen publication: finish cache copies: %w", err)
	}
	pending = false
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	publish = true
	return logits, nil
}

// Drain establishes quiescence after a failed Run. It does not publish
// that attempt. Newly submitted visits must fully overwrite dirty working
// banks and pending rows before another attempt can commit.
func (s *QwenPublication) Drain(ctx context.Context) error {
	if s == nil || s.owner == nil || ctx == nil {
		return fmt.Errorf("qwen publication: missing session or context")
	}
	k := s.owner
	k.mu.Lock()
	if k.busy {
		k.mu.Unlock()
		return fmt.Errorf("qwen publication: active step")
	}
	if !k.pending {
		k.mu.Unlock()
		return nil
	}
	k.busy = true
	k.mu.Unlock()
	drained := false
	defer func() {
		k.mu.Lock()
		defer k.mu.Unlock()
		k.busy, k.pending = false, !drained
	}()
	if err := k.backend.Synchronize(ctx); err != nil {
		return fmt.Errorf("qwen publication: drain failed step: %w", err)
	}
	drained = true
	return nil
}
