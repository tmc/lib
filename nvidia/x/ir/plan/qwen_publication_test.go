package plan

import (
	"bytes"
	"context"
	"errors"
	"math"
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/ir/graph"
)

type qwenPublicationFixture struct {
	logits    []float32
	visits    []QwenVisitWork
	copies    []QwenKVCommit
	banks     [48][2]int
	cache     [48][3]int
	pending   [48]int
	position  int
	submitted int
	statusErr error
	copyErr   error
	onSync    func(int) error
	onHead    func()
}

func (f *qwenPublicationFixture) EnqueueToken(_ context.Context, _ int32, position int) error {
	f.position, f.submitted = position, 0
	f.visits, f.copies = nil, nil
	return nil
}

func (f *qwenPublicationFixture) EnqueueVisit(_ context.Context, v QwenVisitWork) error {
	f.visits = append(f.visits, v)
	if v.ABI.Kind == graph.LayerGatedDeltaNet {
		f.banks[v.Visit.StateSlot][v.WriteBank] = f.banks[v.Visit.StateSlot][v.ReadBank] + 1
	} else {
		f.pending[v.Visit.StateSlot] = v.Position + 1
	}
	return nil
}

func (f *qwenPublicationFixture) EnqueueOutput(context.Context) error {
	if f.onHead != nil {
		f.onHead()
	}
	return nil
}

func (f *qwenPublicationFixture) Synchronize(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	f.submitted++
	if f.onSync != nil {
		return f.onSync(f.submitted)
	}
	return nil
}

func (f *qwenPublicationFixture) CheckStatus() ([]float32, error) {
	if f.submitted != 1 || len(f.visits) != 48 {
		return nil, errors.New("checked before completing all visits")
	}
	return f.logits, f.statusErr
}

func (f *qwenPublicationFixture) EnqueueKVCommit(_ context.Context, c QwenKVCommit) error {
	f.copies = append(f.copies, c)
	f.cache[c.Visit.StateSlot][c.Position] = f.pending[c.Visit.StateSlot]
	return f.copyErr
}

func testQwenPublicationModel(t *testing.T) (*graph.Model, *DecoderPlan) {
	t.Helper()
	m := testFacts(256, 512, 48, 4, 2, 64)
	m.KVCache, m.Vocab = "e4m3", 4
	for i := range m.Layers {
		if i%4 == 3 {
			continue
		}
		l := &m.Layers[i]
		l.Kind = graph.LayerGatedDeltaNet
		l.Heads, l.KVHeads, l.HeadDim = 0, 0, 0
		l.Q, l.K, l.V, l.O = graph.Projection{}, graph.Projection{}, graph.Projection{}, graph.Projection{}
		l.RoPE, l.Attention = nil, graph.Attention{}
		w := graph.Projection{Weight: "weight"}
		l.GatedDeltaNet = &graph.GatedDeltaNet{
			KeyHeads: 1, ValueHeads: 2, KeyHeadDim: 2, ValueHeadDim: 3, ConvKernel: 2,
			QKV: w, Z: w, A: w, B: w, Output: w, ConvWeight: "conv", ALog: "a", DTBias: "dt",
			OutputNorm: graph.Norm{Weight: "norm", Eps: 1e-6}, ConvHistoryDType: "f32", StateDType: "f32",
		}
	}
	p, err := DecoderPlanFromFacts(m, nil)
	if err != nil {
		t.Fatal(err)
	}
	return m, p
}

func TestQwenPublicationPairedStateAndFences(t *testing.T) {
	m, plan := testQwenPublicationModel(t)
	backend := &qwenPublicationFixture{logits: []float32{1, 2, 3, 4}}
	s, err := newQwenPublication(m, plan, 3, backend)
	if err != nil {
		t.Fatal(err)
	}
	checkState := func(position, bank int) {
		t.Helper()
		if got := s.Published(); got != (QwenPublishedState{position, bank}) {
			t.Fatalf("published %+v, want position %d bank %d", got, position, bank)
		}
	}
	backend.onSync = func(n int) error {
		checkState(0, 0)
		if n == 1 && len(backend.copies) != 0 || n == 2 && len(backend.copies) != 12 {
			t.Fatal("KV copy count differs from the two fences")
		}
		return nil
	}
	backend.onHead = func() {
		if _, err := s.Run(t.Context(), 1); err == nil {
			t.Fatal("published owner accepted a nested step")
		}
	}
	out, err := s.Run(t.Context(), 1)
	if err != nil || len(out) != 4 {
		t.Fatalf("run: %v", err)
	}
	checkState(1, 1)
	backend.logits[0] = 99
	if out[0] != 1 {
		t.Fatal("returned output aliases backend workspace")
	}
	for _, v := range backend.visits {
		if v.Visit != plan.Visits[v.Visit.Index] || v.Position != 0 {
			t.Fatalf("wrong first visit: %+v", v)
		}
		if v.ABI.Kind == graph.LayerGatedDeltaNet && (v.ReadBank != 0 || v.WriteBank != 1) ||
			v.ABI.Kind == graph.LayerAttention && (v.ReadBank != -1 || v.WriteBank != -1) {
			t.Fatalf("wrong first bank binding: %+v", v)
		}
	}
	for _, c := range backend.copies {
		if c.Position != 0 || c.Bytes != 128 || c.Offset != 0 {
			t.Fatalf("wrong first KV commit: %+v", c)
		}
	}
	backend.onSync, backend.onHead = nil, nil

	fault := errors.New("injected failure")
	backend.statusErr = fault
	if _, err := s.Run(t.Context(), 1); !errors.Is(err, fault) || len(backend.copies) != 0 {
		t.Fatalf("status failure enqueued KV commit: %v", err)
	}
	checkState(1, 1)
	backend.statusErr = nil
	backend.logits[0] = float32(math.NaN())
	if _, err := s.Run(t.Context(), 1); err == nil || !strings.Contains(err.Error(), "nonfinite") || len(backend.copies) != 0 {
		t.Fatalf("nonfinite logits did not refuse commit: %v", err)
	}
	checkState(1, 1)
	backend.logits[0] = 5

	backend.copyErr = fault
	if _, err := s.Run(t.Context(), 1); !errors.Is(err, fault) || len(backend.copies) != 1 {
		t.Fatalf("partial copy not observed: %v", err)
	}
	checkState(1, 1)
	if _, err := s.Run(t.Context(), 1); err == nil {
		t.Fatal("reused dirty tail before drain")
	}
	backend.onSync = func(int) error { return fault }
	if err := s.Drain(t.Context()); !errors.Is(err, fault) {
		t.Fatalf("failed drain lost ownership: %v", err)
	}
	backend.onSync = nil
	if err := s.Drain(t.Context()); err != nil {
		t.Fatal(err)
	}
	checkState(1, 1)
	backend.copyErr = nil

	backend.onSync = func(n int) error {
		if n == 2 {
			return fault
		}
		return nil
	}
	if _, err := s.Run(t.Context(), 1); !errors.Is(err, fault) || len(backend.copies) != 12 {
		t.Fatalf("final fence did not block publication: %v", err)
	}
	checkState(1, 1)
	backend.onSync = nil
	if err := s.Drain(t.Context()); err != nil {
		t.Fatal(err)
	}
	cancelCtx, cancel := context.WithCancel(t.Context())
	defer cancel()
	backend.onSync = func(n int) error {
		if n == 2 {
			cancel()
		}
		return nil
	}
	if _, err := s.Run(cancelCtx, 1); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancellation before publication returned %v", err)
	}
	checkState(1, 1)
	backend.onSync = nil
	if _, err := s.Run(t.Context(), 1); err != nil {
		t.Fatal(err)
	}
	checkState(2, 0)
	for _, v := range backend.visits {
		if v.ABI.Kind == graph.LayerGatedDeltaNet && (v.ReadBank != 1 || v.WriteBank != 0 || backend.banks[v.Visit.StateSlot] != [2]int{2, 1}) {
			t.Fatalf("retry fed uncommitted recurrent state: %+v", v)
		}
	}
	for _, c := range backend.copies {
		if c.Position != 1 || c.Offset != 128 || backend.cache[c.Visit.StateSlot] != [3]int{1, 2, 0} {
			t.Fatalf("retry altered committed KV or used the wrong tail: %+v", c)
		}
	}
}

func TestQwenPublicationPinnedRoute(t *testing.T) {
	path := os.Getenv("QWEN_PUBLICATION_FACTS")
	if path == "" {
		t.Skip("generate the pinned Qwen facts via testdata/gdn-golden.sh --facts")
	}
	facts, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	m, err := graph.Decode(bytes.NewReader(facts))
	if err != nil {
		t.Fatal(err)
	}
	p, err := DecoderPlanFromFacts(m, nil)
	if err != nil {
		t.Fatal(err)
	}
	f := &qwenPublicationFixture{logits: make([]float32, m.Vocab)}
	invalidBytes := append(bytes.Clone(facts), '\n')
	if _, err := NewQwenPublication(invalidBytes, p, 1, f); err == nil {
		t.Fatal("tampered facts pin accepted")
	}
	v := p.Visits[9]
	p.Visits[9].StateSlot = 1
	if _, err := NewQwenPublication(facts, p, 1, f); err == nil {
		t.Fatal("forged visit accepted")
	}
	p.Visits[9] = v
	cache, err := NewQwenPublication(facts, p, 1, f)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := cache.Run(t.Context(), 0); err != nil {
		t.Fatal(err)
	}
	if cache.Published() != (QwenPublishedState{1, 1}) || len(f.visits) != 48 || len(f.copies) != 12 {
		t.Fatal("pinned route did not complete a single publication")
	}
	for _, c := range f.copies {
		abi := p.Layers[c.Visit.Layer].ABI.State
		if abi.KVDType != "e4m3" || c.Bytes != abi.KVHeads*abi.HeadDim {
			t.Fatalf("wrong typed append extent: %+v %+v", c, abi)
		}
	}
}
