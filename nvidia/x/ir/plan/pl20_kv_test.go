package plan

import (
	"bytes"
	"fmt"
	"testing"

	"github.com/tmc/lib/nvidia/x/ir/graph"
)

func pl20KVFixture() *graph.Model {
	m := testFacts(960, 3840, 20, 16, 2, 128)
	m.KVCache = "bf16"
	for _, r := range [][2]int{{0, 5}, {5, 15}, {5, 15}, {5, 15}, {15, 20}} {
		for layer := r[0]; layer < r[1]; layer++ {
			i := len(m.Visits)
			m.Visits = append(m.Visits, graph.Visit{Ordinal: i, Layer: layer, KVSlot: (7*i + 3) % 40})
		}
	}
	return m
}

func TestPL20KVCustody(t *testing.T) {
	m := pl20KVFixture()
	p, err := DecoderPlanFromFacts(m, nil)
	if err != nil {
		t.Fatal(err)
	}
	const capRows = 3
	k, err := NewPL20KV(m, p, capRows, 2*40*capRows*512)
	if err != nil {
		t.Fatal(err)
	}
	start := func(rows, position int) *PL20KVStep {
		t.Helper()
		s, err := k.Begin(rows)
		if err != nil || s.Start() != position {
			t.Fatalf("cannot start at %d: %v", position, err)
		}
		return s
	}
	s := start(2, 0)
	copiedOwner := *k
	if _, err := copiedOwner.Begin(1); err == nil {
		t.Fatal("second active step through a copied handle")
	}
	copiedStep := *s
	if err := copiedStep.Commit(); err == nil {
		t.Fatal("copied step could commit")
	}
	incomingK, incomingV := make([]byte, 2*512), make([]byte, 2*512)
	outK, outV := make([]byte, 512), make([]byte, 512)
	if err := s.StageVisit(p.Visits[1], incomingK, incomingV); err == nil {
		t.Fatal("out-of-order visit accepted")
	}
	if err := s.StageVisit(p.Visits[0], incomingK[:512], incomingV); err == nil {
		t.Fatal("short visit write accepted")
	}
	for i, visit := range p.Visits {
		for row := range 2 {
			copy(incomingK[row*512:], bytes.Repeat([]byte{byte(1 + i + 40*row)}, 512))
			copy(incomingV[row*512:], bytes.Repeat([]byte{byte(101 + i + 40*row)}, 512))
		}
		if err := s.StageVisit(visit, incomingK, incomingV); err != nil {
			t.Fatal(err)
		}
		if err := k.ReadSlot(visit.StateSlot, 0, outK, outV); err == nil {
			t.Fatal("a staged tail was visible before commit")
		}
		if i == 0 {
			if err := s.StageVisit(visit, incomingK, incomingV); err == nil {
				t.Fatal("duplicate visit accepted")
			}
			if err := s.Commit(); err == nil || k.CommittedTokens() != 0 {
				t.Fatal("incomplete commit published")
			}
		}
	}
	clear(incomingK)
	clear(incomingV)
	if err := s.Commit(); err != nil || k.CommittedTokens() != 2 {
		t.Fatalf("commit failed: %v", err)
	}
	check := func(slot, row int, key, value byte) {
		t.Helper()
		if err := k.ReadSlot(slot, row, outK, outV); err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(outK, bytes.Repeat([]byte{key}, 512)) || !bytes.Equal(outV, bytes.Repeat([]byte{value}, 512)) {
			t.Fatalf("wrong slot %d row %d: %d/%d, want %d/%d", slot, row, outK[0], outV[0], key, value)
		}
		clear(outK)
		clear(outV)
	}
	for i, visit := range p.Visits {
		for row := range 2 {
			check(visit.StateSlot, row, byte(1+i+40*row), byte(101+i+40*row))
		}
	}

	aborted := start(1, 2)
	poison := bytes.Repeat([]byte{255}, 512)
	if err := aborted.StageVisit(p.Visits[0], poison, poison); err != nil {
		t.Fatal(err)
	}
	check(p.Visits[0].StateSlot, 1, 41, 141)
	if err := aborted.Abort(); err != nil || k.CommittedTokens() != 2 {
		t.Fatalf("abort damaged the committed prefix: %v", err)
	}
	first := p.Visits[0].StateSlot
	if got := k.cache.state.Visits[first].K.Data[2*512:]; !bytes.Equal(got, make([]byte, 512)) {
		t.Fatal("abort left stale key bytes")
	}
	if got := k.cache.state.Visits[first].V.Data[2*512:]; !bytes.Equal(got, make([]byte, 512)) {
		t.Fatal("abort left stale value bytes")
	}
	retry := start(1, 2)
	if aborted.Commit() == nil || aborted.Abort() == nil || aborted.StageVisit(p.Visits[0], poison, poison) == nil {
		t.Fatal("a stale handle could interact with the second step")
	}
	for i, visit := range p.Visits {
		key := bytes.Repeat([]byte{byte(61 + i)}, 512)
		value := bytes.Repeat([]byte{byte(161 + i)}, 512)
		if err := retry.StageVisit(visit, key, value); err != nil {
			t.Fatal(err)
		}
	}
	if err := retry.Commit(); err != nil {
		t.Fatal(err)
	}
	if k.CommittedTokens() != capRows {
		t.Fatalf("got %d committed rows, want %d", k.CommittedTokens(), capRows)
	}
	for i, visit := range p.Visits {
		check(visit.StateSlot, 2, byte(61+i), byte(161+i))
	}
	if _, err := k.Begin(1); err == nil {
		t.Fatal("capacity overflow accepted")
	}
}

func TestPL20KVConcurrentPublication(t *testing.T) {
	m := pl20KVFixture()
	p, err := DecoderPlanFromFacts(m, nil)
	if err != nil {
		t.Fatal(err)
	}
	k, err := NewPL20KV(m, p, 1, 40*2*512)
	if err != nil {
		t.Fatal(err)
	}
	s, err := k.Begin(1)
	if err != nil {
		t.Fatal(err)
	}
	key, value := bytes.Repeat([]byte{0x4b}, 512), bytes.Repeat([]byte{0x56}, 512)
	for _, visit := range p.Visits {
		if err := s.StageVisit(visit, key, value); err != nil {
			t.Fatal(err)
		}
	}
	start := make(chan struct{})
	reader := make(chan error, 1)
	go func() {
		close(start)
		gotK, gotV := make([]byte, 512), make([]byte, 512)
		for _, visit := range p.Visits {
			if err := k.ReadSlot(visit.StateSlot, 0, gotK, gotV); err == nil &&
				(!bytes.Equal(gotK, key) || !bytes.Equal(gotV, value)) {
				reader <- fmt.Errorf("slot %d was partially published", visit.StateSlot)
				return
			}
		}
		reader <- nil
	}()
	<-start
	if err := s.Commit(); err != nil {
		t.Error(err)
	}
	if err := <-reader; err != nil {
		t.Error(err)
	}
	if k.CommittedTokens() != 1 {
		t.Fatal("complete step did not publish")
	}
}

func TestNewPL20KVRejectsBadBindings(t *testing.T) {
	const limit = 2 * 40 * 512
	for _, test := range []struct {
		name string
		edit func(*graph.Model, *DecoderPlan)
	}{
		{"slot alias", func(_ *graph.Model, p *DecoderPlan) { p.Visits[1].StateSlot = p.Visits[0].StateSlot }},
		{"wrong slot permutation", func(_ *graph.Model, p *DecoderPlan) {
			p.Visits[0].StateSlot, p.Visits[1].StateSlot = p.Visits[1].StateSlot, p.Visits[0].StateSlot
		}},
		{"wrong layer order", func(m *graph.Model, p *DecoderPlan) {
			m.Visits[0].Layer, m.Visits[1].Layer = m.Visits[1].Layer, m.Visits[0].Layer
			p.Visits[0].Layer, p.Visits[1].Layer = p.Visits[1].Layer, p.Visits[0].Layer
		}},
		{"wrong occurrence", func(_ *graph.Model, p *DecoderPlan) { p.Visits[17].Occurrence = 0 }},
		{"wrong state dtype", func(_ *graph.Model, p *DecoderPlan) { p.Layers[0].ABI.State.KVDType = "f32" }},
	} {
		t.Run(test.name, func(t *testing.T) {
			m := pl20KVFixture()
			p, err := DecoderPlanFromFacts(m, nil)
			if err != nil {
				t.Fatal(err)
			}
			test.edit(m, p)
			if _, err := NewPL20KV(m, p, 1, limit); err == nil {
				t.Fatal("malformed cache binding accepted")
			}
		})
	}
	m := pl20KVFixture()
	p, err := DecoderPlanFromFacts(m, nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := NewPL20KV(m, p, 1, limit-1); err == nil {
		t.Fatal("insufficient budget accepted")
	}
}

func ExampleNewPL20KV() {
	m := pl20KVFixture()
	p, err := DecoderPlanFromFacts(m, nil)
	if err != nil {
		fmt.Println(err)
		return
	}
	cache, err := NewPL20KV(m, p, 1, 40*2*512)
	if err != nil {
		fmt.Println(err)
		return
	}
	step, err := cache.Begin(1)
	if err != nil {
		fmt.Println(err)
		return
	}
	row := make([]byte, 512)
	for _, v := range p.Visits {
		if err := step.StageVisit(v, row, row); err != nil {
			fmt.Println(err)
			return
		}
	}
	fmt.Println(cache.CommittedTokens())
	if err := step.Commit(); err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(cache.CommittedTokens())
	// Output:
	// 0
	// 1
}
