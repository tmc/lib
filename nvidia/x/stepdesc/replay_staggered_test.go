package stepdesc

import (
	"bytes"
	"context"
	"testing"
)

// slotModel is a fake executor whose state lives in the KV slot, as a
// real one's does: a row at position 0 resets its slot.
type slotModel struct{ state map[int32]uint64 }

func (m *slotModel) Execute(_ context.Context, d *Descriptor) ([]int32, error) {
	if m.state == nil {
		m.state = map[int32]uint64{}
	}
	next := make([]uint64, len(d.Rows))
	for i, r := range d.Rows {
		h := m.state[r.Slot]
		if r.Pos == 0 {
			h = 14695981039346656037
		}
		for _, v := range [...]uint64{uint64(uint32(r.Token)), uint64(r.Pos)} {
			h = (h ^ v) * 1099511628211
		}
		m.state[r.Slot] = h
		next[i] = h
	}
	out := make([]int32, len(d.Outputs))
	for i, o := range d.Outputs {
		out[i] = int32(next[o] % 32000)
	}
	return out, nil
}

// TestReplayStaggered replays a log with staggered admissions,
// chunked prefill (rows that produce no token) and slot reuse: seq 1 and
// then seq 3 use slot 0; seq 2 and then seq 4 use slot 1.
func TestReplayStaggered(t *testing.T) {
	type life struct {
		seq          uint32
		slot         int32
		start, chunk int // first step; prompt rows per prefill step
		prompt, gen  int
	}
	lives := []life{
		{1, 0, 1, 3, 3, 3},
		{2, 1, 1, 2, 4, 4},
		{3, 0, 5, 2, 4, 3}, // after seq 1 frees slot 0 (steps 1..4)
		{4, 1, 7, 4, 4, 2}, // after seq 2 frees slot 1 (steps 1..6)
	}
	record := func(mut func(step uint64, r *Row)) (*bytes.Buffer, int) {
		var buf bytes.Buffer
		w, err := NewLogWriter(&buf, testPreamble)
		if err != nil {
			t.Fatal(err)
		}
		m := &slotModel{}
		type st struct {
			fed, pos, outs int
			last           int32
		}
		state := make([]st, len(lives))
		steps := 0
		for step := uint64(1); step <= 12; step++ {
			d := &Descriptor{Header: Header{Epoch: 1, StepID: step}}
			var owner []int
			for i, l := range lives {
				s := &state[i]
				if int(step) < l.start || s.outs >= l.gen {
					continue
				}
				if s.fed < l.prompt {
					k := min(l.chunk, l.prompt-s.fed)
					for j := range k {
						r := Row{Token: int32(1000*int(l.seq) + s.fed + j), Pos: int32(s.pos), Slot: l.slot, Seq: l.seq}
						if mut != nil {
							mut(step, &r)
						}
						d.Rows = append(d.Rows, r)
						s.pos++
					}
					s.fed += k
					if s.fed == l.prompt {
						d.Outputs = append(d.Outputs, uint32(len(d.Rows)-1))
						owner = append(owner, i)
					}
					continue
				}
				r := Row{Token: s.last, Pos: int32(s.pos), Slot: l.slot, Seq: l.seq}
				if mut != nil {
					mut(step, &r)
				}
				d.Rows = append(d.Rows, r)
				s.pos++
				d.Outputs = append(d.Outputs, uint32(len(d.Rows)-1))
				owner = append(owner, i)
			}
			if len(d.Rows) == 0 {
				continue
			}
			d.SetActive(0, uint32(len(d.Rows)))
			toks, err := m.Execute(context.Background(), d)
			if err != nil {
				t.Fatal(err)
			}
			for i, o := range owner {
				state[o].last = toks[i]
				state[o].outs++
			}
			if err := w.WriteDescriptor(d); err != nil {
				t.Fatal(err)
			}
			if err := w.WriteResult(Result{StepID: step, Tokens: toks}); err != nil {
				t.Fatal(err)
			}
			steps++
		}
		if err := w.Flush(); err != nil {
			t.Fatal(err)
		}
		return &buf, steps
	}
	clean, steps := record(nil)
	rep, err := Replay(context.Background(), NewLogReader(bytes.NewReader(clean.Bytes())), &slotModel{}, nil)
	if err != nil {
		t.Fatal(err)
	}
	want := 3 + 4 + 3 + 2
	if rep.Steps != steps || rep.Tokens != want || len(rep.Seqs) != 4 || len(rep.Diverged()) != 0 {
		t.Fatalf("clean replay: %d/%d steps, %d tokens (want %d), seqs %+v", rep.Steps, steps, rep.Tokens, want, rep.Seqs)
	}
	for _, s := range rep.Seqs {
		if s.Partial {
			t.Errorf("seq %d marked partial", s.Seq)
		}
	}
	t.Logf("denominator: %d steps, %d tokens, %d sequences", rep.Steps, rep.Tokens, len(rep.Seqs))

	tests := []struct {
		name      string
		step      uint64
		seq       uint32
		pos       int32
		wantStep  uint64
		wantToken int
	}{
		// A decode token of seq 1, the slot's first tenant: only seq 1
		// diverges, though seq 3 reuses its slot.
		{"decode before slot reuse", 3, 1, 4, 3, 2},
		// A prefill row of seq 3 that produces no token: seq 3 diverges
		// at its first output, one step later.
		{"prefill row without output", 5, 3, 0, 6, 0},
		// The last row of seq 2, whose slot seq 4 reuses next step.
		{"last row before reuse", 5, 2, 6, 5, 3},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			hit := 0
			mutated, _ := record(func(step uint64, r *Row) {
				if step == tt.step && r.Seq == tt.seq && r.Pos == tt.pos {
					r.Token++
					hit++
				}
			})
			if hit != 1 {
				t.Fatalf("mutation hit %d rows, want 1", hit)
			}
			rep, err := Replay(context.Background(), NewLogReader(bytes.NewReader(mutated.Bytes())), &slotModel{}, nil)
			if err != nil {
				t.Fatal(err)
			}
			// The mutated log was recorded live, so its results already
			// reflect the mutation; replay must agree with it everywhere.
			if d := rep.Diverged(); len(d) != 0 {
				t.Fatalf("self-consistent mutated log diverged: %+v", d)
			}
			// Splice: the clean log's results with the mutated log's
			// descriptors, i.e. one token id changed in the log.
			spliced := spliceResults(t, mutated.Bytes(), clean.Bytes())
			rep, err = Replay(context.Background(), NewLogReader(bytes.NewReader(spliced)), &slotModel{}, nil)
			if err != nil {
				t.Fatal(err)
			}
			d := rep.Diverged()
			if len(d) != 1 || d[0].Seq != tt.seq || d[0].FirstStep != tt.wantStep || d[0].FirstToken != tt.wantToken {
				t.Fatalf("diverged = %+v, want only seq %d from step %d token %d", d, tt.seq, tt.wantStep, tt.wantToken)
			}
		})
	}
}

// spliceResults returns the descriptors of descLog interleaved with the
// results of resLog. Both must hold the same steps.
func spliceResults(t *testing.T, descLog, resLog []byte) []byte {
	t.Helper()
	dr, rr := readAll(t, bytes.NewReader(descLog)), readAll(t, bytes.NewReader(resLog))
	if len(dr) != len(rr) {
		t.Fatalf("logs of %d and %d records", len(dr), len(rr))
	}
	var buf bytes.Buffer
	w, err := NewLogWriter(&buf, *dr[0].Preamble)
	if err != nil {
		t.Fatal(err)
	}
	for i := 1; i < len(dr); i += 2 {
		if err := w.WriteDescriptor(dr[i].Descriptor); err != nil {
			t.Fatal(err)
		}
		if err := w.WriteResult(*rr[i+1].Result); err != nil {
			t.Fatal(err)
		}
	}
	if err := w.Flush(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}
