package cudamegacpu

import (
	"errors"
	"reflect"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudamega"
	"github.com/tmc/lib/nvidia/x/cudataskgraph"
)

// weightedSum is a tensor body whose every output element reads every
// input element. With one operand, out[e] = sum(x[k]*(k+1)) + 10e. With
// two, out[e] = 2*sum(x0) + sum(x1) + e. A nonempty fail makes
// EvaluateTensor return it.
type weightedSum struct {
	in   []uint64
	out  uint64
	fail string
}

func (b weightedSum) InputExtents() []uint64 { return append([]uint64(nil), b.in...) }
func (b weightedSum) OutputExtent() uint64   { return b.out }

func (b weightedSum) TensorSource(inputs, extents []string, element, output string) (string, error) {
	return output + " = 0u;", nil
}

func (b weightedSum) EvaluateTensor(inputs [][]uint32, out []uint32) error {
	if b.fail != "" {
		return errors.New(b.fail)
	}
	if len(inputs) == 1 {
		var acc uint32
		for k, v := range inputs[0] {
			acc += v * uint32(k+1)
		}
		for e := range out {
			out[e] = acc + uint32(e)*10
		}
		return nil
	}
	var a, c uint32
	for _, v := range inputs[0] {
		a += v
	}
	for _, v := range inputs[1] {
		c += v
	}
	for e := range out {
		out[e] = a*2 + c + uint32(e)
	}
	return nil
}

// tensorChain is widen (1 -> 6), narrow (6 -> 2), and join ([6, 2] -> 3)
// on a ctas x threads grid.
func tensorChain(t *testing.T, ctas, threads uint32, join weightedSum) *cudamega.Program {
	t.Helper()
	g, err := cudataskgraph.New([]cudataskgraph.Task{
		{ID: "widen", Scope: cudataskgraph.ScopeDevice},
		{ID: "narrow", Rank: 1, Deps: []string{"widen"}, Inputs: []string{"widen"}, Scope: cudataskgraph.ScopeDevice, Extent: 2},
		{ID: "join", Rank: 2, Deps: []string{"widen", "narrow"}, Inputs: []string{"widen", "narrow"}, Scope: cudataskgraph.ScopeDevice, Extent: 3},
	})
	if err != nil {
		t.Fatal(err)
	}
	p, err := cudamega.NewProgram(g, map[string]cudamega.Operation{
		"widen":  {TensorBody: weightedSum{in: []uint64{1}, out: 6}},
		"narrow": {TensorBody: weightedSum{in: []uint64{6}, out: 2}},
		"join":   {TensorBody: join},
	}, cudamega.Grid{CTAs: ctas, ThreadsPerCTA: threads, MaxElements: 6, Policy: cudamega.CountedPolicy}, cudamega.SM80)
	if err != nil {
		t.Fatal(err)
	}
	return p
}

func TestTensorBodyRunAgreesWithReference(t *testing.T) {
	want := []uint32{
		5, 15, 25, 35, 45, 55, // widen: 5*1 + 10e
		805, 815, // narrow: 5*1 + 15*2 + 25*3 + 35*4 + 45*5 + 55*6 = 805
		1980, 1981, 1982, // join: 180*2 + 1620 + e
	}
	tests := []struct {
		name          string
		ctas, threads uint32
	}{
		{"more threads than elements", 2, 4},
		{"threads stride over elements", 1, 2},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			e, err := New(cudamega.Admission{ResidentCTAs: tt.ctas, WorkerThreads: tt.threads, SharedBytes: 1})
			if err != nil {
				t.Fatal(err)
			}
			p := tensorChain(t, tt.ctas, tt.threads, weightedSum{in: []uint64{6, 2}, out: 3})
			got, err := e.Run(p, []uint32{5}, 1, 0)
			if err != nil {
				t.Fatalf("Run: %v", err)
			}
			if got.Abort != 0 || !reflect.DeepEqual(got.Scratch, want) {
				t.Errorf("Run = %v (abort %d), want %v", got.Scratch, got.Abort, want)
			}
			ref, err := Reference(p, []uint32{5})
			if err != nil {
				t.Fatalf("Reference: %v", err)
			}
			if !reflect.DeepEqual(ref, want) {
				t.Errorf("Reference = %v, want %v", ref, want)
			}
			// The input extent must be exact.
			for _, in := range [][]uint32{nil, {5, 6}} {
				if _, err := e.Run(p, in, 1, 0); err == nil {
					t.Errorf("Run accepted a %d-word input", len(in))
				}
				if _, err := Reference(p, in); err == nil {
					t.Errorf("Reference accepted a %d-word input", len(in))
				}
			}
			if _, err := e.RunSchedule(p, nil, []uint32{5}, 1, 0); err == nil || !strings.Contains(err.Error(), "scalar operations only") {
				t.Errorf("RunSchedule = %v, want refusal", err)
			}
		})
	}
}

func TestTensorBodyEvaluateError(t *testing.T) {
	e, err := New(cudamega.Admission{ResidentCTAs: 2, WorkerThreads: 4, SharedBytes: 1})
	if err != nil {
		t.Fatal(err)
	}
	p := tensorChain(t, 2, 4, weightedSum{in: []uint64{6, 2}, out: 3, fail: "no join"})
	if _, err := e.Run(p, []uint32{5}, 1, 0); err == nil || !strings.Contains(err.Error(), "no join") {
		t.Errorf("Run = %v, want the body's error", err)
	}
	if _, err := Reference(p, []uint32{5}); err == nil || !strings.Contains(err.Error(), `task "join" tensor body: no join`) {
		t.Errorf("Reference = %v, want the body's error", err)
	}
}
