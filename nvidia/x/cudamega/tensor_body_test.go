package cudamega_test

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
	"github.com/tmc/lib/nvidia/x/cudamega"
	"github.com/tmc/lib/nvidia/x/cudataskgraph"
)

// weightedSum is a tensor body whose every output element reads every
// input element. With one operand, out[e] = sum(x[k]*(k+1)) + 10e. With
// two, out[e] = 3*sum(x0) + sum(x1) + e.
type weightedSum struct {
	in  []uint64
	out uint64
}

func (b weightedSum) InputExtents() []uint64 { return append([]uint64(nil), b.in...) }
func (b weightedSum) OutputExtent() uint64   { return b.out }

func (b weightedSum) TensorSource(inputs, extents []string, element, output string) (string, error) {
	if len(inputs) == 1 {
		return fmt.Sprintf("{ unsigned acc = 0u; for (size_t k = 0; k < (size_t)(%s); ++k) acc += %s[k]*(unsigned)(k+1u); %s = acc + (unsigned)(%s)*10u; }",
			extents[0], inputs[0], output, element), nil
	}
	return fmt.Sprintf("{ unsigned a = 0u, c = 0u; for (size_t k = 0; k < (size_t)(%s); ++k) a += %s[k]; for (size_t k = 0; k < (size_t)(%s); ++k) c += %s[k]; %s = a*3u + c + (unsigned)(%s); }",
		extents[0], inputs[0], extents[1], inputs[1], output, element), nil
}

func (b weightedSum) EvaluateTensor(inputs [][]uint32, out []uint32) error {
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
		out[e] = a*3 + c + uint32(e)
	}
	return nil
}

// tensorChain is widen (2 -> 5), narrow (5 -> 2), and join ([5, 2] -> 3).
// widen and join leave Task.Extent zero for NewProgram to fix.
func tensorChain(t *testing.T) *cudamega.Program {
	t.Helper()
	g, err := cudataskgraph.New([]cudataskgraph.Task{
		{ID: "widen", Scope: cudataskgraph.ScopeDevice},
		{ID: "narrow", Rank: 1, Deps: []string{"widen"}, Inputs: []string{"widen"}, Scope: cudataskgraph.ScopeDevice, Extent: 2},
		{ID: "join", Rank: 2, Deps: []string{"widen", "narrow"}, Inputs: []string{"widen", "narrow"}, Scope: cudataskgraph.ScopeDevice},
	})
	if err != nil {
		t.Fatal(err)
	}
	p, err := cudamega.NewProgram(g, map[string]cudamega.Operation{
		"widen":  {TensorBody: weightedSum{in: []uint64{2}, out: 5}},
		"narrow": {TensorBody: weightedSum{in: []uint64{5}, out: 2}},
		"join":   {TensorBody: weightedSum{in: []uint64{5, 2}, out: 3}},
	}, cudamega.Grid{CTAs: 2, ThreadsPerCTA: 32, MaxElements: 6, Policy: cudamega.CountedPolicy}, cudamega.SM80)
	if err != nil {
		t.Fatal(err)
	}
	return p
}

func TestTensorBodyStorage(t *testing.T) {
	p := tensorChain(t)
	for _, s := range p.Steps() {
		if want := s.Operation.TensorBody.OutputExtent(); s.Task.Extent != want {
			t.Errorf("task %q extent = %d, want body output extent %d", s.Task.ID, s.Task.Extent, want)
		}
	}
	layout, err := p.Storage(2)
	if err != nil {
		t.Fatal(err)
	}
	if got, want := fmt.Sprint(layout), "[{0 5} {5 2} {7 3}]"; got != want {
		t.Errorf("Storage(2) = %s, want %s", got, want)
	}
	// The input extent must be exact, not merely large enough.
	for _, n := range []uint64{1, 3} {
		if _, err := p.Invocation(n); !errors.Is(err, cudamega.ErrUnsupportedInputs) {
			t.Errorf("Invocation(%d) = %v, want ErrUnsupportedInputs", n, err)
		}
	}
}

func TestTensorBodyRejects(t *testing.T) {
	grid := cudamega.Grid{CTAs: 1, ThreadsPerCTA: 32, MaxElements: 8}
	body := weightedSum{in: []uint64{4}, out: 2}
	tests := []struct {
		name  string
		tasks []cudataskgraph.Task
		ops   map[string]cudamega.Operation
		want  string
	}{
		{
			name:  "body and tensor body",
			tasks: []cudataskgraph.Task{{ID: "a", Scope: cudataskgraph.ScopeDevice}},
			ops:   map[string]cudamega.Operation{"a": {Body: pairBody{}, TensorBody: body}},
			want:  "ambiguous body",
		},
		{
			name:  "scalar and tensor body",
			tasks: []cudataskgraph.Task{{ID: "a", Scope: cudataskgraph.ScopeDevice}},
			ops:   map[string]cudamega.Operation{"a": {Kind: cudamega.Add, Scalar: 1, TensorBody: body}},
			want:  "ambiguous tensor body",
		},
		{
			name:  "zero output extent",
			tasks: []cudataskgraph.Task{{ID: "a", Scope: cudataskgraph.ScopeDevice}},
			ops:   map[string]cudamega.Operation{"a": {TensorBody: weightedSum{in: []uint64{4}}}},
			want:  "ambiguous tensor body",
		},
		{
			name:  "no operands",
			tasks: []cudataskgraph.Task{{ID: "a", Scope: cudataskgraph.ScopeDevice}},
			ops:   map[string]cudamega.Operation{"a": {TensorBody: weightedSum{out: 2}}},
			want:  "ambiguous tensor body",
		},
		{
			name:  "input extent past bound",
			tasks: []cudataskgraph.Task{{ID: "a", Scope: cudataskgraph.ScopeDevice}},
			ops:   map[string]cudamega.Operation{"a": {TensorBody: weightedSum{in: []uint64{9}, out: 2}}},
			want:  "tensor input extent 9 is outside 1..8",
		},
		{
			name:  "zero input extent",
			tasks: []cudataskgraph.Task{{ID: "a", Scope: cudataskgraph.ScopeDevice}},
			ops:   map[string]cudamega.Operation{"a": {TensorBody: weightedSum{in: []uint64{0}, out: 2}}},
			want:  "tensor input extent 0 is outside 1..8",
		},
		{
			name:  "declared extent differs",
			tasks: []cudataskgraph.Task{{ID: "a", Scope: cudataskgraph.ScopeDevice, Extent: 3}},
			ops:   map[string]cudamega.Operation{"a": {TensorBody: body}},
			want:  "extent 3 differs from tensor body output extent 2",
		},
		{
			name: "arity",
			tasks: []cudataskgraph.Task{
				{ID: "a", Scope: cudataskgraph.ScopeDevice, Extent: 4},
				{ID: "b", Rank: 1, Deps: []string{"a"}, Inputs: []string{"a"}, Scope: cudataskgraph.ScopeDevice},
			},
			ops: map[string]cudamega.Operation{
				"a": {Kind: cudamega.Add, Scalar: 1},
				"b": {TensorBody: weightedSum{in: []uint64{4, 4}, out: 2}},
			},
			want: "1 operands, body requires 2",
		},
		{
			// A wider producer would satisfy an elementwise consumer; a
			// tensor body reads its whole operand and needs it exact.
			name: "producer wider than operand",
			tasks: []cudataskgraph.Task{
				{ID: "a", Scope: cudataskgraph.ScopeDevice, Extent: 5},
				{ID: "b", Rank: 1, Deps: []string{"a"}, Inputs: []string{"a"}, Scope: cudataskgraph.ScopeDevice},
			},
			ops: map[string]cudamega.Operation{
				"a": {Kind: cudamega.Add, Scalar: 1},
				"b": {TensorBody: body},
			},
			want: `tensor input 0 requires extent 4, task "a" has 5`,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			g, err := cudataskgraph.New(tt.tasks)
			if err != nil {
				t.Fatal(err)
			}
			_, err = cudamega.NewProgram(g, tt.ops, grid, cudamega.SM80)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("NewProgram = %v, want error containing %q", err, tt.want)
			}
		})
	}
}

func TestTensorBodyScheduleRefused(t *testing.T) {
	if _, err := tensorChain(t).ScheduleSource(); err == nil || !strings.Contains(err.Error(), "scalar operations only") {
		t.Fatalf("ScheduleSource = %v, want refusal", err)
	}
}

// TestTensorBodySource checks the persistent worker's bindings and runs the
// ordinary per-task kernel as host C++. It is not CUDA execution.
func TestTensorBodySource(t *testing.T) {
	source, err := tensorChain(t).Source()
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{
		"__device__ unsigned op_2(const unsigned *x0, const unsigned *x1, size_t e)",
		"for (size_t k = 0; k < (size_t)(5u); ++k) a += x0[k]; for (size_t k = 0; k < (size_t)(2u); ++k) c += x1[k];",
		// The worker passes base pointers, not elements.
		"scratch[(0ull + (size_t)0u*n) + e] = op_0(src_0_0, e);",
		"scratch[(7ull + (size_t)0u*n) + e] = op_2(src_2_0, src_2_1, e);",
		// The program input is the one extent not fixed at construction.
		`if ((size_t)(n) != (size_t)(2u)) { if (threadIdx.x == 0) atomicCAS((unsigned *)abort_code, 0u, 3u); return; } // task "widen" tensor input 0 extent`,
	} {
		if !strings.Contains(source, want) {
			t.Errorf("source missing %q", want)
		}
	}
	if t.Failed() {
		t.Log(source)
	}
	compiler, err := exec.LookPath("clang++")
	if err != nil {
		t.Fatal("host source oracle requires clang++")
	}
	prefix := source[:strings.Index(source, "extern \"C\" __global__ void dag_worker")]
	prefix = strings.Replace(prefix, "#include <cuda_runtime.h>", "", 1)
	code := `#include <cstdint>
#include <cstddef>
#define __device__
#define __global__
struct Dim { unsigned x,y,z; };
Dim blockIdx{0,0,0}, blockDim{1,1,1}, threadIdx{0,0,0};
` + prefix + `
int main() {
  unsigned input[3]={3,4,99}, guarded[12];
  for (unsigned &x: guarded) x=0xdeadbeefu;
  unsigned *scratch=guarded+1;
  // A shorter or longer input runs nothing.
  ordinary_task(input,scratch,1,0);
  ordinary_task(input,scratch,3,0);
  for (unsigned x: guarded) if (x!=0xdeadbeefu) return 1;
  for (unsigned task=0; task<3; ++task)
    for (blockIdx.x=0; blockIdx.x<6; ++blockIdx.x)
      ordinary_task(input,scratch,2,task);
  // widen: 3*1 + 4*2 = 11 -> 11 21 31 41 51
  // narrow: 11 + 42 + 93 + 164 + 255 = 565 -> 565 575
  // join: 155*3 + 1140 = 1605 -> 1605 1606 1607
  unsigned want[10]={11,21,31,41,51,565,575,1605,1606,1607};
  for (unsigned i=0; i<10; ++i) if (scratch[i]!=want[i]) return 2;
  if (guarded[0]!=0xdeadbeefu || guarded[11]!=0xdeadbeefu) return 3;
  return 0;
}
`
	dir := t.TempDir()
	path, binary := filepath.Join(dir, "tensor.cc"), filepath.Join(dir, "tensor")
	if err := os.WriteFile(path, []byte(code), 0600); err != nil {
		t.Fatal(err)
	}
	ctx := testdeadline.Context(t)
	if output, err := testdeadline.Command(ctx, compiler, "-std=c++11", path, "-o", binary).CombinedOutput(); err != nil {
		t.Fatalf("compile: %v\n%s", testdeadline.Err(ctx, err), output)
	}
	if output, err := exec.Command(binary).CombinedOutput(); err != nil {
		t.Fatalf("run: %v\n%s", err, output)
	}
}
