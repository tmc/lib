package ptxequiv

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/host/equiv"
)

func z3(t *testing.T) equiv.Solver {
	t.Helper()
	if testing.Short() {
		t.Skip("solver tests are slow; skipped in -short mode")
	}
	path := os.Getenv("EQUIV_Z3")
	if path == "" {
		var err error
		if path, err = exec.LookPath("z3"); err != nil {
			t.Skip("z3 not found; set EQUIV_Z3 or put z3 on PATH")
		}
	}
	return &equiv.Z3{Path: path, Timeout: 10 * time.Minute}
}

func fixture(t *testing.T) string {
	t.Helper()
	b, err := os.ReadFile("testdata/elementwise.ptx")
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

// edit applies a planted mutation to kernel name in the module text src:
// each pair replaces exactly one occurrence of old inside that kernel.
func edit(t *testing.T, src, name string, pairs ...string) string {
	t.Helper()
	start := strings.Index(src, ".entry "+name+"(")
	if start < 0 {
		t.Fatalf("no kernel %s", name)
	}
	end := strings.Index(src[start:], "\n}\n")
	if end < 0 {
		t.Fatalf("kernel %s: no end", name)
	}
	end += start
	body := src[start:end]
	for i := 0; i < len(pairs); i += 2 {
		if n := strings.Count(body, pairs[i]); n != 1 {
			t.Fatalf("kernel %s: %q occurs %d times, want 1", name, pairs[i], n)
		}
		body = strings.Replace(body, pairs[i], pairs[i+1], 1)
	}
	return src[:start] + body + src[end:]
}

var vecadd = &equiv.Contract{
	Args: []equiv.Arg{
		{Name: "a", Role: equiv.In, ElemBytes: 4},
		{Name: "b", Role: equiv.In, ElemBytes: 4},
		{Name: "c", Role: equiv.Out, ElemBytes: 4},
		{Name: "n", Role: equiv.Count},
	},
	NMax: 1<<31 - 1,
}

func oneElem(block int) *equiv.Launch {
	return &equiv.Launch{Block: block, ElemsPerBlock: block, Params: []int{0, 1, 2, 3}}
}

func gridStride(block int, grid uint64) *equiv.Launch {
	return &equiv.Launch{Block: block, Grid: grid, Params: []int{0, 1, 2, 3}}
}

// The mutant table: every planted mutant must be refuted with a
// counterexample a concrete replay reproduces, every equivalent rewrite
// must be proved, and a rewrite ptxas may change must stay unknown.
func TestMutants(t *testing.T) {
	s := z3(t)
	src := fixture(t)
	const guard = "@%p1 bra \t$L__BB0_2;"
	tests := []struct {
		name     string
		ref      string // kernel in the fixture
		cand     string // kernel in the fixture
		edits    []string
		launch   *equiv.Launch
		nmax     uint64
		want     equiv.Verdict
		wantFind string // a failing finding's name contains this
		wantWhy  string // its detail contains this
	}{
		{
			name: "identical", ref: "vector_add", cand: "vector_add",
			launch: oneElem(64), want: equiv.Proved,
		},
		{
			name: "commuted add operands", ref: "vector_add", cand: "vector_add",
			edits:  []string{"add.f32 \t%f3, %f1, %f2", "add.f32 \t%f3, %f2, %f1"},
			launch: oneElem(64), want: equiv.Proved,
		},
		{
			name: "reordered loads and address arithmetic", ref: "vector_add", cand: "vector_add",
			edits: []string{
				"\tadd.s64 \t%rd8, %rd4, %rd7;\n\tld.global.f32 \t%f1, [%rd8];\n\tadd.s64 \t%rd9, %rd5, %rd7;\n\tld.global.f32 \t%f2, [%rd9];",
				"\tadd.s64 \t%rd9, %rd5, %rd7;\n\tadd.s64 \t%rd10, %rd6, %rd7;\n\tld.global.f32 \t%f2, [%rd9];\n\tadd.s64 \t%rd8, %rd4, %rd7;\n\tld.global.f32 \t%f1, [%rd8];",
			},
			launch: oneElem(64), want: equiv.Proved,
		},
		{
			name: "different block size", ref: "vector_add", cand: "vector_add",
			launch: oneElem(32), want: equiv.Proved,
		},
		{
			name: "block size 96, n bounded", ref: "vector_add", cand: "vector_add",
			launch: oneElem(96), nmax: 1<<31 - 96, want: equiv.Proved,
		},
		{
			// ceil(n/96)·96 exceeds 2^31 near n = 2^31, so the last
			// block's int index wraps negative and passes the i < n guard.
			name: "block size 96, int32 index overflows near 2^31", ref: "vector_add", cand: "vector_add",
			launch: oneElem(96), want: equiv.Refuted,
			wantFind: "in an input buffer", wantWhy: "replay:",
		},
		{
			name: "grid-stride loop, 64-bit index", ref: "vector_add", cand: "vector_add_stride64",
			launch: gridStride(64, 7), want: equiv.Proved,
		},
		{
			name: "grid-stride loop, 32-bit index, n bounded", ref: "vector_add", cand: "vector_add_stride",
			launch: gridStride(64, 7), nmax: 1<<31 - 1 - 7*64, want: equiv.Proved,
		},
		{
			name: "grid-stride loop, 32-bit index wraps near 2^31", ref: "vector_add", cand: "vector_add_stride",
			launch: gridStride(64, 7), want: equiv.Refuted,
			wantFind: "no wraparound", wantWhy: "replay:",
		},
		{
			name: "off-by-one bound (i <= n)", ref: "vector_add", cand: "vector_add",
			edits:  []string{"setp.ge.s32 \t%p1, %r1, %r2", "setp.gt.s32 \t%p1, %r1, %r2"},
			launch: oneElem(64), want: equiv.Refuted,
			wantFind: "in an input buffer", wantWhy: "replay:",
		},
		{
			name: "off-by-one bound (i < n-1)", ref: "vector_add", cand: "vector_add",
			edits:  []string{"ld.param.u32 \t%r2, [vector_add_param_3];", "ld.param.u32 \t%r2, [vector_add_param_3];\n\tadd.s32 \t%r2, %r2, -1;"},
			launch: oneElem(64), want: equiv.Refuted,
			wantFind: "every output element is written", wantWhy: "replay: no thread",
		},
		{
			name: "wrong op (sub for add)", ref: "vector_add", cand: "vector_add",
			edits:  []string{"add.f32 \t%f3, %f1, %f2", "sub.f32 \t%f3, %f1, %f2"},
			launch: oneElem(64), want: equiv.Refuted,
			wantFind: "agrees with ref", wantWhy: "replay: element",
		},
		{
			name: "missing bounds guard", ref: "vector_add", cand: "vector_add",
			edits:  []string{guard, ""},
			launch: oneElem(64), want: equiv.Refuted,
			wantFind: "in an input buffer", wantWhy: "replay:",
		},
		{
			name: "swapped operands of sub", ref: "vector_sub", cand: "vector_sub",
			edits:  []string{"sub.f32 \t%f3, %f1, %f2", "sub.f32 \t%f3, %f2, %f1"},
			launch: oneElem(64), want: equiv.Refuted,
			wantFind: "agrees with ref", wantWhy: "replay: element",
		},
		{
			name: "fma versus separately rounded mul and add", ref: "axpy_unfused", cand: "axpy_fused",
			launch: oneElem(64), want: equiv.Refuted,
			wantFind: "agrees with ref", wantWhy: "replay: element",
		},
		{
			name: "store to shifted index", ref: "vector_add", cand: "vector_add",
			edits:  []string{"st.global.f32 \t[%rd10], %f3;", "add.s64 \t%rd10, %rd10, 4;\n\tst.global.f32 \t[%rd10], %f3;"},
			launch: oneElem(64), want: equiv.Refuted,
			wantFind: "store", wantWhy: "replay:",
		},
		{
			name: "byte load of a 4-byte element (outside the class)", ref: "vector_add", cand: "vector_add",
			edits:  []string{"ld.global.f32 \t%f1, [%rd8];", "ld.global.u8 \t%f1, [%rd8];"},
			launch: oneElem(64), want: equiv.VerdictUnknown,
			wantWhy: "match no input element size",
		},
		{
			name: "mul and add without rounding modifiers (ptxas may contract)", ref: "axpy_unfused", cand: "axpy_unfused",
			edits:  []string{"mul.rn.f32", "mul.f32", "add.rn.f32", "add.f32"},
			launch: oneElem(64), want: equiv.VerdictUnknown,
			wantWhy: "may contract",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			ref, err := Parse([]byte(src), tt.ref)
			if err != nil {
				t.Fatal(err)
			}
			csrc := src
			if len(tt.edits) > 0 {
				csrc = edit(t, src, tt.cand, tt.edits...)
			}
			cand, err := Parse([]byte(csrc), tt.cand)
			if err != nil {
				t.Fatal(err)
			}
			c := *vecadd
			if tt.nmax != 0 {
				c.NMax = tt.nmax
			}
			r, err := equiv.Check(context.Background(), s, &c, ref, oneElem(64), cand, tt.launch)
			if err != nil {
				t.Fatal(err)
			}
			var log strings.Builder
			for _, f := range r.Findings {
				fmt.Fprintf(&log, "\t%-8s %-4s %s %s\n", f.Verdict, f.Kernel, f.Name, f.Detail)
			}
			if r.Verdict != tt.want {
				t.Fatalf("verdict %v, want %v\n%s", r.Verdict, tt.want, log.String())
			}
			if tt.want == equiv.Proved {
				return
			}
			for _, f := range r.Failed() {
				if strings.Contains(f.Name, tt.wantFind) && strings.Contains(f.Detail, tt.wantWhy) && (tt.want != equiv.Refuted || f.Verdict == equiv.Refuted) {
					t.Logf("%s: %s", f.Name, f.Detail)
					return
				}
			}
			t.Fatalf("no failing finding matching %q / %q\n%s", tt.wantFind, tt.wantWhy, log.String())
		})
	}
}
