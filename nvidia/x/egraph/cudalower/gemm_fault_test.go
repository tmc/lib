package cudalower

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math/rand/v2"
	"strings"
	"testing"
)

// faultSkipCases are the schedules TestSkinnyGEMMFaultSkipEmulated runs:
// one block per row group, a split-K schedule whose blocks count each other,
// and a gated pair of halves.
var faultSkipCases = []struct {
	name string
	g    SkinnyGEMM
	m    int
}{
	{"bf16", SkinnyGEMM{N: 8, K: 512, MaxM: 4, Weight: WeightBF16, Out: BF16}, 3},
	{"bf16_split", SkinnyGEMM{N: 4, K: 1024, MaxM: 8, Weight: WeightBF16, Out: BF16, SplitK: 2, RowsPerBlock: 2}, 8},
	{"glu", SkinnyGEMM{N: 16, K: 512, MaxM: 2, Weight: WeightBF16, Out: BF16, GLU: true, RowsPerBlock: 4,
		Epilogue: MustLambda("(mul (silu $0) $1)")}, 2},
}

// faultWord returns the bytes of an int fault word holding v.
func faultWord(v int32) []byte {
	return binary.LittleEndian.AppendUint32(nil, uint32(v))
}

// runFaultSkip runs src, the CUDA of g, on x and w, twice, with the fault
// argument fault: "nullptr", "fault" (a word holding word), or "" for none.
// It returns out and the workspace.
func runFaultSkip(t *testing.T, g SkinnyGEMM, src string, m int, x, w []uint16, fault string, word int32) (out, ws []byte) {
	t.Helper()
	cols := g.N
	if g.GLU {
		cols = g.N / 2
	}
	bufs := []emuBuf{
		{"x", "uint16_t", u16Bytes(x)},
		{"w", "uint16_t", u16Bytes(w)},
		{"out", g.Out.cType(), poison(m * cols * g.Out.Bits() / 8)},
	}
	args := []string{"x", "w", "out"}
	if n := g.WorkspaceBytes(); n > 0 {
		bufs = append(bufs, emuBuf{"ws", "float", make([]byte, n)})
		args = append(args, "ws")
	}
	switch fault {
	case "nullptr":
		args = append(args, "nullptr")
	case "fault":
		bufs = append(bufs, emuBuf{"fault", "int", faultWord(word)})
		args = append(args, "fault")
	}
	grid, block, err := g.Grid()
	if err != nil {
		t.Fatal(err)
	}
	launch := fmt.Sprintf("eg_emu_launch(dim3(%d, %d), dim3(%d), 0, %s<%d>, %s)", grid[0], grid[1], block[0], g.Name, m, strings.Join(args, ", "))
	res := runEmu(t, src, launch+"; "+launch, bufs...)
	if fault == "fault" && !bytes.Equal(res["fault"], faultWord(word)) {
		t.Fatalf("fault word = % x after launch, want % x", res["fault"], faultWord(word))
	}
	return res["out"], res["ws"]
}

// checkFaultSkip runs g with FaultSkip on src: a clean or null word must
// give the plain kernel's bytes, and a nonzero word must leave out and the
// workspace as they were. It returns the first difference.
func checkFaultSkip(t *testing.T, g SkinnyGEMM, src string, m int) error {
	t.Helper()
	r := rand.New(rand.NewPCG(3, 4))
	x := randBF16(r, m*g.K, 1)
	w := randBF16(r, g.N*g.K, 0.05)
	plain := g
	plain.FaultSkip = false
	plainSrc, err := plain.CUDA()
	if err != nil {
		t.Fatal(err)
	}
	wantOut, wantWS := runFaultSkip(t, plain, plainSrc, m, x, w, "", 0)
	for _, word := range []int32{0, -1} { // -1: a null word
		fault := "fault"
		if word < 0 {
			fault, word = "nullptr", 0
		}
		out, ws := runFaultSkip(t, g, src, m, x, w, fault, word)
		if !bytes.Equal(out, wantOut) || !bytes.Equal(ws, wantWS) {
			return fmt.Errorf("%s word %d: output differs from the plain kernel's", fault, word)
		}
	}
	untouched := poison(len(wantOut))
	for _, word := range []int32{1, 8, -1 << 31} {
		out, ws := runFaultSkip(t, g, src, m, x, w, "fault", word)
		if !bytes.Equal(out, untouched) {
			return fmt.Errorf("word %#x: kernel wrote out", uint32(word))
		}
		if len(ws) > 0 && !bytes.Equal(ws, make([]byte, len(ws))) {
			return fmt.Errorf("word %#x: kernel wrote its workspace", uint32(word))
		}
	}
	return nil
}

func TestSkinnyGEMMFaultSkipEmulated(t *testing.T) {
	parallelTest(t)
	for _, tt := range faultSkipCases {
		t.Run(tt.name, func(t *testing.T) {
			parallelTest(t)
			g := tt.g
			g.Name = "gemm_skip_" + tt.name
			g.FaultSkip = true
			src, err := g.CUDA()
			if err != nil {
				t.Fatal(err)
			}
			if err := checkFaultSkip(t, g, src, tt.m); err != nil {
				t.Fatal(err)
			}
		})
	}
}

// faultSkipMutants are faults TestSkinnyGEMMFaultSkipMutants must reject.
var faultSkipMutants = []struct {
	name     string
	old, new string
}{
	{"check removed", "    if (cudakernel_faulted(fault)) return;\n", ""},
	{"skips when clean", "if (cudakernel_faulted(fault)) return;", "if (!cudakernel_faulted(fault)) return;"},
	{"skips only on bit 1", "if (cudakernel_faulted(fault)) return;", "if (fault != nullptr && (*fault & 1)) return;"},
	{"null word skips", "if (cudakernel_faulted(fault)) return;", "if (fault == nullptr || *fault != 0) return;"},
}

func TestSkinnyGEMMFaultSkipMutants(t *testing.T) {
	parallelTest(t)
	tt := faultSkipCases[1] // split-K: the case with counters
	for _, mu := range faultSkipMutants {
		t.Run(mu.name, func(t *testing.T) {
			parallelTest(t)
			g := tt.g
			g.Name = "gemm_skip_mutant"
			g.FaultSkip = true
			src, err := g.CUDA()
			if err != nil {
				t.Fatal(err)
			}
			if n := strings.Count(src, mu.old); n != 1 {
				t.Fatalf("edit %q applies %d times, want 1", mu.old, n)
			}
			err = checkFaultSkip(t, g, strings.Replace(src, mu.old, mu.new, 1), tt.m)
			if err == nil {
				t.Fatal("mutant passed")
			}
			t.Logf("rejected: %v", err)
		})
	}
}

func TestSkinnyGEMMFaultSkipSource(t *testing.T) {
	g := SkinnyGEMM{Name: "skip", N: 8, K: 512, MaxM: 2, Weight: WeightBF16, Out: BF16, SplitK: 2}
	plain, err := g.CUDA()
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range []string{"cudakernel_fault", "CUDAKERNEL_FAULT", "__restrict__ fault"} {
		if strings.Contains(plain, s) {
			t.Errorf("CUDA without FaultSkip contains %q", s)
		}
	}
	g.FaultSkip = true
	p := g.Params()
	if last := p[len(p)-1]; last != "const int* __restrict__ fault" {
		t.Errorf("last parameter = %q, want the fault word", last)
	}
	l, err := g.Launcher()
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(l, "const int* __restrict__ fault, cudaStream_t stream)") || !strings.Contains(l, "ws, fault);") {
		t.Errorf("launcher does not take and pass the fault word:\n%s", l)
	}
	st := MegaStage{Name: "skip", Kernel: PlanKernel{GEMM: &g}}
	if _, _, err := stageDeviceParts(st, map[string]bool{}); err == nil || !strings.Contains(err.Error(), "fault skip") {
		t.Errorf("megakernel stage with FaultSkip: err = %v, want a fault skip error", err)
	}
}
