package lower

import (
	"encoding/binary"
	"errors"
	nvrtc "github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"runtime"
	"slices"
	"strings"
	"testing"

	cudahostemu "github.com/tmc/lib/nvidia/x/nn/hostemu"
)

// runProgram runs every program on cudahostemu's fiber engine
// (EG_EMU_FIBERS). cudahostemu's tests hold that engine to its schedule
// control; these check that runProgram selects it and passes a Program's
// Schedule through.

// fiberRun runs p through runProgram, on the fiber engine.
func fiberRun(t *testing.T, p cudahostemu.Program) map[string][]byte {
	t.Helper()
	out, err := runProgram(t, p)
	if errors.Is(err, cudahostemu.ErrNoCompiler) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatalf("schedule %v: %v", p.Schedule, err)
	}
	return out
}

// threadRun runs p through cudahostemu.Run.
func threadRun(t *testing.T, p cudahostemu.Program) map[string][]byte {
	t.Helper()
	out, err := cudahostemu.Run(t.Context(), t.TempDir(), p)
	if errors.Is(err, cudahostemu.ErrNoCompiler) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatalf("schedule %v: %v", p.Schedule, err)
	}
	return out
}

func le32s(b []byte) []uint32 {
	v := make([]uint32, len(b)/4)
	for i := range v {
		v[i] = binary.LittleEndian.Uint32(b[4*i:])
	}
	return v
}

// TestRunProgramSchedule checks that runProgram passes a Program's
// Schedule to the emulator: thread 0 of each block takes a ticket, in the
// reverse of grid order.
func TestRunProgramSchedule(t *testing.T) {
	const src = (`
` + nvrtc.KernelAttr + ` void k(unsigned* next, unsigned* ticket) {
    if (threadIdx.x == 0) ticket[blockIdx.x] = atomicAdd(next, 1u);
}`)
	out := fiberRun(t, cudahostemu.Program{Source: src, Launch: "eg_emu_launch(dim3(8), dim3(64), 0, k, next, ticket)",
		Buffers:  []cudahostemu.Buffer{{Name: "next", CType: "unsigned", Data: make([]byte, 4)}, {Name: "ticket", CType: "unsigned", Data: make([]byte, 32)}},
		Schedule: cudahostemu.Schedule{Order: cudahostemu.ReverseOrder}})
	if got, want := le32s(out["ticket"]), []uint32{7, 6, 5, 4, 3, 2, 1, 0}; !slices.Equal(got, want) {
		t.Errorf("tickets %v, want %v", got, want)
	}
}

// TestRunProgramFibers checks that runProgram selects the fiber engine:
// on arm64 a lane runs as a fiber, and elsewhere the pooled engine runs it.
func TestRunProgramFibers(t *testing.T) {
	const src = (`
` + nvrtc.KernelAttr + ` void k(unsigned* out) {
    out[threadIdx.x] = EG_EMU_FIBERS * 2u + (eg_emu_cur_warp->fiber_mode ? 1u : 0u);
}`)
	p := cudahostemu.Program{Source: src, Launch: "eg_emu_launch(dim3(1), dim3(32), 0, k, out)",
		Buffers: []cudahostemu.Buffer{{Name: "out", CType: "unsigned", Data: make([]byte, 4*32)}}}
	want := uint32(2)
	if runtime.GOARCH == "arm64" {
		want = 3
	}
	for i, got := range le32s(fiberRun(t, p)["out"]) {
		if got != want {
			t.Fatalf("lane %d: EG_EMU_FIBERS*2+fiber_mode = %d, want %d", i, got, want)
		}
	}
	// The control: cudahostemu.Run's default engine runs no fibers.
	for i, got := range le32s(threadRun(t, p)["out"]) {
		if got != 0 {
			t.Fatalf("default engine, lane %d: %d, want 0", i, got)
		}
	}
}

// TestFastEmuSource checks that fastEmuSource rewrites Prelude's warp
// reductions and a skinny GEMM's reduction loop, and that a changed target
// is an error naming the rewrite.
func TestFastEmuSource(t *testing.T) {
	gemm, err := SkinnyGEMM{Name: "g", N: 8, K: 256, MaxM: 4, Weight: WeightBF16, Out: BF16}.Source()
	if err != nil {
		t.Fatal(err)
	}
	got, err := fastEmuSource(Prelude + gemm)
	if err != nil {
		t.Fatalf("fastEmuSource: %v", err)
	}
	for _, want := range []string{
		"return eg_emu_warp_butterfly(v, [](float a, float b) { return a + b; });",
		"return eg_emu_warp_butterfly(v, [](float a, float b) { return fmaxf(a, b); });",
		"eg_emu_warp_sum_many(&acc[0][0], R * M);",
	} {
		if !strings.Contains(got, want) {
			t.Errorf("fastEmuSource output lacks %q", want)
		}
	}
	for _, tt := range []struct {
		name, src, old, new string
	}{
		{"warp reductions", Prelude, "v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));", "v = fmaxf(__shfl_xor_sync(0xffffffffu, v, m), v);"},
		{"skinny reduction loop", gemm, "#pragma unroll\n        for (int m = 0; m < M; ++m) acc[r][m] = eg_warp_sum", "        for (int m = 0; m < M; ++m) acc[r][m] = eg_warp_sum"},
	} {
		if !strings.Contains(tt.src, tt.old) {
			t.Fatalf("%s: source has no %q", tt.name, tt.old)
		}
		_, err := fastEmuSource(strings.Replace(tt.src, tt.old, tt.new, 1))
		if err == nil || !strings.Contains(err.Error(), "rewrite "+tt.name+":") {
			t.Errorf("fastEmuSource of a changed %s: %v, want an error naming it", tt.name, err)
		}
	}
}
