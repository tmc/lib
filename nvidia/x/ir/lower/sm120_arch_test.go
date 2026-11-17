package lower

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
	cudahostemu "github.com/tmc/lib/nvidia/x/nn/hostemu"
	mxfp4 "github.com/tmc/lib/nvidia/x/nn/quant"
)

// cudaArchMacros is the set of architecture macros nvcc 13.5 (V13.5.37)
// defines for the device pass of each target, as printed by
// "nvcc -arch=<target> --dryrun -c": __CUDA_ARCH__, plus
// __CUDA_ARCH_SPECIFIC__ and __CUDA_ARCH_FEAT_SM<NNN>_ALL for an
// arch-specific "a" target and __CUDA_ARCH_FAMILY_SPECIFIC__ for both the
// "a" and the family "f" targets.
var cudaArchMacros = map[string][]string{
	"sm_100a": {"__CUDA_ARCH__=1000", "__CUDA_ARCH_SPECIFIC__=1000", "__CUDA_ARCH_FAMILY_SPECIFIC__=1000", "__CUDA_ARCH_FEAT_SM100_ALL"},
	"sm_120":  {"__CUDA_ARCH__=1200"},
	"sm_120a": {"__CUDA_ARCH__=1200", "__CUDA_ARCH_SPECIFIC__=1200", "__CUDA_ARCH_FAMILY_SPECIFIC__=1200", "__CUDA_ARCH_FEAT_SM120_ALL"},
	"sm_120f": {"__CUDA_ARCH__=1200", "__CUDA_ARCH_FAMILY_SPECIFIC__=1200"},
	"sm_121":  {"__CUDA_ARCH__=1210"},
	"sm_121a": {"__CUDA_ARCH__=1210", "__CUDA_ARCH_SPECIFIC__=1210", "__CUDA_ARCH_FAMILY_SPECIFIC__=1210", "__CUDA_ARCH_FEAT_SM121_ALL"},
	"sm_121f": {"__CUDA_ARCH__=1210", "__CUDA_ARCH_FAMILY_SPECIFIC__=1210"},
}

// TestSM120HardwareBranchSelected runs the host C preprocessor over the
// sm_120 prelude and the Blackwell FP4 helpers with each target's nvcc
// architecture macros, and checks which branch survives. GB10 is sm_121a
// (__CUDA_ARCH__ 1210): a guard written as __CUDA_ARCH__ == 1200 sends it to
// the shuffle emulation without any error, so this asserts that the
// block-scaled mma.sync and cvt.rn.f16x2.e2m1x2 are what sm_120a and sm_121a
// compile, and that targets without them do not see them.
func TestSM120HardwareBranchSelected(t *testing.T) {
	cc, err := cudahostemu.Compiler()
	if errors.Is(err, cudahostemu.ErrNoCompiler) {
		t.Skip("SKIPPED, NOT VERIFIED: no host C++ compiler to run the preprocessor")
	}
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	preprocess := func(t *testing.T, target, src string, extra ...string) string {
		t.Helper()
		path := filepath.Join(dir, "in.cu")
		if err := os.WriteFile(path, []byte(src), 0o644); err != nil {
			t.Fatal(err)
		}
		args := []string{"-E", "-P", "-w", "-x", "c++"}
		for _, m := range cudaArchMacros[target] {
			args = append(args, "-D"+m)
		}
		args = append(args, extra...)
		ctx := testdeadline.Context(t)
		out, err := testdeadline.Command(ctx, cc, append(args, path)...).CombinedOutput()
		if err != nil {
			t.Fatalf("%s -E: %v\n%s", cc, testdeadline.Err(ctx, err), out)
		}
		return string(out)
	}

	const cvt = "cvt.rn.f16x2.e2m1x2"
	tests := []struct {
		target string
		mma    bool // block-scaled mma.sync in eg_sm120_mma_nvfp4_16864
		cvt    bool // cvt.rn.f16x2.e2m1x2 in eg_e2m1x2_to_f16x2
	}{
		{"sm_120a", true, true},
		{"sm_121a", true, true},
		{"sm_120f", true, true},
		{"sm_121f", true, true},
		{"sm_120", false, false},
		{"sm_121", false, false},
		{"sm_100a", false, true},
	}
	for _, tt := range tests {
		t.Run(tt.target, func(t *testing.T) {
			out := preprocess(t, tt.target, sm120Prelude)
			if got := strings.Contains(out, mxfp4.NVFP4MMAAsm); got != tt.mma {
				t.Errorf("sm120 prelude: block-scaled mma.sync selected = %v, want %v", got, tt.mma)
			}
			if got := strings.Contains(out, "__shfl_sync"); got == tt.mma {
				t.Errorf("sm120 prelude: shuffle emulation selected = %v, want %v", got, !tt.mma)
			}
			if got := strings.Contains(out, cvt); got != tt.mma {
				t.Errorf("sm120 prelude: %s selected = %v, want %v", cvt, got, tt.mma)
			}
			// The host emulator build never takes the hardware path.
			if emu := preprocess(t, tt.target, sm120Prelude, "-DEG_HOST_EMU"); strings.Contains(emu, mxfp4.NVFP4MMAAsm) {
				t.Errorf("sm120 prelude under EG_HOST_EMU selects the hardware mma")
			}

			if got := strings.Contains(preprocess(t, tt.target, blackwellFP4Helpers), cvt); got != tt.cvt {
				t.Errorf("blackwellFP4Helpers: %s selected = %v, want %v", cvt, got, tt.cvt)
			}
		})
	}
}
