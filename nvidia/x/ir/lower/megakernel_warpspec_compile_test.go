package lower

import (
	nvrtc "github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"os"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudatool"
	"github.com/tmc/lib/nvidia/internal/testdeadline"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

// TestWarpSpecMegakernelRegHandoffCompiled compiles the warp-specialized
// megakernel prelude with nvcc and checks where the register handoff lands.
// Targets with setmaxnreg must lower each handoff to one USETMAXREG; sm_89
// has none and must compile the handoffs away. A full -c build is also
// required to succeed, because since CUDA 13.0 nvcc -arch=sm_90a also
// assembles generic compute_90 PTX, which rejects setmaxnreg unless the
// architecture-feature guard keeps it out. The kernel declares a minimum of
// one block per SM: without it ptxas cannot determine the entry register
// count and drops every setmaxnreg (warning C7508). Without nvcc the test
// skips.
func TestWarpSpecMegakernelRegHandoffCompiled(t *testing.T) {
	nvcc, err := cudatool.LookTool("nvcc", "")
	if err != nil {
		t.Skipf("nvcc not found (%v)", err)
	}
	src := "#include <cstdint>\n#define EG_DEV static __device__ __forceinline__\n" +
		emitWarpSpecMegakernelPrelude(DefaultWarpSpecializedConfig()) + (`
extern "C" ` + nvrtc.KernelAttr + ` void __launch_bounds__(384, 1) ws_reg_handoff(int producer) {
  if (producer) {
    eg_ws_producer_reg_handoff<24>();
  } else {
    eg_ws_consumer_reg_handoff<232>();
  }
}
`)
	tests := []struct {
		target string
		want   int // USETMAXREG instructions
	}{
		{"sm_89", 0},
		{"sm_90a", 2},
		{"sm_100a", 2},
		{"sm_100f", 2},
		{"sm_120f", 2},
		{"sm_121a", 2},
		{"sm_121f", 2},
	}
	for _, tt := range tests {
		t.Run(tt.target, func(t *testing.T) {
			dir := t.TempDir()
			cu := filepath.Join(dir, "ws.cu")
			if err := os.WriteFile(cu, []byte(src), 0o644); err != nil {
				t.Fatal(err)
			}
			ctx := testdeadline.Context(t)
			if out, err := testdeadline.Command(ctx, nvcc, "-arch="+tt.target, "-c", "-o", filepath.Join(dir, "ws.o"), cu).CombinedOutput(); err != nil {
				t.Fatalf("nvcc -arch=%s -c: %v\n%s", tt.target, testdeadline.Err(ctx, err), out)
			}
			cubin := filepath.Join(dir, "ws.cubin")
			if out, err := testdeadline.Command(ctx, nvcc, "-arch="+tt.target, "-cubin", "-o", cubin, cu).CombinedOutput(); err != nil {
				t.Fatalf("nvcc -arch=%s -cubin: %v\n%s", tt.target, testdeadline.Err(ctx, err), out)
			}
			bin, err := os.ReadFile(cubin)
			if err != nil {
				t.Fatal(err)
			}
			d, err := sass.DisassembleCUBIN(bin)
			if err != nil {
				t.Skipf("nvdisasm: %v", err)
			}
			got := 0
			for _, f := range d.Functions {
				got += f.Summary().Count("USETMAXREG")
			}
			if got != tt.want {
				t.Errorf("%s: %d USETMAXREG, want %d", tt.target, got, tt.want)
			}
		})
	}
}
