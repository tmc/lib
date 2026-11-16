package lower

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudatool"
	"github.com/tmc/lib/nvidia/internal/testdeadline"
)

// TestRubinPTX94Assembles compiles the sm_107 inline PTX of
// RubinUE5M3ScaledQuant and RubinPackedF32x2ResidualRMSNorm with nvcc and
// requires each listed instruction to reach the PTX and the PTX to
// assemble. It checks only that ptxas accepts the instructions; nothing
// runs, and no Rubin hardware has checked their results. The test skips
// without an nvcc that targets sm_107f.
func TestRubinPTX94Assembles(t *testing.T) {
	nvcc, err := cudatool.LookTool("nvcc", os.Getenv("CUDACOMPILECHECK_NVCC"))
	if err != nil {
		t.Skipf("nvcc not found (%v)", err)
	}
	const target = "sm_107f"
	ctx := testdeadline.Context(t)
	if out, err := testdeadline.Command(ctx, nvcc, "--list-gpu-arch").Output(); err != nil || !strings.Contains(string(out), "compute_107") {
		t.Skipf("nvcc cannot build %s", target)
	}

	ue5m3, err := RubinUE5M3ScaledQuant{Name: "q", Rows: 2, Cols: 32, Eps: 1e-5, UsePZO: true, Target: target}.Source()
	if err != nil {
		t.Fatal(err)
	}
	f32x2, err := RubinPackedF32x2ResidualRMSNorm{Name: "r", Rows: 2, Cols: 32, Eps: 1e-5, Target: target}.Source()
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name string
		src  string
		want []string
	}{
		{"ue5m3", ue5m3, []string{
			"cvt.rn.satfinite.scaled::n1::ue8m0.ue5m3x2.f32",
			"cvt.rn.satfinite.scaled::n2::ue8m0.bf16x2.ue5m3x2",
		}},
		{"f32x2", f32x2, []string{"add.rn.f32x2", "fma.rn.f32x2"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			cu := filepath.Join(dir, tc.name+".cu")
			if err := os.WriteFile(cu, []byte(tc.src), 0o644); err != nil {
				t.Fatal(err)
			}
			ptx := filepath.Join(dir, tc.name+".ptx")
			if out, err := testdeadline.Command(ctx, nvcc, "--ptx", "-w", "-arch="+target, "-o", ptx, cu).CombinedOutput(); err != nil {
				t.Fatalf("nvcc --ptx -arch=%s: %v\n%s", target, testdeadline.Err(ctx, err), out)
			}
			text, err := os.ReadFile(ptx)
			if err != nil {
				t.Fatal(err)
			}
			for _, w := range tc.want {
				if !strings.Contains(string(text), w) {
					t.Errorf("PTX for %s lacks %s", target, w)
				}
			}
			cubin := filepath.Join(dir, tc.name+".cubin")
			if out, err := testdeadline.Command(ctx, nvcc, "--cubin", "-w", "-arch="+target, "-o", cubin, cu).CombinedOutput(); err != nil {
				t.Fatalf("nvcc --cubin -arch=%s: %v\n%s", target, testdeadline.Err(ctx, err), out)
			}
		})
	}
}
