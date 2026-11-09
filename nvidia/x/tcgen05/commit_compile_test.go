package tcgen05

import (
	"os"
	"os/exec"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudasass"
	"github.com/tmc/lib/nvidia/x/internal/cudatool"
)

// TestCTAGroup2CommitCompiled compiles the two-CTA tcgen05.commit helpers of
// the advanced and FlashAttention-4 preludes for sm_100a and requires each to
// lower to a two-CTA multicast barrier arrive (UTCBAR.2CTA.MULTICAST). Both
// helpers once passed the CTA mask without .multicast::cluster, which ptxas
// rejects, so no two-CTA kernel built from them assembled. Nothing runs; the
// test skips without nvcc.
func TestCTAGroup2CommitCompiled(t *testing.T) {
	nvcc, err := cudatool.LookTool("nvcc", "")
	if err != nil {
		t.Skipf("nvcc not found (%v)", err)
	}
	const target = "sm_100a"
	if !nvccSupportsTarget(t, nvcc, target) {
		t.Skipf("nvcc cannot build %s", target)
	}
	src := "#include <cstdint>\n" + Prelude + "\n" + TCGen05AdvancedPrelude + "\n" + fa4DevicePrelude + `
extern "C" __global__ void commit_cta2(int which) {
  __shared__ alignas(8) uint64_t bar;
  if (which) {
    eg_tcgen05_commit_cta2(&bar);
  } else {
    eg_tmem_commit_group<2>(&bar);
  }
}
`
	dir := t.TempDir()
	cu := filepath.Join(dir, "commit.cu")
	if err := os.WriteFile(cu, []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}
	cubin := filepath.Join(dir, "commit.cubin")
	if out, err := exec.CommandContext(t.Context(), nvcc, "-arch="+target, "-cubin", "-o", cubin, cu).CombinedOutput(); err != nil {
		t.Fatalf("nvcc -arch=%s: %v\n%s", target, err, out)
	}
	bin, err := os.ReadFile(cubin)
	if err != nil {
		t.Fatal(err)
	}
	d, err := cudasass.DisassembleCUBIN(bin)
	if err != nil {
		t.Skipf("nvdisasm: %v", err)
	}
	got := 0
	for _, f := range d.Functions {
		got += f.Summary().Count("UTCBAR.2CTA.MULTICAST")
	}
	if got != 2 {
		t.Errorf("%d UTCBAR.2CTA.MULTICAST, want 2 (one per helper)", got)
	}
}
