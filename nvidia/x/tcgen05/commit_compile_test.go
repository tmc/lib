package tcgen05

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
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
	ctx := testdeadline.Context(t)
	if out, err := testdeadline.Command(ctx, nvcc, "-arch="+target, "-cubin", "-o", cubin, cu).CombinedOutput(); err != nil {
		t.Fatalf("nvcc -arch=%s: %v\n%s", target, testdeadline.Err(ctx, err), out)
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

// TestCLCHelpersCompiled compiles CLCHelpers for sm_100a and for GB10's
// sm_121a and requires the try_cancel request to lower to
// UGETNEXTWORKID.SELFCAST. The query helpers once declared a .b128 register
// named after an asm operand and built it from four b32 values, which ptxas
// rejects, so no kernel using the helpers assembled.
func TestCLCHelpersCompiled(t *testing.T) {
	nvcc, err := cudatool.LookTool("nvcc", "")
	if err != nil {
		t.Skipf("nvcc not found (%v)", err)
	}
	src := "#include <cstdint>\n" + Prelude + "\n" + CLCHelpers() + `
extern "C" __global__ void clc_probe(uint32_t* out) {
  __shared__ alignas(16) uint4 resp;
  __shared__ alignas(8) uint64_t bar;
  eg_clc_mbar_init(&bar, 1);
  eg_clc_try_cancel_async(&resp, &bar);
  uint4 r = resp;
  out[0] = eg_clc_query_is_canceled(r);
  out[1] = eg_clc_query_first_ctaid_x(r);
}
`
	for _, target := range []string{"sm_100a", "sm_121a"} {
		t.Run(target, func(t *testing.T) {
			if !nvccSupportsTarget(t, nvcc, target) {
				t.Skipf("nvcc cannot build %s", target)
			}
			dir := t.TempDir()
			cu := filepath.Join(dir, "clc.cu")
			if err := os.WriteFile(cu, []byte(src), 0o644); err != nil {
				t.Fatal(err)
			}
			cubin := filepath.Join(dir, "clc.cubin")
			ctx := testdeadline.Context(t)
			if out, err := testdeadline.Command(ctx, nvcc, "-arch="+target, "-cubin", "-o", cubin, cu).CombinedOutput(); err != nil {
				t.Fatalf("nvcc -arch=%s: %v\n%s", target, testdeadline.Err(ctx, err), out)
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
				got += f.Summary().Count("UGETNEXTWORKID")
			}
			if got != 1 {
				t.Errorf("%s: %d UGETNEXTWORKID, want 1", target, got)
			}
		})
	}
}
