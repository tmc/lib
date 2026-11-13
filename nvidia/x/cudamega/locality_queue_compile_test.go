package cudamega

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/internal/cudatool"
)

// localityProbeSource calls each claim function from a kernel that reads
// its home domain from %locality_domain_id, so that compiling it compiles
// the register read.
const localityProbeSource = LocalityQueueSource + `
extern "C" __global__ void cudamega_locality_probe(cudamega_locality_queues q, unsigned* out) {
    __shared__ unsigned slot[2];
    unsigned d;
    const unsigned item = cudamega_locality_claim_block(q, cudamega_locality_home(), slot, &d);
    if (threadIdx.x == 0) {
        out[2 * blockIdx.x] = item;
        out[2 * blockIdx.x + 1] = d;
    }
}

extern "C" __global__ void __cluster_dims__(2, 1, 1) cudamega_locality_cluster_probe(cudamega_locality_queues q, unsigned* out) {
    __shared__ unsigned slot[2];
    unsigned d;
    const unsigned item = cudamega_locality_claim_cluster(q, cudamega_locality_home(), slot, &d);
    if (threadIdx.x == 0) {
        out[2 * blockIdx.x] = item;
        out[2 * blockIdx.x + 1] = d;
    }
}
`

// TestLocalityQueueSourceCompiles compiles LocalityQueueSource for the
// sm_100a and sm_103a targets with nvcc, through ptxas to a cubin, and
// checks that the PTX reads %locality_domain_id: that the CUDA 13.5 guard
// did not compile the register read away. It is a compile-only check; no
// device runs the code. It skips without an nvcc of CUDA 13.5 or later,
// which $CUDA_HOME or $CUDAMEGA_NVCC selects.
func TestLocalityQueueSourceCompiles(t *testing.T) {
	nvcc, err := cudatool.LookTool("nvcc", os.Getenv("CUDAMEGA_NVCC"))
	if err != nil {
		t.Skipf("SKIPPED, NOT VERIFIED: %v", err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()
	out, err := cudatool.Run(ctx, nvcc, "", nil, "--version")
	if err != nil {
		t.Fatalf("nvcc --version: %v", err)
	}
	v, ok := cudatool.ParseVersion(out.Stdout)
	if !ok || v.Compare(cudatool.V(13, 5)) < 0 {
		t.Skipf("SKIPPED, NOT VERIFIED: %s is CUDA %v; %%locality_domain_id needs PTX 9.5, CUDA 13.5", nvcc, v)
	}
	t.Logf("%s: CUDA %v", nvcc, v)
	dir := t.TempDir()
	cu := filepath.Join(dir, "locality.cu")
	if err := os.WriteFile(cu, []byte(localityProbeSource), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, target := range []string{"sm_100a", "sm_103a"} {
		t.Run(target, func(t *testing.T) {
			ptx := filepath.Join(dir, target+".ptx")
			for _, args := range [][]string{
				{"-arch=" + target, "-ptx", cu, "-o", ptx},
				{"-arch=" + target, "-cubin", cu, "-o", filepath.Join(dir, target+".cubin")},
			} {
				out, err := cudatool.Run(ctx, nvcc, "", nil, args...)
				if err != nil {
					t.Fatalf("nvcc %s: %v\n%s%s", strings.Join(args, " "), err, out.Stdout, out.Stderr)
				}
			}
			text, err := os.ReadFile(ptx)
			if err != nil {
				t.Fatal(err)
			}
			for _, want := range []string{"%locality_domain_id;", ".entry cudamega_locality_probe", ".entry cudamega_locality_cluster_probe", "global.add.u32"} {
				if !strings.Contains(string(text), want) {
					t.Errorf("%s PTX has no %q", target, want)
				}

			}
		})
	}
}
