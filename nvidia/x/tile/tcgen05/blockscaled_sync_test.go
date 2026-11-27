package tcgen05

import (
	"crypto/sha256"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/tile/layout"
)

var emitBlockScaled = flag.String("emit-block-scaled-umma", "", "write the CUDA sources used to regenerate the SM100a PTX fixtures")

func TestBlockScaledUMMACheckSync(t *testing.T) {
	const f8 = "w20_block_fp8_param_"
	const f4 = "_Z24umma_nvfp4_exact_prefilli14CUtensorMap_stS_S_S_PKfPf_param_"
	const f4e8 = "_Z23umma_nvfp4_e8m0_prefilli14CUtensorMap_stS_S_S_PKfPf_param_"
	for _, tc := range []struct {
		name   string
		cuda   func() (string, error)
		sha    string
		launch layout.SyncLaunch
	}{
		{"blockfp8", (BlockFP8GEMM{Name: "w20_block_fp8", N: 192, K: 384}).CUDA, "d5b13c7a94ad1a62cebb17894e80eeda88536c71b11af0ffaecc1a0898063f40", layout.SyncLaunch{Block: [3]int{128, 1, 1}, Grid: [3]int{3, 2, 1}, Args: map[string]int64{f8 + "0": 129}}},
		{"nvfp4", (BlockNVFP4GEMM{Name: "umma_nvfp4_exact_prefill", N: 128, K: 768}).CUDA, "1ddec2e3fb69387a6216471b85acf96cba5ae9070ff0a27a5e9388790142ca21", layout.SyncLaunch{Block: [3]int{128, 1, 1}, Grid: [3]int{1, 2, 1}, Args: map[string]int64{f4 + "0": 129}, TensorBytes: map[string]int64{f4 + "1": 16384, f4 + "2": 16384, f4 + "3": 2048, f4 + "4": 2048}}},
		{"nvfp4e8", (BlockNVFP4GEMM{Name: "umma_nvfp4_e8m0_prefill", N: 128, K: 768, UE8M0: true}).CUDA, "f81ccb9d40605ce75abcd12138bb07dba67a07e42970de783de9f68203df8c71", layout.SyncLaunch{Block: [3]int{128, 1, 1}, Grid: [3]int{1, 2, 1}, Args: map[string]int64{f4e8 + "0": 129}, TensorBytes: map[string]int64{f4e8 + "1": 16384, f4e8 + "2": 16384, f4e8 + "3": 2048, f4e8 + "4": 2048}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cuda, err := tc.cuda()
			if err != nil {
				t.Fatal(err)
			}
			cuda = nvrtc.Prelude + cuda
			if *emitBlockScaled != "" {
				if err := os.WriteFile(filepath.Join(*emitBlockScaled, tc.name+".cu"), []byte(cuda), 0644); err != nil {
					t.Fatal(err)
				}
				return
			}
			if got := fmt.Sprintf("%x", sha256.Sum256([]byte(cuda))); got != tc.sha {
				t.Fatalf("emitted CUDA changed: got SHA256 %s, want %s", got, tc.sha)
			}
			src, err := os.ReadFile("testdata/wellsync/" + tc.name + ".ptx")
			if err != nil {
				t.Fatal(err)
			}
			m, err := ptx.ParseString(string(src))
			if err != nil {
				t.Fatal(err)
			}
			if len(m.Kernels) != 1 {
				t.Fatalf("got %d kernels, want 1", len(m.Kernels))
			}
			r, err := layout.CheckSync(m.Kernels[0], tc.launch)
			if err != nil {
				t.Fatal(err)
			}
			if r.Verdict != layout.SyncAccepted || len(r.Assumptions) != 0 {
				t.Fatalf("verdict %s, witness %+v, assumptions %v", r.Verdict, r.Witness, r.Assumptions)
			}
			// A kernel that never commits its MMAs cannot release a completed
			// phase. Check the same emitted PTX with its commit instructions
			// removed, leaving the waits and launch parameters intact.
			var broken strings.Builder
			for line := range strings.SplitSeq(string(src), "\n") {
				if !strings.Contains(line, "tcgen05.commit.") {
					broken.WriteString(line + "\n")
				}
			}
			mutant, err := ptx.ParseString(broken.String())
			if err != nil {
				t.Fatal(err)
			}
			bad, err := layout.CheckSync(mutant.Kernels[0], tc.launch)
			if err != nil {
				t.Fatal(err)
			}
			if bad.Verdict != layout.SyncRejected {
				t.Fatalf("missing commit: got %s (%+v), want rejection", bad.Verdict, bad.Witness)
			}
		})
	}
}
