package tcgen05

import (
	"strings"
	"testing"
)

// asmStatements returns the text of each asm volatile(...) statement in src.
func asmStatements(t *testing.T, src string) []string {
	t.Helper()
	var stmts []string
	for rest := src; ; {
		i := strings.Index(rest, "asm volatile(")
		if i < 0 {
			return stmts
		}
		rest = rest[i:]
		depth, inStr, end := 0, false, -1
	scan:
		for j := len("asm volatile"); j < len(rest); j++ {
			switch c := rest[j]; {
			case inStr && c == '\\':
				j++
			case c == '"':
				inStr = !inStr
			case inStr:
			case c == '(':
				depth++
			case c == ')':
				depth--
				if depth == 0 {
					end = j + 1
					break scan
				}
			}
		}
		if end < 0 {
			t.Fatalf("unterminated asm statement:\n%s", rest[:min(len(rest), 200)])
		}
		stmts = append(stmts, rest[:end])
		rest = rest[end:]
	}
}

// TestTMEMLoadsWait checks that every inline tcgen05.ld in the emitted
// sources waits for itself with tcgen05.wait::ld in the same asm statement.
// eg_tcgen05_ld_row and eg_tmem_ld_cell return the loaded value, so a
// caller cannot wait before the value is read: before they waited, every
// kernel here stored or computed with a tcgen05.ld destination register
// before its tcgen05.wait::ld, and tma_multicast's multicast epilogue never
// waited at all. The non-hardware path of those helpers reads the emulated
// TMEM synchronously, so no emulated test can see this.
func TestTMEMLoadsWait(t *testing.T) {
	tests := []struct {
		name string
		src  func() (string, error)
	}{
		{"sparse", TCGen05SparseGEMM{Name: "sparse", M: 128, N: 128, K: 64, Target: "sm_100a", CTAGroup: 1, BlockScaledNVFP4: true}.CUDAFile},
		{"rubin lut", TCGen05LUTDecompressGEMM{Name: "lut", M: 128, N: 128, K: 64, Target: "sm_107f", CollectorA: CollectorUse, CollectorB: CollectorFill}.CUDAFile},
		{"rubin early release", TCGen05EarlyReleasePipelineGEMM{Name: "er", M: 128, N: 128, K: 128, Stages: 2, ClusterCTAs: 16, Target: "sm_107f"}.CUDAFile},
		{"mxfp8", TCGen05MXFP8GEMM{Name: "mxfp8", M: 128, N: 128, K: 64}.CUDAFile},
		{"weights stationary", TCGen05WeightsStationaryGEMM{M: 128, N: 128, K: 64, Target: "sm_107a"}.CUDAFile},
		{"kv subspace", TCGen05KVSubspaceProject{Name: "kvp", Dim: 64, Rank: 32, Target: "sm_100a"}.CUDAFile},
		{"cluster2", withPrelude(TCGen05Cluster2GEMM{Name: "c2", M: 256, N: 128, K: 32}.CUDA)},
		{"block scaled", withPrelude(TCGen05BlockScaledGEMM{Name: "bs", M: 128, N: 128, K: 64}.CUDA)},
		{"tmem flash attention", withPrelude(TCGen05TMEMFlashAttention{Name: "fa", M: 128, KV: 64, D: 64}.CUDA)},
		{"paged attention", func() (string, error) {
			return TCGen05PagedAttention{Name: "pa", NumQHeads: 4, NumKVHeads: 2, HeadDim: 16, PageSize: 8, MaxPages: 4, SeqLen: 12, Target: "sm_100a", CTAGroup: 1, PingPong: true}.Source(), nil
		}},
		{"mla paged attention", func() (string, error) {
			return TCGen05MLAPagedAttention{Name: "mla", NumHeads: 4, KVLoRARank: 16, RoPEDim: 8, PageSize: 16, SeqLen: 32, Target: "sm_100a", CTAGroup: 1, PingPong: true}.Source(), nil
		}},
		{"flash logits", FlashLogitsSchedule{Name: "fl", Target: "sm_100a", TileV: 64, VocabSize: 256, HiddenDim: 64, Temperature: 1, DoubleBuffer: true}.CUDAFile},
		{"dynsparse", TCGen05DynSparseSwiGLU{Name: "dyn", Target: "sm_100a"}.CUDAFile},
		{"tma multicast", TCGen05TMAMulticastGatherGEMM{Name: "tma", Target: "sm_100a"}.CUDAFile},
		{"ld red", TCGen05LdRed{M: 128, N: 128, RedOp: LdRedMax, Abs: true, Target: "sm_103a"}.CUDAFile},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			src, err := tt.src()
			if err != nil {
				t.Fatal(err)
			}
			n := 0
			for _, s := range asmStatements(t, src) {
				if !strings.Contains(s, "tcgen05.ld.") {
					continue
				}
				n++
				if !strings.Contains(s, "tcgen05.wait::ld.") {
					t.Errorf("tcgen05.ld without tcgen05.wait::ld in the same asm statement:\n%s", s)
				}
			}
			if n == 0 {
				t.Fatal("source has no tcgen05.ld asm statement")
			}
		})
	}
}

func withPrelude(f func() (string, error)) func() (string, error) {
	return func() (string, error) {
		s, err := f()
		return Prelude + "\n" + TCGen05AdvancedPrelude + "\n" + s, err
	}
}
