package tcgen05

import (
	"os"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/tile/layout"
)

// TestSkeletonWellSynchronized runs layout.CheckSync on the emitted
// skeleton and its protocol mutants. Its verdicts are independent of
// verify, which models the ring protocol rather than reading the PTX.
func TestSkeletonWellSynchronized(t *testing.T) {
	for name, s := range schedules(t) {
		d := int64(s.PipelineStagesD)
		for _, tt := range []struct {
			p     protocol
			tiles int64
			want  layout.SyncVerdict
		}{
			{protocol{}, 1, layout.SyncAccepted},
			{protocol{}, 2*d + 1, layout.SyncAccepted},
			// Without reuse of a stage, neither mutant can confuse a phase.
			{protocol{skipEmptyWait: true}, d, layout.SyncAccepted},
			{protocol{parityByIter: true}, 1, layout.SyncAccepted},
			// The producer can complete a stage's next phase before the
			// consumer's wait for the previous one issues. With two wraps,
			// the reference schedule itself deadlocks.
			{protocol{skipEmptyWait: true}, d + 1, layout.SyncRejected},
			// k&1 names the wrong phase once a ring wraps, except in the two-
			// role schedule: there the producer's empty wait uses the same
			// wrong parity, so every execution agrees on the phases. That
			// kernel is well-synchronized and still reads stale stages (verify
			// reports StaleRead), which CheckSync does not look for.
			{protocol{parityByIter: true}, 2*d + 1, map[bool]layout.SyncVerdict{true: layout.SyncAccepted, false: layout.SyncRejected}[name == "two roles"]},
		} {
			src, err := s.emitPTX("ws", tt.p)
			if err != nil {
				t.Fatal(err)
			}
			m, err := ptx.ParseString(src)
			if err != nil {
				t.Fatal(err)
			}
			r, err := layout.CheckSync(m.Kernels[0], layout.SyncLaunch{Args: map[string]int64{"num_tiles": tt.tiles}})
			if err != nil {
				t.Fatal(err)
			}
			if r.Verdict != tt.want {
				t.Errorf("%s %+v, %d tiles: %s %+v, want %s", name, tt.p, tt.tiles, r.Verdict, r.Witness, tt.want)
				continue
			}
			if r.Verdict == layout.SyncRejected && r.Witness.Check != layout.SyncCheckWait {
				t.Errorf("%s %+v, %d tiles: rejected by %s, want %s: %s", name, tt.p, tt.tiles, r.Witness.Check, layout.SyncCheckWait, r.Witness.Message)
			}
		}
	}
}

// TestUMMABF16WellSynchronized runs layout.CheckSync on the BF16 UMMA GEMM
// of TestUMMABF16ExactHostEmu (prefill: N 256, K 192, BN 128, 2 stages, so
// 3 K tiles), on two hand repairs of it, and on the kernel the fixed
// generator emits. The PTX in testdata/wellsync is nvcc 13.0 -arch=sm_100a
// output, frozen.
//
// umma_bf16_prefill.ptx is the kernel as CUDALowerUMMAGEMMOpts.CUDA used to
// emit it: all 32 lanes of the MMA warp wait on full[s], then lane 0 commits
// to empty[s] before __syncwarp. The commit lets the producer refill the
// stage, so with more K tiles than stages full[s] can complete its next
// phase before a lagging lane's wait issues; that lane then sees the parity
// it waits for two phases later. The fixed generator emits the __syncwarp
// before lane 0's block (umma_bf16_prefill_emitted.ptx).
func TestUMMABF16WellSynchronized(t *testing.T) {
	const p = "_Z23umma_bf16_exact_prefilli14CUtensorMap_stS_Pf_param_"
	launch := layout.SyncLaunch{
		Block: [3]int{128, 1, 1},
		Grid:  [3]int{2, 2, 1},
		Args:  map[string]int64{p + "0": 130},
		// A box 128x64 BF16, B box BN=128 x 64 BF16.
		TensorBytes: map[string]int64{p + "1": 128 * 128, p + "2": 128 * 128},
	}
	tests := []struct {
		file  string
		want  layout.SyncVerdict
		lines []int
	}{
		// Lane 1's (thread 33's) wait at line 202 for phase 0 of full[0]
		// can issue after the producer's arrive (174) and copies (179, 183)
		// of phase 1.
		{"umma_bf16_prefill.ptx", layout.SyncRejected, []int{202, 174, 179, 183}},
		// Only lane 0 waits on full[s].
		{"umma_bf16_prefill_lane0wait.ptx", layout.SyncAccepted, nil},
		// Lane 0 commits after __syncwarp, so every lane's wait precedes
		// the refill.
		{"umma_bf16_prefill_syncwarp.ptx", layout.SyncAccepted, nil},
		// CUDALowerUMMAGEMMOpts.CUDA output with the fix: __syncwarp
		// after the full[s] wait, before lane 0's MMAs and commit.
		{"umma_bf16_prefill_emitted.ptx", layout.SyncAccepted, nil},
	}
	for _, tt := range tests {
		src, err := os.ReadFile("testdata/wellsync/" + tt.file)
		if err != nil {
			t.Fatal(err)
		}
		m, err := ptx.ParseString(string(src))
		if err != nil {
			t.Fatal(err)
		}
		r, err := layout.CheckSync(m.Kernels[0], launch)
		if err != nil {
			t.Fatal(err)
		}
		if r.Verdict != tt.want {
			t.Errorf("%s: %s %+v, want %s", tt.file, r.Verdict, r.Witness, tt.want)
			continue
		}
		if tt.want == layout.SyncRejected {
			if r.Witness.Check != layout.SyncCheckWait || !slices.Equal(r.Witness.Lines, tt.lines) {
				t.Errorf("%s: %s %v %s, want %s %v", tt.file, r.Witness.Check, r.Witness.Lines, r.Witness.Message, layout.SyncCheckWait, tt.lines)
				continue
			}
			if th := r.Roles[r.Events[r.Witness.Events[0]].Role].Threads; !slices.Equal(th, []int{33}) {
				t.Errorf("%s: witness wait by threads %v, want [33]", tt.file, th)
			}
			continue
		}
		if len(r.Assumptions) != 0 {
			t.Errorf("%s: assumptions %v", tt.file, r.Assumptions)
		}
	}
}
