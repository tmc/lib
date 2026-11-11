package contextparallel

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudahostemu"
	"github.com/tmc/lib/nvidia/x/stepdesc"
)

// TestP2PWaitSysAbort runs eg_pp3d_p2p_signal_sys and eg_pp3d_p2p_wait_sys
// under cudahostemu: thread 32 publishes an epoch after delay_ns, and
// thread 0 waits for one and writes out only if the wait succeeds. Both
// are in one CTA, since cudahostemu runs CTAs one after another.
func TestP2PWaitSysAbort(t *testing.T) {
	sched, err := Compile3DParallelSchedule(Parallel3DSpec{
		PPStages: 2, TPDegree: 1, CPDegree: 1, NumMicroBatch: 2, ZeroBubbleZBV: true,
		MicroStepUs: 1, P2PLatencyUs: 1,
	})
	if err != nil {
		t.Fatal(err)
	}
	const kernel = `
__global__ void p2p_handoff(unsigned long long* flag, unsigned* abort, unsigned* out, unsigned long long sig,
                            unsigned long long delay_ns, unsigned long long want, unsigned long long budget_ns) {
    if (threadIdx.x == 32) {
        const unsigned long long t0 = eg_now_ns();
        while (eg_now_ns() - t0 < delay_ns) {}
        if (sig != 0ull) eg_pp3d_p2p_signal_sys(flag, sig);
        return;
    }
    if (threadIdx.x != 0) return;
    const unsigned c = eg_pp3d_p2p_wait_sys(flag, want, eg_now_ns() + budget_ns, abort);
    out[1] = c;
    if (c != 0u) return;
    out[0] = 1u;
}
`
	tests := []struct {
		name      string
		sig, want uint64
		delay     uint64 // nanoseconds before thread 32 publishes sig
		preset    uint32 // the abort word before the launch
		budget    uint64 // nanoseconds
		cause     uint32 // what the wait returns and leaves in the abort word
	}{
		{name: "ready", sig: 3, want: 3, budget: 10e9},
		{name: "later_epoch", sig: 4, want: 3, budget: 10e9},
		{name: "late", sig: 3, delay: 300e6, want: 3, budget: 10e9},
		{name: "host_request", sig: 3, delay: 300e6, want: 3, preset: stepdesc.AbortHostRequest, budget: 10e9, cause: stepdesc.AbortHostRequest},
		{name: "deadline", sig: 3, delay: 300e6, want: 3, budget: 1e6, cause: stepdesc.AbortDeadline},
		{name: "stale_epoch", sig: 2, want: 3, budget: 10e9, cause: stepdesc.AbortDeadline},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			abort := binary.LittleEndian.AppendUint32(nil, tt.preset)
			res, err := cudahostemu.Run(context.Background(), t.TempDir(), cudahostemu.Program{
				Source: sched.SysBarrierPreludeCUDA + kernel,
				Launch: fmt.Sprintf("eg_emu_launch(dim3(1), dim3(64), 0, p2p_handoff, flag, abort, out, %dull, %dull, %dull, %dull)",
					tt.sig, tt.delay, tt.want, tt.budget),
				Buffers: []cudahostemu.Buffer{
					{Name: "flag", CType: "unsigned long long", Data: make([]byte, 8)},
					{Name: "abort", CType: "unsigned", Data: abort},
					{Name: "out", CType: "unsigned", Data: cudahostemu.Poison(8)},
				},
			})
			if errors.Is(err, cudahostemu.ErrNoCompiler) {
				t.Skip(err)
			}
			if err != nil {
				t.Fatal(err)
			}
			if got := binary.LittleEndian.Uint32(res["out"][4:]); got != tt.cause {
				t.Errorf("eg_pp3d_p2p_wait_sys returned %d, want %d", got, tt.cause)
			}
			if got := binary.LittleEndian.Uint32(res["abort"]); got != tt.cause {
				t.Errorf("abort word = %d, want %d", got, tt.cause)
			}
			wrote := binary.LittleEndian.Uint32(res["out"]) == 1
			if wrote != (tt.cause == 0) {
				t.Errorf("consumer wrote out = %v, want %v", wrote, tt.cause == 0)
			}
		})
	}
}
