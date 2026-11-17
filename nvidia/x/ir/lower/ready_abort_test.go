package lower

import (
	"bytes"
	"fmt"
	nvrtc "github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"testing"

	"github.com/tmc/lib/nvidia/x/tile/mega"
)

// TestReadyWaitAbort checks that eg_ready_wait and eg_ready_wait_sys end
// with a cause when the host has raised one or the budget runs out, that
// the cause is left in the abort word, and that eg_ready_gate stops every
// thread of the waiting CTA, not only thread 0.
//
// cudahostemu runs CTAs one after another, so the three producer CTAs
// finish before the consumer starts, and the fourth unit comes from the
// consumer's own thread 32 after delay nanoseconds: a late producer the
// wait can time out on.
func TestReadyWaitAbort(t *testing.T) {
	parallelTest(t)
	const src = (`
` + nvrtc.KernelAttr + ` void ready_abort(const float* in, float* out, unsigned long long* ready, unsigned int need, unsigned long long delay_ns) {
    const int bid = blockIdx.x, tid = threadIdx.x;
    if (bid < 3) {
        if (tid == 0) eg_ready_signal%[1]s(&ready[0], 1u, 1);
        return;
    }
    unsigned cause = 0u;
    if (tid == 0) {
        cause = eg_ready_wait%[1]s(&ready[0], 1u, need, eg_ready_abort(ready, 1));
    } else if (tid == 32) {
        const unsigned long long t0 = eg_now_ns();
        while (eg_now_ns() - t0 < delay_ns) {}
        eg_ready_signal%[1]s(&ready[0], 1u, 1);
    }
    if (eg_ready_gate(cause) != 0u) return;
    out[tid] = in[tid] + 1.0f;
}
`)
	const late = 300e6
	budget := []string{"-DEG_READY_BUDGET_NS=1000000ull"}
	tests := []struct {
		name   string
		sys    bool
		need   int
		delay  int      // nanoseconds before the consumer's thread 32 signals
		preset uint32   // the abort word before the launch
		flags  []string // compiler flags
		want   uint32   // the abort word after it
	}{
		{name: "gpu", need: 4},
		{name: "gpu/late", need: 4, delay: late},
		{name: "gpu/host_request", need: 4, delay: late, preset: mega.AbortHostRequest, want: mega.AbortHostRequest},
		{name: "gpu/deadline", need: 4, delay: late, flags: budget, want: mega.AbortDeadline},
		{name: "gpu/deadlock", need: 5, want: mega.AbortDeadline},
		{name: "sys", sys: true, need: 4},
		{name: "sys/host_request", sys: true, need: 4, delay: late, preset: mega.AbortShutdown, want: mega.AbortShutdown},
		{name: "sys/deadline", sys: true, need: 4, delay: late, flags: budget, want: mega.AbortDeadline},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			parallelTest(t)
			prelude, suffix := ReadyPrelude, ""
			if tt.sys {
				prelude, suffix = ReadySysPrelude(SysBarrierPeerAtomic), "_sys"
			}
			in := make([]float32, 64)
			for i := range in {
				in[i] = float32(i)
			}
			ready := make([]uint64, 2)
			ready[1] = uint64(tt.preset)
			res, err := runEmuErrWithFlags(t, tt.flags, prelude+fmt.Sprintf(src, suffix),
				fmt.Sprintf("eg_emu_launch(dim3(4), dim3(64), 0, ready_abort, in, out, ready, %du, %dull)", tt.need, tt.delay),
				emuBuf{"in", "float", f32Bytes(in)},
				emuBuf{"out", "float", poison(4 * 64)},
				emuBuf{"ready", "unsigned long long", u64Bytes(ready)},
			)
			if err != nil {
				t.Fatal(err)
			}
			if got := uint32(bytesU64(res["ready"])[1]); got != tt.want {
				t.Fatalf("abort word = %d, want %d", got, tt.want)
			}
			if tt.want != 0 {
				if !bytes.Equal(res["out"], poison(4*64)) {
					t.Fatalf("a CTA wrote out after its wait ended with cause %d", tt.want)
				}
				return
			}
			for i, v := range bytesF32(res["out"]) {
				if want := in[i] + 1; v != want {
					t.Fatalf("out[%d] = %g, want %g", i, v, want)
				}
			}
		})
	}
}

// TestReadyWaitCUDA runs the wait block readyWaitCUDA emits for a
// megakernel stage: the CTA must run the stage only if every wait
// succeeds, and stop at the first that ends with a cause.
func TestReadyWaitCUDA(t *testing.T) {
	parallelTest(t)
	const src = (`
` + nvrtc.KernelAttr + ` void ready_stage(const float* in, float* out, unsigned long long* ready, unsigned int epoch) {
    unsigned* const eg_abort = eg_ready_abort(ready, 2);
    if (blockIdx.x < 3) {
        if (threadIdx.x == 0) eg_ready_signal(&ready[0], epoch, 1);
        return;
    }
%s    out[threadIdx.x] = in[threadIdx.x] + 1.0f;
}
`)
	tests := []struct {
		name  string
		waits []readyWait
		want  uint32 // the abort word after the launch
	}{
		{"ready", []readyWait{{Slot: 0, Need: 3}}, mega.AbortNone},
		{"second_never_ready", []readyWait{{Slot: 0, Need: 3}, {Slot: 1, Need: 1}}, mega.AbortDeadline},
		{"first_never_ready", []readyWait{{Slot: 1, Need: 1}, {Slot: 0, Need: 3}}, mega.AbortDeadline},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			parallelTest(t)
			in := make([]float32, 64)
			for i := range in {
				in[i] = float32(i)
			}
			res, err := runEmuErr(t, ReadyPrelude+fmt.Sprintf(src, readyWaitCUDA("    ", tt.waits)),
				"eg_emu_launch(dim3(4), dim3(64), 0, ready_stage, in, out, ready, 1u)",
				emuBuf{"in", "float", f32Bytes(in)},
				emuBuf{"out", "float", poison(4 * 64)},
				emuBuf{"ready", "unsigned long long", make([]byte, 3*8)},
			)
			if err != nil {
				t.Fatal(err)
			}
			if got := uint32(bytesU64(res["ready"])[2]); got != tt.want {
				t.Fatalf("abort word = %d, want %d", got, tt.want)
			}
			if tt.want != mega.AbortNone {
				if !bytes.Equal(res["out"], poison(4*64)) {
					t.Fatal("the stage ran after a wait ended with a cause")
				}
				return
			}
			for i, v := range bytesF32(res["out"]) {
				if want := in[i] + 1; v != want {
					t.Fatalf("out[%d] = %g, want %g", i, v, want)
				}
			}
		})
	}
}
