package cudamega

import (
	"context"
	"math"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudahostemu"
)

// rlStepEmuKernel runs the emitted step in one CTA under a driven schedule:
// every thread but 0 waits, before it starts the step, until thread 0 has
// returned from it or 200 ms have passed. Thread 0 therefore runs
// rl_policy_act_l2 before any other thread has stored its share of
// obs_l2, unless the step makes it wait for them; a barrier between the
// downsample and the policy releases it only once the others, after the
// 200 ms, have stored theirs.
const rlStepEmuKernel = `
#include <chrono>
#include <thread>
static unsigned int rl_emu_thread0_done;
__global__ void rl_step_emu(const uint8_t* fb, float* obs, float* weights, DoomTicCmd* cmd, int* action, float* log_prob) {
    if (threadIdx.x != 0u) {
        const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
        while (__atomic_load_n(&rl_emu_thread0_done, __ATOMIC_ACQUIRE) == 0u && std::chrono::steady_clock::now() < end) {
            std::this_thread::yield();
        }
    }
    cudamega_rl_step(fb, obs, weights, 7u, cmd, action, log_prob, (int)threadIdx.x, (int)blockDim.x);
    if (threadIdx.x == 0u) __atomic_store_n(&rl_emu_thread0_done, 1u, __ATOMIC_RELEASE);
}
`

// TestRLBridgeStepHostEmu compiles the source EmitCUDA emits and runs its
// step function under cudahostemu, with thread 0 driven to reach the policy
// before the other threads store the observation. With zero policy weights
// every action has probability 1/8 whatever the observation, unless thread
// 0 reads an observation word no thread has stored yet: obs_l2 starts as
// NaN, so such a read makes every logit NaN and the log probability the
// clamp's log(1e-12). The observation must also match DownsampleFrame.
func TestRLBridgeStepHostEmu(t *testing.T) {
	if _, err := cudahostemu.Compiler(); err != nil {
		t.Skipf("host C++ compiler unavailable: %v", err)
	}
	cfg := RLBridgeConfig{FrameWidth: 320, FrameHeight: 200, ObsWidth: 16, ObsHeight: 10, NumActions: 8, GroupSize: 4, ClipEps: 0.2, LearningRate: 0.05}
	bridge, err := NewRLBridge(cfg)
	if err != nil {
		t.Fatal(err)
	}
	src, err := bridge.EmitCUDA("cudamega_rl_step")
	if err != nil {
		t.Fatal(err)
	}
	fb := make([]byte, cfg.FrameWidth*cfg.FrameHeight)
	for i := range fb {
		fb[i] = byte(i * 7)
	}
	want, err := bridge.DownsampleFrame(fb)
	if err != nil {
		t.Fatal(err)
	}
	res, err := cudahostemu.Run(context.Background(), t.TempDir(), cudahostemu.Program{
		Source: src + rlStepEmuKernel,
		Launch: "eg_emu_launch(dim3(1), dim3(64), 0, rl_step_emu, fb, obs, weights, (DoomTicCmd*)cmd, action, log_prob)",
		Buffers: []cudahostemu.Buffer{
			{Name: "fb", CType: "uint8_t", Data: fb},
			{Name: "obs", CType: "float", Data: cudahostemu.Poison(4 * cfg.ObsDim())},
			{Name: "weights", CType: "float", Data: make([]byte, 4*cfg.NumActions*cfg.ObsDim())},
			{Name: "cmd", CType: "unsigned char", Data: make([]byte, 8)},
			{Name: "action", CType: "int", Data: make([]byte, 4)},
			{Name: "log_prob", CType: "float", Data: make([]byte, 4)},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	obs := leF32(res["obs"])
	for i, w := range want {
		if math.Abs(float64(obs[i]-w)) > 1e-5 {
			t.Errorf("obs[%d] = %g, DownsampleFrame %g", i, obs[i], w)
			break
		}
	}
	lp := leF32(res["log_prob"])[0]
	if want := float32(math.Log(1.0 / 8)); math.Abs(float64(lp-want)) > 1e-5 {
		t.Errorf("log probability %g, want log(1/8) = %g: thread 0 read an observation the other threads had not stored", lp, want)
	}
}
