package cudamega_test

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudamega"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

// TestStepLoopSourceCompiles compiles the step loop with NVRTC for the
// lane's targets. It has never been launched on a GPU.
func TestStepLoopSourceCompiles(t *testing.T) {
	src := cudamega.StepLoopSource() + `
__device__ unsigned cudamega_step(const unsigned *in, int *tokens) {
    if (threadIdx.x < in[CUDAMEGA_I_OUTPUTS]) tokens[threadIdx.x] = (int)in[CUDAMEGA_I_ROW_BASE] + 1;
    return 0u;
}
`
	for _, arch := range []string{"sm_89", "sm_121a"} {
		cm, err := nvrtcx.Compile(src, nvrtcx.WithName("step_loop.cu"), nvrtcx.WithPhysicalArchTarget(arch),
			nvrtcx.WithStandard("c++17"), nvrtcx.WithNoCache())
		if err != nil && strings.Contains(err.Error(), "cannot open libnvrtc") {
			t.Skipf("no NVRTC on this host: %v", err)
		}
		if err != nil {
			t.Fatalf("%s: %v", arch, err)
		}
		ptx := cm.PTX()
		for _, want := range []string{".entry cudamega_step_loop", "ld.acquire.sys.global.u32", "st.release.sys.global.u32", "%globaltimer"} {
			if !strings.Contains(ptx, want) {
				t.Errorf("%s: PTX lacks %q", arch, want)
			}
		}
	}
}
