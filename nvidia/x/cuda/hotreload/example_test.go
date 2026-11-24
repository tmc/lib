package hotreload_test

import (
	"fmt"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda/hotreload"
)

func Example() {
	src := `extern "C" __global__ void saxpy(float* out, int n) {}`
	digest, err := hotreload.ValidateSource(src, hotreload.CompileOptions{
		Flags: []string{"--std=c++20", "--gpu-architecture=sm_103a"},
	})
	if err != nil {
		panic(err)
	}

	sess := hotreload.NewSessionWithRunID("demo-run", "GPU (sm_103a)", 1024)
	g := sess.BeginAttempt(digest)
	g.Status = hotreload.StatusOK
	g.Swap = "capture"
	g.ParityPassed = true
	g.P50US = hotreload.Float64Ptr(12.5)
	g.GBs = hotreload.Float64Ptr(1600)
	g.Timings.CompileNS = hotreload.DurationPtr(18 * time.Millisecond)

	snap := sess.Record(g, []hotreload.Pane{{Name: "C++", Text: src}})
	fmt.Printf("run=%s serving=%d eligible=%v\n", snap.RunID, snap.ServingGenerationID, snap.Current.Eligible)
	// Output:
	// run=demo-run serving=1 eligible=true
}

func ExampleNeedsRecapture() {
	prev := hotreload.LaunchConfig{
		GridDim:    [3]uint32{64, 1, 1},
		BlockDim:   [3]uint32{256, 1, 1},
		ParamSizes: []uint{8, 8, 4},
	}
	next := prev
	next.GridDim[0] = 128

	recapture, reason := hotreload.NeedsRecapture(prev, next)
	fmt.Printf("recapture=%v reason=%s\n", recapture, reason)
	// Output:
	// recapture=true reason=grid dim changed
}

func ExampleComputeLineDiff() {
	diff := hotreload.ComputeLineDiff("a\nb\nc\n", "a\nB\nc\n")
	fmt.Print(diff)
	// Output:
	//   a
	// - b
	// + B
	//   c
}
