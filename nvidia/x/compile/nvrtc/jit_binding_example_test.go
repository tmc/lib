package nvrtc_test

import (
	"context"
	"fmt"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"

	"os"
)

func ExampleCacheCompilerIdentity_jitOptions() {
	dir, err := os.MkdirTemp("", "jit-example-")
	if err != nil {
		panic(err)
	}
	defer os.RemoveAll(dir)
	c, err := nvrtc.New(nvrtc.Config{RootDir: dir})
	if err != nil {
		panic(err)
	}
	jit := kernel.JITOptions{OptLevelSet: true}
	id := nvrtc.CacheCompilerIdentity{TargetArch: "compute_80", OutputKind: nvrtc.OutputPTX, JITOptions: jit}
	// Hand-authored bytes demonstrate storage, not compilation or execution.
	art, err := kernel.NewArtifact(kernel.KindPTX, []byte("descriptor fixture"), "k", kernel.Schema{}, id.TargetArch, kernel.WithJIT(jit))
	if err != nil {
		panic(err)
	}
	a := nvrtc.NewNVRTCAdapter(c)
	err = a.Store(context.Background(), "fixture-source", id, art)
	fmt.Println(err)
	got, hit, err := a.Lookup(context.Background(), "fixture-source", id)
	fmt.Println(hit, got.JITOptions().OptLevelSet, err)
	// Output:
	// <nil>
	// true true <nil>
}
