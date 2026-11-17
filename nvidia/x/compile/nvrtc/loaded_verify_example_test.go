package nvrtc_test

import (
	"context"
	"errors"
	"fmt"
	"os"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
)

func ExampleVerifyLoadedArtifact() {
	schema, err := kernel.NewSchema(kernel.Param{Name: "out", Type: "ptr", IsPointer: true})
	if err != nil {
		fmt.Println("schema error:", err)
		return
	}
	raw := []byte(".version 8.5\n.target sm_90a\n.address_size 64\n.visible .entry rmsnorm(.param .u64 out) { ret; }\n")
	art, err := kernel.NewArtifact(
		kernel.KindPTX,
		raw,
		"rmsnorm",
		schema,
		"sm_90a",
		kernel.WithJIT(kernel.JITOptions{ThreadsPerBlock: 128, MaxRegisters: 64}),
	)
	if err != nil {
		fmt.Println("artifact error:", err)
		return
	}

	report, err := nvrtc.VerifyLoadedArtifact(art, nvrtc.LoadedModuleSummary{
		Kind:       kernel.KindPTX,
		RawImage:   raw,
		EntryPoint: "rmsnorm",
		Target:     "sm_90a",
		Launch: nvrtc.LaunchContract{
			BlockThreads: [3]uint32{128, 1, 1},
			MaxRegisters: 64,
		},
	})
	fmt.Println(err == nil, report.Verified, report.EntryPoint, report.Target)
	// Output:
	// true true rmsnorm sm_90a
}

func ExampleCache_GetAndVerifyLoaded() {
	tmpDir, err := os.MkdirTemp("", "cudacache-verify-*")
	if err != nil {
		fmt.Println("mkdir error:", err)
		return
	}
	defer os.RemoveAll(tmpDir)

	cache, err := nvrtc.New(nvrtc.Config{RootDir: tmpDir})
	if err != nil {
		fmt.Println("cache error:", err)
		return
	}

	schema, err := kernel.NewSchema(kernel.Param{Name: "out", Type: "ptr", IsPointer: true})
	if err != nil {
		fmt.Println("schema error:", err)
		return
	}
	primaryRaw := []byte(".version 8.5\n.target sm_90a\n.address_size 64\n.visible .entry fast_k(.param .u64 out) { ret; }\n")
	primary, err := kernel.NewArtifact(kernel.KindPTX, primaryRaw, "fast_k", schema, "sm_90a")
	if err != nil {
		fmt.Println("primary error:", err)
		return
	}
	fallbackRaw := []byte(".version 8.5\n.target sm_90a\n.address_size 64\n.visible .entry safe_k(.param .u64 out) { ret; }\n")
	fallback, err := kernel.NewArtifact(kernel.KindPTX, fallbackRaw, "safe_k", schema, "sm_90a")
	if err != nil {
		fmt.Println("fallback error:", err)
		return
	}

	ctx := context.Background()
	if err := cache.PutArtifact(ctx, "fast_k_key", primary); err != nil {
		fmt.Println("put error:", err)
		return
	}

	report, err := cache.GetAndVerifyLoaded(ctx, "fast_k_key", nvrtc.LoadedModuleSummary{
		Kind:       kernel.KindPTX,
		RawImage:   []byte("corrupted-image"),
		EntryPoint: "fast_k",
		Target:     "sm_90a",
	}, fallback)
	fmt.Println(errors.Is(err, nvrtc.ErrCorruptArtifact), report.UsedFallback, report.ActiveArtifact.EntryPoint())
	// Output:
	// true true safe_k
}
