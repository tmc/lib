package cudacache_test

import (
	"context"
	"errors"
	"fmt"
	"os"

	"github.com/tmc/lib/nvidia/x/cudacache"
	"github.com/tmc/lib/nvidia/x/cudakernel"
)

func ExampleVerifyLoadedArtifact() {
	schema, err := cudakernel.NewSchema(cudakernel.Param{Name: "out", Type: "ptr", IsPointer: true})
	if err != nil {
		fmt.Println("schema error:", err)
		return
	}
	raw := []byte(".version 8.5\n.target sm_90a\n.address_size 64\n.visible .entry rmsnorm(.param .u64 out) { ret; }\n")
	art, err := cudakernel.NewArtifact(
		cudakernel.KindPTX,
		raw,
		"rmsnorm",
		schema,
		"sm_90a",
		cudakernel.WithJIT(cudakernel.JITOptions{ThreadsPerBlock: 128, MaxRegisters: 64}),
	)
	if err != nil {
		fmt.Println("artifact error:", err)
		return
	}

	report, err := cudacache.VerifyLoadedArtifact(art, cudacache.LoadedModuleSummary{
		Kind:       cudakernel.KindPTX,
		RawImage:   raw,
		EntryPoint: "rmsnorm",
		Target:     "sm_90a",
		Launch: cudacache.LaunchContract{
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

	cache, err := cudacache.New(cudacache.Config{RootDir: tmpDir})
	if err != nil {
		fmt.Println("cache error:", err)
		return
	}

	schema, err := cudakernel.NewSchema(cudakernel.Param{Name: "out", Type: "ptr", IsPointer: true})
	if err != nil {
		fmt.Println("schema error:", err)
		return
	}
	primaryRaw := []byte(".version 8.5\n.target sm_90a\n.address_size 64\n.visible .entry fast_k(.param .u64 out) { ret; }\n")
	primary, err := cudakernel.NewArtifact(cudakernel.KindPTX, primaryRaw, "fast_k", schema, "sm_90a")
	if err != nil {
		fmt.Println("primary error:", err)
		return
	}
	fallbackRaw := []byte(".version 8.5\n.target sm_90a\n.address_size 64\n.visible .entry safe_k(.param .u64 out) { ret; }\n")
	fallback, err := cudakernel.NewArtifact(cudakernel.KindPTX, fallbackRaw, "safe_k", schema, "sm_90a")
	if err != nil {
		fmt.Println("fallback error:", err)
		return
	}

	ctx := context.Background()
	if err := cache.PutArtifact(ctx, "fast_k_key", primary); err != nil {
		fmt.Println("put error:", err)
		return
	}

	report, err := cache.GetAndVerifyLoaded(ctx, "fast_k_key", cudacache.LoadedModuleSummary{
		Kind:       cudakernel.KindPTX,
		RawImage:   []byte("corrupted-image"),
		EntryPoint: "fast_k",
		Target:     "sm_90a",
	}, fallback)
	fmt.Println(errors.Is(err, cudacache.ErrCorruptArtifact), report.UsedFallback, report.ActiveArtifact.EntryPoint())
	// Output:
	// true true safe_k
}
