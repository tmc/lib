package nvrtc_test

import (
	"context"
	"fmt"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
)

func ExampleCompilerCacheKey() {
	id := nvrtc.CacheCompilerIdentity{
		NVRTCVersion: "12.8",
		DriverSONAME: "libcuda.so.1",
		TargetArch:   "sm_121a",
		Flags:        []string{"--std=c++20", "--extra-device-vectorization"},
		OutputKind:   nvrtc.OutputCUBIN,
	}

	key := nvrtc.CompilerCacheKey("kernel_source_hash_1234", id)
	fmt.Println(len(key))
	// Output:
	// 64
}

func ExampleCache() {
	tmpDir := "/tmp/cudacache-example"
	cache, err := nvrtc.New(nvrtc.Config{RootDir: tmpDir})
	if err != nil {
		fmt.Printf("err: %v\n", err)
		return
	}

	schema, _ := kernel.NewSchema(kernel.Param{Name: "out", Type: "ptr", IsPointer: true})
	art, err := kernel.NewArtifact(
		kernel.KindPTX,
		[]byte(".version 8.0\n.target sm_121a\n.address_size 64\n.entry k(.param .u64 p) { ret; }\n"),
		"k",
		schema,
		"sm_121a",
	)
	if err != nil {
		fmt.Printf("err: %v\n", err)
		return
	}

	ctx := context.Background()
	key := "example-key"
	if err := cache.PutArtifact(ctx, key, art); err != nil {
		fmt.Printf("err: %v\n", err)
		return
	}

	retrieved, err := cache.GetArtifact(ctx, key)
	if err != nil {
		fmt.Printf("err: %v\n", err)
		return
	}

	fmt.Println(retrieved.EntryPoint())
	// Output:
	// k
}
