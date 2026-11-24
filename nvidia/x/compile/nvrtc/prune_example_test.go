package nvrtc_test

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"time"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
)

func ExampleCache_Prune() {
	dir, err := os.MkdirTemp("", "nvrtc-prune-example-*")
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	defer os.RemoveAll(dir)

	cache, err := nvrtc.New(nvrtc.Config{RootDir: dir})
	if err != nil {
		fmt.Println("error:", err)
		return
	}

	schema, err := kernel.NewSchema(kernel.Param{Name: "out", Type: "ptr", IsPointer: true})
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	ctx := context.Background()
	base := time.Date(2026, 11, 24, 12, 0, 0, 0, time.UTC)

	for i, key := range []string{"old-key", "new-key"} {
		art, err := kernel.NewArtifact(
			kernel.KindPTX,
			[]byte(".version 8.0\n.target sm_121a\n.address_size 64\n.entry k(.param .u64 p) { ret; }\n"),
			"k",
			schema,
			"sm_121a",
		)
		if err != nil {
			fmt.Println("error:", err)
			return
		}
		if err := cache.PutArtifact(ctx, key, art); err != nil {
			fmt.Println("error:", err)
			return
		}
		ts := base.Add(time.Duration(i) * time.Minute)
		_ = os.Chtimes(filepath.Join(dir, "artifacts", key+".artifact"), ts, ts)
	}

	stats, err := cache.Prune(ctx, nvrtc.EvictPolicy{MaxCount: 1})
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("removed=%d\n", stats.RemovedEntries)
	// Output:
	// removed=1
}
