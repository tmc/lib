package artifact_test

import (
	"fmt"
	"os"
	"path/filepath"
	"time"

	"github.com/tmc/lib/nvidia/x/compile/artifact"
)

func ExampleBuildManifest() {
	dir, err := os.MkdirTemp("", "artifact-example-*")
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	defer os.RemoveAll(dir)

	if err := os.WriteFile(filepath.Join(dir, "kernel.ptx"), []byte("xyz"), 0o644); err != nil {
		fmt.Println("error:", err)
		return
	}

	m, artifactID, err := artifact.BuildManifest(dir, artifact.KindTritonCache, 4)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("files=%d chunks=%d crc32c=%s id_len=%d\n", len(m.Files), len(m.Chunks), m.Files[0].CRC32C, len(artifactID))
	// Output:
	// files=1 chunks=1 crc32c=25236885 id_len=64
}

func ExampleChunkLeasePool() {
	now := time.Date(2026, 11, 24, 12, 0, 0, 0, time.UTC)
	pool, err := artifact.NewChunkLeasePool(2, 30*time.Second, func() time.Time { return now })
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	chunk := artifact.ChunkEntry{ChunkIndex: 0, Length: 1024, CRC32C: "00000000"}
	lease, err := pool.Acquire("artifact-1", chunk)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("active=%d slot=%d\n", pool.Active(), lease.Slot)
	if _, err := pool.Release(lease.LeaseID); err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("active=%d\n", pool.Active())
	// Output:
	// active=1 slot=0
	// active=0
}

func ExampleSettleGate() {
	dir, err := os.MkdirTemp("", "artifact-settle-example-*")
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	defer os.RemoveAll(dir)

	if err := os.WriteFile(filepath.Join(dir, "cache.bin"), []byte("data"), 0o644); err != nil {
		fmt.Println("error:", err)
		return
	}

	now := time.Date(2026, 11, 24, 12, 0, 0, 0, time.UTC)
	gate := artifact.NewSettleGate(
		[]artifact.CacheRoot{{Name: "primary", SourceRoot: dir}},
		func() bool { return true },
		5*time.Second,
		func() time.Time { return now },
	)
	first := gate.Ready()
	now = now.Add(5 * time.Second)
	second := gate.Ready()
	fmt.Printf("first=%v second=%v\n", first, second)
	// Output:
	// first=false second=true
}
