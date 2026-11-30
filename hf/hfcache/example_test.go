package hfcache_test

import (
	"fmt"
	"log"
	"os"
	"path/filepath"

	"github.com/tmc/lib/hf/hfcache"
)

func Example() {
	// Lay out a hub cache the way huggingface_hub does.
	cache, err := os.MkdirTemp("", "hub")
	if err != nil {
		log.Fatal(err)
	}
	defer os.RemoveAll(cache)
	repo := filepath.Join(cache, "models--org--tiny")
	snapshot := filepath.Join(repo, "snapshots", "0123abcd")
	if err := os.MkdirAll(snapshot, 0o755); err != nil {
		log.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(repo, "refs"), 0o755); err != nil {
		log.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(repo, "refs", "main"), []byte("0123abcd"), 0o644); err != nil {
		log.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(snapshot, "model.safetensors"), nil, 0o644); err != nil {
		log.Fatal(err)
	}

	mf, err := hfcache.ResolveIn(cache, "org/tiny")
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(filepath.Base(mf.SnapshotDir), filepath.Base(mf.WeightsPaths[0]))
	// Output: 0123abcd model.safetensors
}
