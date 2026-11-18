package main

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"
)

func TestGeneratorReproducible(t *testing.T) {
	cacheDir := os.Getenv("SASSGEN_CACHE")
	if cacheDir == "" {
		home, err := os.UserHomeDir()
		if err != nil {
			t.Skip("no home directory")
		}
		cacheDir = filepath.Join(home, "go", "src", "github.com", "tmc", "sassgen", "cache", "13.5")
	}
	if _, err := os.Stat(filepath.Join(cacheDir, "manifest.json")); err != nil {
		t.Skipf("local sassgen cache not present at %s (expected on CI)", cacheDir)
	}

	outDir := t.TempDir()
	targets := []string{"SM90", "SM100", "SM120"}
	if err := run(cacheDir, outDir, targets); err != nil {
		t.Fatalf("run generator: %v", err)
	}

	parentDir := filepath.Join("..", "..")
	for _, sm := range []string{"isa_sm90.gen.go", "isa_sm100.gen.go", "isa_sm120.gen.go"} {
		got, err := os.ReadFile(filepath.Join(outDir, sm))
		if err != nil {
			t.Fatalf("read generated %s: %v", sm, err)
		}
		want, err := os.ReadFile(filepath.Join(parentDir, sm))
		if os.IsNotExist(err) {
			t.Skipf("%s excluded from release tree", sm)
		}
		if err != nil {
			t.Fatalf("read committed %s: %v", sm, err)
		}
		if !bytes.Equal(got, want) {
			t.Errorf("%s differs from committed file (%d vs %d bytes); re-run go generate ./nvidia/x/isa/sass", sm, len(got), len(want))
		}
	}
}
