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

	outDir1 := t.TempDir()
	outDir2 := t.TempDir()
	targets := []string{"SM90", "SM100", "SM120"}
	if err := run(cacheDir, outDir1, targets); err != nil {
		t.Fatalf("run generator (pass 1): %v", err)
	}
	if err := run(cacheDir, outDir2, []string{"SM120"}); err != nil {
		t.Fatalf("run generator (pass 2): %v", err)
	}

	parentDir := filepath.Join("..", "..")
	for _, sm := range []string{"isa_sm90.gen.go", "isa_sm100.gen.go", "isa_sm120.gen.go"} {
		got, err := os.ReadFile(filepath.Join(outDir1, sm))
		if err != nil {
			t.Fatalf("read generated %s: %v", sm, err)
		}
		if sm == "isa_sm120.gen.go" {
			got2, err := os.ReadFile(filepath.Join(outDir2, sm))
			if err != nil {
				t.Fatalf("read generated %s (pass 2): %v", sm, err)
			}
			if !bytes.Equal(got, got2) {
				t.Fatalf("%s is not deterministic across runs (%d vs %d bytes)", sm, len(got), len(got2))
			}
		}
		if bytes.Contains(got, []byte("//go:build")) {
			t.Errorf("%s unexpectedly contains a //go:build directive", sm)
		}
		want, err := os.ReadFile(filepath.Join(parentDir, sm))
		if os.IsNotExist(err) {
			continue
		}
		if err != nil {
			t.Fatalf("read local %s: %v", sm, err)
		}
		if !bytes.Equal(got, want) {
			t.Errorf("%s differs from local file (%d vs %d bytes); re-run go generate -run gensasstables ./x/isa/sass", sm, len(got), len(want))
		}
	}
}
