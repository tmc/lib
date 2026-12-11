package sys_test

import (
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/sys"
)

func TestLookCUDATool(t *testing.T) {
	dir := t.TempDir()
	fake := filepath.Join(dir, "fake-nvcc")
	if err := os.WriteFile(fake, []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
		t.Fatal(err)
	}

	got, err := sys.LookCUDATool("nvcc", fake)
	if err != nil {
		t.Fatalf("LookCUDATool explicit = %v", err)
	}
	if got != fake {
		t.Errorf("LookCUDATool explicit = %q, want %q", got, fake)
	}

	_, err = sys.LookCUDATool("nvcc", filepath.Join(dir, "missing-tool"))
	if !errors.Is(err, sys.ErrToolNotFound) {
		t.Errorf("LookCUDATool missing explicit err = %v, want wrapping ErrToolNotFound", err)
	}

	_, err = sys.LookCUDATool("", "")
	if !errors.Is(err, sys.ErrToolNotFound) {
		t.Errorf("LookCUDATool empty err = %v, want wrapping ErrToolNotFound", err)
	}

	// Verify PATH fallback for a tool not in toolkit roots.
	t.Setenv("PATH", dir)
	got, err = sys.LookCUDATool("fake-nvcc", "")
	if err != nil {
		t.Fatalf("LookCUDATool PATH fallback = %v", err)
	}
	if got != fake {
		t.Errorf("LookCUDATool PATH fallback = %q, want %q", got, fake)
	}
}
