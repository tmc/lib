package replayartifact

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestRetainedArtifact(t *testing.T) {
	dir := t.TempDir()
	ref, err := Write(dir, "case.cubin", []byte("executed image"))
	if err != nil {
		t.Fatal(err)
	}
	serialized, err := json.Marshal(ref)
	if err != nil {
		t.Fatal(err)
	}
	var saved Ref
	if err := json.Unmarshal(serialized, &saved); err != nil {
		t.Fatal(err)
	}
	if b, err := Read(dir, saved); err != nil || string(b) != "executed image" {
		t.Fatalf("replay: %q, %v", b, err)
	}
	if _, err := Write(dir, "case.cubin", []byte("replacement")); err == nil {
		t.Fatal("overwrote evidence")
	}
	if err := os.WriteFile(filepath.Join(dir, saved.File), []byte("tampered image"), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := Read(dir, saved); err == nil || !strings.Contains(err.Error(), "digest mismatch") {
		t.Fatalf("tampered replay: %v", err)
	}
	if _, err := Read(dir, Ref{File: "../case.cubin", SHA256: ref.SHA256}); err == nil {
		t.Fatal("accepted artifact outside case directory")
	}
	if err := os.Symlink(saved.File, filepath.Join(dir, "symlink")); err != nil {
		t.Fatal(err)
	}
	if _, err := Read(dir, Ref{File: "symlink", SHA256: ref.SHA256}); err == nil {
		t.Fatal("accepted symlink")
	}
}
