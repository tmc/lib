package main

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/examples/internal/pdcost"
)

func TestFailedModelWritePreservesExistingOutput(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "model.json")
	if err := os.WriteFile(path, []byte("original"), 0644); err != nil {
		t.Fatal(err)
	}
	if err := writeModel(path, nil); err == nil {
		t.Fatal("invalid model was written")
	}
	data, err := os.ReadFile(path)
	if err != nil || string(data) != "original" {
		t.Fatalf("existing output lost: %q %v", data, err)
	}
	entries, err := os.ReadDir(dir)
	if err != nil || len(entries) != 1 {
		t.Fatalf("temporary output leaked: %v %v", entries, err)
	}
	model := &pdcost.Model{Provenance: pdcost.Provenance{Sources: []pdcost.Source{{Path: path}}}}
	if err := writeModel(path, model); err == nil {
		t.Fatal("fit source overwrite allowed")
	}
}
