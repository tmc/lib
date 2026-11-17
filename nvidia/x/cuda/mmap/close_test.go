package mmap_test

import (
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda/mmap"
)

func TestCloseNilZeroAndRepeat(t *testing.T) {
	var nilFile *mmap.MappedFile
	if err := nilFile.Close(); err != nil {
		t.Fatalf("nil MappedFile.Close: %v", err)
	}
	var zeroFile mmap.MappedFile
	if err := zeroFile.Close(); err != nil {
		t.Fatalf("zero MappedFile.Close: %v", err)
	}

	header := `{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}`
	raw := make([]byte, 8+len(header)+4)
	binary.LittleEndian.PutUint64(raw[:8], uint64(len(header)))
	copy(raw[8:], header)
	p := filepath.Join(t.TempDir(), "weights.safetensors")
	if err := os.WriteFile(p, raw, 0o600); err != nil {
		t.Fatal(err)
	}
	mf, err := mmap.MapReadOnly(p)
	if err != nil {
		t.Fatalf("MapReadOnly: %v", err)
	}
	for i := range 2 {
		if err := mf.Close(); err != nil {
			t.Fatalf("MappedFile.Close #%d: %v", i+1, err)
		}
	}

	var nilMem *mmap.Memory
	if err := nilMem.Close(); err != nil {
		t.Fatalf("nil Memory.Close: %v", err)
	}
	var zeroMem mmap.Memory
	if err := zeroMem.Close(); err != nil {
		t.Fatalf("zero Memory.Close: %v", err)
	}
}
