package mmap

import (
	"encoding/binary"
	"errors"
	"os"
	"path/filepath"
	"testing"
)

func TestCloseKeepsMappingWhenUnregisterFails(t *testing.T) {
	header := `{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}`
	raw := make([]byte, 8+len(header)+4)
	binary.LittleEndian.PutUint64(raw[:8], uint64(len(header)))
	copy(raw[8:], header)
	p := filepath.Join(t.TempDir(), "weights.safetensors")
	if err := os.WriteFile(p, raw, 0o600); err != nil {
		t.Fatal(err)
	}
	mf, err := MapReadOnly(p)
	if err != nil {
		t.Fatal(err)
	}
	fail := errors.New("unregister failed")
	mf.unregister = func() error { return fail }
	if err := mf.Close(); !errors.Is(err, fail) {
		t.Fatalf("Close err = %v, want %v", err, fail)
	}
	if mf.closed || mf.fm == nil || mf.data == nil {
		t.Fatal("host mapping released although unregister failed")
	}
	_ = mf.data[0] // must still be mapped
	mf.unregister = func() error { return nil }
	if err := mf.Close(); err != nil {
		t.Fatalf("retry Close: %v", err)
	}
	if !mf.closed || mf.fm != nil {
		t.Fatal("retry did not release mapping")
	}
}
