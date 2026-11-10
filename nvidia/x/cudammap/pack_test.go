package cudammap_test

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudammap"
	"github.com/tmc/lib/nvidia/x/safetensors"
)

// writeStockCheckpoint writes a checkpoint laid out as Hugging Face writes
// one: tensors contiguous after a header padded only to 8 bytes.
func writeStockCheckpoint(t testing.TB, dir string) map[string][]byte {
	t.Helper()
	payload := func(n int, seed byte) []byte {
		b := make([]byte, n)
		for i := range b {
			b[i] = seed + byte(i*7)
		}
		return b
	}
	tensors := []safetensors.Tensor{
		{Name: "a", Dtype: "BF16", Shape: []int{256}, Data: payload(512, 1)},
		{Name: "b", Dtype: "BF16", Shape: []int{3}, Data: payload(6, 2)},
		{Name: "c", Dtype: "BF16", Shape: []int{2, 64}, Data: payload(256, 3)},
		{Name: "d", Dtype: "F32", Shape: []int{64}, Data: payload(256, 4)},
		{Name: "e", Dtype: "F32", Shape: []int{}, Data: payload(4, 5)},
	}
	if err := safetensors.WriteFile(filepath.Join(dir, "model.safetensors"), tensors, nil); err != nil {
		t.Fatal(err)
	}
	want := make(map[string][]byte)
	for _, tt := range tensors {
		want[tt.Name] = tt.Data
	}
	return want
}

func TestWriteAlignedSafetensors(t *testing.T) {
	for _, align := range []int{8, 256, 4096} {
		src := t.TempDir()
		want := writeStockCheckpoint(t, src)
		sw, err := safetensors.OpenSharded(src)
		if err != nil {
			t.Fatal(err)
		}
		var buf bytes.Buffer
		err = cudammap.WriteAlignedSafetensors(&buf, sw, map[string]string{"format": "pt"}, align)
		sw.Close()
		if err != nil {
			t.Fatal(err)
		}
		path := filepath.Join(t.TempDir(), "model.safetensors")
		if err := os.WriteFile(path, buf.Bytes(), 0o600); err != nil {
			t.Fatal(err)
		}
		// The strict reader checks the data is contiguous and fully covered.
		f, err := safetensors.Open(path)
		if err != nil {
			t.Fatalf("align %d: output is not valid safetensors: %v", align, err)
		}
		if f.Metadata["format"] != "pt" {
			t.Errorf("align %d: metadata = %v", align, f.Metadata)
		}
		f.Close()
		mf, err := cudammap.MapReadOnly(path)
		if err != nil {
			t.Fatal(err)
		}
		if got := mf.Layout().DataSectionOffset; got%int64(align) != 0 {
			t.Errorf("align %d: data section at %d", align, got)
		}
		for name, data := range want {
			got, span, err := mf.TensorBytes(name)
			if err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(got, data) {
				t.Errorf("align %d: %s bytes changed", align, name)
			}
			if len(data)%align == 0 && span.FileOffset%int64(align) != 0 {
				t.Errorf("align %d: %s (%d bytes) at offset %d", align, name, len(data), span.FileOffset)
			}
		}
		mf.Close()
	}
}

func TestWriteAlignedSafetensorsStockIsMisaligned(t *testing.T) {
	// The control: the stock layout leaves c and d off a 256-byte boundary,
	// so the alignment test above is not passing on an already aligned input.
	src := t.TempDir()
	writeStockCheckpoint(t, src)
	mf, err := cudammap.MapReadOnly(filepath.Join(src, "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	defer mf.Close()
	_, span, err := mf.TensorBytes("c")
	if err != nil {
		t.Fatal(err)
	}
	if span.FileOffset%256 == 0 {
		t.Fatalf("stock tensor c is 256-byte aligned at %d; the fixture no longer exercises packing", span.FileOffset)
	}
}

func TestWriteAlignedSafetensorsRejectsAlignment(t *testing.T) {
	if err := cudammap.WriteAlignedSafetensors(new(bytes.Buffer), &safetensors.Sharded{}, nil, 0); err == nil {
		t.Fatal("zero alignment accepted")
	}
}
