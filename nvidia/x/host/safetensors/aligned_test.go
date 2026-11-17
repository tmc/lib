package safetensors

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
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
	tensors := []Tensor{
		{Name: "a", Dtype: BF16, Shape: []int{256}, Data: payload(512, 1)},
		{Name: "b", Dtype: BF16, Shape: []int{3}, Data: payload(6, 2)},
		{Name: "c", Dtype: BF16, Shape: []int{2, 64}, Data: payload(256, 3)},
		{Name: "d", Dtype: F32, Shape: []int{64}, Data: payload(256, 4)},
		{Name: "e", Dtype: F32, Shape: []int{}, Data: payload(4, 5)},
	}
	if err := WriteFile(filepath.Join(dir, "model.safetensors"), tensors, nil); err != nil {
		t.Fatal(err)
	}
	want := make(map[string][]byte)
	for _, tt := range tensors {
		want[tt.Name] = tt.Data
	}
	return want
}

func TestWriteAligned(t *testing.T) {
	for _, align := range []int{8, 256, 4096} {
		src := t.TempDir()
		want := writeStockCheckpoint(t, src)
		sw, err := OpenSharded(src)
		if err != nil {
			t.Fatal(err)
		}
		var buf bytes.Buffer
		err = WriteAligned(&buf, sw, map[string]string{"format": "pt"}, align)
		sw.Close()
		if err != nil {
			t.Fatal(err)
		}
		// View checks the data is contiguous and fully covered.
		m, err := View(buf.Bytes())
		if err != nil {
			t.Fatalf("align %d: output is not valid safetensors: %v", align, err)
		}
		if m.Metadata["format"] != "pt" {
			t.Errorf("align %d: metadata = %v", align, m.Metadata)
		}
		if got := m.DataOffset(); got%int64(align) != 0 {
			t.Errorf("align %d: data section at %d", align, got)
		}
		for name, data := range want {
			got, err := m.TensorBytes(name)
			if err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(got, data) {
				t.Errorf("align %d: %s bytes changed", align, name)
			}
			info, _ := m.Info(name)
			if off := m.DataOffset() + info.Offset; len(data)%align == 0 && off%int64(align) != 0 {
				t.Errorf("align %d: %s (%d bytes) at offset %d", align, name, len(data), off)
			}
		}
	}
}

func TestWriteAlignedStockIsMisaligned(t *testing.T) {
	// The control: the stock layout leaves c off a 256-byte boundary, so
	// TestWriteAligned is not passing on an already aligned input.
	src := t.TempDir()
	writeStockCheckpoint(t, src)
	m, err := Map(filepath.Join(src, "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	info, _ := m.Info("c")
	if off := m.DataOffset() + info.Offset; off%256 == 0 {
		t.Fatalf("stock tensor c is 256-byte aligned at %d; the fixture no longer exercises packing", off)
	}
}

func TestWriteAlignedRejectsAlignment(t *testing.T) {
	for _, align := range []int{-8, 0, 4, 12} {
		if err := WriteAligned(new(bytes.Buffer), &Sharded{}, nil, align); err == nil {
			t.Errorf("alignment %d accepted", align)
		}
	}
}

func TestEncodeHeader(t *testing.T) {
	infos := []TensorInfo{
		{Name: "w", Dtype: BF16, Shape: []int{2, 3}, Offset: 0, Size: 12},
		{Name: "b", Dtype: F32, Shape: []int{3}, Offset: 12, Size: 12},
	}
	for _, align := range []int{8, 64, 4096} {
		h, err := EncodeHeader(infos, map[string]string{"format": "pt"}, align)
		if err != nil {
			t.Fatal(err)
		}
		if len(h)%align != 0 {
			t.Errorf("align %d: header is %d bytes", align, len(h))
		}
		f, err := NewFile(bytes.NewReader(append(h, make([]byte, 24)...)), int64(len(h)+24))
		if err != nil {
			t.Fatalf("align %d: %v", align, err)
		}
		if f.DataOffset() != int64(len(h)) {
			t.Errorf("align %d: DataOffset = %d, want %d", align, f.DataOffset(), len(h))
		}
		for _, want := range infos {
			got, ok := f.Info(want.Name)
			if !ok || got.Offset != want.Offset || got.Size != want.Size || got.Dtype != want.Dtype {
				t.Errorf("align %d: Info(%s) = %+v, want %+v", align, want.Name, got, want)
			}
		}
	}
}

func TestEncodeHeaderRejects(t *testing.T) {
	w := TensorInfo{Name: "w", Dtype: F32, Shape: []int{2}, Offset: 0, Size: 8}
	b := TensorInfo{Name: "b", Dtype: F32, Shape: []int{1}, Offset: 8, Size: 4}
	with := func(t TensorInfo, f func(*TensorInfo)) TensorInfo { f(&t); return t }
	tests := []struct {
		name    string
		tensors []TensorInfo
		align   int
		want    string
	}{
		{"gap", []TensorInfo{w, with(b, func(t *TensorInfo) { t.Offset = 12 })}, 8, "not contiguous"},
		{"overlap", []TensorInfo{w, with(b, func(t *TensorInfo) { t.Offset = 4 })}, 8, "not contiguous"},
		{"first not at zero", []TensorInfo{with(w, func(t *TensorInfo) { t.Offset = 8 })}, 8, "not contiguous"},
		{"size", []TensorInfo{with(w, func(t *TensorInfo) { t.Size = 4 })}, 8, "data bytes"},
		{"dtype", []TensorInfo{with(w, func(t *TensorInfo) { t.Dtype = "f32" })}, 8, "unknown dtype"},
		{"duplicate", []TensorInfo{w, with(w, func(t *TensorInfo) { t.Offset = 8 })}, 8, "duplicate"},
		{"reserved", []TensorInfo{with(w, func(t *TensorInfo) { t.Name = metadataKey })}, 8, "reserved"},
		{"empty name", []TensorInfo{with(w, func(t *TensorInfo) { t.Name = "" })}, 8, "empty name"},
		{"alignment", []TensorInfo{w}, 12, "alignment"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := EncodeHeader(tt.tensors, nil, tt.align)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("EncodeHeader error = %v, want %q", err, tt.want)
			}
		})
	}
}

func TestMapped(t *testing.T) {
	dir := t.TempDir()
	want := writeStockCheckpoint(t, dir)
	name := filepath.Join(dir, "model.safetensors")
	data, err := os.ReadFile(name)
	if err != nil {
		t.Fatal(err)
	}
	view, err := View(data)
	if err != nil {
		t.Fatal(err)
	}
	mapped, err := Map(name)
	if err != nil {
		t.Fatal(err)
	}
	for _, m := range []*Mapped{view, mapped} {
		for name, w := range want {
			got, err := m.TensorBytes(name)
			if err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(got, w) || cap(got) != len(got) {
				t.Errorf("TensorBytes(%s) = %d bytes cap %d, want %d bytes", name, len(got), cap(got), len(w))
			}
		}
		if _, err := m.TensorBytes("missing"); err == nil {
			t.Error("TensorBytes of a missing tensor succeeded")
		}
	}
	// The view aliases data rather than copying it.
	got, _ := view.TensorBytes("e")
	if &got[0] != &data[view.DataOffset()+view.Tensors[len(view.Tensors)-1].Offset] {
		t.Error("View copied the file")
	}
	for _, m := range []*Mapped{view, mapped} {
		if err := m.Close(); err != nil {
			t.Fatal(err)
		}
		if err := m.Close(); err != nil {
			t.Fatalf("second Close: %v", err)
		}
		if _, err := m.TensorBytes("a"); err == nil {
			t.Error("TensorBytes after Close succeeded")
		}
	}
	if _, err := Map(filepath.Join(dir, "missing.safetensors")); err == nil {
		t.Error("Map of a missing file succeeded")
	}
	bad := filepath.Join(dir, "bad.safetensors")
	if err := os.WriteFile(bad, file(`{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}`, 4), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := Map(bad); err == nil || !strings.Contains(err.Error(), "bad.safetensors") {
		t.Errorf("Map of an invalid file: %v, want an error naming it", err)
	}
}
