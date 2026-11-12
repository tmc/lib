package filemap

import (
	"bytes"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func writeFile(t *testing.T, data []byte) string {
	t.Helper()
	name := filepath.Join(t.TempDir(), "f")
	if err := os.WriteFile(name, data, 0o644); err != nil {
		t.Fatal(err)
	}
	return name
}

func TestOpen(t *testing.T) {
	want := []byte("0123456789abcdef")
	f, err := Open(writeFile(t, want))
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(f.Bytes(), want) || f.Len() != len(want) {
		t.Fatalf("Bytes = %q, Len = %d, want %q", f.Bytes(), f.Len(), want)
	}
	if mapped := runtime.GOOS == "linux" || runtime.GOOS == "darwin"; f.Mapped() != mapped {
		t.Errorf("Mapped = %v, want %v on %s", f.Mapped(), mapped, runtime.GOOS)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
	if f.Bytes() != nil || f.Len() != 0 {
		t.Fatal("Bytes or Len survive Close")
	}
	if _, err := f.ReadAt(make([]byte, 1), 0); err == nil {
		t.Fatal("ReadAt after Close succeeded")
	}
}

func TestOpenRejects(t *testing.T) {
	dir := t.TempDir()
	tests := []struct {
		name string
		path string
		want string
	}{
		{"missing", filepath.Join(dir, "missing"), "missing"},
		{"directory", dir, "is a directory"},
		{"empty", writeFile(t, nil), "is empty"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f, err := Open(tt.path)
			if err == nil {
				f.Close()
			}
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("Open error = %v, want %q", err, tt.want)
			}
		})
	}
}

// TestReadAt checks ReadAt against bytes.Reader, which implements the
// io.ReaderAt contract exactly.
func TestReadAt(t *testing.T) {
	want := []byte("the quick brown fox")
	f, err := Open(writeFile(t, want))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	ref := bytes.NewReader(want)
	for off := int64(-1); off <= int64(len(want))+1; off++ {
		for _, n := range []int{0, 1, 4, len(want), len(want) + 3} {
			got, wantBuf := make([]byte, n), make([]byte, n)
			gn, gerr := f.ReadAt(got, off)
			wn, werr := ref.ReadAt(wantBuf, off)
			if gn != wn || (gerr == nil) != (werr == nil) || (werr == io.EOF) != (gerr == io.EOF) || !bytes.Equal(got[:gn], wantBuf[:wn]) {
				t.Errorf("ReadAt(%d bytes, %d) = %d, %v; bytes.Reader = %d, %v", n, off, gn, gerr, wn, werr)
			}
		}
	}
}
