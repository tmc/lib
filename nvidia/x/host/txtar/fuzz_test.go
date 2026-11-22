package txtar

import (
	"bytes"
	"strings"
	"testing"
)

func FuzzParse(f *testing.F) {
	f.Add([]byte("# archive\n-- kernel.cu --\nx\n-- empty --\n"))
	f.Add([]byte("-- a --\r\nmissing newline"))
	f.Fuzz(func(t *testing.T, data []byte) {
		formatted := Format(Parse(data))
		if second := Format(Parse(formatted)); !bytes.Equal(formatted, second) {
			t.Fatalf("canonical format does not round-trip: %q -> %q", formatted, second)
		}
	})
}

func BenchmarkArchive(b *testing.B) {
	archive := &Archive{Files: []File{{Name: "kernel.cu", Data: []byte(strings.Repeat("int x;\n", 256))}}}
	wire := Format(archive)
	vfs, err := NewVFS(archive, nil)
	if err != nil {
		b.Fatal(err)
	}
	b.Run("Parse", func(b *testing.B) {
		for b.Loop() {
			Parse(wire)
		}
	})
	b.Run("Format", func(b *testing.B) {
		for b.Loop() {
			Format(archive)
		}
	})
	b.Run("Snapshot", func(b *testing.B) {
		for b.Loop() {
			vfs.Snapshot("")
		}
	})
}
