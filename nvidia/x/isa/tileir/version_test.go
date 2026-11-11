package tileir_test

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

func TestVersion(t *testing.T) {
	dir := t.TempDir()
	for _, tt := range []struct {
		name, script string
		want         string // "" for an error
	}{
		{"one line", "echo 'tileiras release 13.5'", "tileiras release 13.5"},
		{"leading blank", "echo; echo '  tileiras 13.5  '; echo more", "tileiras 13.5"},
		{"release line", "echo 'tileiras: NVIDIA (R) Cuda Tile IR optimizing assembler'; echo 'Built on Mon'; echo 'Cuda compilation tools, release 13.5, V13.5.37'; echo Build", "Cuda compilation tools, release 13.5, V13.5.37"},
		{"stderr", "echo 'tileiras 13.5' >&2", "tileiras 13.5"},
		{"nothing", "true", ""},
		{"fails", "exit 3", ""},
	} {
		t.Run(tt.name, func(t *testing.T) {
			tool := filepath.Join(dir, tt.name)
			script := "#!/bin/sh\n[ \"$1\" = --version ] || exit 2\n" + tt.script + "\n"
			if err := os.WriteFile(tool, []byte(script), 0o755); err != nil {
				t.Fatal(err)
			}
			path, got, err := tileir.Version(context.Background(), tileir.WithPath(tool))
			if path != tool {
				t.Errorf("path = %q, want %q", path, tool)
			}
			if (err != nil) != (tt.want == "") || got != tt.want {
				t.Fatalf("Version = %q, %v; want %q", got, err, tt.want)
			}
		})
	}
	if _, _, err := tileir.Version(context.Background(), tileir.WithPath("/nonexistent/path/to/tileiras")); !errors.Is(err, tileir.ErrNotFound) {
		t.Fatalf("missing tool: %v, want ErrNotFound", err)
	}
}
