package main

import (
	"os"
	"path/filepath"
	"testing"

	"golang.org/x/sys/unix"
)

func TestProjection(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "data")
	if err := os.WriteFile(path, []byte("payload"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(path, filepath.Join(dir, "alias")); err != nil {
		t.Fatal(err)
	}
	fd, err := unix.Open(dir, unix.O_PATH|unix.O_DIRECTORY, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer unix.Close(fd)
	for _, tc := range []struct {
		name, source, pin string
		limit             int64
		pass              bool
	}{
		{"pinned", "data", digest([]byte("payload")), 7, true},
		{"wrong bytes", "data", digest(nil), 7, false},
		{"size bound", "data", digest([]byte("payload")), 6, false},
		{"symlink", "alias", digest([]byte("payload")), 7, false},
		{"traversal", "../data", digest([]byte("payload")), 7, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			out := filepath.Join(t.TempDir(), "out")
			_, err := projectFile(fd, projection{Source: tc.source, SHA256: tc.pin}, out, tc.limit)
			if (err == nil) != tc.pass {
				t.Fatalf("err = %v, pass want %v", err, tc.pass)
			}
			if !tc.pass {
				return
			}
			stat, err := os.Stat(out)
			if err != nil {
				t.Fatal(err)
			}
			if stat.Mode().Perm() != 0444 {
				t.Fatalf("projection mode %o", stat.Mode().Perm())
			}
		})
	}
}
