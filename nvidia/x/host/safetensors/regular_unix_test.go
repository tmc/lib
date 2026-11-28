//go:build unix

package safetensors

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"golang.org/x/sys/unix"
)

func TestOpenRegularCheckpoint(t *testing.T) {
	for _, tc := range []struct {
		name      string
		replace   func(*testing.T, string)
		openStale bool
		want      string
	}{
		{name: "snapshot symlink"},
		{name: "initial FIFO", replace: checkpointFIFO, want: "not a regular file"},
		{name: "symlink swapped to FIFO", replace: checkpointFIFO, openStale: true, want: "changed before opening"},
		{name: "symlink swapped to another regular inode", replace: func(t *testing.T, path string) {
			if err := os.WriteFile(path, []byte("checkpoint"), 0600); err != nil {
				t.Fatal(err)
			}
		}, openStale: true, want: "changed before opening"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d := t.TempDir()
			blob := filepath.Join(d, "blob")
			snapshot := filepath.Join(d, "checkpoint")
			if err := os.WriteFile(blob, []byte("checkpoint"), 0600); err != nil {
				t.Fatal(err)
			}
			if err := os.Symlink(blob, snapshot); err != nil {
				t.Fatal(err)
			}
			info, err := os.Stat(snapshot)
			if err != nil {
				t.Fatal(err)
			}
			if tc.replace != nil {
				next := filepath.Join(d, "replacement")
				tc.replace(t, next)
				if err := os.Remove(snapshot); err != nil {
					t.Fatal(err)
				}
				if err := os.Symlink(next, snapshot); err != nil {
					t.Fatal(err)
				}
			}
			result := make(chan error, 1)
			go func() {
				var f *os.File
				var err error
				if tc.openStale {
					f, err = openRegular(snapshot, info)
				} else {
					f, err = OpenRegular(snapshot)
				}
				if f != nil {
					f.Close()
				}
				result <- err
			}()
			select {
			case err := <-result:
				if tc.want == "" && err != nil || tc.want != "" && (err == nil || !strings.Contains(err.Error(), tc.want)) {
					t.Fatalf("open = %v, want %q", err, tc.want)
				}
			case <-time.After(5 * time.Second):
				t.Fatal("checkpoint open blocked waiting for a FIFO writer")
			}
		})
	}
}

func checkpointFIFO(t *testing.T, path string) {
	t.Helper()
	if err := unix.Mkfifo(path, 0600); err != nil {
		t.Fatal(err)
	}
}
