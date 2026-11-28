//go:build darwin || linux

package lock

import (
	"errors"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
)

func TestInheritedOwnerFile(t *testing.T) {
	pid := os.Getpid()
	for _, tt := range []struct {
		name string
		kind string
		link bool
		err  string
	}{
		{name: "regular", kind: "regular"},
		{name: "symlink to regular", kind: "regular", link: true},
		{name: "fifo", kind: "fifo", err: "bounded regular file"},
		{name: "symlink to fifo", kind: "fifo", link: true, err: "bounded regular file"},
		{name: "oversized regular", kind: "oversized", err: "bounded regular file"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			dir := filepath.Join(t.TempDir(), "lock")
			if err := os.Mkdir(dir, 0700); err != nil {
				t.Fatal(err)
			}
			path := filepath.Join(dir, "owner")
			if tt.link {
				path = filepath.Join(dir, "target")
				if err := os.Symlink("target", filepath.Join(dir, "owner")); err != nil {
					t.Fatal(err)
				}
			}
			want := Owner{PID: pid, Host: shortHostname(), Label: "inherited", Epoch: 123, At: time.Unix(123, 0).UTC(), PGID: pid}
			var err error
			switch tt.kind {
			case "regular":
				err = os.WriteFile(path, []byte(want.String()), 0600)
			case "fifo":
				err = syscall.Mkfifo(path, 0600)
			case "oversized":
				err = os.WriteFile(path, []byte(want.String()+strings.Repeat(" ", maxHeldOwnerSize)), 0600)
			}
			if err != nil {
				t.Fatal(err)
			}
			env := mapEnv(map[string]string{"GPU_LOCKDIR": dir, "GPU_LOCK_HELD": strconv.Itoa(pid)})
			done := make(chan struct{})
			var got Owner
			go func() {
				got, err = Inherited(env)
				close(done)
			}()
			select {
			case <-done:
			case <-time.After(3 * time.Second):
				t.Fatal("Inherited blocked reading owner")
			}
			if tt.err != "" {
				if !errors.Is(err, ErrNotInherited) || !strings.Contains(err.Error(), tt.err) {
					t.Fatalf("Inherited error = %v, want ErrNotInherited with %q", err, tt.err)
				}
				return
			}
			if err != nil || got != want {
				t.Fatalf("Inherited = %+v, %v, want %+v", got, err, want)
			}
		})
	}
}
