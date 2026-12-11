package lock

import (
	"context"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"testing"
	"time"
)

// TestInheritedFromAcquire checks Inherited against the owner record a real
// Acquire writes, then against the same directory after Release.
func TestInheritedFromAcquire(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "lock")
	h, err := Acquire(context.Background(), WithDir(dir), WithLabel("inherited-test"))
	if err != nil {
		t.Fatal(err)
	}
	env := mapEnv(map[string]string{
		"GPU_LOCK_HELD": strconv.Itoa(os.Getpid()),
		"GPU_LOCKDIR":   dir,
	})
	owner, err := Inherited(env)
	if err != nil {
		t.Fatalf("Inherited while held = %v", err)
	}
	if owner.PID != os.Getpid() || owner.Label != "inherited-test" {
		t.Errorf("Inherited owner = %+v, want pid %d label inherited-test", owner, os.Getpid())
	}
	if err := h.Release(); err != nil {
		t.Fatal(err)
	}
	if _, err := Inherited(env); !errors.Is(err, ErrNotInherited) {
		t.Errorf("Inherited after Release = %v, want %v", err, ErrNotInherited)
	}
}

func TestInheritedRefuses(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "lock")
	if err := os.Mkdir(dir, 0755); err != nil {
		t.Fatal(err)
	}
	self := os.Getpid()
	writeOwner(t, dir, self)

	dead := exec.Command("true")
	if err := dead.Run(); err != nil {
		t.Fatal(err)
	}
	deadDir := filepath.Join(t.TempDir(), "lock")
	if err := os.Mkdir(deadDir, 0755); err != nil {
		t.Fatal(err)
	}
	writeOwner(t, deadDir, dead.Process.Pid)

	xdg := t.TempDir()
	xdgDir := filepath.Join(xdg, "cuda-gpu-lock", "lock")
	if err := os.MkdirAll(xdgDir, 0755); err != nil {
		t.Fatal(err)
	}
	writeOwner(t, xdgDir, self)

	foreignDir := filepath.Join(t.TempDir(), "lock")
	if err := os.Mkdir(foreignDir, 0755); err != nil {
		t.Fatal(err)
	}
	foreign := Owner{PID: self, Host: shortHostname() + "-foreign", Label: "test"}
	if err := os.WriteFile(filepath.Join(foreignDir, "owner"), []byte(foreign.String()), 0644); err != nil {
		t.Fatal(err)
	}

	for _, tc := range []struct {
		name string
		env  map[string]string
		ok   bool
	}{
		{"unset", map[string]string{"GPU_LOCKDIR": dir}, false},
		{"empty", map[string]string{"GPU_LOCK_HELD": "", "GPU_LOCKDIR": dir}, false},
		{"one", map[string]string{"GPU_LOCK_HELD": "1", "GPU_LOCKDIR": dir}, false},
		{"zero", map[string]string{"GPU_LOCK_HELD": "0", "GPU_LOCKDIR": dir}, false},
		{"not a pid", map[string]string{"GPU_LOCK_HELD": "yes", "GPU_LOCKDIR": dir}, false},
		{"other pid", map[string]string{"GPU_LOCK_HELD": strconv.Itoa(self + 1), "GPU_LOCKDIR": dir}, false},
		{"no lock dir", map[string]string{"GPU_LOCK_HELD": strconv.Itoa(self), "GPU_LOCKDIR": filepath.Join(dir, "missing")}, false},
		{"dead holder", map[string]string{"GPU_LOCK_HELD": strconv.Itoa(dead.Process.Pid), "GPU_LOCKDIR": deadDir}, false},
		{"foreign host with live local pid", map[string]string{"GPU_LOCK_HELD": strconv.Itoa(self), "GPU_LOCKDIR": foreignDir}, false},
		{"held", map[string]string{"GPU_LOCK_HELD": strconv.Itoa(self), "GPU_LOCKDIR": dir}, true},
		{"held, default dir under XDG_RUNTIME_DIR", map[string]string{"GPU_LOCK_HELD": strconv.Itoa(self), "XDG_RUNTIME_DIR": xdg}, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := Inherited(mapEnv(tc.env))
			if tc.ok {
				if err != nil {
					t.Fatalf("Inherited = %v, want nil", err)
				}
				return
			}
			if !errors.Is(err, ErrNotInherited) {
				t.Fatalf("Inherited = %v, want %v", err, ErrNotInherited)
			}
		})
	}
	if _, err := Inherited(nil); !errors.Is(err, ErrNotInherited) {
		t.Errorf("Inherited(nil) = %v, want %v", err, ErrNotInherited)
	}
}

func TestAcquireRefusesForeignInheritance(t *testing.T) {
	dir := t.TempDir()
	owner := Owner{PID: os.Getpid(), Host: shortHostname() + "-foreign", Label: "test"}
	record := owner.String()
	if err := os.WriteFile(filepath.Join(dir, "owner"), []byte(record), 0644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("GPU_LOCKDIR", dir)
	t.Setenv("GPU_LOCK_HELD", strconv.Itoa(owner.PID))
	ctx, cancel := context.WithTimeout(t.Context(), 100*time.Millisecond)
	defer cancel()
	h, err := Acquire(ctx, WithPollInterval(10*time.Millisecond))
	if err == nil {
		_ = h.Release()
		t.Fatal("Acquire accepted a foreign owner with a live local PID")
	}
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("Acquire = %v, want deadline exceeded", err)
	}
	data, err := os.ReadFile(filepath.Join(dir, "owner"))
	if err != nil || string(data) != record {
		t.Fatalf("foreign owner changed: %q, %v", data, err)
	}
}

func mapEnv(m map[string]string) func(string) string {
	return func(k string) string { return m[k] }
}

func writeOwner(t *testing.T, dir string, pid int) {
	t.Helper()
	o := Owner{PID: pid, Host: shortHostname(), Label: "test", Epoch: time.Now().Unix(), At: time.Now().Truncate(time.Second)}
	if err := os.WriteFile(filepath.Join(dir, "owner"), []byte(o.String()), 0644); err != nil {
		t.Fatal(err)
	}
}

// TestReview6_ForeignHostInheritedNotRefused verifies that Inherited refuses
// a lock directory whose owner record names a foreign host, even when
// GPU_LOCK_HELD matches a live local PID on the current host.
func TestReview6_ForeignHostInheritedNotRefused(t *testing.T) {
	tmp := t.TempDir()
	lockDir := filepath.Join(tmp, "lock")
	if err := os.Mkdir(lockDir, 0755); err != nil {
		t.Fatal(err)
	}

	myPID := os.Getpid()
	foreignOwner := Owner{
		PID:   myPID,
		Host:  "remote-node-99", // Different host
		Label: "foreign-job",
		Epoch: time.Now().Unix(),
		At:    time.Now(),
	}
	if err := os.WriteFile(filepath.Join(lockDir, "owner"), []byte(foreignOwner.String()), 0644); err != nil {
		t.Fatal(err)
	}

	env := mapEnv(map[string]string{
		"GPU_LOCK_HELD": strconv.Itoa(myPID),
		"GPU_LOCKDIR":   lockDir,
	})

	_, err := Inherited(env)
	if err == nil {
		t.Fatalf("Inherited accepted lock owned by foreign host %q as an ancestor lock; caller would run unlocked", foreignOwner.Host)
	}
	if !errors.Is(err, ErrNotInherited) {
		t.Fatalf("Inherited error = %v, want %v", err, ErrNotInherited)
	}
}
