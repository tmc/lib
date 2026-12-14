//go:build darwin || linux

package lock

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"
)

// testScopeChild runs inside TestGuardChild's private directory and pipe
// handshake. The first process keeps its lease until the probe exits.
func testScopeChild(t *testing.T, ctx context.Context, in *bufio.Reader, probe bool) {
	t.Helper()
	opts := []Option{WithPollInterval(10 * time.Millisecond)}
	switch scope := os.Getenv("CUDALOCK_SCOPE"); scope {
	case "host":
		opts = append(opts, WithHostExclusive())
	case "visible":
		// Let Ensure resolve CUDA_VISIBLE_DEVICES.
	default:
		opts = append(opts, WithDevices(scope))
	}
	if probe {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, 500*time.Millisecond)
		defer cancel()
	}
	h, err := Ensure(ctx, opts...)
	if probe && h == nil && errors.Is(err, context.DeadlineExceeded) {
		fmt.Println("blocked")
		return
	}
	if err != nil {
		t.Fatal(err)
	}
	if h.IsNested() || h.Owner().PID != os.Getpid() {
		t.Fatal("sibling must acquire its own lease")
	}
	fmt.Println("acquired")
	if !probe {
		if line, _ := in.ReadString('\n'); line != "release\n" {
			t.Fatal("missing release handshake")
		}
	}
	if err := h.Close(); err != nil {
		t.Fatal(err)
	}
}

func startScopeChild(t *testing.T, dir, mode, scope string, visible bool) *guardChild {
	t.Helper()
	cvd := ""
	if visible {
		if scope == "host" {
			cvd = "0" // WithHostExclusive must override visibility.
		} else {
			cvd, scope = scope, "visible"
		}
	}
	c := startGuardChild(t, dir, mode, "GPU_LOCK_REQUIRE=1", "CUDA_VISIBLE_DEVICES="+cvd, "CUDALOCK_SCOPE="+scope)
	c.send(t, "go")
	return c
}

func TestScopeExclusion(t *testing.T) {
	for _, method := range []string{"explicit", "visible"} {
		for _, tc := range []struct {
			holder, request, want string
		}{
			{"host", "0", "blocked"},
			{"0", "host", "blocked"},
			{"host", "host", "blocked"},
			{"0", "0", "blocked"},
			{"0", "1", "acquired"},
			{"host", "1,0", "blocked"},
			{"1,0", "host", "blocked"},
			{"1,0", "2,1", "blocked"},
		} {
			t.Run(method+"/"+tc.holder+"/"+tc.request, func(t *testing.T) {
				t.Parallel()
				dir := privateGuardDir(t)
				holder := startScopeChild(t, dir, "scope", tc.holder, method == "visible")
				holder.want(t, "acquired")
				probe := startScopeChild(t, dir, "scope-probe", tc.request, method == "visible")
				probe.want(t, tc.want)
				probe.wait(t, false)
				holder.send(t, "release")
				holder.wait(t, false)
			})
		}
	}
}

// Hold the second device's namespace guard without taking a host scope. The
// waiter itself must exclude the host, then roll back the first device on
// cancellation and let the host run even while the guard stays locked.
func TestScopeCanceledWaiter(t *testing.T) {
	acquireCleanupDir(t)
	t.Setenv("CUDA_VISIBLE_DEVICES", "1,0")
	devs := defaultDirs(os.Getenv)
	if err := os.MkdirAll(filepath.Dir(devs[1]), 0700); err != nil {
		t.Fatal(err)
	}
	g, err := openNamespace(devs[1])
	if err != nil {
		t.Fatal(err)
	}
	defer g.file.Close()
	if err := g.tryLock(); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	done := make(chan struct{})
	var waitErr error
	go func() {
		defer close(done)
		h, err := Acquire(ctx, WithPollInterval(time.Millisecond), WithNoReclaim())
		waitErr = errors.Join(err, h.Close())
	}()
	defer func() {
		cancel()
		<-done
	}()
	for {
		if _, err := os.Stat(filepath.Join(devs[0], "owner")); err == nil {
			break
		}
		select {
		case <-done:
			t.Fatalf("waiter exited before acquiring first device: %v", waitErr)
		case <-time.After(time.Millisecond):
		}
	}
	requireHostBlocked(t)
	cancel()
	<-done
	if !errors.Is(waitErr, context.Canceled) {
		t.Fatalf("waiter returned %v, want canceled", waitErr)
	}
	if _, err := os.Stat(devs[0]); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("first device still held after rollback: %v", err)
	}
	if got := os.Getenv("GPU_LOCK_HELD"); got != "" {
		t.Fatalf("after rollback GPU_LOCK_HELD = %q", got)
	}
	requireHostAvailable(t)
}

func requireHostBlocked(t *testing.T) {
	t.Helper()
	ctx, cancel := context.WithTimeout(t.Context(), 60*time.Millisecond)
	defer cancel()
	h, err := Acquire(ctx, WithHostExclusive(), WithPollInterval(time.Millisecond))
	if h != nil || !errors.Is(err, context.DeadlineExceeded) {
		h.Close()
		t.Fatalf("host acquisition during device hold returned %v, %v", h, err)
	}
}

func requireHostAvailable(t *testing.T) {
	t.Helper()
	ctx, cancel := context.WithTimeout(t.Context(), time.Second)
	defer cancel()
	h, err := Acquire(ctx, WithHostExclusive(), WithPollInterval(time.Millisecond))
	if err != nil {
		t.Fatal(err)
	}
	if h.IsNested() {
		t.Error("unexpected inherited host")
	}
	if err := h.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestScopeNestedDeviceOutlivesGroup(t *testing.T) {
	dir := acquireCleanupDir(t)
	t.Setenv("CUDA_VISIBLE_DEVICES", "")
	group, err := Acquire(t.Context(), WithDevices("1", "0"))
	if err != nil {
		t.Fatal(err)
	}
	defer group.Close()
	nested, err := Acquire(t.Context(), WithDevices("1"))
	if err != nil {
		t.Fatal(err)
	}
	defer nested.Close()
	if !nested.IsNested() {
		t.Fatal("second handle did not reuse device 1")
	}
	if err := group.Close(); err != nil {
		t.Fatal(err)
	}
	requireHostBlocked(t)
	// An explicit unrelated directory remains independent of this host.
	ctx, cancel := context.WithTimeout(t.Context(), time.Second)
	defer cancel()
	custom, err := Acquire(ctx, WithDir(dir+"-custom"), WithHostExclusive())
	if err != nil {
		t.Fatal(err)
	}
	if err := custom.Close(); err != nil {
		t.Fatal(err)
	}
	if err := nested.Close(); err != nil {
		t.Fatal(err)
	}
	requireHostAvailable(t)
}

func TestScopeCrash(t *testing.T) {
	dir := acquireCleanupDir(t)
	child := startScopeChild(t, dir, "scope", "1,0", false)
	child.want(t, "acquired")
	requireHostBlocked(t)
	if err := child.cmd.Process.Kill(); err != nil {
		t.Fatal(err)
	}
	child.wait(t, true)
	requireHostAvailable(t)
}

// A caller may already hold the exact device directory through WithDir.
// The nested WithDevices handle still needs a shared lease on the host.
func TestScopeNestedInExplicitDir(t *testing.T) {
	dir := acquireCleanupDir(t)
	t.Setenv("CUDA_VISIBLE_DEVICES", "")
	device := filepath.Join(filepath.Dir(dir), "dev-0", "lock")
	custom, err := Acquire(t.Context(), WithDir(device))
	if err != nil {
		t.Fatal(err)
	}
	defer custom.Close()
	h, err := Acquire(t.Context(), WithDevices("0"))
	if err != nil {
		t.Fatal(err)
	}
	defer h.Close()
	if !h.IsNested() {
		t.Fatal("device did not reuse the explicit directory")
	}
	if scope, err := tryScope(dir, guardLock); err != nil {
		t.Fatal(err)
	} else if scope != nil {
		scope.release()
		t.Fatal("nested device handle did not retain the host scope")
	}
	if err := h.Close(); err != nil {
		t.Fatal(err)
	}
	requireHostAvailable(t)
}

func TestScopeLocalHostWithoutExport(t *testing.T) {
	dir := acquireCleanupDir(t)
	t.Setenv("CUDA_VISIBLE_DEVICES", "0")
	host, err := Acquire(t.Context(), WithHostExclusive())
	if err != nil {
		t.Fatal(err)
	}
	defer host.Close()
	for _, held := range []string{"", "unrelated"} {
		t.Setenv("GPU_LOCK_HELD", held)
		ctx, cancel := context.WithTimeout(t.Context(), time.Second)
		h, err := Acquire(ctx, WithDevices("0"), WithPollInterval(time.Millisecond))
		cancel()
		if err != nil {
			t.Fatalf("GPU_LOCK_HELD=%q: %v", held, err)
		}
		if !h.IsNested() || h.Dir() != dir {
			t.Errorf("GPU_LOCK_HELD=%q: got %v, want nested host", held, h)
		}
		if err := h.Close(); err != nil {
			t.Fatal(err)
		}
		if got := os.Getenv("GPU_LOCK_HELD"); got != held {
			t.Fatalf("nested acquisition changed GPU_LOCK_HELD from %q to %q", held, got)
		}
	}
}

// Fail publication cleanup on the last device and displace the first device's
// owner before rollback. Both obligations must reach the same caller.
func TestScopeFailedRollback(t *testing.T) {
	acquireCleanupDir(t)
	t.Setenv("GPU_LOCK_HELD", "prior")
	t.Setenv("CUDA_VISIBLE_DEVICES", "2,1,0")
	dirs := defaultDirs(os.Getenv)
	first := filepath.Join(dirs[0], "owner")
	closeErr := errors.New("last device guard close")
	var original []byte
	var closes int
	ops := acquireGuardOps{guardUnlock, func(f *os.File) error {
		err := f.Close()
		closes++
		if closes == 3 {
			data, readErr := os.ReadFile(first)
			original = data
			writeErr := os.WriteFile(first, []byte("displaced"), 0600)
			err = errors.Join(err, closeErr, readErr, writeErr)
		}
		return err
	}}
	h, err := acquire(t.Context(), ops)
	cleanup := acquireCleanupOwner(t, h, err)
	defer cleanup.Close()
	if !errors.Is(err, closeErr) || len(original) == 0 {
		t.Fatalf("lost guard failure or first owner: %v", err)
	}
	acquireCleanupHold(t, dirs[0], 1, true)
	acquireCleanupHold(t, dirs[2], 1, true)
	if _, err := os.Stat(dirs[1]); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("unaffected device failed to roll back: %v", err)
	}
	if err := cleanup.Close(); err == nil {
		t.Fatal("retry accepted a displaced owner")
	}
	if _, err := os.Stat(dirs[2]); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("last device still held after retry: %v", err)
	}
	requireHostBlocked(t)
	if err := os.WriteFile(first, original, 0600); err != nil {
		t.Fatal(err)
	}
	if err := cleanup.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(dirs[0]); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("first device still held after retry: %v", err)
	}
	if got := os.Getenv("GPU_LOCK_HELD"); got != "prior" {
		t.Fatalf("GPU_LOCK_HELD = %q after rollback, want prior", got)
	}
	requireHostAvailable(t)
}
