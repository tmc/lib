package nativecontrol_test

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
)

// socketListener keeps the pathname short enough for sockaddr_un even when
// testing.T's nested directory names would exceed its limit.
func socketListener(t *testing.T) *net.UnixListener {
	t.Helper()
	dir, err := os.MkdirTemp("", "sock-")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { os.RemoveAll(dir) })
	l, err := net.ListenUnix("unix", &net.UnixAddr{Name: filepath.Join(dir, "s"), Net: "unix"})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { l.Close() })
	l.SetDeadline(time.Now().Add(5 * time.Second))
	return l
}

// A live window must cross the socket while the target waits on stdin. The
// last window must match final accounting, and no local journal is created.
func TestSocketStreamLive(t *testing.T) {
	l := socketListener(t)
	transport := t.TempDir()
	ctx, cancel := context.WithTimeout(context.Background(), 8*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, controlBinary(t), "windows", "30", "20", "80")
	cmd.Env = append(os.Environ(), "CUDAPROF_STREAM="+l.Addr().String(), "CUDAPROF_TRANSPORT="+transport,
		"CUDAPROF_SESSION="+sessionHex, "CUDAPROF_WINDOW_MS=20")
	stdin, err := cmd.StdinPipe()
	if err != nil {
		t.Fatal(err)
	}
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	defer cmd.Process.Kill()
	c, err := l.AcceptUnix()
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	c.SetReadDeadline(time.Now().Add(5 * time.Second))
	var journal bytes.Buffer
	d := wire.NewDecoder(io.TeeReader(c, &journal), wire.Limits{MaxRecords: 1 << 20})
	var windows []windowRecord
	var fin finalizedRecord
	released := false
	for {
		r, err := d.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			t.Fatal(err)
		}
		if r.Kind == kindWindow {
			var w windowRecord
			if err := json.Unmarshal(r.Payload, &w); err != nil {
				t.Fatal(err)
			}
			windows = append(windows, w)
			if !released && !w.Final && w.ActivityOffered == 30 {
				if _, err := stdin.Write([]byte{1}); err != nil {
					t.Fatal(err)
				}
				stdin.Close()
				released = true
			}
		}
		if r.Kind == kindFinalized {
			if err := json.Unmarshal(r.Payload, &fin); err != nil {
				t.Fatal(err)
			}
		}
	}
	if err := cmd.Wait(); err != nil {
		t.Fatalf("harness: %v: %s", err, &stderr)
	}
	if !released || len(windows) < 2 || !windows[len(windows)-1].Final ||
		fin.State != "collected" || fin.ByKind["activity"].Offered != 50 ||
		windows[len(windows)-1].ActivityOffered != fin.ByKind["activity"].Offered || fin.Dropped != 0 {
		t.Fatalf("live=%v windows=%+v final=%+v", released, windows, fin)
	}
	if entries, err := os.ReadDir(transport); err != nil || len(entries) != 0 {
		t.Fatalf("stream wrote local files: %v, %v", entries, err)
	}
	// The receiver can retain the exact stream as an ordinary journal.
	path := filepath.Join(t.TempDir(), "capture.journal")
	if err := os.WriteFile(path, journal.Bytes(), 0600); err != nil {
		t.Fatal(err)
	}
	if got := decode(t, path, binRevision(controlBinary(t))); got.finalized == nil || got.finalized.State != "collected" {
		t.Fatal("socket stream is not a usable journal")
	}
}

// Disconnect and backpressure must neither signal the target nor hold exit.
func TestSocketStreamFailure(t *testing.T) {
	for _, mode := range []string{"closed", "stalled"} {
		t.Run(mode, func(t *testing.T) {
			l := socketListener(t)
			ctx, cancel := context.WithTimeout(context.Background(), 4*time.Second)
			defer cancel()
			cmd := exec.CommandContext(ctx, controlBinary(t), "sustained", "1", "30", "512")
			cmd.Env = append(os.Environ(), "CUDAPROF_STREAM="+l.Addr().String(),
				"CUDAPROF_SESSION="+sessionHex, "CUDAPROF_STREAM_TIMEOUT_MS=50")
			var stderr bytes.Buffer
			cmd.Stderr = &stderr
			if err := cmd.Start(); err != nil {
				t.Fatal(err)
			}
			defer cmd.Process.Kill()
			c, err := l.AcceptUnix()
			if err != nil {
				t.Fatal(err)
			}
			defer c.Close()
			if mode == "closed" {
				c.Close()
			} else {
				c.SetReadBuffer(1024)
			}
			if err := cmd.Wait(); err != nil {
				t.Fatalf("target did not exit normally: %v: %s", err, &stderr)
			}
			if ctx.Err() != nil {
				t.Fatal("stream failure held target exit")
			}
		})
	}
}

func TestSocketStreamInterruptedDeadline(t *testing.T) {
	bin := controlBinary(t, "-DCUDAPROF_TEST_INTERRUPT_POLL=1", "-Dpoll=cudaprof_test_poll")
	l := socketListener(t)
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, bin, "sustained", "1", "30", "512")
	cmd.Env = append(os.Environ(), "CUDAPROF_STREAM="+l.Addr().String(),
		"CUDAPROF_SESSION="+sessionHex, "CUDAPROF_STREAM_TIMEOUT_MS=50")
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	defer cmd.Process.Kill()
	c, err := l.AcceptUnix()
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	c.SetReadBuffer(1024)
	if err := cmd.Wait(); err != nil {
		t.Fatalf("interrupted socket wait held target exit: %v", err)
	}
}
