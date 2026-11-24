package cudaprof_test

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
)

type fakeQuiesceTarget struct {
	mu           sync.Mutex
	quiesceCalls int
	resumeCalls  int
	quiesceErr   error
	resumeErr    error
	quiesceHook  func(context.Context) error
	resumeHook   func(context.Context) error
}

func (f *fakeQuiesceTarget) Quiesce(ctx context.Context) error {
	if f.quiesceHook != nil {
		if err := f.quiesceHook(ctx); err != nil {
			return err
		}
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	f.quiesceCalls++
	return f.quiesceErr
}

func (f *fakeQuiesceTarget) Resume(ctx context.Context) error {
	if f.resumeHook != nil {
		if err := f.resumeHook(ctx); err != nil {
			return err
		}
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	f.resumeCalls++
	return f.resumeErr
}

func sendQuiesceCommand(t *testing.T, socketPath, raw string) string {
	t.Helper()
	conn, err := net.DialTimeout("unix", socketPath, 2*time.Second)
	if err != nil {
		t.Fatalf("dial %q: %v", socketPath, err)
	}
	defer conn.Close()
	if err := conn.SetDeadline(time.Now().Add(2 * time.Second)); err != nil {
		t.Fatalf("set deadline: %v", err)
	}
	if _, err := io.WriteString(conn, raw); err != nil {
		t.Fatalf("write %q: %v", raw, err)
	}
	resp, err := bufio.NewReader(conn).ReadString('\n')
	if err != nil {
		t.Fatalf("read response for %q: %v", raw, err)
	}
	return resp
}

func shortSocketPath(t *testing.T, name string) string {
	t.Helper()
	// Unix domain socket paths are limited to ~104 bytes on macOS; use a short
	// temp dir under os.TempDir() so long t.TempDir() names never exceed sun_path.
	dir, err := os.MkdirTemp("", "cpq-*")
	if err != nil {
		t.Fatalf("mkdir temp: %v", err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(dir) })
	return filepath.Join(dir, name)
}

func startTestQuiesceServer(t *testing.T, target cudaprof.QuiesceTarget) (*cudaprof.QuiesceServer, context.CancelFunc, <-chan error) {
	t.Helper()
	sock := shortSocketPath(t, "q.sock")
	srv, err := cudaprof.NewQuiesceServer(sock, target)
	if err != nil {
		t.Fatalf("NewQuiesceServer: %v", err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() {
		done <- srv.Serve(ctx)
	}()
	t.Cleanup(func() {
		cancel()
		_ = srv.Close()
		<-done
	})
	return srv, cancel, done
}

func TestNewQuiesceServerValidationAndPermissions(t *testing.T) {
	target := &fakeQuiesceTarget{}

	if _, err := cudaprof.NewQuiesceServer("", target); err == nil {
		t.Fatal("NewQuiesceServer with empty path succeeded, want error")
	}
	if _, err := cudaprof.NewQuiesceServer(shortSocketPath(t, "nil.sock"), nil); err == nil {
		t.Fatal("NewQuiesceServer with nil target succeeded, want error")
	}

	// Refuse to overwrite a regular file.
	regFile := shortSocketPath(t, "regular.txt")
	if err := os.WriteFile(regFile, []byte("keep"), 0o600); err != nil {
		t.Fatalf("write regular file: %v", err)
	}
	if _, err := cudaprof.NewQuiesceServer(regFile, target); err == nil {
		t.Fatal("NewQuiesceServer overwrote regular file, want error")
	}
	data, err := os.ReadFile(regFile)
	if err != nil || string(data) != "keep" {
		t.Fatalf("regular file modified: data=%q err=%v", data, err)
	}

	// Stale Unix socket at the same path is cleaned up and replaced.
	staleSock := shortSocketPath(t, "stale.sock")
	staleLn, err := net.Listen("unix", staleSock)
	if err != nil {
		t.Fatalf("create stale socket: %v", err)
	}
	if ul, ok := staleLn.(*net.UnixListener); ok {
		ul.SetUnlinkOnClose(false)
	}
	_ = staleLn.Close()
	staleSrv, err := cudaprof.NewQuiesceServer(staleSock, target)
	if err != nil {
		t.Fatalf("NewQuiesceServer over stale socket: %v", err)
	}
	if err := staleSrv.Close(); err != nil {
		t.Fatalf("Close staleSrv: %v", err)
	}

	// Bind a real socket and verify 0600 permissions and cleanup on Close.
	sock := shortSocketPath(t, "perm.sock")
	srv, err := cudaprof.NewQuiesceServer(sock, target)
	if err != nil {
		t.Fatalf("NewQuiesceServer: %v", err)
	}
	fi, err := os.Lstat(sock)
	if err != nil {
		_ = srv.Close()
		t.Fatalf("lstat socket: %v", err)
	}
	if fi.Mode()&os.ModeSocket == 0 {
		_ = srv.Close()
		t.Fatalf("mode %v is not a unix socket", fi.Mode())
	}
	if perm := fi.Mode().Perm(); perm != 0o600 {
		_ = srv.Close()
		t.Fatalf("socket perms = %04o, want 0600", perm)
	}
	if err := srv.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	// Close is idempotent.
	if err := srv.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
	if _, err := os.Lstat(sock); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("socket still exists after Close: err=%v", err)
	}
}

func TestQuiesceServerRoundTripAndStateMachine(t *testing.T) {
	target := &fakeQuiesceTarget{}
	srv, _, _ := startTestQuiesceServer(t, target)

	if srv.Quiesced() {
		t.Fatal("new server reported Quiesced()=true, want false")
	}

	// Resume before quiesce is rejected without calling target.Resume.
	if got := sendQuiesceCommand(t, srv.Addr(), "resume\n"); got != "err not quiesced\n" {
		t.Fatalf("resume while running = %q, want %q", got, "err not quiesced\n")
	}
	if target.resumeCalls != 0 {
		t.Fatalf("target.Resume called %d times, want 0", target.resumeCalls)
	}

	// First quiesce succeeds.
	if got := sendQuiesceCommand(t, srv.Addr(), "quiesce\n"); got != "ok\n" {
		t.Fatalf("first quiesce = %q, want %q", got, "ok\n")
	}
	if !srv.Quiesced() {
		t.Fatal("server reported Quiesced()=false after quiesce")
	}

	// Second quiesce is rejected cleanly without calling target.Quiesce again.
	if got := sendQuiesceCommand(t, srv.Addr(), "quiesce\n"); got != "err already quiesced\n" {
		t.Fatalf("double quiesce = %q, want %q", got, "err already quiesced\n")
	}
	if target.quiesceCalls != 1 {
		t.Fatalf("target.Quiesce called %d times, want 1", target.quiesceCalls)
	}

	// Resume succeeds and returns to running.
	if got := sendQuiesceCommand(t, srv.Addr(), "resume\n"); got != "ok\n" {
		t.Fatalf("resume = %q, want %q", got, "ok\n")
	}
	if srv.Quiesced() {
		t.Fatal("server reported Quiesced()=true after resume")
	}
	if target.resumeCalls != 1 {
		t.Fatalf("target.Resume called %d times, want 1", target.resumeCalls)
	}

	// Second cycle succeeds.
	if got := sendQuiesceCommand(t, srv.Addr(), "quiesce\n"); got != "ok\n" {
		t.Fatalf("second cycle quiesce = %q, want %q", got, "ok\n")
	}
	if got := sendQuiesceCommand(t, srv.Addr(), "resume\n"); got != "ok\n" {
		t.Fatalf("second cycle resume = %q, want %q", got, "ok\n")
	}
	if target.quiesceCalls != 2 || target.resumeCalls != 2 {
		t.Fatalf("calls = (quiesce=%d, resume=%d), want (2, 2)", target.quiesceCalls, target.resumeCalls)
	}
}

func TestQuiesceServerErrorPropagationAndSanitization(t *testing.T) {
	target := &fakeQuiesceTarget{
		quiesceErr: errors.New("cupti flush failed\nwith extra line"),
	}
	srv, _, _ := startTestQuiesceServer(t, target)

	got := sendQuiesceCommand(t, srv.Addr(), "quiesce\n")
	want := "err cupti flush failed with extra line\n"
	if got != want {
		t.Fatalf("quiesce error response = %q, want %q", got, want)
	}
	if srv.Quiesced() {
		t.Fatal("server transitioned to quiesced after target.Quiesce error")
	}

	// Clear quiesce error, set resume error.
	target.mu.Lock()
	target.quiesceErr = nil
	target.resumeErr = errors.New("cupti re-init\r\nfailed")
	target.mu.Unlock()

	if got := sendQuiesceCommand(t, srv.Addr(), "quiesce\n"); got != "ok\n" {
		t.Fatalf("quiesce = %q, want ok", got)
	}
	if got := sendQuiesceCommand(t, srv.Addr(), "resume\n"); got != "err cupti re-init  failed\n" {
		t.Fatalf("resume error response = %q, want %q", got, "err cupti re-init  failed\n")
	}
	// Still quiesced after resume error so caller can retry.
	if !srv.Quiesced() {
		t.Fatal("server left quiesced state after target.Resume error")
	}

	target.mu.Lock()
	target.resumeErr = nil
	target.mu.Unlock()
	if got := sendQuiesceCommand(t, srv.Addr(), "resume\n"); got != "ok\n" {
		t.Fatalf("retry resume = %q, want ok", got)
	}
}

func TestQuiesceServerInvalidCommands(t *testing.T) {
	target := &fakeQuiesceTarget{}
	srv, _, _ := startTestQuiesceServer(t, target)

	cases := []struct {
		name string
		raw  string
		want string
	}{
		{name: "unknown", raw: "pause\n", want: "err unknown command\n"},
		{name: "uppercase", raw: "QUIESCE\n", want: "err unknown command\n"},
		{name: "trailing_space", raw: "quiesce \n", want: "err unknown command\n"},
		{name: "crlf", raw: "quiesce\r\n", want: "err unknown command\n"},
		{name: "empty_line", raw: "\n", want: "err unknown command\n"},
		{name: "oversized_no_newline", raw: strings.Repeat("a", 2048), want: "err invalid request\n"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := sendQuiesceCommand(t, srv.Addr(), tc.raw)
			if got != tc.want {
				t.Fatalf("response for %q = %q, want %q", tc.name, got, tc.want)
			}
		})
	}
	if target.quiesceCalls != 0 || target.resumeCalls != 0 {
		t.Fatalf("invalid commands invoked target: quiesce=%d resume=%d", target.quiesceCalls, target.resumeCalls)
	}
}

func TestQuiesceServerConcurrentSerialization(t *testing.T) {
	var inFlight atomic.Int32
	var maxInFlight atomic.Int32
	target := &fakeQuiesceTarget{
		quiesceHook: func(ctx context.Context) error {
			n := inFlight.Add(1)
			defer inFlight.Add(-1)
			for {
				cur := maxInFlight.Load()
				if n <= cur || maxInFlight.CompareAndSwap(cur, n) {
					break
				}
			}
			time.Sleep(15 * time.Millisecond)
			return nil
		},
	}
	srv, _, _ := startTestQuiesceServer(t, target)

	const workers = 8
	var wg sync.WaitGroup
	results := make([]string, workers)
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			results[idx] = sendQuiesceCommand(t, srv.Addr(), "quiesce\n")
		}(i)
	}
	wg.Wait()

	if max := maxInFlight.Load(); max != 1 {
		t.Fatalf("max concurrent target.Quiesce = %d, want 1", max)
	}
	var okCount, alreadyCount int
	for _, r := range results {
		switch r {
		case "ok\n":
			okCount++
		case "err already quiesced\n":
			alreadyCount++
		default:
			t.Fatalf("unexpected response %q", r)
		}
	}
	if okCount != 1 || alreadyCount != workers-1 {
		t.Fatalf("ok=%d already=%d, want ok=1 already=%d", okCount, alreadyCount, workers-1)
	}
}

func TestQuiesceServerContextCancelShutdown(t *testing.T) {
	target := &fakeQuiesceTarget{}
	sock := shortSocketPath(t, "cancel.sock")
	srv, err := cudaprof.NewQuiesceServer(sock, target)
	if err != nil {
		t.Fatalf("NewQuiesceServer: %v", err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() {
		done <- srv.Serve(ctx)
	}()

	// Verify live before cancel.
	if got := sendQuiesceCommand(t, sock, "quiesce\n"); got != "ok\n" {
		t.Fatalf("quiesce = %q, want ok", got)
	}
	cancel()

	select {
	case err := <-done:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("Serve returned %v, want context.Canceled", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("Serve did not exit after context cancellation")
	}
	if _, err := os.Lstat(sock); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("socket still exists after Serve shutdown: err=%v", err)
	}
}

func TestQuiesceServerCloseShutdown(t *testing.T) {
	target := &fakeQuiesceTarget{}
	sock := shortSocketPath(t, "close.sock")
	srv, err := cudaprof.NewQuiesceServer(sock, target)
	if err != nil {
		t.Fatalf("NewQuiesceServer: %v", err)
	}
	done := make(chan error, 1)
	go func() {
		done <- srv.Serve(context.Background())
	}()

	if got := sendQuiesceCommand(t, sock, "quiesce\n"); got != "ok\n" {
		t.Fatalf("quiesce = %q, want ok", got)
	}
	if err := srv.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}

	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("Serve returned %v after Close, want nil", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("Serve did not exit after Close")
	}
}

func TestStepProfilerQuiesceTargetWiring(t *testing.T) {
	if _, err := cudaprof.NewStepProfilerQuiesceTarget(nil); err == nil {
		t.Fatal("NewStepProfilerQuiesceTarget(nil) succeeded, want error")
	}

	prof, err := cudaprof.StartStepProfiler(cudaprof.StepConfig{
		SyntheticSession:       true,
		DisableSIGTERMFinalize: true,
	})
	if err != nil {
		t.Fatalf("StartStepProfiler: %v", err)
	}
	target, err := cudaprof.NewStepProfilerQuiesceTarget(prof)
	if err != nil {
		t.Fatalf("NewStepProfilerQuiesceTarget: %v", err)
	}
	srv, _, _ := startTestQuiesceServer(t, target)

	// Idle step (zero records -> ErrEmptyStepCapture internally) still quiesces cleanly.
	if got := sendQuiesceCommand(t, srv.Addr(), "quiesce\n"); got != "ok\n" {
		t.Fatalf("idle quiesce = %q, want ok", got)
	}
	if got := sendQuiesceCommand(t, srv.Addr(), "resume\n"); got != "ok\n" {
		t.Fatalf("resume after idle = %q, want ok", got)
	}

	// Record a synthetic kernel in the resumed session, then quiesce and verify summary.
	prof.AppendRecords(cuptix.ActivityRecord{
		Kind:     cupti.ActivityKindConcurrentKernel,
		Name:     "gemm_f16",
		Start:    1000,
		End:      2500,
		Complete: true,
		DeviceID: 0,
	})
	if got := sendQuiesceCommand(t, srv.Addr(), "quiesce\n"); got != "ok\n" {
		t.Fatalf("active quiesce = %q, want ok", got)
	}
	summary := target.LastSummary()
	if summary == nil || len(summary.Records) != 1 || summary.Records[0].Record.Name != "gemm_f16" {
		t.Fatalf("LastSummary = %+v, want 1 gemm_f16 record", summary)
	}
	if got := sendQuiesceCommand(t, srv.Addr(), "resume\n"); got != "ok\n" {
		t.Fatalf("second resume = %q, want ok", got)
	}
}

func TestFlightRecorderQuiesceTargetWiring(t *testing.T) {
	if _, err := cudaprof.NewFlightRecorderQuiesceTarget(nil); err == nil {
		t.Fatal("NewFlightRecorderQuiesceTarget(nil) succeeded, want error")
	}

	fr := cudaprof.NewFlightRecorder(cudaprof.WithWindowSize(16))
	if err := fr.Start(); err != nil {
		t.Fatalf("FlightRecorder.Start: %v", err)
	}
	target, err := cudaprof.NewFlightRecorderQuiesceTarget(fr)
	if err != nil {
		t.Fatalf("NewFlightRecorderQuiesceTarget: %v", err)
	}
	srv, _, _ := startTestQuiesceServer(t, target)

	if !fr.Enabled() {
		t.Fatal("FlightRecorder should be enabled before quiesce")
	}
	if got := sendQuiesceCommand(t, srv.Addr(), "quiesce\n"); got != "ok\n" {
		t.Fatalf("quiesce = %q, want ok", got)
	}
	if fr.Enabled() {
		t.Fatal("FlightRecorder should be stopped while quiesced")
	}
	if got := sendQuiesceCommand(t, srv.Addr(), "resume\n"); got != "ok\n" {
		t.Fatalf("resume = %q, want ok", got)
	}
	if !fr.Enabled() {
		t.Fatal("FlightRecorder should be re-enabled after resume")
	}

	// Verify a stopped flight recorder stays stopped across quiesce -> resume.
	if err := fr.Stop(); err != nil {
		t.Fatalf("FlightRecorder.Stop: %v", err)
	}
	if got := sendQuiesceCommand(t, srv.Addr(), "quiesce\n"); got != "ok\n" {
		t.Fatalf("quiesce when stopped = %q, want ok", got)
	}
	if got := sendQuiesceCommand(t, srv.Addr(), "resume\n"); got != "ok\n" {
		t.Fatalf("resume when originally stopped = %q, want ok", got)
	}
	if fr.Enabled() {
		t.Fatal("FlightRecorder was re-enabled even though it was stopped before quiesce")
	}
}

func ExampleNewQuiesceServer() {
	fr := cudaprof.NewFlightRecorder()
	if err := fr.Start(); err != nil {
		panic(err)
	}
	target, err := cudaprof.NewFlightRecorderQuiesceTarget(fr)
	if err != nil {
		panic(err)
	}
	dir, err := os.MkdirTemp("", "cpq-ex-*")
	if err != nil {
		panic(err)
	}
	defer os.RemoveAll(dir)

	srv, err := cudaprof.NewQuiesceServer(filepath.Join(dir, "quiesce.sock"), target)
	if err != nil {
		panic(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- srv.Serve(ctx) }()

	for _, cmd := range []string{"quiesce\n", "resume\n"} {
		conn, err := net.Dial("unix", srv.Addr())
		if err != nil {
			panic(err)
		}
		_, _ = io.WriteString(conn, cmd)
		resp, _ := bufio.NewReader(conn).ReadString('\n')
		_ = conn.Close()
		fmt.Printf("%s -> %s", strings.TrimSpace(cmd), resp)
	}

	cancel()
	<-done
	// Output:
	// quiesce -> ok
	// resume -> ok
}
