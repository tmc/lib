package cudaprof

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

const (
	// maxQuiesceRequestBytes caps a single control-socket request line so a
	// misbehaving peer cannot force unbounded memory allocation.
	maxQuiesceRequestBytes = 1024

	// maxQuiesceErrorBytes caps the single-line error reason returned on the
	// control socket.
	maxQuiesceErrorBytes = 512

	// defaultQuiesceConnTimeout bounds idle or stalled control-socket peers.
	defaultQuiesceConnTimeout = 30 * time.Second
)

// QuiesceTarget pauses and resumes GPU profiling around a CUDA process
// checkpoint. Implementations flush and release active profiling sessions
// (such as CUPTI activity buffers or in-memory flight recorders) in Quiesce
// and re-attach them in Resume.
type QuiesceTarget interface {
	Quiesce(ctx context.Context) error
	Resume(ctx context.Context) error
}

// QuiesceServer exposes a Unix domain socket that accepts line-delimited
// "quiesce\n" and "resume\n" requests from an external checkpoint coordinator
// (such as github.com/tmc/lib/nvidia/x/cuda/checkpoint.SocketQuiescer).
//
// Each connection carries a single request and receives either "ok\n" or
// "err <reason>\n". Transitions are serialized with a mutex and enforce a
// two-state lifecycle (running <-> quiesced): quiescing while already quiesced
// or resuming while running returns an error response without invoking the
// target.
//
// The zero value of QuiesceServer is not usable; construct one with
// [NewQuiesceServer].
type QuiesceServer struct {
	socketPath  string
	target      QuiesceTarget
	ln          net.Listener
	connTimeout time.Duration

	opMu     sync.Mutex
	quiesced atomic.Bool

	closeOnce sync.Once
	closed    atomic.Bool
	closeErr  error
}

// NewQuiesceServer listens on the Unix domain socket at socketPath with 0600
// permissions and dispatches quiesce/resume requests to target.
//
// If socketPath already exists and is a stale Unix socket, NewQuiesceServer
// removes it before binding. Non-socket files at socketPath are not removed
// and cause NewQuiesceServer to return an error.
func NewQuiesceServer(socketPath string, target QuiesceTarget) (*QuiesceServer, error) {
	if socketPath == "" {
		return nil, errors.New("cudaprof: quiesce socket path must be non-empty")
	}
	if target == nil {
		return nil, errors.New("cudaprof: quiesce target must not be nil")
	}

	if fi, err := os.Lstat(socketPath); err == nil {
		if fi.Mode()&os.ModeSocket == 0 {
			return nil, fmt.Errorf("cudaprof: quiesce socket path %q exists and is not a socket", socketPath)
		}
		if err := os.Remove(socketPath); err != nil && !errors.Is(err, os.ErrNotExist) {
			return nil, fmt.Errorf("cudaprof: remove stale quiesce socket: %w", err)
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return nil, fmt.Errorf("cudaprof: stat quiesce socket path: %w", err)
	}

	ln, err := net.Listen("unix", socketPath)
	if err != nil {
		return nil, fmt.Errorf("cudaprof: listen quiesce socket: %w", err)
	}
	if err := os.Chmod(socketPath, 0o600); err != nil {
		_ = ln.Close()
		_ = os.Remove(socketPath)
		return nil, fmt.Errorf("cudaprof: chmod quiesce socket: %w", err)
	}

	return &QuiesceServer{
		socketPath:  socketPath,
		target:      target,
		ln:          ln,
		connTimeout: defaultQuiesceConnTimeout,
	}, nil
}

// Addr returns the Unix domain socket path the server is bound to.
func (s *QuiesceServer) Addr() string {
	if s == nil {
		return ""
	}
	return s.socketPath
}

// Quiesced reports whether the target is currently in the quiesced state.
func (s *QuiesceServer) Quiesced() bool {
	if s == nil {
		return false
	}
	return s.quiesced.Load()
}

// Serve accepts control-socket connections until [QuiesceServer.Close] is
// called or ctx is canceled. In-flight requests are allowed to complete before
// Serve returns, and the socket file is removed on exit.
//
// Serve returns nil when stopped by [QuiesceServer.Close] and ctx.Err() when
// stopped by context cancellation.
func (s *QuiesceServer) Serve(ctx context.Context) error {
	if s == nil || s.ln == nil {
		return errors.New("cudaprof: uninitialized quiesce server")
	}
	if ctx == nil {
		ctx = context.Background()
	}

	var ctxCanceled atomic.Bool
	serveDone := make(chan struct{})
	watchDone := make(chan struct{})
	go func() {
		defer close(watchDone)
		select {
		case <-ctx.Done():
			ctxCanceled.Store(true)
			_ = s.Close()
		case <-serveDone:
		}
	}()

	var wg sync.WaitGroup
	var acceptErr error
	for {
		conn, err := s.ln.Accept()
		if err != nil {
			if !s.closed.Load() {
				acceptErr = fmt.Errorf("cudaprof: accept quiesce connection: %w", err)
			}
			break
		}
		wg.Add(1)
		go func(c net.Conn) {
			defer wg.Done()
			s.handleConn(ctx, c)
		}(conn)
	}

	close(serveDone)
	<-watchDone
	wg.Wait()
	_ = s.Close()

	if acceptErr != nil {
		return acceptErr
	}
	if ctxCanceled.Load() {
		return ctx.Err()
	}
	return nil
}

// Close stops accepting new connections and removes the Unix domain socket.
// Close is safe to call multiple times and concurrently with [QuiesceServer.Serve].
func (s *QuiesceServer) Close() error {
	if s == nil {
		return nil
	}
	s.closeOnce.Do(func() {
		s.closed.Store(true)
		var errs []error
		if s.ln != nil {
			if err := s.ln.Close(); err != nil && !errors.Is(err, net.ErrClosed) {
				errs = append(errs, fmt.Errorf("cudaprof: close quiesce listener: %w", err))
			}
		}
		if s.socketPath != "" {
			if err := os.Remove(s.socketPath); err != nil && !errors.Is(err, os.ErrNotExist) {
				errs = append(errs, fmt.Errorf("cudaprof: remove quiesce socket: %w", err))
			}
		}
		s.closeErr = errors.Join(errs...)
	})
	return s.closeErr
}

func (s *QuiesceServer) handleConn(ctx context.Context, conn net.Conn) {
	defer conn.Close()

	deadline := time.Now().Add(s.connTimeout)
	if ctxDeadline, ok := ctx.Deadline(); ok && ctxDeadline.Before(deadline) {
		deadline = ctxDeadline
	}
	_ = conn.SetDeadline(deadline)

	br := bufio.NewReader(io.LimitReader(conn, maxQuiesceRequestBytes))
	line, err := br.ReadString('\n')
	if err != nil {
		_, _ = io.WriteString(conn, "err invalid request\n")
		return
	}

	var resp string
	switch line {
	case "quiesce\n":
		resp = s.execQuiesce(ctx)
	case "resume\n":
		resp = s.execResume(ctx)
	default:
		resp = "err unknown command\n"
	}
	_, _ = io.WriteString(conn, resp)
}

func (s *QuiesceServer) execQuiesce(ctx context.Context) string {
	s.opMu.Lock()
	defer s.opMu.Unlock()

	if s.quiesced.Load() {
		return "err already quiesced\n"
	}
	if err := s.target.Quiesce(ctx); err != nil {
		return "err " + sanitizeQuiesceError(err) + "\n"
	}
	s.quiesced.Store(true)
	return "ok\n"
}

func (s *QuiesceServer) execResume(ctx context.Context) string {
	s.opMu.Lock()
	defer s.opMu.Unlock()

	if !s.quiesced.Load() {
		return "err not quiesced\n"
	}
	if err := s.target.Resume(ctx); err != nil {
		return "err " + sanitizeQuiesceError(err) + "\n"
	}
	s.quiesced.Store(false)
	return "ok\n"
}

func sanitizeQuiesceError(err error) string {
	if err == nil {
		return "unknown error"
	}
	msg := strings.NewReplacer("\r", " ", "\n", " ").Replace(err.Error())
	msg = strings.TrimSpace(msg)
	if msg == "" {
		return "unknown error"
	}
	if len(msg) > maxQuiesceErrorBytes {
		msg = msg[:maxQuiesceErrorBytes]
	}
	return msg
}

// StepProfilerQuiesceTarget adapts a [StepProfiler] to [QuiesceTarget].
//
// Quiesce flushes and closes the profiler's active CUPTI activity session and
// graph node tracker via [StepProfiler.Stop]. An empty capture
// ([ErrEmptyStepCapture]) is treated as a clean quiesce so idle processes can
// still be checkpointed. Resume re-initializes the session via
// [StepProfiler.BeginStep].
type StepProfilerQuiesceTarget struct {
	profiler *StepProfiler

	mu          sync.Mutex
	lastSummary *StepSummary
}

// NewStepProfilerQuiesceTarget returns a [StepProfilerQuiesceTarget] backed by p.
func NewStepProfilerQuiesceTarget(p *StepProfiler) (*StepProfilerQuiesceTarget, error) {
	if p == nil {
		return nil, errors.New("cudaprof: step profiler must not be nil")
	}
	return &StepProfilerQuiesceTarget{profiler: p}, nil
}

// Quiesce flushes and stops the underlying [StepProfiler].
func (t *StepProfilerQuiesceTarget) Quiesce(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	summary, err := t.profiler.Stop()
	t.mu.Lock()
	t.lastSummary = summary
	t.mu.Unlock()
	if err != nil && !errors.Is(err, ErrEmptyStepCapture) {
		return err
	}
	return nil
}

// Resume restarts the underlying [StepProfiler] for subsequent GPU work.
func (t *StepProfilerQuiesceTarget) Resume(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	_, err := t.profiler.BeginStep(ctx, "")
	return err
}

// LastSummary returns the [StepSummary] flushed by the most recent Quiesce call.
func (t *StepProfilerQuiesceTarget) LastSummary() *StepSummary {
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.lastSummary
}

// FlightRecorderQuiesceTarget adapts a [FlightRecorder] to [QuiesceTarget].
//
// Quiesce stops the flight recorder and remembers whether it was enabled;
// Resume restarts it if it was enabled prior to Quiesce.
type FlightRecorderQuiesceTarget struct {
	recorder *FlightRecorder

	mu         sync.Mutex
	wasEnabled bool
}

// NewFlightRecorderQuiesceTarget returns a [FlightRecorderQuiesceTarget] backed by fr.
func NewFlightRecorderQuiesceTarget(fr *FlightRecorder) (*FlightRecorderQuiesceTarget, error) {
	if fr == nil {
		return nil, errors.New("cudaprof: flight recorder must not be nil")
	}
	return &FlightRecorderQuiesceTarget{recorder: fr}, nil
}

// Quiesce stops the underlying [FlightRecorder].
func (t *FlightRecorderQuiesceTarget) Quiesce(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	t.mu.Lock()
	t.wasEnabled = t.recorder.Enabled()
	t.mu.Unlock()
	return t.recorder.Stop()
}

// Resume restarts the underlying [FlightRecorder] if it was enabled before Quiesce.
func (t *FlightRecorderQuiesceTarget) Resume(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	t.mu.Lock()
	shouldStart := t.wasEnabled
	t.mu.Unlock()
	if !shouldStart {
		return nil
	}
	return t.recorder.Start()
}
