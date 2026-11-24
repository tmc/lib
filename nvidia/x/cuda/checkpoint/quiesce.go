package checkpoint

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"strings"
	"time"
)

// DefaultQuiesceTimeout is used by [Coordinator.Checkpoint] and
// [Coordinator.Restore] when a [Quiescer] is configured with a zero timeout.
const DefaultQuiesceTimeout = 10 * time.Second

const maxQuiesceResponseBytes = 4096

// Quiescer suspends and resumes in-process instrumentation (such as CUPTI
// profiling subscribers) around a CUDA checkpoint and restore lifecycle.
//
// Implementations must be safe to call before [Driver.Lock] and after
// [Driver.Unlock] (or during rollback when a failed checkpoint returns the
// process to [StateRunning]).
type Quiescer interface {
	Quiesce(ctx context.Context, pid int) error
	Resume(ctx context.Context, pid int) error
}

// SocketQuiescer implements [Quiescer] over a line-oriented Unix domain socket.
//
// For each operation, SocketQuiescer connects to the resolved Unix socket path,
// writes "quiesce\n" or "resume\n", and reads a single response line:
//   - "ok\n" succeeds;
//   - "err <reason>\n" returns an error wrapping <reason>;
//   - any other response or premature EOF returns a protocol error.
//
// The zero value of SocketQuiescer is not usable; construct one with
// [NewSocketQuiescer] or [NewSocketQuiescerFunc].
type SocketQuiescer struct {
	resolve func(pid int) string
}

// NewSocketQuiescer returns a [SocketQuiescer] that connects to socketPath for
// every PID. It returns an error if socketPath is empty.
func NewSocketQuiescer(socketPath string) (*SocketQuiescer, error) {
	if strings.TrimSpace(socketPath) == "" {
		return nil, errors.New("checkpoint: empty quiesce socket path")
	}
	return &SocketQuiescer{
		resolve: func(int) string { return socketPath },
	}, nil
}

// NewSocketQuiescerFunc returns a [SocketQuiescer] that resolves the Unix
// domain socket path for each target PID using resolve. It returns an error if
// resolve is nil.
func NewSocketQuiescerFunc(resolve func(pid int) string) (*SocketQuiescer, error) {
	if resolve == nil {
		return nil, errors.New("checkpoint: nil quiesce socket resolver")
	}
	return &SocketQuiescer{resolve: resolve}, nil
}

// Quiesce sends "quiesce\n" to the control socket for pid and waits for an
// "ok\n" acknowledgement.
func (s *SocketQuiescer) Quiesce(ctx context.Context, pid int) error {
	return s.sendCommand(ctx, pid, "quiesce")
}

// Resume sends "resume\n" to the control socket for pid and waits for an
// "ok\n" acknowledgement.
func (s *SocketQuiescer) Resume(ctx context.Context, pid int) error {
	return s.sendCommand(ctx, pid, "resume")
}

func (s *SocketQuiescer) sendCommand(ctx context.Context, pid int, cmd string) error {
	if s == nil || s.resolve == nil {
		return errors.New("checkpoint: uninitialized socket quiescer")
	}
	if err := validatePID(pid); err != nil {
		return fmt.Errorf("checkpoint %s: %w", cmd, err)
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := checkContext(ctx, cmd); err != nil {
		return err
	}

	path := s.resolve(pid)
	if strings.TrimSpace(path) == "" {
		return fmt.Errorf("checkpoint %s pid %d: empty quiesce socket path", cmd, pid)
	}

	var dialer net.Dialer
	conn, err := dialer.DialContext(ctx, "unix", path)
	if err != nil {
		return fmt.Errorf("checkpoint %s pid %d: dial %s: %w", cmd, pid, path, err)
	}
	defer conn.Close()

	if deadline, ok := ctx.Deadline(); ok {
		if err := conn.SetDeadline(deadline); err != nil {
			return fmt.Errorf("checkpoint %s pid %d: set deadline: %w", cmd, pid, err)
		}
	}
	stopCancel := context.AfterFunc(ctx, func() {
		_ = conn.SetDeadline(time.Now())
	})
	defer stopCancel()

	if _, err := io.WriteString(conn, cmd+"\n"); err != nil {
		if mapped := mapSocketContextError(ctx, cmd, pid, err); mapped != nil {
			return mapped
		}
		return fmt.Errorf("checkpoint %s pid %d: write command: %w", cmd, pid, err)
	}

	reader := bufio.NewReader(io.LimitReader(conn, maxQuiesceResponseBytes))
	line, err := reader.ReadString('\n')
	if err != nil {
		if mapped := mapSocketContextError(ctx, cmd, pid, err); mapped != nil {
			return mapped
		}
		if errors.Is(err, io.EOF) {
			return fmt.Errorf("checkpoint %s pid %d: protocol error: unexpected EOF (partial %q)", cmd, pid, line)
		}
		return fmt.Errorf("checkpoint %s pid %d: read response: %w", cmd, pid, err)
	}

	if line == "ok\n" {
		return nil
	}
	if strings.HasPrefix(line, "err ") {
		reason := strings.TrimSuffix(strings.TrimPrefix(line, "err "), "\n")
		if strings.TrimSpace(reason) == "" {
			return fmt.Errorf("checkpoint %s pid %d: protocol error: empty error reason", cmd, pid)
		}
		return fmt.Errorf("checkpoint %s pid %d: remote error: %w", cmd, pid, errors.New(reason))
	}
	return fmt.Errorf("checkpoint %s pid %d: protocol error: unexpected response %q", cmd, pid, line)
}

func mapSocketContextError(ctx context.Context, cmd string, pid int, err error) error {
	if ctxErr := ctx.Err(); ctxErr != nil {
		return fmt.Errorf("checkpoint %s pid %d: %w", cmd, pid, ctxErr)
	}
	var netErr net.Error
	if errors.As(err, &netErr) && netErr.Timeout() {
		if _, hasDeadline := ctx.Deadline(); hasDeadline {
			return fmt.Errorf("checkpoint %s pid %d: %w: %w", cmd, pid, context.DeadlineExceeded, err)
		}
	}
	return nil
}

func withQuiesceTimeout(ctx context.Context, timeout time.Duration) (context.Context, context.CancelFunc) {
	if ctx == nil {
		ctx = context.Background()
	}
	if timeout == 0 {
		timeout = DefaultQuiesceTimeout
	}
	return context.WithTimeout(ctx, timeout)
}

func resumeDetached(ctx context.Context, q Quiescer, pid int, timeout time.Duration) error {
	if q == nil {
		return nil
	}
	base := context.Background()
	if ctx != nil {
		base = context.WithoutCancel(ctx)
	}
	rCtx, cancel := withQuiesceTimeout(base, timeout)
	defer cancel()
	if err := q.Resume(rCtx, pid); err != nil {
		return fmt.Errorf("rollback pid %d: resume: %w", pid, err)
	}
	return nil
}
