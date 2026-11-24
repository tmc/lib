package checkpoint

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
	"testing"
	"time"
)

func shortSocketPath(t *testing.T, name string) string {
	t.Helper()
	dir, err := os.MkdirTemp("", "ckq-")
	if err != nil {
		t.Fatalf("mkdtemp: %v", err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(dir) })
	return filepath.Join(dir, name)
}

func startTestUnixServer(t *testing.T, sockPath string, handler func(conn net.Conn)) {
	t.Helper()
	ln, err := net.Listen("unix", sockPath)
	if err != nil {
		t.Fatalf("net.Listen unix %s: %v", sockPath, err)
	}
	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		for {
			conn, err := ln.Accept()
			if err != nil {
				return
			}
			wg.Add(1)
			go func(c net.Conn) {
				defer wg.Done()
				defer c.Close()
				handler(c)
			}(conn)
		}
	}()
	t.Cleanup(func() {
		_ = ln.Close()
		wg.Wait()
	})
}

func TestNewSocketQuiescerValidation(t *testing.T) {
	if _, err := NewSocketQuiescer(""); err == nil {
		t.Errorf("NewSocketQuiescer(\"\"): expected error")
	}
	if _, err := NewSocketQuiescer("   "); err == nil {
		t.Errorf("NewSocketQuiescer(\"   \"): expected error")
	}
	if _, err := NewSocketQuiescerFunc(nil); err == nil {
		t.Errorf("NewSocketQuiescerFunc(nil): expected error")
	}

	var zero SocketQuiescer
	if err := zero.Quiesce(context.Background(), 123); err == nil {
		t.Errorf("zero SocketQuiescer.Quiesce: expected error")
	}
	if err := zero.Resume(context.Background(), 123); err == nil {
		t.Errorf("zero SocketQuiescer.Resume: expected error")
	}

	q, err := NewSocketQuiescerFunc(func(int) string { return "" })
	if err != nil {
		t.Fatalf("NewSocketQuiescerFunc: %v", err)
	}
	if err := q.Quiesce(context.Background(), 0); err == nil {
		t.Errorf("Quiesce(pid=0): expected error")
	}
	if err := q.Quiesce(context.Background(), 123); err == nil {
		t.Errorf("Quiesce with empty resolved path: expected error")
	}
}

func TestSocketQuiescerRoundTrip(t *testing.T) {
	sockPath := shortSocketPath(t, "q.sock")
	var mu sync.Mutex
	var gotCmds []string

	startTestUnixServer(t, sockPath, func(conn net.Conn) {
		r := bufio.NewReader(conn)
		line, err := r.ReadString('\n')
		if err != nil {
			return
		}
		mu.Lock()
		gotCmds = append(gotCmds, line)
		mu.Unlock()
		switch line {
		case "quiesce\n":
			_, _ = io.WriteString(conn, "ok\n")
		case "resume\n":
			_, _ = io.WriteString(conn, "ok\n")
		default:
			_, _ = io.WriteString(conn, "err unknown command\n")
		}
	})

	q, err := NewSocketQuiescer(sockPath)
	if err != nil {
		t.Fatalf("NewSocketQuiescer: %v", err)
	}
	ctx := context.Background()
	if err := q.Quiesce(ctx, 4242); err != nil {
		t.Fatalf("Quiesce: %v", err)
	}
	if err := q.Resume(ctx, 4242); err != nil {
		t.Fatalf("Resume: %v", err)
	}

	mu.Lock()
	defer mu.Unlock()
	if len(gotCmds) != 2 || gotCmds[0] != "quiesce\n" || gotCmds[1] != "resume\n" {
		t.Errorf("server received commands = %q, want [\"quiesce\\n\" \"resume\\n\"]", gotCmds)
	}
}

func TestSocketQuiescerResolverPerPID(t *testing.T) {
	dir, err := os.MkdirTemp("", "ckq-pid-")
	if err != nil {
		t.Fatalf("mkdtemp: %v", err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(dir) })

	sock1 := filepath.Join(dir, "101.sock")
	sock2 := filepath.Join(dir, "202.sock")

	startTestUnixServer(t, sock1, func(conn net.Conn) {
		_, _ = bufio.NewReader(conn).ReadString('\n')
		_, _ = io.WriteString(conn, "ok\n")
	})
	startTestUnixServer(t, sock2, func(conn net.Conn) {
		_, _ = bufio.NewReader(conn).ReadString('\n')
		_, _ = io.WriteString(conn, "err already quiesced\n")
	})

	q, err := NewSocketQuiescerFunc(func(pid int) string {
		return filepath.Join(dir, fmt.Sprintf("%d.sock", pid))
	})
	if err != nil {
		t.Fatalf("NewSocketQuiescerFunc: %v", err)
	}

	if err := q.Quiesce(context.Background(), 101); err != nil {
		t.Fatalf("Quiesce(101): %v", err)
	}
	err = q.Quiesce(context.Background(), 202)
	if err == nil || !strings.Contains(err.Error(), "already quiesced") {
		t.Errorf("Quiesce(202) = %v, want error containing %q", err, "already quiesced")
	}
}

func TestSocketQuiescerTimeoutAndCancel(t *testing.T) {
	t.Run("deadline_exceeded", func(t *testing.T) {
		sockPath := shortSocketPath(t, "timeout.sock")
		unblock := make(chan struct{})
		defer close(unblock)

		startTestUnixServer(t, sockPath, func(conn net.Conn) {
			_, _ = bufio.NewReader(conn).ReadString('\n')
			<-unblock
		})

		q, err := NewSocketQuiescer(sockPath)
		if err != nil {
			t.Fatalf("NewSocketQuiescer: %v", err)
		}
		ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
		defer cancel()

		err = q.Quiesce(ctx, 100)
		if !errors.Is(err, context.DeadlineExceeded) {
			t.Errorf("Quiesce timeout error = %v, want context.DeadlineExceeded", err)
		}
	})

	t.Run("explicit_cancel", func(t *testing.T) {
		sockPath := shortSocketPath(t, "cancel.sock")
		accepted := make(chan struct{}, 1)
		unblock := make(chan struct{})
		defer close(unblock)

		startTestUnixServer(t, sockPath, func(conn net.Conn) {
			_, _ = bufio.NewReader(conn).ReadString('\n')
			select {
			case accepted <- struct{}{}:
			default:
			}
			<-unblock
		})

		q, err := NewSocketQuiescer(sockPath)
		if err != nil {
			t.Fatalf("NewSocketQuiescer: %v", err)
		}
		ctx, cancel := context.WithCancel(context.Background())
		go func() {
			<-accepted
			cancel()
		}()

		err = q.Resume(ctx, 100)
		if !errors.Is(err, context.Canceled) {
			t.Errorf("Resume cancel error = %v, want context.Canceled", err)
		}
	})
}

func TestSocketQuiescerMalformedResponses(t *testing.T) {
	cases := []struct {
		name     string
		response string
		wantSub  string
	}{
		{"immediate_eof", "", "protocol error"},
		{"ok_without_newline", "ok", "protocol error"},
		{"uppercase_ok", "OK\n", "protocol error"},
		{"crlf_ok", "ok\r\n", "protocol error"},
		{"err_without_reason", "err\n", "protocol error"},
		{"err_blank_reason", "err   \n", "protocol error"},
		{"garbage_line", "wat\n", "protocol error"},
		{"oversized_no_newline", strings.Repeat("x", maxQuiesceResponseBytes+64), "protocol error"},
		{"remote_error_wrapped", "err cupti flush failed\n", "cupti flush failed"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			sockPath := shortSocketPath(t, "m.sock")
			startTestUnixServer(t, sockPath, func(conn net.Conn) {
				_, _ = bufio.NewReader(conn).ReadString('\n')
				if tc.response != "" {
					_, _ = io.WriteString(conn, tc.response)
				}
			})

			q, err := NewSocketQuiescer(sockPath)
			if err != nil {
				t.Fatalf("NewSocketQuiescer: %v", err)
			}
			err = q.Quiesce(context.Background(), 555)
			if err == nil {
				t.Fatalf("Quiesce(%s): expected error, got nil", tc.name)
			}
			if !strings.Contains(err.Error(), tc.wantSub) {
				t.Errorf("Quiesce(%s) error = %q, want substring %q", tc.name, err.Error(), tc.wantSub)
			}
		})
	}
}
