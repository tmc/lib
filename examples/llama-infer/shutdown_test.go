package main

import (
	"bufio"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"strings"
	"syscall"
	"testing"
	"time"
)

// TestServeSignalShutdown runs serve in a child process, holds a streaming
// request open, sends SIGTERM, and checks that the stream ends and the child
// exits with status 0 well within the shutdown timeout.
func TestServeSignalShutdown(t *testing.T) {
	if os.Getenv("LLAMA_INFER_SERVE_CHILD") == "1" {
		serveChild()
		return
	}
	cmd := exec.Command(os.Args[0], "-test.run=^TestServeSignalShutdown$", "-test.count=1")
	cmd.Env = append(os.Environ(), "LLAMA_INFER_SERVE_CHILD=1")
	cmd.Stderr = os.Stderr
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatal(err)
	}
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	defer cmd.Process.Kill()

	lines := bufio.NewScanner(stdout)
	var addr string
	for lines.Scan() {
		if a, ok := strings.CutPrefix(lines.Text(), "listening "); ok {
			addr = a
			break
		}
	}
	if addr == "" {
		t.Fatalf("child did not report its address: %v", lines.Err())
	}
	go io.Copy(io.Discard, stdout)

	resp, err := http.Get("http://" + addr + "/stream")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	body := bufio.NewReader(resp.Body)
	if line, err := body.ReadString('\n'); err != nil || line != "token\n" {
		t.Fatalf("first stream line = %q, %v", line, err)
	}

	start := time.Now()
	if err := cmd.Process.Signal(syscall.SIGTERM); err != nil {
		t.Fatal(err)
	}
	streamDone := make(chan error, 1)
	go func() {
		_, err := io.Copy(io.Discard, body)
		streamDone <- err
	}()
	exited := make(chan error, 1)
	go func() { exited <- cmd.Wait() }()

	const limit = 3 * time.Second // below shutdownTimeout: the stream must end, not time out
	select {
	case err := <-exited:
		if err != nil {
			t.Fatalf("child exit: %v", err)
		}
	case <-time.After(limit):
		t.Fatalf("child still running %v after SIGTERM", limit)
	}
	select {
	case <-streamDone:
	case <-time.After(time.Second):
		t.Fatal("stream did not end after shutdown")
	}
	if d := time.Since(start); d > limit {
		t.Fatalf("shutdown took %v", d)
	}
	if _, err := net.DialTimeout("tcp", addr, time.Second); err == nil {
		t.Fatal("listener still accepting after shutdown")
	}
}

// serveChild serves a stream that ends only when its request is canceled,
// using the same signal handling as main.
func serveChild() {
	ctx, stop := notifyShutdown()
	defer stop()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(2)
	}
	mux := http.NewServeMux()
	mux.HandleFunc("/stream", func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, "token\n")
		w.(http.Flusher).Flush()
		<-r.Context().Done()
	})
	fmt.Printf("listening %s\n", ln.Addr())
	if err := serve(ctx, ln, mux); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
