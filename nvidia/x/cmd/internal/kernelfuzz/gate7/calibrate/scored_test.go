package main

import (
	"errors"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/internal/attachenv"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/internal/scoredwire"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/launchjoin"
)

func TestArithmeticRefusesBeforeCUDA(t *testing.T) {
	for _, key := range []string{"LD_PRELOAD", "CUDA_INJECTION64_PATH", "GATE7_ATTACH_DIAGNOSTIC",
		"GATE7_ORDER_DIAGNOSTIC", "GPU_LOCK_HELD", attachenv.StagedInjection, scoredwire.NVBitToolPathEnv} {
		t.Setenv(key, "")
	}
	t.Setenv("GPU_LOCKDIR", filepath.Join(t.TempDir(), "lock"))
	dir := filepath.Join(t.TempDir(), "uncreated")
	err := run("no fixture", "no tool", "scored-route-a", dir)
	if err == nil || !strings.Contains(err.Error(), "arithmetic-requests") {
		t.Fatalf("run after lock.Ensure = %v, want pipe configuration error", err)
	}
	t.Setenv(scoredwire.NVBitToolPathEnv, "/unexpected/tool.so")
	err = run("no fixture", "no tool", "scored-route-a", dir)
	if err == nil || !strings.Contains(err.Error(), "co-attachment refused before CUDA initialization") {
		t.Fatalf("run with two tools = %v", err)
	}
	if _, err := os.Stat(dir); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("unexpected receipt directory: %v", err)
	}
}

func TestArithmeticSession(t *testing.T) {
	for _, tc := range []struct {
		name          string
		expectedError string
	}{
		{"done", ""},
		{"duplicate", "arithmetic launch ordinal 1, want 2"},
		{"truncated", "unexpected EOF"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			requests, send, err := os.Pipe()
			if err != nil {
				t.Fatal(err)
			}
			defer requests.Close()
			defer send.Close()
			receive, replies, err := os.Pipe()
			if err != nil {
				t.Fatal(err)
			}
			defer receive.Close()
			defer replies.Close()
			deadline := time.Now().Add(5 * time.Second)
			if err := send.SetWriteDeadline(deadline); err != nil {
				t.Fatal(err)
			}
			if err := receive.SetReadDeadline(deadline); err != nil {
				t.Fatal(err)
			}

			child := exec.CommandContext(t.Context(), os.Args[0], "-test.run=^TestArithmeticSessionChild$")
			child.Env = append(os.Environ(), "GATE7_TEST_WIRE_CHILD=1")
			child.ExtraFiles = []*os.File{requests, replies}
			log := new(strings.Builder)
			child.Stdout, child.Stderr = log, log
			if err := child.Start(); err != nil {
				t.Fatal(err)
			}
			defer func() {
				if child.ProcessState == nil {
					child.Process.Kill()
					child.Wait()
				}
			}()
			requests.Close()
			replies.Close()
			ready, err := scoredwire.ReadReady(receive)
			if err != nil || ready != fakeReady() {
				t.Fatalf("ready = %+v, %v", ready, err)
			}
			request := scoredwire.Request{Ordinal: 1}
			if err := scoredwire.WriteRequest(send, request); err != nil {
				t.Fatal(err)
			}
			reply, err := scoredwire.ReadReply(receive)
			if err != nil || reply.Key != scoredwire.Key(request) || reply.Accesses != 32 {
				t.Fatalf("reply = %+v, %v", reply, err)
			}
			switch tc.name {
			case "duplicate":
				if err := scoredwire.WriteRequest(send, request); err != nil {
					t.Fatal(err)
				}
			case "truncated":
				send.Write([]byte{1})
			}
			send.Close()
			done, err := scoredwire.ReadDone(receive)
			if tc.expectedError != "" {
				if err != io.EOF {
					t.Fatalf("done from failed child = %+v, %v", done, err)
				}
				if err := child.Wait(); err == nil || !strings.Contains(log.String(), tc.expectedError) {
					t.Fatalf("child exit = %v\n%s", err, log)
				}
				return
			}
			if err != nil || done != (scoredwire.Done{Role: ready.Role, Nonce: ready.Nonce, Completed: 1}) {
				t.Fatalf("done = %+v, %v", done, err)
			}
			buf := make([]byte, 1)
			if n, err := receive.Read(buf); n != 0 || err != io.EOF {
				t.Fatalf("stream end = %d, %v", n, err)
			}
			if err := child.Wait(); err != nil {
				t.Fatalf("child exit = %v\n%s", err, log)
			}
		})
	}
}

func fakeReady() scoredwire.Ready {
	return scoredwire.Ready{
		Role: launchjoin.RouteA, Nonce: strings.Repeat("b", 32),
		FixtureSHA256: strings.Repeat("c", 64), ToolSHA256: strings.Repeat("d", 64), ToolsSHA256: strings.Repeat("e", 64),
		DeviceOrdinal: 0, DeviceName: "GB10 fixture", Major: 12, Minor: 1,
	}
}

func TestArithmeticSessionChild(t *testing.T) {
	if os.Getenv("GATE7_TEST_WIRE_CHILD") != "1" {
		t.Skip("wire fixture child")
	}
	requests, err := openPipe(scoredwire.RequestFD, "arithmetic-requests")
	if err != nil {
		t.Fatal(err)
	}
	defer requests.Close()
	replies, err := openPipe(scoredwire.ReplyFD, "arithmetic-replies")
	if err != nil {
		t.Fatal(err)
	}
	defer replies.Close()
	ready := fakeReady()
	err = serveArithmetic(requests, replies, ready, func(request scoredwire.Request) (scoredwire.Reply, error) {
		return scoredwire.Reply{Role: ready.Role, Nonce: ready.Nonce, Key: scoredwire.Key(request), Accesses: 32}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
}

func TestTimingProtocolDigest(t *testing.T) {
	protocolPath := filepath.Join(t.TempDir(), "protocol.json")
	pinned := []byte(`{"launches_per_arm":100000}`)
	if err := os.WriteFile(protocolPath, pinned, 0o600); err != nil {
		t.Fatal(err)
	}
	want := digest(pinned)
	t.Setenv(scoredwire.ProtocolPathEnv, protocolPath)
	t.Setenv(scoredwire.ProtocolSHA256Env, want)
	if got, err := timingProtocolDigest(); err != nil || got != want {
		t.Fatalf("timing protocol pin = %q, %v; want %q", got, err, want)
	}
	if err := os.WriteFile(protocolPath, []byte(`{"launches_per_arm":100001}`), 0o600); err != nil {
		t.Fatal(err)
	}
	if got, err := timingProtocolDigest(); err == nil || got != "" {
		t.Fatalf("mutated timing protocol pin = %q, %v; want rejection", got, err)
	}
}

func TestTimingRefusesEarlyEOF(t *testing.T) {
	requests, send, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	defer requests.Close()
	if err := send.Close(); err != nil {
		t.Fatal(err)
	}
	receive, replies, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	defer receive.Close()
	defer replies.Close()

	ready := fakeReady()
	ready.Mode = scoredwire.Timing
	ready.ProtocolSHA256 = strings.Repeat("e", 64)
	err = serveArithmetic(requests, replies, ready, func(request scoredwire.Request) (scoredwire.Reply, error) {
		t.Fatal("early EOF resulted in unexpected launch")
		return scoredwire.Reply{}, nil
	})
	if err == nil || !strings.Contains(err.Error(), "completed 0 launches, want 100000") {
		t.Fatalf("serve early timing EOF = %v; want exact-count refusal", err)
	}
	if err := replies.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := ready.Mode.ReadReady(receive); err != nil {
		t.Fatal(err)
	}
	if _, err := ready.Mode.ReadDone(receive); err != io.EOF {
		t.Fatalf("unexpected done frame after early EOF: %v", err)
	}
}
