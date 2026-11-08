package ncclboot

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/nccl"
)

// fakeID returns a deterministic 128-byte id distinct for each seed.
func fakeID(seed byte) nccl.UniqueId {
	var id nccl.UniqueId
	for i := range id.Internal {
		id.Internal[i] = seed ^ byte(i*7+1)
	}
	return id
}

func idFunc(id nccl.UniqueId) func() (nccl.UniqueId, error) {
	return func() (nccl.UniqueId, error) { return id, nil }
}

func listenLoopback(t *testing.T) net.Listener {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	return ln
}

// freePort returns a loopback address nothing listens on.
func freePort(t *testing.T) string {
	t.Helper()
	ln := listenLoopback(t)
	addr := ln.Addr().String()
	ln.Close()
	return addr
}

type shared struct {
	id  nccl.UniqueId
	err error
}

// runRanks runs ShareID for each config in its own goroutine. Rank 0
// serves on ln if ln is not nil.
func runRanks(cfgs []Config, id nccl.UniqueId, ln net.Listener) []shared {
	out := make([]shared, len(cfgs))
	var wg sync.WaitGroup
	for i, cfg := range cfgs {
		wg.Add(1)
		go func() {
			defer wg.Done()
			var l net.Listener
			if cfg.Rank == 0 {
				l = ln
			}
			out[i].id, out[i].err = shareID(context.Background(), cfg, idFunc(id), l)
		}()
	}
	wg.Wait()
	return out
}

func configs(nranks int, addr string, timeout time.Duration) []Config {
	cfgs := make([]Config, nranks)
	for r := range cfgs {
		cfgs[r] = Config{Rank: r, NRanks: nranks, LocalRank: r, RootAddr: addr, LaunchID: "launch-a", Timeout: timeout}
	}
	return cfgs
}

func TestShareIDThreeRanks(t *testing.T) {
	ln := listenLoopback(t)
	want := fakeID(0x5a)
	got := runRanks(configs(3, ln.Addr().String(), 5*time.Second), want, ln)
	for r, g := range got {
		if g.err != nil {
			t.Fatalf("rank %d: %v", r, g.err)
		}
		if g.id != want {
			t.Fatalf("rank %d id = %x..., want %x...", r, g.id.Internal[:8], want.Internal[:8])
		}
	}
}

// TestShareIDRanksBeforeRoot starts the clients before the root listens,
// so they must retry their dials.
func TestShareIDRanksBeforeRoot(t *testing.T) {
	addr := freePort(t)
	cfgs := configs(3, addr, 5*time.Second)
	want := fakeID(0x11)
	var wg sync.WaitGroup
	got := make([]shared, 3)
	for r := 1; r < 3; r++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			got[r].id, got[r].err = ShareID(context.Background(), cfgs[r], nil)
		}()
	}
	time.Sleep(300 * time.Millisecond)
	cfgs[0].ListenAddr = addr
	got[0].id, got[0].err = ShareID(context.Background(), cfgs[0], idFunc(want))
	wg.Wait()
	for r, g := range got {
		if g.err != nil {
			t.Fatalf("rank %d: %v", r, g.err)
		}
		if g.id != want {
			t.Fatalf("rank %d got a different id", r)
		}
	}
}

// TestShareIDMismatch checks that a client from a different launch shape
// fails on both sides, with an error naming the mismatch.
func TestShareIDMismatch(t *testing.T) {
	tests := []struct {
		name     string
		mutate   func(*Config)
		wantRoot string
		wantRank string
	}{
		{"nranks", func(c *Config) { c.NRanks = 4 }, "rank 1: nranks 4, want 3", "nranks 4, want 3"},
		{"launch id", func(c *Config) { c.LaunchID = "launch-b" }, `launch id "launch-b", want "launch-a"`, "refused by root"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ln := listenLoopback(t)
			cfgs := configs(3, ln.Addr().String(), 3*time.Second)
			tt.mutate(&cfgs[1])
			got := runRanks(cfgs, fakeID(1), ln)
			if err := got[0].err; err == nil || !strings.Contains(err.Error(), tt.wantRoot) {
				t.Errorf("root error = %v, want %q", err, tt.wantRoot)
			}
			if err := got[1].err; err == nil || !strings.Contains(err.Error(), tt.wantRank) {
				t.Errorf("rank 1 error = %v, want %q", err, tt.wantRank)
			}
		})
	}
}

// TestServeRefusesRawHello sends hand-built hellos the Config type cannot
// produce, such as a foreign magic or a duplicate rank.
func TestServeRefusesRawHello(t *testing.T) {
	good := frame{kind: kindHello, nranks: 3, rank: 1, launch: "launch-a"}
	tests := []struct {
		name  string
		hello []byte
		want  string
	}{
		{"magic", append([]byte("NOTNCCLB"), good.encode()[8:]...), `bad magic "NOTNCCLB"`},
		{"version", func() []byte { b := good.encode(); b[9] = 9; return b }(), "protocol version 9, want 1"},
		{"kind", frame{kind: kindID, nranks: 3, rank: 1, launch: "launch-a"}.encode(), "frame kind 2, want hello"},
		{"rank zero", frame{kind: kindHello, nranks: 3, rank: 0, launch: "launch-a"}.encode(), "rank 0 out of range [1, 3)"},
		{"rank too large", frame{kind: kindHello, nranks: 3, rank: 3, launch: "launch-a"}.encode(), "rank 3 out of range"},
		{"duplicate", nil, "rank 1 joined twice"},
		{"truncated", good.encode()[:12], "read frame header"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ln := listenLoopback(t)
			cfg := configs(3, ln.Addr().String(), 3*time.Second)[0]
			errc := make(chan error, 1)
			ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
			defer cancel()
			go func() {
				errc <- serveID(ctx, ln, cfg, fakeID(2))
			}()
			send := func(b []byte, closeWrite bool) frame {
				c, err := net.Dial("tcp", ln.Addr().String())
				if err != nil {
					t.Fatal(err)
				}
				defer c.Close()
				c.Write(b)
				if closeWrite {
					c.(*net.TCPConn).CloseWrite()
				}
				f, _ := readFrame(c)
				return f
			}
			if tt.hello == nil {
				if f := send(good.encode(), false); f.kind != kindID {
					t.Fatalf("first hello got kind %d, want id", f.kind)
				}
				tt.hello = good.encode()
			}
			reply := send(tt.hello, true)
			err := <-errc
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("serveID error = %v, want %q", err, tt.want)
			}
			if reply.kind != kindRefuse || !strings.Contains(string(reply.payload), tt.want) {
				t.Fatalf("reply = kind %d %q, want refusal %q", reply.kind, reply.payload, tt.want)
			}
		})
	}
}

// TestFetchRefusesForeignRoot points a rank at a server that is not an
// ncclboot root, or answers for another launch.
func TestFetchRefusesForeignRoot(t *testing.T) {
	cfg := Config{Rank: 1, NRanks: 2, Timeout: 3 * time.Second, LaunchID: "launch-a"}
	tests := []struct {
		name  string
		reply []byte
		want  string
	}{
		{"http", []byte("HTTP/1.1 400 Bad Request\r\n\r\n"), `bad magic "HTTP/1.1"`},
		{"nranks", frame{kind: kindID, nranks: 3, rank: 1, launch: "launch-a", payload: make([]byte, 128)}.encode(), "nranks 3, want 2"},
		{"short id", frame{kind: kindID, nranks: 2, rank: 1, launch: "launch-a", payload: make([]byte, 64)}.encode(), "id is 64 bytes, want 128"},
		{"refusal", frame{kind: kindRefuse, nranks: 2, rank: 1, launch: "launch-a", payload: []byte("go away")}.encode(), "refused by root: go away"},
		{"closed", nil, "read frame header: EOF"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ln := listenLoopback(t)
			defer ln.Close()
			go func() {
				c, err := ln.Accept()
				if err != nil {
					return
				}
				defer c.Close()
				readFrame(c)
				c.Write(tt.reply)
			}()
			cfg := cfg
			cfg.RootAddr = ln.Addr().String()
			_, err := ShareID(context.Background(), cfg, nil)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("ShareID error = %v, want %q", err, tt.want)
			}
		})
	}
}

func TestShareIDRootNeverAppears(t *testing.T) {
	cfg := Config{Rank: 1, NRanks: 2, RootAddr: freePort(t), Timeout: 300 * time.Millisecond}
	start := time.Now()
	_, err := ShareID(context.Background(), cfg, nil)
	took := time.Since(start)
	for _, want := range []string{"rank 1: root " + cfg.RootAddr + " never answered", "bootstrap timeout 300ms", "connection refused"} {
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("ShareID error = %v, want %q", err, want)
		}
	}
	if took > 2*time.Second {
		t.Errorf("ShareID took %v, want about 300ms", took)
	}
}

func TestShareIDRankNeverJoins(t *testing.T) {
	ln := listenLoopback(t)
	cfgs := configs(3, ln.Addr().String(), 500*time.Millisecond)
	got := runRanks(cfgs[:2], fakeID(3), ln) // rank 2 never starts
	if got[1].err != nil {
		t.Fatalf("rank 1: %v", got[1].err)
	}
	want := "2 of 3 ranks joined, missing [2]: ncclboot: bootstrap timeout 500ms"
	if err := got[0].err; err == nil || !strings.Contains(err.Error(), want) {
		t.Fatalf("root error = %v, want %q", err, want)
	}
}

func TestShareIDContextCanceled(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	cfg := Config{Rank: 1, NRanks: 2, RootAddr: freePort(t), Timeout: time.Minute}
	if _, err := ShareID(ctx, cfg, nil); !errors.Is(err, context.Canceled) {
		t.Fatalf("ShareID(canceled) = %v, want context.Canceled", err)
	}
}

func TestShareIDNewIDError(t *testing.T) {
	cfg := Config{Rank: 0, NRanks: 2, RootAddr: freePort(t)}
	fail := func() (nccl.UniqueId, error) { return nccl.UniqueId{}, errors.New("no library") }
	if _, err := ShareID(context.Background(), cfg, fail); err == nil || !strings.Contains(err.Error(), "get unique id: no library") {
		t.Fatalf("ShareID error = %v", err)
	}
}

func TestShareIDFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "id")
	// A file left by another launch must be ignored, not used.
	stale := frame{kind: kindID, nranks: 3, launch: "old", payload: make([]byte, 128)}
	if err := os.WriteFile(path, stale.encode(), 0o644); err != nil {
		t.Fatal(err)
	}
	cfgs := configs(3, "", 5*time.Second)
	for r := range cfgs {
		cfgs[r].IDFile = path
	}
	want := fakeID(4)
	got := make([]shared, 3)
	var wg sync.WaitGroup
	for r := 1; r < 3; r++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			got[r].id, got[r].err = ShareID(context.Background(), cfgs[r], nil)
		}()
	}
	time.Sleep(200 * time.Millisecond)
	got[0].id, got[0].err = ShareID(context.Background(), cfgs[0], idFunc(want))
	wg.Wait()
	for r, g := range got {
		if g.err != nil {
			t.Fatalf("rank %d: %v", r, g.err)
		}
		if g.id != want {
			t.Fatalf("rank %d read %x..., want %x...", r, g.id.Internal[:4], want.Internal[:4])
		}
	}
}

func TestShareIDFileErrors(t *testing.T) {
	dir := t.TempDir()
	tests := []struct {
		name string
		data []byte // nil: no file
		want string
	}{
		{"never written", nil, "never appeared (last error: open"},
		{"stale", frame{kind: kindID, nranks: 2, launch: "old", payload: make([]byte, 128)}.encode(), `stale launch id "old"`},
		{"nranks", frame{kind: kindID, nranks: 5, launch: "launch-a", payload: make([]byte, 128)}.encode(), "nranks 5, want 2"},
		{"garbage", []byte("not a frame at all, really"), "bad magic"},
	}
	for i, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			path := filepath.Join(dir, fmt.Sprint(i))
			if tt.data != nil {
				if err := os.WriteFile(path, tt.data, 0o644); err != nil {
					t.Fatal(err)
				}
			}
			cfg := Config{Rank: 1, NRanks: 2, IDFile: path, LaunchID: "launch-a", Timeout: 200 * time.Millisecond}
			_, err := ShareID(context.Background(), cfg, nil)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("ShareID error = %v, want %q", err, tt.want)
			}
		})
	}
}

func TestFrameRoundTrip(t *testing.T) {
	f := frame{kind: kindID, nranks: 7, rank: 3, launch: "x", payload: bytes.Repeat([]byte{5}, 128)}
	got, err := readFrame(bytes.NewReader(f.encode()))
	if err != nil {
		t.Fatal(err)
	}
	if got.kind != f.kind || got.nranks != f.nranks || got.rank != f.rank || got.launch != f.launch || !bytes.Equal(got.payload, f.payload) {
		t.Fatalf("readFrame(encode(%+v)) = %+v", f, got)
	}
}

func FuzzReadFrame(f *testing.F) {
	f.Add(frame{kind: kindHello, nranks: 2, rank: 1, launch: "a"}.encode())
	f.Fuzz(func(t *testing.T, b []byte) {
		fr, err := readFrame(bytes.NewReader(b))
		if err != nil {
			return
		}
		again, err := readFrame(bytes.NewReader(fr.encode()))
		if err != nil || again.kind != fr.kind || !bytes.Equal(again.payload, fr.payload) || again.launch != fr.launch {
			t.Fatalf("re-encode of %+v: %+v, %v", fr, again, err)
		}
	})
}
