package scored

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/experiment"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/internal/scoredwire"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/launchjoin"
)

const childModeEnv = "GO_TEST_GATE7_PIPE_CHILD"

func TestProcessWorkerHelper(t *testing.T) {
	mode := os.Getenv(childModeEnv)
	if mode == "" {
		return
	}
	if err := runWireFixture(mode); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	os.Exit(0)
}

func runWireFixture(mode string) error {
	role := launchjoin.Role(strings.TrimSuffix(mode, "-bad"))
	in := os.NewFile(uintptr(scoredwire.RequestFD), "requests")
	out := os.NewFile(uintptr(scoredwire.ReplyFD), "replies")
	defer in.Close()
	defer out.Close()
	nonce := strings.Repeat("a", 32)
	ready := scoredwire.Ready{
		Role: role, Nonce: nonce, FixtureSHA256: testDigest, ToolsSHA256: testDigest,
		ToolSHA256: testDigest, DeviceOrdinal: 0, DeviceName: "NVIDIA GB10", Major: 12, Minor: 1,
	}
	if err := scoredwire.WriteReady(out, ready); err != nil {
		return err
	}
	var n uint64
	for {
		req, err := scoredwire.ReadRequest(in)
		if errors.Is(err, io.EOF) {
			return scoredwire.WriteDone(out, scoredwire.Done{Role: role, Nonce: nonce, Completed: n})
		}
		if err != nil {
			return err
		}
		n++
		key := scoredwire.Key(req)
		if mode == "nvbit-bad" {
			key.InputSHA256 = testDigest
		}
		reply := scoredwire.Reply{Key: key, Role: role, Nonce: nonce, Output: req.Input.Reference()}
		if role == launchjoin.RouteA {
			reply.Accesses = 64
		} else {
			reply.Blocks = []uint16{1}
			reply.SnapshotSHA256 = testDigest
		}
		if err := scoredwire.WriteReply(out, reply); err != nil {
			return err
		}
	}
}

func TestPipeWorkersJoinOrRejectMutant(t *testing.T) {
	for _, tt := range []struct {
		name string
		peer string
	}{
		{"valid", "nvbit"},
		{"bad_key", "nvbit-bad"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			nonce := strings.Repeat("a", 32)
			cfg, _, _ := fixture(nonce)
			first := scoredwire.Key(scoredwire.Request{Ordinal: 1})
			cfg.Kernel, cfg.Grid, cfg.Block = first.Kernel, first.Grid, first.Block
			dir := t.TempDir()
			start := func(role launchjoin.Role, mode string) *pipeWorker {
				t.Helper()
				log, err := os.Create(filepath.Join(dir, mode+".log"))
				if err != nil {
					t.Fatal(err)
				}
				cmd := exec.CommandContext(t.Context(), os.Args[0], "-test.run=^TestProcessWorkerHelper$")
				cmd.Env = append(os.Environ(), childModeEnv+"="+mode)
				w, err := startPipeWorker(cmd, log, role, nonce)
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(func() {
					select {
					case <-w.exit:
					default:
						if err := w.Abort(context.Background()); err != nil {
							t.Error(err)
						}
					}
				})
				return w
			}
			a, b := start(launchjoin.RouteA, "route-a"), start(launchjoin.NVBit, tt.peer)
			receipt, err := RunSmoke(t.Context(), filepath.Join(dir, "arm"), cfg, a, b,
				func(n uint64, in experiment.Input) launchjoin.Key {
					return scoredwire.Key(scoredwire.Request{Ordinal: n, Input: in})
				})
			if tt.name == "bad_key" {
				if err == nil || !strings.Contains(err.Error(), "launch identity differs") || receipt.Joined != 0 || receipt.Result.Complete {
					t.Fatalf("receipt=%+v err=%v", receipt, err)
				}
			} else if err != nil || receipt.Joined != cfg.Experiment.Count || !receipt.Result.Complete {
				t.Fatalf("receipt=%+v err=%v", receipt, err)
			}
		})
	}
}

func TestRunProcessSmokeRequiresInheritedLease(t *testing.T) {
	t.Setenv("GPU_LOCK_HELD", "")
	cfg, _, _ := fixture(strings.Repeat("a", 32))
	dir := filepath.Join(t.TempDir(), "unopened")
	if _, err := RunProcessSmoke(t.Context(), dir, cfg, Artifacts{}); err == nil || !strings.Contains(err.Error(), "lock not inherited") {
		t.Fatalf("missing lease error = %v", err)
	}
	if _, err := os.Stat(dir); !os.IsNotExist(err) {
		t.Fatalf("receipt directory changed before verifying lease: %v", err)
	}
}
