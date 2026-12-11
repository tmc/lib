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
	roleName, variant, _ := strings.Cut(mode, ":")
	role := launchjoin.Role(roleName)
	if variant == "extra" {
		f := os.NewFile(uintptr(scoredwire.ReplyFD+1), "artifact")
		defer f.Close()
		data, err := io.ReadAll(f)
		if err != nil || string(data) != "owned artifact" {
			return fmt.Errorf("extra descriptor: %q, %v", data, err)
		}
	}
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
			done := scoredwire.Done{Role: role, Nonce: nonce, Completed: n}
			switch variant {
			case "bad_count":
				done.Completed--
			case "bad_identity":
				done.Nonce = strings.Repeat("c", 32)
			}
			if err := scoredwire.WriteDone(out, done); err != nil {
				return err
			}
			switch variant {
			case "trailing":
				_, err := out.Write([]byte{1})
				return err
			case "nonzero_exit":
				return errors.New("fixture failure after Done")
			}
			return nil
		}
		if err != nil {
			return err
		}
		n++
		key := scoredwire.Key(req)
		if variant == "bad_key" {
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
		name       string
		peer       string
		wantError  string
		wantJoined int
	}{
		{"valid", "nvbit", "", 14},
		{"bad_key", "nvbit:bad_key", "launch identity differs", 0},
		{"bad_count", "nvbit:bad_count", "closure differs from plan", 14},
		{"bad_identity", "nvbit:bad_identity", "closure differs from plan", 14},
		{"trailing", "nvbit:trailing", "expected fixture stream EOF", 14},
		{"nonzero_exit", "nvbit:nonzero_exit", "exit status 1", 14},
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
				if mode == "route-a:extra" {
					path := filepath.Join(dir, "artifact")
					if err := os.WriteFile(path, []byte("owned artifact"), 0o600); err != nil {
						t.Fatal(err)
					}
					f, err := os.Open(path)
					if err != nil {
						t.Fatal(err)
					}
					defer f.Close()
					cmd.ExtraFiles = []*os.File{f}
				}
				w, err := startPipeWorker(cmd, log, role, nonce, scoredwire.Smoke)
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
			a, b := start(launchjoin.RouteA, "route-a:extra"), start(launchjoin.NVBit, tt.peer)
			receipt, err := RunSmoke(t.Context(), filepath.Join(dir, "arm"), cfg, a, b,
				func(n uint64, in experiment.Input) launchjoin.Key {
					return scoredwire.Key(scoredwire.Request{Ordinal: n, Input: in})
				})
			if tt.wantError != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantError) || receipt.Joined != tt.wantJoined || receipt.Result.Complete {
					t.Fatalf("receipt=%+v err=%v", receipt, err)
				}
			} else if err != nil || receipt.Joined != cfg.Experiment.Count || !receipt.Result.Complete {
				t.Fatalf("receipt=%+v err=%v", receipt, err)
			}
		})
	}
}

func TestRunProcessSmokeRequiresInheritedLease(t *testing.T) {
	t.Setenv("GPU_LOCKDIR", filepath.Join(t.TempDir(), "lock"))
	t.Setenv("GPU_LOCK_HELD", "")
	cfg, _, _ := fixture(strings.Repeat("a", 32))
	dir := filepath.Join(t.TempDir(), "unopened")
	if _, err := RunProcessSmoke(t.Context(), dir, cfg, nil); err == nil || !strings.Contains(err.Error(), "requires a sealed set") {
		t.Fatalf("expected sealed-set error after lock.Ensure, got = %v", err)
	}
	if _, err := os.Stat(dir); !os.IsNotExist(err) {
		t.Fatalf("receipt directory changed before verifying inputs: %v", err)
	}
}

func TestRuntimeEnvAllowsOnlyFixtureRuntime(t *testing.T) {
	values := map[string]string{
		"HOME": "/owned/home", "GPU_LOCK_HELD": "100", "GPU_LOCKDIR": "/owned/lock",
		"CUDA_VISIBLE_DEVICES": "0", "LD_AUDIT": "/unwanted", "LD_LIBRARY_PATH": "/unwanted",
		"LD_PRELOAD": "/unwanted", "SANITIZER_LIB_PATH": "/unwanted", "CODEGEN_SKIP_BINDINGS": "1",
	}
	got := strings.Join(runtimeEnv(func(key string) string { return values[key] }), " ")
	if strings.Contains(got, "unwanted") || strings.Contains(got, "CODEGEN") ||
		!strings.Contains(got, "GPU_LOCK_HELD=100") || !strings.Contains(got, "CUDA_VISIBLE_DEVICES=0") {
		t.Fatalf("runtime environment = %s", got)
	}
}
