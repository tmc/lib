//go:build linux

package ptxast_test

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/internal/replayartifact"
	"github.com/tmc/lib/nvidia/internal/testdeadline"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

type litmusNativeReceipt struct {
	ArtifactDir string                        `json:"artifact_dir,omitempty"`
	Artifacts   map[string]replayartifact.Ref `json:"artifacts,omitempty"`
	Replay      ptxast.LitmusReplay           `json:"replay"`
	Target      string                        `json:"requested_target"`
	Lease       string                        `json:"lease"`
	Assembler   string                        `json:"ptxas,omitempty"`
	CubinDigest string                        `json:"cubin_sha256,omitempty"`
	CLC         *ptxast.CLCObservation        `json:"clc,omitempty"`
	litmusObservation
	Status string `json:"status"`
	Detail string `json:"detail,omitempty"`
}

type litmusObservation struct {
	Device   string   `json:"device,omitempty"`
	Driver   int      `json:"driver_version,omitempty"`
	Observed []uint32 `json:"observed,omitempty"`
}

// TestLitmusNative requires the repository GPU lease, CUDA ptxas, exactly the
// requested capability at ordinal zero, and a fresh directory for receipts.
//
//	PTX_LITMUS_NATIVE=1 PTX_LITMUS_ARCH=sm_103a PTX_LITMUS_RECEIPTS=/path/to/new-dir gpu-lock go test ./x/isa/ptx/ptxast -run '^TestLitmusNative$' -count=1 -v
func TestLitmusNative(t *testing.T) {
	if os.Getenv("PTX_LITMUS_NATIVE") != "1" {
		t.Skip("set PTX_LITMUS_NATIVE=1 under gpu-lock to run")
	}
	target, folder := os.Getenv("PTX_LITMUS_ARCH"), os.Getenv("PTX_LITMUS_RECEIPTS")
	if (target != "sm_103a" && target != "sm_121a") || !filepath.IsAbs(folder) {
		t.Fatal("set PTX_LITMUS_ARCH to sm_103a or sm_121a and PTX_LITMUS_RECEIPTS to an absolute fresh directory")
	}
	lease := cudatest.RequireInheritedLock(t)
	if err := os.Mkdir(folder, 0700); err != nil {
		t.Fatal(err)
	}
	for _, seed := range []uint64{0, 1 << 16, 1, 2, 3} {
		t.Run(strconv.FormatUint(seed, 10), func(t *testing.T) {
			base, err := ptxast.BuildLitmusReplay(seed, "")
			if err != nil || !base.ProtocolValid {
				t.Fatalf("invalid native seed %d: %v", seed, err)
			}
			r := litmusNativeReceipt{Replay: base, Target: target, Lease: lease.String(), Status: "failed"}
			scratch := t.TempDir()
			stem := fmt.Sprintf("%s-%d", base.Family, seed)
			// Child executes one kernel. Contain a stuck device wait to this
			// process and stop the suite after a timeout or launch failure.
			ctx, cancel := context.WithTimeout(testdeadline.Context(t), 45*time.Second)
			defer cancel()
			write := func() {
				body, err := json.MarshalIndent(r, "", "  ")
				if err != nil {
					t.Fatal(err)
				}
				path := filepath.Join(folder, stem+".json")
				if err := os.WriteFile(path, append(body, '\n'), 0600); err != nil {
					t.Fatal(err)
				}
			}
			defer write()
			// This template uses cta_group::2 tensor memory, absent on GB10.
			if target == "sm_121a" && base.Family == "tcgen05" {
				r.Status, r.Detail = "unsupported", "cta_group::2 tensor memory requires the sm_10x architecture"
				return
			}
			r.Replay, err = nativeLitmusReplay(seed, target)
			if err != nil {
				r.Replay, r.Detail = base, err.Error()
				t.Fatal(err)
			}
			r.ArtifactDir = stem + ".artifacts"
			work := filepath.Join(folder, r.ArtifactDir)
			if err := os.Mkdir(work, 0700); err != nil {
				t.Fatal(err)
			}
			source, err := replayartifact.Write(work, "case.ptx", []byte(r.Replay.PTX))
			if err != nil {
				t.Fatal(err)
			}
			if source.SHA256 != r.Replay.PTXDigest {
				t.Fatal("retained PTX digest differs from replay")
			}
			r.Artifacts = map[string]replayartifact.Ref{"ptx": source}
			addr := filepath.Join(work, source.File)
			cubin := filepath.Join(scratch, "case.cubin")
			result := filepath.Join(work, "device.json")
			version, err := testdeadline.Command(ctx, "ptxas", "--version").CombinedOutput()
			r.Assembler = strings.TrimSpace(string(version))
			if err == nil {
				var out []byte
				out, err = testdeadline.Command(ctx, "ptxas", "-arch="+target, "-o", cubin, addr).CombinedOutput()
				if err != nil {
					err = fmt.Errorf("assemble: %w: %s", err, out)
				}
			}
			if err == nil {
				var image []byte
				image, err = os.ReadFile(cubin)
				if err == nil {
					ref, err := replayartifact.Write(work, "case.cubin", image)
					if err != nil {
						t.Fatal(err)
					}
					r.Artifacts["cubin"], r.CubinDigest = ref, ref.SHA256
					cmd := testdeadline.Command(ctx, os.Args[0], "-test.run=^TestLitmusNativeChild$")
					cmd.Env = append(os.Environ(), "PTX_LITMUS_CHILD="+work, "PTX_LITMUS_SEED="+strconv.FormatUint(seed, 10), "PTX_LITMUS_CUBIN_SHA256="+r.CubinDigest)
					out, childErr := cmd.CombinedOutput()
					if childErr != nil {
						err = fmt.Errorf("device child: %w: %s", childErr, out)
					}
				}
			}
			if err == nil {
				var body []byte
				body, err = os.ReadFile(result)
				if err == nil {
					err = json.Unmarshal(body, &r.litmusObservation)
				}
			}
			if err == nil {
				for _, ref := range r.Artifacts {
					if _, checkErr := replayartifact.Read(work, ref); checkErr != nil {
						err = checkErr
						break
					}
				}
			}
			if err == nil {
				if r.Replay.CLCWitness {
					var obs ptxast.CLCObservation
					obs, err = r.Replay.ObserveCLC(r.Observed)
					if err == nil {
						r.CLC = &obs
						t.Logf("CLC exact-once completions: %d, cancellation coverage: %s (%d)",
							obs.Completed, obs.Coverage, obs.Cancellations)
					}
				} else {
					err = r.Replay.CheckOutput(r.Observed)
				}
			}
			if err == nil {
				r.Status = "passed"
			} else {
				r.Detail = err.Error()
				if ctx.Err() != nil {
					r.Status = "timeout"
				}
			}
			if err != nil {
				t.Fatal(err)
			}
		})
		if t.Failed() {
			break
		}
	}
}

func nativeLitmusReplay(seed uint64, target string) (ptxast.LitmusReplay, error) {
	if seed == 2 {
		return ptxast.BuildCLCWitnessReplay(seed, target)
	}
	return ptxast.BuildLitmusReplay(seed, target)
}

func TestLitmusNativeChild(t *testing.T) {
	work := os.Getenv("PTX_LITMUS_CHILD")
	if os.Getenv("PTX_LITMUS_NATIVE") != "1" || work == "" {
		t.Skip("native litmus subprocess")
	}
	cudatest.RequireInheritedLock(t)
	seed, err := strconv.ParseUint(os.Getenv("PTX_LITMUS_SEED"), 10, 64)
	if err != nil {
		t.Fatal(err)
	}
	target := os.Getenv("PTX_LITMUS_ARCH")
	replay, err := nativeLitmusReplay(seed, target)
	if err != nil || !replay.ProtocolValid {
		t.Fatalf("invalid native seed %d: %v", seed, err)
	}
	// Verify that the input and assembled image match the parent receipt.
	input, err := replayartifact.Read(work, replayartifact.Ref{File: "case.ptx", SHA256: replay.PTXDigest})
	if err != nil || string(input) != replay.PTX {
		t.Fatalf("replay input mismatch: %v", err)
	}
	image, err := replayartifact.Read(work, replayartifact.Ref{File: "case.cubin", SHA256: os.Getenv("PTX_LITMUS_CUBIN_SHA256")})
	if err != nil {
		t.Fatal(err)
	}
	if err := driver.Load(""); err != nil {
		t.Fatal(err)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	if want := fmt.Sprintf("sm_%d%da", major, minor); target != want {
		t.Fatalf("GPU at ordinal zero has capability %s, requested %s", want, target)
	}
	name, err := dev.Name()
	if err != nil {
		t.Fatal(err)
	}
	version, err := driver.DriverGetVersion()
	if err != nil {
		t.Fatal(err)
	}
	var got []uint32
	if err := dev.WithContext(func() error {
		var err error
		got, err = launchLitmus(image, replay)
		return err
	}); err != nil {
		t.Fatal(err)
	}
	body, err := json.Marshal(litmusObservation{Device: name, Driver: version, Observed: got})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(work, "device.json"), body, 0600); err != nil {
		t.Fatal(err)
	}
}

func launchLitmus(image []byte, replay ptxast.LitmusReplay) ([]uint32, error) {
	mod, err := driver.ModuleLoadData(image)
	if err != nil {
		return nil, err
	}
	defer mod.Close()
	fn, err := mod.Function("litmus")
	if err != nil {
		return nil, err
	}
	names := []string{"out"}
	switch replay.Family {
	case "relaxed_flag_poll":
		names = []string{"flag", "out"}
	case "mbarrier":
		names = []string{"in", "out"}
	}
	ptrs := make([]driver.DevicePtr, len(names))
	args := make([]unsafe.Pointer, len(names))
	for i, name := range names {
		words := replay.InitialState[name]
		p, err := driver.MemAllocBytes(uint(4 * len(words)))
		if err != nil {
			return nil, err
		}
		defer p.Free()
		if err := p.CopyFromHost(words); err != nil {
			return nil, err
		}
		ptrs[i] = p
		args[i] = unsafe.Pointer(&ptrs[i])
	}
	s, err := driver.NewStream(driver.StreamNonBlocking)
	if err != nil {
		return nil, err
	}
	defer s.Close()
	shape := replay.LaunchShape
	cfg := &driver.LaunchConfig{
		GridDim:  driver.Dim3{X: shape.Grid, Y: 1, Z: 1},
		BlockDim: driver.Dim3{X: shape.Block, Y: 1, Z: 1},
		HStream:  s,
	}
	if shape.Cluster > 1 {
		attr := driver.LaunchAttribute{Id: driver.LaunchAttributeClusterDimension}
		*attr.Value.ClusterDim() = driver.Dim3{X: shape.Cluster, Y: 1, Z: 1}
		cfg.Attrs = []driver.LaunchAttribute{attr}
	}
	if err := fn.LaunchKernelEx(cfg, args); err != nil {
		return nil, err
	}
	if err := s.Synchronize(); err != nil {
		return nil, err
	}
	got := make([]uint32, len(replay.InitialState["out"]))
	if err := ptrs[len(ptrs)-1].CopyToHost(got); err != nil {
		return nil, err
	}
	return got, nil
}
