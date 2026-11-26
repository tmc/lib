//go:build linux

package tilebuild_test

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/internal/cudatool"
	"github.com/tmc/lib/nvidia/internal/testdeadline"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
	cudaelf "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/host/shape"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/obs/sanpatch"
)

type generatedNativeReceipt struct {
	Tape           string              `json:"tape_hex"`
	Target         string              `json:"target"`
	Lease          string              `json:"lease"`
	Assembler      string              `json:"tileiras,omitempty"`
	Compiler       string              `json:"nvcc,omitempty"`
	Bytecode       string              `json:"bytecode_version,omitempty"`
	BytecodeHash   string              `json:"bytecode_sha256,omitempty"`
	CubinHash      string              `json:"cubin_sha256,omitempty"`
	PatchHash      string              `json:"patch_cubin_sha256,omitempty"`
	Device         string              `json:"device,omitempty"`
	Driver         int                 `json:"driver_version,omitempty"`
	Grid           [3]int              `json:"grid"`
	Block          [3]int              `json:"block"`
	Expected       map[string][]uint32 `json:"expected,omitempty"`
	Observed       map[string][]uint32 `json:"observed,omitempty"`
	ModulesPatched int                 `json:"modules_patched"`
	PatchErrors    int                 `json:"patch_errors"`
	Accesses       uint64              `json:"accesses"`
	Violations     uint64              `json:"violations"`
	Detail         string              `json:"detail,omitempty"`
	Status         string              `json:"status"`
}

// TestGeneratedNativeDifferential assembles the exact Tile IR bytecode scored by
// EvalBuffers. Each tape runs in a separate bounded process under gpu-lock.
//
//	TILEIR_NATIVE=1 TILEIR_NATIVE_ARCH=sm_103 TILEIR_NATIVE_RECEIPTS=/absolute/new-dir gpu-lock go test ./x/isa/tileir/tilebuild -run '^TestGeneratedNativeDifferential$' -count=1 -v
func TestGeneratedNativeDifferential(t *testing.T) {
	if os.Getenv("TILEIR_NATIVE") != "1" {
		t.Skip("set TILEIR_NATIVE=1 under gpu-lock")
	}
	lease := cudatest.RequireInheritedLock(t)
	target, dest := os.Getenv("TILEIR_NATIVE_ARCH"), os.Getenv("TILEIR_NATIVE_RECEIPTS")
	if (target != "sm_103" && target != "sm_121") || !filepath.IsAbs(dest) {
		t.Fatal("need TILEIR_NATIVE_ARCH=sm_103 or sm_121 and an absolute fresh TILEIR_NATIVE_RECEIPTS directory")
	}
	if err := os.Mkdir(dest, 0700); err != nil {
		t.Fatal(err)
	}
	tapes := nativeGeneratedTapes
	if hexTape, ok := os.LookupEnv("TILEIR_NATIVE_TAPE"); ok {
		if len(hexTape) > 8192 {
			t.Fatal("replay tape exceeds 4096 bytes")
		}
		tape, err := hex.DecodeString(hexTape)
		if err != nil {
			t.Fatal(err)
		}
		tapes = [][]byte{tape}
	}
	for i, tape := range tapes {
		path := filepath.Join(dest, fmt.Sprintf("case-%d.json", i))
		hexTape := hex.EncodeToString(tape)
		ctx, cancel := context.WithTimeout(testdeadline.Context(t), 90*time.Second)
		cmd := testdeadline.Command(ctx, os.Args[0], "-test.run=^TestGeneratedNativeChild$")
		cmd.Env = append(os.Environ(), "TILEIR_NATIVE_CHILD="+path, "TILEIR_NATIVE_TAPE="+hexTape)
		output, err := cmd.CombinedOutput()
		timedOut := ctx.Err() != nil
		cancel()
		if err != nil {
			// A killed or crashing child may not have reached its deferred write.
			r := generatedNativeReceipt{Tape: hexTape, Target: target, Lease: lease.String(), Status: "failed", Detail: string(output)}
			if timedOut {
				r.Status = "timeout"
			}
			if _, statErr := os.Stat(path); os.IsNotExist(statErr) {
				if writeErr := writeGeneratedReceipt(path, r); writeErr != nil {
					t.Fatal(writeErr)
				}
			}
			t.Fatalf("tape %x, receipt %s: %v\n%s", tape, path, err, output)
		}
		body, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		var r generatedNativeReceipt
		if err := json.Unmarshal(body, &r); err != nil {
			t.Fatal(err)
		}
		if r.Status != "passed" || r.Tape != hexTape || r.Target != target {
			t.Fatalf("tape %x: unexpected receipt %s", tape, body)
		}
		t.Logf("tape %x passed: %s", tape, path)
	}
}

func TestGeneratedNativeChild(t *testing.T) {
	path := os.Getenv("TILEIR_NATIVE_CHILD")
	if os.Getenv("TILEIR_NATIVE") != "1" || path == "" {
		t.Skip("generated Tile IR native subprocess")
	}
	lease := cudatest.RequireInheritedLock(t)
	r := generatedNativeReceipt{Tape: os.Getenv("TILEIR_NATIVE_TAPE"), Target: os.Getenv("TILEIR_NATIVE_ARCH"), Lease: lease.String(), Status: "failed"}
	defer func() {
		if err := writeGeneratedReceipt(path, r); err != nil {
			t.Error(err)
		}
	}()
	if err := runGeneratedNative(testdeadline.Context(t), t.TempDir(), &r); err != nil {
		r.Detail = err.Error()
		t.Fatal(err)
	}
	r.Status = "passed"
}

func writeGeneratedReceipt(path string, r generatedNativeReceipt) error {
	b, err := json.MarshalIndent(r, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, append(b, '\n'), 0600)
}

func runGeneratedNative(ctx context.Context, dir string, r *generatedNativeReceipt) error {
	if r.Target != "sm_103" && r.Target != "sm_121" || len(r.Tape) > 8192 {
		return fmt.Errorf("invalid native target or tape length")
	}
	tape, err := hex.DecodeString(r.Tape)
	if err != nil {
		return err
	}
	asPath, asVersion, err := tileir.Version(ctx)
	if err != nil {
		return err
	}
	r.Assembler = asPath + ": " + asVersion
	readable, err := tileir.BytecodeVersions(ctx)
	if err != nil {
		return err
	}
	ver, err := tileir.ChooseBytecodeVersion(readable)
	if err != nil {
		return err
	}
	r.Bytecode = ver.String()
	replay, err := replayGenerated(tape, ver)
	if err != nil {
		return err
	}
	r.Grid, r.Expected = replay.program.Grid, replay.want
	r.BytecodeHash = fmt.Sprintf("%x", sha256.Sum256(replay.bytecode))
	res, err := tileir.Assemble(ctx, replay.bytecode, tileir.WithGPUName(r.Target))
	if err != nil {
		return err
	}
	r.CubinHash = fmt.Sprintf("%x", sha256.Sum256(res.CUBIN))
	fn := replay.program.Module.Functions[0].Name
	info, err := kernel.ParseCUBIN(res.CUBIN)
	if err != nil {
		return err
	}
	if info.Arch != r.Target || !slices.Contains(info.Symbols, fn) {
		return fmt.Errorf("cubin target %q or entry %q differs from replay", info.Arch, fn)
	}
	f, err := cudaelf.OpenCubin(bytes.NewReader(res.CUBIN))
	if err != nil {
		return err
	}
	defer f.Close()
	entries, err := cudaelf.Kernels(f)
	if err != nil {
		return err
	}
	idx := slices.IndexFunc(entries, func(e cudaelf.Kernel) bool { return e.Name == fn })
	if idx < 0 {
		return fmt.Errorf("missing cubin launch metadata for %s", fn)
	}
	entry := entries[idx]
	if len(entry.Params) != len(replay.program.Params) {
		return fmt.Errorf("cubin ABI has %d parameters, replay has %d", len(entry.Params), len(replay.program.Params))
	}
	for i, p := range entry.Params {
		if p.Ordinal != i || p.Size != 8 {
			return fmt.Errorf("cubin parameter %d: expected a device pointer, got %+v", i, p)
		}
	}
	r.Block = entry.ReqNTID
	cfg, err := cuda.ConfigFor(entry, shape.Grid3D{X: uint32(r.Grid[0]), Y: uint32(r.Grid[1]), Z: uint32(r.Grid[2])})
	if err != nil {
		return err
	}
	nvcc, err := cudatool.LookTool("nvcc", "")
	if err != nil {
		return err
	}
	version, err := testdeadline.Command(ctx, nvcc, "--version").CombinedOutput()
	if err != nil {
		return fmt.Errorf("nvcc version: %w: %s", err, version)
	}
	r.Compiler = nvcc + ": " + strings.TrimSpace(string(version))
	patch, _, err := sanpatch.CompilePatchCubin(ctx, nvcc, r.Target+"a", dir)
	if err != nil {
		return err
	}
	r.PatchHash = fmt.Sprintf("%x", sha256.Sum256(patch))
	// Subscribe before any CUDA call so the oracle observes module loading.
	oracle, err := sanpatch.Install(sanpatch.Config{PatchCubin: patch})
	if err != nil {
		return err
	}
	defer oracle.Close()
	if err := driver.Load(""); err != nil {
		return err
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		return err
	}
	defer dev.Close()
	r.Device, err = dev.Name()
	if err != nil {
		return err
	}
	r.Driver, err = driver.DriverGetVersion()
	if err != nil {
		return err
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		return err
	}
	if got := fmt.Sprintf("sm_%d%d", major, minor); got != r.Target {
		return fmt.Errorf("ordinal zero has capability %s, want %s", got, r.Target)
	}
	return dev.WithContext(func() error {
		return launchGenerated(oracle, res.CUBIN, fn, cfg, replay, r)
	})
}

func launchGenerated(oracle *sanpatch.Oracle, image []byte, name string, cfg cuda.Config, replay generatedReplay, r *generatedNativeReceipt) error {
	mod, err := driver.ModuleLoadData(image)
	if err != nil {
		return err
	}
	defer mod.Close()
	fn, err := mod.Function(name)
	if err != nil {
		return err
	}
	rawCtx, err := driver.CtxGetCurrent()
	if err != nil {
		return err
	}
	stream, err := driver.NewStream(driver.StreamNonBlocking)
	if err != nil {
		return err
	}
	defer stream.Close()
	initial := generatedLaunchInputs(replay.program)
	ptrs := make([]driver.DevicePtr, len(initial))
	args := make([]unsafe.Pointer, len(initial))
	ranges := make([]sanpatch.Range, len(initial))
	for i, words := range initial {
		n := uint(4 * len(words))
		p, err := driver.MemAllocBytes(n)
		if err != nil {
			return err
		}
		defer p.Free()
		if err := p.CopyFromHost(words); err != nil {
			return err
		}
		ptrs[i] = p
		args[i] = unsafe.Pointer(&ptrs[i])
		ranges[i] = sanpatch.Range{Lo: uint64(p), Hi: uint64(p) + uint64(n)}
	}
	if err := oracle.SetRanges(ranges...); err != nil {
		return err
	}
	if err := fn.LaunchKernelEx(&driver.LaunchConfig{GridDim: driver.Dims(cfg.Grid.X, cfg.Grid.Y, cfg.Grid.Z), BlockDim: cfg.Block, HStream: stream}, args); err != nil {
		return err
	}
	snap, err := oracle.Snapshot(rawCtx, stream)
	if err != nil {
		return err
	}
	stats := oracle.Stats()
	r.ModulesPatched, r.PatchErrors, r.Accesses, r.Violations = stats.ModulesPatched, stats.PatchErrors, snap.Accesses, snap.Violations
	if err := sanpatch.CheckLiveness(stats); err != nil {
		return err
	}
	if v, ok := snap.Violation(); ok {
		return fmt.Errorf("sanpatch: %d violations, first: %+v", snap.Violations, v)
	}
	r.Observed = make(map[string][]uint32)
	for i, param := range replay.program.Params {
		if param.Output {
			got := make([]uint32, param.Elements)
			if err := ptrs[i].CopyToHost(got); err != nil {
				return err
			}
			r.Observed[param.Name] = got
		}
	}
	return compareGeneratedOutputs(replay.program, replay.want, r.Observed)
}
