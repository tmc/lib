// Command calibrate is the Go side of the Gate 7 c-archive harness.
package main

/*
#include <stdint.h>
*/
import "C"

import (
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/internal/attachenv"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/internal/calibrationplan"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/internal/coveragefile"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/internal/scoredwire"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/launchjoin"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/nvbitcov"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/obs/sanpatch"
)

const (
	kernelName   = calibrationplan.Kernel
	elementCount = calibrationplan.ElementCount
)

type sample struct {
	FixtureSHA256   string         `json:"fixture_sha256"`
	Key             launchjoin.Key `json:"key"`
	Launch          int            `json:"launch"`
	Mode            string         `json:"mode"`
	WithoutSanpatch bool           `json:"without_sanpatch,omitempty"`
	Accesses        uint64         `json:"sanpatch_accesses"`
	Violations      uint64         `json:"sanpatch_violations"`
	FP64Match       bool           `json:"fp64_match"`
	ModeMatch       *bool          `json:"reference_match,omitempty"`
	Snapshot        string         `json:"snapshot"`
	SHA256          string         `json:"snapshot_sha256"`
	ElapsedNS       int64          `json:"elapsed_ns"`
	Feedback        gate7.Feedback `json:"feedback"`
}

//export GoNVBitMain
func GoNVBitMain(argc C.int, argv **C.char) C.int {
	args := unsafe.Slice(argv, int(argc))
	if len(args) != 5 {
		fmt.Fprintln(os.Stderr, "usage: calibrate fixture.cubin patch.cubin {route-a|nvbit|scored-route-a|scored-nvbit|timing-route-a|timing-nvbit} receipt-dir")
		return 2
	}
	if err := run(C.GoString(args[1]), C.GoString(args[2]), C.GoString(args[3]), C.GoString(args[4])); err != nil {
		fmt.Fprintln(os.Stderr, "gate7 calibration:", err)
		return 1
	}
	return 0
}

func main() {}

func sameFeedback(a, b gate7.Feedback) bool {
	return slices.Equal(a.Blocks, b.Blocks) && maps.Equal(a.Edges, b.Edges)
}

func reference(mode byte) []float64 {
	out := make([]float64, elementCount)
	for i := range out {
		v := float64(i + 1)
		if mode == 'A' {
			out[i] = v*2 + 1
		} else {
			out[i] = v*v - 3
		}
	}
	return out
}

func checkDevice(dev *cuda.Device, dir string) error {
	name, err := dev.Name()
	if err != nil {
		return err
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		return err
	}
	info := struct {
		Ordinal int    `json:"ordinal"`
		Name    string `json:"name"`
		Major   int    `json:"compute_major"`
		Minor   int    `json:"compute_minor"`
	}{dev.Ordinal(), name, major, minor}
	data, err := json.Marshal(info)
	if err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(dir, "device.json"), append(data, '\n'), 0o600); err != nil {
		return err
	}
	if dev.Ordinal() != 0 || !strings.Contains(name, "GB10") || major != 12 || minor != 1 {
		return fmt.Errorf("CUDA device %d is %q with CC %d.%d, want GB10 device 0 with CC 12.1", dev.Ordinal(), name, major, minor)
	}
	return nil
}

func logAttachStats(stage string, oracle *sanpatch.Oracle) {
	st := oracle.Stats()
	fmt.Fprintf(os.Stderr, "sanpatch stage=%s modules_patched=%d patch_errors=%d accesses=%d violations=%d last_patch_error=%q\n",
		stage, st.ModulesPatched, st.PatchErrors, st.Accesses, st.Violations, fmt.Sprint(st.LastPatchErr))
}

func run(fixturePath, patchPath, pass, dir string) (err error) {
	switch pass {
	case "scored-route-a":
		return runArithmetic(fixturePath, patchPath, dir, launchjoin.RouteA, scoredwire.Smoke)
	case "scored-nvbit":
		return runArithmetic(fixturePath, patchPath, dir, launchjoin.NVBit, scoredwire.Smoke)
	case "timing-route-a":
		return runArithmetic(fixturePath, patchPath, dir, launchjoin.RouteA, scoredwire.Timing)
	case "timing-nvbit":
		return runArithmetic(fixturePath, patchPath, dir, launchjoin.NVBit, scoredwire.Timing)
	}
	role, sequence, err := calibrationplan.Pass(pass)
	if err != nil {
		return err
	}
	if _, err := lock.Inherited(os.Getenv); err != nil {
		return fmt.Errorf("check inherited gpu-lock: %w", err)
	}
	withoutNVBit := role == launchjoin.RouteA
	withoutSanpatch := role == launchjoin.NVBit
	fmt.Fprintln(os.Stderr, attachenv.Describe("child", os.Getenv))
	if err := attachenv.Check(os.Getenv, withoutNVBit); err != nil {
		return fmt.Errorf("pass %s: %w", pass, err)
	}
	if os.Getenv(attachenv.StagedInjection) != "" {
		return fmt.Errorf("unexpected staged injection")
	}
	outPath := filepath.Join(dir, "live.cov")
	if !withoutNVBit && (os.Getenv("NVBITCOV_FLUSH_PER_LAUNCH") != "1" || os.Getenv("NVBITCOV_KERNEL_FILTER") != kernelName || os.Getenv(nvbitcov.EnvOutPath) != outPath) {
		return fmt.Errorf("missing per-launch flush, kernel filter, or output path")
	}
	if err := os.Mkdir(dir, 0o700); err != nil {
		return fmt.Errorf("create fresh receipt directory: %w", err)
	}

	image, err := os.ReadFile(fixturePath)
	if err != nil {
		return err
	}
	fixtureSHA256 := fmt.Sprintf("%x", sha256.Sum256(image))
	var oracle *sanpatch.Oracle
	if !withoutSanpatch {
		patch, err := os.ReadFile(patchPath)
		if err != nil {
			return err
		}
		oracle, err = sanpatch.Install(sanpatch.Config{PatchCubin: patch, ContextLog: os.Stderr})
		if err != nil {
			return fmt.Errorf("install sanpatch: %w", err)
		}
		defer func() { err = errors.Join(err, oracle.Close()) }()
		logAttachStats("installed", oracle)
	}
	if err := driver.Load(""); err != nil {
		return err
	}
	if err := cuda.Init(); err != nil {
		return err
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, dev.Close()) }()
	if err := checkDevice(dev, dir); err != nil {
		return err
	}
	context, err := dev.PrimaryContext()
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "cuda stage=primary context=%#x\n", uintptr(context.Raw()))
	stream := dev.DefaultStream()
	mod, err := cuda.LoadModule(dev, image)
	if err != nil {
		return fmt.Errorf("load calibration fixture: %w", err)
	}
	defer func() { err = errors.Join(err, mod.Close()) }()
	if oracle != nil {
		logAttachStats("module-loaded", oracle)
	}
	fn, err := mod.Function(kernelName)
	if err != nil {
		return err
	}
	out, err := cuda.Alloc[float32](dev, elementCount)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, out.Close()) }()
	if oracle != nil {
		base, size := out.Allocation()
		if err := oracle.SetRanges(sanpatch.Range{Lo: uint64(base), Hi: uint64(base) + size}); err != nil {
			return err
		}
	}

	file, err := os.OpenFile(filepath.Join(dir, "samples.jsonl"), os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, file.Close()) }()
	enc := json.NewEncoder(file)
	host := make([]float32, elementCount)
	poison := make([]float32, elementCount)
	for i := range poison {
		poison[i] = math.Float32frombits(calibrationplan.PoisonBits)
	}
	var previous *nvbitcov.CoverageMap
	var a, b sample
	var aBlocks, bBlocks []nvbitcov.BasicBlock
	grid := [3]uint32{2, 1, 1}
	block := [3]uint32{32, 1, 1}
	for i := range len(sequence) {
		mode := sequence[i]
		start := time.Now()
		if err := out.CopyFromHost(poison); err != nil {
			return err
		}
		inputMode := int32(mode - 'A')
		key := calibrationplan.Key(grid, block, uint64(i+1), int32(elementCount), inputMode, poison)
		if err := fn.Grid(grid[0], grid[1], grid[2]).Block(block[0], block[1], block[2]).On(stream).Launch(out, int32(elementCount), inputMode); err != nil {
			return fmt.Errorf("launch %d mode %c: %w", i+1, mode, err)
		}
		var mem sanpatch.Tracker
		if oracle != nil {
			mem, err = snapshot(context.Raw(), stream.Raw(), oracle, i+1)
			if err != nil {
				return err
			}
		}
		if err := out.CopyToHost(host); err != nil {
			return err
		}
		if err := kernelfuzz.CompareFP64(host, reference(mode), kernelfuzz.Tolerance{}); err != nil {
			return fmt.Errorf("launch %d: %w", i+1, err)
		}
		record := sample{
			FixtureSHA256: fixtureSHA256, Key: key, Launch: i + 1, Mode: string(mode), WithoutSanpatch: withoutSanpatch,
			Accesses: mem.Accesses, Violations: mem.Violations, FP64Match: true,
		}
		if withoutNVBit {
			record.ElapsedNS = time.Since(start).Nanoseconds()
			if err := enc.Encode(record); err != nil {
				return err
			}
			continue
		}
		raw, current, err := coveragefile.Read(outPath)
		if err != nil {
			return fmt.Errorf("launch %d NVBit: %w", i+1, err)
		}
		snapshot := fmt.Sprintf("launch-%03d.cov", i+1)
		if err := os.WriteFile(filepath.Join(dir, snapshot), raw, 0o600); err != nil {
			return err
		}
		feedback, err := gate7.LaunchFeedback(kernelName, previous, current)
		if err != nil {
			return fmt.Errorf("launch %d NVBit feedback: %w", i+1, err)
		}
		record.Snapshot = snapshot
		record.SHA256 = fmt.Sprintf("%x", sha256.Sum256(raw))
		record.ElapsedNS = time.Since(start).Nanoseconds()
		record.Feedback = feedback
		switch i {
		case 0:
			a = record
			aBlocks = current.Kernel(kernelName).Blocks
		case 1:
			b = record
			bBlocks = feedbackBlocks(current.Kernel(kernelName).Blocks, aBlocks)
			if slices.EqualFunc(a.Feedback.Blocks, b.Feedback.Blocks, func(a, b uint64) bool {
				return (a != 0) == (b != 0)
			}) {
				return fmt.Errorf("A and B cover identical basic blocks")
			}
			if err := writeResetModel(dir, a, b, aBlocks, bBlocks); err != nil {
				return err
			}
		case 2:
			match := sameFeedback(feedback, a.Feedback)
			record.ModeMatch = &match
			if !match {
				return fmt.Errorf("replayed A feedback differs from first A")
			}
		}
		if err := enc.Encode(record); err != nil {
			return err
		}
		previous = current
	}
	return nil
}

// feedbackBlocks computes launch-local block hit counts from cumulative snapshots.
// LaunchFeedback has already checked compatible metadata and monotonic counters.
func feedbackBlocks(current, previous []nvbitcov.BasicBlock) []nvbitcov.BasicBlock {
	blocks := slices.Clone(current)
	for i := range blocks {
		blocks[i].Hits -= previous[i].Hits
	}
	return blocks
}

func snapshot(ctx driver.Context, stream driver.Stream, oracle *sanpatch.Oracle, launch int) (sanpatch.Tracker, error) {
	logAttachStats("before-snapshot", oracle)
	mem, err := oracle.Snapshot(ctx, stream)
	logAttachStats("after-snapshot", oracle)
	if err != nil {
		return mem, fmt.Errorf("launch %d sanpatch snapshot: %w", launch, err)
	}
	if err := sanpatch.CheckLiveness(oracle.Stats()); err != nil {
		return mem, fmt.Errorf("launch %d sanpatch: %w", launch, err)
	}
	if mem.Violations != 0 {
		return mem, fmt.Errorf("launch %d sanpatch: %d violations", launch, mem.Violations)
	}
	return mem, nil
}
