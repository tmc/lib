// Command calibrate is the Go side of the Gate 7 c-archive harness.
package main

/*
#include <stdint.h>
*/
import "C"

import (
	"bytes"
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
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/internal/coveragefile"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/nvbitcov"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/obs/sanpatch"
)

const (
	kernelName   = "gate7_calibration_probe"
	elementCount = 64
)

type sample struct {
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
		fmt.Fprintln(os.Stderr, "usage: calibrate fixture.cubin patch.cubin {A|B|ABA|attach-route-a|attach-nvbit|attach-both} receipt-dir")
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

func readReference(parent, mode string) (sample, []nvbitcov.BasicBlock, error) {
	var ref sample
	dir := filepath.Join(parent, mode)
	file, err := os.Open(filepath.Join(dir, "samples.jsonl"))
	if err != nil {
		return ref, nil, err
	}
	defer file.Close()
	dec := json.NewDecoder(file)
	if err := dec.Decode(&ref); err != nil {
		return ref, nil, err
	}
	if ref.Mode != mode || ref.Launch != 1 || ref.Accesses == 0 || ref.Violations != 0 || !ref.FP64Match || ref.Snapshot != "launch-001.cov" {
		return ref, nil, fmt.Errorf("invalid calibration reference for mode %s", mode)
	}
	raw, err := os.ReadFile(filepath.Join(dir, ref.Snapshot))
	if err != nil {
		return ref, nil, err
	}
	if fmt.Sprintf("%x", sha256.Sum256(raw)) != ref.SHA256 {
		return ref, nil, fmt.Errorf("reference %s snapshot hash mismatch", mode)
	}
	cov, err := nvbitcov.Parse(bytes.NewReader(raw))
	if err != nil {
		return ref, nil, err
	}
	feedback, err := gate7.LaunchFeedback(kernelName, nil, cov)
	if err != nil {
		return ref, nil, err
	}
	if !sameFeedback(feedback, ref.Feedback) {
		return ref, nil, fmt.Errorf("reference %s snapshot feedback mismatch", mode)
	}
	return ref, cov.Kernel(kernelName).Blocks, nil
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

func run(fixturePath, patchPath, sequence, dir string) (err error) {
	if _, err := lock.Inherited(os.Getenv); err != nil {
		return fmt.Errorf("check inherited gpu-lock: %w", err)
	}
	withoutNVBit := sequence == "attach-route-a"
	withoutSanpatch := sequence == "attach-nvbit"
	lateInjection := sequence == "attach-order-injection"
	orderDiagnostic := lateInjection || sequence == "attach-order-preload"
	diagnostic := withoutNVBit || withoutSanpatch || sequence == "attach-both" || orderDiagnostic
	if diagnostic {
		fmt.Fprintln(os.Stderr, attachenv.Describe("child", os.Getenv))
		if err := attachenv.Check(os.Getenv, withoutNVBit); err != nil {
			return fmt.Errorf("sequence %s: %w", sequence, err)
		}
		if lateInjection {
			if err := attachenv.CheckInjection(os.Getenv); err != nil {
				return err
			}
		}
		sequence = "A"
	}
	if sequence != "A" && sequence != "B" && sequence != "ABA" {
		return fmt.Errorf("unknown calibration sequence %q", sequence)
	}
	outPath := filepath.Join(dir, "live.cov")
	if !withoutNVBit && (os.Getenv("NVBITCOV_FLUSH_PER_LAUNCH") != "1" || os.Getenv("NVBITCOV_KERNEL_FILTER") != kernelName || os.Getenv(nvbitcov.EnvOutPath) != outPath) {
		return fmt.Errorf("missing per-launch flush, kernel filter, or output path")
	}
	if err := os.Mkdir(dir, 0o700); err != nil {
		return fmt.Errorf("create fresh receipt directory: %w", err)
	}

	var refs map[byte]sample
	if sequence == "ABA" {
		a, aBlocks, err := readReference(filepath.Dir(dir), "A")
		if err != nil {
			return fmt.Errorf("read A reference: %w", err)
		}
		b, bBlocks, err := readReference(filepath.Dir(dir), "B")
		if err != nil {
			return fmt.Errorf("read B reference: %w", err)
		}
		if slices.EqualFunc(a.Feedback.Blocks, b.Feedback.Blocks, func(a, b uint64) bool {
			return (a != 0) == (b != 0)
		}) {
			return fmt.Errorf("A and B cover identical basic blocks")
		}
		if err := writeResetModel(dir, a, b, aBlocks, bBlocks); err != nil {
			return err
		}
		refs = map[byte]sample{'A': a, 'B': b}
		// Repeat after the first three control samples to expose receipt I/O and
		// feedback consumption costs without starting the scored campaign.
		sequence += strings.Repeat("AB", 32)
	}

	image, err := os.ReadFile(fixturePath)
	if err != nil {
		return err
	}
	var oracle *sanpatch.Oracle
	var attachErr error
	if !withoutSanpatch {
		patch, err := os.ReadFile(patchPath)
		if err != nil {
			return err
		}
		cfg := sanpatch.Config{PatchCubin: patch}
		if diagnostic {
			cfg.ContextLog = os.Stderr
		}
		oracle, err = sanpatch.Install(cfg)
		if err != nil {
			attachErr = fmt.Errorf("install sanpatch: %w", err)
			if !orderDiagnostic || lateInjection {
				return attachErr
			}
			fmt.Fprintln(os.Stderr, attachErr)
		} else {
			defer func() { err = errors.Join(err, oracle.Close()) }()
			if diagnostic {
				logAttachStats("installed", oracle)
			}
		}
	}
	if lateInjection {
		if err := os.Setenv("CUDA_INJECTION64_PATH", os.Getenv(attachenv.StagedInjection)); err != nil {
			return fmt.Errorf("enable delayed CUDA injection: %w", err)
		}
		fmt.Fprintln(os.Stderr, "cuda stage=injection-armed")
	}
	if err := driver.Load(""); err != nil {
		return err
	}
	if orderDiagnostic {
		fmt.Fprintln(os.Stderr, "cuda stage=init-enter")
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
	if diagnostic {
		fmt.Fprintf(os.Stderr, "cuda stage=primary context=%#x\n", uintptr(context.Raw()))
	}
	stream := dev.DefaultStream()
	mod, err := cuda.LoadModule(dev, image)
	if err != nil {
		return fmt.Errorf("load co-instrumented fixture: %w", err)
	}
	defer func() { err = errors.Join(err, mod.Close()) }()
	if diagnostic && oracle != nil {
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
		poison[i] = float32(math.NaN())
	}
	var previous *nvbitcov.CoverageMap
	for i := range len(sequence) {
		mode := sequence[i]
		start := time.Now()
		if err := out.CopyFromHost(poison); err != nil {
			return err
		}
		if err := fn.Grid(2, 1, 1).Block(32, 1, 1).On(stream).Launch(out, int32(elementCount), int32(mode-'A')); err != nil {
			return fmt.Errorf("launch %d mode %c: %w", i+1, mode, err)
		}
		var mem sanpatch.Tracker
		checkerErr := attachErr
		if oracle != nil {
			mem, checkerErr = snapshot(context.Raw(), stream.Raw(), oracle, diagnostic, i+1)
			if checkerErr != nil {
				if !orderDiagnostic {
					return checkerErr
				}
				fmt.Fprintln(os.Stderr, checkerErr)
			} else if orderDiagnostic {
				fmt.Fprintf(os.Stderr, "sanpatch stage=verified accesses=%d violations=%d\n", mem.Accesses, mem.Violations)
			}
		}
		if err := out.CopyToHost(host); err != nil {
			return err
		}
		if err := kernelfuzz.CompareFP64(host, reference(mode), kernelfuzz.Tolerance{}); err != nil {
			return fmt.Errorf("launch %d: %w", i+1, err)
		}
		if orderDiagnostic {
			fmt.Fprintln(os.Stderr, "fixture stage=fp64-match")
		}
		record := sample{
			Launch: i + 1, Mode: string(mode), WithoutSanpatch: withoutSanpatch,
			Accesses: mem.Accesses, Violations: mem.Violations, FP64Match: true,
		}
		if withoutNVBit {
			return enc.Encode(record)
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
		if orderDiagnostic {
			fmt.Fprintf(os.Stderr, "nvbit stage=verified snapshot=%s blocks=%d\n", snapshot, len(feedback.Blocks))
		}
		ref, isReplay := refs[mode]
		match := isReplay && sameFeedback(feedback, ref.Feedback) && mem.Accesses == ref.Accesses
		record.Snapshot = snapshot
		record.SHA256 = fmt.Sprintf("%x", sha256.Sum256(raw))
		record.ElapsedNS = time.Since(start).Nanoseconds()
		record.Feedback = feedback
		if isReplay {
			record.ModeMatch = &match
		}
		if err := writeJointSample(enc, record, checkerErr); err != nil {
			return err
		}
		if isReplay && !match {
			return fmt.Errorf("launch %d mode %c feedback differs from isolated reference", i+1, mode)
		}
		previous = current
	}
	return nil
}

func snapshot(ctx driver.Context, stream driver.Stream, oracle *sanpatch.Oracle, diagnostic bool, launch int) (sanpatch.Tracker, error) {
	if diagnostic {
		logAttachStats("before-snapshot", oracle)
	}
	mem, err := oracle.Snapshot(ctx, stream)
	if diagnostic {
		logAttachStats("after-snapshot", oracle)
	}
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

// writeJointSample commits a sample only after both tool checks have passed.
// The caller retains the independent coverage evidence before this point.
func writeJointSample(enc *json.Encoder, record sample, checkerErr error) error {
	if checkerErr != nil {
		return checkerErr
	}
	return enc.Encode(record)
}
