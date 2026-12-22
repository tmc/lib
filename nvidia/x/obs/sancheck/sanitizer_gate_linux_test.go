//go:build linux && sanitizer

package sancheck_test

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/obs/sancheck"
	"github.com/tmc/lib/nvidia/x/obs/sanpatch"
)

func detectTargetArch(t *testing.T, nvcc string) string {
	t.Helper()
	if a := os.Getenv("SANCHECK_ARCH"); a != "" {
		cudatest.SkipUnlessTarget(t, nvcc, a)
		return a
	}
	arch := "sm_80"
	if out, err := exec.Command("nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader").Output(); err == nil {
		line := strings.TrimSpace(strings.Split(string(out), "\n")[0])
		if sm, err := cuda.ParseSM(line); err == nil {
			arch = sm.ArchAccelerated().Target()
		}
	}
	cudatest.SkipUnlessTarget(t, nvcc, arch)
	return arch
}

func compileCU(t *testing.T, nvcc, arch, dir, name, src string) []byte {
	t.Helper()
	srcPath := filepath.Join(dir, name+".cu")
	outPath := filepath.Join(dir, name+".cubin")
	if err := os.WriteFile(srcPath, []byte(src), 0o644); err != nil {
		t.Fatalf("write %s: %v", srcPath, err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 120*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, nvcc, "-arch="+arch, "--cubin", "-o", outPath, srcPath)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("nvcc %s (%s): %v\n%s", name, arch, err, out)
	}
	b, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatalf("read %s: %v", outPath, err)
	}
	return b
}

func receiptOutPath(t *testing.T, filename string) string {
	t.Helper()
	if dir := os.Getenv("SANCHECK_RECEIPT_DIR"); dir != "" {
		return filepath.Join(dir, filename)
	}
	return filepath.Join(t.TempDir(), filename)
}

// TestPlantedKernelSingle is the child entrypoint wrapped by compute-sanitizer
// in TestPlantedKernelsComputeSanitizer. It runs one planted kernel at one
// shape when SANCHECK_PLANTED_KERNEL is set.
func TestPlantedKernelSingle(t *testing.T) {
	kernel := os.Getenv("SANCHECK_PLANTED_KERNEL")
	if kernel == "" {
		t.Skip("helper test: invoked by TestPlantedKernelsComputeSanitizer via SANCHECK_PLANTED_KERNEL")
	}
	n := 64
	if raw := os.Getenv("SANCHECK_PLANTED_N"); raw != "" {
		if v, err := strconv.Atoi(raw); err == nil && v > 0 {
			n = v
		}
	}
	nvcc, _ := cudatest.NVCC(t)
	arch := detectTargetArch(t, nvcc)
	cubin := compileCU(t, nvcc, arch, t.TempDir(), "planted", sancheck.PlantedSource)

	if err := driver.Load(""); err != nil {
		t.Fatalf("driver.Load: %v", err)
	}
	if err := cuda.Init(); err != nil {
		t.Fatalf("cuda.Init: %v", err)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatalf("cuda.NewDevice: %v", err)
	}
	defer func() { _ = dev.Close() }()

	mod, err := cuda.LoadModule(dev, cubin)
	if err != nil {
		t.Fatalf("LoadModule: %v", err)
	}
	defer func() { _ = mod.Close() }()

	fn, err := mod.Function(kernel)
	if err != nil {
		t.Fatalf("Function(%s): %v", kernel, err)
	}

	inBuf, err := cuda.Alloc[float32](dev, n)
	if err != nil {
		t.Fatalf("Alloc(in): %v", err)
	}
	defer func() { _ = inBuf.Close() }()
	outBuf, err := cuda.Alloc[float32](dev, n)
	if err != nil {
		t.Fatalf("Alloc(out): %v", err)
	}
	defer func() { _ = outBuf.Close() }()

	// Initialize inBuf unless testing initcheck on plant_uninit_shared.
	if kernel != "plant_uninit_shared" {
		host := make([]float32, n)
		for i := range host {
			host[i] = float32(i + 1)
		}
		if err := inBuf.CopyFromHost(host); err != nil {
			t.Fatalf("CopyFromHost: %v", err)
		}
	}

	const block = 64
	grid := (n + block - 1) / block
	if grid < 1 {
		grid = 1
	}
	stream := dev.DefaultStream()
	if err := fn.Grid(uint32(grid), 1, 1).Block(block, 1, 1).On(stream).Launch(inBuf, outBuf, int32(n)); err != nil {
		t.Fatalf("Launch(%s, n=%d): %v", kernel, n, err)
	}
	if err := stream.Synchronize(context.Background()); err != nil {
		t.Fatalf("Synchronize(%s, n=%d): %v", kernel, n, err)
	}
}

// TestPlantedKernelsComputeSanitizer runs external compute-sanitizer (memcheck
// with leak-check, racecheck, synccheck, initcheck) over every planted kernel
// and verifies the paper's key case: plant_untested_shape_oob passes at the
// tested shape (n=256) and is caught at fuzzed legal non-multiple shapes.
func TestPlantedKernelsComputeSanitizer(t *testing.T) {
	if os.Getenv("SANCHECK_MODE") != "" || os.Getenv("SANCHECK_KERNELS") != "" || os.Getenv("SANCHECK_FILTER") != "" {
		t.Skip("skipping planted compute-sanitizer control when SANCHECK_MODE/SANCHECK_KERNELS/SANCHECK_FILTER is set")
	}
	h := cudatest.EnsureLock(t)
	t.Logf("gpu-lock: %s", h.Owner().String())

	bin, err := sancheck.FindBinary()
	if err != nil {
		t.Fatalf("FindBinary: %v", err)
	}
	ctx := context.Background()
	toolVer := sancheck.ToolVersion(ctx, bin)
	drvVer := sancheck.DriverVersion(ctx)
	nvcc, _ := cudatest.NVCC(t)
	arch := detectTargetArch(t, nvcc)

	exe, err := os.Executable()
	if err != nil {
		t.Fatalf("os.Executable: %v", err)
	}

	runCase := func(kernel string, tool sancheck.Tool, n int, source string) sancheck.Entry {
		t.Helper()
		t.Setenv("SANCHECK_PLANTED_KERNEL", kernel)
		t.Setenv("SANCHECK_PLANTED_N", strconv.Itoa(n))
		rctx, cancel := context.WithTimeout(ctx, 180*time.Second)
		defer cancel()
		res, err := sancheck.Run(rctx, bin, tool, exe, "-test.run=^TestPlantedKernelSingle$", "-test.v")
		if err != nil {
			t.Fatalf("sancheck.Run(%s, %s, n=%d): %v", kernel, tool, n, err)
		}
		verdict := receipt.Pass
		if res.ErrorCount > 0 || res.ExitCode != 0 {
			verdict = receipt.Fail
		}
		return sancheck.Entry{
			Kernel:        kernel,
			Tool:          tool,
			ToolVersion:   toolVer,
			DriverVersion: drvVer,
			TargetSM:      arch,
			ShapeSource:   source,
			Shape:         map[string]int{"n": n, "block": 64},
			Verdict:       verdict,
			ErrorCount:    res.ErrorCount,
			Findings:      res.Findings,
			DurationMS:    res.Duration.Milliseconds(),
		}
	}

	rec := &sancheck.Receipt{
		Format:        sancheck.FormatVersion,
		CreatedAt:     time.Now().UTC().Format(time.RFC3339),
		Verdict:       receipt.Pass,
		DriverVersion: drvVer,
		TargetSM:      arch,
		KernelsTotal:  len(sancheck.PlantedCases()),
	}

	cases := []struct {
		kernel     string
		tool       sancheck.Tool
		n          int
		source     string
		expectFail bool
	}{
		{"plant_global_oob", sancheck.ToolMemcheck, 64, "tested", true},
		{"plant_missing_syncthreads", sancheck.ToolRacecheck, 64, "tested", true},
		{"plant_shared_ww_race", sancheck.ToolRacecheck, 64, "tested", true},
		{"plant_uninit_shared", sancheck.ToolInitcheck, 64, "tested", true},
		{"plant_barrier_diverge", sancheck.ToolSynccheck, 64, "tested", true},
		// Paper's key case: shape-only test at n=256 (multiple of 64) misses OOB;
		// fuzzed legal shape at n=65 catches it.
		{"plant_untested_shape_oob", sancheck.ToolMemcheck, 256, "tested", false},
		{"plant_untested_shape_oob", sancheck.ToolMemcheck, 65, "edge", true},
	}

	checked := make(map[string]bool)
	for _, tc := range cases {
		e := runCase(tc.kernel, tc.tool, tc.n, tc.source)
		rec.Entries = append(rec.Entries, e)
		checked[tc.kernel] = true
		gotFail := e.Verdict == receipt.Fail
		if gotFail != tc.expectFail {
			rec.Verdict = receipt.Fail
			t.Errorf("%s [%s n=%d (%s)]: gotFail=%v want=%v (errors=%d findings=%+v)",
				tc.kernel, tc.tool, tc.n, tc.source, gotFail, tc.expectFail, e.ErrorCount, e.Findings)
		} else {
			t.Logf("PASS control %s [%s n=%d (%s)]: caught=%v errors=%d",
				tc.kernel, tc.tool, tc.n, tc.source, gotFail, e.ErrorCount)
		}
	}
	rec.KernelsChecked = len(checked)

	outPath := receiptOutPath(t, "planted_compute_sanitizer.json")
	if err := rec.WriteJSON(outPath); err != nil {
		t.Fatalf("WriteJSON: %v", err)
	}
	t.Logf("wrote planted receipt (%d/%d kernels): %s", rec.KernelsChecked, rec.KernelsTotal, outPath)
}

// TestPlantedAndProductionKernelsSanpatch runs in-process sanpatch (global +
// shared + barrier hooks) across planted controls and production lib/nvidia
// kernels at tested + fuzzed legal shapes (kernelfuzz.LegalShapeSet), and
// cross-checks static SASS proofs to surface any PROVER_SOUNDNESS_BUG first.
func TestPlantedAndProductionKernelsSanpatch(t *testing.T) {
	if os.Getenv("SANCHECK_MODE") != "" || os.Getenv("SANCHECK_KERNELS") != "" || os.Getenv("SANCHECK_FILTER") != "" {
		t.Skip("skipping planted sanpatch control when SANCHECK_MODE/SANCHECK_KERNELS/SANCHECK_FILTER is set")
	}
	h := cudatest.EnsureLock(t)
	t.Logf("gpu-lock: %s", h.Owner().String())

	nvcc, _ := cudatest.NVCC(t)
	arch := detectTargetArch(t, nvcc)
	ctx := context.Background()
	drvVer := sancheck.DriverVersion(ctx)
	dir := t.TempDir()

	patchCubin, info, err := sanpatch.CompilePatchCubin(ctx, nvcc, arch, dir)
	if err != nil {
		t.Fatalf("CompilePatchCubin(%s): %v", arch, err)
	}
	t.Logf("sanpatch Control 0 PASS: sm_%d sym=%s", info.Arch, info.SymbolName)

	// Subscribe BEFORE first CUDA call with global + shared + barrier hooks.
	oracle, err := sanpatch.Install(sancheck.DefaultSanpatchConfig(patchCubin))
	if err != nil {
		t.Fatalf("sanpatch.Install: %v", err)
	}
	defer func() { _ = oracle.Close() }()

	if err := driver.Load(""); err != nil {
		t.Fatalf("driver.Load: %v", err)
	}
	if err := cuda.Init(); err != nil {
		t.Fatalf("cuda.Init: %v", err)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatalf("cuda.NewDevice: %v", err)
	}
	defer func() { _ = dev.Close() }()
	pctx, err := dev.PrimaryContext()
	if err != nil {
		t.Fatalf("PrimaryContext: %v", err)
	}
	rawCtx := pctx.Raw()
	stream := dev.DefaultStream()

	plantedCubin := compileCU(t, nvcc, arch, dir, "planted", sancheck.PlantedSource)
	mod, err := cuda.LoadModule(dev, plantedCubin)
	if err != nil {
		t.Fatalf("LoadModule(planted): %v", err)
	}
	defer func() { _ = mod.Close() }()

	rec := &sancheck.Receipt{
		Format:        sancheck.FormatVersion,
		CreatedAt:     time.Now().UTC().Format(time.RFC3339),
		Verdict:       receipt.Pass,
		DriverVersion: drvVer,
		TargetSM:      arch,
	}

	// 1. Verify untested-shape OOB control: tested n=256 passes, fuzzed legal shape catches OOB.
	untestedFn, err := mod.Function("plant_untested_shape_oob")
	if err != nil {
		t.Fatalf("Function(plant_untested_shape_oob): %v", err)
	}
	untestedShapes, err := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
		Kernel: "plant_untested_shape_oob",
		Tested: []map[string]int{{"n": 256}},
		Params: []sancheck.ParamBound{
			{Name: "n", Min: 1, Max: 512, Align: 1, Tile: 64, AllowOdd: true},
		},
	}, 16)
	if err != nil {
		t.Fatalf("LegalShapeSet: %v", err)
	}

	testedPassed := false
	edgeCaught := false
	for _, sh := range untestedShapes {
		n := sh.Params["n"]
		inBuf, err := cuda.Alloc[float32](dev, n)
		if err != nil {
			t.Fatalf("Alloc(in, %d): %v", n, err)
		}
		outBuf, err := cuda.Alloc[float32](dev, n)
		if err != nil {
			_ = inBuf.Close()
			t.Fatalf("Alloc(out, %d): %v", n, err)
		}
		inLo, inSz := inBuf.Allocation()
		outLo, outSz := outBuf.Allocation()
		if err := oracle.SetRanges(
			sanpatch.Range{Lo: uint64(inLo), Hi: uint64(inLo) + inSz},
			sanpatch.Range{Lo: uint64(outLo), Hi: uint64(outLo) + outSz},
		); err != nil {
			t.Fatalf("SetRanges: %v", err)
		}
		const block = 64
		grid := uint32((n + block - 1) / block)
		var snap sanpatch.Tracker
		err = sancheck.RunSanpatchLaunch(ctx, sancheck.DefaultSanpatchTimeout, oracle, func(_ context.Context) error {
			if err := untestedFn.Grid(grid, 1, 1).Block(block, 1, 1).On(stream).Launch(inBuf, outBuf, int32(n)); err != nil {
				return err
			}
			var sErr error
			snap, sErr = oracle.Snapshot(rawCtx, stream.Raw())
			return sErr
		})
		_ = inBuf.Close()
		_ = outBuf.Close()
		if err != nil {
			t.Fatalf("RunSanpatchLaunch(plant_untested_shape_oob, n=%d): %v", n, err)
		}

		v := receipt.Pass
		var findings []sancheck.Finding
		if snap.Violations > 0 {
			v = receipt.Fail
			fv, _ := snap.Violation()
			findings = append(findings, sancheck.Finding{
				Severity: "error",
				Headline: fmt.Sprintf("sanpatch global OOB addr=%#x size=%d", fv.Addr, fv.Size),
				PC:       fmt.Sprintf("%#x", fv.PC),
			})
		}
		rec.Entries = append(rec.Entries, sancheck.Entry{
			Kernel:        "plant_untested_shape_oob",
			Tool:          sancheck.ToolSanpatch,
			ToolVersion:   "sanpatch-multi",
			DriverVersion: drvVer,
			TargetSM:      arch,
			ShapeSource:   sh.Source,
			Shape:         sh.Params,
			Verdict:       v,
			ErrorCount:    int(snap.Violations),
			Findings:      findings,
		})
		if sh.Source == "tested" && snap.Violations == 0 {
			testedPassed = true
		}
		if sh.Source != "tested" && snap.Violations > 0 {
			edgeCaught = true
			break // one confirmed edge catch proves the gate works
		}
	}
	if !testedPassed || !edgeCaught {
		t.Fatalf("untested-shape control failed: testedPassed=%v edgeCaught=%v", testedPassed, edgeCaught)
	}
	t.Logf("PASS sanpatch untested-shape control: tested n=256 clean, edge shape caught OOB")

	// 2. Production kernel: nvidia/x/nn/shortconv/device.cu (shortconv_bf16)
	shortconvPath := filepath.Join("..", "..", "nn", "shortconv", "device.cu")
	shortconvSrc, err := os.ReadFile(shortconvPath)
	if err != nil {
		t.Fatalf("read %s: %v", shortconvPath, err)
	}
	shortconvCubin := compileCU(t, nvcc, arch, dir, "shortconv", string(shortconvSrc))
	staticProof, err := sancheck.AnalyzeStaticCubin(shortconvCubin, "shortconv_bf16", 0, [3]int{128, 1, 1})
	if err != nil {
		t.Logf("static analysis note (shortconv_bf16): %v", err)
	}

	scMod, err := cuda.LoadModule(dev, shortconvCubin)
	if err != nil {
		t.Fatalf("LoadModule(shortconv): %v", err)
	}
	defer func() { _ = scMod.Close() }()
	scFn, err := scMod.Function("shortconv_bf16")
	if err != nil {
		t.Fatalf("Function(shortconv_bf16): %v", err)
	}

	scShapes, err := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
		Kernel: "shortconv_bf16",
		Tested: []map[string]int{{"channels": 256, "taps": 4}},
		Params: []sancheck.ParamBound{
			{Name: "channels", Min: 1, Max: 1024, Align: 1, Tile: 128, AllowOdd: true},
			{Name: "taps", Min: 1, Max: 8, Align: 1, Tile: 4, AllowOdd: true},
		},
	}, 20)
	if err != nil {
		t.Fatalf("LegalShapeSet(shortconv_bf16): %v", err)
	}

	var scEntries []sancheck.Entry
	for _, sh := range scShapes {
		ch := sh.Params["channels"]
		taps := sh.Params["taps"]
		histElems := max(1, (taps-1)*ch)

		inBuf, err := cuda.Alloc[uint16](dev, ch)
		if err != nil {
			t.Fatalf("Alloc(in): %v", err)
		}
		wBuf, err := cuda.Alloc[uint16](dev, ch*taps)
		if err != nil {
			_ = inBuf.Close()
			t.Fatalf("Alloc(w): %v", err)
		}
		hBuf, err := cuda.Alloc[uint16](dev, histElems)
		if err != nil {
			_ = inBuf.Close()
			_ = wBuf.Close()
			t.Fatalf("Alloc(h): %v", err)
		}
		outBuf, err := cuda.Alloc[uint16](dev, ch)
		if err != nil {
			_ = inBuf.Close()
			_ = wBuf.Close()
			_ = hBuf.Close()
			t.Fatalf("Alloc(out): %v", err)
		}
		updBuf, err := cuda.Alloc[uint16](dev, histElems)
		if err != nil {
			_ = inBuf.Close()
			_ = wBuf.Close()
			_ = hBuf.Close()
			_ = outBuf.Close()
			t.Fatalf("Alloc(upd): %v", err)
		}

		var ranges []sanpatch.Range
		for _, b := range []interface{ Allocation() (driver.DevicePtr, uint64) }{inBuf, wBuf, hBuf, outBuf, updBuf} {
			lo, sz := b.Allocation()
			ranges = append(ranges, sanpatch.Range{Lo: uint64(lo), Hi: uint64(lo) + sz})
		}
		if err := oracle.SetRanges(ranges...); err != nil {
			t.Fatalf("SetRanges: %v", err)
		}

		grid := uint32((ch + 127) / 128)
		var snap sanpatch.Tracker
		err = sancheck.RunSanpatchLaunch(ctx, sancheck.DefaultSanpatchTimeout, oracle, func(_ context.Context) error {
			if err := scFn.Grid(grid, 1, 1).Block(128, 1, 1).On(stream).Launch(
				inBuf, wBuf, hBuf, outBuf, updBuf, uint32(ch), uint32(taps), uint32(1), float32(1.0),
			); err != nil {
				return err
			}
			var sErr error
			snap, sErr = oracle.Snapshot(rawCtx, stream.Raw())
			return sErr
		})
		_ = inBuf.Close()
		_ = wBuf.Close()
		_ = hBuf.Close()
		_ = outBuf.Close()
		_ = updBuf.Close()
		if err != nil {
			t.Fatalf("RunSanpatchLaunch(shortconv_bf16, %v): %v", sh.Params, err)
		}

		v := receipt.Pass
		var findings []sancheck.Finding
		if snap.Violations > 0 {
			v = receipt.Fail
			fv, _ := snap.Violation()
			findings = append(findings, sancheck.Finding{
				Severity: "error",
				Headline: fmt.Sprintf("sanpatch violation flags=%#x addr=%#x size=%d", fv.Flags, fv.Addr, fv.Size),
				PC:       fmt.Sprintf("%#x", fv.PC),
			})
		}
		e := sancheck.Entry{
			Kernel:        "shortconv_bf16",
			Tool:          sancheck.ToolSanpatch,
			ToolVersion:   "sanpatch-multi",
			DriverVersion: drvVer,
			TargetSM:      arch,
			ShapeSource:   sh.Source,
			Shape:         sh.Params,
			Verdict:       v,
			ErrorCount:    int(snap.Violations),
			Findings:      findings,
		}
		scEntries = append(scEntries, e)
		rec.Entries = append(rec.Entries, e)
	}

	// Cross-check static proof vs dynamic findings: report PROVER_SOUNDNESS_BUG first.
	if bugs := sancheck.CrossCheckStatic(staticProof, scEntries); len(bugs) > 0 {
		rec.SoundnessBugs = append(rec.SoundnessBugs, bugs...)
		rec.Verdict = receipt.Fail
		for _, b := range bugs {
			t.Errorf("%s: %s (%s)", b.Code, b.Kernel, b.Message)
		}
	}
	for _, e := range scEntries {
		if e.Verdict == receipt.Fail {
			rec.Verdict = receipt.Fail
			t.Errorf("shortconv_bf16 failed at %s shape %v: %+v", e.ShapeSource, e.Shape, e.Findings)
		}
	}

	// 3. Positive-control planted global OOB and barrier divergence under sanpatch.
	oobFn, err := mod.Function("plant_global_oob")
	if err != nil {
		t.Fatalf("Function(plant_global_oob): %v", err)
	}
	{
		const n = 64
		inBuf, err := cuda.Alloc[float32](dev, n)
		if err != nil {
			t.Fatalf("Alloc(oob in): %v", err)
		}
		outBuf, err := cuda.Alloc[float32](dev, n)
		if err != nil {
			_ = inBuf.Close()
			t.Fatalf("Alloc(oob out): %v", err)
		}
		inLo, inSz := inBuf.Allocation()
		outLo, outSz := outBuf.Allocation()
		_ = oracle.SetRanges(
			sanpatch.Range{Lo: uint64(inLo), Hi: uint64(inLo) + inSz},
			sanpatch.Range{Lo: uint64(outLo), Hi: uint64(outLo) + outSz},
		)
		var snap sanpatch.Tracker
		err = sancheck.RunSanpatchLaunch(ctx, sancheck.DefaultSanpatchTimeout, oracle, func(_ context.Context) error {
			if err := oobFn.Grid(1, 1, 1).Block(64, 1, 1).On(stream).Launch(inBuf, outBuf, int32(n)); err != nil {
				return err
			}
			var sErr error
			snap, sErr = oracle.Snapshot(rawCtx, stream.Raw())
			return sErr
		})
		_ = inBuf.Close()
		_ = outBuf.Close()
		if err != nil {
			t.Fatalf("RunSanpatchLaunch(plant_global_oob): %v", err)
		}
		if snap.Violations == 0 {
			t.Fatalf("sanpatch missed plant_global_oob")
		}
		t.Logf("PASS sanpatch plant_global_oob caught: violations=%d", snap.Violations)
	}

	barFn, err := mod.Function("plant_barrier_diverge")
	if err != nil {
		t.Fatalf("Function(plant_barrier_diverge): %v", err)
	}
	{
		const n = 64
		inBuf, err := cuda.Alloc[float32](dev, n)
		if err != nil {
			t.Fatalf("Alloc(bar in): %v", err)
		}
		outBuf, err := cuda.Alloc[float32](dev, n)
		if err != nil {
			_ = inBuf.Close()
			t.Fatalf("Alloc(bar out): %v", err)
		}
		inLo, inSz := inBuf.Allocation()
		outLo, outSz := outBuf.Allocation()
		_ = oracle.SetRanges(
			sanpatch.Range{Lo: uint64(inLo), Hi: uint64(inLo) + inSz},
			sanpatch.Range{Lo: uint64(outLo), Hi: uint64(outLo) + outSz},
		)
		var snap sanpatch.Tracker
		err = sancheck.RunSanpatchLaunch(ctx, sancheck.DefaultSanpatchTimeout, oracle, func(_ context.Context) error {
			if err := barFn.Grid(1, 1, 1).Block(64, 1, 1).On(stream).Launch(inBuf, outBuf, int32(n)); err != nil {
				return err
			}
			var sErr error
			snap, sErr = oracle.Snapshot(rawCtx, stream.Raw())
			return sErr
		})
		_ = inBuf.Close()
		_ = outBuf.Close()
		if err != nil {
			t.Fatalf("RunSanpatchLaunch(plant_barrier_diverge): %v", err)
		}
		if snap.BarrierDivergences == 0 {
			t.Fatalf("sanpatch missed plant_barrier_diverge (hits=%d)", snap.BarrierHits)
		}
		t.Logf("PASS sanpatch plant_barrier_diverge caught: hits=%d divergences=%d", snap.BarrierHits, snap.BarrierDivergences)
	}

	rec.KernelsChecked = 4
	rec.KernelsTotal = 4
	outPath := receiptOutPath(t, "lib_sanpatch_gate.json")
	if err := rec.WriteJSON(outPath); err != nil {
		t.Fatalf("WriteJSON: %v", err)
	}
	t.Logf("wrote sanpatch gate receipt (%d/%d kernels, %d entries): %s",
		rec.KernelsChecked, rec.KernelsTotal, len(rec.Entries), outPath)
}
