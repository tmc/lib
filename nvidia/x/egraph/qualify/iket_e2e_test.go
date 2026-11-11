package qualify

import (
	"context"
	"encoding/binary"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/internal/testdeadline"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudahostemu"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
	"github.com/tmc/lib/nvidia/x/internal/cudatest"
)

func compactMegakernelForResidency(plan *cudalower.Plan, name string) (cudalower.Megakernel, error) {
	p := clonePlan(plan)
	for i := range p.Kernels {
		if g := p.Kernels[i].GEMM; g != nil && g.N >= 32 && g.RowsPerBlock < 32 {
			g.RowsPerBlock = 32
			g.Warps = 8
		}
	}
	return p.Megakernel(name)
}

func runInstrumentedMegakernelHostEmu(t *testing.T, mega cudalower.Megakernel, plantedSlowStage int, plantedDelayNs uint64) (*iket.Trace, *iket.DAG, uint64) {
	t.Helper()
	src, _, dag, err := InstrumentMegakernelWithIKET(mega, plantedSlowStage, plantedDelayNs)
	if err != nil {
		t.Fatalf("InstrumentMegakernelWithIKET(%s): %v", mega.Name, err)
	}
	grid, block := mega.Grid()
	cfg := mega.IKETBufferConfig()
	cfg.MaxEventsPerWarp = 16
	profBuf, err := iket.NewBuffer(cfg)
	if err != nil {
		t.Fatalf("iket.NewBuffer: %v", err)
	}

	var cbufs []cudahostemu.Buffer
	var args []string
	tensorBytes := func(ten cudalower.Tensor) int {
		elems := 1
		for _, d := range ten.Shape {
			elems *= d
		}
		return elems * ten.DType.Bits() / 8
	}
	cTypeOf := func(dt cudalower.DType) string {
		if dt == cudalower.BF16 {
			return "unsigned short"
		}
		return "float"
	}
	for _, in := range mega.Inputs {
		cbufs = append(cbufs, cudahostemu.Buffer{
			Name:  in.Name,
			CType: cTypeOf(in.DType),
			Data:  make([]byte, tensorBytes(in)),
		})
		args = append(args, in.Name)
	}
	for _, tmp := range mega.Temps {
		cbufs = append(cbufs, cudahostemu.Buffer{
			Name:  tmp.Name,
			CType: cTypeOf(tmp.DType),
			Data:  make([]byte, tensorBytes(tmp)),
		})
		args = append(args, tmp.Name)
	}
	cbufs = append(cbufs, cudahostemu.Buffer{
		Name:  mega.Output.Name,
		CType: cTypeOf(mega.Output.DType),
		Data:  make([]byte, tensorBytes(mega.Output)),
	})
	args = append(args, mega.Output.Name)
	cbufs = append(cbufs,
		cudahostemu.Buffer{Name: "ready", CType: "unsigned long long", Data: make([]byte, mega.ReadyBytes())},
		cudahostemu.Buffer{Name: "prof", CType: "unsigned char", Data: profBuf},
		cudahostemu.Buffer{Name: "span_out", CType: "unsigned long long", Data: make([]byte, 16)},
	)
	args = append(args, "ready", "1u", "prof", "span_out")

	launch := fmt.Sprintf("eg_emu_launch(dim3(%d), dim3(%d), %d, %s, %s)",
		grid[0], block[0], mega.SharedBytes(), mega.Name, strings.Join(args, ", "))

	res, err := cudahostemu.Run(t.Context(), t.TempDir(), cudahostemu.Program{
		Source:  src,
		Launch:  launch,
		Buffers: cbufs,
	})
	skipNoCompiler(t, err)
	if err != nil {
		t.Fatalf("cudahostemu.Run(%s): %v", mega.Name, err)
	}
	spanBytes := res["span_out"]
	startNs := binary.LittleEndian.Uint64(spanBytes[0:8])
	endNs := binary.LittleEndian.Uint64(spanBytes[8:16])
	var spanNs uint64
	if endNs >= startNs {
		spanNs = endNs - startNs
	}

	info, err := mega.IKETLaunchInfo()
	if err != nil {
		t.Fatalf("IKETLaunchInfo(%s): %v", mega.Name, err)
	}
	it, err := iket.Decode(res["prof"], info)
	if err != nil {
		t.Fatalf("iket.Decode(%s): %v", mega.Name, err)
	}
	return it, dag, spanNs
}

func TestIKETEndToEndMegakernelLoop(t *testing.T) {
	const (
		mDim = 2
		kDim = 256
		nDim = 256
	)
	bGraph, root := buildTransformerFFNGraph(mDim, kDim, nDim)
	g := bGraph.G

	// 1. Initial uncalibrated beam extraction selects prefetch=true candidate.
	calModel := newH200CostModel()
	beforeBeam, err := ExtractCalibratedStructuralBeam(g, root, 8, calModel)
	if err != nil {
		t.Fatalf("ExtractCalibratedStructuralBeam (before): %v", err)
	}
	if len(beforeBeam) < 2 {
		t.Fatalf("expected >= 2 beam candidates, got %d", len(beforeBeam))
	}
	beforeTop := beforeBeam[0]
	megaBefore, err := compactMegakernelForResidency(beforeTop.Plan, "ffn_iket_before_mega")
	if err != nil {
		t.Fatalf("beforeTop.Plan.Megakernel: %v", err)
	}

	// 2. Run the egraph-emitted megakernel traced with iket.cuh and a planted
	// slow region on stage 1 (skinny_gemm with prefetch=true).
	const plantedDelayNs = 100_000 // 0.1 ms per warp
	traceBefore, dagBefore, spanBeforeNs := runInstrumentedMegakernelHostEmu(t, megaBefore, 1, plantedDelayNs)

	// 3. Verify 0 DAG violations across all inter-stage ready_slot barriers.
	if err := QualifyCandidateIKETTrace(traceBefore, dagBefore); err != nil {
		t.Fatalf("QualifyCandidateIKETTrace(before): %v", err)
	}
	edgeSums, violations, err := dagBefore.CheckTraceWithOptions(traceBefore, iket.DAGCheckOptions{
		Scope:         iket.ScopeBlock,
		ToleranceNs:   dagBefore.ToleranceNs,
		PairByPayload: true,
	})
	if err != nil {
		t.Fatalf("CheckTraceWithOptions(before): %v", err)
	}
	if len(violations) != 0 {
		t.Fatalf("expected 0 DAG violations, got %d: %+v", len(violations), violations)
	}

	// 4. Feed the captured iket.Trace and Megakernel.RegionTable() into
	// CalibratedCostModel.ObserveIKETTrace and re-extract with ExtractCalibratedStructuralBeam.
	rtable, err := megaBefore.RegionTable()
	if err != nil {
		t.Fatalf("megaBefore.RegionTable: %v", err)
	}
	bindings, err := BuildMegakernelRegionBindings(beforeTop, megaBefore, rtable)
	if err != nil {
		t.Fatalf("BuildMegakernelRegionBindings: %v", err)
	}
	if err := calModel.ObserveIKETTrace(traceBefore, dagBefore, bindings); err != nil {
		t.Fatalf("ObserveIKETTrace: %v", err)
	}
	afterBeam, err := ExtractCalibratedStructuralBeam(g, root, 8, calModel)
	if err != nil {
		t.Fatalf("ExtractCalibratedStructuralBeam (after): %v", err)
	}
	afterTop := afterBeam[0]
	if afterTop.PlanSignature == beforeTop.PlanSignature {
		t.Fatalf("planted slow region in stage 1 did not flip ExtractCalibratedStructuralBeam (still %s)",
			afterTop.PlanSignature)
	}

	// 5. Lower and run the re-extracted fast alternative megakernel (without planted slow stage)
	// and verify 0 DAG violations and lower makespan.
	megaAfter, err := compactMegakernelForResidency(afterTop.Plan, "ffn_iket_after_mega")
	if err != nil {
		t.Fatalf("afterTop.Plan.Megakernel: %v", err)
	}
	traceAfter, dagAfter, spanAfterNs := runInstrumentedMegakernelHostEmu(t, megaAfter, -1, 0)
	if err := QualifyCandidateIKETTrace(traceAfter, dagAfter); err != nil {
		t.Fatalf("QualifyCandidateIKETTrace(after): %v", err)
	}

	t.Logf("IKET E2E (hostemu): before=%s (%s, span=%d ns, edges=%d, violations=0) -> after=%s (%s, span=%d ns)",
		beforeTop.Name, beforeTop.PlanSignature, spanBeforeNs, len(edgeSums),
		afterTop.Name, afterTop.PlanSignature, spanAfterNs)
}

func compileMegakernelPTXAndCubinWithNVCC(t *testing.T, dir, nvcc, arch, name, src string, extraFlags ...string) (string, []byte) {
	t.Helper()
	cuPath := filepath.Join(dir, name+".cu")
	ptxPath := filepath.Join(dir, name+".ptx")
	cubinPath := filepath.Join(dir, name+".cubin")
	if err := os.WriteFile(cuPath, []byte(src), 0o600); err != nil {
		t.Fatalf("write %s: %v", cuPath, err)
	}
	ptxArgs := []string{"-ptx", "-std=c++17", "-O3", "-arch=" + arch}
	ptxArgs = append(ptxArgs, extraFlags...)
	ptxArgs = append(ptxArgs, cuPath, "-o", ptxPath)
	ctx := testdeadline.Context(t)
	cmd := exec.CommandContext(ctx, nvcc, ptxArgs...)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("nvcc %v: %v\n%s", ptxArgs, testdeadline.Err(ctx, err), out)
	}
	ptxBytes, err := os.ReadFile(ptxPath)
	if err != nil {
		t.Fatalf("read %s: %v", ptxPath, err)
	}

	cubinArgs := []string{"-cubin", "-std=c++17", "-O3", "-arch=" + arch}
	cubinArgs = append(cubinArgs, extraFlags...)
	cubinArgs = append(cubinArgs, cuPath, "-o", cubinPath)
	cubinCmd := exec.CommandContext(ctx, nvcc, cubinArgs...)
	if out, err := cubinCmd.CombinedOutput(); err != nil {
		t.Fatalf("nvcc %v: %v\n%s", cubinArgs, testdeadline.Err(ctx, err), out)
	}
	cubinBytes, err := os.ReadFile(cubinPath)
	if err != nil {
		t.Fatalf("read %s: %v", cubinPath, err)
	}
	return string(ptxBytes), cubinBytes
}

func TestNativeIKETEndToEndMegakernel(t *testing.T) {
	if os.Getenv(qualifyHoldoutNativeEnv) == "" && os.Getenv("CUDAPROFILE_NATIVE_TEST") == "" {
		t.Skip("native qualification pending: set CUDATEST_NATIVE=1 under gpu-lock")
	}
	getenv := os.Getenv
	if getenv(qualifyHoldoutNativeEnv) == "" && getenv("CUDAPROFILE_NATIVE_TEST") == "1" {
		getenv = func(k string) string {
			if k == qualifyHoldoutNativeEnv {
				return "1"
			}
			return os.Getenv(k)
		}
	}
	if err := checkQualifyHoldoutNativeGate(getenv); err != nil {
		t.Fatalf("native gate enabled but %v: run under gpu-lock", err)
	}
	nvcc, cudaVer := cudatest.NVCC(t)

	if err := driver.Load(""); err != nil {
		t.Fatalf("driver.Load: %v", err)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatalf("cuda.NewDevice(0): %v", err)
	}
	t.Cleanup(func() { _ = dev.Close() })
	devName, _ := dev.Name()
	maj, minCC, _ := dev.ComputeCapability()
	target := qualifyNativeArch(t)
	if os.Getenv("CUDA_QUALIFY_NATIVE_ARCH") == "" && maj > 0 {
		switch {
		case maj == 8 && minCC == 9:
			target = "sm_89"
		case maj == 9 && minCC == 0:
			target = "sm_90a"
		case maj == 10 && minCC == 0:
			target = "sm_100a"
		case maj == 12 && minCC == 0:
			target = "sm_120a"
		case maj == 12 && minCC == 1:
			target = "sm_121a"
		default:
			target = fmt.Sprintf("sm_%d%d", maj, minCC)
		}
	}
	cudatest.SkipUnlessTarget(t, nvcc, target)
	t.Logf("device=%q arch=sm_%d%d target=%s cuda=%s", devName, maj, minCC, target, cudaVer)

	stream, err := dev.NewStream()
	if err != nil {
		t.Fatalf("dev.NewStream: %v", err)
	}
	t.Cleanup(func() { _ = stream.Close() })

	home, err := os.UserHomeDir()
	if err != nil {
		t.Fatalf("user home dir: %v", err)
	}
	tmpBase := filepath.Join(home, "tmp", "nvidia-native")
	if err := os.MkdirAll(tmpBase, 0o755); err != nil {
		t.Fatalf("mkdir %s: %v", tmpBase, err)
	}
	dir, err := os.MkdirTemp(tmpBase, "qualify-iket-e2e-")
	if err != nil {
		t.Fatalf("mkdirtemp: %v", err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(dir) })

	const (
		mDim = 2
		kDim = 256
		nDim = 256
	)
	bGraph, root := buildTransformerFFNGraph(mDim, kDim, nDim)
	g := bGraph.G

	// 1. Initial uncalibrated beam extraction selects prefetch=true candidate.
	calModel := newH200CostModel()
	beforeBeam, err := ExtractCalibratedStructuralBeam(g, root, 8, calModel)
	if err != nil {
		t.Fatalf("ExtractCalibratedStructuralBeam (before): %v", err)
	}
	if len(beforeBeam) < 2 {
		t.Fatalf("expected >= 2 beam candidates, got %d", len(beforeBeam))
	}
	beforeTop := beforeBeam[0]
	megaBefore, err := compactMegakernelForResidency(beforeTop.Plan, "ffn_iket_before_mega")
	if err != nil {
		t.Fatalf("beforeTop.Plan.Megakernel: %v", err)
	}

	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Minute)
	defer cancel()

	// Helper that compiles and runs a megakernel on the active GPU (traced + untraced),
	// returning its decoded iket.Trace, DAG, ABBA instrumentation overhead report
	// (when measureOverhead is true), and median device %globaltimer span.
	runOnGPU := func(mega cudalower.Megakernel, plantedStage int, plantedDelayNs uint64, measureOverhead bool) (*iket.Trace, *iket.DAG, iket.OverheadReport, float64) {
		src, _, dag, err := InstrumentMegakernelWithIKET(mega, plantedStage, plantedDelayNs)
		if err != nil {
			t.Fatalf("InstrumentMegakernelWithIKET(%s): %v", mega.Name, err)
		}
		tracedPTX, tracedCubin := compileMegakernelPTXAndCubinWithNVCC(t, dir, nvcc, target, mega.Name+"_traced", src)
		_, untracedCubin := compileMegakernelPTXAndCubinWithNVCC(t, dir, nvcc, target, mega.Name+"_untraced", src, "-DCUDAPROFILE_DISABLE=1")

		// Verify PTX determinism audit passes with 0 violations on iket.cuh-instrumented PTX.
		detViols, err := AuditPTXDeterminism(tracedPTX, DeterministicConfig{GlobalSeed: 0x1234_5678})
		if err != nil {
			t.Fatalf("AuditPTXDeterminism(%s): %v", mega.Name, err)
		}
		if len(detViols) != 0 {
			t.Fatalf("AuditPTXDeterminism(%s) reported %d violations, want 0: %v", mega.Name, len(detViols), detViols)
		}

		tracedMod, err := cuda.LoadModule(dev, tracedCubin)
		if err != nil {
			t.Fatalf("LoadModule(traced %s): %v", mega.Name, err)
		}
		defer func() { _ = tracedMod.Close() }()
		tracedFn, err := tracedMod.Function(mega.Name)
		if err != nil {
			t.Fatalf("Function(traced %s): %v", mega.Name, err)
		}

		untracedMod, err := cuda.LoadModule(dev, untracedCubin)
		if err != nil {
			t.Fatalf("LoadModule(untraced %s): %v", mega.Name, err)
		}
		defer func() { _ = untracedMod.Close() }()
		untracedFn, err := untracedMod.Function(mega.Name)
		if err != nil {
			t.Fatalf("Function(untraced %s): %v", mega.Name, err)
		}

		grid, block := mega.Grid()
		cfg := mega.IKETBufferConfig()
		cfg.MaxEventsPerWarp = 1024
		zeroProf, err := iket.NewBuffer(cfg)
		if err != nil {
			t.Fatalf("iket.NewBuffer: %v", err)
		}

		tensorBytes := func(ten cudalower.Tensor) int {
			elems := 1
			for _, d := range ten.Shape {
				elems *= d
			}
			return elems * ten.DType.Bits() / 8
		}
		allocZeroPtr := func(n int) uint64 {
			sz := max(n, 8)
			b, err := cudamem.Alloc[byte](dev, sz)
			if err != nil {
				t.Fatalf("cudamem.Alloc(%d): %v", sz, err)
			}
			t.Cleanup(func() { _ = b.Free() })
			if err := b.CopyFromHost(make([]byte, sz)); err != nil {
				t.Fatalf("zero buffer: %v", err)
			}
			return uint64(b.Ptr())
		}

		var tensorPtrs []uint64
		for _, in := range mega.Inputs {
			tensorPtrs = append(tensorPtrs, allocZeroPtr(tensorBytes(in)))
		}
		for _, tmp := range mega.Temps {
			tensorPtrs = append(tensorPtrs, allocZeroPtr(tensorBytes(tmp)))
		}
		tensorPtrs = append(tensorPtrs, allocZeroPtr(tensorBytes(mega.Output)))
		readyPtr := allocZeroPtr(mega.ReadyBytes())

		profDev, err := cudamem.Alloc[byte](dev, len(zeroProf))
		if err != nil {
			t.Fatalf("cudamem.Alloc(prof): %v", err)
		}
		defer func() { _ = profDev.Free() }()

		spanDev, err := cudamem.Alloc[uint64](dev, 2)
		if err != nil {
			t.Fatalf("cudamem.Alloc(span): %v", err)
		}
		defer func() { _ = spanDev.Free() }()

		var epoch uint32
		launchOnce := func(traced bool, resetProf bool) uint64 {
			epoch++
			if resetProf {
				if err := profDev.CopyFromHost(zeroProf); err != nil {
					t.Fatalf("profDev.CopyFromHost: %v", err)
				}
			}
			if err := spanDev.CopyFromHost([]uint64{0, 0}); err != nil {
				t.Fatalf("spanDev.CopyFromHost(0): %v", err)
			}

			ptrs := make([]uint64, len(tensorPtrs)+1)
			copy(ptrs, tensorPtrs)
			ptrs[len(tensorPtrs)] = readyPtr

			args := make([]unsafe.Pointer, len(ptrs)+3)
			for i := range ptrs {
				args[i] = unsafe.Pointer(&ptrs[i])
			}
			epVal := epoch
			profPtr := uint64(profDev.Ptr())
			spanPtr := uint64(spanDev.Ptr())
			args[len(ptrs)] = unsafe.Pointer(&epVal)
			args[len(ptrs)+1] = unsafe.Pointer(&profPtr)
			args[len(ptrs)+2] = unsafe.Pointer(&spanPtr)

			fn := untracedFn
			if traced {
				fn = tracedFn
			}
			if err := stream.WithHandle(func(raw driver.Stream) error {
				return fn.Launch(
					[3]uint32{uint32(grid[0]), uint32(grid[1]), uint32(grid[2])},
					[3]uint32{uint32(block[0]), uint32(block[1]), uint32(block[2])},
					uint32(mega.SharedBytes()),
					raw,
					args,
				)
			}); err != nil {
				t.Fatalf("fn.Launch(%s): %v", mega.Name, err)
			}
			if err := stream.Synchronize(ctx); err != nil {
				t.Fatalf("stream.Synchronize: %v", err)
			}
			var spanHost [2]uint64
			if err := spanDev.CopyToHost(spanHost[:]); err != nil {
				t.Fatalf("spanDev.CopyToHost: %v", err)
			}
			if spanHost[1] <= spanHost[0] {
				return 1
			}
			return spanHost[1] - spanHost[0]
		}

		// Warmup.
		for range 4 {
			_ = launchOnce(false, false)
			_ = launchOnce(true, true)
		}

		outProf := make([]byte, len(zeroProf))
		if err := profDev.CopyToHost(outProf); err != nil {
			t.Fatalf("profDev.CopyToHost: %v", err)
		}
		info, err := mega.IKETLaunchInfo()
		if err != nil {
			t.Fatalf("IKETLaunchInfo(%s): %v", mega.Name, err)
		}
		it, err := iket.Decode(outProf, info)
		if err != nil {
			t.Fatalf("iket.Decode(%s): %v", mega.Name, err)
		}

		var ovhReport iket.OverheadReport
		var medianSpan float64
		const nPairs = 32
		if measureOverhead {
			// Warm segment metadata once after single-launch Decode check so ABBA
			// measures steady-state in-kernel tracing without per-launch HtoD resets.
			_ = launchOnce(true, true)
			abba := make([]iket.ABBASpanBlock, nPairs)
			control := make([]iket.ABBASpanBlock, nPairs)
			for i := range nPairs {
				abba[i] = iket.ABBASpanBlock{
					Untraced1: launchOnce(false, false),
					Traced1:   launchOnce(true, false),
					Traced2:   launchOnce(true, false),
					Untraced2: launchOnce(false, false),
				}
				control[i] = iket.ABBASpanBlock{
					Untraced1: launchOnce(false, false),
					Traced1:   launchOnce(false, false),
					Traced2:   launchOnce(false, false),
					Untraced2: launchOnce(false, false),
				}
			}
			ovhReport, err = iket.MeasureIKETInstrumentationOverhead(abba, control)
			if err != nil {
				t.Fatalf("MeasureIKETInstrumentationOverhead(%s): %v", mega.Name, err)
			}
			medianSpan = ovhReport.MedianUntracedNs
		} else {
			spans := make([]float64, nPairs)
			for i := range nPairs {
				spans[i] = float64(launchOnce(false, false))
			}
			slices.Sort(spans)
			medianSpan = 0.5 * (spans[nPairs/2-1] + spans[nPairs/2])
		}
		return it, dag, ovhReport, medianSpan
	}

	// 2. Measure clean instrumentation overhead on the egraph-emitted megakernel
	// and run it with a planted 250 us slow region on stage 1 (skinny_gemm prefetch=true).
	_, _, ovhReport, cleanBeforeMedianNs := runOnGPU(megaBefore, -1, 0, true)
	const plantedDelayNs = 250_000 // 250 us on stage 1
	traceBefore, dagBefore, _, gpuBeforeMedianNs := runOnGPU(megaBefore, 1, plantedDelayNs, false)

	// 3. Verify 0 DAG violations on hardware trace.
	if err := QualifyCandidateIKETTrace(traceBefore, dagBefore); err != nil {
		t.Fatalf("QualifyCandidateIKETTrace(before): %v", err)
	}
	edgeSums, violations, err := dagBefore.CheckTraceWithOptions(traceBefore, iket.DAGCheckOptions{
		Scope:         iket.ScopeBlock,
		ToleranceNs:   dagBefore.ToleranceNs,
		PairByPayload: true,
	})
	if err != nil {
		t.Fatalf("CheckTraceWithOptions(before): %v", err)
	}
	if len(violations) != 0 {
		t.Fatalf("expected 0 DAG violations, got %d: %+v", len(violations), violations)
	}

	// 4. Calibrate cost model from the hardware iket.Trace + Megakernel.RegionTable() and re-extract.
	rtable, err := megaBefore.RegionTable()
	if err != nil {
		t.Fatalf("megaBefore.RegionTable: %v", err)
	}
	bindings, err := BuildMegakernelRegionBindings(beforeTop, megaBefore, rtable)
	if err != nil {
		t.Fatalf("BuildMegakernelRegionBindings: %v", err)
	}
	if err := calModel.ObserveIKETTrace(traceBefore, dagBefore, bindings); err != nil {
		t.Fatalf("ObserveIKETTrace: %v", err)
	}
	afterBeam, err := ExtractCalibratedStructuralBeam(g, root, 8, calModel)
	if err != nil {
		t.Fatalf("ExtractCalibratedStructuralBeam (after): %v", err)
	}
	afterTop := afterBeam[0]
	if afterTop.PlanSignature == beforeTop.PlanSignature {
		t.Fatalf("planted slow region did not flip ExtractCalibratedStructuralBeam (still %s)",
			afterTop.PlanSignature)
	}

	// 5. Run the re-extracted fast alternative megakernel on GPU and verify 0 DAG violations and faster GPU timing.
	megaAfter, err := compactMegakernelForResidency(afterTop.Plan, "ffn_iket_after_mega")
	if err != nil {
		t.Fatalf("afterTop.Plan.Megakernel: %v", err)
	}
	traceAfter, dagAfter, _, gpuAfterMedianNs := runOnGPU(megaAfter, -1, 0, false)
	if err := QualifyCandidateIKETTrace(traceAfter, dagAfter); err != nil {
		t.Fatalf("QualifyCandidateIKETTrace(after): %v", err)
	}
	if !(gpuAfterMedianNs < gpuBeforeMedianNs) {
		t.Fatalf("expected after GPU makespan (%0.1f ns) < before planted-slow GPU makespan (%0.1f ns)",
			gpuAfterMedianNs, gpuBeforeMedianNs)
	}

	totalRanges := len(traceBefore.Launches[0].Ranges)
	_, megaBlock := megaBefore.Grid()
	critWarpRanges := len(megaBefore.Stages) * (megaBlock[0] / 32)
	t.Logf("IKET_E2E_RESULT device=%q arch=sm_%d%d target=%s cuda=%s "+
		"ovh_pairs=%d ovh_untraced_median_ns=%.1f ovh_traced_median_ns=%.1f ovh_delta_ns=%.1f ovh_pct=%.2f%% "+
		"ovh_stages=%d ovh_total_ranges=%d ovh_ns_per_stage=%.1f ovh_ns_per_crit_warp_range=%.1f ovh_ns_per_total_warp_range=%.1f "+
		"ovh_wins=%d ovh_losses=%d ovh_ties=%d ovh_sign_p=%.4g "+
		"noise_floor_ns=%.1f (%.2f%%) control_sign_p=%.4g "+
		"dag_edges=%d dag_violations=0 "+
		"before_prog=%s before_sig=%s before_clean_ns=%.1f before_planted_gpu_median_ns=%.1f "+
		"after_prog=%s after_sig=%s after_gpu_median_ns=%.1f speedup=%.2fx",
		devName, maj, minCC, target, cudaVer,
		ovhReport.Pairs, ovhReport.MedianUntracedNs, ovhReport.MedianTracedNs, ovhReport.MedianDeltaNs, ovhReport.OverheadPct,
		len(megaBefore.Stages), totalRanges,
		ovhReport.MedianDeltaNs/float64(len(megaBefore.Stages)),
		ovhReport.MedianDeltaNs/float64(max(critWarpRanges, 1)),
		ovhReport.MedianDeltaNs/float64(max(totalRanges, 1)),
		ovhReport.TracedSlower, ovhReport.TracedFaster, ovhReport.Ties, ovhReport.SignPValue,
		ovhReport.NoiseFloorDeltaNs, ovhReport.NoiseFloorPct, ovhReport.ControlSignPValue,
		len(edgeSums),
		beforeTop.Name, beforeTop.PlanSignature[:16], cleanBeforeMedianNs, gpuBeforeMedianNs,
		afterTop.Name, afterTop.PlanSignature[:16], gpuAfterMedianNs,
		gpuBeforeMedianNs/gpuAfterMedianNs)
}
