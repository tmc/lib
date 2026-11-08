package cudaprof

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"
	"unsafe"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cudalock"
	"github.com/tmc/lib/nvidia/x/cudaroofline"
	"github.com/tmc/lib/nvidia/x/cuptiactivity"
	"github.com/tmc/lib/nvidia/x/internal/cudatest"
)

type nativeStepOpSpec struct {
	op       string
	kernel   string
	targetNs uint64
	launches int
}

var defaultNativeStepSpecs = []nativeStepOpSpec{
	{op: "rmsnorm", kernel: "rmsnorm_kernel", targetNs: 600_000, launches: 2},
	{op: "qkv", kernel: "qkv_proj_kernel", targetNs: 800_000, launches: 2},
	{op: "rope", kernel: "rope_kernel", targetNs: 550_000, launches: 1},
	{op: "attn", kernel: "attn_decode_kernel", targetNs: 1_200_000, launches: 1},
	{op: "o_proj", kernel: "o_proj_kernel", targetNs: 700_000, launches: 1},
	{op: "mlp", kernel: "mlp_swiglu_kernel", targetNs: 1_100_000, launches: 2},
	{op: "lm_head", kernel: "lm_head_kernel", targetNs: 1_000_000, launches: 1},
}

func buildStepPTXModule(target string, specs []nativeStepOpSpec) []byte {
	var b strings.Builder
	// Use PTX 8.0 with sm_80 so the PTX JIT-compiles cleanly on both sm_89 (L4,
	// CUDA 12.9/driver 580) and sm_121a (GB10, CUDA 13.4/driver 580).
	_ = target
	b.WriteString(".version 8.0\n.target sm_80\n.address_size 64\n\n")
	for _, sp := range specs {
		fmt.Fprintf(&b, `.visible .entry %s(
	.param .u64 param_out,
	.param .u64 param_target_ns,
	.param .u32 param_slot
)
{
	.reg .pred %%p1;
	.reg .b32 %%r<4>;
	.reg .b64 %%rd<8>;
	.reg .f32 %%f<4>;

	ld.param.u64 %%rd1, [param_out];
	ld.param.u64 %%rd2, [param_target_ns];
	ld.param.u32 %%r1, [param_slot];

	mov.f32 %%f1, 0f3F800000;
	mov.f32 %%f2, 0f3F000000;
	mov.u64 %%rd3, %%globaltimer;
$L_loop_%s:
	fma.rn.f32 %%f1, %%f1, %%f2, %%f2;
	mov.u64 %%rd4, %%globaltimer;
	sub.u64 %%rd5, %%rd4, %%rd3;
	setp.lt.u64 %%p1, %%rd5, %%rd2;
	@%%p1 bra $L_loop_%s;

	mul.wide.u32 %%rd6, %%r1, 4;
	add.u64 %%rd7, %%rd1, %%rd6;
	st.global.f32 [%%rd7], %%f1;
	ret;
}

`, sp.kernel, sp.kernel, sp.kernel)
	}
	return []byte(b.String())
}

type nativeStepHarness struct {
	dev     driver.Device
	devName string
	sm      string
	drvVer  int
	ctx     driver.Context
	stream  driver.Stream
	mod     driver.Module
	funcs   map[string]driver.Function
	dptr    driver.DevicePtr
	slots   int
}

func newNativeStepHarness(t *testing.T, specs []nativeStepOpSpec) *nativeStepHarness {
	t.Helper()
	runtime.LockOSThread()
	t.Cleanup(runtime.UnlockOSThread)

	if err := driver.Init(0); err != nil {
		t.Fatalf("driver.Init: %v", err)
	}
	drvVer, err := driver.DriverGetVersion()
	if err != nil {
		t.Fatalf("driver.DriverGetVersion: %v", err)
	}
	dev, err := driver.DeviceGet(0)
	if err != nil {
		t.Fatalf("driver.DeviceGet(0): %v", err)
	}
	devName, err := dev.Name()
	if err != nil {
		t.Fatalf("dev.Name: %v", err)
	}
	major, err := dev.Attribute(driver.DevAttrComputeCapabilityMajor)
	if err != nil {
		t.Fatalf("ComputeCapabilityMajor: %v", err)
	}
	minor, err := dev.Attribute(driver.DevAttrComputeCapabilityMinor)
	if err != nil {
		t.Fatalf("ComputeCapabilityMinor: %v", err)
	}
	sm := fmt.Sprintf("sm_%d%d", major, minor)

	ctx, err := driver.NewContext(dev, 0)
	if err != nil {
		t.Fatalf("driver.NewContext: %v", err)
	}
	t.Cleanup(func() { _ = ctx.Close() })

	stream, err := driver.NewStream(driver.StreamNonBlocking)
	if err != nil {
		t.Fatalf("driver.NewStream: %v", err)
	}
	t.Cleanup(func() { _ = stream.Close() })

	ptx := buildStepPTXModule(sm, specs)
	ptxWithNull := append(ptx, 0)
	mod, err := driver.ModuleLoadData(ptxWithNull)
	if err != nil {
		t.Fatalf("driver.ModuleLoadData: %v", err)
	}
	t.Cleanup(func() { _ = mod.Close() })

	funcs := make(map[string]driver.Function, len(specs))
	var totalSlots int
	for _, sp := range specs {
		fn, err := mod.Function(sp.kernel)
		if err != nil {
			t.Fatalf("mod.Function(%q): %v", sp.kernel, err)
		}
		funcs[sp.kernel] = fn
		totalSlots += sp.launches
	}

	dptr, err := driver.MemAllocBytes(uint(totalSlots * 4))
	if err != nil {
		t.Fatalf("driver.MemAllocBytes: %v", err)
	}
	t.Cleanup(func() { _ = dptr.Free() })

	return &nativeStepHarness{
		dev:     dev,
		devName: devName,
		sm:      sm,
		drvVer:  drvVer,
		ctx:     ctx,
		stream:  stream,
		mod:     mod,
		funcs:   funcs,
		dptr:    dptr,
		slots:   totalSlots,
	}
}

func (h *nativeStepHarness) zeroOutput(t *testing.T) {
	t.Helper()
	zeros := make([]float32, h.slots)
	if err := h.dptr.CopyFromHost(zeros); err != nil {
		t.Fatalf("CopyFromHost(zeros): %v", err)
	}
}

func (h *nativeStepHarness) verifyOutput(t *testing.T) {
	t.Helper()
	got := make([]float32, h.slots)
	if err := h.dptr.CopyToHost(got); err != nil {
		t.Fatalf("CopyToHost: %v", err)
	}
	for i, v := range got {
		if v == 0 || math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("output[%d] = %v, want finite non-zero result", i, v)
		}
	}
}

//go:noinline
func (h *nativeStepHarness) runStepOps(ctx context.Context, specs []nativeStepOpSpec, step string) error {
	stepCtx := ctx
	if step != "" {
		stepCtx = Label(ctx, "step", step)
	}
	var slot uint32
	var launchErr error
	for _, sp := range specs {
		fn := h.funcs[sp.kernel]
		sp := sp
		Do(stepCtx, Labels("op", sp.op), func(context.Context) {
			for i := 0; i < sp.launches; i++ {
				outPtr := h.dptr
				targetNs := sp.targetNs
				curSlot := slot
				slot++
				params := []unsafe.Pointer{
					unsafe.Pointer(&outPtr),
					unsafe.Pointer(&targetNs),
					unsafe.Pointer(&curSlot),
				}
				if err := fn.LaunchKernel(driver.Dims(1, 1, 1), driver.Dims(32, 1, 1), 0, h.stream, params); err != nil && launchErr == nil {
					launchErr = err
				}
			}
		})
		if launchErr != nil {
			return launchErr
		}
	}
	return nil
}

func requireNativeStepGate(t *testing.T) {
	t.Helper()
	if os.Getenv("CUDAPROF_NATIVE_TEST") != "1" {
		t.Skip("native qualification pending: CUDAPROF_NATIVE_TEST=1 required")
	}
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatalf("gpu-lock required: %v", err)
	}
	nvccPath, cudaVer := cudatest.NVCC(t)
	t.Logf("toolchain provenance: nvcc=%s version=%s", nvccPath, cudaVer)
}

func TestNativeStepProfilerEager(t *testing.T) {
	requireNativeStepGate(t)
	ResetExternalStacks()
	ResetExternalLabels()
	ResetGraphNodes()
	t.Cleanup(func() {
		ResetExternalStacks()
		ResetExternalLabels()
		ResetGraphNodes()
	})

	h := newNativeStepHarness(t, defaultNativeStepSpecs)
	t.Logf("device=%q arch=%s driver=%d", h.devName, h.sm, h.drvVer)

	// Warm up JIT and CUPTI before timed/profiled step.
	h.zeroOutput(t)
	if err := h.runStepOps(context.Background(), defaultNativeStepSpecs, "warmup"); err != nil {
		t.Fatalf("warmup runStepOps: %v", err)
	}
	if err := h.stream.Synchronize(); err != nil {
		t.Fatalf("warmup Synchronize: %v", err)
	}
	h.verifyOutput(t)

	// 1a: Eager step under StepProfiler (BeginStep / EndStep).
	ResetExternalStacks()
	ResetExternalLabels()
	h.zeroOutput(t)

	eagerProf, err := NewStepProfiler(StepConfig{
		RequireMatchedOps:        true,
		DisallowUnattributed:     true,
		DisableGraphNodeTracking: true,
	})
	if err != nil {
		t.Fatalf("NewStepProfiler(eager): %v", err)
	}
	defer func() { _ = eagerProf.Close() }()

	stepCtx, err := eagerProf.BeginStep(context.Background(), "1")
	if err != nil {
		t.Fatalf("eagerProf.BeginStep: %v", err)
	}
	if err := h.runStepOps(stepCtx, defaultNativeStepSpecs, ""); err != nil {
		_, _ = eagerProf.EndStep()
		t.Fatalf("eager runStepOps: %v", err)
	}
	if err := h.stream.Synchronize(); err != nil {
		_, _ = eagerProf.EndStep()
		t.Fatalf("eager Synchronize: %v", err)
	}
	eagerReport, err := eagerProf.EndStep()
	if err != nil {
		t.Fatalf("eagerProf.EndStep: %v", err)
	}
	h.verifyOutput(t)

	if err := eagerReport.CheckAccounting(0.02); err != nil {
		t.Fatalf("eagerReport.CheckAccounting(0.02): %v", err)
	}
	if len(eagerReport.Ops) != len(defaultNativeStepSpecs) {
		t.Fatalf("eager Ops count = %d, want %d", len(eagerReport.Ops), len(defaultNativeStepSpecs))
	}
	var sumOpKernelNs uint64
	for i, op := range eagerReport.Ops {
		if op.Op != defaultNativeStepSpecs[i].op {
			t.Fatalf("eager Ops[%d].Op = %q, want %q", i, op.Op, defaultNativeStepSpecs[i].op)
		}
		if op.KernelCount != defaultNativeStepSpecs[i].launches {
			t.Fatalf("eager Ops[%d] (%s) KernelCount = %d, want %d", i, op.Op, op.KernelCount, defaultNativeStepSpecs[i].launches)
		}
		sumOpKernelNs += op.KernelDurationNs
	}
	eagerDiff := math.Abs(float64(sumOpKernelNs)-float64(eagerReport.KernelSpanNs)) / float64(eagerReport.KernelSpanNs)
	if eagerDiff > 0.02 {
		t.Fatalf("eager sum(op.KernelDurationNs)=%d vs KernelSpanNs=%d (diff=%.4f > 0.02)", sumOpKernelNs, eagerReport.KernelSpanNs, eagerDiff)
	}

	var tableBuf bytes.Buffer
	if err := eagerReport.WriteTable(&tableBuf); err != nil {
		t.Fatalf("eagerReport.WriteTable: %v", err)
	}
	t.Logf("Eager StepSummary Table:\n%s", tableBuf.String())

	var pprofBuf bytes.Buffer
	if err := eagerReport.WritePprof(&pprofBuf); err != nil {
		t.Fatalf("eagerReport.WritePprof: %v", err)
	}
	if _, err := profile.Parse(&pprofBuf); err != nil {
		t.Fatalf("profile.Parse(eager): %v", err)
	}

	var pfBuf bytes.Buffer
	if err := eagerReport.WritePerfetto(&pfBuf); err != nil {
		t.Fatalf("eagerReport.WritePerfetto: %v", err)
	}
	if pfBuf.Len() == 0 {
		t.Fatal("eagerReport.WritePerfetto produced empty trace")
	}

	// Native Control 1: Empty capture inside BeginStep/EndStep returns ErrEmptyStepCapture.
	if _, err := eagerProf.BeginStep(context.Background(), "empty"); err != nil {
		t.Fatalf("BeginStep(empty): %v", err)
	}
	if _, err := eagerProf.EndStep(); !errors.Is(err, ErrEmptyStepCapture) {
		t.Fatalf("EndStep(empty) = %v, want ErrEmptyStepCapture", err)
	}
	t.Logf("Control 1 (empty BeginStep/EndStep): got expected %v", ErrEmptyStepCapture)
}

func TestNativeStepProfilerGraphNodes(t *testing.T) {
	requireNativeStepGate(t)
	ResetExternalStacks()
	ResetExternalLabels()
	ResetGraphNodes()
	t.Cleanup(func() {
		ResetExternalStacks()
		ResetExternalLabels()
		ResetGraphNodes()
	})

	h := newNativeStepHarness(t, defaultNativeStepSpecs)
	t.Logf("device=%q arch=%s driver=%d", h.devName, h.sm, h.drvVer)

	// 1. Run eager baseline step first.
	h.zeroOutput(t)
	if err := h.runStepOps(context.Background(), defaultNativeStepSpecs, "warmup"); err != nil {
		t.Fatalf("warmup: %v", err)
	}
	if err := h.stream.Synchronize(); err != nil {
		t.Fatalf("warmup sync: %v", err)
	}

	ResetExternalStacks()
	ResetExternalLabels()
	h.zeroOutput(t)
	eagerProf, err := StartStepProfiler(StepConfig{
		RequireMatchedOps:        true,
		DisallowUnattributed:     true,
		DisableGraphNodeTracking: true,
	})
	if err != nil {
		t.Fatalf("StartStepProfiler(eager): %v", err)
	}
	if err := h.runStepOps(context.Background(), defaultNativeStepSpecs, "1"); err != nil {
		_, _ = eagerProf.Stop()
		t.Fatalf("eager runStepOps: %v", err)
	}
	if err := h.stream.Synchronize(); err != nil {
		_, _ = eagerProf.Stop()
		t.Fatalf("eager Synchronize: %v", err)
	}
	eagerReport, err := eagerProf.Stop()
	if err != nil {
		t.Fatalf("eagerProf.Stop: %v", err)
	}

	// 2. Capture the same multi-op step into a CUDA Graph and replay it under StepProfiler.
	ResetExternalStacks()
	ResetExternalLabels()
	ResetGraphNodes()
	h.zeroOutput(t)

	graphProf, err := StartStepProfiler(StepConfig{
		RequireMatchedOps:           true,
		DisallowUnattributed:        true,
		RequireGraphNodeAttribution: true,
	})
	if err != nil {
		t.Fatalf("StartStepProfiler(graph): %v", err)
	}

	if err := h.stream.BeginCapture(driver.StreamCaptureModeGlobal); err != nil {
		_, _ = graphProf.Stop()
		t.Fatalf("stream.BeginCapture: %v", err)
	}
	if err := h.runStepOps(context.Background(), defaultNativeStepSpecs, "1"); err != nil {
		_, _ = h.stream.EndCapture()
		_, _ = graphProf.Stop()
		t.Fatalf("graph capture runStepOps: %v", err)
	}
	graph, err := h.stream.EndCapture()
	if err != nil {
		_, _ = graphProf.Stop()
		t.Fatalf("stream.EndCapture: %v", err)
	}
	defer func() { _ = graph.Destroy() }()

	graphExec, err := graph.Instantiate(0)
	if err != nil {
		_, _ = graphProf.Stop()
		t.Fatalf("graph.Instantiate: %v", err)
	}
	defer func() { _ = graphExec.Close() }()

	Do(context.Background(), Labels("step", "1"), func(context.Context) {
		if err := graphExec.Launch(h.stream); err != nil {
			t.Errorf("graphExec.Launch: %v", err)
		}
	})
	if err := h.stream.Synchronize(); err != nil {
		_, _ = graphProf.Stop()
		t.Fatalf("graph Synchronize: %v", err)
	}
	graphReport, err := graphProf.Stop()
	if err != nil {
		t.Fatalf("graphProf.Stop: %v", err)
	}
	h.verifyOutput(t)

	if err := graphReport.CheckAccounting(0.02); err != nil {
		t.Fatalf("graphReport.CheckAccounting(0.02): %v", err)
	}

	var graphTableBuf bytes.Buffer
	if err := graphReport.WriteTable(&graphTableBuf); err != nil {
		t.Fatalf("graphReport.WriteTable: %v", err)
	}
	t.Logf("Graphed StepSummary Table:\n%s", graphTableBuf.String())

	if len(graphReport.Ops) != len(eagerReport.Ops) {
		t.Fatalf("graphReport Ops = %d, want eager Ops %d", len(graphReport.Ops), len(eagerReport.Ops))
	}
	var sumGraphOpKernelNs uint64
	for i := range eagerReport.Ops {
		gop, eop := graphReport.Ops[i], eagerReport.Ops[i]
		if gop.Op != eop.Op {
			t.Fatalf("ordered op[%d] mismatch: graphed=%q eager=%q", i, gop.Op, eop.Op)
		}
		if gop.Launches != eop.Launches || gop.KernelCount != eop.KernelCount {
			t.Fatalf("graphed op %q launches=%d kernels=%d, want %d and %d", gop.Op, gop.Launches, gop.KernelCount, eop.Launches, eop.KernelCount)
		}
		sumGraphOpKernelNs += gop.KernelDurationNs
	}
	graphDiff := math.Abs(float64(sumGraphOpKernelNs)-float64(graphReport.KernelSpanNs)) / float64(graphReport.KernelSpanNs)
	if graphDiff > 0.02 {
		t.Fatalf("graphed sum(op.KernelDurationNs)=%d vs KernelSpanNs=%d (diff=%.4f > 0.02)", sumGraphOpKernelNs, graphReport.KernelSpanNs, graphDiff)
	}

	// Native Control 3a: Graph-envelope-only mode (launching graphExec when
	// per-node ConcurrentKernel activity is not enabled, or when CUPTI emits a
	// collapsed GRAPH_TRACE envelope record) must fail closed with ErrGraphNodesHidden.
	envProf, err := StartStepProfiler(StepConfig{
		RequireMatchedOps:           true,
		RequireGraphNodeAttribution: true,
		DisableGraphNodeTracking:    true,
		Activities: []cupti.ActivityKind{
			cupti.ActivityKindDriver,
			cupti.ActivityKindRuntime,
			cupti.ActivityKindExternalCorrelation,
		},
	})
	if err != nil {
		t.Fatalf("StartStepProfiler(graph-envelope control): %v", err)
	}
	var envExtID uint64
	envExtID = DoID(context.Background(), Labels("step", "1", "op", "graph_envelope"), func(context.Context) {
		if err := graphExec.Launch(h.stream); err != nil {
			t.Errorf("graphExec.Launch(envelope): %v", err)
		}
	})
	if err := h.stream.Synchronize(); err != nil {
		_, _ = envProf.Stop()
		t.Fatalf("envelope Synchronize: %v", err)
	}
	_, envErr := envProf.Stop()
	if !errors.Is(envErr, ErrGraphNodesHidden) {
		t.Fatalf("graph-envelope control Stop() = %v, want ErrGraphNodesHidden", envErr)
	}
	t.Logf("Control 3a (live cuGraphLaunch without per-node kernels): got expected %v", envErr)

	// Native Control 3b: Analyzing a GRAPH_TRACE envelope record for the live
	// graph launch must also fail closed with ErrGraphNodesHidden.
	var graphLaunchCorrID uint32 = 9001
	var capturedGraphID uint32 = 1
	if len(graphReport.Records) > 0 {
		capturedGraphID = graphReport.Records[0].Record.GraphID
	}
	_, traceEnvErr := AnalyzeStepRecordsWithConfig([]cuptiactivity.Record{
		{
			Kind:          cupti.ActivityKindExternalCorrelation,
			CorrelationID: graphLaunchCorrID,
			ExternalKind:  cupti.ExternalCorrelationKindCustom0,
			ExternalID:    envExtID,
		},
		{
			Kind:          cupti.ActivityKindDriver,
			CorrelationID: graphLaunchCorrID,
			Start:         100,
			End:           200,
			Name:          "cuGraphLaunch",
		},
		{
			Kind:          cupti.ActivityKindGraphTrace,
			CorrelationID: graphLaunchCorrID,
			Start:         1000,
			End:           1000 + graphReport.KernelSpanNs,
			GraphID:       capturedGraphID,
		},
	}, nil, nil, StepConfig{
		RequireMatchedOps:           true,
		RequireGraphNodeAttribution: true,
	})
	if !errors.Is(traceEnvErr, ErrGraphNodesHidden) {
		t.Fatalf("Control 3b (GRAPH_TRACE envelope) = %v, want ErrGraphNodesHidden", traceEnvErr)
	}
	t.Logf("Control 3b (GRAPH_TRACE envelope record): got expected %v", traceEnvErr)

	// Native Control 3c: Live cuGraphLaunch when graph node IDs were not
	// registered in any cudaprof.Do capture scope must fail closed with
	// ErrUnattributedGraphNode.
	ResetGraphNodes()
	unmappedProf, err := StartStepProfiler(StepConfig{
		RequireMatchedOps:           true,
		DisallowUnattributed:        true,
		RequireGraphNodeAttribution: true,
	})
	if err != nil {
		t.Fatalf("StartStepProfiler(unmapped graph node control): %v", err)
	}
	Do(context.Background(), Labels("step", "1", "op", "graph_replay_wrapper"), func(context.Context) {
		if err := graphExec.Launch(h.stream); err != nil {
			t.Errorf("graphExec.Launch(unmapped): %v", err)
		}
	})
	if err := h.stream.Synchronize(); err != nil {
		_, _ = unmappedProf.Stop()
		t.Fatalf("unmapped Synchronize: %v", err)
	}
	_, unmappedLiveErr := unmappedProf.Stop()
	if !errors.Is(unmappedLiveErr, ErrUnattributedGraphNode) {
		t.Fatalf("Control 3c (live cuGraphLaunch with unmapped graph nodes) = %v, want ErrUnattributedGraphNode", unmappedLiveErr)
	}
	t.Logf("Control 3c (live cuGraphLaunch with unmapped graph nodes): got expected %v", unmappedLiveErr)
}

func median(xs []float64) float64 {
	cp := append([]float64(nil), xs...)
	slices.Sort(cp)
	mid := len(cp) / 2
	if len(cp)%2 == 1 {
		return cp[mid]
	}
	return (cp[mid-1] + cp[mid]) / 2.0
}

func TestNativeStepProfilerOverheadABBA(t *testing.T) {
	requireNativeStepGate(t)
	h := newNativeStepHarness(t, defaultNativeStepSpecs)

	// Warmup eager step
	h.zeroOutput(t)
	if err := h.runStepOps(context.Background(), defaultNativeStepSpecs, "warmup"); err != nil {
		t.Fatalf("warmup: %v", err)
	}
	if err := h.stream.Synchronize(); err != nil {
		t.Fatalf("warmup sync: %v", err)
	}

	const rounds = 20

	// 1. Eager multi-op step ABBA (N=20 pairs) + A/A noise floor (N=20 pairs).
	eagerProf, err := StartStepProfiler(StepConfig{
		RequireMatchedOps:        true,
		DisableGraphNodeTracking: true,
	})
	if err != nil {
		t.Fatalf("StartStepProfiler(eager ABBA): %v", err)
	}
	defer func() { _ = eagerProf.Close() }()
	Correlate(0)

	runEagerUnprofiled := func() time.Duration {
		start := time.Now()
		if err := h.runStepOps(context.Background(), defaultNativeStepSpecs, "0"); err != nil {
			t.Fatalf("unprofiled eager step: %v", err)
		}
		if err := h.stream.Synchronize(); err != nil {
			t.Fatalf("unprofiled eager sync: %v", err)
		}
		return time.Since(start)
	}
	runEagerProfiled := func(step int) time.Duration {
		Correlate(eagerProf.cfg.CorrelationKind)
		start := time.Now()
		if err := h.runStepOps(context.Background(), defaultNativeStepSpecs, fmt.Sprint(step)); err != nil {
			t.Fatalf("profiled eager step: %v", err)
		}
		if err := h.stream.Synchronize(); err != nil {
			t.Fatalf("profiled eager sync: %v", err)
		}
		d := time.Since(start)
		Correlate(0)
		return d
	}

	var eagerA, eagerB, eagerA1, eagerA2 []float64
	for r := 0; r < rounds; r++ {
		a1 := runEagerUnprofiled()
		b1 := runEagerProfiled(r*2 + 1)
		b2 := runEagerProfiled(r*2 + 2)
		a2 := runEagerUnprofiled()
		eagerA = append(eagerA, float64(a1.Nanoseconds()+a2.Nanoseconds())/2.0)
		eagerB = append(eagerB, float64(b1.Nanoseconds()+b2.Nanoseconds())/2.0)

		c1 := runEagerUnprofiled()
		c2 := runEagerUnprofiled()
		eagerA1 = append(eagerA1, float64(c1.Nanoseconds()))
		eagerA2 = append(eagerA2, float64(c2.Nanoseconds()))
	}
	if _, err := eagerProf.Stop(); err != nil {
		t.Fatalf("eagerProf.Stop(ABBA): %v", err)
	}

	eMedA, eMedB := median(eagerA), median(eagerB)
	eDiffAB := eMedB - eMedA
	ePctAB := (eDiffAB / eMedA) * 100.0
	eMedA1, eMedA2 := median(eagerA1), median(eagerA2)
	eDiffAA := eMedA2 - eMedA1
	ePctAA := (eDiffAA / eMedA1) * 100.0

	t.Logf("ABBA Overhead [Eager] (N=%d pairs, device=%q %s driver=%d): Unprofiled_med=%.1f us, Profiled_med=%.1f us, ABBA_delta=%+.2f us (%+.2f%%); A/A_noise: A1_med=%.1f us, A2_med=%.1f us, A/A_delta=%+.2f us (%+.2f%%)",
		rounds, h.devName, h.sm, h.drvVer,
		eMedA/1e3, eMedB/1e3, eDiffAB/1e3, ePctAB,
		eMedA1/1e3, eMedA2/1e3, eDiffAA/1e3, ePctAA)

	// 2. CUDA Graph replay multi-op step ABBA (N=20 pairs) + A/A noise floor (N=20 pairs).
	ResetExternalStacks()
	ResetExternalLabels()
	ResetGraphNodes()

	graphProf, err := StartStepProfiler(StepConfig{
		RequireMatchedOps:           true,
		RequireGraphNodeAttribution: true,
	})
	if err != nil {
		t.Fatalf("StartStepProfiler(graph ABBA): %v", err)
	}
	defer func() { _ = graphProf.Close() }()

	if err := h.stream.BeginCapture(driver.StreamCaptureModeGlobal); err != nil {
		t.Fatalf("BeginCapture(ABBA): %v", err)
	}
	if err := h.runStepOps(context.Background(), defaultNativeStepSpecs, "1"); err != nil {
		_, _ = h.stream.EndCapture()
		t.Fatalf("capture runStepOps(ABBA): %v", err)
	}
	graph, err := h.stream.EndCapture()
	if err != nil {
		t.Fatalf("EndCapture(ABBA): %v", err)
	}
	defer func() { _ = graph.Destroy() }()
	graphExec, err := graph.Instantiate(0)
	if err != nil {
		t.Fatalf("Instantiate(ABBA): %v", err)
	}
	defer func() { _ = graphExec.Close() }()

	// Warmup graph launch
	if err := graphExec.Launch(h.stream); err != nil {
		t.Fatalf("warmup graph launch: %v", err)
	}
	if err := h.stream.Synchronize(); err != nil {
		t.Fatalf("warmup graph sync: %v", err)
	}
	Correlate(0)

	runGraphUnprofiled := func() time.Duration {
		start := time.Now()
		if err := graphExec.Launch(h.stream); err != nil {
			t.Fatalf("unprofiled graph launch: %v", err)
		}
		if err := h.stream.Synchronize(); err != nil {
			t.Fatalf("unprofiled graph sync: %v", err)
		}
		return time.Since(start)
	}
	runGraphProfiled := func(step int) time.Duration {
		Correlate(graphProf.cfg.CorrelationKind)
		start := time.Now()
		Do(context.Background(), Labels("step", fmt.Sprint(step)), func(context.Context) {
			if err := graphExec.Launch(h.stream); err != nil {
				t.Fatalf("profiled graph launch: %v", err)
			}
		})
		if err := h.stream.Synchronize(); err != nil {
			t.Fatalf("profiled graph sync: %v", err)
		}
		d := time.Since(start)
		Correlate(0)
		return d
	}

	var graphA, graphB, graphA1, graphA2 []float64
	for r := 0; r < rounds; r++ {
		a1 := runGraphUnprofiled()
		b1 := runGraphProfiled(r*2 + 1)
		b2 := runGraphProfiled(r*2 + 2)
		a2 := runGraphUnprofiled()
		graphA = append(graphA, float64(a1.Nanoseconds()+a2.Nanoseconds())/2.0)
		graphB = append(graphB, float64(b1.Nanoseconds()+b2.Nanoseconds())/2.0)

		c1 := runGraphUnprofiled()
		c2 := runGraphUnprofiled()
		graphA1 = append(graphA1, float64(c1.Nanoseconds()))
		graphA2 = append(graphA2, float64(c2.Nanoseconds()))
	}
	if _, err := graphProf.Stop(); err != nil {
		t.Fatalf("graphProf.Stop(ABBA): %v", err)
	}

	gMedA, gMedB := median(graphA), median(graphB)
	gDiffAB := gMedB - gMedA
	gPctAB := (gDiffAB / gMedA) * 100.0
	gMedA1, gMedA2 := median(graphA1), median(graphA2)
	gDiffAA := gMedA2 - gMedA1
	gPctAA := (gDiffAA / gMedA1) * 100.0

	t.Logf("ABBA Overhead [GraphReplay] (N=%d pairs, device=%q %s driver=%d): Unprofiled_med=%.1f us, Profiled_med=%.1f us, ABBA_delta=%+.2f us (%+.2f%%); A/A_noise: A1_med=%.1f us, A2_med=%.1f us, A/A_delta=%+.2f us (%+.2f%%)",
		rounds, h.devName, h.sm, h.drvVer,
		gMedA/1e3, gMedB/1e3, gDiffAB/1e3, gPctAB,
		gMedA1/1e3, gMedA2/1e3, gDiffAA/1e3, gPctAA)
}

func TestNativeStepProfilerNsysOracle(t *testing.T) {
	requireNativeStepGate(t)

	// Child mode 1: Same-process coexistence probe under `nsys profile --trace=cuda`.
	if probeJSONPath := os.Getenv("CUDAPROF_NSYS_COEXIST_JSON"); probeJSONPath != "" {
		ResetExternalStacks()
		ResetExternalLabels()
		h := newNativeStepHarness(t, defaultNativeStepSpecs)
		h.zeroOutput(t)

		prof, err := StartStepProfiler(StepConfig{
			RequireMatchedOps:        true,
			DisallowUnattributed:     true,
			DisableGraphNodeTracking: true,
		})
		if err != nil {
			t.Logf("COEXIST_PROBE: StartStepProfiler under nsys returned: %v", err)
			return
		}
		if err := h.runStepOps(context.Background(), defaultNativeStepSpecs, "1"); err != nil {
			_, _ = prof.Stop()
			t.Fatalf("coexist child runStepOps: %v", err)
		}
		if err := h.stream.Synchronize(); err != nil {
			_, _ = prof.Stop()
			t.Fatalf("coexist child Synchronize: %v", err)
		}
		stepReport, err := prof.Stop()
		_ = driver.ProfilerStop()
		if err != nil {
			t.Logf("COEXIST_PROBE: prof.Stop under nsys returned: %v", err)
			return
		}
		h.verifyOutput(t)
		if data, mErr := json.Marshal(stepReport); mErr == nil {
			_ = os.WriteFile(probeJSONPath, data, 0o600)
		}
		return
	}

	// Child mode 2: Pure target execution under `nsys profile --trace=cuda --stats=true`
	// (no in-process cuptiActivityRegisterCallbacks overwriting nsys's CUPTI buffer callbacks).
	// Calls driver.ProfilerStop() before exit so Nsight Systems flushes its CUPTI trace
	// even though Go's runtime exit bypasses C atexit handlers.
	if os.Getenv("CUDAPROF_NSYS_TARGET_ONLY") == "1" {
		ResetExternalStacks()
		ResetExternalLabels()
		h := newNativeStepHarness(t, defaultNativeStepSpecs)
		h.zeroOutput(t)
		if err := h.runStepOps(context.Background(), defaultNativeStepSpecs, "1"); err != nil {
			t.Fatalf("nsys target child runStepOps: %v", err)
		}
		if err := h.stream.Synchronize(); err != nil {
			t.Fatalf("nsys target child Synchronize: %v", err)
		}
		h.verifyOutput(t)
		if err := driver.ProfilerStop(); err != nil {
			t.Fatalf("nsys target child ProfilerStop: %v", err)
		}
		return
	}

	// Child mode 3: In-process StepProfiler execution of the identical multi-op step.
	if stepJSONPath := os.Getenv("CUDAPROF_NSYS_STEP_JSON"); stepJSONPath != "" {
		ResetExternalStacks()
		ResetExternalLabels()
		h := newNativeStepHarness(t, defaultNativeStepSpecs)
		h.zeroOutput(t)

		prof, err := StartStepProfiler(StepConfig{
			RequireMatchedOps:        true,
			DisallowUnattributed:     true,
			DisableGraphNodeTracking: true,
		})
		if err != nil {
			t.Fatalf("step child StartStepProfiler: %v", err)
		}
		if err := h.runStepOps(context.Background(), defaultNativeStepSpecs, "1"); err != nil {
			_, _ = prof.Stop()
			t.Fatalf("step child runStepOps: %v", err)
		}
		if err := h.stream.Synchronize(); err != nil {
			_, _ = prof.Stop()
			t.Fatalf("step child Synchronize: %v", err)
		}
		stepReport, err := prof.Stop()
		if err != nil {
			t.Fatalf("step child prof.Stop: %v", err)
		}
		h.verifyOutput(t)
		if err := stepReport.CheckAccounting(0.02); err != nil {
			t.Fatalf("step child CheckAccounting: %v", err)
		}
		data, err := json.Marshal(stepReport)
		if err != nil {
			t.Fatalf("marshal stepReport: %v", err)
		}
		if err := os.WriteFile(stepJSONPath, data, 0o600); err != nil {
			t.Fatalf("write stepReport JSON: %v", err)
		}
		return
	}

	nsysBin, err := exec.LookPath("nsys")
	if err != nil {
		t.Fatalf("nsys required on PATH for oracle test: %v", err)
	}

	tmpDir := t.TempDir()
	testBin, err := os.Executable()
	if err != nil {
		t.Fatalf("os.Executable: %v", err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()

	// Phase 1: Probe same-process coexistence of in-process StepProfiler and nsys injection.
	coexistJSON := filepath.Join(tmpDir, "coexist_step.json")
	coexistPrefix := filepath.Join(tmpDir, "coexist")
	coexistCmd := exec.CommandContext(
		ctx,
		nsysBin,
		"profile",
		"--trace=cuda",
		"--sample=none",
		"--cpuctxsw=none",
		"--stats=true",
		"-o", coexistPrefix,
		"--force-overwrite=true",
		testBin,
		"-test.run=^TestNativeStepProfilerNsysOracle$",
		"-test.v",
	)
	coexistCmd.Env = append(os.Environ(), "CUDAPROF_NSYS_COEXIST_JSON="+coexistJSON)
	coexistOut, coexistErr := coexistCmd.CombinedOutput()
	t.Logf("same-process coexistence probe (StepProfiler + nsys in one process, err=%v):\n%s", coexistErr, string(coexistOut))

	// Check whether same-process coexistence produced both a valid StepSummary and nsys kernel stats.
	var stepReport StepSummary
	var nsysRows []NsysKernelRow
	sameProcessOK := false
	if rawCoexist, err := os.ReadFile(coexistJSON); err == nil {
		if json.Unmarshal(rawCoexist, &stepReport) == nil && len(stepReport.Kernels) > 0 {
			if rows, err := ParseNsysKernelSummaryCSV(bytes.NewReader(coexistOut)); err == nil && len(rows) > 0 {
				nsysRows = rows
				sameProcessOK = true
			}
		}
	}

	if !sameProcessOK {
		t.Logf("same-process coexistence unavailable (cuptiActivityRegisterCallbacks is a process-global singleton in libcupti.so); running matched back-to-back StepProfiler and nsys oracle on identical step")
		stepJSONPath := filepath.Join(tmpDir, "step_report.json")
		stepCmd := exec.CommandContext(
			ctx,
			testBin,
			"-test.run=^TestNativeStepProfilerNsysOracle$",
			"-test.v",
		)
		stepCmd.Env = append(os.Environ(), "CUDAPROF_NSYS_STEP_JSON="+stepJSONPath)
		stepOut, err := stepCmd.CombinedOutput()
		if err != nil {
			t.Fatalf("in-process StepProfiler child failed: %v\n%s", err, stepOut)
		}
		rawJSON, err := os.ReadFile(stepJSONPath)
		if err != nil {
			t.Fatalf("read child step_report.json: %v", err)
		}
		if err := json.Unmarshal(rawJSON, &stepReport); err != nil {
			t.Fatalf("unmarshal child step_report.json: %v", err)
		}

		for attempt := 1; attempt <= 2; attempt++ {
			repPrefix := filepath.Join(tmpDir, fmt.Sprintf("oracle_%d", attempt))
			repFile := repPrefix + ".nsys-rep"
			profCmd := exec.CommandContext(
				ctx,
				nsysBin,
				"profile",
				"--trace=cuda",
				"--sample=none",
				"--cpuctxsw=none",
				"--stats=true",
				"-o", repPrefix,
				"--force-overwrite=true",
				testBin,
				"-test.run=^TestNativeStepProfilerNsysOracle$",
				"-test.v",
			)
			profCmd.Env = append(os.Environ(), "CUDAPROF_NSYS_TARGET_ONLY=1")
			profOut, err := profCmd.CombinedOutput()
			t.Logf("nsys profile --stats=true output (attempt %d):\n%s", attempt, string(profOut))
			if err != nil {
				t.Fatalf("nsys profile target child failed: %v\n%s", err, profOut)
			}

			statsCmd := exec.CommandContext(
				ctx,
				nsysBin,
				"stats",
				"--report", "cuda_gpu_kern_sum",
				"--format", "csv",
				"--force-export=true",
				repFile,
			)
			statsOut, err := statsCmd.CombinedOutput()
			if err != nil {
				t.Fatalf("nsys stats failed: %v\n%s", err, statsOut)
			}
			t.Logf("nsys stats cuda_gpu_kern_sum CSV (attempt %d):\n%s", attempt, string(statsOut))

			nsysRows, err = ParseNsysKernelSummaryCSV(bytes.NewReader(statsOut))
			if err == nil && len(nsysRows) > 0 {
				break
			}
			if attempt == 2 {
				t.Fatalf("ParseNsysKernelSummaryCSV: %v\nraw output:\n%s", err, statsOut)
			}
		}
	}

	comp, err := CompareStepReportToNsys(&stepReport, nsysRows, 0.02)
	if err != nil {
		t.Fatalf("CompareStepReportToNsys: %v", err)
	}
	for _, kc := range comp.Kernels {
		t.Logf("oracle kernel match: kernel=%s instances=%d/%d step_ns=%d nsys_ns=%d rel_diff=%.2f%%",
			kc.Name, kc.StepInstances, kc.NsysInstances, kc.StepTotalNs, kc.NsysTotalNs, kc.RelDiff*100)
	}
	for _, oc := range comp.Ops {
		t.Logf("oracle op match: op=%s step_ns=%d nsys_ns=%d rel_diff=%.2f%%",
			oc.Op, oc.StepTotalNs, oc.NsysTotalNs, oc.RelDiff*100)
	}
	t.Logf("nsys oracle summary: same_process=%v max_kernel_rel_diff=%.2f%% max_op_rel_diff=%.2f%% total_rel_diff=%.2f%% (step_total_ns=%d nsys_total_ns=%d)",
		sameProcessOK, comp.MaxRelDiff*100, comp.MaxOpRelDiff*100, comp.TotalRelDiff*100, comp.StepTotalNs, comp.NsysTotalNs)
}

// llama32DecodeStepWeightBytes is the cold-buffer byte footprint streamed
// across one synthetic 148-launch bandwidth step (2.47 GB cold,
// 2,471,491,584 B).
const llama32DecodeStepWeightBytes int64 = 2_471_491_584

var llama32DecodeKernelSpecs = []nativeStepOpSpec{
	{op: "embedding", kernel: "ServeEmbed", launches: 1},
	{op: "rmsnorm", kernel: "ServeRMSNorm", launches: 33},
	{op: "gemm_qkv", kernel: "gemvx_qkv_kernel", launches: 16},
	{op: "rope", kernel: "ServeRoPEStore", launches: 16},
	{op: "attention_decode", kernel: "ServeAttention", launches: 16},
	{op: "gemm_o", kernel: "gemvx_o_kernel", launches: 16},
	{op: "gemm_gate_up", kernel: "gemvx_gate_up_kernel", launches: 16},
	{op: "swiglu_act", kernel: "ServeSwiGLU", launches: 16},
	{op: "gemm_down", kernel: "gemvx_down_kernel", launches: 16},
	{op: "lm_head", kernel: "gemvx_lm_head_kernel", launches: 1},
	{op: "sampling", kernel: "ServeArgmax", launches: 1},
}

func buildBandwidthStepPTXModule(target string, specs []nativeStepOpSpec) []byte {
	var b strings.Builder
	fmt.Fprintf(&b, ".version 8.0\n.target %s\n.address_size 64\n\n", target)
	seen := make(map[string]bool)
	for _, sp := range specs {
		if seen[sp.kernel] {
			continue
		}
		seen[sp.kernel] = true
		fmt.Fprintf(&b, `.visible .entry %s(
	.param .u64 param_out,
	.param .u64 param_in,
	.param .u64 param_nvec4,
	.param .u32 param_slot
)
{
	.reg .pred %%p<3>;
	.reg .b32 %%r<12>;
	.reg .b64 %%rd<10>;
	.reg .f32 %%f<2>;

	ld.param.u64 %%rd1, [param_out];
	ld.param.u64 %%rd2, [param_in];
	ld.param.u64 %%rd3, [param_nvec4];
	ld.param.u32 %%r1, [param_slot];

	mov.u32 %%r2, %%ctaid.x;
	mov.u32 %%r3, %%ntid.x;
	mov.u32 %%r4, %%tid.x;
	mad.lo.u32 %%r5, %%r2, %%r3, %%r4;
	cvt.u64.u32 %%rd4, %%r5;

	mov.u32 %%r6, %%nctaid.x;
	mul.lo.u32 %%r7, %%r6, %%r3;
	cvt.u64.u32 %%rd5, %%r7;

	mov.u32 %%r8, 1;

$L_%s_loop:
	setp.ge.u64 %%p1, %%rd4, %%rd3;
	@%%p1 bra $L_%s_done;

	shl.b64 %%rd6, %%rd4, 4;
	add.u64 %%rd7, %%rd2, %%rd6;
	ld.global.cs.v4.u32 {%%r9, %%r10, %%r11, %%r2}, [%%rd7];
	xor.b32 %%r9, %%r9, %%r10;
	xor.b32 %%r11, %%r11, %%r2;
	xor.b32 %%r9, %%r9, %%r11;
	add.u32 %%r8, %%r8, %%r9;
	add.u64 %%rd4, %%rd4, %%rd5;
	bra $L_%s_loop;

$L_%s_done:
	setp.ne.u32 %%p2, %%r5, 0;
	@%%p2 bra $L_%s_exit;

	or.b32 %%r8, %%r8, 1;
	cvt.rn.f32.u32 %%f1, %%r8;
	cvt.u64.u32 %%rd8, %%r1;
	shl.b64 %%rd8, %%rd8, 2;
	add.u64 %%rd9, %%rd1, %%rd8;
	st.global.f32 [%%rd9], %%f1;

$L_%s_exit:
	ret;
}

`, sp.kernel, sp.kernel, sp.kernel, sp.kernel, sp.kernel, sp.kernel, sp.kernel)
	}
	b.WriteByte(0)
	return []byte(b.String())
}

type llamaDecodeOpStep struct {
	op          string
	kernel      string
	offsetBytes uint64
	sizeBytes   uint64
	isGEMM      bool
}

func buildLlama32DecodeSchedule() ([]llamaDecodeOpStep, int64) {
	const (
		numLayers   = 16
		embedBytes  = 4_096               // 2048 * 2 B
		normBytes   = 4_096               // 2048 * 2 B
		qkvBytes    = 3072 * 2048 * 2     // 12,582,912 B
		ropeBytes   = 4_096               // 2048 * 2 B
		attnBytes   = 65_536              // KV cache slice
		oBytes      = 2048 * 2048 * 2     // 8,388,608 B
		gateUpBytes = 2 * 8192 * 2048 * 2 // 67,108,864 B
		swigluBytes = 32_768              // 8192 * 4 B
		downBytes   = 8192 * 2048 * 2     // 33,554,432 B
		sampleBytes = 4_096
	)
	sched := make([]llamaDecodeOpStep, 0, 1+numLayers*9+3)
	var curOffset uint64
	addOp := func(op, kernel string, sizeBytes uint64, isGEMM bool) {
		sched = append(sched, llamaDecodeOpStep{
			op:          op,
			kernel:      kernel,
			offsetBytes: curOffset,
			sizeBytes:   sizeBytes,
			isGEMM:      isGEMM,
		})
		curOffset += sizeBytes
	}

	addOp("embedding", "ServeEmbed", embedBytes, false)
	for range numLayers {
		addOp("rmsnorm", "ServeRMSNorm", normBytes, false)
		addOp("gemm_qkv", "gemvx_qkv_kernel", qkvBytes, true)
		addOp("rope", "ServeRoPEStore", ropeBytes, false)
		addOp("attention_decode", "ServeAttention", attnBytes, false)
		addOp("gemm_o", "gemvx_o_kernel", oBytes, true)
		addOp("rmsnorm", "ServeRMSNorm", normBytes, false)
		addOp("gemm_gate_up", "gemvx_gate_up_kernel", gateUpBytes, true)
		addOp("swiglu_act", "ServeSwiGLU", swigluBytes, false)
		addOp("gemm_down", "gemvx_down_kernel", downBytes, true)
	}
	addOp("rmsnorm", "ServeRMSNorm", normBytes, false)
	lmHeadBytes := uint64(llama32DecodeStepWeightBytes) - curOffset - sampleBytes
	addOp("lm_head", "gemvx_lm_head_kernel", lmHeadBytes, true)
	addOp("sampling", "ServeArgmax", sampleBytes, false)
	return sched, int64(curOffset)
}

//go:noinline
func (h *nativeStepHarness) runLlama32DecodeStep(ctx context.Context, sched []llamaDecodeOpStep, weightBase driver.DevicePtr, hostIn, hostOut []float32) error {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	var pinner runtime.Pinner
	pinner.Pin(&hostIn[0])
	pinner.Pin(&hostOut[0])
	defer pinner.Unpin()

	var stepErr error
	Do(ctx, Labels("op", "memcpy_h2d"), func(context.Context) {
		_, _ = driver.CtxGetCurrent()
		if err := h.dptr.CopyFromHostAsync(hostIn, h.stream); err != nil && stepErr == nil {
			stepErr = err
		}
	})
	if stepErr != nil {
		return stepErr
	}

	var slot uint32
	for _, item := range sched {
		fn := h.funcs[item.kernel]
		item := item
		Do(ctx, Labels("op", item.op), func(context.Context) {
			_, _ = driver.CtxGetCurrent()
			gridX := uint32(8)
			if item.isGEMM {
				_, _ = h.ctx.DeviceV2()
				_, _ = h.dev.Attribute(driver.DevAttrMultiprocessorCount)
				_, _ = h.stream.IsCapturing()
				_, _ = fn.Attribute(driver.FuncAttributeMaxThreadsPerBlock)
				_ = h.ctx.SetCurrent()
				gridX = 192
			}
			outPtr := h.dptr
			inPtr := uint64(weightBase) + item.offsetBytes
			numVec4 := item.sizeBytes / 16
			curSlot := slot
			slot++
			params := []unsafe.Pointer{
				unsafe.Pointer(&outPtr),
				unsafe.Pointer(&inPtr),
				unsafe.Pointer(&numVec4),
				unsafe.Pointer(&curSlot),
			}
			if err := fn.LaunchKernel(driver.Dims(gridX, 1, 1), driver.Dims(256, 1, 1), 0, h.stream, params); err != nil && stepErr == nil {
				stepErr = err
			}
		})
		if stepErr != nil {
			return stepErr
		}
	}

	Do(ctx, Labels("op", "memcpy_d2h"), func(context.Context) {
		_, _ = driver.CtxGetCurrent()
		if err := h.dptr.CopyToHostAsync(hostOut, h.stream); err != nil && stepErr == nil {
			stepErr = err
		}
	})
	return stepErr
}

// TestNativeStepProfilerLlamaDecodeFirewallABBA measures the 3d Driver API
// Firewall on a synthetic 148-launch bandwidth step (2.47 GB cold,
// 2,471,491,584 B streamed across 148 kernel launches + 2 async memcpys +
// per-launch driver getter/setter calls), validated via
// cudaroofline.CheckColdBenchmark and comparing DefaultDriverAPIFirewall
// (Firewall ON) vs UnfilteredDriverAPIs (-driver-api-unfiltered / Firewall OFF)
// across N=20 interleaved ABBA pairs and N=20 A/A noise pairs.
func TestNativeStepProfilerLlamaDecodeFirewallABBA(t *testing.T) {
	requireNativeStepGate(t)
	ResetExternalStacks()
	ResetExternalLabels()
	ResetGraphNodes()
	t.Cleanup(func() {
		ResetExternalStacks()
		ResetExternalLabels()
		ResetGraphNodes()
	})

	h := newNativeStepHarness(t, llama32DecodeKernelSpecs)
	// Load streaming-read PTX module for the synthetic 148-launch bandwidth step (2.47 GB cold).
	bwPTX := buildBandwidthStepPTXModule(h.sm, llama32DecodeKernelSpecs)
	bwMod, err := driver.ModuleLoadData(append(bwPTX, 0))
	if err != nil && h.sm != "sm_80" {
		bwPTX = buildBandwidthStepPTXModule("sm_80", llama32DecodeKernelSpecs)
		bwMod, err = driver.ModuleLoadData(append(bwPTX, 0))
	}
	if err != nil {
		t.Fatalf("ModuleLoadData(bandwidth PTX): %v", err)
	}
	t.Cleanup(func() { _ = bwMod.Close() })
	for _, sp := range llama32DecodeKernelSpecs {
		fn, err := bwMod.Function(sp.kernel)
		if err != nil {
			t.Fatalf("bwMod.Function(%q): %v", sp.kernel, err)
		}
		h.funcs[sp.kernel] = fn
	}

	sched, totalBytes := buildLlama32DecodeSchedule()
	if totalBytes != llama32DecodeStepWeightBytes {
		t.Fatalf("schedule totalBytes = %d, want %d", totalBytes, llama32DecodeStepWeightBytes)
	}

	weightBuf, err := driver.MemAllocBytes(uint(totalBytes))
	if err != nil {
		t.Fatalf("driver.MemAllocBytes(%d B cold weight buffer): %v", totalBytes, err)
	}
	t.Cleanup(func() { _ = weightBuf.Free() })

	hostIn := make([]float32, 8)
	for i := range hostIn {
		hostIn[i] = 1.0
	}
	hostOut := make([]float32, 8)

	// Warmup decode step.
	h.zeroOutput(t)
	if err := h.runLlama32DecodeStep(context.Background(), sched, weightBuf, hostIn, hostOut); err != nil {
		t.Fatalf("warmup runLlama32DecodeStep: %v", err)
	}
	if err := h.stream.Synchronize(); err != nil {
		t.Fatalf("warmup Synchronize: %v", err)
	}
	h.verifyOutput(t)

	runArm := func(unfiltered bool, stepID string) (StepSummary, time.Duration) {
		ResetExternalStacks()
		ResetExternalLabels()
		prof, err := NewStepProfiler(StepConfig{
			RequireMatchedOps:        true,
			DisallowUnattributed:     true,
			DisableGraphNodeTracking: true,
			UnfilteredDriverAPIs:     unfiltered,
			MaxRecords:               16384,
		})
		if err != nil {
			t.Fatalf("NewStepProfiler(unfiltered=%v): %v", unfiltered, err)
		}
		defer func() { _ = prof.Close() }()

		stepCtx, err := prof.BeginStep(context.Background(), stepID)
		if err != nil {
			t.Fatalf("BeginStep(unfiltered=%v): %v", unfiltered, err)
		}
		wallStart := time.Now()
		if err := h.runLlama32DecodeStep(stepCtx, sched, weightBuf, hostIn, hostOut); err != nil {
			_, _ = prof.EndStep()
			t.Fatalf("runLlama32DecodeStep(unfiltered=%v): %v", unfiltered, err)
		}
		if err := h.stream.Synchronize(); err != nil {
			_, _ = prof.EndStep()
			t.Fatalf("Synchronize(unfiltered=%v): %v", unfiltered, err)
		}
		wallDur := time.Since(wallStart)
		rep, err := prof.EndStep()
		if err != nil {
			t.Fatalf("EndStep(unfiltered=%v): %v", unfiltered, err)
		}
		if err := rep.CheckAccounting(0.02); err != nil {
			t.Fatalf("CheckAccounting(unfiltered=%v): %v", unfiltered, err)
		}
		return *rep, wallDur
	}

	// Single-step verification of record counts and cold-buffer roofline check before ABBA loop.
	onRep, _ := runArm(false, "verify-on")
	offRep, _ := runArm(true, "verify-off")
	if onRep.DroppedDriverAPIs == 0 {
		t.Fatalf("Firewall ON DroppedDriverAPIs = 0, want > 0 getter/setter calls dropped")
	}
	if offRep.DroppedDriverAPIs != 0 {
		t.Fatalf("Unfiltered OFF DroppedDriverAPIs = %d, want 0", offRep.DroppedDriverAPIs)
	}
	if onRep.KeptDriverAPIs >= offRep.KeptDriverAPIs {
		t.Fatalf("Firewall ON KeptDriverAPIs (%d) >= Unfiltered OFF KeptDriverAPIs (%d)", onRep.KeptDriverAPIs, offRep.KeptDriverAPIs)
	}

	// Validate cold-buffer benchmark working set and achieved GB/s via cudaroofline.CheckColdBenchmark.
	ceiling, err := cudaroofline.LookupDeviceCeiling(h.devName, cudaroofline.DeviceResident)
	if err != nil {
		ceiling, err = cudaroofline.LookupCeiling(h.sm, cudaroofline.DeviceResident)
	}
	if err != nil {
		t.Fatalf("LookupDeviceCeiling(%q / %q): %v", h.devName, h.sm, err)
	}
	roofModel := cudaroofline.NewModelWithCeiling(ceiling)
	coldRes, err := roofModel.CheckColdBenchmark(cudaroofline.ColdCheckInput{
		Name:               "synthetic_148_launch_bandwidth_step_2_47gb_cold",
		BytesPerIter:       totalBytes,
		DistinctBuffers:    2,
		WorkingSetBytes:    totalBytes,
		MinWorkingSetBytes: cudaroofline.DefaultMinWorkingSetBytes,
		DurationPerIterNs:  float64(onRep.StepSpanNs),
	})
	if err != nil {
		t.Fatalf("CheckColdBenchmark(%d B, span=%d ns): %v (result=%+v)", totalBytes, onRep.StepSpanNs, err, coldRes)
	}
	t.Logf("3d Cold-Buffer Roofline Check (device=%q %s): bytes_per_step=%d working_set_bytes=%d step_span_ms=%.3f wall_span_ms=%.3f achieved_GBps=%.2f ceiling_GBps=%.2f mem_eff=%.1f%%",
		h.devName, h.sm, totalBytes, coldRes.WorkingSetBytes,
		float64(onRep.StepSpanNs)/1e6, float64(onRep.WallSpanNs)/1e6,
		coldRes.AchievedGBps, coldRes.CeilingGBps, coldRes.BandwidthFraction*100)

	t.Logf("3d Firewall Single-Step Records (synthetic 148-launch bandwidth step (2.47 GB cold), %d B, %d kernels + 2 memcpys):", totalBytes, len(sched))
	t.Logf("  Firewall ON  (default):                TotalDriverAPIs=%d KeptDriverAPIs=%d DroppedDriverAPIs=%d (%.1f%% dropped) TotalRecords=%d CallbackNanos=%d StepSpanNs=%d (%.3f ms, %.2f GB/s) WallSpanNs=%d (%.3f ms)",
		onRep.TotalDriverAPIs, onRep.KeptDriverAPIs, onRep.DroppedDriverAPIs,
		100*float64(onRep.DroppedDriverAPIs)/float64(onRep.TotalDriverAPIs),
		len(onRep.RawRecords), onRep.CallbackNanos, onRep.StepSpanNs, float64(onRep.StepSpanNs)/1e6,
		float64(totalBytes)/float64(onRep.StepSpanNs), onRep.WallSpanNs, float64(onRep.WallSpanNs)/1e6)
	t.Logf("  Firewall OFF (-driver-api-unfiltered): TotalDriverAPIs=%d KeptDriverAPIs=%d DroppedDriverAPIs=%d TotalRecords=%d CallbackNanos=%d StepSpanNs=%d (%.3f ms, %.2f GB/s) WallSpanNs=%d (%.3f ms)",
		offRep.TotalDriverAPIs, offRep.KeptDriverAPIs, offRep.DroppedDriverAPIs,
		len(offRep.RawRecords), offRep.CallbackNanos, offRep.StepSpanNs, float64(offRep.StepSpanNs)/1e6,
		float64(totalBytes)/float64(offRep.StepSpanNs), offRep.WallSpanNs, float64(offRep.WallSpanNs)/1e6)

	const rounds = 20
	var (
		spanA, spanB, spanA1, spanA2 []float64
		wallA, wallB, wallA1, wallA2 []float64
		cbA, cbB, cbA1, cbA2         []float64
	)
	for r := 0; r < rounds; r++ {
		// ABBA pair: A = Firewall ON (default), B = Unfiltered OFF (-driver-api-unfiltered)
		repA1, wA1 := runArm(false, fmt.Sprintf("a1-%d", r))
		repB1, wB1 := runArm(true, fmt.Sprintf("b1-%d", r))
		repB2, wB2 := runArm(true, fmt.Sprintf("b2-%d", r))
		repA2, wA2 := runArm(false, fmt.Sprintf("a2-%d", r))

		spanA = append(spanA, float64(repA1.StepSpanNs+repA2.StepSpanNs)/2.0)
		spanB = append(spanB, float64(repB1.StepSpanNs+repB2.StepSpanNs)/2.0)
		wallA = append(wallA, float64(wA1.Nanoseconds()+wA2.Nanoseconds())/2.0)
		wallB = append(wallB, float64(wB1.Nanoseconds()+wB2.Nanoseconds())/2.0)
		cbA = append(cbA, float64(repA1.CallbackNanos+repA2.CallbackNanos)/2.0)
		cbB = append(cbB, float64(repB1.CallbackNanos+repB2.CallbackNanos)/2.0)

		// A/A noise pair: both Firewall ON
		repN1, wN1 := runArm(false, fmt.Sprintf("n1-%d", r))
		repN2, wN2 := runArm(false, fmt.Sprintf("n2-%d", r))
		spanA1 = append(spanA1, float64(repN1.StepSpanNs))
		spanA2 = append(spanA2, float64(repN2.StepSpanNs))
		wallA1 = append(wallA1, float64(wN1.Nanoseconds()))
		wallA2 = append(wallA2, float64(wN2.Nanoseconds()))
		cbA1 = append(cbA1, float64(repN1.CallbackNanos))
		cbA2 = append(cbA2, float64(repN2.CallbackNanos))
	}

	medSpanA, medSpanB := median(spanA), median(spanB)
	diffSpanAB := medSpanB - medSpanA
	pctSpanAB := (diffSpanAB / medSpanA) * 100.0
	medSpanA1, medSpanA2 := median(spanA1), median(spanA2)
	diffSpanAA := medSpanA2 - medSpanA1
	pctSpanAA := (diffSpanAA / medSpanA1) * 100.0

	gbpsA := float64(totalBytes) / medSpanA
	gbpsB := float64(totalBytes) / medSpanB

	medWallA, medWallB := median(wallA), median(wallB)
	diffWallAB := medWallB - medWallA
	pctWallAB := (diffWallAB / medWallA) * 100.0
	medWallA1, medWallA2 := median(wallA1), median(wallA2)
	diffWallAA := medWallA2 - medWallA1
	pctWallAA := (diffWallAA / medWallA1) * 100.0

	medCbA, medCbB := median(cbA), median(cbB)
	diffCbAB := medCbB - medCbA
	pctCbAB := (diffCbAB / medCbA) * 100.0
	medCbA1, medCbA2 := median(cbA1), median(cbA2)
	diffCbAA := medCbA2 - medCbA1
	pctCbAA := (diffCbAA / medCbA1) * 100.0

	t.Logf("3d Firewall ABBA [DeviceSpan] (N=%d pairs, device=%q %s driver=%d, bytes=%d): FirewallON_med=%.3f ms (%.0f ns, %.2f GB/s), UnfilteredOFF_med=%.3f ms (%.0f ns, %.2f GB/s), ABBA_delta=%+.2f us (%+.2f%%); A/A_noise: A1_med=%.3f ms, A2_med=%.3f ms, A/A_delta=%+.2f us (%+.2f%%)",
		rounds, h.devName, h.sm, h.drvVer, totalBytes,
		medSpanA/1e6, medSpanA, gbpsA, medSpanB/1e6, medSpanB, gbpsB, diffSpanAB/1e3, pctSpanAB,
		medSpanA1/1e6, medSpanA2/1e6, diffSpanAA/1e3, pctSpanAA)
	t.Logf("3d Firewall ABBA [StepWall]   (N=%d pairs, device=%q %s driver=%d): FirewallON_med=%.3f ms (%.1f us), UnfilteredOFF_med=%.3f ms (%.1f us), ABBA_delta=%+.2f us (%+.2f%%); A/A_noise: A1_med=%.3f ms, A2_med=%.3f ms, A/A_delta=%+.2f us (%+.2f%%)",
		rounds, h.devName, h.sm, h.drvVer,
		medWallA/1e6, medWallA/1e3, medWallB/1e6, medWallB/1e3, diffWallAB/1e3, pctWallAB,
		medWallA1/1e6, medWallA2/1e6, diffWallAA/1e3, pctWallAA)
	t.Logf("3d Firewall ABBA [CallbackCPU](N=%d pairs, device=%q %s driver=%d): FirewallON_med=%.2f us (%.0f ns), UnfilteredOFF_med=%.2f us (%.0f ns), ABBA_delta=%+.2f us (%+.1f%%); A/A_noise: A1_med=%.2f us, A2_med=%.2f us, A/A_delta=%+.2f us (%+.1f%%)",
		rounds, h.devName, h.sm, h.drvVer,
		medCbA/1e3, medCbA, medCbB/1e3, medCbB, diffCbAB/1e3, pctCbAB,
		medCbA1/1e3, medCbA2/1e3, diffCbAA/1e3, pctCbAA)
}
