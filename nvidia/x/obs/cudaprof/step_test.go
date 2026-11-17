package cudaprof

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/internal/testdeadline"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

func TestDoCapturesExternalLabelsAndActiveID(t *testing.T) {
	withFakeCorrelation(t, func(cupti.ExternalCorrelationKind, uint64) error { return nil })
	ResetExternalLabels()
	t.Cleanup(ResetExternalLabels)

	if id, ok := ActiveExternalID(cupti.ExternalCorrelationKindCustom0); ok || id != 0 {
		t.Fatalf("ActiveExternalID outside Do = (%d, %v), want (0, false)", id, ok)
	}

	var outerID, innerID uint64
	var activeInOuter, activeInInner, activeAfterInner uint64
	outerID = DoID(context.Background(), Labels("step", "3", "layer", "0"), func(ctx context.Context) {
		activeInOuter, _ = ActiveExternalID(cupti.ExternalCorrelationKindCustom0)
		innerID = DoID(ctx, Labels("op", "qkv"), func(ctx context.Context) {
			activeInInner, _ = ActiveExternalID(cupti.ExternalCorrelationKindCustom0)
		})
		activeAfterInner, _ = ActiveExternalID(cupti.ExternalCorrelationKindCustom0)
	})

	if activeInOuter != outerID {
		t.Fatalf("activeInOuter = %d, want %d", activeInOuter, outerID)
	}
	if activeInInner != innerID {
		t.Fatalf("activeInInner = %d, want %d", activeInInner, innerID)
	}
	if activeAfterInner != outerID {
		t.Fatalf("activeAfterInner = %d, want %d", activeAfterInner, outerID)
	}
	if id, ok := ActiveExternalID(cupti.ExternalCorrelationKindCustom0); ok || id != 0 {
		t.Fatalf("ActiveExternalID after Do = (%d, %v), want (0, false)", id, ok)
	}

	innerLabels, ok := ExternalLabels(innerID)
	if !ok {
		t.Fatalf("ExternalLabels(%d) not found", innerID)
	}
	if innerLabels["step"] != "3" || innerLabels["layer"] != "0" || innerLabels["op"] != "qkv" {
		t.Fatalf("innerLabels = %v, want step=3 layer=0 op=qkv", innerLabels)
	}
}

func TestExternalLabelBudget(t *testing.T) {
	withFakeCorrelation(t, func(cupti.ExternalCorrelationKind, uint64) error { return nil })
	ResetExternalLabels()
	restoreBudget := obsprofcore.SwapExternalLabelBudgetForTest(2)
	t.Cleanup(func() {
		restoreBudget()
		ResetExternalLabels()
	})

	for i := 0; i < 5; i++ {
		DoID(context.Background(), Labels("op", "rmsnorm"), func(context.Context) {})
	}
	snap := ExternalLabelsSnapshot(cupti.ExternalCorrelationKindCustom0)
	if len(snap) != 2 {
		t.Fatalf("retained label maps = %d, want 2", len(snap))
	}
	if got := ExternalLabelLosses(); got != 3 {
		t.Fatalf("ExternalLabelLosses() = %d, want 3", got)
	}
}

func TestAnalyzeStepRecordsMultiOpStep(t *testing.T) {
	withFakeCorrelation(t, func(cupti.ExternalCorrelationKind, uint64) error { return nil })
	ResetExternalLabels()
	t.Cleanup(ResetExternalLabels)

	type opSpec struct {
		op     string
		kernel string
		durs   []uint64
	}
	specs := []opSpec{
		{op: "rmsnorm", kernel: "rms_norm_f32", durs: []uint64{12_000, 14_000}},
		{op: "qkv", kernel: "gemv_qkv_q4", durs: []uint64{85_000, 90_000, 95_000}},
		{op: "rope", kernel: "rope_neox_f32", durs: []uint64{9_000}},
		{op: "attn", kernel: "flash_decode_gqa", durs: []uint64{110_000}},
		{op: "o_proj", kernel: "gemv_o_proj_q4", durs: []uint64{45_000}},
		{op: "mlp", kernel: "swiglu_mlp_q4", durs: []uint64{180_000, 160_000}},
		{op: "lm_head", kernel: "gemv_lm_head_q6", durs: []uint64{200_000}},
	}

	var records []cuptix.ActivityRecord
	var corrID uint32 = 100
	var curStart uint64 = 1_000_000
	var wantSpan uint64

	stepCtx := Label(context.Background(), "step", "1")
	for _, sp := range specs {
		extID := DoID(stepCtx, Labels("op", sp.op), func(context.Context) {})
		for _, dur := range sp.durs {
			corrID++
			records = append(records,
				cuptix.ActivityRecord{
					Kind:          cupti.ActivityKindExternalCorrelation,
					CorrelationID: corrID,
					ExternalKind:  cupti.ExternalCorrelationKindCustom0,
					ExternalID:    extID,
				},
				cuptix.ActivityRecord{
					Kind:          cupti.ActivityKindDriver,
					CorrelationID: corrID,
					Start:         curStart - 500,
					End:           curStart - 100,
					CallbackID:    307,
					Name:          "cuLaunchKernel",
				},
				cuptix.ActivityRecord{
					Kind:          cupti.ActivityKindConcurrentKernel,
					CorrelationID: corrID,
					Start:         curStart,
					End:           curStart + dur,
					DeviceID:      0,
					ContextID:     1,
					StreamID:      7,
					Name:          sp.kernel,
				},
			)
			curStart += dur + 1_000
			wantSpan += dur
		}
	}

	report, err := AnalyzeStepRecords(records, nil)
	if err != nil {
		t.Fatalf("AnalyzeStepRecords: %v", err)
	}
	if err := report.CheckAccounting(0.02); err != nil {
		t.Fatalf("CheckAccounting: %v", err)
	}
	if report.StepSpanNs != wantSpan || report.KernelSpanNs != wantSpan {
		t.Fatalf("StepSpanNs=%d KernelSpanNs=%d, want %d", report.StepSpanNs, report.KernelSpanNs, wantSpan)
	}
	if report.AttributedDurationNs != wantSpan || report.UnattributedDurationNs != 0 {
		t.Fatalf("attributed=%d unattributed=%d, want %d and 0", report.AttributedDurationNs, report.UnattributedDurationNs, wantSpan)
	}
	if len(report.Ops) != len(specs) {
		t.Fatalf("len(Ops) = %d, want %d", len(report.Ops), len(specs))
	}

	var sumOps uint64
	var sumShare float64
	for i, op := range report.Ops {
		if op.Op != specs[i].op {
			t.Fatalf("Ops[%d].Op = %q, want ordered op %q", i, op.Op, specs[i].op)
		}
		sumOps += op.KernelDurationNs
		sumShare += op.Share
		if op.Step != "1" {
			t.Errorf("op %q step = %q, want 1", op.Op, op.Step)
		}
	}
	if sumOps != report.KernelSpanNs {
		t.Fatalf("sum(op.KernelDurationNs) = %d, want KernelSpanNs %d", sumOps, report.KernelSpanNs)
	}
	if math.Abs(sumShare-1.0) > 1e-9 {
		t.Fatalf("sum(Share) = %v, want 1.0", sumShare)
	}

	// Verify exporters: WriteTable, WritePprof, WritePerfetto.
	var tableBuf bytes.Buffer
	if err := report.WriteTable(&tableBuf); err != nil {
		t.Fatalf("WriteTable: %v", err)
	}
	tableStr := tableBuf.String()
	for _, sp := range specs {
		if !strings.Contains(tableStr, sp.op) || !strings.Contains(tableStr, sp.kernel) {
			t.Errorf("table missing op %q or kernel %q:\n%s", sp.op, sp.kernel, tableStr)
		}
	}

	var pprofBuf bytes.Buffer
	if err := report.WritePprof(&pprofBuf); err != nil {
		t.Fatalf("WritePprof: %v", err)
	}
	parsedProf, err := profile.Parse(&pprofBuf)
	if err != nil {
		t.Fatalf("profile.Parse: %v", err)
	}
	var pprofTotalNs int64
	for _, s := range parsedProf.Sample {
		pprofTotalNs += s.Value[0]
		if len(s.Label["op"]) == 0 || s.Label["op"][0] == "" {
			t.Errorf("sample missing op label: %+v", s.Label)
		}
		if len(s.Label["step"]) == 0 || s.Label["step"][0] != "1" {
			t.Errorf("sample missing step=1 label: %+v", s.Label)
		}
		if len(s.Location) < 2 {
			t.Errorf("sample locations = %d, want kernel leaf + Go caller stack", len(s.Location))
		}
	}
	if uint64(pprofTotalNs) != wantSpan {
		t.Fatalf("pprof total gpu_nanoseconds = %d, want %d", pprofTotalNs, wantSpan)
	}

	var pfBuf bytes.Buffer
	if err := report.WritePerfetto(&pfBuf); err != nil {
		t.Fatalf("WritePerfetto: %v", err)
	}
	if pfBuf.Len() == 0 || !bytes.Contains(pfBuf.Bytes(), []byte("[step=1 op=qkv]")) {
		t.Fatalf("Perfetto trace missing enriched op display name (len=%d)", pfBuf.Len())
	}
}

func TestStepProfilerBlindCollectorAndAccountingControls(t *testing.T) {
	// Control 1: Empty capture / unattached collector control.
	// Zero kernel records collected inside a step returns ErrEmptyStepCapture (never zero-duration success).
	if _, err := AnalyzeStepRecords(nil, nil); !errors.Is(err, ErrEmptyStepCapture) {
		t.Fatalf("AnalyzeStepRecords(nil) = %v, want ErrEmptyStepCapture", err)
	}
	hostOnly := []cuptix.ActivityRecord{
		{
			Kind:          cupti.ActivityKindDriver,
			CorrelationID: 1,
			Start:         100,
			End:           200,
			Name:          "cuLaunchKernel",
		},
	}
	if _, err := AnalyzeStepRecords(hostOnly, nil); !errors.Is(err, ErrEmptyStepCapture) {
		t.Fatalf("AnalyzeStepRecords(hostOnly) = %v, want ErrEmptyStepCapture", err)
	}
	var emptySummary StepSummary
	if err := emptySummary.CheckAccounting(0.02); !errors.Is(err, ErrEmptyStepCapture) {
		t.Fatalf("emptySummary.CheckAccounting = %v, want ErrEmptyStepCapture", err)
	}

	// Control 2a: Unattributed kernel executed outside any cudaprof.Do scope fails CheckAccounting and DisallowUnattributed.
	labels := map[uint64]map[string]string{
		1: {"op": "qkv", "step": "0"},
	}
	partial := []cuptix.ActivityRecord{
		{
			Kind:          cupti.ActivityKindExternalCorrelation,
			CorrelationID: 1,
			ExternalKind:  cupti.ExternalCorrelationKindCustom0,
			ExternalID:    1,
		},
		{
			Kind:          cupti.ActivityKindConcurrentKernel,
			CorrelationID: 1,
			Start:         1000,
			End:           9000,
			Name:          "attributed_kernel",
		},
		{
			Kind:          cupti.ActivityKindConcurrentKernel,
			CorrelationID: 2,
			Start:         9000,
			End:           10000,
			Name:          "unattributed_kernel",
		},
	}
	rep, err := AnalyzeStepRecordsWithConfig(partial, labels, nil, StepConfig{
		RequireMatchedOps:    true,
		DisallowUnattributed: false,
	})
	if err != nil {
		t.Fatalf("AnalyzeStepRecordsWithConfig(allow unattributed): %v", err)
	}
	if err := rep.CheckAccounting(0.02); !errors.Is(err, ErrUnattributedStep) {
		t.Fatalf("CheckAccounting on step with unattributed kernel = %v, want ErrUnattributedStep", err)
	}
	_, err = AnalyzeStepRecordsWithConfig(partial, labels, nil, StepConfig{
		RequireMatchedOps:    true,
		DisallowUnattributed: true,
	})
	if !errors.Is(err, ErrUnattributedStep) {
		t.Fatalf("AnalyzeStepRecordsWithConfig(DisallowUnattributed) = %v, want ErrUnattributedStep", err)
	}

	// Control 2b: Dropped op duration in StepSummary fails CheckAccounting(0.02).
	validRecords := partial[:2]
	validRep, err := AnalyzeStepRecords(validRecords, labels)
	if err != nil {
		t.Fatalf("AnalyzeStepRecords(valid): %v", err)
	}
	if err := validRep.CheckAccounting(0.02); err != nil {
		t.Fatalf("validRep.CheckAccounting(0.02) unexpected error: %v", err)
	}
	validRep.Ops[0].KernelDurationNs = validRep.Ops[0].KernelDurationNs / 2
	if err := validRep.CheckAccounting(0.02); !errors.Is(err, ErrUnattributedStep) {
		t.Fatalf("CheckAccounting with omitted/halved op KernelDurationNs = %v, want ErrUnattributedStep", err)
	}
}

func TestGraphNodeCloneAndSourceGraphResolution(t *testing.T) {
	ResetGraphNodes()
	t.Cleanup(ResetGraphNodes)

	// Capture-time node (graphID=1, nodeID=1001) -> externalID=501.
	if !RecordGraphNodeExternalID(1, 1001, 501) {
		t.Fatal("RecordGraphNodeExternalID failed")
	}
	// Cloned during cuGraphInstantiate: (graphID=2, nodeID=2001) cloned from (1, 1001).
	if !RecordGraphNodeClone(2, 2001, 1, 1001) {
		t.Fatal("RecordGraphNodeClone failed")
	}
	// Resolve via instantiated runtime (graphID=2, nodeID=2001) (CUDA 12.9–13.4).
	if extID, ok := ResolveGraphNodeExternalID(2, 2001, 0, 0); !ok || extID != 501 {
		t.Fatalf("ResolveGraphNodeExternalID(2, 2001, 0, 0) = (%d, %v), want (501, true)", extID, ok)
	}
	// Resolve via CUDA 13.4 SourceGraphNodeID when runtime nodeID was not seen in clone callback.
	if extID, ok := ResolveGraphNodeExternalID(9, 9999, 1, 1001); !ok || extID != 501 {
		t.Fatalf("ResolveGraphNodeExternalID(9, 9999, 1, 1001) = (%d, %v), want (501, true)", extID, ok)
	}
}

func TestAnalyzeStepRecordsEagerVsGraphed(t *testing.T) {
	withFakeCorrelation(t, func(cupti.ExternalCorrelationKind, uint64) error { return nil })
	ResetExternalLabels()
	ResetGraphNodes()
	t.Cleanup(func() {
		ResetExternalLabels()
		ResetGraphNodes()
	})

	type opSpec struct {
		op      string
		kernels []string
		durs    []uint64
	}
	specs := []opSpec{
		{op: "rmsnorm", kernels: []string{"rms_norm_f32"}, durs: []uint64{15_000}},
		{op: "qkv", kernels: []string{"gemv_q_q4", "gemv_kv_q4"}, durs: []uint64{60_000, 40_000}},
		{op: "attn", kernels: []string{"flash_decode_gqa"}, durs: []uint64{95_000}},
		{op: "o_proj", kernels: []string{"gemv_o_proj_q4"}, durs: []uint64{45_000}},
		{op: "mlp", kernels: []string{"gate_up_q4", "down_proj_q4"}, durs: []uint64{110_000, 85_000}},
	}

	// 1. Build eager step records.
	var eagerRecords []cuptix.ActivityRecord
	var corrID uint32 = 10
	var start uint64 = 100_000
	stepCtx := Label(context.Background(), "step", "1")
	for _, sp := range specs {
		extID := DoID(stepCtx, Labels("op", sp.op), func(context.Context) {})
		for i, kName := range sp.kernels {
			corrID++
			dur := sp.durs[i]
			eagerRecords = append(eagerRecords,
				cuptix.ActivityRecord{
					Kind:          cupti.ActivityKindExternalCorrelation,
					CorrelationID: corrID,
					ExternalKind:  cupti.ExternalCorrelationKindCustom0,
					ExternalID:    extID,
				},
				cuptix.ActivityRecord{
					Kind:          cupti.ActivityKindConcurrentKernel,
					CorrelationID: corrID,
					Start:         start,
					End:           start + dur,
					Name:          kName,
				},
			)
			start += dur + 500
		}
	}

	eagerReport, err := AnalyzeStepRecords(eagerRecords, nil)
	if err != nil {
		t.Fatalf("AnalyzeStepRecords(eager): %v", err)
	}

	// 2. Simulate stream capture + graph instantiate + cuGraphLaunch replay:
	// All replayed node kernels share the single CorrelationID of cuGraphLaunch (999),
	// and each carries its instantiated GraphID=2, GraphNodeID=2000+idx (cloned from 1000+idx).
	var graphRecords []cuptix.ActivityRecord
	const graphLaunchCorrID uint32 = 999
	replayExtID := DoID(context.Background(), Labels("step", "1"), func(context.Context) {})
	graphRecords = append(graphRecords,
		cuptix.ActivityRecord{
			Kind:          cupti.ActivityKindExternalCorrelation,
			CorrelationID: graphLaunchCorrID,
			ExternalKind:  cupti.ExternalCorrelationKindCustom0,
			ExternalID:    replayExtID,
		},
		cuptix.ActivityRecord{
			Kind:          cupti.ActivityKindDriver,
			CorrelationID: graphLaunchCorrID,
			Start:         90_000,
			End:           95_000,
			Name:          "cuGraphLaunch",
		},
	)

	var nodeSeq uint64
	start = 100_000
	for _, sp := range specs {
		captureExtID := DoID(context.Background(), Labels("op", sp.op), func(context.Context) {})
		for i, kName := range sp.kernels {
			nodeSeq++
			origNodeID := 1000 + nodeSeq
			execNodeID := 2000 + nodeSeq
			RecordGraphNodeExternalID(1, origNodeID, captureExtID)
			RecordGraphNodeClone(2, execNodeID, 1, origNodeID)

			dur := sp.durs[i]
			graphRecords = append(graphRecords, cuptix.ActivityRecord{
				Kind:              cupti.ActivityKindConcurrentKernel,
				CorrelationID:     graphLaunchCorrID,
				Start:             start,
				End:               start + dur,
				Name:              kName,
				GraphID:           2,
				GraphNodeID:       execNodeID,
				SourceGraphID:     1,
				SourceGraphNodeID: origNodeID,
			})
			start += dur + 500
		}
	}

	graphReport, err := AnalyzeStepRecordsWithConfig(graphRecords, nil, nil, StepConfig{
		RequireMatchedOps:           true,
		DisallowUnattributed:        true,
		RequireGraphNodeAttribution: true,
	})
	if err != nil {
		t.Fatalf("AnalyzeStepRecordsWithConfig(graph): %v", err)
	}
	if err := graphReport.CheckAccounting(0.02); err != nil {
		t.Fatalf("graphReport.CheckAccounting: %v", err)
	}

	if len(graphReport.Ops) != len(eagerReport.Ops) {
		t.Fatalf("graph Ops = %d, want eager Ops %d", len(graphReport.Ops), len(eagerReport.Ops))
	}
	for i := range eagerReport.Ops {
		got, want := graphReport.Ops[i], eagerReport.Ops[i]
		if got.Op != want.Op || got.Step != want.Step || got.Launches != want.Launches || got.KernelCount != want.KernelCount || got.KernelDurationNs != want.KernelDurationNs {
			t.Fatalf("op[%d] = %+v, want %+v", i, got, want)
		}
	}
	if len(graphReport.Kernels) != len(eagerReport.Kernels) {
		t.Fatalf("graph Kernels = %d, want eager Kernels %d", len(graphReport.Kernels), len(eagerReport.Kernels))
	}
}

func TestAnalyzeStepRecordsGraphControls(t *testing.T) {
	withFakeCorrelation(t, func(cupti.ExternalCorrelationKind, uint64) error { return nil })
	ResetExternalLabels()
	ResetGraphNodes()
	t.Cleanup(func() {
		ResetExternalLabels()
		ResetGraphNodes()
	})

	replayExtID := DoID(context.Background(), Labels("op", "graph_replay", "step", "1"), func(context.Context) {})

	// Control 3a: Graph-envelope-only mode emitting 1 GRAPH_TRACE record instead of
	// per-node CONCURRENT_KERNEL records with GraphNodeID != 0 must fail closed with ErrGraphNodesHidden.
	graphTraceEnvelope := []cuptix.ActivityRecord{
		{
			Kind:          cupti.ActivityKindExternalCorrelation,
			CorrelationID: 499,
			ExternalKind:  cupti.ExternalCorrelationKindCustom0,
			ExternalID:    replayExtID,
		},
		{
			Kind:          cupti.ActivityKindDriver,
			CorrelationID: 499,
			Start:         100,
			End:           200,
			Name:          "cuGraphLaunch",
		},
		{
			Kind:          cupti.ActivityKindGraphTrace,
			CorrelationID: 499,
			Start:         1000,
			End:           5000,
			GraphID:       2,
		},
	}
	_, err := AnalyzeStepRecordsWithConfig(graphTraceEnvelope, nil, nil, StepConfig{
		RequireMatchedOps:           true,
		RequireGraphNodeAttribution: true,
	})
	if !errors.Is(err, ErrGraphNodesHidden) {
		t.Fatalf("GRAPH_TRACE envelope err = %v, want ErrGraphNodesHidden", err)
	}

	// Control 3b: Collapsed kernel record with GraphID != 0, GraphNodeID == 0
	// must also fail closed with ErrGraphNodesHidden.
	collapsedRecords := []cuptix.ActivityRecord{
		{
			Kind:          cupti.ActivityKindExternalCorrelation,
			CorrelationID: 500,
			ExternalKind:  cupti.ExternalCorrelationKindCustom0,
			ExternalID:    replayExtID,
		},
		{
			Kind:          cupti.ActivityKindDriver,
			CorrelationID: 500,
			Start:         100,
			End:           200,
			Name:          "cuGraphLaunch",
		},
		{
			Kind:          cupti.ActivityKindConcurrentKernel,
			CorrelationID: 500,
			Start:         1000,
			End:           5000,
			Name:          "collapsed_graph_exec",
			GraphID:       2,
			GraphNodeID:   0,
		},
	}
	_, err = AnalyzeStepRecordsWithConfig(collapsedRecords, nil, nil, StepConfig{
		RequireMatchedOps:           true,
		RequireGraphNodeAttribution: true,
	})
	if !errors.Is(err, ErrGraphNodesHidden) {
		t.Fatalf("collapsed graph records err = %v, want ErrGraphNodesHidden", err)
	}

	// Control 3c: Node-level records whose GraphNodeID was never registered at capture time
	// must fail with ErrUnattributedGraphNode (and never inherit "graph_replay" from cuGraphLaunch).
	unmappedNodeRecords := []cuptix.ActivityRecord{
		{
			Kind:          cupti.ActivityKindExternalCorrelation,
			CorrelationID: 501,
			ExternalKind:  cupti.ExternalCorrelationKindCustom0,
			ExternalID:    replayExtID,
		},
		{
			Kind:          cupti.ActivityKindDriver,
			CorrelationID: 501,
			Start:         100,
			End:           200,
			Name:          "cuGraphLaunch",
		},
		{
			Kind:          cupti.ActivityKindConcurrentKernel,
			CorrelationID: 501,
			Start:         1000,
			End:           5000,
			Name:          "rms_norm_f32",
			GraphID:       2,
			GraphNodeID:   7777,
		},
	}
	_, err = AnalyzeStepRecordsWithConfig(unmappedNodeRecords, nil, nil, StepConfig{
		RequireMatchedOps:           true,
		RequireGraphNodeAttribution: true,
	})
	if !errors.Is(err, ErrUnattributedGraphNode) {
		t.Fatalf("unmapped graph node records err = %v, want ErrUnattributedGraphNode", err)
	}
}

func TestErrUnattributedGraphNode(t *testing.T) {
	withFakeCorrelation(t, func(cupti.ExternalCorrelationKind, uint64) error { return nil })
	ResetExternalLabels()
	ResetExternalStacks()
	ResetGraphNodes()
	t.Cleanup(func() {
		ResetExternalLabels()
		ResetExternalStacks()
		ResetGraphNodes()
	})

	prof, err := StartStepProfiler(StepConfig{
		SyntheticSession:            true,
		RequireMatchedOps:           true,
		DisallowUnattributed:        true,
		RequireGraphNodeAttribution: true,
	})
	if err != nil {
		t.Fatalf("StartStepProfiler: %v", err)
	}

	// Replay scope wraps cuGraphLaunch, but node 4242 in graph 7 was never
	// captured inside any cudaprof.Do scope.
	replayExtID := DoID(context.Background(), Labels("step", "1", "op", "graph_launch_wrapper"), func(context.Context) {})
	prof.AppendRecords(
		cuptix.ActivityRecord{
			Kind:          cupti.ActivityKindExternalCorrelation,
			CorrelationID: 801,
			ExternalKind:  cupti.ExternalCorrelationKindCustom0,
			ExternalID:    replayExtID,
		},
		cuptix.ActivityRecord{
			Kind:          cupti.ActivityKindDriver,
			CorrelationID: 801,
			Start:         1_000,
			End:           1_500,
			Name:          "cuGraphLaunch",
		},
		cuptix.ActivityRecord{
			Kind:          cupti.ActivityKindConcurrentKernel,
			CorrelationID: 801,
			Start:         2_000,
			End:           8_000,
			Name:          "unmapped_graph_node_kernel",
			GraphID:       7,
			GraphNodeID:   4242,
		},
	)

	_, stopErr := prof.Stop()
	if !errors.Is(stopErr, ErrUnattributedGraphNode) {
		t.Fatalf("StepProfiler.Stop() with unattributed graph node = %v, want ErrUnattributedGraphNode", stopErr)
	}
}

const goldenNsysKernelSummaryCSV = `NOTICE: Existing SQLite export found: /tmp/step.sqlite
Processing [/tmp/step.sqlite] with [/usr/local/cuda/nsight-systems/target-linux-x64/reports/cuda_gpu_kern_sum.py]...

 ** CUDA GPU Kernel Summary (cuda_gpu_kern_sum):

Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name
28.57,2000000,2,1000000.0,1000000.0,998000,1002000,2828.4,mlp_swiglu_kernel
21.43,1500000,1,1500000.0,1500000.0,1500000,1500000,0.0,attn_decode_kernel
17.14,1200000,2,600000.0,600000.0,599000,601000,1414.2,qkv_proj_kernel
14.29,1000000,1,1000000.0,1000000.0,1000000,1000000,0.0,lm_head_kernel
10.00,700000,1,700000.0,700000.0,700000,700000,0.0,o_proj_kernel
8.57,600000,1,600000.0,600000.0,600000,600000,0.0,rmsnorm_kernel
`

func TestParseNsysKernelSummaryCSVAndOracleCompare(t *testing.T) {
	rows, err := ParseNsysKernelSummaryCSV(strings.NewReader(goldenNsysKernelSummaryCSV))
	if err != nil {
		t.Fatalf("ParseNsysKernelSummaryCSV: %v", err)
	}
	if len(rows) != 6 {
		t.Fatalf("len(rows) = %d, want 6", len(rows))
	}

	// Build a StepSummary whose kernel and op durations match goldenNsysKernelSummaryCSV within 0.5% (<= 2%).
	report := &StepSummary{
		Ops: []OpSummary{
			{Op: "rmsnorm", KernelCount: 1, KernelDurationNs: 598_000, TotalDurationNs: 598_000, Kernels: []string{"rmsnorm_kernel"}},
			{Op: "qkv", KernelCount: 2, KernelDurationNs: 1_205_000, TotalDurationNs: 1_205_000, Kernels: []string{"qkv_proj_kernel"}},
			{Op: "attn", KernelCount: 1, KernelDurationNs: 1_495_000, TotalDurationNs: 1_495_000, Kernels: []string{"attn_decode_kernel"}},
			{Op: "o_proj", KernelCount: 1, KernelDurationNs: 703_000, TotalDurationNs: 703_000, Kernels: []string{"o_proj_kernel"}},
			{Op: "mlp", KernelCount: 2, KernelDurationNs: 2_008_000, TotalDurationNs: 2_008_000, Kernels: []string{"mlp_swiglu_kernel"}},
			{Op: "lm_head", KernelCount: 1, KernelDurationNs: 996_000, TotalDurationNs: 996_000, Kernels: []string{"lm_head_kernel"}},
		},
		Kernels: []KernelSummary{
			{Name: "mlp_swiglu_kernel", Kind: cupti.ActivityKindConcurrentKernel, Instances: 2, TotalDurationNs: 2_008_000, AvgNs: 1_004_000},
			{Name: "attn_decode_kernel", Kind: cupti.ActivityKindConcurrentKernel, Instances: 1, MaxNs: 1_495_000, TotalDurationNs: 1_495_000, AvgNs: 1_495_000},
			{Name: "qkv_proj_kernel", Kind: cupti.ActivityKindConcurrentKernel, Instances: 2, TotalDurationNs: 1_205_000, AvgNs: 602_500},
			{Name: "lm_head_kernel", Kind: cupti.ActivityKindConcurrentKernel, Instances: 1, TotalDurationNs: 996_000, AvgNs: 996_000},
			{Name: "o_proj_kernel", Kind: cupti.ActivityKindConcurrentKernel, Instances: 1, TotalDurationNs: 703_000, AvgNs: 703_000},
			{Name: "rmsnorm_kernel", Kind: cupti.ActivityKindConcurrentKernel, Instances: 1, TotalDurationNs: 598_000, AvgNs: 598_000},
		},
	}

	comp, err := CompareStepReportToNsys(report, rows, 0.02)
	if err != nil {
		t.Fatalf("CompareStepReportToNsys: %v", err)
	}
	if comp.MaxRelDiff > 0.02 || comp.MaxOpRelDiff > 0.02 {
		t.Fatalf("MaxRelDiff=%.4f MaxOpRelDiff=%.4f, want <= 0.02", comp.MaxRelDiff, comp.MaxOpRelDiff)
	}
	if len(comp.Ops) != 6 {
		t.Fatalf("len(comp.Ops) = %d, want 6", len(comp.Ops))
	}

	// Control 1 (mutant): perturbing one kernel's duration by >5% must fail the oracle check.
	mutatedRows := append([]NsysKernelRow(nil), rows...)
	mutatedRows[0].TotalTimeNs = uint64(float64(mutatedRows[0].TotalTimeNs) * 1.06) // +6%
	if _, err := CompareStepReportToNsys(report, mutatedRows, 0.02); !errors.Is(err, ErrNsysOracleMismatch) {
		t.Fatalf("CompareStepReportToNsys(+6%% mutant) = %v, want ErrNsysOracleMismatch", err)
	}

	// Control 2 (mutant): perturbing launch count must fail the oracle check.
	countMutant := append([]NsysKernelRow(nil), rows...)
	countMutant[1].Instances = 3
	if _, err := CompareStepReportToNsys(report, countMutant, 0.02); !errors.Is(err, ErrNsysOracleMismatch) {
		t.Fatalf("CompareStepReportToNsys(instance mutant) = %v, want ErrNsysOracleMismatch", err)
	}

	// Control 3: empty nsys report must fail with ErrEmptyNsysReport.
	if _, err := ParseNsysKernelSummaryCSV(strings.NewReader("")); !errors.Is(err, ErrEmptyNsysReport) {
		t.Fatalf("ParseNsysKernelSummaryCSV(empty) = %v, want ErrEmptyNsysReport", err)
	}
	if _, err := ParseNsysKernelSummaryCSV(strings.NewReader("Time (%),Total Time (ns),Instances,Name\n")); !errors.Is(err, ErrEmptyNsysReport) {
		t.Fatalf("ParseNsysKernelSummaryCSV(header-only) = %v, want ErrEmptyNsysReport", err)
	}
	if _, err := CompareStepReportToNsys(report, nil, 0.02); !errors.Is(err, ErrEmptyNsysReport) {
		t.Fatalf("CompareStepReportToNsys(nil rows) = %v, want ErrEmptyNsysReport", err)
	}
}

func TestStepProfilerFinalizesOnSIGTERM(t *testing.T) {
	if mode := os.Getenv("CUDAPROF_SIGTERM_CHILD_MODE"); mode != "" {
		withFakeCorrelation(t, func(cupti.ExternalCorrelationKind, uint64) error { return nil })
		ResetExternalLabels()
		ResetExternalStacks()

		outDir := os.Getenv("CUDAPROF_SIGTERM_OUTDIR")
		readyFile := os.Getenv("CUDAPROF_SIGTERM_READY")
		disable := mode == "disabled"

		prof, err := StartStepProfiler(StepConfig{
			SyntheticSession:       true,
			RequireMatchedOps:      true,
			DisallowUnattributed:   true,
			DisableSIGTERMFinalize: disable,
			FinalizePerfettoPath:   filepath.Join(outDir, "trace.pftrace.json"),
			FinalizePprofPath:      filepath.Join(outDir, "profile.pb.gz"),
			FinalizeSummaryPath:    filepath.Join(outDir, "summary.json"),
		})
		if err != nil {
			t.Fatalf("child StartStepProfiler: %v", err)
		}

		ext1 := DoID(context.Background(), Labels("step", "1", "op", "rmsnorm"), func(context.Context) {})
		ext2 := DoID(context.Background(), Labels("step", "1", "op", "qkv"), func(context.Context) {})
		prof.AppendRecords(
			cuptix.ActivityRecord{
				Kind:          cupti.ActivityKindExternalCorrelation,
				CorrelationID: 101,
				ExternalKind:  cupti.ExternalCorrelationKindCustom0,
				ExternalID:    ext1,
			},
			cuptix.ActivityRecord{
				Kind:          cupti.ActivityKindConcurrentKernel,
				CorrelationID: 101,
				Start:         1000,
				End:           3500,
				Name:          "rmsnorm_kernel",
			},
			cuptix.ActivityRecord{
				Kind:          cupti.ActivityKindExternalCorrelation,
				CorrelationID: 102,
				ExternalKind:  cupti.ExternalCorrelationKindCustom0,
				ExternalID:    ext2,
			},
			cuptix.ActivityRecord{
				Kind:          cupti.ActivityKindConcurrentKernel,
				CorrelationID: 102,
				Start:         4000,
				End:           9000,
				Name:          "qkv_proj_kernel",
			},
		)

		if err := os.WriteFile(readyFile, []byte("ready"), 0o600); err != nil {
			t.Fatalf("write ready file: %v", err)
		}
		time.Sleep(30 * time.Second)
		return
	}

	runChild := func(t *testing.T, mode string) (outDir string, waitErr error) {
		t.Helper()
		outDir = t.TempDir()
		readyFile := filepath.Join(outDir, "ready")
		ctx := testdeadline.Context(t)
		cmd := exec.CommandContext(ctx, os.Args[0], "-test.run=^TestStepProfilerFinalizesOnSIGTERM$")
		cmd.Env = append(os.Environ(),
			"CUDAPROF_SIGTERM_CHILD_MODE="+mode,
			"CUDAPROF_SIGTERM_OUTDIR="+outDir,
			"CUDAPROF_SIGTERM_READY="+readyFile,
		)
		if err := cmd.Start(); err != nil {
			t.Fatalf("cmd.Start(%s): %v", mode, err)
		}
		for ctx.Err() == nil {
			if _, err := os.Stat(readyFile); err == nil {
				break
			}
			time.Sleep(10 * time.Millisecond)
		}
		if _, err := os.Stat(readyFile); err != nil {
			_ = cmd.Process.Kill()
			t.Fatalf("child(%s) never became ready: %v", mode, testdeadline.Err(ctx, err))
		}
		if err := cmd.Process.Signal(syscall.SIGTERM); err != nil {
			_ = cmd.Process.Kill()
			t.Fatalf("Signal(SIGTERM): %v", err)
		}
		return outDir, testdeadline.Err(ctx, cmd.Wait())
	}

	// Positive case: receiving SIGTERM flushes and writes Perfetto, pprof, and StepSummary before exiting.
	outDir, waitErr := runChild(t, "enabled")
	if waitErr == nil {
		t.Fatalf("expected child process to exit non-zero on SIGTERM")
	}

	summaryBytes, err := os.ReadFile(filepath.Join(outDir, "summary.json"))
	if err != nil {
		t.Fatalf("read finalized summary.json: %v (waitErr=%v)", err, waitErr)
	}
	var summary StepSummary
	if err := json.Unmarshal(summaryBytes, &summary); err != nil {
		t.Fatalf("unmarshal finalized summary.json: %v", err)
	}
	if !summary.FinalizedBySIGTERM {
		t.Fatalf("summary.FinalizedBySIGTERM = false, want true")
	}
	if err := summary.CheckAccounting(0.02); err != nil {
		t.Fatalf("finalized summary.CheckAccounting: %v", err)
	}
	if len(summary.Ops) != 2 || summary.Ops[0].Op != "rmsnorm" || summary.Ops[1].Op != "qkv" {
		t.Fatalf("finalized summary.Ops = %+v, want [rmsnorm, qkv]", summary.Ops)
	}

	pfBytes, err := os.ReadFile(filepath.Join(outDir, "trace.pftrace.json"))
	if err != nil || len(pfBytes) == 0 {
		t.Fatalf("read finalized trace.pftrace.json: len=%d err=%v", len(pfBytes), err)
	}
	if !bytes.Contains(pfBytes, []byte("rmsnorm_kernel")) || !bytes.Contains(pfBytes, []byte("qkv_proj_kernel")) {
		t.Fatalf("finalized Perfetto trace missing expected kernel names")
	}

	pprofBytes, err := os.ReadFile(filepath.Join(outDir, "profile.pb.gz"))
	if err != nil || len(pprofBytes) == 0 {
		t.Fatalf("read finalized profile.pb.gz: len=%d err=%v", len(pprofBytes), err)
	}
	prof, err := profile.Parse(bytes.NewReader(pprofBytes))
	if err != nil || len(prof.Sample) != 2 {
		t.Fatalf("parse finalized profile.pb.gz: samples=%d err=%v", len(prof.Sample), err)
	}

	// Negative control: when DisableSIGTERMFinalize is true, SIGTERM terminates without writing artifacts.
	disabledDir, _ := runChild(t, "disabled")
	if _, err := os.Stat(filepath.Join(disabledDir, "summary.json")); !os.IsNotExist(err) {
		t.Fatalf("DisableSIGTERMFinalize control: summary.json exists (%v), want not exist", err)
	}
}

func TestExternalCorrelationCoverageAndUnmatchedKernels(t *testing.T) {
	withFakeCorrelation(t, func(cupti.ExternalCorrelationKind, uint64) error { return nil })
	ResetExternalLabels()
	t.Cleanup(ResetExternalLabels)

	stepExt := DoID(context.Background(), Labels("step", "step_1", "op", "attention_decode"), func(context.Context) {})
	records := []cuptix.ActivityRecord{
		{
			Kind:          cupti.ActivityKindExternalCorrelation,
			CorrelationID: 201,
			ExternalKind:  cupti.ExternalCorrelationKindCustom0,
			ExternalID:    stepExt,
		},
		{
			Kind:          cupti.ActivityKindConcurrentKernel,
			CorrelationID: 201,
			Start:         10_000,
			End:           15_000,
			Name:          "ServeAttention8",
		},
		{
			Kind:          cupti.ActivityKindConcurrentKernel,
			CorrelationID: 202, // No ExternalCorrelation record -> unmatched!
			Start:         16_000,
			End:           19_000,
			Name:          " stray_helper_kernel",
		},
	}

	report, err := AnalyzeStepRecordsWithConfig(records, nil, nil, StepConfig{
		RequireMatchedOps:    true,
		DisallowUnattributed: false,
	})
	if err != nil {
		t.Fatalf("AnalyzeStepRecordsWithConfig: %v", err)
	}
	if report.ExternalCorrelationCoverage != 0.5 {
		t.Fatalf("ExternalCorrelationCoverage = %v, want 0.5", report.ExternalCorrelationCoverage)
	}
	if len(report.UnmatchedKernels) != 1 || report.UnmatchedKernels[0] != " stray_helper_kernel" {
		t.Fatalf("UnmatchedKernels = %v, want [\" stray_helper_kernel\"]", report.UnmatchedKernels)
	}
	var table bytes.Buffer
	if err := report.WriteTable(&table); err != nil {
		t.Fatalf("WriteTable: %v", err)
	}
	if !bytes.Contains(table.Bytes(), []byte("external_correlation_coverage=50.00%")) {
		t.Fatalf("WriteTable output missing external_correlation_coverage=50.00%%:\n%s", table.String())
	}
}

func withFakeCorrelation(t *testing.T, push func(cupti.ExternalCorrelationKind, uint64) error) {
	t.Helper()
	var lastID uint64
	restore := obsprofcore.SwapCorrelationHooksForTest(
		func(kind cupti.ExternalCorrelationKind, id uint64) error {
			err := push(kind, id)
			if err == nil {
				lastID = id
			}
			return err
		},
		func(cupti.ExternalCorrelationKind) (uint64, error) { return lastID, nil },
	)
	Correlate(cupti.ExternalCorrelationKindCustom0)
	ResetExternalStacks()
	t.Cleanup(func() {
		restore()
		ResetExternalStacks()
		Correlate(cupti.ExternalCorrelationKindInvalid)
	})
}
