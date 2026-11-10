//go:build darwin && !tpu

package main

import (
	"bytes"
	"crypto/sha256"
	_ "embed"
	"encoding/hex"
	"errors"
	"fmt"
	"reflect"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudagraph"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudaoccupancy"
	"github.com/tmc/lib/nvidia/x/cudaotlp"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

//go:embed serve.cu
var serveKernelsCUDA string

const (
	serveAttentionThreads = 128
	serveSplitBlocks      = 512
	serveMaxSplits        = 16
	baselineServeCUSHA256 = "d1e171c7d2702c9908e113d95a22b013099e6976e66a14987ee29b2f538aa1c8"
)

type serveLayer struct{}

type serveStep struct {
	iketNoSubStages                              bool
	telemetry                                    *gpuMonitor
	runtimeSnapshot                              *servesettings.Snapshot
	graphFallback                                bool
	tracePhase                                   string
	traceStepID                                  uint64
	traceDecodeRows, tracePromptRows             int
	traceTTFTStart, traceITLStart                time.Time
	traceFailed                                  bool
	traceBudget                                  serveTraceBudget
	traceSelectionGeneration, traceSelectionStep uint64
	traceSelectionValid, traceSelectionKeep      bool
	traceSampleRate                              int
	traceReason                                  string
	kernelResources                              map[string]serveKernelResource
	rooflineCeiling                              *cudaotlp.RooflineCeiling
	rooflineErrors                               uint64
	dev                                          *cuda.Device
	stream                                       *cuda.Stream
	mod                                          *cuda.Module
	arena                                        *cudamem.Arena
	cfg                                          ModelConfig
	layers                                       []serveLayer
	fp8                                          bool
	scaleLogits                                  bool
	eager                                        bool
	graphs                                       map[serveShape]*cudagraph.Exec
	iket                                         *serveIKET
	reqTrace                                     *serveRequestTrace
	lastWave                                     continuousbatch.Wave
	lastHasWave                                  bool
	lastStepLabel                                string
	lastExternalID                               uint64
	lastHostStartNs                              uint64
	lastHostLaunchEndNs                          uint64
	lastHostEndNs                                uint64
}

func (s *serveStep) attentionSplits(m int) int {
	if s.fp8 {
		return 1
	}
	return min(serveMaxSplits, max(1, serveSplitBlocks/(s.cfg.NumKeyValueHeads*m)))
}

func loadCUDAProgram(dev *cuda.Device, compiled *nvrtcx.CompiledModule) (*cuda.Module, error) {
	return nil, errors.New("CUDA unavailable on darwin")
}

func uninstrumentedServeCU(src string) (string, error) {
	const startMarker = "#if !defined(LLAMA_SERVE_IKET) && !defined(CUDAPROFILE_DISABLE)\n"
	const endMarker = "#line 19\n"
	i := strings.Index(src, startMarker)
	j := strings.Index(src, endMarker)
	if i < 0 || j < 0 || j < i {
		return "", errors.New("missing CUDAPROFILE_DISABLE header block in serve.cu")
	}
	out := src[:i] + src[j+len(endMarker):]
	replacements := [][2]string{
		{" SERVE_IKET_BEGIN(SERVE_IKET_EMBED_LOOKUP)", ""},
		{" SERVE_IKET_BEGIN(SERVE_IKET_RMSNORM)", ""},
		{" SERVE_IKET_BEGIN(SERVE_IKET_ROPE_KV_STORE)", ""},
		{" SERVE_IKET_BEGIN(SERVE_IKET_DECODE_ATTENTION)", ""},
		{" SERVE_IKET_BEGIN(SERVE_IKET_SWIGLU)", ""},
		{" SERVE_IKET_BEGIN(SERVE_IKET_ARGMAX_REDUCE)", ""},
		{" SERVE_IKET_BEGIN(SERVE_IKET_PREFILL_ATTENTION)", ""},
		{" SERVE_IKET_BEGIN(SERVE_IKET_DECODE_ATTN_COMBINE)", ""},
		{" SERVE_IKET_BEGIN(SERVE_IKET_QUANT_BF16_TO_FP8)", ""},
		{" SERVE_IKET_BEGIN(SERVE_IKET_SCALE_LOGITS_FP8)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_RMSNORM_LOAD_SUM_SQ)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_RMSNORM_BLOCK_REDUCE)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_RMSNORM_SCALE_PACK_STORE)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_ROPE_QK_ROTATE_STORE)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_ROPE_V_CACHE_STORE)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_DECODE_ATTN_Q_SETUP)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_DECODE_ATTN_KV_LOOP_SOFTMAX)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_DECODE_ATTN_MERGE_WRITE)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_PREFILL_ATTN_Q_FRAG_SETUP)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_PREFILL_ATTN_KV_CP_ASYNC_MMA)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_PREFILL_ATTN_EPILOGUE_STORE)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_QUANT_FP8_AMAX_REDUCE)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_QUANT_FP8_PACK_STORE)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_SWIGLU_SILU_COMPUTE)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_SWIGLU_PACK_STORE)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_ARGMAX_VOCAB_SCAN)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_ARGMAX_WARP_BLOCK_REDUCE)", ""},
		{" SERVE_IKET_SUB_PAYLOAD(SERVE_IKET_RMSNORM_BLOCK_REDUCE, scale)", ""},
		{" SERVE_IKET_SUB_PAYLOAD(SERVE_IKET_RMSNORM_SCALE_PACK_STORE, inv)", ""},
		{" SERVE_IKET_SUB_PAYLOAD(SERVE_IKET_DECODE_ATTN_Q_SETUP, len)", ""},
		{" SERVE_IKET_SUB_PAYLOAD(SERVE_IKET_DECODE_ATTN_KV_LOOP_SOFTMAX, m[0])", ""},
		{" SERVE_IKET_SUB_PAYLOAD(SERVE_IKET_QUANT_FP8_AMAX_REDUCE, max_v)", ""},
		{" SERVE_IKET_SUB_PAYLOAD(SERVE_IKET_SWIGLU_PACK_STORE, inv)", ""},
		{" SERVE_IKET_SUB_PAYLOAD(SERVE_IKET_ARGMAX_WARP_BLOCK_REDUCE, index)", ""},
		{" SERVE_IKET_SUB_END()", ""},
		{" SERVE_IKET_END()", ""},
	}
	for _, r := range replacements {
		out = strings.ReplaceAll(out, r[0], r[1])
	}
	return stripServePDL(out), nil
}

func TestServeCUDisabledByteIdentical(t *testing.T) {
	baselineSrc, err := uninstrumentedServeCU(serveKernelsCUDA)
	if err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256([]byte(baselineSrc))
	if got := hex.EncodeToString(sum[:]); got != baselineServeCUSHA256 {
		t.Fatalf("reconstructed baseline serve.cu sha256 = %s, want %s", got, baselineServeCUSHA256)
	}
}

func TestServeIKETGEMMTimestampAttributionControls(t *testing.T) {
	step := &serveStep{
		cfg: ModelConfig{
			HiddenSize:        512,
			IntermediateSize:  1024,
			NumHiddenLayers:   1,
			NumAttentionHeads: 8,
			NumKeyValueHeads:  2,
			VocabSize:         256,
			MaxSeqLen:         256,
		},
		layers: make([]serveLayer, 1),
	}
	sh := serveShape{rows: 1, outputs: 1, singles: 1}

	// 1. Negative control: feature off -> coverage reports 0 and "off", never missing or "complete".
	offCov := step.iketGraphAttributionCoverage(nil, nil)
	if offCov.Enabled || offCov.GraphLaunchesSeen != 0 || offCov.GraphLaunchesTimed != 0 || offCov.GEMMNodesSeen != 0 || offCov.GEMMNodesTimed != 0 || offCov.Completeness != "off" {
		t.Fatalf("off coverage = %+v, want enabled=false counts=0 completeness=off", offCov)
	}
	offSession := step.buildSessionSpan("4bf92f3577b34da6a3ce929d0e0e4736", "00f067aa0ba90200", 1000, 2000, nil)
	if got := offSession.Attrs["iket.graph_launches_seen"]; got != int64(0) {
		t.Fatalf("off session iket.graph_launches_seen = %v, want 0", got)
	}
	if got := offSession.Attrs["iket.graph_launches_timed"]; got != int64(0) {
		t.Fatalf("off session iket.graph_launches_timed = %v, want 0", got)
	}
	if got := offSession.Attrs["iket.graph_attribution_completeness"]; got != "off" {
		t.Fatalf("off session iket.graph_attribution_completeness = %v, want off", got)
	}

	// 2. Negative control: feature enabled, nothing recorded -> completeness is "unrecorded", never "complete".
	step.iket = &serveIKET{
		gemmTimestamps:    true,
		graphLaunchesSeen: 3,
		gemmNodesSeen:     15,
	}
	unrecCov := step.iketGraphAttributionCoverage(nil, nil)
	if unrecCov.Completeness != "unrecorded" || unrecCov.GraphLaunchesTimed != 0 || unrecCov.GEMMNodesTimed != 0 {
		t.Fatalf("unrecorded coverage = %+v, want completeness=unrecorded timed=0", unrecCov)
	}

	stageNames := []string{
		"embed_lookup",
		"rmsnorm",
		"rope_kv_store",
		"decode_attention",
		"decode_attn_combine",
		"swiglu",
		"argmax_reduce",
	}
	customSchedule := []struct {
		stageIdx int
		start    uint64
		end      uint64
	}{
		{0, 1000, 1200},
		{1, 1300, 1500},
		{2, 2600, 2800},
		{3, 2900, 3400},
		{4, 3500, 3700},
		{1, 4800, 5000},
		{5, 6500, 6800},
		{1, 8000, 8200},
		{6, 9500, 9800},
	}
	var ranges []iket.Range
	for _, sc := range customSchedule {
		ranges = append(ranges, iket.Range{
			RangeNameIdx: sc.stageIdx,
			RangeScope:   iket.ScopeIntraWarp,
			RangeType:    iket.RangePushPop,
			StartTs:      sc.start,
			EndTs:        sc.end,
			WarpLocIdxs:  []int{0},
		})
	}
	tr := &iket.Trace{
		StringTable:   stageNames,
		LocationTable: []iket.Location{{SMID: 0, CTAID: [3]int{0, 0, 0}, WarpID: 0}},
		Launches: []iket.Launch{
			{
				KernelName: "llama_serve_decode_step",
				GridDimX:   4,
				GridDimY:   2,
				GridDimZ:   1,
				BlockDimX:  1024,
				BlockDimY:  1,
				BlockDimZ:  1,
				Ranges:     ranges,
			},
		},
	}

	// 3. Negative control: inverted direct GEMM timestamp pair must fail with ErrInvertedStageSpan.
	opsInverted := step.expectedStepOps(sh)
	err := segmentTraceIntoExpectedOpsWithGEMMTicks(tr, opsInverted, [][2]uint64{
		{1600, 1550},
	})
	if !errors.Is(err, cudaotlp.ErrInvertedStageSpan) {
		t.Fatalf("segmentTraceIntoExpectedOpsWithGEMMTicks(inverted) err = %v, want ErrInvertedStageSpan", err)
	}

	// 4. Positive control: direct 1-thread %globaltimer GEMM ticks give exact per-GEMM durations
	// and report completeness="complete".
	directGEMMTicks := [][2]uint64{
		{1600, 2500},
		{3800, 4700},
		{5100, 6400},
		{6900, 7900},
		{8300, 9400},
	}
	wantGEMMDurNs := []int64{900, 900, 1300, 1000, 1100}
	step.iket = &serveIKET{
		gemmTimestamps:     true,
		lastGEMMTicks:      directGEMMTicks,
		graphLaunchesSeen:  2,
		graphLaunchesTimed: 2,
		gemmNodesSeen:      10,
		gemmNodesTimed:     10,
	}
	cal := &iket.ClockCalibration{
		HostBaseNs:   1_000_000_000,
		DeviceBaseNs: 1000,
		Scale:        1.0,
	}
	spans, _, err := step.stepHierarchyToOTLP(sh, tr, &ServeStepOTLPOptions{
		TraceID:         "4bf92f3577b34da6a3ce929d0e0e4736",
		SessionSpanID:   "00f067aa0ba90200",
		EmitSessionSpan: true,
		StepIndex:       0,
		Phase:           "decode",
		BatchRows:       1,
		Calibration:     cal,
	})
	if err != nil {
		t.Fatalf("stepHierarchyToOTLP: %v", err)
	}

	var gotGEMMDurNs []int64
	var stepSpan *cudaotlp.Span
	customKernels := 0
	for i := range spans {
		sp := &spans[i]
		if sp.Attrs["span_kind"] == cudaotlp.SpanKindStep {
			stepSpan = sp
		}
		if sp.Attrs["kernel.category"] == "custom_cuda" {
			customKernels++
			// One traced warp in one CTA on SM 0: one wave.
			if sp.Attrs["iket.wave_count"] != 1 || sp.Attrs["iket.active_sms"] != 1 || sp.Attrs["iket.total_ctas"] != 1 {
				t.Errorf("kernel span %s wave attrs = %v, %v, %v; want 1 wave, 1 SM, 1 CTA",
					sp.Name, sp.Attrs["iket.wave_count"], sp.Attrs["iket.active_sms"], sp.Attrs["iket.total_ctas"])
			}
		}
		if sp.Attrs["kernel.category"] == "cublaslt_gemm" {
			if src := sp.Attrs["gemm.timing_source"]; src != "globaltimer_node" {
				t.Fatalf("gemm span %s timing_source = %v, want globaltimer_node", sp.Name, src)
			}
			dur, _ := sp.Attrs["gemm.duration_ns"].(int64)
			gotGEMMDurNs = append(gotGEMMDurNs, dur)
		}
	}
	if customKernels == 0 {
		t.Fatal("no custom_cuda kernel spans")
	}
	if len(gotGEMMDurNs) != len(wantGEMMDurNs) {
		t.Fatalf("gemm span count = %d, want %d", len(gotGEMMDurNs), len(wantGEMMDurNs))
	}
	for i := range wantGEMMDurNs {
		if gotGEMMDurNs[i] != wantGEMMDurNs[i] {
			t.Fatalf("gemm[%d] duration_ns = %d, want %d", i, gotGEMMDurNs[i], wantGEMMDurNs[i])
		}
	}
	if stepSpan == nil {
		t.Fatal("missing step span")
	}
	if got := stepSpan.Attrs["iket.graph_attribution_completeness"]; got != "complete" {
		t.Fatalf("step iket.graph_attribution_completeness = %v, want complete", got)
	}
	if got := stepSpan.Attrs["iket.gemm_timing_source"]; got != "globaltimer_node" {
		t.Fatalf("step iket.gemm_timing_source = %v, want globaltimer_node", got)
	}
	if got := stepSpan.Attrs["iket.graph_launches_seen"]; got != int64(2) {
		t.Fatalf("step iket.graph_launches_seen = %v, want 2", got)
	}
	if got := stepSpan.Attrs["iket.graph_launches_timed"]; got != int64(2) {
		t.Fatalf("step iket.graph_launches_timed = %v, want 2", got)
	}

	t.Run("runtime sample weights", func(t *testing.T) {
		snapshot := *defaultServeSettingsSnapshot()
		snapshot.Generation = 9
		snapshot.Tracing.BaselineSampleOneInN = 4
		step.runtimeSnapshot = &snapshot
		step.traceDecodeRows = 1
		weighted, selected := 0, 0
		opts := &ServeStepOTLPOptions{TraceID: "4bf92f3577b34da6a3ce929d0e0e4736", SessionSpanID: "00f067aa0ba90200", EmitSessionSpan: true, Phase: "decode", BatchRows: 1, Calibration: cal}
		for i := 0; i < 8; i++ {
			step.traceStepID = uint64(i)
			opts.StepIndex = i
			var buf bytes.Buffer
			written, err := step.writeStepOTLPJSONL(&buf, sh, tr, opts)
			if err != nil {
				t.Fatal(err)
			}
			if len(written) == 0 {
				continue
			}
			decoded, err := cudaotlp.ReadSpansJSONL(&buf)
			if err != nil {
				t.Fatal(err)
			}
			selected += len(decoded)
			for _, span := range decoded {
				rate, err := strconv.Atoi(fmt.Sprint(span.Attrs["SampleRate"]))
				if err != nil || rate != 4 {
					t.Fatalf("sampled export rate=%v, %v", span.Attrs["SampleRate"], err)
				}
				if fmt.Sprint(span.Attrs["settings.generation"]) != "9" || fmt.Sprint(span.Attrs["step_id"]) != fmt.Sprint(i) {
					t.Fatalf("export mixed generations or step IDs: %+v", span.Attrs)
				}
				weighted += rate
			}
		}
		if selected != 2*len(spans) || weighted != 8*len(spans) {
			t.Fatalf("selected=%d weighted=%d; want%d and%d", selected, weighted, 2*len(spans), 8*len(spans))
		}
	})
}

func TestServingRooflineEnrichment(t *testing.T) {
	s := &serveStep{cfg: ModelConfig{HiddenSize: 8, NumAttentionHeads: 2, NumKeyValueHeads: 1, IntermediateSize: 16, VocabSize: 32}, rooflineCeiling: &cudaotlp.RooflineCeiling{Architecture: "sm_89", Residency: "device", PeakMemoryGBps: 300, PeakTFLOPS: 30, MemoryProvenance: "unverified", ComputeProvenance: "unverified"}, kernelResources: map[string]serveKernelResource{"ServeEmbed": {resource: cudaoccupancy.KernelResource{Registers: 32}, maxThreads: 256}}}
	spans := []cudaotlp.Span{
		{SpanID: "step", Start: 1, End: 10001, Attrs: map[string]any{"span_kind": cudaotlp.SpanKindStep}},
		{SpanID: "layer", ParentID: "step", Start: 1, End: 10001, Attrs: map[string]any{"span_kind": cudaotlp.SpanKindLayer}},
		{SpanID: "custom", ParentID: "layer", Start: 1, End: 5001, Attrs: map[string]any{"span_kind": cudaotlp.SpanKindKernel, "kernel.name": "ServeEmbed", "block_dim_x": 256, "block_dim_y": 1, "block_dim_z": 1}},
		{SpanID: "gemm", ParentID: "layer", Start: 5001, End: 10001, Attrs: map[string]any{"span_kind": cudaotlp.SpanKindKernel, "kernel.name": "cublaslt.qkv_gemm", "kernel.category": "cublaslt_gemm", "gemm.bytes": int64(128), "gemm.flops": int64(256)}},
	}
	if err := s.enrichServingSpans(spans, serveShape{rows: 2, singles: 2, sequenceTokens: 12}); err != nil {
		t.Fatal(err)
	}
	if spans[2].Attrs["roofline.bytes"] != uint64(32) || spans[3].Attrs["roofline.bytes"] != uint64(128) {
		t.Fatalf("missing custom or GEMM enrichment: %v", spans)
	}
	if spans[2].Attrs["occupancy.registers_per_thread"] != 32 {
		t.Fatal("custom resources missing")
	}
	if spans[3].Attrs["roofline.bound"] != "unclassified" || spans[3].Attrs["occupancy.available"] != false {
		t.Fatal("invented GEMM resource/compute evidence")
	}
	for _, i := range []int{0, 1} {
		if spans[i].Attrs["step.dram_bytes"] != uint64(160) {
			t.Fatalf("wrong rollup: %v", spans[i])
		}
	}
	attention := []cudaotlp.Span{{SpanID: "attention", Start: 1, End: 10001, Attrs: map[string]any{"span_kind": cudaotlp.SpanKindKernel, "kernel.name": "ServeAttention4"}}}
	if err := s.enrichServingSpans(attention, serveShape{rows: 2, singles: 2, sequenceTokens: 12}); err != nil {
		t.Fatal(err)
	}
	first := attention[0].Attrs["roofline.bytes"].(uint64)
	if err := s.enrichServingSpans(attention, serveShape{rows: 2, singles: 2, sequenceTokens: 24}); err != nil {
		t.Fatal(err)
	}
	if attention[0].Attrs["roofline.bytes"].(uint64)-first != 192 {
		t.Fatal("sequence cost did not follow the supplied shape")
	}
	// Bad enrichment data increments the counter and leaves the trace available.
	spans[3].SpanID = "custom"
	s.enrichServingSpansBestEffort(spans, serveShape{rows: 2, singles: 2, sequenceTokens: 12})
	if s.rooflineErrors != 1 || spans[0].Attrs["roofline.enrichment_errors"] != uint64(1) {
		t.Fatal("enrichment failure was not counted")
	}
}

// TestServeIKETEnginePath checks that every span the hand-written serve
// path builds, session, host, step, layer, kernel and stage, says so with
// engine.path, so its spans can be told from the e-graph decoder's.
func TestServeIKETEnginePath(t *testing.T) {
	step := &serveStep{
		cfg:    ModelConfig{HiddenSize: 512, IntermediateSize: 1024, NumHiddenLayers: 1, NumAttentionHeads: 8, NumKeyValueHeads: 2, VocabSize: 256, MaxSeqLen: 256},
		layers: make([]serveLayer, 1),
		iket:   &serveIKET{gemmTimestamps: true, lastGEMMTicks: [][2]uint64{{1600, 2500}, {3800, 4700}, {5100, 6400}, {6900, 7900}, {8300, 9400}}},
	}
	names := []string{"embed_lookup", "rmsnorm", "rope_kv_store", "decode_attention", "decode_attn_combine", "swiglu", "argmax_reduce"}
	var ranges []iket.Range
	for _, r := range [][3]uint64{{0, 1000, 1200}, {1, 1300, 1500}, {2, 2600, 2800}, {3, 2900, 3400}, {4, 3500, 3700}, {1, 4800, 5000}, {5, 6500, 6800}, {1, 8000, 8200}, {6, 9500, 9800}} {
		ranges = append(ranges, iket.Range{RangeNameIdx: int(r[0]), RangeScope: iket.ScopeIntraWarp, RangeType: iket.RangePushPop, StartTs: r[1], EndTs: r[2], WarpLocIdxs: []int{0}})
	}
	tr := &iket.Trace{
		StringTable:   names,
		LocationTable: []iket.Location{{CTAID: [3]int{0, 0, 0}}},
		Launches:      []iket.Launch{{KernelName: "llama_serve_decode_step", GridDimX: 4, GridDimY: 2, GridDimZ: 1, BlockDimX: 1024, BlockDimY: 1, BlockDimZ: 1, Ranges: ranges}},
	}
	const traceID, sessionID = "4bf92f3577b34da6a3ce929d0e0e4736", "00f067aa0ba90200"
	spans, _, err := step.stepHierarchyToOTLP(serveShape{rows: 1, outputs: 1, singles: 1}, tr, &ServeStepOTLPOptions{
		TraceID: traceID, SessionSpanID: sessionID, EmitSessionSpan: true, Phase: "decode", BatchRows: 1,
		Calibration: &iket.ClockCalibration{HostBaseNs: 1_000_000_000, DeviceBaseNs: 1000, Scale: 1},
	})
	if err != nil {
		t.Fatal(err)
	}
	spans = append(spans, step.buildSessionSpan(traceID, sessionID, 1000, 2000, nil), buildHostSessionSpan(traceID, sessionID, "llama_infer.host.drain", "decode", 1000, 2000, nil))
	kinds := make(map[string]int)
	for _, s := range spans {
		kind, _ := s.Attrs["span_kind"].(string)
		kinds[kind]++
		if got := s.Attrs["engine.path"]; got != "handwritten" {
			t.Errorf("%s (%s): engine.path %v, want handwritten", s.Name, kind, got)
		}
	}
	for _, kind := range []string{cudaotlp.SpanKindCapture, "host", cudaotlp.SpanKindStep, cudaotlp.SpanKindLayer, cudaotlp.SpanKindKernel, cudaotlp.SpanKindIKETStage} {
		if kinds[kind] == 0 {
			t.Errorf("no %s span checked (checked %v)", kind, kinds)
		}
	}
	if _, err := cudaotlp.InspectExport(spans); err != nil {
		t.Error(err)
	}
}

// TestServeIKETPayloadSummaries checks that the kernel span carries the
// per-stage summary of the register payloads SERVE_IKET_SUB_PAYLOAD
// records, only when the trace options ask for payloads.
func TestServeIKETPayloadSummaries(t *testing.T) {
	step := &serveStep{
		cfg:    ModelConfig{HiddenSize: 512, IntermediateSize: 1024, NumHiddenLayers: 1, NumAttentionHeads: 8, NumKeyValueHeads: 2, VocabSize: 256, MaxSeqLen: 256},
		layers: make([]serveLayer, 1),
		iket:   &serveIKET{gemmTimestamps: true, lastGEMMTicks: [][2]uint64{{1600, 2500}, {3800, 4700}, {5100, 6400}, {6900, 7900}, {8300, 9400}}},
	}
	names := []string{"embed_lookup", "rmsnorm", "rope_kv_store", "decode_attention", "decode_attn_combine", "swiglu", "argmax_reduce"}
	var ranges []iket.Range
	for _, r := range [][3]uint64{{0, 1000, 1200}, {1, 1300, 1500}, {2, 2600, 2800}, {3, 2900, 3400}, {4, 3500, 3700}, {1, 4800, 5000}, {5, 6500, 6800}, {1, 8000, 8200}, {6, 9500, 9800}} {
		ranges = append(ranges, iket.Range{RangeNameIdx: int(r[0]), RangeScope: iket.ScopeIntraWarp, RangeType: iket.RangePushPop, StartTs: r[1], EndTs: r[2], WarpLocIdxs: []int{0}})
	}
	tr := &iket.Trace{
		StringTable:   names,
		LocationTable: []iket.Location{{CTAID: [3]int{0, 0, 0}}},
		Launches: []iket.Launch{{
			KernelName: "llama_serve_decode_step", GridDimX: 4, GridDimY: 2, GridDimZ: 1, BlockDimX: 1024, BlockDimY: 1, BlockDimZ: 1, Ranges: ranges,
			Markers: []iket.Marker{
				{MarkerNameIdx: 1, Timestamp: 1400, PayloadType: iket.PayloadFP32, PayloadVal: iket.Float64Payload(0.25)},
				// Inside rope_kv_store, not an rmsnorm range: no kernel owns it.
				{MarkerNameIdx: 1, Timestamp: 2700, PayloadType: iket.PayloadFP32, PayloadVal: iket.Float64Payload(9)},
				{MarkerNameIdx: 6, Timestamp: 9700, PayloadType: iket.PayloadI32, PayloadVal: iket.Int64Payload(128000)},
			},
		}},
	}
	for _, payloads := range []bool{false, true} {
		spans, _, err := step.stepHierarchyToOTLP(serveShape{rows: 1, outputs: 1, singles: 1}, tr, &ServeStepOTLPOptions{
			TraceID: "4bf92f3577b34da6a3ce929d0e0e4736", Phase: "decode", BatchRows: 1,
			Calibration: &iket.ClockCalibration{HostBaseNs: 1_000_000_000, DeviceBaseNs: 1000, Scale: 1},
			TraceOpts:   &IKETTraceOptions{Level: "full", Payloads: payloads},
		})
		if err != nil {
			t.Fatal(err)
		}
		got := make(map[string][]any)
		for _, s := range spans {
			if s.Attrs["span_kind"] != cudaotlp.SpanKindKernel {
				continue
			}
			for _, k := range []string{"iket.rmsnorm.payload_p50", "iket.rmsnorm.payload_max", "iket.argmax_reduce.payload_max"} {
				if v, ok := s.Attrs[k]; ok {
					got[k] = append(got[k], v)
				}
			}
		}
		want := map[string][]any{}
		if payloads {
			want = map[string][]any{
				"iket.rmsnorm.payload_p50":       {0.25},
				"iket.rmsnorm.payload_max":       {0.25},
				"iket.argmax_reduce.payload_max": {float64(128000)},
			}
		}
		if !reflect.DeepEqual(got, want) {
			t.Errorf("payloads=%v: kernel payload summaries %v, want %v", payloads, got, want)
		}
		if _, err := cudaotlp.InspectExport(spans); err != nil {
			t.Error(err)
		}
	}
}
