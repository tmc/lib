package main

import (
	"bytes"
	"context"
	"errors"
	"flag"
	"fmt"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cudaotlp"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

func TestParseIKETTraceOptions(t *testing.T) {
	tests := []struct {
		name           string
		headers        map[string]string
		wantPresent    bool
		wantLevel      string
		wantSubStages  bool
		wantPayloads   bool
		wantPerfetto   bool
		wantLayerFilt  bool
		wantLayerStart int
		wantLayerEnd   int
		wantMaxSpans   int
		wantSource     string
	}{
		{
			name:          "default_no_headers",
			headers:       nil,
			wantPresent:   false,
			wantLevel:     IKETLevelExemplar,
			wantSubStages: true,
			wantPayloads:  false,
			wantPerfetto:  true,
			wantMaxSpans:  DefaultHoneycombMaxSpans,
		},
		{
			name:          "x_llama_trace_iket_coarse",
			headers:       map[string]string{"X-Llama-Trace": "iket"},
			wantPresent:   true,
			wantLevel:     IKETLevelExemplar,
			wantSubStages: false,
			wantPayloads:  false,
			wantPerfetto:  true,
			wantMaxSpans:  DefaultHoneycombMaxSpans,
			wantSource:    "X-Llama-Trace",
		},
		{
			name:          "x_llama_trace_iket_sub",
			headers:       map[string]string{"X-Llama-Trace": "iket=sub"},
			wantPresent:   true,
			wantLevel:     IKETLevelExemplar,
			wantSubStages: true,
			wantPayloads:  false,
			wantPerfetto:  true,
			wantMaxSpans:  DefaultHoneycombMaxSpans,
			wantSource:    "X-Llama-Trace",
		},
		{
			name:          "x_llama_trace_kernel_only",
			headers:       map[string]string{"X-Llama-Trace": "iket;level=kernel"},
			wantPresent:   true,
			wantLevel:     IKETLevelKernel,
			wantSubStages: false,
			wantPayloads:  false,
			wantPerfetto:  true,
			wantMaxSpans:  DefaultHoneycombMaxSpans,
			wantSource:    "X-Llama-Trace",
		},
		{
			name:           "x_llama_trace_all_warps_layer_slice",
			headers:        map[string]string{"X-Llama-Trace": "iket=sub;level=all_warps;layers=0-3;max_spans=16000"},
			wantPresent:    true,
			wantLevel:      IKETLevelAllWarps,
			wantSubStages:  true,
			wantPayloads:   false,
			wantPerfetto:   true,
			wantLayerFilt:  true,
			wantLayerStart: 0,
			wantLayerEnd:   3,
			wantMaxSpans:   16000,
			wantSource:     "X-Llama-Trace",
		},
		{
			name:           "grpc_metadata_full_unlimited",
			headers:        map[string]string{"Grpc-Metadata-X-Llama-Trace": "level=full;layers=0-1;sub_stages=1;perfetto=1;max_spans=0"},
			wantPresent:    true,
			wantLevel:      IKETLevelFull,
			wantSubStages:  true,
			wantPayloads:   true,
			wantPerfetto:   true,
			wantLayerFilt:  true,
			wantLayerStart: 0,
			wantLayerEnd:   1,
			wantMaxSpans:   0,
			wantSource:     "Grpc-Metadata-X-Llama-Trace",
		},
		{
			name:           "w3c_tracestate_vendor_iket",
			headers:        map[string]string{"Tracestate": "other=abc, iket=level:all_warps;layers:2-5;sub_stages:1;perfetto:0"},
			wantPresent:    true,
			wantLevel:      IKETLevelAllWarps,
			wantSubStages:  true,
			wantPayloads:   false,
			wantPerfetto:   false,
			wantLayerFilt:  true,
			wantLayerStart: 2,
			wantLayerEnd:   5,
			wantMaxSpans:   DefaultHoneycombMaxSpans,
			wantSource:     "tracestate:iket",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			h := make(http.Header)
			for k, v := range tc.headers {
				h.Set(k, v)
			}
			got, present, err := ParseIKETTraceOptionsFromHeaders(h)
			if err != nil {
				t.Fatalf("ParseIKETTraceOptionsFromHeaders(%v) error: %v", tc.headers, err)
			}
			if present != tc.wantPresent {
				t.Fatalf("present = %v, want %v", present, tc.wantPresent)
			}
			if got.Level != tc.wantLevel {
				t.Fatalf("Level = %q, want %q", got.Level, tc.wantLevel)
			}
			if got.SubStages != tc.wantSubStages {
				t.Fatalf("SubStages = %v, want %v", got.SubStages, tc.wantSubStages)
			}
			if got.Payloads != tc.wantPayloads {
				t.Fatalf("Payloads = %v, want %v", got.Payloads, tc.wantPayloads)
			}
			if got.Perfetto != tc.wantPerfetto {
				t.Fatalf("Perfetto = %v, want %v", got.Perfetto, tc.wantPerfetto)
			}
			if got.HasLayerFilter != tc.wantLayerFilt || got.LayerStart != tc.wantLayerStart || got.LayerEnd != tc.wantLayerEnd {
				t.Fatalf("LayerFilter = (%v, %d..%d), want (%v, %d..%d)",
					got.HasLayerFilter, got.LayerStart, got.LayerEnd,
					tc.wantLayerFilt, tc.wantLayerStart, tc.wantLayerEnd)
			}
			if got.MaxSpans != tc.wantMaxSpans {
				t.Fatalf("MaxSpans = %d, want %d", got.MaxSpans, tc.wantMaxSpans)
			}
			if tc.wantSource != "" && got.SourceHeader != tc.wantSource {
				t.Fatalf("SourceHeader = %q, want %q", got.SourceHeader, tc.wantSource)
			}
		})
	}
}

func TestSessionSpanCoverageGateAndSleepMutation(t *testing.T) {
	traceID := "4bf92f3577b34da6a3ce929d0e0e4736"
	sessionID := "00f067aa0ba902b7"

	// Simulate two GPU steps (prefill 45 ms, decode 44.5 ms) separated by measured host
	// drain + layout work and an optional unattributed inter-step sleep.
	runSessionCapture := func(injectedInterstepSleep time.Duration) ([]cudaotlp.Span, float64, error) {
		const (
			pStartNs     = uint64(1_000_000)
			pEndNs       = uint64(46_000_000) // 45.00 ms prefill
			drainWallNs  = int64(450_000)     // 0.45 ms measured drain
			layoutWallNs = int64(10_000)      // 0.01 ms measured layout
			residualNs   = uint64(480_000)    // 0.48 ms unmeasured launch/sync residual
			dDurNs       = uint64(44_500_000) // 44.50 ms decode
		)
		dStartNs := pEndNs + uint64(drainWallNs+layoutWallNs) + residualNs + uint64(injectedInterstepSleep.Nanoseconds())
		dEndNs := dStartNs + dDurNs

		session := cudaotlp.Span{
			TraceID:  traceID,
			SpanID:   sessionID,
			ParentID: "",
			Name:     "llama_infer.session",
			Start:    pStartNs,
			End:      dEndNs,
			Attrs: map[string]any{
				"span_kind":                  cudaotlp.SpanKindCapture,
				"cuda.hierarchy_level":       "session",
				"session.kind":               "iket_capture",
				"session.steps":              "prefill(P=32)+decode(M=1)",
				"session.is_request_latency": false,
			},
		}
		prefill := cudaotlp.Span{
			TraceID:  traceID,
			SpanID:   "1111111111111111",
			ParentID: sessionID,
			Name:     "llama_infer.step.prefill",
			Start:    pStartNs,
			End:      pEndNs,
			Attrs: map[string]any{
				"span_kind":            cudaotlp.SpanKindPrefill,
				"cuda.hierarchy_level": "step",
			},
		}
		decode := cudaotlp.Span{
			TraceID:  traceID,
			SpanID:   "2222222222222222",
			ParentID: sessionID,
			Name:     "llama_infer.step.decode",
			Start:    dStartNs,
			End:      dEndNs,
			Attrs: map[string]any{
				"span_kind":            cudaotlp.SpanKindStep,
				"cuda.hierarchy_level": "step",
			},
		}
		drain, layout := buildInterstepHostSpans(
			traceID, sessionID,
			pEndNs,
			drainWallNs, layoutWallNs,
			262144, 512,
		)
		spans := []cudaotlp.Span{session, prefill, drain, layout, decode}
		cov, _, _, err := validateSessionSpanCoverage(spans, 0.95)
		return spans, cov, err
	}

	// 1. Normal capture (0 injected sleep): coverage = (89.50 + 0.46) / 90.44 = 99.47% (>= 95%), residual 0.53% uncovered.
	spans, cov, err := runSessionCapture(0)
	if err != nil {
		t.Fatalf("runSessionCapture(0) failed: %v", err)
	}
	if _, err := cudaotlp.InspectExport(spans); err != nil {
		t.Fatalf("cudaotlp.InspectExport(spans) failed: %v", err)
	}
	if cov >= 1.0 || cov < 0.95 || math.Abs(cov-(89_960_000.0/90_440_000.0)) > 1e-6 {
		t.Fatalf("coverage = %.6f, want %.6f (in [0.95, 1.0))", cov, 89_960_000.0/90_440_000.0)
	}
	// Verify layout.End < decode.Start (residual is genuinely uncovered, not tiled by construction).
	if spans[3].Name != "llama_infer.host.layout_enqueue" {
		t.Fatalf("spans[3].Name = %q, want llama_infer.host.layout_enqueue", spans[3].Name)
	}
	if got := spans[3].Attrs["host.includes"]; got != "cpu_layout_only;h2d_in_uncovered_residual" {
		t.Fatalf("spans[3].Attrs[host.includes] = %v, want cpu_layout_only;h2d_in_uncovered_residual", got)
	}
	if spans[3].End >= spans[4].Start {
		t.Fatalf("layout.End (%d) >= decode.Start (%d); expected uncovered inter-step residual", spans[3].End, spans[4].Start)
	}
	if _, exists := spans[0].Attrs["session.child_coverage_ratio"]; exists {
		t.Fatalf("duplicate session.child_coverage_ratio attribute should not be emitted: %v", spans[0].Attrs["session.child_coverage_ratio"])
	}
	if gotCov, ok := spans[0].Attrs["session.child_coverage"].(float64); !ok || math.Abs(gotCov-cov) > 1e-6 {
		t.Fatalf("session.child_coverage = %v, want %.6f", spans[0].Attrs["session.child_coverage"], cov)
	}
	if gotPct, ok := spans[0].Attrs["session.child_coverage_pct"].(float64); !ok || math.Abs(gotPct-cov*100.0) > 1e-6 {
		t.Fatalf("session.child_coverage_pct = %v, want %.6f", spans[0].Attrs["session.child_coverage_pct"], cov*100.0)
	}

	// 2. Mutation test: inject a 10 ms sleep between prefill and decode -> coverage drops to 89.57% (< 95%) and MUST fail.
	_, sleepCov, err := runSessionCapture(10 * time.Millisecond)
	if err == nil {
		t.Fatalf("mutation (injected 10 ms sleep between steps) unexpectedly passed with coverage=%.4f, want failure < 0.95", sleepCov)
	}
	if !strings.HasPrefix(err.Error(), "validate session span coverage:") {
		t.Fatalf("expected error prefixed with 'validate session span coverage:', got %q", err.Error())
	}
	t.Logf("injected-sleep mutant rejected as expected: coverage=%.4f err=%v", sleepCov, err)

	// 3. Mutation test: stretching a host span beyond host.wall_duration_ns to tile the gap MUST fail.
	stretched := make([]cudaotlp.Span, len(spans))
	copy(stretched, spans)
	stretched[3].End = stretched[4].Start
	if _, _, _, err := validateSessionSpanCoverage(stretched, 0.95); err == nil {
		t.Fatal("mutation (host span stretched beyond host.wall_duration_ns) unexpectedly passed, want failure")
	}

	// 4. Interval union test: overlapping non-host children cannot push coverage above their union duration.
	overlapping := []cudaotlp.Span{
		{
			TraceID: traceID,
			SpanID:  sessionID,
			Name:    "llama_infer.session",
			Start:   0,
			End:     100_000_000,
			Attrs:   map[string]any{"span_kind": cudaotlp.SpanKindCapture, "cuda.hierarchy_level": "session"},
		},
		{
			TraceID:  traceID,
			SpanID:   "aaaa000000000001",
			ParentID: sessionID,
			Name:     "llama_infer.step.prefill",
			Start:    0,
			End:      60_000_000,
			Attrs:    map[string]any{"span_kind": cudaotlp.SpanKindPrefill, "cuda.hierarchy_level": "step"},
		},
		{
			TraceID:  traceID,
			SpanID:   "aaaa000000000002",
			ParentID: sessionID,
			Name:     "llama_infer.step.decode",
			Start:    20_000_000,
			End:      80_000_000,
			Attrs:    map[string]any{"span_kind": cudaotlp.SpanKindStep, "cuda.hierarchy_level": "step"},
		},
	}
	unionCov, _, _, unionErr := validateSessionSpanCoverage(overlapping, 0.95)
	if unionErr == nil {
		t.Fatalf("overlapping children (union 80 ms / 100 ms = 0.80) unexpectedly passed 0.95 gate: coverage=%.4f", unionCov)
	}
	if math.Abs(unionCov-0.80) > 1e-6 {
		t.Fatalf("overlapping children union coverage = %.6f, want 0.80", unionCov)
	}
}

func TestFlagsValidationForTraceOptionsAndServeSlots(t *testing.T) {
	oldFlags := flag.CommandLine
	flag.CommandLine = flag.NewFlagSet("trace settings", flag.ContinueOnError)
	t.Cleanup(func() { flag.CommandLine = oldFlags })
	registerServingSettingsFlags(flag.CommandLine)
	if err := flag.CommandLine.Set("iket-options", "level=bogus"); err != nil {
		t.Fatal(err)
	}
	if _, err := DefaultIKETTraceOptionsFromFlags(); err == nil {
		t.Fatal("invalid registered -iket-options accepted")
	}
	if _, _, err := ParseIKETTraceOptionsFromHeaders(nil); err == nil {
		t.Fatal("invalid bootstrap options ignored by header defaults")
	}
	if err := flag.CommandLine.Set("iket-options", "level=kernel;perfetto=0"); err != nil {
		t.Fatal(err)
	}
	opts, err := DefaultIKETTraceOptionsFromFlags()
	if err != nil {
		t.Fatal(err)
	}
	if opts.Level != IKETLevelKernel || opts.Perfetto || opts.SourceHeader != "flag:-iket-options" {
		t.Fatalf("unexpected registered options: %+v", opts)
	}

	cfg := Llama3_8BConfig("")
	cfg.ServeSlots = 16
	slots, err := effectiveServingSequences(cfg)
	if err != nil || slots != 16 {
		t.Fatalf("effectiveServingSequences(ServeSlots=16) = (%d, %v), want (16, nil)", slots, err)
	}
	for _, bad := range []int{-1, 65, 999} {
		cfg.ServeSlots = bad
		if _, err := effectiveServingSequences(cfg); err == nil {
			t.Fatalf("effectiveServingSequences(ServeSlots=%d) succeeded, want error", bad)
		}
	}
}

func TestLane57ArtifactJSONLInspectExport(t *testing.T) {
	home, _ := os.UserHomeDir()
	dir := filepath.Join(home, "tmp/lib-wt-llama-megakernel/20261108-lane-57-model-scaling")
	matches, _ := filepath.Glob(filepath.Join(dir, "*.jsonl"))
	if len(matches) == 0 {
		t.Skip("no Lane 57 JSONL artifacts present on disk")
	}
	for _, p := range matches {
		f, err := os.Open(p)
		if err != nil {
			t.Fatalf("open %s: %v", p, err)
		}
		spans, err := cudaotlp.ReadSpansJSONL(f)
		f.Close()
		if err != nil {
			t.Fatalf("ReadSpansJSONL(%s): %v", p, err)
		}
		if _, err := cudaotlp.InspectExport(spans); err != nil {
			t.Fatalf("InspectExport(%s): %v", filepath.Base(p), err)
		}
		if _, _, _, err := validateSessionSpanCoverage(spans, 0.95); err != nil {
			t.Fatalf("validateSessionSpanCoverage(%s): %v", filepath.Base(p), err)
		}
	}
}

// hostTicks stands in for a cudamem.Slice[uint64] in copyHead: like it,
// CopyToHost refuses a destination shorter than the source.
type hostTicks []uint64

func (h hostTicks) Slice(low, high int) hostTicks { return h[low:high] }

func (h hostTicks) CopyToHost(dst []uint64) error {
	if len(dst) < len(h) {
		return fmt.Errorf("cudamem: destination length %d is smaller than source length %d", len(dst), len(h))
	}
	copy(dst, h)
	return nil
}

// TestCopyHead reads the two stamps from a bracket buffer of
// serveTickSampleCount ticks into a two-element destination, as the clock
// calibration and readSpan do.
func TestCopyHead(t *testing.T) {
	src := make(hostTicks, serveTickSampleCount)
	src[0], src[1], src[2] = 100, 250, 999
	dst := make([]uint64, serveTickSampleCount)
	if err := copyHead(src, dst[:2]); err != nil {
		t.Fatal(err)
	}
	if dst[0] != 100 || dst[1] != 250 || dst[2] != 0 {
		t.Errorf("copied %v, want [100 250] and nothing past them", dst[:3])
	}
}

func TestTraceOptionsFromSettings(t *testing.T) {
	base := *defaultServeSettingsSnapshot()
	base.Tracing.IKETSubStages = true
	base.Tracing.IKETAllWarps = true
	base.Tracing.IKETOptions = "max_spans=128"
	opts, err := traceOptionsFromSettings(&base)
	if err != nil {
		t.Fatal(err)
	}
	if opts.Level != IKETLevelAllWarps || !opts.SubStages || opts.MaxSpans != 128 {
		t.Fatalf("settings defaults: %+v", opts)
	}
	headers := http.Header{traceHeader: []string{"level=kernel;max_spans=64"}}
	got, present, err := IKETTraceOptionsFromHeadersWithDefaults(headers, opts)
	if err != nil || !present || got.Level != IKETLevelKernel || got.MaxSpans != 64 || got.SubStages {
		t.Fatalf("request override: %+v, %v, %v", got, present, err)
	}
	base.Tracing.IKETOptions = "unknown-option=1"
	if _, err := traceOptionsFromSettings(&base); err == nil {
		t.Fatal("invalid registered options accepted")
	}
}

func TestTraceDefaultsIgnoreEnvironment(t *testing.T) {
	t.Setenv("LLAMA_SERVE_IKET_ALL_WARPS", "1")
	t.Setenv("LLAMA_SERVE_IKET_OPTIONS", "level=full")
	t.Setenv("LLAMA_SERVE_IKET_RING", "99")
	got, present, err := ParseIKETTraceOptionsFromHeaders(nil)
	if err != nil || present || got != DefaultIKETTraceOptions() {
		t.Fatalf("environment changed trace defaults: %+v, %v, %v", got, present, err)
	}
	if got := defaultServeIKETRingSize(); got != 1 {
		t.Fatalf("ring default=%d, want 1", got)
	}
}

func ExampleIKETTraceOptionsFromHeadersWithDefaults() {
	base := DefaultIKETTraceOptions()
	base.Level = IKETLevelLayer
	opts, present, err := IKETTraceOptionsFromHeadersWithDefaults(http.Header{}, base)
	fmt.Println(opts.Level, present, err)
	// Output: layer false <nil>
}

func TestTraceSettingsPreserveRequestDefaults(t *testing.T) {
	snapshot := *defaultServeSettingsSnapshot()
	got, err := traceOptionsFromSettings(&snapshot)
	if err != nil || got != DefaultIKETTraceOptions() {
		t.Fatalf("registered defaults changed request defaults: %+v, %v", got, err)
	}
	snapshot.Sources = map[string]string{"trace.iket_substages": "admin"}
	snapshot.Tracing.IKETSubStages = false
	got, err = traceOptionsFromSettings(&snapshot)
	if err != nil || got.SubStages {
		t.Fatalf("explicit false ignored: %+v, %v", got, err)
	}
}

func TestTraceSettingsStageAndRestore(t *testing.T) {
	cfg := iket.Config{Grid: [3]int{1, 1, 1}, Block: [3]int{32, 1, 1}, MaxEventsPerWarp: 2048}
	raw, err := iket.NewBuffer(cfg)
	if err != nil {
		t.Fatal(err)
	}
	step := &serveStep{cfg: ModelConfig{NumHiddenLayers: 16}, iket: &serveIKET{cfg: cfg, hostInit: raw}}
	previous := *defaultServeSettingsSnapshot()
	previous.Tracing.IKETGEMMTimestamps = false
	next := previous
	next.Tracing.IKETSubStages = true
	if err := step.applyTracingSettings(&next); err != nil {
		t.Fatal(err)
	}
	if !step.iket.subStages || step.iket.cfg.Flags&iket.FlagSubStages == 0 {
		t.Fatal("substage preparation did not change buffer flag")
	}
	if err := step.applyTracingSettings(&previous); err != nil {
		t.Fatal(err)
	}
	if step.iket.subStages || !bytes.Equal(step.iket.hostInit, raw) {
		t.Fatal("tracing rollback did not restore previous buffer metadata")
	}
	next.Tracing.IKETOptions = "unknown=1"
	if err := step.applyTracingSettings(&next); err == nil {
		t.Fatal("invalid trace options accepted")
	}
	if !bytes.Equal(step.iket.hostInit, raw) {
		t.Fatal("failed preparation changed buffer metadata")
	}
}

func TestTraceSettingsRejectUnavailableCapacity(t *testing.T) {
	cfg := iket.Config{Grid: [3]int{1, 1, 1}, Block: [3]int{32, 1, 1}, MaxEventsPerWarp: 512}
	raw, err := iket.NewBuffer(cfg)
	if err != nil {
		t.Fatal(err)
	}
	step := &serveStep{cfg: ModelConfig{NumHiddenLayers: 16}, iket: &serveIKET{cfg: cfg, hostInit: raw}}
	next := *defaultServeSettingsSnapshot()
	next.Tracing.IKETGEMMTimestamps = false
	next.Tracing.IKETSubStages = true
	if err := step.applyTracingSettings(&next); err == nil {
		t.Fatal("substage enable exceeds startup capacity")
	}
	if !bytes.Equal(step.iket.hostInit, raw) || step.iket.subStages {
		t.Fatal("rejected preparation changed active tracing")
	}
	next.Tracing.IKETSubStages = false
	next.Tracing.RequestsEnabled = true
	if err := step.applyTracingSettings(&next); err == nil {
		t.Fatal("missing request tracing backend accepted")
	}
}

func TestServeErrorTraceSurvivesDrainFailure(t *testing.T) {
	snapshot := *defaultServeSettingsSnapshot()
	snapshot.Generation = 7
	snapshot.Tracing.IKETOTLPOut = filepath.Join(t.TempDir(), "failed.jsonl")
	snapshot.Tracing.TailKeepOnError = true
	snapshot.Tracing.ContinuousEventsPerMinute = 1
	snapshot.Tracing.BaselineSampleOneInN = 1_000_000
	monoStart, clockErr := iket.MonotonicNanos()
	if clockErr != nil {
		t.Fatal(clockErr)
	}
	monoStart -= uint64(10 * time.Millisecond)
	step := &serveStep{runtimeSnapshot: &snapshot, lastHostStartNs: monoStart, traceStepID: 42, tracePhase: "mixed", traceDecodeRows: 3, tracePromptRows: 64, iket: &serveIKET{traceID: "4bf92f3577b34da6a3ce929d0e0e4736"}}
	// This deliberately has no device buffer. Exporting an error must not need
	// a successful GPU drain or apply the baseline sample budget.
	step.exportFailedStep(context.Background(), serveShape{rows: 96, outputs: 4, singles: 4, tiles: true}, 67, errors.New("device launch failed"))
	f, err := os.Open(snapshot.Tracing.IKETOTLPOut)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	spans, err := cudaotlp.ReadSpansJSONL(f)
	if err != nil || len(spans) != 1 {
		t.Fatalf("error export=%d spans, %v", len(spans), err)
	}
	span := spans[0]
	if span.Start != monoStart || span.End-span.Start > uint64(time.Second) || span.End >= uint64(time.Now().UnixNano()) {
		t.Fatalf("error trace mixed monotonic and wall clocks: start%d end%d", span.Start, span.End)
	}
	if span.Status != 2 || span.Message != "device launch failed" || fmt.Sprint(span.Attrs["SampleRate"]) != "1" || fmt.Sprint(span.Attrs["settings.generation"]) != "7" || fmt.Sprint(span.Attrs["step_id"]) != "42" {
		t.Fatalf("error span lost status, sample weight or generation: %+v", span)
	}
	if _, exists := span.Attrs["gpu_duration_ms"]; exists {
		t.Fatal("failed device timing reported as measured")
	}
}

func TestTraceOptionsConfigureInstrumentation(t *testing.T) {
	for _, tc := range []struct {
		name, options                             string
		allWarps, rawSubStages, explicitSubStages bool
		want, invalid                             bool
	}{
		{name: "default remains coarse"},
		{name: "full option", options: "level=full", want: true},
		{name: "coarse option overrides raw", options: "level=kernel", rawSubStages: true},
		{name: "all warps", allWarps: true, want: true},
		{name: "all warps explicit coarse", allWarps: true, explicitSubStages: true},
		{name: "malformed options", options: "level=bogus", invalid: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			snapshot := *defaultServeSettingsSnapshot()
			snapshot.Tracing.IKETOptions = tc.options
			snapshot.Tracing.IKETAllWarps = tc.allWarps
			snapshot.Tracing.IKETSubStages = tc.rawSubStages
			if tc.explicitSubStages {
				snapshot.Sources = map[string]string{"trace.iket_substages": "admin"}
			}
			cfg, err := serveIKETConfig(&snapshot)
			if (err != nil) != tc.invalid {
				t.Fatalf("configuration error=%v invalid=%v", err, tc.invalid)
			}
			if err != nil {
				return
			}
			actual := cfg.Flags&iket.FlagSubStages != 0
			if actual != tc.want {
				t.Fatalf("physical substage flag=%v want%v", actual, tc.want)
			}
			if tc.want && cfg.MaxEventsPerWarp < 2048 {
				t.Fatal("deep trace options lack deep buffer capacity")
			}
		})
	}
}

func TestTraceOptionsStagePhysicalBuffer(t *testing.T) {
	cfg := iket.Config{Grid: [3]int{1, 1, 1}, Block: [3]int{32, 1, 1}, MaxEventsPerWarp: 2048}
	raw, err := iket.NewBuffer(cfg)
	if err != nil {
		t.Fatal(err)
	}
	step := &serveStep{cfg: ModelConfig{NumHiddenLayers: 16}, iket: &serveIKET{cfg: cfg, hostInit: raw}}
	snapshot := *defaultServeSettingsSnapshot()
	snapshot.Tracing.IKETGEMMTimestamps = false
	snapshot.Tracing.IKETOptions = "level=full"
	if err := step.applyTracingSettings(&snapshot); err != nil {
		t.Fatal(err)
	}
	if !step.iket.subStages || step.iket.cfg.Flags&iket.FlagSubStages == 0 {
		t.Fatal("deep options did not enable physical buffer flag")
	}
	snapshot.Tracing.IKETSubStages = true
	snapshot.Tracing.IKETOptions = "level=kernel"
	if err := step.applyTracingSettings(&snapshot); err != nil {
		t.Fatal(err)
	}
	if step.iket.subStages || step.iket.cfg.Flags&iket.FlagSubStages != 0 {
		t.Fatal("coarse options did not disable physical buffer flag")
	}
}

func TestServeIKETEdgesNameServeStages(t *testing.T) {
	stages := make(map[string]bool)
	for _, name := range serveIKETStageNames() {
		stages[name] = true
	}
	for _, e := range serveIKETEdges {
		if !stages[e.FromStage] || !stages[e.ToStage] || e.Scope != "block" {
			t.Errorf("edge %+v: want two serve stage names at block scope", e)
		}
	}
}
