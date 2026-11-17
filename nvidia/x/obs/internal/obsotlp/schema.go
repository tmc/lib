package obsotlp

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"reflect"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/host/otlp"
	"github.com/tmc/lib/nvidia/x/host/sys"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
)

var (
	// ErrInvertedStageSpan reports that an IKET stage range or OTLP span has an
	// end timestamp earlier than its start timestamp.
	ErrInvertedStageSpan = otlp.ErrInvertedStageSpan

	// ErrEmptyOTLPBatch reports that an OTLP trace export was invoked with zero spans.
	ErrEmptyOTLPBatch = otlp.ErrEmptyOTLPBatch
)

// Span kinds used in the "span_kind" attribute across the lib-why-slower /
// lib-nvidia OTLP schema.
const (
	SpanKindCapture   = otlp.SpanKindCapture
	SpanKindStep      = otlp.SpanKindStep
	SpanKindPrefill   = otlp.SpanKindPrefill
	SpanKindLayer     = otlp.SpanKindLayer
	SpanKindKernel    = otlp.SpanKindKernel
	SpanKindIKETStage = otlp.SpanKindIKETStage
	SpanKindIKETDiff  = otlp.SpanKindIKETDiff
	SpanKindGPU       = otlp.SpanKindGPU
	SpanKindCandidate = otlp.SpanKindCandidate
	SpanKindNVTX      = otlp.SpanKindNVTX
	SpanKindRequest   = otlp.SpanKindRequest
)

// Pass values used in the "pass" attribute across the schema.
const (
	PassTimeline   = otlp.PassTimeline
	PassTiming     = otlp.PassTiming
	PassPCSampling = otlp.PassPCSampling
	PassCounters   = otlp.PassCounters
	PassTelemetry  = otlp.PassTelemetry
	PassIKET       = otlp.PassIKET
	PassLineage    = otlp.PassLineage
)

// DefaultServiceName and DefaultScopeName are used when EncodeOptions omits them.
const (
	DefaultServiceName = otlp.DefaultServiceName
	DefaultScopeName   = otlp.DefaultScopeName
	WhySlowerService   = otlp.WhySlowerService
	WhySlowerScope     = otlp.WhySlowerScope
)

// Span is one OpenTelemetry trace span matching why-slower's JSONL and
// OTLP/HTTP export representation.
type Span = otlp.Span

// Event is a timestamped annotation attached to a [Span] (such as "sass_hot"
// or "gpu_sample").
type Event = otlp.Event

// ResourceAttributer supplies hardware or environment resource attributes.
type ResourceAttributer = otlp.ResourceAttributer

// SystemInfo holds hardware, driver, CUDA toolchain, and build provenance
// attached to OTLP resource attributes and capture root spans.
type OTLPSystemInfo struct {
	// Host is the host name. It is never exported as is: the "host"
	// attribute holds a keyed token of it from package
	// github.com/tmc/lib/nvidia/x/redact, [site-xxxxxxxx], equal for
	// equal names within one process, so spans show which ran together
	// but not where.
	Host               string
	GPUName            string
	SMArch             string
	SMCount            int
	DriverVersion      string
	CUDARuntimeVersion string
	CUDAToolkitVersion string
	CuBLASLtVersion    string
	NVRTCVersion       string
	Engine             string
	EngineVersion      string
	BuildCommit        string
	BuildSHA256        string
	BuildBinarySHA256  string
	CeilingDRAMGBps    float64
	CeilingBF16TFLOPS  float64
}

// ResourceAttrs returns the non-empty fields of s as OTLP resource attributes,
// populating both why-slower schema keys and canonical SystemInfo field keys.
func (s OTLPSystemInfo) ResourceAttrs(serviceName string) map[string]any {
	m := make(map[string]any)
	if serviceName != "" {
		m["service.name"] = serviceName
	}
	setStr := func(k1, k2, v string) {
		if v == "" {
			return
		}
		m[k1] = v
		if k2 != "" {
			m[k2] = v
		}
	}
	setStr("host", "Host", hostToken(s.Host))
	setStr("gpu", "GPUName", s.GPUName)
	setStr("gpu_name", "", s.GPUName)
	setStr("sm_arch", "SMArch", s.SMArch)
	setStr("gpu_arch", "", s.SMArch)
	if s.SMCount > 0 {
		m["sm_count"] = s.SMCount
		m["SMCount"] = s.SMCount
	}
	setStr("driver", "DriverVersion", s.DriverVersion)
	setStr("driver_version", "", s.DriverVersion)
	setStr("cuda_runtime", "CUDARuntimeVersion", s.CUDARuntimeVersion)
	setStr("cuda_runtime_version", "", s.CUDARuntimeVersion)
	setStr("cuda_toolkit_version", "CUDAToolkitVersion", s.CUDAToolkitVersion)
	setStr("cublaslt_version", "CuBLASLtVersion", s.CuBLASLtVersion)
	setStr("nvrtc_version", "NVRTCVersion", s.NVRTCVersion)
	setStr("engine", "", s.Engine)
	setStr("engine_version", "", s.EngineVersion)
	setStr("build_commit", "", s.BuildCommit)
	setStr("build_sha256", "", s.BuildSHA256)
	setStr("build_binary_sha256", "", s.BuildBinarySHA256)
	if s.CeilingDRAMGBps > 0 {
		m["ceiling_dram_gbps"] = s.CeilingDRAMGBps
	}
	if s.CeilingBF16TFLOPS > 0 {
		m["ceiling_bf16_tflops"] = s.CeilingBF16TFLOPS
	}
	return m
}

// hostKey keys the host tokens of this process.
var hostKey = sync.OnceValue(func() []byte {
	key, _ := sys.LoadKey("") // a random key; LoadKey("") cannot fail
	return key
})

var tokenRE = regexp.MustCompile(`^\[[a-z0-9]+-[0-9a-f]{8}\]$`)

// hostToken returns host replaced by a keyed token, or host if it is
// already a token. A name too short for package sys to replace is
// dropped.
func hostToken(host string) string {
	if tokenRE.MatchString(host) {
		return host
	}
	out := string(sys.NewRedactor(hostKey(), []string{host}, nil).Replace([]byte(host)))
	if !tokenRE.MatchString(out) {
		return ""
	}
	return out
}

// applyToCaptureAttrs copies non-empty SystemInfo fields onto a capture root
// span's attribute map using why-slower's schema.tsv field names.
func (s OTLPSystemInfo) applyToCaptureAttrs(dst map[string]any) {
	for k, v := range s.ResourceAttrs("") {
		dst[k] = v
	}
}

// EncodeOptions configures [MarshalTraces] and [MarshalTracesJSON].
type EncodeOptions = otlp.EncodeOptions

// DeterministicTraceID derives a non-zero 32-hex-character (16-byte) OTLP
// trace_id from parts, matching why-slower's sid(..., n=16).
func DeterministicTraceID(parts ...string) string {
	return otlp.DeterministicTraceID(parts...)
}

// DeterministicSpanID derives a non-zero 16-hex-character (8-byte) OTLP
// span_id from parts, matching why-slower's sid(..., n=8).
func DeterministicSpanID(parts ...string) string {
	return otlp.DeterministicSpanID(parts...)
}

// ReadSpansJSONL reads newline-delimited JSON spans from r. An empty input
// returns [ErrEmptyOTLPBatch].
func ReadSpansJSONL(r io.Reader) ([]Span, error) {
	return otlp.ReadSpansJSONL(r)
}

// ReadSpansJSONLLimit reads newline-delimited JSON spans from r. If limit > 0,
// at most limit spans are read. An empty input returns [ErrEmptyOTLPBatch].
func ReadSpansJSONLLimit(r io.Reader, limit int) ([]Span, error) {
	return otlp.ReadSpansJSONLLimit(r, limit)
}

// ReadSpansFile reads newline-delimited JSON spans from path.
func ReadSpansFile(path string, limit int) ([]Span, error) {
	return otlp.ReadSpansFile(path, limit)
}

// WriteSpansJSONL writes spans as newline-delimited JSON to w after validating
// that the batch is non-empty and no span is inverted.
func WriteSpansJSONL(w io.Writer, spans []Span) error {
	return otlp.WriteSpansJSONL(w, spans)
}

// KernelsSampleRate returns why-slower's step kernel sampling rate: 1 for steps
// < 50 (all kernels kept), and 10 for steps >= 50 (every 10th step keeps its
// kernels).
func KernelsSampleRate(stepIndex int) (keep bool, sampleRate int) {
	const (
		fullSteps = 50
		keepEvery = 10
	)
	if stepIndex < fullSteps {
		return true, 1
	}
	return stepIndex%keepEvery == 0, keepEvery
}

// CaptureOptions configures conversion of a [cudaprof.StepSummary] or
// [cuptiactivity.Record] slice into OTLP [Span] hierarchies.
type CaptureOptions struct {
	TraceID       string
	CaptureID     string
	Pass          string // defaults to PassTiming ("timing")
	Engine        string // e.g. "ours", "vllm", "sglang"
	Concurrency   int    // defaults to 1 when <= 0
	CaptureMethod string
	WallClockOff  int64 // added to device timestamps to align to Unix wall clock
	Calibration   any   // optional iket.ClockCalibration recorded on session span
	SystemInfo    OTLPSystemInfo
	Counters      map[string]KernelCounters // keyed by kernel_name or kernel_name+"|"+grid
	SASSHotspots  map[string][]SASSHotspot  // keyed by kernel_name
	GPUSamples    []GPUSample
	SampleKernels bool // when true, applies KernelsSampleRate(stepIndex)
}

// KernelCounters holds optional hardware performance counter and PC sampling
// metrics joined onto a kernel span (matching schema.tsv pass=counters /
// pass=pcsampling).
type KernelCounters struct {
	DRAMReadBytes        *int64
	DRAMWriteBytes       *int64
	L2HitRatePct         *float64
	SMThroughputPct      *float64
	DRAMThroughputPct    *float64
	AchievedOccupancyPct *float64
	WarpsActiveAvg       *float64
	TensorPipePct        *float64
	NCUDurationUs        *float64
	NCUID                *int
	CacheControl         string
	ClockControl         string
	PCSampling           bool
	PCSamplingSource     string
	Samples              int
	SASSAvailable        bool
	StallPct             map[string]float64 // reason -> share % (emitted as stall_<reason>_pct)
	Flops                int64
	ShapeBytes           int64
}

// SASSHotspot describes one hot SASS instruction event ("sass_hot") attached to
// a kernel span.
type SASSHotspot struct {
	TimeNs         uint64
	KernelName     string
	Op             string
	PCOffset       string
	SASS           string
	StallReason    string
	Samples        int
	SampleSharePct float64
}

// GPUSample is one periodic NVML telemetry sample ("gpu_sample" event under a
// "gpu" child span).
type GPUSample struct {
	TimeNs                 uint64
	SMClockMHz             int
	MemClockMHz            int
	PowerW                 float64
	TemperatureC           int
	ClocksEventReasons     string
	ClocksEventReasonsMask string
	GPUUtilPct             int
	MemUtilPct             int
}

// StepDeviceRecord holds one device kernel or memory activity record together
// with its attributed step and op names (matching cudaprof.StepDeviceRecord).
type OTLPStepDeviceRecord struct {
	Record     cuptix.ActivityRecord `json:"record"`
	ExternalID uint64                `json:"external_id,omitempty"`
	Op         string                `json:"op,omitempty"`
	Step       string                `json:"step,omitempty"`
	Labels     map[string]string     `json:"labels,omitempty"`
	Stack      []string              `json:"stack,omitempty"`
	DurationNs uint64                `json:"duration_ns"`
}

// StepSummary holds the attributed per-op and per-kernel device breakdown for
// one or more profiled steps (matching cudaprof.StepSummary). Callers may pass
// either *StepSummary, *cudaprof.StepSummary, or raw JSON bytes to
// [StepSummarySpans].
type OTLPStepSummary struct {
	Records                     []OTLPStepDeviceRecord  `json:"records"`
	RawRecords                  []cuptix.ActivityRecord `json:"raw_records,omitempty"`
	KernelSpanNs                uint64                  `json:"kernel_span_ns"`
	StepSpanNs                  uint64                  `json:"step_span_ns"`
	UnionSpanNs                 uint64                  `json:"union_span_ns"`
	WallSpanNs                  uint64                  `json:"wall_span_ns"`
	AttributedDurationNs        uint64                  `json:"attributed_duration_ns"`
	UnattributedDurationNs      uint64                  `json:"unattributed_duration_ns"`
	AttributedLaunches          int                     `json:"attributed_launches"`
	UnattributedLaunches        int                     `json:"unattributed_launches"`
	ExternalCorrelationCoverage float64                 `json:"external_correlation_coverage,omitempty"`
	UnmatchedKernels            []string                `json:"unmatched_kernels,omitempty"`
	Dropped                     uint64                  `json:"dropped"`
	Valid                       *bool                   `json:"-"`
}

// CheckAccounting verifies that the step summary is non-empty, suffered no
// dropped CUPTI records, and has zero unattributed kernel launches.
func (r *OTLPStepSummary) CheckAccounting(maxGapRatio float64) error {
	if r == nil || len(r.Records) == 0 || r.StepSpanNs == 0 {
		return ErrEmptyOTLPBatch
	}
	if r.Dropped > 0 || r.UnattributedLaunches > 0 || r.UnattributedDurationNs > 0 {
		return errors.New("cudaotlp: step accounting incomplete")
	}
	return nil
}

func coerceStepSummary(src any) (*OTLPStepSummary, error) {
	if src == nil {
		return nil, ErrEmptyOTLPBatch
	}
	switch v := src.(type) {
	case *OTLPStepSummary:
		if v == nil || len(v.Records) == 0 {
			return nil, ErrEmptyOTLPBatch
		}
		return v, nil
	case OTLPStepSummary:
		if len(v.Records) == 0 {
			return nil, ErrEmptyOTLPBatch
		}
		return &v, nil
	case []byte:
		var out OTLPStepSummary
		if err := json.Unmarshal(v, &out); err != nil {
			return nil, fmt.Errorf("cudaotlp: decode step summary: %w", err)
		}
		if len(out.Records) == 0 {
			return nil, ErrEmptyOTLPBatch
		}
		return &out, nil
	}

	rv := reflect.ValueOf(src)
	if rv.Kind() == reflect.Pointer {
		if rv.IsNil() {
			return nil, ErrEmptyOTLPBatch
		}
	}
	var validPtr *bool
	if checker, ok := src.(interface{ CheckAccounting(float64) error }); ok {
		v := checker.CheckAccounting(0.02) == nil
		validPtr = &v
	}
	raw, err := json.Marshal(src)
	if err != nil {
		return nil, fmt.Errorf("cudaotlp: marshal step summary %T: %w", src, err)
	}
	var out OTLPStepSummary
	if err := json.Unmarshal(raw, &out); err != nil {
		return nil, fmt.Errorf("cudaotlp: decode step summary %T: %w", src, err)
	}
	if len(out.Records) == 0 {
		return nil, ErrEmptyOTLPBatch
	}
	out.Valid = validPtr
	return &out, nil
}

// StepSummarySpans converts an in-process StepSummary (*cudaprof.StepSummary or
// *StepSummary, including per-step, per-op, and per-node CUDA Graph records)
// into an OTLP trace span slice following why-slower's schema.tsv hierarchy:
//
//   - Root capture span (span_kind="capture")
//   - Child step/prefill spans (span_kind="step" or "prefill") with wall_ms,
//     busy_ms, idle_ms, graph_replay, op_gemm_ms, and op_<op>_ms attributes
//   - Child kernel/memcpy spans (span_kind="kernel") with launch_mode
//     ("graph" or "eager"), graph_id, graph_node_id, grid, block, threads,
//     duration_us, and roofline/counter attributes
//   - Optional NVTX range spans and GPU telemetry span with gpu_sample events
func StepSummarySpans(summary any, opts CaptureOptions) ([]Span, error) {
	coerced, err := coerceStepSummary(summary)
	if err != nil {
		return nil, err
	}
	pass := opts.Pass
	if pass == "" {
		pass = PassTiming
	}
	engine := opts.Engine
	if engine == "" {
		engine = opts.SystemInfo.Engine
	}
	if engine == "" {
		engine = "ours"
	}
	concurrency := opts.Concurrency
	if concurrency <= 0 {
		concurrency = 1
	}
	captureID := opts.CaptureID
	if captureID == "" {
		captureID = fmt.Sprintf("%s-c%d-%s", engine, concurrency, pass)
	}
	traceID := opts.TraceID
	if traceID == "" {
		traceID = DeterministicTraceID(captureID)
	}
	rootID := DeterministicSpanID(captureID, "root")

	applyOffset := func(ts uint64) uint64 {
		if opts.WallClockOff == 0 {
			return ts
		}
		if opts.WallClockOff > 0 {
			return ts + uint64(opts.WallClockOff)
		}
		sub := uint64(-opts.WallClockOff)
		if sub >= ts {
			return 0
		}
		return ts - sub
	}

	baseAttrs := func(kind string) map[string]any {
		return map[string]any{
			"pass":        pass,
			"span_kind":   kind,
			"engine":      engine,
			"concurrency": concurrency,
			"capture_id":  captureID,
		}
	}

	type stepGroup struct {
		name    string
		records []OTLPStepDeviceRecord
	}
	var steps []stepGroup
	stepIdxByName := make(map[string]int)
	var minStart, maxEnd uint64
	var totalKernels int

	for _, rec := range coerced.Records {
		if rec.Record.End < rec.Record.Start {
			return nil, fmt.Errorf("%w: record %q end %d < start %d",
				ErrInvertedStageSpan, stepRecordName(rec.Record), rec.Record.End, rec.Record.Start)
		}
		s := applyOffset(rec.Record.Start)
		e := applyOffset(rec.Record.End)
		if e == 0 && rec.DurationNs > 0 {
			e = s + rec.DurationNs
		}
		if minStart == 0 || s < minStart {
			minStart = s
		}
		if e > maxEnd {
			maxEnd = e
		}
		if rec.Record.Kind == cupti.ActivityKindConcurrentKernel || rec.Record.Kind == cupti.ActivityKindKernel {
			totalKernels++
		}
		stepKey := rec.Step
		if stepKey == "" {
			stepKey = "step_0"
		}
		idx, ok := stepIdxByName[stepKey]
		if !ok {
			idx = len(steps)
			stepIdxByName[stepKey] = idx
			steps = append(steps, stepGroup{name: stepKey})
		}
		steps[idx].records = append(steps[idx].records, rec)
	}

	var spans []Span
	var stepWallSumMs, stepBusySumMs, stepIdleSumMs, opsSumMs float64
	var decodeSteps, minKernelsPerStep, keptKernelSpans, countersJoined int
	var matchedKernelsTotal int
	var unmatchedKernelNames []string

	cal, hasCal, calErr := coerceClockCalibration(opts.Calibration)
	if calErr != nil {
		return nil, calErr
	}

	for idx, sg := range steps {
		var sStart, sEnd uint64
		var ivs []timeInterval
		opNs := make(map[string]uint64)
		var stepKernels, stepMatchedKernels int
		var graphReplay bool

		for _, rec := range sg.records {
			rs := applyOffset(rec.Record.Start)
			re := applyOffset(rec.Record.End)
			if re == 0 && rec.DurationNs > 0 {
				re = rs + rec.DurationNs
			}
			if sStart == 0 || rs < sStart {
				sStart = rs
			}
			if re > sEnd {
				sEnd = re
			}
			dur := re - rs
			if dur > 0 {
				ivs = append(ivs, timeInterval{s: rs, e: re})
			}
			if rec.Record.Kind == cupti.ActivityKindConcurrentKernel || rec.Record.Kind == cupti.ActivityKindKernel {
				stepKernels++
				if rec.ExternalID != 0 && (rec.Step != "" || rec.Op != "") {
					stepMatchedKernels++
					matchedKernelsTotal++
				} else {
					unmatchedKernelNames = append(unmatchedKernelNames, stepRecordName(rec.Record))
				}
				if rec.Record.GraphID != 0 || rec.Record.GraphNodeID != 0 {
					graphReplay = true
				}
			}
			opKey := normalizeOpName(rec.Op, sg.name)
			opNs[opKey] += dur
		}

		busyNs := unionDurationNs(ivs)
		wallNs := sEnd - sStart
		var idleNs uint64
		if wallNs > busyNs {
			idleNs = wallNs - busyNs
		}
		wallMs := float64(wallNs) / 1e6
		busyMs := float64(busyNs) / 1e6
		idleMs := float64(idleNs) / 1e6

		phase := "decode"
		spanKind := SpanKindStep
		spanName := "decode_step"
		if strings.Contains(strings.ToLower(sg.name), "prefill") {
			phase = "prefill"
			spanKind = SpanKindPrefill
			spanName = "prefill"
		} else {
			decodeSteps++
			stepWallSumMs += wallMs
			stepBusySumMs += busyMs
			stepIdleSumMs += idleMs
			if minKernelsPerStep == 0 || stepKernels < minKernelsPerStep {
				minKernelsPerStep = stepKernels
			}
		}

		keepKernels, sampleRate := true, 1
		if opts.SampleKernels {
			keepKernels, sampleRate = KernelsSampleRate(idx)
		}

		sAttrs := baseAttrs(spanKind)
		sAttrs["step_index"] = idx
		sAttrs["phase"] = phase
		sAttrs["wall_ms"] = wallMs
		sAttrs["busy_ms"] = busyMs
		sAttrs["idle_ms"] = idleMs
		sAttrs["kernels"] = stepKernels
		if stepKernels > 0 {
			sAttrs["external_correlation_coverage"] = float64(stepMatchedKernels) / float64(stepKernels)
		}
		if hasCal {
			sAttrs["uncertainty_ns"] = int64(cal.UncertaintyNs)
			sAttrs["clock.offset_ns"] = cal.effectiveOffsetNs()
		}
		sAttrs["batch"] = concurrency
		sAttrs["graph_replay"] = graphReplay
		sAttrs["SampleRate"] = 1
		sAttrs["kernels_sampled"] = keepKernels

		var gemmNs, stepOpsNs uint64
		for op, ns := range opNs {
			opMs := float64(ns) / 1e6
			sAttrs["op_"+op+"_ms"] = opMs
			if strings.HasPrefix(op, "gemm_") || op == "lm_head" {
				gemmNs += ns
			}
			stepOpsNs += ns
		}
		sAttrs["op_gemm_ms"] = float64(gemmNs) / 1e6
		if phase == "decode" {
			opsSumMs += float64(stepOpsNs) / 1e6
		}

		stepSpanID := DeterministicSpanID(captureID, "step", strconv.Itoa(idx))
		spans = append(spans, Span{
			TraceID:  traceID,
			SpanID:   stepSpanID,
			ParentID: rootID,
			Name:     spanName,
			Start:    sStart,
			End:      sEnd,
			Attrs:    sAttrs,
		})

		if !keepKernels {
			continue
		}

		for j, rec := range sg.records {
			kSpan, joined, err := buildKernelSpan(traceID, stepSpanID, captureID, idx, j, phase, sampleRate, rec, applyOffset, baseAttrs, opts)
			if err != nil {
				return nil, err
			}
			if joined {
				countersJoined++
			}
			spans = append(spans, kSpan)
			keptKernelSpans++
		}
	}

	// Include any NVTX marker spans from RawRecords under root.
	for i, raw := range coerced.RawRecords {
		if raw.Kind != cupti.ActivityKindMarker {
			continue
		}
		if raw.End < raw.Start {
			return nil, fmt.Errorf("%w: nvtx marker %q end %d < start %d", ErrInvertedStageSpan, raw.Name, raw.End, raw.Start)
		}
		ms := applyOffset(raw.Start)
		me := applyOffset(raw.End)
		name := raw.Name
		if name == "" {
			name = "nvtx_range"
		}
		attrs := baseAttrs(SpanKindNVTX)
		if raw.Source != "" {
			attrs["nvtx_domain"] = raw.Source
		}
		spans = append(spans, Span{
			TraceID:  traceID,
			SpanID:   DeterministicSpanID(captureID, "nvtx", strconv.Itoa(i)),
			ParentID: rootID,
			Name:     name,
			Start:    ms,
			End:      me,
			Attrs:    attrs,
		})
	}

	// Build root capture span matching schema.tsv.
	rootAttrs := baseAttrs(SpanKindCapture)
	opts.SystemInfo.applyToCaptureAttrs(rootAttrs)
	if opts.CaptureMethod != "" {
		rootAttrs["capture_method"] = opts.CaptureMethod
	} else {
		rootAttrs["capture_method"] = "in-process StepProfiler"
	}
	hasGraphNodes := false
	for _, rec := range coerced.Records {
		if rec.Record.GraphNodeID != 0 {
			hasGraphNodes = true
			break
		}
	}
	if hasGraphNodes {
		rootAttrs["graph_trace_mode"] = "node"
	}
	rootAttrs["contended"] = false
	rootAttrs["capture_complete"] = coerced.Dropped == 0
	rootAttrs["dropped_records"] = int(coerced.Dropped)
	rootAttrs["kernels_total"] = totalKernels
	rootAttrs["steps_total"] = len(steps)
	rootAttrs["decode_steps"] = decodeSteps
	rootAttrs["kernels_per_step_min"] = minKernelsPerStep
	if len(steps) > 0 {
		rootAttrs["kernels_per_step_mean"] = float64(totalKernels) / float64(len(steps))
	}
	rootAttrs["wall_ms"] = float64(maxEnd-minStart) / 1e6
	if decodeSteps > 0 {
		n := float64(decodeSteps)
		meanWall := stepWallSumMs / n
		meanBusy := stepBusySumMs / n
		meanIdle := stepIdleSumMs / n
		meanOps := opsSumMs / n
		rootAttrs["step_wall_ms_mean"] = meanWall
		rootAttrs["step_busy_ms_mean"] = meanBusy
		rootAttrs["step_idle_ms_mean"] = meanIdle
		rootAttrs["ops_sum_ms"] = meanOps
		rootAttrs["busy_ms"] = meanBusy
		if meanBusy > 0 {
			rootAttrs["ops_sum_check_pct"] = 100 * (meanOps - meanBusy) / meanBusy
		}
		if meanWall > 0 {
			rootAttrs["wall_check_pct"] = 100 * (meanBusy + meanIdle - meanWall) / meanWall
		}
	}
	if coerced.StepSpanNs > 0 {
		rootAttrs["unmatched_pct"] = 100 * float64(coerced.UnattributedDurationNs) / float64(coerced.StepSpanNs)
	}
	if totalKernels > 0 {
		cov := float64(matchedKernelsTotal) / float64(totalKernels)
		if coerced.ExternalCorrelationCoverage > 0 {
			cov = coerced.ExternalCorrelationCoverage
		}
		rootAttrs["external_correlation_coverage"] = cov
	}
	unmatched := coerced.UnmatchedKernels
	if len(unmatched) == 0 {
		unmatched = unmatchedKernelNames
	}
	if len(unmatched) > 0 {
		rootAttrs["unmatched_kernels"] = strings.Join(unmatched, ",")
	}
	if hasCal {
		cal.applyToAttrs(rootAttrs)
	}
	rootAttrs["kernel_spans"] = keptKernelSpans
	rootAttrs["counters_joined_spans"] = countersJoined
	if coerced.Valid != nil {
		rootAttrs["valid"] = *coerced.Valid
	} else {
		rootAttrs["valid"] = coerced.CheckAccounting(0.02) == nil
	}

	if len(opts.GPUSamples) > 0 {
		gpuSpan, err := buildGPUSpan(traceID, rootID, captureID, engine, concurrency, opts.GPUSamples)
		if err != nil {
			return nil, err
		}
		spans = append(spans, gpuSpan)
	}

	rootSpan := Span{
		TraceID:  traceID,
		SpanID:   rootID,
		ParentID: "",
		Name:     fmt.Sprintf("capture %s c%d %s", engine, concurrency, pass),
		Start:    minStart,
		End:      maxEnd,
		Attrs:    rootAttrs,
	}
	// Root span first so any prefix slice retains the trace root (matching spans.py).
	out := make([]Span, 0, 1+len(spans))
	out = append(out, rootSpan)
	out = append(out, spans...)
	return out, nil
}

// ActivitySpans converts raw [cuptiactivity.Record] slices into an OTLP trace
// span slice using [StepSummarySpans].
func ActivitySpans(records []cuptix.ActivityRecord, labels map[uint64]map[string]string, opts CaptureOptions) ([]Span, error) {
	if len(records) == 0 {
		return nil, ErrEmptyOTLPBatch
	}
	extByCorr := make(map[uint32]uint64)
	for _, r := range records {
		if r.End < r.Start {
			return nil, fmt.Errorf("%w: activity record %q end %d < start %d", ErrInvertedStageSpan, r.Name, r.End, r.Start)
		}
		if r.Kind == cupti.ActivityKindExternalCorrelation && r.CorrelationID != 0 {
			extByCorr[r.CorrelationID] = r.ExternalID
		}
	}
	summary := &OTLPStepSummary{
		RawRecords: append([]cuptix.ActivityRecord(nil), records...),
	}
	for _, r := range records {
		switch r.Kind {
		case cupti.ActivityKindConcurrentKernel, cupti.ActivityKindKernel, cupti.ActivityKindMemcpy, cupti.ActivityKindMemset:
		default:
			continue
		}
		dur := r.End - r.Start
		extID := extByCorr[r.CorrelationID]
		var stepName, opName string
		var recLabels map[string]string
		if labels != nil {
			if m, ok := labels[extID]; ok {
				recLabels = m
				stepName = m["step"]
				opName = m["op"]
			}
		}
		summary.Records = append(summary.Records, OTLPStepDeviceRecord{
			Record:     r,
			ExternalID: extID,
			Op:         opName,
			Step:       stepName,
			Labels:     recLabels,
			DurationNs: dur,
		})
		summary.StepSpanNs += dur
		if r.Kind == cupti.ActivityKindConcurrentKernel || r.Kind == cupti.ActivityKindKernel {
			summary.KernelSpanNs += dur
		}
		if opName != "" {
			summary.AttributedDurationNs += dur
			summary.AttributedLaunches++
		} else {
			summary.UnattributedDurationNs += dur
			summary.UnattributedLaunches++
		}
	}
	if len(summary.Records) == 0 {
		return nil, ErrEmptyOTLPBatch
	}
	return StepSummarySpans(summary, opts)
}

func buildKernelSpan(
	traceID, stepSpanID, captureID string,
	stepIdx, kernIdx int,
	phase string,
	sampleRate int,
	rec OTLPStepDeviceRecord, applyOffset func(uint64) uint64,
	baseAttrs func(string) map[string]any,
	opts CaptureOptions,
) (Span, bool, error) {
	r := rec.Record
	if r.End < r.Start {
		return Span{}, false, fmt.Errorf("%w: kernel %q end %d < start %d", ErrInvertedStageSpan, r.Name, r.End, r.Start)
	}
	ks := applyOffset(r.Start)
	ke := applyOffset(r.End)
	if ke == 0 && rec.DurationNs > 0 {
		ke = ks + rec.DurationNs
	}
	durNs := ke - ks
	durUs := float64(durNs) / 1e3

	kName := stepRecordName(r)
	op := normalizeOpName(rec.Op, phase)
	gx, gy, gz := max(int(r.Grid[0]), 1), max(int(r.Grid[1]), 1), max(int(r.Grid[2]), 1)
	bx, by, bz := max(int(r.Block[0]), 1), max(int(r.Block[1]), 1), max(int(r.Block[2]), 1)
	gridStr := fmt.Sprintf("%d,%d,%d", gx, gy, gz)
	blockStr := fmt.Sprintf("%d,%d,%d", bx, by, bz)
	launchMode := "eager"
	if r.GraphID != 0 || r.GraphNodeID != 0 {
		launchMode = "graph"
	}

	ka := baseAttrs(SpanKindKernel)
	ka["kernel_name"] = kName
	if r.Name != "" {
		ka["name_mangled"] = r.Name
	}
	ka["op"] = op
	ka["grid"] = gridStr
	ka["block"] = blockStr
	ka["grid_x"] = gx
	ka["duration_us"] = durUs
	ka["duration_ns"] = int64(durNs)
	ka["stream"] = int(r.StreamID)
	ka["graph_id"] = int(r.GraphID)
	ka["graph_node_id"] = int64(r.GraphNodeID)
	ka["launch_mode"] = launchMode
	ka["correlation_id"] = int(r.CorrelationID)
	if rec.ExternalID != 0 {
		ka["external_id"] = int64(rec.ExternalID)
	}
	ka["SampleRate"] = sampleRate
	ka["step_index"] = stepIdx
	ka["phase"] = phase

	isKernel := r.Kind == cupti.ActivityKindConcurrentKernel || r.Kind == cupti.ActivityKindKernel
	if isKernel {
		ka["threads"] = gx * gy * gz * bx * by * bz
		ka["registers_per_thread"] = int(r.RegistersPerThread)
		ka["dynamic_shared_bytes"] = int(r.DynamicSharedMemory)
		ka["static_shared_bytes"] = int(r.StaticSharedMemory)
	} else if r.Bytes > 0 {
		ka["bytes"] = int64(r.Bytes)
		ka["bytes_source"] = "activity"
	}

	var joined bool
	var c KernelCounters
	if opts.Counters != nil {
		if v, ok := opts.Counters[kName+"|"+gridStr]; ok {
			c, joined = v, true
		} else if v, ok := opts.Counters[kName]; ok {
			c, joined = v, true
		}
	}

	var byts, flops int64
	if c.ShapeBytes > 0 {
		byts = c.ShapeBytes
		ka["bytes_source"] = "shape"
	}
	if c.Flops > 0 {
		flops = c.Flops
	}
	if joined {
		ka["counters_joined"] = true
		ka["counters_join"] = "kernel_name+grid"
		if c.DRAMReadBytes != nil {
			ka["dram_read_bytes"] = *c.DRAMReadBytes
		}
		if c.DRAMWriteBytes != nil {
			ka["dram_write_bytes"] = *c.DRAMWriteBytes
		}
		if c.DRAMReadBytes != nil && c.DRAMWriteBytes != nil {
			byts = *c.DRAMReadBytes + *c.DRAMWriteBytes
			ka["bytes_source"] = "counters"
			ka["dram_bytes_counted"] = byts
		}
		if c.L2HitRatePct != nil {
			ka["l2_hit_rate_pct"] = *c.L2HitRatePct
		}
		if c.SMThroughputPct != nil {
			ka["sm_throughput_pct"] = *c.SMThroughputPct
		}
		if c.DRAMThroughputPct != nil {
			ka["dram_throughput_pct"] = *c.DRAMThroughputPct
		}
		if c.AchievedOccupancyPct != nil {
			ka["achieved_occupancy_pct"] = *c.AchievedOccupancyPct
		}
		if c.WarpsActiveAvg != nil {
			ka["warps_active_avg"] = *c.WarpsActiveAvg
		}
		if c.TensorPipePct != nil {
			ka["tensor_pipe_pct"] = *c.TensorPipePct
		}
		if c.NCUDurationUs != nil {
			ka["ncu_duration_us"] = *c.NCUDurationUs
		}
		if c.NCUID != nil {
			ka["ncu_id"] = *c.NCUID
		}
		if c.CacheControl != "" {
			ka["cache_control"] = c.CacheControl
		}
		if c.ClockControl != "" {
			ka["clock_control"] = c.ClockControl
		}
		if c.PCSampling {
			ka["pc_sampling"] = true
			if c.PCSamplingSource != "" {
				ka["pc_sampling_source"] = c.PCSamplingSource
			}
			ka["samples"] = c.Samples
			ka["sass_available"] = c.SASSAvailable
			for reason, pct := range c.StallPct {
				key := reason
				if !strings.HasPrefix(key, "stall_") {
					key = "stall_" + key
				}
				if !strings.HasSuffix(key, "_pct") {
					key += "_pct"
				}
				ka[key] = pct
			}
		}
	}

	// The ceilings are the device's, from SystemInfo. Without one the
	// percentage against it and the bound are left out and the span says
	// the ceiling is unknown; no other device's ceiling stands in.
	ceilGBps := opts.SystemInfo.CeilingDRAMGBps
	ceilTFLOPS := opts.SystemInfo.CeilingBF16TFLOPS
	if byts > 0 && durNs > 0 {
		gbps := float64(byts) / float64(durNs)
		ka["bytes"] = byts
		ka["achieved_gbps"] = gbps
		if ceilGBps > 0 {
			ka["pct_mem_ceiling"] = 100 * gbps / ceilGBps
		} else {
			ka["roofline.memory_ceiling_provenance"] = "unknown"
		}
	}
	if flops > 0 && durNs > 0 {
		tflops := float64(flops) / float64(durNs) / 1e3
		ka["flops"] = flops
		ka["achieved_tflops"] = tflops
		if ceilTFLOPS > 0 {
			ka["pct_compute_ceiling"] = 100 * tflops / ceilTFLOPS
		} else {
			ka["roofline.compute_ceiling_provenance"] = "unknown"
		}
	}
	if flops > 0 && byts > 0 {
		ai := float64(flops) / float64(byts)
		ka["arith_intensity"] = ai
		if ceilGBps > 0 && ceilTFLOPS > 0 {
			if ai >= ceilTFLOPS*1e3/ceilGBps {
				ka["bound"] = "compute"
			} else {
				ka["bound"] = "memory"
			}
		}
	}

	var events []Event
	if opts.SASSHotspots != nil {
		for idx, hs := range opts.SASSHotspots[kName] {
			evTime := hs.TimeNs
			if evTime == 0 {
				evTime = ks + uint64(idx)
			}
			evOp := hs.Op
			if evOp == "" {
				evOp = op
			}
			events = append(events, Event{
				Time: evTime,
				Name: "sass_hot",
				Attrs: map[string]any{
					"pass":             ka["pass"],
					"engine":           ka["engine"],
					"concurrency":      ka["concurrency"],
					"capture_id":       captureID,
					"kernel_name":      kName,
					"op":               evOp,
					"pc_offset":        hs.PCOffset,
					"sass":             hs.SASS,
					"stall_reason":     hs.StallReason,
					"samples":          hs.Samples,
					"sample_share_pct": hs.SampleSharePct,
				},
			})
		}
	}

	return Span{
		TraceID:  traceID,
		SpanID:   DeterministicSpanID(captureID, "k", strconv.Itoa(stepIdx), strconv.Itoa(kernIdx)),
		ParentID: stepSpanID,
		Name:     kName,
		Start:    ks,
		End:      ke,
		Attrs:    ka,
		Events:   events,
	}, joined, nil
}

func buildGPUSpan(traceID, rootID, captureID, engine string, concurrency int, samples []GPUSample) (Span, error) {
	var minClock, sumClock int
	var sumPower float64
	var throttled int
	var minTime, maxTime uint64
	events := make([]Event, 0, len(samples))

	for i, s := range samples {
		if i == 0 || s.TimeNs < minTime {
			minTime = s.TimeNs
		}
		if s.TimeNs > maxTime {
			maxTime = s.TimeNs
		}
		if i == 0 || s.SMClockMHz < minClock {
			minClock = s.SMClockMHz
		}
		sumClock += s.SMClockMHz
		sumPower += s.PowerW
		reasons := s.ClocksEventReasons
		if reasons == "" {
			reasons = "none"
		}
		if reasons != "none" && reasons != "gpu_idle" {
			throttled++
		}
		events = append(events, Event{
			Time: s.TimeNs,
			Name: "gpu_sample",
			Attrs: map[string]any{
				"pass":                      PassTelemetry,
				"engine":                    engine,
				"concurrency":               concurrency,
				"sm_clock_mhz":              s.SMClockMHz,
				"mem_clock_mhz":             s.MemClockMHz,
				"power_w":                   s.PowerW,
				"temperature_c":             s.TemperatureC,
				"clocks_event_reasons":      reasons,
				"clocks_event_reasons_mask": s.ClocksEventReasonsMask,
				"gpu_util_pct":              s.GPUUtilPct,
				"mem_util_pct":              s.MemUtilPct,
			},
		})
	}
	n := len(samples)
	periodMs := 10.0
	if n > 1 && maxTime > minTime {
		periodMs = float64(maxTime-minTime) / 1e6 / float64(n-1)
	}
	return Span{
		TraceID:  traceID,
		SpanID:   DeterministicSpanID(captureID, "gpu"),
		ParentID: rootID,
		Name:     "gpu",
		Start:    minTime,
		End:      maxTime,
		Attrs: map[string]any{
			"pass":              PassTelemetry,
			"span_kind":         SpanKindGPU,
			"engine":            engine,
			"concurrency":       concurrency,
			"capture_id":        captureID,
			"sample_period_ms":  periodMs,
			"samples":           n,
			"sm_clock_mhz_min":  minClock,
			"sm_clock_mhz_mean": float64(sumClock) / float64(n),
			"power_w_mean":      sumPower / float64(n),
			"throttled_pct":     100 * float64(throttled) / float64(n),
		},
		Events: events,
	}, nil
}

func stepRecordName(r cuptix.ActivityRecord) string {
	name := strings.TrimSpace(r.DisplayName)
	if name == "" {
		name = strings.TrimSpace(r.Name)
	}
	if idx := strings.IndexByte(name, '('); idx > 0 {
		name = strings.TrimSpace(name[:idx])
	}
	if name != "" {
		return name
	}
	switch r.Kind {
	case cupti.ActivityKindMemcpy:
		return "memcpy"
	case cupti.ActivityKindMemset:
		return "memset"
	default:
		return "kernel"
	}
}

func normalizeOpName(op, phase string) string {
	op = strings.TrimSpace(op)
	switch op {
	case "":
		return "other"
	case "lm_head":
		return "gemm_lm_head"
	case "memcpy/memset":
		return "memcpy"
	}
	if strings.HasPrefix(op, "attention_") || op == "attention" {
		if strings.Contains(strings.ToLower(phase), "prefill") {
			return "attention_prefill"
		}
		return "attention_decode"
	}
	return op
}

type timeInterval struct{ s, e uint64 }

func unionDurationNs(ivs []timeInterval) uint64 {
	if len(ivs) == 0 {
		return 0
	}
	ps := make([]timeInterval, len(ivs))
	copy(ps, ivs)
	sort.Slice(ps, func(i, j int) bool {
		if ps[i].s != ps[j].s {
			return ps[i].s < ps[j].s
		}
		return ps[i].e < ps[j].e
	})
	curS, curE := ps[0].s, ps[0].e
	var total uint64
	for _, p := range ps[1:] {
		if p.s <= curE {
			if p.e > curE {
				curE = p.e
			}
			continue
		}
		total += curE - curS
		curS, curE = p.s, p.e
	}
	total += curE - curS
	return total
}

// EncodeRequest encodes spans as a binary OTLP/HTTP ExportTraceServiceRequest
// with service.name=service and scope="why-slower/otlpsend".
func EncodeRequest(service string, spans []Span) ([]byte, error) {
	return otlp.EncodeRequest(service, spans)
}

// MarshalTraces encodes spans as a binary OTLP/HTTP ExportTraceServiceRequest.
func MarshalTraces(spans []Span, opts *EncodeOptions) ([]byte, error) {
	return otlp.MarshalTraces(spans, opts)
}

// MarshalTracesJSON encodes spans in the OTLP/JSON ExportTraceServiceRequest
// representation.
func MarshalTracesJSON(spans []Span, opts *EncodeOptions) ([]byte, error) {
	return otlp.MarshalTracesJSON(spans, opts)
}

// WriteTraces encodes spans as a binary OTLP/HTTP ExportTraceServiceRequest
// and writes the protobuf payload to w.
func WriteTraces(w io.Writer, spans []Span, opts *EncodeOptions) error {
	return otlp.WriteTraces(w, spans, opts)
}

// WriteTracesJSON encodes spans in the OTLP/JSON ExportTraceServiceRequest
// representation and writes the JSON payload to w.
func WriteTracesJSON(w io.Writer, spans []Span, opts *EncodeOptions) error {
	return otlp.WriteTracesJSON(w, spans, opts)
}

// DecodeExportResponse parses an OTLP ExportTraceServiceResponse protobuf.
func DecodeExportResponse(b []byte) (rejected int, msg string, err error) {
	return otlp.DecodeExportResponse(b)
}

func decodeID(s string, n int) ([]byte, error) {
	b, err := hex.DecodeString(s)
	if err != nil {
		return nil, err
	}
	if len(b) != n || bytes.Equal(b, make([]byte, n)) {
		return nil, fmt.Errorf("want %d nonzero bytes, have %q", n, s)
	}
	return b, nil
}

func checkAttrs(m map[string]any) error {
	for k, v := range m {
		if v == nil {
			continue
		}
		switch v := v.(type) {
		case string, bool, int, int8, int16, int32, int64, uint, uint8, uint16, uint32, uint64:
		case float32:
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				return fmt.Errorf("attribute %s: non-finite float %v", k, v)
			}
		case float64:
			if math.IsNaN(v) || math.IsInf(v, 0) {
				return fmt.Errorf("attribute %s: non-finite float %v", k, v)
			}
		case json.Number:
			f, err := v.Float64()
			if err != nil {
				return fmt.Errorf("attribute %s: %w", k, err)
			}
			if math.IsNaN(f) || math.IsInf(f, 0) {
				return fmt.Errorf("attribute %s: non-finite number %v", k, v)
			}
		default:
			return fmt.Errorf("attribute %s: unsupported value %T", k, v)
		}
	}
	return nil
}
