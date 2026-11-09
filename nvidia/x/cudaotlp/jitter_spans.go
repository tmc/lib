package cudaotlp

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"reflect"
	"strconv"
	"strings"
)

// Span kinds for ABBA replay jitter and IKET instrumentation overhead reports.
const (
	SpanKindABBAJitterComparison = "abba_jitter_comparison"
	SpanKindABBARegionJitter     = "abba_region_jitter"
	SpanKindIKETOverheadABBA     = "iket_overhead_abba"
)

// SignificanceAlpha is the two-sided binomial sign-test threshold (p < 0.05)
// used to set the "statistically_significant" attribute on ABBA spans.
const SignificanceAlpha = 0.05

// RegionJitterStats summarizes device-span duration median, interquartile range
// (IQR = Q75 - Q25), and paired ABBA sign-test statistics for one named IKET
// region across arms A and B (matching nvidia/x/cudagraph.RegionJitterStats).
type RegionJitterStats struct {
	Region               string  `json:"region"`
	RegionID             int     `json:"region_id,omitempty"`
	CountA               int     `json:"count_a"`
	CountB               int     `json:"count_b"`
	MedianANs            float64 `json:"median_a_ns"`
	IQRANs               float64 `json:"iqr_a_ns"`
	MedianBNs            float64 `json:"median_b_ns"`
	IQRBNs               float64 `json:"iqr_b_ns"`
	MedianDeltaNs        float64 `json:"median_delta_ns"`
	IQRRatio             float64 `json:"iqr_ratio"`
	SignWinsA            int     `json:"sign_wins_a"`
	SignWinsB            int     `json:"sign_wins_b"`
	SignTies             int     `json:"sign_ties"`
	SignTestPValue       float64 `json:"sign_test_p_value"`
	DriftSlopeNsPerTrial float64 `json:"drift_slope_ns_per_trial,omitempty"`
}

// ReplayJitterReport summarizes a counterbalanced ABBA replay jitter comparison
// across IKET stage regions (matching nvidia/x/cudagraph.ReplayJitterReport).
type ReplayJitterReport struct {
	Pairs    int                 `json:"pairs"`
	Schedule []string            `json:"schedule,omitempty"`
	Regions  []RegionJitterStats `json:"regions"`
}

// ReplayJitterOptions configures OTLP span synthesis for [ReplayJitterSpans]
// and [BuildReplayJitterSpans].
type ReplayJitterOptions struct {
	LabelA      string         `json:"label_a,omitempty"`
	LabelB      string         `json:"label_b,omitempty"`
	StartNs     uint64         `json:"start_ns,omitempty"`
	EndNs       uint64         `json:"end_ns,omitempty"`
	Pass        string         `json:"pass,omitempty"`
	Engine      string         `json:"engine,omitempty"`
	Concurrency int            `json:"concurrency,omitempty"`
	CaptureID   string         `json:"capture_id,omitempty"`
	ExtraAttrs  map[string]any `json:"extra_attrs,omitempty"`
}

// OverheadSummary summarizes ABBA-ordered traced vs. untraced device
// %globaltimer makespans across N blocks (matching
// nvidia/x/cudaprofile/iket.OverheadSummary).
type OverheadSummary struct {
	Pairs            int     `json:"pairs"`
	MedianUntracedNs float64 `json:"median_untraced_ns"`
	MedianTracedNs   float64 `json:"median_traced_ns"`
	MedianDeltaNs    float64 `json:"median_delta_ns"`
	OverheadPct      float64 `json:"overhead_pct"`
	TracedSlower     int     `json:"traced_slower"`
	TracedFaster     int     `json:"traced_faster"`
	Ties             int     `json:"ties"`
	SignPValue       float64 `json:"sign_p_value"`
}

// OverheadReport combines an ABBA traced-vs-untraced makespan summary with an
// optional untraced-vs-untraced A/A noise-floor control (matching
// nvidia/x/cudaprofile/iket.OverheadReport).
type OverheadReport struct {
	OverheadSummary
	ControlPairs      int     `json:"control_pairs"`
	NoiseFloorDeltaNs float64 `json:"noise_floor_delta_ns"`
	NoiseFloorPct     float64 `json:"noise_floor_pct"`
	ControlSignPValue float64 `json:"control_sign_p_value"`
}

// OverheadOptions configures OTLP span synthesis for [OverheadReportSpan],
// [OverheadReportSpans], and [BuildOverheadReportSpans].
type OverheadOptions struct {
	LabelA      string         `json:"label_a,omitempty"`
	LabelB      string         `json:"label_b,omitempty"`
	StartNs     uint64         `json:"start_ns,omitempty"`
	EndNs       uint64         `json:"end_ns,omitempty"`
	Pass        string         `json:"pass,omitempty"`
	Engine      string         `json:"engine,omitempty"`
	Concurrency int            `json:"concurrency,omitempty"`
	CaptureID   string         `json:"capture_id,omitempty"`
	ExtraAttrs  map[string]any `json:"extra_attrs,omitempty"`
}

// CoerceReplayJitterReport converts a replay jitter report (*ReplayJitterReport,
// ReplayJitterReport, *cudagraph.ReplayJitterReport, cudagraph.ReplayJitterReport,
// []byte JSON, or io.Reader) into a validated [*ReplayJitterReport].
//
// It fails closed with [ErrEmptyOTLPBatch] when the report is nil or has no
// pairs or regions, and with [ErrInvertedStageSpan] when any region has a
// negative duration or IQR.
func CoerceReplayJitterReport(src any) (*ReplayJitterReport, error) {
	if src == nil {
		return nil, fmt.Errorf("%w: nil replay jitter report", ErrEmptyOTLPBatch)
	}
	switch v := src.(type) {
	case *ReplayJitterReport:
		if v == nil {
			return nil, fmt.Errorf("%w: nil *ReplayJitterReport", ErrEmptyOTLPBatch)
		}
		cp := cloneReplayJitterReport(v)
		if err := validateReplayJitterReport(cp); err != nil {
			return nil, err
		}
		return cp, nil
	case ReplayJitterReport:
		cp := cloneReplayJitterReport(&v)
		if err := validateReplayJitterReport(cp); err != nil {
			return nil, err
		}
		return cp, nil
	case []byte:
		return decodeReplayJitterJSON(v)
	case io.Reader:
		raw, err := io.ReadAll(v)
		if err != nil {
			return nil, fmt.Errorf("cudaotlp: read replay jitter report: %w", err)
		}
		return decodeReplayJitterJSON(raw)
	}

	rv := reflect.ValueOf(src)
	if rv.Kind() == reflect.Pointer {
		if rv.IsNil() {
			return nil, fmt.Errorf("%w: nil replay jitter report pointer", ErrEmptyOTLPBatch)
		}
		rv = rv.Elem()
	}
	if rv.Kind() != reflect.Struct {
		return nil, fmt.Errorf("cudaotlp: unsupported replay jitter report type %T", src)
	}

	rep, ok := coerceReplayJitterReflect(rv)
	if !ok {
		return nil, fmt.Errorf("cudaotlp: unsupported replay jitter report struct %T", src)
	}
	if err := validateReplayJitterReport(rep); err != nil {
		return nil, err
	}
	return rep, nil
}

func cloneReplayJitterReport(in *ReplayJitterReport) *ReplayJitterReport {
	out := &ReplayJitterReport{
		Pairs: in.Pairs,
	}
	if len(in.Schedule) > 0 {
		out.Schedule = append([]string(nil), in.Schedule...)
	}
	if len(in.Regions) > 0 {
		out.Regions = append([]RegionJitterStats(nil), in.Regions...)
	}
	return out
}

func coerceReplayJitterReflect(rv reflect.Value) (*ReplayJitterReport, bool) {
	pairsField := rv.FieldByName("Pairs")
	regionsField := rv.FieldByName("Regions")
	if !pairsField.IsValid() || !regionsField.IsValid() || regionsField.Kind() != reflect.Slice {
		return nil, false
	}
	out := &ReplayJitterReport{
		Pairs: intField(rv, "Pairs"),
	}
	if sf := rv.FieldByName("Schedule"); sf.IsValid() && sf.Kind() == reflect.Slice {
		out.Schedule = make([]string, sf.Len())
		for i := range sf.Len() {
			if el := sf.Index(i); el.Kind() == reflect.String {
				out.Schedule[i] = el.String()
			}
		}
	}
	out.Regions = make([]RegionJitterStats, 0, regionsField.Len())
	for i := range regionsField.Len() {
		el := regionsField.Index(i)
		if el.Kind() == reflect.Pointer {
			if el.IsNil() {
				continue
			}
			el = el.Elem()
		}
		if el.Kind() != reflect.Struct {
			return nil, false
		}
		regionName := stringField(el, "Region")
		if regionName == "" {
			regionName = stringField(el, "RegionName")
		}
		out.Regions = append(out.Regions, RegionJitterStats{
			Region:               regionName,
			RegionID:             intField(el, "RegionID"),
			CountA:               intField(el, "CountA"),
			CountB:               intField(el, "CountB"),
			MedianANs:            floatField(el, "MedianANs"),
			IQRANs:               floatField(el, "IQRANs"),
			MedianBNs:            floatField(el, "MedianBNs"),
			IQRBNs:               floatField(el, "IQRBNs"),
			MedianDeltaNs:        floatField(el, "MedianDeltaNs"),
			IQRRatio:             floatField(el, "IQRRatio"),
			SignWinsA:            intField(el, "SignWinsA"),
			SignWinsB:            intField(el, "SignWinsB"),
			SignTies:             intField(el, "SignTies"),
			SignTestPValue:       floatField(el, "SignTestPValue"),
			DriftSlopeNsPerTrial: floatField(el, "DriftSlopeNsPerTrial"),
		})
	}
	return out, true
}

func decodeReplayJitterJSON(raw []byte) (*ReplayJitterReport, error) {
	var out ReplayJitterReport
	if err := json.Unmarshal(raw, &out); err != nil {
		return nil, fmt.Errorf("cudaotlp: decode replay jitter report: %w", err)
	}
	if err := validateReplayJitterReport(&out); err != nil {
		return nil, err
	}
	return &out, nil
}

func validateReplayJitterReport(rep *ReplayJitterReport) error {
	if rep == nil {
		return fmt.Errorf("%w: nil replay jitter report", ErrEmptyOTLPBatch)
	}
	if rep.Pairs <= 0 && len(rep.Schedule) >= 4 {
		rep.Pairs = len(rep.Schedule) / 2
	}
	if rep.Pairs <= 0 || len(rep.Regions) == 0 {
		return fmt.Errorf("%w: replay jitter report requires pairs > 0 and non-empty regions (got pairs=%d regions=%d)",
			ErrEmptyOTLPBatch, rep.Pairs, len(rep.Regions))
	}
	for i := range rep.Regions {
		r := &rep.Regions[i]
		if r.Region == "" {
			return fmt.Errorf("cudaotlp: replay jitter region[%d] has empty region_name", i)
		}
		for _, f := range []struct {
			name string
			val  float64
		}{
			{"median_a_ns", r.MedianANs},
			{"iqr_a_ns", r.IQRANs},
			{"median_b_ns", r.MedianBNs},
			{"iqr_b_ns", r.IQRBNs},
			{"median_delta_ns", r.MedianDeltaNs},
			{"iqr_ratio", r.IQRRatio},
			{"sign_test_p_value", r.SignTestPValue},
			{"drift_slope_ns_per_trial", r.DriftSlopeNsPerTrial},
		} {
			if math.IsNaN(f.val) || math.IsInf(f.val, 0) {
				return fmt.Errorf("cudaotlp: replay jitter region %q %s: non-finite float %v", r.Region, f.name, f.val)
			}
		}
		if r.MedianANs < 0 || r.IQRANs < 0 || r.MedianBNs < 0 || r.IQRBNs < 0 {
			return fmt.Errorf("%w: replay jitter region %q has negative duration or IQR (median_a=%v iqr_a=%v median_b=%v iqr_b=%v)",
				ErrInvertedStageSpan, r.Region, r.MedianANs, r.IQRANs, r.MedianBNs, r.IQRBNs)
		}
		if r.CountA < 0 || r.CountB < 0 || r.SignWinsA < 0 || r.SignWinsB < 0 || r.SignTies < 0 {
			return fmt.Errorf("cudaotlp: replay jitter region %q has negative count", r.Region)
		}
		if r.SignTestPValue < 0 || r.SignTestPValue > 1 {
			return fmt.Errorf("cudaotlp: replay jitter region %q sign_test_p_value %v out of [0, 1]", r.Region, r.SignTestPValue)
		}
		if r.MedianDeltaNs == 0 && r.MedianANs != r.MedianBNs {
			r.MedianDeltaNs = r.MedianANs - r.MedianBNs
		}
		if r.IQRRatio == 0 && r.IQRANs > 0 && r.IQRBNs > 0 {
			r.IQRRatio = r.IQRANs / r.IQRBNs
		}
		if r.SignTestPValue == 0 && (r.SignWinsA > 0 || r.SignWinsB > 0) {
			r.SignTestPValue = twoSidedBinomSignPValue(r.SignWinsA, r.SignWinsB)
		} else if r.SignTestPValue == 0 && r.SignWinsA == 0 && r.SignWinsB == 0 {
			r.SignTestPValue = 1.0
		}
	}
	return nil
}

// ReplayJitterSpans converts a [ReplayJitterReport] (or
// *cudagraph.ReplayJitterReport) into an OTLP span hierarchy consisting of:
//   - 1 root comparison span (span_kind="abba_jitter_comparison") with
//     attributes trials, label_a, label_b, total_median_a_ns, total_median_b_ns,
//     total_delta_ns, and sign_test_p_value.
//   - N child region spans (span_kind="abba_region_jitter") parented to the root
//     comparison span with attributes region_id, region_name, median_a_ns,
//     iqr_a_ns, median_b_ns, iqr_b_ns, median_delta_ns, iqr_ratio, sign_wins_a,
//     sign_wins_b, sign_test_p_value, and statistically_significant (p < 0.05).
//
// It fails closed with [ErrInvertedStageSpan] if opts specifies EndNs < StartNs
// or any region has a negative duration or IQR, and with [ErrEmptyOTLPBatch] if
// the report is nil or empty.
func ReplayJitterSpans(traceID, parentSpanID string, report any, opts *ReplayJitterOptions) ([]Span, error) {
	if _, err := decodeID(traceID, 16); err != nil {
		return nil, fmt.Errorf("cudaotlp: replay jitter trace_id: %w", err)
	}
	if parentSpanID != "" {
		if _, err := decodeID(parentSpanID, 8); err != nil {
			return nil, fmt.Errorf("cudaotlp: replay jitter parent_span_id: %w", err)
		}
	}
	rep, err := CoerceReplayJitterReport(report)
	if err != nil {
		return nil, err
	}

	labelA := "graph"
	labelB := "eager"
	pass := PassIKET
	engine := "unknown"
	concurrency := 1
	var startBase, explicitEnd uint64
	var captureID string
	if opts != nil {
		if opts.EndNs > 0 && opts.EndNs < opts.StartNs {
			return nil, fmt.Errorf("%w: replay jitter end_ns %d < start_ns %d",
				ErrInvertedStageSpan, opts.EndNs, opts.StartNs)
		}
		if opts.EndNs == 0 && opts.StartNs > 0 {
			startBase = opts.StartNs
		} else {
			startBase = opts.StartNs
			explicitEnd = opts.EndNs
		}
		if opts.LabelA != "" {
			labelA = opts.LabelA
		}
		if opts.LabelB != "" {
			labelB = opts.LabelB
		}
		if opts.Pass != "" {
			pass = opts.Pass
		}
		if opts.Engine != "" {
			engine = opts.Engine
		}
		if opts.Concurrency > 0 {
			concurrency = opts.Concurrency
		}
		captureID = opts.CaptureID
	}

	traceIDLower := strings.ToLower(traceID)
	parentIDLower := strings.ToLower(parentSpanID)
	rootSpanID := DeterministicSpanID(traceIDLower, parentIDLower, SpanKindABBAJitterComparison, labelA, labelB, strconv.Itoa(rep.Pairs))
	if captureID == "" {
		captureID = rootSpanID
	}

	var (
		totalMedianANs float64
		totalMedianBNs float64
		totalWinsA     int
		totalWinsB     int
		totalTies      int
	)
	for _, r := range rep.Regions {
		totalMedianANs += r.MedianANs
		totalMedianBNs += r.MedianBNs
		totalWinsA += r.SignWinsA
		totalWinsB += r.SignWinsB
		totalTies += r.SignTies
	}
	totalDeltaNs := totalMedianANs - totalMedianBNs

	rootPValue := twoSidedBinomSignPValue(totalWinsA, totalWinsB)
	if len(rep.Regions) == 1 {
		rootPValue = rep.Regions[0].SignTestPValue
	} else if totalWinsA == 0 && totalWinsB == 0 {
		minP := 1.0
		for _, r := range rep.Regions {
			if r.SignTestPValue < minP {
				minP = r.SignTestPValue
			}
		}
		rootPValue = minP
	}

	rootStart := startBase
	estTotalDur := uint64(math.Round(max(totalMedianANs, totalMedianBNs, 1)))
	rootEnd := rootStart + estTotalDur
	if explicitEnd > 0 {
		rootEnd = explicitEnd
	}
	if rootEnd < rootStart {
		return nil, fmt.Errorf("%w: replay jitter root end %d < start %d", ErrInvertedStageSpan, rootEnd, rootStart)
	}

	rootAttrs := map[string]any{
		"pass":                      pass,
		"span_kind":                 SpanKindABBAJitterComparison,
		"engine":                    engine,
		"concurrency":               concurrency,
		"capture_id":                captureID,
		"trials":                    rep.Pairs,
		"pairs":                     rep.Pairs,
		"label_a":                   labelA,
		"label_b":                   labelB,
		"total_median_a_ns":         totalMedianANs,
		"total_median_b_ns":         totalMedianBNs,
		"total_delta_ns":            totalDeltaNs,
		"sign_wins_a":               totalWinsA,
		"sign_wins_b":               totalWinsB,
		"sign_ties":                 totalTies,
		"sign_test_p_value":         rootPValue,
		"statistically_significant": rootPValue < SignificanceAlpha,
		"regions_count":             len(rep.Regions),
	}
	if opts != nil {
		for k, v := range opts.ExtraAttrs {
			rootAttrs[k] = v
		}
	}
	if err := checkAttrs(rootAttrs); err != nil {
		return nil, fmt.Errorf("cudaotlp: replay jitter root span: %w", err)
	}

	out := make([]Span, 0, 1+len(rep.Regions))
	out = append(out, Span{
		TraceID:  traceIDLower,
		SpanID:   rootSpanID,
		ParentID: parentIDLower,
		Name:     fmt.Sprintf("abba_jitter_comparison %s vs %s", labelA, labelB),
		Start:    rootStart,
		End:      rootEnd,
		Attrs:    rootAttrs,
	})

	curStart := rootStart
	for i, r := range rep.Regions {
		regionID := r.RegionID
		if regionID == 0 && i > 0 {
			regionID = i
		}
		durNs := uint64(math.Round(max(r.MedianANs, r.MedianBNs, 1)))
		childStart := curStart
		childEnd := childStart + durNs
		if explicitEnd > 0 && childEnd > rootEnd {
			childEnd = rootEnd
			if childStart > childEnd {
				childStart = rootStart
			}
		}
		curStart = childEnd

		sig := r.SignTestPValue < SignificanceAlpha
		childAttrs := map[string]any{
			"pass":                      pass,
			"span_kind":                 SpanKindABBARegionJitter,
			"engine":                    engine,
			"concurrency":               concurrency,
			"capture_id":                captureID,
			"trials":                    rep.Pairs,
			"label_a":                   labelA,
			"label_b":                   labelB,
			"region_id":                 regionID,
			"region_name":               r.Region,
			"count_a":                   r.CountA,
			"count_b":                   r.CountB,
			"median_a_ns":               r.MedianANs,
			"iqr_a_ns":                  r.IQRANs,
			"median_b_ns":               r.MedianBNs,
			"iqr_b_ns":                  r.IQRBNs,
			"median_delta_ns":           r.MedianDeltaNs,
			"iqr_ratio":                 r.IQRRatio,
			"sign_wins_a":               r.SignWinsA,
			"sign_wins_b":               r.SignWinsB,
			"sign_ties":                 r.SignTies,
			"sign_test_p_value":         r.SignTestPValue,
			"statistically_significant": sig,
		}
		if r.DriftSlopeNsPerTrial != 0 {
			childAttrs["drift_slope_ns_per_trial"] = r.DriftSlopeNsPerTrial
		}
		if err := checkAttrs(childAttrs); err != nil {
			return nil, fmt.Errorf("cudaotlp: replay jitter region %q: %w", r.Region, err)
		}

		childSpanID := DeterministicSpanID(rootSpanID, SpanKindABBARegionJitter, strconv.Itoa(regionID), r.Region)
		out = append(out, Span{
			TraceID:  traceIDLower,
			SpanID:   childSpanID,
			ParentID: rootSpanID,
			Name:     r.Region,
			Start:    childStart,
			End:      childEnd,
			Attrs:    childAttrs,
		})
	}
	return out, nil
}

// BuildReplayJitterSpans is an alias for [ReplayJitterSpans].
func BuildReplayJitterSpans(traceID, parentSpanID string, report any, opts *ReplayJitterOptions) ([]Span, error) {
	return ReplayJitterSpans(traceID, parentSpanID, report, opts)
}

// AppendReplayJitterSpans converts report into OTLP spans via [ReplayJitterSpans]
// and appends them to spans.
func AppendReplayJitterSpans(spans []Span, traceID, parentSpanID string, report any, opts *ReplayJitterOptions) ([]Span, error) {
	if traceID == "" && len(spans) > 0 {
		traceID = spans[0].TraceID
	}
	if parentSpanID == "" && len(spans) > 0 {
		parentSpanID = spans[0].SpanID
	}
	built, err := ReplayJitterSpans(traceID, parentSpanID, report, opts)
	if err != nil {
		return nil, err
	}
	return append(spans, built...), nil
}

// CoerceOverheadReport converts an IKET instrumentation overhead report
// (*OverheadReport, OverheadReport, *iket.OverheadReport, iket.OverheadReport,
// *iket.OverheadSummary, iket.OverheadSummary, []byte JSON, or io.Reader) into
// a validated [*OverheadReport].
func CoerceOverheadReport(src any) (*OverheadReport, error) {
	if src == nil {
		return nil, fmt.Errorf("%w: nil overhead report", ErrEmptyOTLPBatch)
	}
	switch v := src.(type) {
	case *OverheadReport:
		if v == nil {
			return nil, fmt.Errorf("%w: nil *OverheadReport", ErrEmptyOTLPBatch)
		}
		cp := *v
		if err := validateOverheadReport(&cp); err != nil {
			return nil, err
		}
		return &cp, nil
	case OverheadReport:
		cp := v
		if err := validateOverheadReport(&cp); err != nil {
			return nil, err
		}
		return &cp, nil
	case *OverheadSummary:
		if v == nil {
			return nil, fmt.Errorf("%w: nil *OverheadSummary", ErrEmptyOTLPBatch)
		}
		cp := OverheadReport{OverheadSummary: *v, ControlSignPValue: 1.0}
		if err := validateOverheadReport(&cp); err != nil {
			return nil, err
		}
		return &cp, nil
	case OverheadSummary:
		cp := OverheadReport{OverheadSummary: v, ControlSignPValue: 1.0}
		if err := validateOverheadReport(&cp); err != nil {
			return nil, err
		}
		return &cp, nil
	case []byte:
		return decodeOverheadJSON(v)
	case io.Reader:
		raw, err := io.ReadAll(v)
		if err != nil {
			return nil, fmt.Errorf("cudaotlp: read overhead report: %w", err)
		}
		return decodeOverheadJSON(raw)
	}

	rv := reflect.ValueOf(src)
	if rv.Kind() == reflect.Pointer {
		if rv.IsNil() {
			return nil, fmt.Errorf("%w: nil overhead report pointer", ErrEmptyOTLPBatch)
		}
		rv = rv.Elem()
	}
	if rv.Kind() != reflect.Struct {
		return nil, fmt.Errorf("cudaotlp: unsupported overhead report type %T", src)
	}

	rep, ok := coerceOverheadReflect(rv)
	if !ok {
		return nil, fmt.Errorf("cudaotlp: unsupported overhead report struct %T", src)
	}
	if err := validateOverheadReport(rep); err != nil {
		return nil, err
	}
	return rep, nil
}

func coerceOverheadReflect(rv reflect.Value) (*OverheadReport, bool) {
	if !rv.FieldByName("Pairs").IsValid() || !rv.FieldByName("MedianUntracedNs").IsValid() || !rv.FieldByName("MedianTracedNs").IsValid() {
		return nil, false
	}
	rep := &OverheadReport{
		OverheadSummary: OverheadSummary{
			Pairs:            intField(rv, "Pairs"),
			MedianUntracedNs: floatField(rv, "MedianUntracedNs"),
			MedianTracedNs:   floatField(rv, "MedianTracedNs"),
			MedianDeltaNs:    floatField(rv, "MedianDeltaNs"),
			OverheadPct:      floatField(rv, "OverheadPct"),
			TracedSlower:     intField(rv, "TracedSlower"),
			TracedFaster:     intField(rv, "TracedFaster"),
			Ties:             intField(rv, "Ties"),
			SignPValue:       floatField(rv, "SignPValue"),
		},
		ControlPairs:      intField(rv, "ControlPairs"),
		NoiseFloorDeltaNs: floatField(rv, "NoiseFloorDeltaNs"),
		NoiseFloorPct:     floatField(rv, "NoiseFloorPct"),
		ControlSignPValue: floatField(rv, "ControlSignPValue"),
	}
	if rep.ControlPairs == 0 && rep.ControlSignPValue == 0 {
		rep.ControlSignPValue = 1.0
	}
	return rep, true
}

func decodeOverheadJSON(raw []byte) (*OverheadReport, error) {
	var out OverheadReport
	if err := json.Unmarshal(raw, &out); err != nil {
		return nil, fmt.Errorf("cudaotlp: decode overhead report: %w", err)
	}
	if out.ControlPairs == 0 && out.ControlSignPValue == 0 {
		out.ControlSignPValue = 1.0
	}
	if err := validateOverheadReport(&out); err != nil {
		return nil, err
	}
	return &out, nil
}

func validateOverheadReport(rep *OverheadReport) error {
	if rep == nil || rep.Pairs <= 0 {
		pairs := 0
		if rep != nil {
			pairs = rep.Pairs
		}
		return fmt.Errorf("%w: overhead report requires pairs > 0 (got %d)", ErrEmptyOTLPBatch, pairs)
	}
	for _, f := range []struct {
		name string
		val  float64
	}{
		{"median_untraced_ns", rep.MedianUntracedNs},
		{"median_traced_ns", rep.MedianTracedNs},
		{"median_delta_ns", rep.MedianDeltaNs},
		{"overhead_pct", rep.OverheadPct},
		{"sign_p_value", rep.SignPValue},
		{"noise_floor_delta_ns", rep.NoiseFloorDeltaNs},
		{"noise_floor_pct", rep.NoiseFloorPct},
		{"control_sign_p_value", rep.ControlSignPValue},
	} {
		if math.IsNaN(f.val) || math.IsInf(f.val, 0) {
			return fmt.Errorf("cudaotlp: overhead report %s: non-finite float %v", f.name, f.val)
		}
	}
	if rep.MedianUntracedNs <= 0 || rep.MedianTracedNs <= 0 {
		return fmt.Errorf("%w: overhead report has non-positive makespan (untraced=%v traced=%v)",
			ErrInvertedStageSpan, rep.MedianUntracedNs, rep.MedianTracedNs)
	}
	if rep.TracedSlower < 0 || rep.TracedFaster < 0 || rep.Ties < 0 || rep.ControlPairs < 0 {
		return fmt.Errorf("cudaotlp: overhead report has negative count")
	}
	if rep.SignPValue < 0 || rep.SignPValue > 1 {
		return fmt.Errorf("cudaotlp: overhead report sign_p_value %v out of [0, 1]", rep.SignPValue)
	}
	if rep.ControlSignPValue < 0 || rep.ControlSignPValue > 1 {
		return fmt.Errorf("cudaotlp: overhead report control_sign_p_value %v out of [0, 1]", rep.ControlSignPValue)
	}
	if rep.MedianDeltaNs == 0 && rep.MedianTracedNs != rep.MedianUntracedNs {
		rep.MedianDeltaNs = rep.MedianTracedNs - rep.MedianUntracedNs
	}
	if rep.OverheadPct == 0 && rep.MedianDeltaNs != 0 && rep.MedianUntracedNs > 0 {
		rep.OverheadPct = (rep.MedianDeltaNs / rep.MedianUntracedNs) * 100.0
	}
	if rep.SignPValue == 0 && (rep.TracedSlower > 0 || rep.TracedFaster > 0) {
		rep.SignPValue = twoSidedBinomSignPValue(rep.TracedSlower, rep.TracedFaster)
	} else if rep.SignPValue == 0 && rep.TracedSlower == 0 && rep.TracedFaster == 0 {
		rep.SignPValue = 1.0
	}
	if rep.ControlPairs == 0 && rep.ControlSignPValue == 0 {
		rep.ControlSignPValue = 1.0
	}
	return nil
}

// OverheadReportSpan converts an [OverheadReport] (or *iket.OverheadReport)
// into an OTLP [Span] with span_kind="iket_overhead_abba".
//
// It fails closed with [ErrInvertedStageSpan] if opts specifies EndNs < StartNs
// or if the report has non-positive makespan durations, and with
// [ErrEmptyOTLPBatch] if the report is nil or has Pairs <= 0.
func OverheadReportSpan(traceID, parentSpanID string, report any, opts *OverheadOptions) (Span, error) {
	if _, err := decodeID(traceID, 16); err != nil {
		return Span{}, fmt.Errorf("cudaotlp: overhead report trace_id: %w", err)
	}
	if parentSpanID != "" {
		if _, err := decodeID(parentSpanID, 8); err != nil {
			return Span{}, fmt.Errorf("cudaotlp: overhead report parent_span_id: %w", err)
		}
	}
	rep, err := CoerceOverheadReport(report)
	if err != nil {
		return Span{}, err
	}

	labelA := "untraced"
	labelB := "traced"
	pass := PassIKET
	engine := "unknown"
	concurrency := 1
	var startNs, explicitEndNs uint64
	var captureID string
	if opts != nil {
		if opts.EndNs > 0 && opts.EndNs < opts.StartNs {
			return Span{}, fmt.Errorf("%w: overhead report end_ns %d < start_ns %d",
				ErrInvertedStageSpan, opts.EndNs, opts.StartNs)
		}
		startNs = opts.StartNs
		explicitEndNs = opts.EndNs
		if opts.LabelA != "" {
			labelA = opts.LabelA
		}
		if opts.LabelB != "" {
			labelB = opts.LabelB
		}
		if opts.Pass != "" {
			pass = opts.Pass
		}
		if opts.Engine != "" {
			engine = opts.Engine
		}
		if opts.Concurrency > 0 {
			concurrency = opts.Concurrency
		}
		captureID = opts.CaptureID
	}

	traceIDLower := strings.ToLower(traceID)
	parentIDLower := strings.ToLower(parentSpanID)
	spanID := DeterministicSpanID(traceIDLower, parentIDLower, SpanKindIKETOverheadABBA, labelA, labelB, strconv.Itoa(rep.Pairs))
	if captureID == "" {
		captureID = spanID
	}

	endNs := startNs + uint64(math.Round(max(rep.MedianTracedNs, rep.MedianUntracedNs, 1)))
	if explicitEndNs > 0 {
		endNs = explicitEndNs
	}
	if endNs < startNs {
		return Span{}, fmt.Errorf("%w: overhead report end_ns %d < start_ns %d", ErrInvertedStageSpan, endNs, startNs)
	}

	attrs := map[string]any{
		"pass":                      pass,
		"span_kind":                 SpanKindIKETOverheadABBA,
		"engine":                    engine,
		"concurrency":               concurrency,
		"capture_id":                captureID,
		"trials":                    rep.Pairs,
		"pairs":                     rep.Pairs,
		"label_a":                   labelA,
		"label_b":                   labelB,
		"median_untraced_ns":        rep.MedianUntracedNs,
		"median_traced_ns":          rep.MedianTracedNs,
		"median_a_ns":               rep.MedianUntracedNs,
		"median_b_ns":               rep.MedianTracedNs,
		"median_delta_ns":           rep.MedianDeltaNs,
		"overhead_pct":              rep.OverheadPct,
		"traced_slower":             rep.TracedSlower,
		"traced_faster":             rep.TracedFaster,
		"sign_wins_a":               rep.TracedSlower,
		"sign_wins_b":               rep.TracedFaster,
		"ties":                      rep.Ties,
		"sign_p_value":              rep.SignPValue,
		"sign_test_p_value":         rep.SignPValue,
		"statistically_significant": rep.SignPValue < SignificanceAlpha,
		"control_pairs":             rep.ControlPairs,
		"noise_floor_delta_ns":      rep.NoiseFloorDeltaNs,
		"noise_floor_pct":           rep.NoiseFloorPct,
		"control_sign_p_value":      rep.ControlSignPValue,
	}
	if opts != nil {
		for k, v := range opts.ExtraAttrs {
			attrs[k] = v
		}
	}
	if err := checkAttrs(attrs); err != nil {
		return Span{}, fmt.Errorf("cudaotlp: overhead report: %w", err)
	}

	return Span{
		TraceID:  traceIDLower,
		SpanID:   spanID,
		ParentID: parentIDLower,
		Name:     fmt.Sprintf("iket_overhead_abba %s vs %s", labelA, labelB),
		Start:    startNs,
		End:      endNs,
		Attrs:    attrs,
	}, nil
}

// OverheadReportSpans converts an [OverheadReport] (or *iket.OverheadReport)
// into a single-element OTLP [Span] slice with span_kind="iket_overhead_abba".
func OverheadReportSpans(traceID, parentSpanID string, report any, opts *OverheadOptions) ([]Span, error) {
	sp, err := OverheadReportSpan(traceID, parentSpanID, report, opts)
	if err != nil {
		return nil, err
	}
	return []Span{sp}, nil
}

// BuildOverheadReportSpans is an alias for [OverheadReportSpans].
func BuildOverheadReportSpans(traceID, parentSpanID string, report any, opts *OverheadOptions) ([]Span, error) {
	return OverheadReportSpans(traceID, parentSpanID, report, opts)
}

// AppendOverheadReportSpans converts report into an OTLP [Span] via
// [OverheadReportSpan] and appends it to spans.
func AppendOverheadReportSpans(spans []Span, traceID, parentSpanID string, report any, opts *OverheadOptions) ([]Span, error) {
	if traceID == "" && len(spans) > 0 {
		traceID = spans[0].TraceID
	}
	if parentSpanID == "" && len(spans) > 0 {
		parentSpanID = spans[0].SpanID
	}
	sp, err := OverheadReportSpan(traceID, parentSpanID, report, opts)
	if err != nil {
		return nil, err
	}
	return append(spans, sp), nil
}

func intField(rv reflect.Value, name string) int {
	f := rv.FieldByName(name)
	if !f.IsValid() {
		return 0
	}
	if f.CanInt() {
		return int(f.Int())
	}
	if f.CanUint() {
		return int(f.Uint())
	}
	return 0
}

func floatField(rv reflect.Value, name string) float64 {
	f := rv.FieldByName(name)
	if !f.IsValid() {
		return 0
	}
	if f.CanFloat() {
		return f.Float()
	}
	if f.CanInt() {
		return float64(f.Int())
	}
	if f.CanUint() {
		return float64(f.Uint())
	}
	return 0
}

func stringField(rv reflect.Value, name string) string {
	f := rv.FieldByName(name)
	if !f.IsValid() || f.Kind() != reflect.String {
		return ""
	}
	return f.String()
}

func twoSidedBinomSignPValue(winsA, winsB int) float64 {
	n := winsA + winsB
	if n <= 0 {
		return 1.0
	}
	k := min(winsA, winsB)
	if 2*k == n {
		return 1.0
	}
	lgn, _ := math.Lgamma(float64(n + 1))
	var tail float64
	for i := 0; i <= k; i++ {
		lgi, _ := math.Lgamma(float64(i + 1))
		lgnk, _ := math.Lgamma(float64(n - i + 1))
		tail += math.Exp(lgn - lgi - lgnk - float64(n)*math.Ln2)
	}
	return min(1.0, 2.0*tail)
}
