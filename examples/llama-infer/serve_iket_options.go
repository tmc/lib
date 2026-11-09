package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"sort"
	"strconv"
	"strings"

	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/x/cudaotlp"
)

// grpcMetadataTraceHeader is X-Llama-Trace (traceHeader in request_trace.go)
// as gRPC-gateway forwards it.
const (
	grpcMetadataTraceHeader  = "Grpc-Metadata-X-Llama-Trace"
	DefaultHoneycombMaxSpans = 32000
)

// Granularity levels for IKET OpenTelemetry span emission.
const (
	IKETLevelStep     = "step"
	IKETLevelLayer    = "layer"
	IKETLevelKernel   = "kernel"
	IKETLevelExemplar = "exemplar"
	IKETLevelAllWarps = "all_warps"
	IKETLevelFull     = "full"
)

// IKETTraceOptions controls the granularity, layer filtering, Perfetto sidecar
// export, and span cap for an IKET OpenTelemetry trace capture. It extends
// X-Llama-Trace ("iket" | "iket=sub") with semicolon-delimited options:
//
//	X-Llama-Trace: iket;level=exemplar;layers=0-3;perfetto=1
//	X-Llama-Trace: iket=sub;level=all_warps;layers=0-3;max_spans=32000
//	tracestate: iket=level:all_warps;layers:0-3;sub_stages:1
type IKETTraceOptions struct {
	Level          string `json:"level"`
	SubStages      bool   `json:"sub_stages"`
	Payloads       bool   `json:"payloads"`
	Perfetto       bool   `json:"perfetto"`
	HasLayerFilter bool   `json:"has_layer_filter,omitempty"`
	LayerStart     int    `json:"layer_start,omitempty"`
	LayerEnd       int    `json:"layer_end,omitempty"`
	MaxSpans       int    `json:"max_spans"`
	SourceHeader   string `json:"source_header,omitempty"`
}

type iketTraceOptionsCtxKey struct{}

// WithIKETTraceOptions attaches per-request IKET trace options to ctx.
func WithIKETTraceOptions(ctx context.Context, opts IKETTraceOptions) context.Context {
	return context.WithValue(ctx, iketTraceOptionsCtxKey{}, opts)
}

// IKETTraceOptionsFromContext retrieves per-request IKET trace options from ctx.
func IKETTraceOptionsFromContext(ctx context.Context) (IKETTraceOptions, bool) {
	if ctx == nil {
		return IKETTraceOptions{}, false
	}
	opts, ok := ctx.Value(iketTraceOptionsCtxKey{}).(IKETTraceOptions)
	return opts, ok
}

// DefaultIKETTraceOptions returns the default compact trace configuration:
// kernel-level warp percentile summaries plus 1 slowest exemplar warp (and its
// sub-stages) per custom kernel launch, with a 32,000-span ceiling and full
// per-warp Perfetto export enabled.
func DefaultIKETTraceOptions() IKETTraceOptions {
	return IKETTraceOptions{
		Level:     IKETLevelExemplar,
		SubStages: true,
		Payloads:  false,
		Perfetto:  true,
		MaxSpans:  DefaultHoneycombMaxSpans,
	}
}

// traceOptionsFromSettings returns the registered process defaults. Request
// headers may override these defaults without changing the process snapshot.
func traceOptionsFromSettings(snapshot *servesettings.Snapshot) (IKETTraceOptions, error) {
	opts := DefaultIKETTraceOptions()
	if snapshot == nil {
		return opts, nil
	}
	t := snapshot.Tracing
	// The historical per-request default includes substages even when the
	// process did not enable substage instrumentation. Only an explicit field
	// override changes that request default.
	if snapshot.Sources["trace.iket_substages"] != "default" {
		opts.SubStages = t.IKETSubStages
	}
	if t.IKETAllWarps {
		opts.Level = IKETLevelAllWarps
		opts.SourceHeader = "settings:trace.iket_all_warps"
		if snapshot.Sources["trace.iket_all_warps"] == "bootstrap_flag" {
			opts.SourceHeader = "flag:-iket-all-warps"
		}
	}
	if t.IKETOptions != "" {
		parsed, err := parseIKETTraceOptionsInto(opts, t.IKETOptions)
		if err != nil {
			return opts, fmt.Errorf("trace.iket_options: %w", err)
		}
		opts = parsed
		opts.SourceHeader = "settings:trace.iket_options"
		if snapshot.Sources["trace.iket_options"] == "bootstrap_flag" {
			opts.SourceHeader = "flag:-iket-options"
		}
	}
	return opts, nil
}

// effectiveServeTracingSettings resolves the trace option shorthand before
// preparing the instrumentation buffer. Unspecified process defaults stay
// coarse; explicit option strings and all-warp mode must match what we emit.
func effectiveServeTracingSettings(snapshot *servesettings.Snapshot) (servesettings.Tracing, error) {
	if snapshot == nil {
		snapshot = defaultServeSettingsSnapshot()
	}
	t := snapshot.Tracing
	opts, err := traceOptionsFromSettings(snapshot)
	if err != nil {
		return t, err
	}
	if t.IKETAllWarps || t.IKETOptions != "" {
		t.IKETSubStages = opts.SubStages
	}
	return t, nil
}

// DefaultIKETTraceOptionsFromFlags validates registered bootstrap flags and
// returns their trace defaults. Runtime callers use their pinned snapshot.
func DefaultIKETTraceOptionsFromFlags() (IKETTraceOptions, error) {
	manager, err := newRuntimeSettings(Config{})
	if err != nil {
		return DefaultIKETTraceOptions(), err
	}
	return traceOptionsFromSettings(manager.Snapshot())
}

// ParseIKETTraceOptions parses an X-Llama-Trace or W3C tracestate iket vendor
// specification such as:
//   - "iket" (coarse stages, exemplar warp)
//   - "iket=sub" (coarse + sub-stages, exemplar warp)
//   - "iket;level=exemplar;layers=0-3;perfetto=1"
//   - "iket=sub;level=all_warps;layers=0-3;max_spans=32000"
//   - "level=kernel"
//   - "level=full;layers=0-3;sub_stages=1;perfetto=1;max_spans=0"
//   - "level:all_warps;layers:0-3;sub_stages:1"
func ParseIKETTraceOptions(spec string) (IKETTraceOptions, error) {
	return parseIKETTraceOptionsInto(DefaultIKETTraceOptions(), spec)
}

func parseIKETTraceOptionsInto(base IKETTraceOptions, spec string) (IKETTraceOptions, error) {
	opts := base
	s := strings.TrimSpace(spec)
	if s == "" {
		return opts, nil
	}

	var explicitSubStages *bool
	var explicitPayloads *bool

	tokens := strings.FieldsFunc(s, func(r rune) bool {
		return r == ';' || r == ','
	})
	for _, tok := range tokens {
		tok = strings.TrimSpace(tok)
		if tok == "" {
			continue
		}
		lowerTok := strings.ToLower(tok)
		if lowerTok == "iket" {
			f := false
			explicitSubStages = &f
			continue
		}
		if lowerTok == "iket=sub" || lowerTok == "iket:sub" || lowerTok == "sub" {
			t := true
			explicitSubStages = &t
			continue
		}

		var k, v string
		if eq := strings.IndexAny(tok, "=:"); eq >= 0 {
			k = strings.ToLower(strings.TrimSpace(tok[:eq]))
			v = strings.TrimSpace(tok[eq+1:])
		} else {
			k = "level"
			v = strings.TrimSpace(tok)
		}

		switch k {
		case "iket":
			switch strings.ToLower(v) {
			case "sub", "substages", "sub_stages":
				t := true
				explicitSubStages = &t
			case "1", "true", "coarse":
				f := false
				explicitSubStages = &f
			default:
				lvl, err := normalizeIKETLevel(v)
				if err != nil {
					return opts, err
				}
				opts.Level = lvl
			}
		case "level", "granularity", "mode":
			lvl, err := normalizeIKETLevel(v)
			if err != nil {
				return opts, err
			}
			opts.Level = lvl
		case "layers", "layer":
			start, end, err := parseIKETLayerRange(v)
			if err != nil {
				return opts, err
			}
			opts.HasLayerFilter = true
			opts.LayerStart = start
			opts.LayerEnd = end
		case "sub_stages", "substages":
			b, err := parseIKETBool(v)
			if err != nil {
				return opts, fmt.Errorf("iket trace options: invalid sub_stages %q: %w", v, err)
			}
			explicitSubStages = &b
		case "payloads", "payload":
			b, err := parseIKETBool(v)
			if err != nil {
				return opts, fmt.Errorf("iket trace options: invalid payloads %q: %w", v, err)
			}
			explicitPayloads = &b
		case "perfetto", "pftrace":
			b, err := parseIKETBool(v)
			if err != nil {
				return opts, fmt.Errorf("iket trace options: invalid perfetto %q: %w", v, err)
			}
			opts.Perfetto = b
		case "max_spans", "maxspans":
			if strings.EqualFold(v, "unlimited") || strings.EqualFold(v, "none") || strings.EqualFold(v, "inf") {
				opts.MaxSpans = 0
				continue
			}
			n, err := strconv.Atoi(v)
			if err != nil || n < 0 {
				return opts, fmt.Errorf("iket trace options: invalid max_spans %q", v)
			}
			opts.MaxSpans = n
		default:
			return opts, fmt.Errorf("iket trace options: unknown key %q", k)
		}
	}

	switch opts.Level {
	case IKETLevelStep, IKETLevelLayer, IKETLevelKernel:
		opts.SubStages = false
		opts.Payloads = false
	case IKETLevelExemplar, IKETLevelAllWarps:
		opts.SubStages = true
	case IKETLevelFull:
		opts.SubStages = true
		opts.Payloads = true
	}
	if explicitSubStages != nil && opts.Level != IKETLevelStep && opts.Level != IKETLevelLayer && opts.Level != IKETLevelKernel {
		opts.SubStages = *explicitSubStages
	}
	if explicitPayloads != nil {
		opts.Payloads = *explicitPayloads
	}
	return opts, nil
}

func normalizeIKETLevel(v string) (string, error) {
	switch strings.ToLower(strings.TrimSpace(v)) {
	case IKETLevelStep:
		return IKETLevelStep, nil
	case IKETLevelLayer, "layers":
		return IKETLevelLayer, nil
	case IKETLevelKernel, "kernels":
		return IKETLevelKernel, nil
	case IKETLevelExemplar, "default", "slowest_warp":
		return IKETLevelExemplar, nil
	case IKETLevelAllWarps, "all-warps", "warps":
		return IKETLevelAllWarps, nil
	case IKETLevelFull:
		return IKETLevelFull, nil
	default:
		return "", fmt.Errorf("iket trace options: invalid level %q", v)
	}
}

func parseIKETLayerRange(v string) (int, int, error) {
	v = strings.TrimSpace(v)
	if v == "" {
		return 0, 0, fmt.Errorf("iket trace options: empty layers range")
	}
	if dash := strings.IndexByte(v, '-'); dash >= 0 {
		start, err1 := strconv.Atoi(strings.TrimSpace(v[:dash]))
		end, err2 := strconv.Atoi(strings.TrimSpace(v[dash+1:]))
		if err1 != nil || err2 != nil || start < 0 || end < start {
			return 0, 0, fmt.Errorf("iket trace options: invalid layers range %q", v)
		}
		return start, end, nil
	}
	single, err := strconv.Atoi(v)
	if err != nil || single < 0 {
		return 0, 0, fmt.Errorf("iket trace options: invalid layer index %q", v)
	}
	return single, single, nil
}

func parseIKETBool(v string) (bool, error) {
	switch strings.ToLower(strings.TrimSpace(v)) {
	case "1", "true", "yes", "on":
		return true, nil
	case "0", "false", "no", "off":
		return false, nil
	default:
		return false, fmt.Errorf("expected boolean, got %q", v)
	}
}

// ParseIKETTraceOptionsFromHeaders extracts IKETTraceOptions from HTTP/gRPC
// request headers in priority order:
//  1. X-Llama-Trace (and gRPC-gateway's Grpc-Metadata-X-Llama-Trace)
//  2. Tracestate (W3C vendor key "iket=...")
//
// When none of these headers is present, it returns DefaultIKETTraceOptionsFromFlags()
// and present=false.
func ParseIKETTraceOptionsFromHeaders(h http.Header) (opts IKETTraceOptions, present bool, err error) {
	base, err := DefaultIKETTraceOptionsFromFlags()
	if err != nil {
		return base, false, err
	}
	return IKETTraceOptionsFromHeadersWithDefaults(h, base)
}

// IKETTraceOptionsFromHeadersWithDefaults parses request overrides over base.
func IKETTraceOptionsFromHeadersWithDefaults(h http.Header, base IKETTraceOptions) (opts IKETTraceOptions, present bool, err error) {
	if h == nil {
		return base, false, nil
	}
	for _, hdr := range []string{traceHeader, grpcMetadataTraceHeader} {
		if raw := strings.TrimSpace(h.Get(hdr)); raw != "" {
			parsed, err := parseIKETTraceOptionsInto(base, raw)
			if err != nil {
				return base, true, err
			}
			parsed.SourceHeader = hdr
			return parsed, true, nil
		}
	}
	for _, tsVal := range h.Values("Tracestate") {
		if iketVal, ok := extractTracestateVendor(tsVal, "iket"); ok {
			parsed, err := parseIKETTraceOptionsInto(base, iketVal)
			if err != nil {
				return base, true, err
			}
			parsed.SourceHeader = "tracestate:iket"
			return parsed, true, nil
		}
	}
	return base, false, nil
}

func extractTracestateVendor(tracestate, vendorKey string) (string, bool) {
	for _, member := range strings.Split(tracestate, ",") {
		member = strings.TrimSpace(member)
		if member == "" {
			continue
		}
		eq := strings.IndexByte(member, '=')
		if eq <= 0 {
			continue
		}
		k := strings.TrimSpace(member[:eq])
		if strings.EqualFold(k, vendorKey) {
			return strings.TrimSpace(member[eq+1:]), true
		}
	}
	return "", false
}

// MatchesLayer reports whether warp/sub-stage spans should be emitted for
// layerIndex (-1 for embedding/lm_head, 0..N-1 for transformer layers).
func (o IKETTraceOptions) MatchesLayer(layerIndex int) bool {
	if !o.HasLayerFilter {
		return true
	}
	if layerIndex < 0 {
		return false
	}
	return layerIndex >= o.LayerStart && layerIndex <= o.LayerEnd
}

// EmitsWarps reports whether the granularity level emits warp-level spans.
func (o IKETTraceOptions) EmitsWarps() bool {
	switch o.Level {
	case IKETLevelExemplar, IKETLevelAllWarps, IKETLevelFull:
		return true
	default:
		return false
	}
}

// EmitsAllWarps reports whether all warps (rather than a single slowest
// exemplar warp) are emitted for matching layers.
func (o IKETTraceOptions) EmitsAllWarps() bool {
	return o.Level == IKETLevelAllWarps || o.Level == IKETLevelFull
}

func deriveServeHexID(seed string, nBytes int) string {
	sum := sha256.Sum256([]byte(seed))
	return hex.EncodeToString(sum[:nBytes])
}

// buildHostSessionSpan constructs a host-side span parented directly to the
// session span and timed on the same calibrated session clock.
func buildHostSessionSpan(
	traceID, sessionSpanID, name, phase string,
	startNs, endNs uint64,
	extraAttrs map[string]any,
) cudaotlp.Span {
	if endNs <= startNs {
		endNs = startNs + 1
	}
	durNs := endNs - startNs
	attrs := map[string]any{
		"span_kind":             "host",
		"cuda.hierarchy_level":  "host",
		"engine":                "llama-infer",
		"engine.path":           "handwritten",
		"phase":                 phase,
		"host.duration_ns":      int64(durNs),
		"host.calibrated_clock": true,
	}
	for k, v := range extraAttrs {
		attrs[k] = v
	}
	return cudaotlp.Span{
		TraceID:  traceID,
		SpanID:   deriveServeHexID(fmt.Sprintf("host:%s:%s:%d:%d", traceID, name, startNs, endNs), 8),
		ParentID: sessionSpanID,
		Name:     name,
		Start:    startNs,
		End:      endNs,
		Attrs:    attrs,
	}
}

// buildInterstepHostSpans constructs the calibrated host drain and layout spans
// starting at prefillEndNs. Each host span is sized strictly from its measured
// wall-clock duration (drainWallNs, layoutWallNs), leaving any unmeasured
// inter-step residual uncovered so that validateSessionSpanCoverage fails if an
// unattributed stall occurs between steps.
func buildInterstepHostSpans(
	traceID, sessionSpanID string,
	prefillEndNs uint64,
	drainWallNs, layoutWallNs int64,
	drainBytes, layoutBytes int,
) (drainSpan, layoutSpan cudaotlp.Span) {
	drainDur := uint64(max(drainWallNs, 1))
	layoutDur := uint64(max(layoutWallNs, 1))
	drainStart := prefillEndNs
	drainEnd := drainStart + drainDur
	layoutStart := drainEnd
	layoutEnd := layoutStart + layoutDur
	drainSpan = buildHostSessionSpan(
		traceID, sessionSpanID, "llama_infer.host.iket_drain", "host",
		drainStart, drainEnd,
		map[string]any{
			"host.step":             "prefill",
			"host.bytes":            drainBytes,
			"host.wall_duration_ns": max(drainWallNs, 1),
		},
	)
	layoutSpan = buildHostSessionSpan(
		traceID, sessionSpanID, "llama_infer.host.layout_enqueue", "host",
		layoutStart, layoutEnd,
		map[string]any{
			"host.step":             "decode",
			"host.bytes":            layoutBytes,
			"host.wall_duration_ns": max(layoutWallNs, 1),
			"host.includes":         "cpu_layout_only;h2d_in_uncovered_residual",
		},
	)
	return drainSpan, layoutSpan
}

func hostWallDurationAttrNs(attrs map[string]any) (uint64, bool) {
	if attrs == nil {
		return 0, false
	}
	raw, ok := attrs["host.wall_duration_ns"]
	if !ok {
		return 0, false
	}
	switch v := raw.(type) {
	case int64:
		if v <= 0 {
			return 0, false
		}
		return uint64(v), true
	case int:
		if v <= 0 {
			return 0, false
		}
		return uint64(v), true
	case uint64:
		if v == 0 {
			return 0, false
		}
		return v, true
	case float64:
		if v <= 0 {
			return 0, false
		}
		return uint64(v), true
	case json.Number:
		if n, err := v.Int64(); err == nil && n > 0 {
			return uint64(n), true
		}
		if f, err := v.Float64(); err == nil && f > 0 {
			return uint64(f), true
		}
		return 0, false
	default:
		return 0, false
	}
}

type spanInterval struct {
	start, end uint64
}

func unionIntervalsDurationNs(intervals []spanInterval) uint64 {
	if len(intervals) == 0 {
		return 0
	}
	sorted := make([]spanInterval, len(intervals))
	copy(sorted, intervals)
	sort.Slice(sorted, func(i, j int) bool {
		if sorted[i].start != sorted[j].start {
			return sorted[i].start < sorted[j].start
		}
		return sorted[i].end < sorted[j].end
	})
	cur := sorted[0]
	var total uint64
	for _, next := range sorted[1:] {
		if next.start <= cur.end {
			if next.end > cur.end {
				cur.end = next.end
			}
			continue
		}
		total += cur.end - cur.start
		cur = next
	}
	total += cur.end - cur.start
	return total
}

// validateSessionSpanCoverage verifies in the multi-step session capture gate
// that direct children of the root llama_infer.session span account for at
// least minCoverage (e.g. 0.95) of the session duration using
// (union(gpu_step_intervals_ns) + sum(host.wall_duration_ns)) / session_duration_ns.
// Non-host child intervals are merged via interval union (clamped to the
// session window) so overlapping children cannot inflate coverage above 1.0,
// and any host span whose [Start, End] bounds were stretched past its measured
// host.wall_duration_ns after buildInterstepHostSpans is rejected.
func validateSessionSpanCoverage(spans []cudaotlp.Span, minCoverage float64) (coverage float64, sessionDurNs uint64, coveredDurNs uint64, err error) {
	var session *cudaotlp.Span
	for i := range spans {
		if spans[i].ParentID == "" || spans[i].Name == "llama_infer.session" {
			session = &spans[i]
			break
		}
	}
	if session == nil {
		return 0, 0, 0, errors.New("validate session span coverage: missing root llama_infer.session span")
	}
	if session.End <= session.Start {
		return 0, 0, 0, fmt.Errorf("validate session span coverage: invalid session span bounds [%d, %d]", session.Start, session.End)
	}
	sessionDurNs = session.End - session.Start
	var gpuIntervals []spanInterval
	var hostWallNs uint64
	for i := range spans {
		sp := &spans[i]
		if sp.ParentID != session.SpanID {
			continue
		}
		if sp.End <= sp.Start {
			return 0, sessionDurNs, 0, fmt.Errorf("validate session span coverage: invalid child span %q bounds [%d, %d]", sp.Name, sp.Start, sp.End)
		}
		spanDur := sp.End - sp.Start
		hl, _ := sp.Attrs["cuda.hierarchy_level"].(string)
		kind, _ := sp.Attrs["span_kind"].(string)
		if hl == "host" || kind == "host" || strings.HasPrefix(sp.Name, "llama_infer.host.") {
			wallNs, ok := hostWallDurationAttrNs(sp.Attrs)
			if !ok {
				return 0, sessionDurNs, 0, fmt.Errorf("validate session span coverage: host span %q missing positive host.wall_duration_ns attribute", sp.Name)
			}
			if spanDur > wallNs {
				return 0, sessionDurNs, 0, fmt.Errorf(
					"validate session span coverage: host span %q duration (%d ns) exceeds measured host.wall_duration_ns (%d ns)",
					sp.Name, spanDur, wallNs,
				)
			}
			hostWallNs += wallNs
		} else {
			start := max(sp.Start, session.Start)
			end := min(sp.End, session.End)
			if end > start {
				gpuIntervals = append(gpuIntervals, spanInterval{start: start, end: end})
			}
		}
	}
	gpuStepNs := unionIntervalsDurationNs(gpuIntervals)
	coveredDurNs = min(gpuStepNs+hostWallNs, sessionDurNs)
	coverage = float64(coveredDurNs) / float64(sessionDurNs)
	var uncoveredNs uint64
	if sessionDurNs > coveredDurNs {
		uncoveredNs = sessionDurNs - coveredDurNs
	}
	if session.Attrs != nil {
		session.Attrs["session.child_coverage"] = coverage
		session.Attrs["session.child_coverage_pct"] = coverage * 100.0
		session.Attrs["session.gpu_step_ns"] = int64(gpuStepNs)
		session.Attrs["session.host_wall_ns"] = int64(hostWallNs)
		session.Attrs["session.uncovered_ns"] = int64(uncoveredNs)
	}
	if coverage < minCoverage {
		return coverage, sessionDurNs, coveredDurNs, fmt.Errorf(
			"validate session span coverage: session child span coverage %.4f ((gpu=%d ns + host_wall=%d ns) / session=%d ns) is below minimum %.4f",
			coverage, gpuStepNs, hostWallNs, sessionDurNs, minCoverage,
		)
	}
	return coverage, sessionDurNs, coveredDurNs, nil
}
