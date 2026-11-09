package main

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"slices"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudaotlp"
	"github.com/tmc/lib/nvidia/x/cudaprobe"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
	"github.com/tmc/lib/nvidia/x/cudatracehost"
)

// collection accumulates paired calls for export.
type collection struct {
	calls      []cudaotlp.HostAPICall
	maxCalls   int
	stopReason string
}

// add records r's completed call, if any. It reports false once maxCalls
// calls are held.
func (c *collection) add(r cudatracehost.Result) bool {
	if r.Call == nil || r.Capture == nil {
		return true
	}
	if c.maxCalls > 0 && len(c.calls) >= c.maxCalls {
		c.stopReason = fmt.Sprintf("call limit %d reached", c.maxCalls)
		return false
	}
	c.calls = append(c.calls, hostCall(r))
	return true
}

// stop records why collection ended. Cancellation and deadlines are the
// signalled and timed stops; anything else is a collector failure.
func (c *collection) stop(err error) {
	switch {
	case c.stopReason != "":
	case errors.Is(err, context.DeadlineExceeded):
		c.stopReason = "window elapsed"
	case errors.Is(err, context.Canceled):
		c.stopReason = "signalled"
	case err != nil:
		c.stopReason = err.Error()
	default:
		c.stopReason = "stopped"
	}
}

// hostCall converts a completed collector result into a span input.
func hostCall(r cudatracehost.Result) cudaotlp.HostAPICall {
	id := r.Capture.Identity
	_, layer, _ := cudatracehost.Arguments(id.Symbol)
	call := cudaotlp.HostAPICall{
		API:      id.Symbol,
		Layer:    layer,
		PID:      r.Call.Process.PID,
		TID:      r.Call.TID,
		EntryNs:  r.Call.EntryTimestamp,
		ReturnNs: r.Call.ReturnTimestamp,
		Args:     argSummary(*r.Capture),
	}
	flags := binary.LittleEndian.Uint16(r.Capture.Data[2:])
	if flags&2 != 0 {
		call.ReturnKnown = true
		call.Return = int32(binary.LittleEndian.Uint32(r.Capture.Data[24:]))
	}
	return call
}

// argSummary describes a capture's arguments from its decoded form, or its
// raw ABI slots when cudaprobe does not decode the symbol. Pointers are
// printed as opaque values and never dereferenced.
func argSummary(c cudaprobe.Capture) string {
	e, err := cudaprobe.Decode(c)
	if err == nil && e.Decoded {
		switch {
		case e.Launch != nil:
			l := e.Launch
			return fmt.Sprintf("func=%#x grid=%dx%dx%d block=%dx%dx%d smem=%d stream=%#x", l.Function, l.Grid[0], l.Grid[1], l.Grid[2], l.Block[0], l.Block[1], l.Block[2], l.SharedBytes, l.Stream)
		case e.Graph != nil:
			return fmt.Sprintf("exec=%#x stream=%#x", e.Graph.Exec, e.Graph.Stream)
		case e.Copy != nil:
			cp := e.Copy
			s := fmt.Sprintf("dst=%#x src=%#x bytes=%d", cp.Destination, cp.Source, cp.Bytes)
			if cp.Direction != "" {
				s += " dir=" + cp.Direction
			}
			if cp.Async {
				s += fmt.Sprintf(" stream=%#x", cp.Stream)
			}
			return s
		case e.Sync != nil:
			if e.Sync.Scope == "stream" {
				return fmt.Sprintf("scope=stream stream=%#x", e.Sync.Stream)
			}
			return "scope=" + e.Sync.Scope
		}
	}
	n, _, ok := cudatracehost.Arguments(c.Identity.Symbol)
	if !ok || binary.LittleEndian.Uint16(c.Data[2:])&1 == 0 {
		return ""
	}
	slots := make([]string, n)
	for i := range slots {
		slots[i] = fmt.Sprintf("a%d=%#x", i, binary.LittleEndian.Uint64(c.Data[32+8*i:]))
	}
	return strings.Join(slots, " ")
}

// hostCapture describes the collection from the collector's manifest and
// final ring counters.
func hostCapture(m cudatracehost.Manifest, stats cudatracehost.StopStats, startNs, endNs uint64, reason string) cudaotlp.HostAPICapture {
	cov := m.ThreadCoverage
	c := cudaotlp.HostAPICapture{
		Backend:        m.Backend,
		BootID:         m.Epoch,
		PID:            m.Process.PID,
		StartNs:        startNs,
		EndNs:          endNs,
		ThreadCoverage: cov.Status,
		ThreadScope:    m.ThreadScope,
		FutureThreads:  cov.FutureThreads,
		LossStatus:     "unknown",
		StopReason:     reason,
	}
	for _, t := range cov.Threads {
		c.Threads = append(c.Threads, t.TID)
	}
	c.ThreadSelection = cov.Selection
	if cov.ProcessThreads > 0 {
		c.ProcessThreads, c.ExcludedThreads = cov.ProcessThreads, len(cov.Excluded)
	}
	if cov.VerificationEndNanos > 0 {
		c.BlindNs = cov.VerificationEndNanos
	}
	if stats.RingStatus == "measured" {
		c.LossStatus = "measured"
		c.Submitted, c.Dropped, c.Delivered, c.Undelivered = stats.Submitted, stats.Dropped, stats.Delivered, stats.Undelivered
	}
	return c
}

// stepSource holds step windows and their trace read from a serving span file.
type stepSource struct {
	traceID     string
	steps       []cudaotlp.HostStepWindow
	calibration *iket.ClockCalibration // from a span stamped with a measured calibration
}

// readSteps reads step and prefill spans from a span JSONL file such as the
// serving IKET export. traceID selects one trace; empty requires exactly one.
// A calibration is taken only from spans stamped with clock.samples > 0, so a
// default (unmeasured) calibration is never mistaken for a measured one.
func readSteps(r io.Reader, traceID string) (stepSource, error) {
	spans, err := cudaotlp.ReadSpansJSONLLimit(r, 0)
	if err != nil {
		return stepSource{}, err
	}
	src := stepSource{traceID: traceID}
	traces := map[string]bool{}
	for _, s := range spans {
		if traceID != "" && s.TraceID != traceID {
			continue
		}
		if src.calibration == nil {
			src.calibration = spanCalibration(s.Attrs)
		}
		kind := s.Attrs["span_kind"]
		if kind != cudaotlp.SpanKindStep && kind != cudaotlp.SpanKindPrefill {
			continue
		}
		index, _ := attrInt(s.Attrs["step.index"])
		traces[s.TraceID] = true
		src.steps = append(src.steps, cudaotlp.HostStepWindow{Index: index, SpanID: s.SpanID, Start: s.Start, End: s.End})
	}
	if len(src.steps) == 0 {
		return stepSource{}, errors.New("cudatracehost: no step spans in the steps file")
	}
	if len(traces) > 1 {
		return stepSource{}, fmt.Errorf("cudatracehost: steps span %d traces; select one with -trace-id", len(traces))
	}
	for id := range traces {
		src.traceID = id
	}
	return src, nil
}

func spanCalibration(attrs map[string]any) *iket.ClockCalibration {
	samples, ok := attrInt(attrs["clock.samples"])
	if !ok || samples <= 0 {
		return nil
	}
	host, ok1 := attrInt(attrs["clock.host_base_ns"])
	device, ok2 := attrInt(attrs["clock.device_base_ns"])
	scale, ok3 := attrFloat(attrs["clock.scale"])
	if !ok1 || !ok2 || !ok3 {
		return nil
	}
	unc, _ := attrInt(attrs["clock.uncertainty_ns"])
	return &iket.ClockCalibration{HostBaseNs: uint64(host), DeviceBaseNs: uint64(device), Scale: scale, UncertaintyNs: uint64(unc), Samples: int(samples)}
}

func attrInt(v any) (int64, bool) {
	switch v := v.(type) {
	case json.Number:
		n, err := v.Int64()
		return n, err == nil
	case float64:
		return int64(v), v == float64(int64(v))
	case int64:
		return v, true
	case int:
		return int64(v), true
	case string:
		n, err := strconv.ParseInt(v, 10, 64)
		return n, err == nil
	}
	return 0, false
}

func attrFloat(v any) (float64, bool) {
	switch v := v.(type) {
	case json.Number:
		f, err := v.Float64()
		return f, err == nil
	case float64:
		return v, true
	case int64:
		return float64(v), true
	}
	return 0, false
}

// readCalibration reads an iket.ClockCalibration JSON file.
func readCalibration(path string) (*iket.ClockCalibration, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var c iket.ClockCalibration
	if err := json.Unmarshal(data, &c); err != nil {
		return nil, fmt.Errorf("cudatracehost: calibration %s: %w", path, err)
	}
	return &c, nil
}

// exportOptions configures writeOTLP.
type exportOptions struct {
	traceID, parentID string
	calibration       *iket.ClockCalibration
	clockTarget       string
	steps             []cudaotlp.HostStepWindow
	format            string // "jsonl" (otlpsend input) or "json" (OTLP/JSON request)
}

// writeOTLP converts the collection to spans and writes them to w.
func writeOTLP(w io.Writer, calls []cudaotlp.HostAPICall, capture cudaotlp.HostAPICapture, o exportOptions) error {
	opts := cudaotlp.HostAPIOptions{TraceID: o.traceID, ParentID: o.parentID, Steps: o.steps}
	if opts.TraceID == "" {
		opts.TraceID = cudaotlp.DeterministicTraceID("cudatracehost", strconv.FormatUint(uint64(capture.PID), 10), capture.BootID, strconv.FormatUint(capture.StartNs, 10))
	}
	if o.calibration != nil {
		clock, err := cudaotlp.NewHostClock(*o.calibration, o.clockTarget)
		if err != nil {
			return err
		}
		opts.Clock = clock
	}
	spans, err := cudaotlp.HostAPISpans(calls, capture, opts)
	if err != nil {
		return err
	}
	switch o.format {
	case "", "jsonl":
		return cudaotlp.WriteSpansJSONL(w, spans)
	case "json":
		return cudaotlp.WriteTracesJSON(w, spans, &cudaotlp.EncodeOptions{ServiceName: cudaotlp.WhySlowerService})
	}
	return fmt.Errorf("cudatracehost: unknown OTLP format %q", o.format)
}

// attribution summarizes where the host spent its step windows: how many
// steps each component dominated, and the median host gap and sync wait.
func attribution(sums []cudaotlp.HostStepSummary) string {
	if len(sums) == 0 {
		return "host steps: 0"
	}
	dominant := map[string]int{}
	gaps := make([]uint64, len(sums))
	waits := make([]uint64, len(sums))
	for i, s := range sums {
		dominant[s.Dominant]++
		gaps[i], waits[i] = s.GapNs, s.SyncWaitNs
	}
	slices.Sort(gaps)
	slices.Sort(waits)
	return fmt.Sprintf("host steps: %d; dominated by host_gap %d, launch %d, sync_wait %d, copy %d; median host gap %d ns, median sync wait %d ns",
		len(sums), dominant["host_gap"], dominant["launch"], dominant["sync_wait"], dominant["copy"], gaps[(len(gaps)-1)/2], waits[(len(waits)-1)/2])
}
