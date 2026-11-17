//go:build !tpu

package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/iket"
	"io"
	"math/rand/v2"
	"os"
	"sync"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/servesettings"
)

func newFlightTest(t *testing.T) (*serveFlightRecorder, *iket.TailRecorder, chan error) {
	return newFlightTestWithEncode(t, nil)
}
func newFlightTestWithEncode(t *testing.T, encode func(context.Context, io.Writer, iket.TailDecision) error) (*serveFlightRecorder, *iket.TailRecorder, chan error) {
	t.Helper()
	rec, err := iket.New(iket.FlightConfig{Capacity: 8})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { rec.Stop() })
	// Remain disarmed: tests exercise host coordination without native acquisition.
	coord, err := iket.NewEscalationCoordinator(rec, iket.DefaultBudgets())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { coord.Stop() })
	tail, err := iket.NewTailRecorder(rec, coord, iket.TailConfig{EncodeSnapshot: encode, MaxSteps: 4, MaxBytes: 4096, Predecessors: 1, SnapshotsPerMinute: 2, TTFTTarget: time.Millisecond, SampleEvery: 100, TenantID: "host-test"})
	if err != nil {
		t.Fatal(err)
	}
	reports := make(chan error, 4)
	f, err := newServeFlightRecorder(tail, 2, 4, func(err error) { reports <- err })
	if err != nil {
		t.Fatal(err)
	}
	return f, tail, reports
}

func TestFlightWaitsForDrain(t *testing.T) {
	f, tail, reports := newFlightTest(t)
	if err := f.plan(1, []string{"r"}); err != nil {
		t.Fatal(err)
	}
	f.observe(continuousbatch.RequestObservation{ID: "r", FirstToken: true, TTFT: time.Second})
	if tail.Stats().Suppressed != 0 {
		t.Fatal("completion preceded drain")
	}
	if err := f.record(context.Background(), iket.TailStep{ID: 1, StartNs: 1, EndNs: 2, RequestIDs: []string{"r"}, IKET: []byte{1}}, true); err != nil {
		t.Fatal(err)
	}
	if err := f.close(); err != nil {
		t.Fatal(err)
	}
	if tail.Stats().Suppressed != 1 {
		t.Fatal(tail.Stats())
	}
	if err := <-reports; !errors.Is(err, iket.ErrEscalationRefused) {
		t.Fatal("missing disarmed receipt", err)
	}
}
func TestFlightMetadataAndAbandonedStep(t *testing.T) {
	f, tail, reports := newFlightTest(t)
	if err := f.plan(1, []string{"a", "a"}); err == nil {
		t.Fatal("duplicate batch membership accepted")
	}
	if err := f.plan(1, []string{"a", "b", "c"}); err == nil {
		t.Fatal("request bound ignored")
	}
	if err := f.plan(1, []string{"a"}); err != nil {
		t.Fatal(err)
	}
	f.observe(continuousbatch.RequestObservation{ID: "a", Err: errors.New("failed kernel")})
	f.abandon([]string{"a"})
	if err := f.close(); err != nil {
		t.Fatal(err)
	}
	if tail.Stats().Suppressed != 1 {
		t.Fatal("missing capture not counted", tail.Stats())
	}
	if err := <-reports; err == nil {
		t.Fatal("missing abandoned-step receipt")
	}
}

func TestFlightAlwaysPlansAndReportsSaturation(t *testing.T) {
	f, _, reports := newFlightTest(t)
	rt := &serveRequestTrace{flight: f, flightSlots: make(chan int, 1)}
	rt.flightSlots <- 0
	p := &serveStepTrace{requestIDs: []string{"r"}, decodeRows: 1, bindings: []traceRowBinding{{Row: 0, Slot: 5, Pos: 7, RequestID: "r", TraceID: "4bf92f3577b34da6a3ce929d0e0e4736", SpanID: "00f067aa0ba902b7", TraceState: "v=opaque"}}, outputs: []int{0}, singles: []int{0}}
	job := rt.plan(1, serveShape{}, p)
	if job == nil || !job.flightTracked || len(job.members) != 0 {
		t.Fatal("untraced request was not recorded")
	}
	p.requestIDs[0] = "mutated"
	p.bindings[0].TraceID = "mutated"
	p.outputs[0] = 99
	p.singles[0] = 99
	links := flightRequestLinks(job.plan.bindings)
	if len(links) != 1 || links[0].TraceID != "4bf92f3577b34da6a3ce929d0e0e4736" || job.plan.outputs[0] != 0 || job.plan.singles[0] != 0 {
		t.Fatal("mutable row plan escaped")
	}
	if len(flightRequestLinks([]traceRowBinding{{RequestID: "unknown"}})) != 0 {
		t.Fatal("invented unknown context")
	}
	if job.plan.requestIDs[0] != "r" {
		t.Fatal("mutable plan escaped")
	}
	if next := rt.plan(2, serveShape{}, &serveStepTrace{requestIDs: []string{"r"}}); next != nil {
		t.Fatal("saturation allocated a busy slot")
	}
	if f.suppressed != 1 {
		t.Fatal("saturation not counted")
	}
	f.observe(continuousbatch.RequestObservation{ID: "r", Err: errors.New("test")})
	f.abandon(job.plan.requestIDs)
	rt.releaseSlot(job.slot)
	if err := f.close(); err != nil {
		t.Fatal(err)
	}
	if len(reports) < 2 {
		t.Fatal("missing capture/saturation receipts")
	}
}
func TestFlightSpanSampleRatesAndBudget(t *testing.T) {
	cfg := iket.Config{Grid: [3]int{1, 1, 1}, Block: [3]int{32, 1, 1}, MaxEventsPerWarp: 4}
	raw, err := iket.NewBuffer(cfg)
	if err != nil {
		t.Fatal(err)
	}
	// One sealed range and warp lifetime provide a real offline decode control.
	le := binary.LittleEndian
	seg := raw[64:136]
	le.PutUint32(seg[0:], 2)
	le.PutUint32(seg[8:], 1)
	le.PutUint64(seg[48:], 1)
	le.PutUint64(seg[56:], 10)
	le.PutUint64(seg[64:], 90)
	for i, ts := range []uint64{20, 80} {
		ev := raw[136+i*24:]
		le.PutUint64(ev, ts)
		id := uint16(serveIKETRMSNorm)
		pos := iket.EventPosStart
		if i == 1 {
			id = iket.EventPop
			pos = iket.EventPosEnd
		}
		le.PutUint16(ev[8:], id)
		ev[10] = uint8(pos)
		le.PutUint32(ev[12:], 0x4c414500|uint32(iket.RangePushPop))
	}
	cal, _ := json.Marshal(iket.ClockCalibration{Scale: 1, HostBaseNs: 1, DeviceBaseNs: 1, TimerTickNs: 32, Samples: 1})
	for _, tc := range []struct {
		rate  uint64
		known bool
	}{{1, true}, {100, true}, {1, false}, {100, false}} {
		rate := tc.rate
		e := &flightSpanEncoder{cfg: cfg}
		link := cudaprof.SpanLink{TraceID: "4bf92f3577b34da6a3ce929d0e0e4736", SpanID: "00f067aa0ba902b7", TraceState: "vendor=opaque", Attrs: map[string]any{"request.id": "known", "batch.row": 0, "slot_id": 1, "seq.pos": 7}}
		d := iket.TailDecision{RequestID: "unknown", Keep: true, SampleRate: rate, Reason: "test", Steps: []iket.TailStep{{ID: 1, StartNs: 1, EndNs: 100, RequestIDs: []string{"known", "unknown"}, RequestLinks: []cudaprof.SpanLink{link}, IKET: raw, Calibration: cal, TestDelayTicks: [2]uint64{30, 70}}}}
		status, unknownCount, linkCount := "partial", "1", 1
		if !tc.known {
			d.Steps[0].RequestLinks = nil
			status, unknownCount, linkCount = "unknown", "2", 0
		}
		var out bytes.Buffer
		if err := e.encode(context.Background(), &out, d); err != nil {
			t.Fatal(err)
		}
		spans, err := cudaprof.ReadSpansJSONL(&out)
		if err != nil || len(spans) == 0 {
			t.Fatal(err)
		}
		if _, err := cudaprof.InspectExport(spans); err != nil {
			t.Fatal(err)
		}
		delaySeen := false
		for _, s := range spans {
			if _, exists := s.Attrs["request.id"]; exists {
				t.Fatal("focused batch falsely assigned every warp", s.Attrs)
			}
			if s.Attrs["flight.request_id"] != "unknown" || s.Attrs["flight.request_context"] != status || fmt.Sprint(s.Attrs["flight.unknown_requests"]) != unknownCount {
				t.Fatalf("unknown context hidden: %+v", s)
			}
			if len(s.Links) != linkCount || linkCount > 0 && (s.Links[0].TraceID != link.TraceID || s.Links[0].SpanID != link.SpanID || s.Links[0].TraceState != "vendor=opaque") {
				t.Fatalf("W3C context lost: %+v", s.Links)
			}
			for _, parent := range []string{link.SpanID} {
				if s.ParentID == parent {
					t.Fatal("invented original-request parent")
				}
			}
			if s.Name == "flight_test_delay" {
				delaySeen = true
				if s.End-s.Start != 40 {
					t.Fatal("delay in wrong clock interval", s)
				}
			}
			if fmt.Sprint(s.Attrs["SampleRate"]) != fmt.Sprint(rate) {
				t.Fatalf("sample rate: %#v", s.Attrs)
			}
		}
		if !delaySeen {
			t.Fatal("injected device delay span missing")
		}

		// Healthy captures have their own half of the per-minute budget;
		// incidents keep all of it, whatever healthy captures have used.
		e.used, e.healthyUsed = 15000, 15000
		d.Reason = "healthy"
		if err := e.encode(context.Background(), &out, d); !errors.Is(err, iket.ErrEscalationRefused) {
			t.Fatal("healthy capture exceeded its half of the budget", err)
		}
		e.used, e.healthyUsed = 0, 0
		if err := e.encode(context.Background(), &out, d); err != nil {
			t.Fatal("healthy capture refused below its half", err)
		}
		if e.used != 0 || e.healthyUsed == 0 {
			t.Fatalf("healthy capture counted as incident=%d healthy=%d, want 0 and >0", e.used, e.healthyUsed)
		}
		d.Reason = "request_ttft"
		e.used, e.healthyUsed = 14000, 15000
		if err := e.encode(context.Background(), &out, d); err != nil {
			t.Fatal("incident refused with the total under the budget", err)
		}
		e.used, e.healthyUsed = 15000, 15000
		if err := e.encode(context.Background(), &out, d); !errors.Is(err, iket.ErrEscalationRefused) {
			t.Fatal("volume budget bypassed", err)
		}
	}
}

func TestFlightSuppressionReleasesHeaderReservations(t *testing.T) {
	for _, reason := range []string{"ring", "rate"} {
		t.Run(reason, func(t *testing.T) {
			f, _, _ := newFlightTest(t)
			tracer := newRequestTracer(requestTraceOptions{Enabled: true, Dir: t.TempDir(), MaxStepsPerSecond: 1}, true)
			tr, why := tracer.admit(traceHeaders(traceHeader, "iket"), "r", true)
			if tr == nil {
				t.Fatal(why)
			}
			rt := &serveRequestTrace{flight: f, flightSlots: make(chan int, 1)}
			if reason == "rate" {
				rt.flightSlots <- 0
				if !tracer.allowStep(time.Now()) {
					t.Fatal("failed to fill rate budget")
				}
			}
			p := &serveStepTrace{requestIDs: []string{"r"}, members: []stepTraceMember{{trace: tr, rows: 1, phase: "decode"}}}
			job := rt.plan(1, serveShape{}, p)
			if reason == "ring" && job != nil {
				t.Fatal("busy ring accepted job")
			}
			if reason == "rate" {
				if job == nil || len(job.members) != 0 {
					t.Fatal("header rate bypassed")
				}
				f.abandon(job.plan.requestIDs)
				rt.releaseSlot(job.slot)
			}
			tr.mu.Lock()
			pending := tr.pending
			tr.mu.Unlock()
			if pending != 0 {
				t.Fatal("header reservation leaked", pending)
			}
			tr.finish()
			select {
			case <-tr.done:
			case <-time.After(time.Second):
				t.Fatal("suppressed request never finished")
			}
			f.observe(continuousbatch.RequestObservation{ID: "r", Err: errors.New("test")})
			if err := f.close(); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestFlightHeaderQueueClosesSuppressedReservation(t *testing.T) {
	f, _, _ := newFlightTest(t)
	tracer := newRequestTracer(requestTraceOptions{Enabled: true, Dir: t.TempDir()}, true)
	tr, why := tracer.admit(traceHeaders(traceHeader, "iket"), "r", true)
	if tr == nil {
		t.Fatal(why)
	}
	if !tr.joinStepForPhase(1, "decode") {
		t.Fatal("reservation rejected")
	}
	q := &decodedTraceQueue{limit: 1}
	q.cond = sync.NewCond(&q.mu)
	first := &decodedTraceJob{}
	if !q.put(first) {
		t.Fatal("first job rejected")
	}
	rt := &serveRequestTrace{flight: f, queue: q}
	rt.enqueueDecoded(&decodedTraceJob{job: &serveTraceJob{members: []stepTraceMember{{trace: tr}}}})
	tr.mu.Lock()
	pending, count := tr.pending, tr.suppressed["flight_export_queue"]
	tr.mu.Unlock()
	if pending != 0 || count != 1 {
		t.Fatal("header queue did not close suppressed reservation", pending, count)
	}
	if len(q.q) != 1 {
		t.Fatal("header queue exceeded bound")
	}
	tr.finish()
	select {
	case <-tr.done:
	case <-time.After(time.Second):
		t.Fatal("suppressed header did not finish")
	}
	raw, err := os.ReadFile(tr.path)
	if err != nil {
		t.Fatal(err)
	}
	spans, err := cudaprof.ReadSpansJSONL(bytes.NewReader(raw))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := cudaprof.InspectExport(spans); err != nil {
		t.Fatal(err)
	}
	if fmt.Sprint(spans[0].Attrs["request.suppressed_steps.flight_export_queue"]) != "1" {
		t.Fatal("header suppression counter missing")
	}
	q.close()
	if _, ok := q.get(); !ok {
		t.Fatal("queued header lost during close")
	}
	if _, ok := q.get(); ok {
		t.Fatal("closed queue not drained")
	}
	if err := f.close(); err != nil {
		t.Fatal(err)
	}
}

func TestFlightUsesServingStepNumber(t *testing.T) {
	f, _, _ := newFlightTest(t)
	rt := &serveRequestTrace{flight: f, flightSlots: make(chan int, 1)}
	rt.flightSlots <- 0
	job := rt.plan(91, serveShape{}, &serveStepTrace{requestIDs: []string{"r"}})
	if job == nil || job.id != 91 || f.latest != 91 {
		t.Fatal("flight step diverged from serving step_N")
	}
	f.abandon(job.plan.requestIDs)
	rt.releaseSlot(job.slot)
	f.observe(continuousbatch.RequestObservation{ID: "r", Err: errors.New("test")})
	if err := f.close(); err != nil {
		t.Fatal(err)
	}
}

func TestFlightOverflowMarksIncomplete(t *testing.T) {
	decisions := make(chan iket.TailDecision, 1)
	f, _, _ := newFlightTestWithEncode(t, func(_ context.Context, _ io.Writer, d iket.TailDecision) error { decisions <- d; return nil })
	f.maxSteps = 1
	for id := uint64(1); id <= 2; id++ {
		if err := f.plan(id, []string{"r"}); err != nil {
			t.Fatal(err)
		}
		if err := f.record(context.Background(), iket.TailStep{ID: id, StartNs: 1, EndNs: 2, RequestIDs: []string{"r"}}, true); err != nil {
			t.Fatal(err)
		}
	}
	f.observe(continuousbatch.RequestObservation{ID: "r", TTFT: time.Second})
	if err := f.close(); err != nil {
		t.Fatal(err)
	}
	select {
	case d := <-decisions:
		if !d.Incomplete {
			t.Fatal("overflow hidden", d)
		}
	default:
		t.Fatal("no capture decision")
	}
}
func TestFlightCaptureQueueSuppression(t *testing.T) {
	var reports int
	f := &serveFlightRecorder{ready: make(chan *serveFlightRequest, 1), report: func(error) { reports++ }}
	f.enqueueLocked(&serveFlightRequest{})
	f.enqueueLocked(&serveFlightRequest{})
	if f.captureSuppressed != 1 || reports != 1 || len(f.ready) != 1 {
		t.Fatalf("suppression=%d reports=%d queued=%d", f.captureSuppressed, reports, len(f.ready))
	}
}
func TestFlightWaitsForEveryDrain(t *testing.T) {
	f := &serveFlightRecorder{requests: make(map[string]*serveFlightRequest), ready: make(chan *serveFlightRequest, 2), maxRequests: 1, maxSteps: 3, report: func(error) {}}
	for id := uint64(1); id <= 3; id++ {
		if err := f.plan(id, []string{"r"}); err != nil {
			t.Fatal(err)
		}
	}
	f.observe(continuousbatch.RequestObservation{ID: "r", TTFT: time.Second})
	for i := 0; i < 2; i++ {
		f.drained([]string{"r"})
		if len(f.ready) != 0 {
			t.Fatalf("queued after %d of3 drains", i+1)
		}
	}
	f.drained([]string{"r"})
	if len(f.ready) != 1 || len(f.requests) != 0 {
		t.Fatalf("queued=%d remaining=%d", len(f.ready), len(f.requests))
	}
}

type hostFlightCapture struct{}

func (hostFlightCapture) Capture(context.Context, *iket.Recorder, iket.TriggerRequest, func()) (iket.CaptureReport, error) {
	return iket.CaptureReport{Provider: "host_fake", Closed: true}, nil
}

// TestFlightDefaultTailAfterHealthy checks that under the serve-path default
// settings a healthy completion takes no capture, so a tail capture one
// second later is admitted rather than refused by the cooldown.
func TestFlightDefaultTailAfterHealthy(t *testing.T) {
	settings, err := servesettings.New(servesettings.Options{})
	if err != nil {
		t.Fatal(err)
	}
	opts, err := flightOptionsFromSettings(settings.Snapshot(), serveFlightOptions{})
	if err != nil {
		t.Fatal(err)
	}
	rec, err := iket.New(iket.FlightConfig{Capacity: 8})
	if err != nil {
		t.Fatal(err)
	}
	if err := rec.Start(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { rec.Stop() })
	clock := iket.NewFakeClock(time.Unix(1, 0))
	coord, err := iket.NewEscalationCoordinator(rec, opts.budgets(), iket.WithClock(clock), iket.WithResourceSampler(&iket.FakeResourceSampler{}), iket.WithCUPTINegotiator(&iket.FakeCUPTINegotiator{}), iket.WithIncidentCapture(hostFlightCapture{}))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { coord.Stop() })
	if err := coord.Arm(); err != nil {
		t.Fatal(err)
	}
	tail, err := iket.NewTailRecorder(rec, coord, opts.tailConfig(opts.Ring))
	if err != nil {
		t.Fatal(err)
	}
	// Every healthy request ID must go uncaptured, not just one lucky hash.
	healthy := make([]string, 1000)
	for i := range healthy {
		healthy[i] = fmt.Sprint("healthy-", i)
	}
	for i, members := range [][]string{healthy, {"slow"}} {
		id := uint64(i + 1)
		if _, err := tail.Record(iket.TailStep{ID: id, StartNs: int64(id) * 1000, EndNs: int64(id)*1000 + 1, RequestIDs: members}); err != nil {
			t.Fatal(err)
		}
	}
	kept := 0
	for _, id := range healthy {
		if d, _ := tail.Complete(context.Background(), id, []uint64{1}, 0, 0, false); d.Keep {
			kept++
		}
	}
	clock.Advance(time.Second)
	d, err := tail.Complete(context.Background(), "slow", []uint64{2}, 0, 0, true)
	if kept != 0 {
		t.Errorf("default settings kept %d of %d healthy requests", kept, len(healthy))
	}
	if err != nil || !d.Keep || d.Reason != "request_error" || d.Incident == nil || d.Incident.Outcome != "captured" {
		t.Fatalf("tail capture 1s after healthy completions: reason=%s keep=%v incident=%v err=%v", d.Reason, d.Keep, d.Incident != nil, err)
	}
}

// TestFlightSpanBudgetReserve drives the span budget with a fixed-seed random
// interleaving of healthy and incident captures. The total must never exceed
// the budget, healthy usage must never exceed the unreserved half, and an
// incident that fits the reserved half must always be admitted.
func TestFlightSpanBudgetReserve(t *testing.T) {
	const budget = 30000
	rng := rand.New(rand.NewPCG(1, 2))
	for round := range 200 {
		e := &flightSpanEncoder{budget: budget}
		for range 100 {
			healthy := rng.IntN(2) == 0
			count := 1 + rng.IntN(3000)
			before := e.used + e.healthyUsed
			reserveLeft := budget - budget/2 - e.used
			err := e.admitLocked(healthy, count)
			if err == nil {
				e.chargeLocked(healthy, count)
			}
			if total := e.used + e.healthyUsed; total > budget {
				t.Fatalf("round %d: total %d exceeds budget %d", round, total, budget)
			}
			if e.healthyUsed > budget/2 {
				t.Fatalf("round %d: healthy %d spent the incident reserve", round, e.healthyUsed)
			}
			if !healthy && err != nil && count <= reserveLeft {
				t.Fatalf("round %d: incident of %d refused with %d of the reserve left (total was %d)", round, count, reserveLeft, before)
			}
		}
	}
	e := &flightSpanEncoder{budget: budget, healthyUsed: 14000}
	if err := e.admitLocked(true, 1001); err == nil {
		t.Fatal("healthy capture admitted into the incident reserve")
	}
	if err := e.admitLocked(true, 1000); err != nil {
		t.Fatalf("healthy capture refused within its half: %v", err)
	}
}
