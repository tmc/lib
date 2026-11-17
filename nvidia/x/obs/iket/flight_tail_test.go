package iket_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/iket"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsotlp"
	"io"
	"reflect"
	"testing"
	"time"
)

func newTailTest(t testing.TB, cfg iket.TailConfig) (*iket.TailRecorder, *iket.FakeClock, *iket.EscalationCoordinator) {
	t.Helper()
	rec, err := iket.New(iket.FlightConfig{Capacity: 8})
	if err != nil {
		t.Fatal(err)
	}
	if err := rec.Start(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { rec.Stop() })
	clock := iket.NewFakeClock(time.Unix(1, 0))
	budgets := iket.DefaultBudgets()
	budgets.HysteresisCount = 1
	coord, err := iket.NewEscalationCoordinator(rec, budgets, iket.WithClock(clock), iket.WithResourceSampler(&iket.FakeResourceSampler{}), iket.WithCUPTINegotiator(&iket.FakeCUPTINegotiator{}), iket.WithIncidentCapture(exampleWorkloadCapture{}))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { coord.Stop() })
	if err := coord.Arm(); err != nil {
		t.Fatal(err)
	}
	tail, err := iket.NewTailRecorder(rec, coord, cfg)
	if err != nil {
		t.Fatal(err)
	}
	return tail, clock, coord
}
func tailConfig() iket.TailConfig {
	return iket.TailConfig{MaxSteps: 4, MaxBytes: 4096, Predecessors: 2, SnapshotsPerMinute: 2, StepThreshold: 10 * time.Nanosecond, TTFTTarget: 100 * time.Millisecond, ITLTarget: 20 * time.Millisecond, SampleEvery: 100, TenantID: "test"}
}
func recordTail(t testing.TB, r *iket.TailRecorder, id uint64, delay int64) bool {
	t.Helper()
	fired, err := r.Record(iket.TailStep{ID: id, StartNs: int64(id) * 100, EndNs: int64(id)*100 + delay, RequestIDs: []string{"r"}, IKET: []byte{byte(id)}, Calibration: json.RawMessage(`{"measured":true}`)})
	if err != nil {
		t.Fatal(err)
	}
	return fired
}
func TestTailPositiveNegativeAndPredecessors(t *testing.T) {
	r, _, _ := newTailTest(t, tailConfig())
	for i := uint64(1); i < 4; i++ {
		if !recordTail(t, r, i, 10) {
			t.Fatal("threshold equality did not fire")
		}
	}
	if !recordTail(t, r, 4, 11) {
		t.Fatal("injected delay did not fire")
	}
	d, err := r.Trigger(context.Background(), "step_latency", []uint64{4})
	if err != nil {
		t.Fatal(err)
	}
	var ids []uint64
	for _, s := range d.Steps {
		ids = append(ids, s.ID)
	}
	if !reflect.DeepEqual(ids, []uint64{2, 3, 4}) || d.SampleRate != 1 || d.Incident.Outcome != "captured" {
		t.Fatalf("decision: %+v", d)
	}
	d.Steps[0].IKET[0] = 99
	_, err = r.Trigger(context.Background(), "manual", []uint64{4})
	if !errors.Is(err, iket.ErrEscalationRefused) {
		t.Fatal("cooldown not enforced", err)
	}
	if r.Stats().Suppressed != 1 {
		t.Fatal(r.Stats())
	}
}
func TestTailCompleteRules(t *testing.T) {
	for _, tc := range []struct {
		name      string
		ttft, itl time.Duration
		failed    bool
		reason    string
	}{
		{"ttft", 100 * time.Millisecond, 0, false, "request_ttft"}, {"itl", 0, 20 * time.Millisecond, false, "request_itl"}, {"error", 0, 0, true, "request_error"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r, _, _ := newTailTest(t, tailConfig())
			recordTail(t, r, 1, 1)
			d, err := r.Complete(context.Background(), "r", []uint64{1}, tc.ttft, tc.itl, tc.failed)
			if err != nil || !d.Keep || d.SampleRate != 1 || d.Reason != tc.reason {
				t.Fatalf("%+v %v", d, err)
			}
		})
	}
}
func TestTailRateLossAndOwnership(t *testing.T) {
	cfg := tailConfig()
	cfg.SampleEvery = 1
	cfg.SnapshotsPerMinute = 1
	r, clock, _ := newTailTest(t, cfg)
	s := iket.TailStep{ID: 1, StartNs: 1, EndNs: 2, RequestIDs: []string{"r"}, IKET: []byte{1}, RequestLinks: []obsotlp.SpanLink{{TraceID: "4bf92f3577b34da6a3ce929d0e0e4736", SpanID: "00f067aa0ba902b7", Attrs: map[string]any{"request.id": "r"}}}}
	if _, err := r.Record(s); err != nil {
		t.Fatal(err)
	}
	s.RequestIDs[0] = "wrong"
	s.IKET[0] = 9
	s.RequestLinks[0].TraceID = "mutated"
	s.RequestLinks[0].Attrs["request.id"] = "mutated"
	d, err := r.Complete(context.Background(), "r", []uint64{1, 99}, 0, 0, false)
	if err != nil || !d.Incomplete || d.Steps[0].IKET[0] != 1 || d.Steps[0].RequestLinks[0].TraceID != "4bf92f3577b34da6a3ce929d0e0e4736" || d.Steps[0].RequestLinks[0].Attrs["request.id"] != "r" {
		t.Fatalf("%+v %v", d, err)
	}
	clock.Advance(6 * time.Second)
	if _, err := r.Complete(context.Background(), "r", []uint64{1}, 0, 0, false); !errors.Is(err, iket.ErrEscalationRefused) {
		t.Fatal(err)
	}
	clock.Advance(time.Minute)
	if _, err := r.Trigger(context.Background(), "manual", []uint64{1}); err != nil {
		t.Fatal(err)
	}
	for i := uint64(2); i < 8; i++ {
		recordTail(t, r, i, 1)
	}
	if r.Stats().Evicted != 3 || r.Stats().RetainedSteps != 4 {
		t.Fatal(r.Stats())
	}
	d, err = r.Complete(context.Background(), "r", []uint64{1}, time.Second, 0, false)
	if err == nil || !d.Incomplete {
		t.Fatal("lost step hidden", d, err)
	}
}
func TestTailHealthySamplingAndBytes(t *testing.T) {
	r, _, coord := newTailTest(t, tailConfig())
	recordTail(t, r, 1, 1)
	discarded := false
	for i := 0; i < 100; i++ {
		d, err := r.Complete(context.Background(), fmt.Sprint(i), nil, 0, 0, false)
		if !d.Keep {
			if err != nil || d.SampleRate != 100 {
				t.Fatal(d, err)
			}
			discarded = true
			break
		}
	}
	if !discarded || len(coord.History()) != 0 {
		t.Fatal("healthy negative control captured")
	}
	if _, err := r.Record(iket.TailStep{ID: 2, IKET: make([]byte, 5000)}); err == nil {
		t.Fatal("oversize accepted")
	}
	if st := r.Stats(); st.RetainedBytes != 0 || st.Oversized != 1 {
		t.Fatal(st)
	}
	if _, err := r.Record(iket.TailStep{ID: 1}); err == nil {
		t.Fatal("nonmonotone accepted")
	}
}

func ExampleTailRecorder_Record() {
	// Drain completion must precede Record; no GPU operation occurs in this example.
	rec, _ := iket.New(iket.FlightConfig{Capacity: 8})
	defer rec.Stop()
	coord, _ := iket.NewEscalationCoordinator(rec, iket.DefaultBudgets())
	defer coord.Stop()
	tail, _ := iket.NewTailRecorder(rec, coord, iket.TailConfig{MaxSteps: 4, MaxBytes: 4096, Predecessors: 1, SnapshotsPerMinute: 1, SampleEvery: 100, TenantID: "example", StepThreshold: time.Millisecond})
	fired, err := tail.Record(iket.TailStep{ID: 1, StartNs: 1, EndNs: 2})
	fmt.Println(fired, err, tail.Stats().RetainedSteps)
	// Output: false <nil> 1
}

func TestTailEncodingDoesNotBlockRetention(t *testing.T) {
	started := make(chan struct{})
	release := make(chan struct{})
	cfg := tailConfig()
	cfg.EncodeSnapshot = func(ctx context.Context, w io.Writer, d iket.TailDecision) error {
		close(started)
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-release:
			_, err := io.WriteString(w, "{}\n")
			return err
		}
	}
	r, _, _ := newTailTest(t, cfg)
	recordTail(t, r, 1, 1)
	done := make(chan error, 1)
	go func() { _, err := r.Trigger(context.Background(), "manual", []uint64{1}); done <- err }()
	<-started
	recorded := make(chan struct{})
	go func() { recordTail(t, r, 2, 1); close(recorded) }()
	select {
	case <-recorded:
	case <-time.After(time.Second):
		close(release)
		t.Fatal("snapshot blocked retention")
	}
	close(release)
	if err := <-done; err != nil {
		t.Fatal(err)
	}
}

func ExampleNewTailRecorder() {
	rec, _ := iket.New(iket.FlightConfig{Capacity: 8})
	defer rec.Stop()
	coord, _ := iket.NewEscalationCoordinator(rec, iket.DefaultBudgets())
	defer coord.Stop()
	tail, err := iket.NewTailRecorder(rec, coord, iket.TailConfig{MaxSteps: 4, MaxBytes: 4096, Predecessors: 1, SnapshotsPerMinute: 1, SampleEvery: 100, TenantID: "example"})
	fmt.Println(tail != nil, err)
	// Output: true <nil>
}

func TestTailGapNeverSubstitutesOlderPredecessor(t *testing.T) {
	r, _, _ := newTailTest(t, tailConfig())
	recordTail(t, r, 1, 1)
	recordTail(t, r, 2, 1)
	recordTail(t, r, 4, 11)
	d, err := r.Trigger(context.Background(), "step_latency", []uint64{4})
	if err != nil {
		t.Fatal(err)
	}
	var ids []uint64
	for _, s := range d.Steps {
		ids = append(ids, s.ID)
	}
	if !d.Incomplete || !reflect.DeepEqual(ids, []uint64{2, 4}) {
		t.Fatalf("missing step 3 hidden or replaced: %+v", d)
	}
}

func TestTailHealthyDoesNotStarveIncident(t *testing.T) {
	cfg := tailConfig()
	cfg.SampleEvery = 1
	cfg.SnapshotsPerMinute = 1
	r, clock, _ := newTailTest(t, cfg)
	recordTail(t, r, 1, 1)
	healthy, err := r.Complete(context.Background(), "r", []uint64{1}, 0, 0, false)
	if err != nil || healthy.Incident == nil {
		t.Fatalf("healthy: %+v %v", healthy, err)
	}
	clock.Advance(time.Second)
	tail, err := r.Complete(context.Background(), "r", []uint64{1}, cfg.TTFTTarget, 0, false)
	if err != nil || tail.Incident == nil || tail.Incident.Outcome != "captured" {
		t.Fatalf("tail after healthy: %+v %v", tail, err)
	}
}

// TestTailHealthyNeverRefusesIncidents fills the healthy share of the
// hourly maximum (DefaultBudgets: 30 per hour, healthy half of it) and then
// sends 40 incidents in the same hour. Incidents keep the whole maximum.
func TestTailHealthyNeverRefusesIncidents(t *testing.T) {
	cfg := tailConfig()
	cfg.SampleEvery = 1
	cfg.SnapshotsPerMinute = 60
	r, clock, _ := newTailTest(t, cfg)
	var id uint64
	capture := func(req string, failed bool) bool {
		t.Helper()
		id++
		if _, err := r.Record(iket.TailStep{ID: id, StartNs: int64(id) * 100, EndNs: int64(id)*100 + 1, RequestIDs: []string{req}}); err != nil {
			t.Fatal(err)
		}
		clock.Advance(6 * time.Second) // past both cooldowns
		d, err := r.Complete(context.Background(), req, []uint64{id}, 0, 0, failed)
		return err == nil && d.Incident != nil && d.Incident.Outcome == "captured"
	}
	healthy, incidents := 0, 0
	for i := range 40 {
		if capture(fmt.Sprint("h", i), false) {
			healthy++
		}
	}
	for i := range 40 {
		if capture(fmt.Sprint("e", i), true) {
			incidents++
		}
	}
	if healthy != 15 || incidents != 30 {
		t.Fatalf("captured %d healthy and %d of 40 incidents in one hour, want 15 and 30", healthy, incidents)
	}
}

func TestTailHealthySampleZeroKeepsNone(t *testing.T) {
	cfg := tailConfig()
	cfg.SampleEvery = 0
	r, _, coord := newTailTest(t, cfg)
	recordTail(t, r, 1, 1)
	for i := range 1000 {
		d, err := r.Complete(context.Background(), fmt.Sprint(i), []uint64{1}, 0, 0, false)
		if err != nil || d.Keep || d.Reason != "healthy" {
			t.Fatalf("request %d: %+v %v", i, d, err)
		}
	}
	if len(coord.History()) != 0 {
		t.Fatal("SampleEvery 0 captured a healthy request")
	}
	if d, err := r.Complete(context.Background(), "r", []uint64{1}, 100*time.Millisecond, 0, false); err != nil || !d.Keep || d.Reason != "request_ttft" {
		t.Fatalf("tail with SampleEvery 0: %+v %v", d, err)
	}
}
