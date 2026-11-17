package iket

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsotlp"
	"io"
	"sync"
	"time"
	// TailConfig sets explicit retention, capture and healthy sampling bounds.
	// Healthy samples and incidents each have SnapshotsPerMinute reservations;
	// healthy work cannot consume the incident cooldown or rate reservation.
	// Thresholds fire at or above their target; zero disables the corresponding latency trigger.
	// SampleEvery keeps one healthy request in SampleEvery; zero keeps none.
)

type TailConfig struct {
	// EncodeSnapshot optionally writes an offline spans JSONL artifact on selection.
	// It must honor ctx; output and total preparation+capture time are bounded by
	// the coordinator's byte and duration budgets. It runs only on selected captures.
	EncodeSnapshot                                       func(context.Context, io.Writer, TailDecision) error
	MaxSteps, MaxBytes, Predecessors, SnapshotsPerMinute int
	StepThreshold, TTFTTarget, ITLTarget                 time.Duration
	SampleEvery                                          uint64
	TenantID                                             string
}

// TailStep is a completed asynchronously drained device buffer with batch links.
// IDs are positive, monotonically increasing serving step numbers; gaps record
// lost steps. Times use one host clock. Calibration contains the measured lane48 calibration.
type TailStep struct {
	// RequestLinks contains only known, frozen request span contexts and their
	// proven row bindings. Absent request context stays absent, never synthesized.
	RequestLinks []obsotlp.SpanLink `json:"request_links,omitempty"`
	// TestDelayTicks is a measured globaltimer bracket from an explicit spin-kernel control.
	TestDelayTicks [2]uint64       `json:"test_delay_ticks,omitempty"`
	ID             uint64          `json:"id"`
	StartNs        int64           `json:"start_ns"`
	EndNs          int64           `json:"end_ns"`
	RequestIDs     []string        `json:"request_ids"`
	IKET           []byte          `json:"iket"`
	Calibration    json.RawMessage `json:"calibration"`
}

// TailDecision separates selection from capture admission. SampleRate applies to
// every exported span of the selected request. Incomplete exposes evicted steps.
type TailDecision struct {
	RequestID  string           `json:"request_id,omitempty"`
	Keep       bool             `json:"keep"`
	SampleRate uint64           `json:"sample_rate"`
	Reason     string           `json:"reason"`
	Incomplete bool             `json:"incomplete"`
	Steps      []TailStep       `json:"steps,omitempty"`
	Incident   *IncidentReceipt `json:"incident,omitempty"`
}

// TailStats counts payload retention and all capture refusals and failures.
type TailStats struct {
	RetainedBytes, RetainedSteps           int
	Evicted, Oversized, Suppressed, Failed uint64
}

type tailEntry struct {
	step TailStep
	size int
}

// TailRecorder retains completed steps in host memory. Device allocation and
// asynchronous drain ownership belong to the caller. Its zero value is unusable.
// Capture calls are serialized without blocking retention. Use one
// instance per Recorder; the caller arms the supplied EscalationCoordinator.
type TailRecorder struct {
	captureMu       sync.Mutex
	mu              sync.Mutex
	cfg             TailConfig
	rec             *Recorder
	coordinator     *EscalationCoordinator
	entries         []tailEntry
	stats           TailStats
	lastID          uint64
	haveID          bool
	minute          time.Time
	attempts        int
	healthyAttempts int
}

// NewTailRecorder creates a bounded host recorder backed by rec's coordinator.
func NewTailRecorder(rec *Recorder, coordinator *EscalationCoordinator, cfg TailConfig) (*TailRecorder, error) {
	if rec == nil || coordinator == nil || coordinator.recorder != rec || cfg.MaxSteps <= 0 || cfg.MaxBytes <= 0 || cfg.Predecessors < 0 || cfg.Predecessors >= cfg.MaxSteps || cfg.SnapshotsPerMinute <= 0 || cfg.TenantID == "" || len(cfg.TenantID) > 256 || cfg.StepThreshold < 0 || cfg.TTFTTarget < 0 || cfg.ITLTarget < 0 {
		return nil, errors.New("cudaflightrecorder: invalid tail recorder configuration")
	}
	return &TailRecorder{rec: rec, coordinator: coordinator, cfg: cfg}, nil
}

// Record copies a completed step and reports whether its latency threshold fired.
// Oversized steps evict history and report loss, never substituting old history.
func (t *TailRecorder) Record(step TailStep) (bool, error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	if step.ID == 0 || step.EndNs < step.StartNs || step.StartNs < 0 || t.haveID && step.ID <= t.lastID || len(step.Calibration) > 0 && !json.Valid(step.Calibration) {
		return false, errors.New("cudaflightrecorder: invalid tail step")
	}
	raw, err := json.Marshal(step)
	if err != nil {
		return false, err
	}
	t.haveID = true
	t.lastID = step.ID
	for len(t.entries) > 0 && (len(t.entries) >= t.cfg.MaxSteps || t.stats.RetainedBytes+len(raw) > t.cfg.MaxBytes) {
		t.stats.RetainedBytes -= t.entries[0].size
		t.entries[0] = tailEntry{}
		t.entries = t.entries[1:]
		t.stats.Evicted++
	}
	t.stats.RetainedSteps = len(t.entries)
	if len(raw) > t.cfg.MaxBytes {
		t.stats.Oversized++
		return false, errors.New("cudaflightrecorder: tail step exceeds retained byte limit")
	}
	var owned TailStep
	if err := json.Unmarshal(raw, &owned); err != nil {
		return false, err
	}
	t.entries = append(t.entries, tailEntry{owned, len(raw)})
	t.stats.RetainedBytes += len(raw)
	t.stats.RetainedSteps = len(t.entries)
	return t.cfg.StepThreshold > 0 && time.Duration(step.EndNs-step.StartNs) >= t.cfg.StepThreshold, nil
}

// Complete selects a request at completion. ids names every participating step;
// missing or mismatched batch links are reported through Incomplete. Error and
// tail requests always have SampleRate=1; healthy requests use a stable ID hash.
func (t *TailRecorder) Complete(ctx context.Context, id string, ids []uint64, ttft, maxITL time.Duration, failed bool) (TailDecision, error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	if id == "" || len(id) > 256 || ttft < 0 || maxITL < 0 {
		return TailDecision{}, errors.New("cudaflightrecorder: invalid tail request")
	}
	d := TailDecision{RequestID: id, SampleRate: t.cfg.SampleEvery, Reason: "healthy"}
	switch {
	case failed:
		d.Reason = "request_error"
	case t.cfg.TTFTTarget > 0 && ttft >= t.cfg.TTFTTarget:
		d.Reason = "request_ttft"
	case t.cfg.ITLTarget > 0 && maxITL >= t.cfg.ITLTarget:
		d.Reason = "request_itl"
	}
	if d.Reason != "healthy" {
		d.Keep = true
		d.SampleRate = 1
	} else if t.cfg.SampleEvery > 0 {
		h := sha256.Sum256([]byte(id))
		d.Keep = binary.BigEndian.Uint64(h[:8])%t.cfg.SampleEvery == 0
	}
	if !d.Keep {
		return d, nil
	}
	return t.capture(ctx, d, id, ids)
}

// Trigger captures explicit steps for a "step_latency" or "manual" trigger.
// Both paths enforce coordinator admission, cooldown, duration and byte budgets.
func (t *TailRecorder) Trigger(ctx context.Context, reason string, ids []uint64) (TailDecision, error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	if reason != "step_latency" && reason != "manual" {
		return TailDecision{}, errors.New("cudaflightrecorder: invalid tail trigger reason")
	}
	return t.capture(ctx, TailDecision{Keep: true, SampleRate: 1, Reason: reason}, "", ids)
}

func (t *TailRecorder) capture(ctx context.Context, d TailDecision, id string, ids []uint64) (TailDecision, error) {
	if ctx == nil {
		return d, errors.New("cudaflightrecorder: nil tail context")
	}
	selected := make([]bool, len(t.entries))
	for _, sid := range ids {
		found := false
		for _, e := range t.entries {
			if e.step.ID != sid {
				continue
			}
			if id != "" {
				member := false
				for _, r := range e.step.RequestIDs {
					if r == id {
						member = true
						break
					}
				}
				if !member {
					continue
				}
			}
			found = true
			low := uint64(1)
			if sid > uint64(t.cfg.Predecessors) {
				low = sid - uint64(t.cfg.Predecessors)
			}
			present := uint64(0)
			for j, predecessor := range t.entries {
				if predecessor.step.ID >= low && predecessor.step.ID <= sid {
					selected[j] = true
					present++
				}
			}
			if present != sid-low+1 {
				d.Incomplete = true
			}
			break
		}
		if !found {
			d.Incomplete = true
		}
	}
	for i, yes := range selected {
		if yes {
			raw, _ := json.Marshal(t.entries[i].step)
			var step TailStep
			_ = json.Unmarshal(raw, &step)
			d.Steps = append(d.Steps, step)
		}
	}
	if len(d.Steps) == 0 {
		t.stats.Suppressed++
		return d, errors.New("cudaflightrecorder: no retained participating steps")
	}
	now := t.coordinator.clock.Now()
	if t.minute.IsZero() || now.Sub(t.minute) >= time.Minute {
		t.minute = now
		t.attempts = 0
		t.healthyAttempts = 0
	}
	attempts := &t.attempts
	if d.Reason == "healthy" {
		attempts = &t.healthyAttempts
	}
	if *attempts >= t.cfg.SnapshotsPerMinute {
		t.stats.Suppressed++
		return d, fmt.Errorf("%w: tail snapshots per minute", ErrEscalationRefused)
	}
	*attempts++
	// Selection owns its bytes; release retention while the snapshot is encoded.
	// A separate lock serializes transient Recorder attachments across captures.
	t.mu.Unlock()
	t.captureMu.Lock()
	defer func() { t.captureMu.Unlock(); t.mu.Lock() }()
	ctx, cancel := context.WithTimeout(ctx, t.coordinator.budgets.MaxCaptureDuration)
	defer cancel()
	if encode := t.cfg.EncodeSnapshot; encode != nil {
		var spans bytes.Buffer
		writer := &byteCountingWriter{w: &spans, limit: t.coordinator.budgets.MaxRetainedBytes}
		if err := encode(ctx, writer, d); err != nil {
			t.mu.Lock()
			if errors.Is(err, ErrEscalationRefused) {
				t.stats.Suppressed++
			} else {
				t.stats.Failed++
			}
			t.mu.Unlock()
			return d, err
		}
		t.rec.AttachFile("tail_spans.jsonl", spans.Bytes())
		defer t.rec.DetachFile("tail_spans.jsonl")
	}
	raw, err := json.Marshal(d)
	if err != nil {
		return d, err
	}
	t.rec.AttachFile("tail_steps.json", raw)
	defer t.rec.DetachFile("tail_steps.json")
	d.Incident, err = t.coordinator.trigger(ctx, TriggerRequest{TenantID: t.cfg.TenantID, Reason: d.Reason, MetricName: "tail_capture", MetricValue: 1, Details: map[string]string{"request_id": id, "sample_rate": fmt.Sprint(d.SampleRate), "incomplete": fmt.Sprint(d.Incomplete)}}, d.Reason == "healthy")
	if err != nil {
		t.mu.Lock()
		if errors.Is(err, ErrEscalationRefused) {
			t.stats.Suppressed++
		} else {
			t.stats.Failed++
		}
		t.mu.Unlock()
	}
	return d, err
}

// Stats returns payload retention and cumulative loss counts. MaxBytes covers
// encoded step payloads, excluding Go bookkeeping and transient capture copies.
func (t *TailRecorder) Stats() TailStats { t.mu.Lock(); defer t.mu.Unlock(); return t.stats }
