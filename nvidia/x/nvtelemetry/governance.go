package nvtelemetry

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"
	"sync"
)

// CapturePolicy is an opt-in, bounded NVIDIA capture profile. It authorizes
// only the listed device UUIDs. The source must already be configured to that
// exact set; filtering after a broad hardware query is not target isolation.
// No environment, command line, model input or credential data is collected.
type CapturePolicy struct {
	Version        int             `json:"version"`
	SourceID       string          `json:"source_id"`
	AllowedDevices []string        `json:"allowed_devices"`
	MaxReadings    int             `json:"max_readings"`
	MaxSampleBytes int             `json:"max_sample_bytes"`
	Collector      CollectorConfig `json:"collector"`
}

// Validate checks a capture policy before the sampler or collector starts.
func (p CapturePolicy) Validate() error {
	if p.Version != 1 || p.SourceID == "" || len(p.SourceID) > 128 || len(p.AllowedDevices) == 0 || len(p.AllowedDevices) > 1024 || p.MaxReadings <= 0 || p.MaxReadings > 1<<20 || p.MaxSampleBytes <= 0 || p.MaxSampleBytes > 64<<20 {
		return fmt.Errorf("invalid capture policy identity or limits")
	}
	seen := make(map[string]bool)
	for _, id := range p.AllowedDevices {
		if id == "" || len(id) > 256 || seen[id] {
			return fmt.Errorf("invalid or duplicate allowed device")
		}
		seen[id] = true
	}
	c := p.Collector
	if c.IntervalNanos <= 0 || c.MaxDurationNanos < 0 || c.MaxRecordBudget <= 0 || c.MaxRecordBudget > 1<<20 || c.MaxByteBudget <= 0 || c.MaxByteBudget > 256<<20 || c.MaxBufferedRecords <= 0 || c.MaxBufferedRecords > c.MaxRecordBudget || (c.BudgetPolicy != BudgetPolicyFail && c.BudgetPolicy != BudgetPolicyDrop) {
		return fmt.Errorf("capture policy requires explicit bounded collector configuration")
	}
	return nil
}

// ReadCapturePolicy reads one strict version 1 profile with a bounded size.
func ReadCapturePolicy(r io.Reader, maxBytes int64) (*CapturePolicy, error) {
	if r == nil {
		return nil, fmt.Errorf("capture policy reader is nil")
	}
	if maxBytes <= 0 || maxBytes > 1<<20 {
		return nil, fmt.Errorf("invalid capture policy byte limit")
	}
	b, err := io.ReadAll(io.LimitReader(r, maxBytes+1))
	if err != nil {
		return nil, fmt.Errorf("read capture policy: %w", err)
	}
	if int64(len(b)) > maxBytes {
		return nil, fmt.Errorf("capture policy exceeds byte limit")
	}
	var p CapturePolicy
	if err := decodeOperationsJSON(b, &p); err != nil {
		return nil, fmt.Errorf("decode capture policy: %w", err)
	}
	if err := p.Validate(); err != nil {
		return nil, err
	}
	return &p, nil
}

// CaptureRegistry prevents duplicate governed capture of a GPU in one
// process. Its zero value is usable. It is not a cross-process lock, tenant
// authorization system or replacement for a native GPU lease.
type CaptureRegistry struct {
	mu      sync.Mutex
	devices map[string]*GovernedSampler
}

// GovernedSampler wraps an already target-scoped Sampler for use by Collector.
// It bounds each returned batch, rejects identity changes, and serializes
// sampling without queueing. Close cancels in-flight work and retains registry
// ownership until Sample returns. Sources must honor context cancellation;
// cancellation does not establish device completion.
// Use CaptureRegistry.NewSampler; the zero value is not a usable sampler.
// GovernedSampler is safe for concurrent use.
type GovernedSampler struct {
	mu       sync.Mutex
	source   Sampler
	clock    Clock
	policy   CapturePolicy
	registry *CaptureRegistry
	devices  []DeviceMetadata
	busy     bool
	closed   bool
	cancel   context.CancelFunc
	done     chan struct{}
	stats    CaptureStatus
}

// CaptureStatus contains collector self-observation, not device health.
type CaptureStatus struct {
	Closed                 bool
	InFlight               bool
	SuccessfulQueries      uint64
	FailedQueries          uint64
	LastSuccessNanos       int64
	HasLastSuccess         bool
	LastQueryDurationNanos int64
	SuppressedDiagnostics  uint64
	LastQueryFailed        bool
}

// NewSampler acquires process-local ownership of the policy's devices.
// Source metadata must describe precisely the allowed set before any sample.
// The caller still owns the underlying sampler and any NVML initialization.
func (r *CaptureRegistry) NewSampler(source Sampler, clock Clock, p CapturePolicy) (*GovernedSampler, error) {
	if r == nil || source == nil || clock == nil {
		return nil, fmt.Errorf("capture registry, source and clock are required")
	}
	if err := p.Validate(); err != nil {
		return nil, err
	}
	p.AllowedDevices = append([]string(nil), p.AllowedDevices...)
	devices := source.Devices()
	if err := checkCaptureDevices(devices, p.AllowedDevices); err != nil {
		return nil, err
	}
	s := &GovernedSampler{source: source, clock: clock, policy: p, registry: r, devices: cloneCaptureDevices(devices)}
	for i := range s.devices {
		s.stats.SuppressedDiagnostics += uint64(len(s.devices[i].Warnings))
		s.devices[i].Warnings = nil
		for j := range s.devices[i].MetadataFailures {
			if s.devices[i].MetadataFailures[j].Error != "" {
				s.stats.SuppressedDiagnostics++
			}
			s.devices[i].MetadataFailures[j].Error = ""
		}
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.devices == nil {
		r.devices = make(map[string]*GovernedSampler)
	}
	for _, id := range p.AllowedDevices {
		if r.devices[id] != nil {
			return nil, fmt.Errorf("device %q already has a governed collector", id)
		}
	}
	for _, id := range p.AllowedDevices {
		r.devices[id] = s
	}
	return s, nil
}

func checkCaptureDevices(devices []DeviceMetadata, allowed []string) error {
	if len(devices) != len(allowed) {
		return fmt.Errorf("sampler is not scoped to allowed devices")
	}
	seen := make(map[string]bool)
	for _, d := range devices {
		if d.UUID == "" || seen[d.UUID] {
			return fmt.Errorf("invalid sampler identity")
		}
		seen[d.UUID] = true
	}
	for _, id := range allowed {
		if !seen[id] {
			return fmt.Errorf("sampler device is outside target allowlist")
		}
	}
	return nil
}

// Devices returns the target-scoped metadata with independent slice/map storage.
func (s *GovernedSampler) Devices() []DeviceMetadata {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return cloneCaptureDevices(s.devices)
}

func cloneCaptureDevices(devices []DeviceMetadata) []DeviceMetadata {
	out := append([]DeviceMetadata(nil), devices...)
	for i := range out {
		out[i].Warnings = append([]string(nil), out[i].Warnings...)
		out[i].MetadataFailures = append([]MetadataFailure(nil), out[i].MetadataFailures...)
		out[i].FieldCapabilities = append([]string(nil), out[i].FieldCapabilities...)
		if out[i].FieldStatuses != nil {
			m := make(map[string]string, len(out[i].FieldStatuses))
			for k, v := range out[i].FieldStatuses {
				m[k] = v
			}
			out[i].FieldStatuses = m
		}
	}
	return out
}

// Sample implements Sampler with no queue or background capture. Rejected
// batches are never returned to Collector's writer or sample hook.
func (s *GovernedSampler) Sample(ctx context.Context) (readings []Reading, err error) {
	if s == nil || s.source == nil {
		return nil, fmt.Errorf("governed sampler is uninitialized")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	s.mu.Lock()
	if s.closed || s.busy {
		s.mu.Unlock()
		return nil, fmt.Errorf("governed sampler is closed or busy")
	}
	ctx, cancel := context.WithCancel(ctx)
	s.busy = true
	s.cancel = cancel
	s.done = make(chan struct{})
	start := s.clock.NowMonotonic()
	s.mu.Unlock()
	defer func() {
		cancel()
		end := s.clock.NowMonotonic()
		if start < 0 || end < start || end < 0 {
			readings = nil
			if err == nil {
				err = fmt.Errorf("collector clock moved backwards")
			}
		}
		s.mu.Lock()
		s.busy = false
		s.cancel = nil
		if start >= 0 && end >= start {
			s.stats.LastQueryDurationNanos = end - start
		}
		if err != nil {
			s.stats.FailedQueries++
		} else {
			s.stats.SuccessfulQueries++
			s.stats.LastSuccessNanos = end
			s.stats.HasLastSuccess = true
		}
		s.stats.LastQueryFailed = err != nil
		closed := s.closed
		close(s.done)
		s.mu.Unlock()
		if closed {
			s.release()
		}
	}()
	if err := checkCaptureDevices(s.source.Devices(), s.policy.AllowedDevices); err != nil {
		return nil, err
	}
	readings, err = s.source.Sample(ctx)
	if err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := checkCaptureDevices(s.source.Devices(), s.policy.AllowedDevices); err != nil {
		return nil, err
	}
	if len(readings) > s.policy.MaxReadings {
		return nil, fmt.Errorf("sample exceeds reading limit")
	}
	allowed := make(map[string]bool)
	for _, id := range s.policy.AllowedDevices {
		allowed[id] = true
	}
	for _, reading := range readings {
		if !allowed[reading.DeviceUUID] {
			return nil, fmt.Errorf("sample device is outside target allowlist")
		}
		if reading.UnavailableReason != "" && !safeUnavailableReason(reading.UnavailableReason) {
			return nil, fmt.Errorf("sample has an unsupported unavailable reason")
		}
	}
	// Check string extents before JSON allocates another copy of the batch.
	stringBytes := 0
	for _, reading := range readings {
		for _, value := range []string{reading.Name, reading.Unit, reading.Backend, reading.DeviceUUID, reading.Evidence, reading.UnavailableReason, reading.SourceTimestampDomain} {
			if len(value) > s.policy.MaxSampleBytes-stringBytes {
				return nil, fmt.Errorf("sample exceeds byte limit")
			}
			stringBytes += len(value)
		}
	}
	b, err := json.Marshal(readings)
	if err != nil {
		return nil, fmt.Errorf("encode governed sample: %w", err)
	}
	if len(b) > s.policy.MaxSampleBytes {
		return nil, fmt.Errorf("sample exceeds byte limit")
	}
	return append([]Reading(nil), readings...), nil
}

func safeUnavailableReason(reason string) bool {
	switch reason {
	case ReasonUnsupported, ReasonPermissionDenied, ReasonGPULost, ReasonBlank, ReasonStale, ReasonQueryFailure, ReasonGapExceeded, ReasonCounterReset, ReasonZeroTokens, ReasonMisalignedClock:
		return true
	}
	return false
}

// Status returns a coherent snapshot of bounded collector self-observation.
func (s *GovernedSampler) Status() CaptureStatus {
	if s == nil {
		return CaptureStatus{Closed: true}
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	status := s.stats
	status.Closed = s.closed
	status.InFlight = s.busy
	return status
}

// Close prevents new queries, cancels the current query and waits for its
// return, bounded by ctx. A timeout retains ownership until the query returns;
// it never permits a second collector to race an unfinished source.
func (s *GovernedSampler) Close(ctx context.Context) error {
	if s == nil || s.registry == nil {
		return fmt.Errorf("governed sampler is uninitialized")
	}
	s.mu.Lock()
	s.closed = true
	busy, done := s.busy, s.done
	if s.cancel != nil {
		s.cancel()
	}
	s.mu.Unlock()
	if busy {
		select {
		case <-done:
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	s.release()
	return nil
}

func (s *GovernedSampler) release() {
	r := s.registry
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, id := range s.policy.AllowedDevices {
		if r.devices[id] == s {
			delete(r.devices, id)
		}
	}
}

// SafeCaptureLabels selects explicit non-sensitive identity labels before
// storage/export. It accepts only job_id, namespace, executable and stack_symbol
// values with a conservative character set. Arbitrary command/environment and
// diagnostic text are unsupported; this is not general secret detection.
func SafeCaptureLabels(input map[string]string, allowed []string) (map[string]string, error) {
	if len(input) > 64 || len(allowed) > 4 {
		return nil, fmt.Errorf("capture labels exceed limits")
	}
	out := make(map[string]string)
	for _, key := range allowed {
		if key != "job_id" && key != "namespace" && key != "executable" && key != "stack_symbol" {
			return nil, fmt.Errorf("unsupported capture label %q", key)
		}
		value, ok := input[key]
		if !ok {
			continue
		}
		if len(value) > 256 || strings.Contains(strings.ToLower(value), "token") || strings.Contains(strings.ToLower(value), "password") || strings.Contains(strings.ToLower(value), "secret") {
			return nil, fmt.Errorf("unsafe capture label %q", key)
		}
		for _, c := range value {
			if !(c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' || strings.ContainsRune("._:/-", c)) {
				return nil, fmt.Errorf("unsafe capture label %q", key)
			}
		}
		out[key] = value
	}
	return out, nil
}

// Ready reports query readiness against this sampler's monotonic clock.
// Unavailable optional fields do not make a successful query fail readiness.
func (s *GovernedSampler) Ready(nowNanos, maxAgeNanos int64) error {
	status := s.Status()
	if status.Closed {
		return errors.New("governed sampler is closed")
	}
	if status.LastQueryFailed {
		return errors.New("governed sampler last query failed")
	}
	if !status.HasLastSuccess || nowNanos < status.LastSuccessNanos || maxAgeNanos < 0 || nowNanos-status.LastSuccessNanos > maxAgeNanos {
		return errors.New("governed sampler has no fresh successful query")
	}
	return nil
}
