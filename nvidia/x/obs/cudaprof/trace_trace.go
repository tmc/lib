package cudaprof

import (
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime/trace"
	"sync"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/nvtx"
	host_perfetto "github.com/tmc/lib/nvidia/x/host/perfetto"
)

// SpanRecord represents a buffered trace slice for flight recording.
type SpanRecord struct {
	TrackID  uint64
	StartNs  uint64
	EndNs    uint64
	Name     string
	Category string
}

// Tracer manages trace capture, timeline tracks, and post-mortem flight recording.
type Tracer struct {
	mu           sync.Mutex
	writeMu      sync.Mutex
	pw           *host_perfetto.Writer
	streamTracks map[uintptr]uint64
	nextTrackID  uint64
	ringBuffer   []SpanRecord
	ringHead     int
	ringCap      int
}

func (t *Tracer) write(fn func() error) error {
	t.writeMu.Lock()
	defer t.writeMu.Unlock()
	return fn()
}

// New creates a Tracer writing into w.
func NewTraceCollector(w io.Writer) *Tracer {
	return &Tracer{
		pw:           host_perfetto.NewWriter(w),
		streamTracks: make(map[uintptr]uint64),
		nextTrackID:  1000,
		ringCap:      4096,
		ringBuffer:   make([]SpanRecord, 0, 4096),
	}
}

// RegisterStream creates a dedicated timeline track for a CUDA stream.
func (t *Tracer) RegisterStream(s *cuda.Stream, name string) (uint64, error) {
	t.mu.Lock()
	defer t.mu.Unlock()

	var streamKey uintptr
	if s != nil {
		streamKey = uintptr(s.Raw())
	}

	if id, exists := t.streamTracks[streamKey]; exists {
		return id, nil
	}

	t.nextTrackID++
	trackID := t.nextTrackID
	t.streamTracks[streamKey] = trackID

	if err := t.write(func() error { return t.pw.WriteTrackDescriptor(trackID, name, 0) }); err != nil {
		return 0, fmt.Errorf("cudatrace: write track descriptor: %w", err)
	}
	return trackID, nil
}

// Span executes fn while recording its host-side duration on stream's track
// and in Go runtime/trace. It does not measure GPU execution.
func (t *Tracer) Span(s *cuda.Stream, name string, category string, fn func()) error {
	var streamKey uintptr
	if s != nil {
		streamKey = uintptr(s.Raw())
	}

	t.mu.Lock()
	trackID, exists := t.streamTracks[streamKey]
	if !exists {
		t.nextTrackID++
		trackID = t.nextTrackID
		t.streamTracks[streamKey] = trackID
		if err := t.write(func() error { return t.pw.WriteTrackDescriptor(trackID, fmt.Sprintf("Stream %d", streamKey), 0) }); err != nil {
			t.mu.Unlock()
			return fmt.Errorf("cudatrace: write track descriptor: %w", err)
		}
	}
	t.mu.Unlock()

	// Go runtime region
	region := trace.StartRegion(nil, name)
	defer region.End()

	if nvtx.Enabled() {
		nvtx.RangePush(name)
		defer nvtx.RangePop()
	}

	startNs := uint64(time.Now().UnixNano())

	if err := t.write(func() error { return t.pw.WriteSliceBegin(trackID, startNs, name, category) }); err != nil {
		return err
	}

	fn()

	endNs := uint64(time.Now().UnixNano())
	if err := t.write(func() error { return t.pw.WriteSliceEnd(trackID, endNs) }); err != nil {
		return err
	}

	t.mu.Lock()
	record := SpanRecord{
		TrackID:  trackID,
		StartNs:  startNs,
		EndNs:    endNs,
		Name:     name,
		Category: category,
	}
	if len(t.ringBuffer) < t.ringCap {
		t.ringBuffer = append(t.ringBuffer, record)
	} else {
		t.ringBuffer[t.ringHead] = record
		t.ringHead = (t.ringHead + 1) % t.ringCap
	}
	t.mu.Unlock()

	return nil
}

// SpanSource is like Span and adds source and metric annotations. Its
// timestamps remain host-side and are not CUDA event measurements.
func (t *Tracer) SpanSource(
	s *cuda.Stream,
	name string,
	category string,
	sourceFile string,
	sourceLine int,
	ptxSnippet string,
	metrics map[string]any,
	fn func(),
) error {
	var streamKey uintptr
	if s != nil {
		streamKey = uintptr(s.Raw())
	}

	t.mu.Lock()
	trackID, exists := t.streamTracks[streamKey]
	if !exists {
		t.nextTrackID++
		trackID = t.nextTrackID
		t.streamTracks[streamKey] = trackID
		if err := t.write(func() error { return t.pw.WriteTrackDescriptor(trackID, fmt.Sprintf("Stream %d", streamKey), 0) }); err != nil {
			t.mu.Unlock()
			return fmt.Errorf("cudatrace: write track descriptor: %w", err)
		}
	}
	t.mu.Unlock()

	var annotations []host_perfetto.DebugAnnotation
	if sourceFile != "" {
		annotations = append(annotations, host_perfetto.NewStringAnnotation("source.file", sourceFile))
	}
	if sourceLine > 0 {
		annotations = append(annotations, host_perfetto.NewIntAnnotation("source.line", int64(sourceLine)))
	}
	if ptxSnippet != "" {
		annotations = append(annotations, host_perfetto.NewStringAnnotation("ptx.snippet", ptxSnippet))
	}

	for k, v := range metrics {
		switch val := v.(type) {
		case string:
			annotations = append(annotations, host_perfetto.NewStringAnnotation(k, val))
		case int:
			annotations = append(annotations, host_perfetto.NewIntAnnotation(k, int64(val)))
		case int64:
			annotations = append(annotations, host_perfetto.NewIntAnnotation(k, val))
		case uint64:
			annotations = append(annotations, host_perfetto.NewUintAnnotation(k, val))
		case float64:
			annotations = append(annotations, host_perfetto.NewDoubleAnnotation(k, val))
		case bool:
			annotations = append(annotations, host_perfetto.NewBoolAnnotation(k, val))
		}
	}

	var loc *host_perfetto.SourceLocation
	if sourceFile != "" || sourceLine > 0 {
		loc = &host_perfetto.SourceLocation{
			FileName:     sourceFile,
			FunctionName: name,
			LineNumber:   uint32(sourceLine),
		}
	}

	if nvtx.Enabled() {
		nvtx.RangePush(name)
		defer nvtx.RangePop()
	}

	startNs := uint64(time.Now().UnixNano())
	if err := t.write(func() error {
		return t.pw.WriteSliceBeginWithAnnotations(trackID, startNs, name, category, annotations, loc)
	}); err != nil {
		return err
	}

	fn()

	endNs := uint64(time.Now().UnixNano())
	if err := t.write(func() error { return t.pw.WriteSliceEnd(trackID, endNs) }); err != nil {
		return err
	}

	t.mu.Lock()
	record := SpanRecord{
		TrackID:  trackID,
		StartNs:  startNs,
		EndNs:    endNs,
		Name:     name,
		Category: category,
	}
	if len(t.ringBuffer) < t.ringCap {
		t.ringBuffer = append(t.ringBuffer, record)
	} else {
		t.ringBuffer[t.ringHead] = record
		t.ringHead = (t.ringHead + 1) % t.ringCap
	}
	t.mu.Unlock()

	return nil
}

// Instant writes an instantaneous marker event on the stream's timeline.
func (t *Tracer) Instant(s *cuda.Stream, name string, category string) error {
	if nvtx.Enabled() {
		nvtx.Mark(name)
	}

	var streamKey uintptr
	if s != nil {
		streamKey = uintptr(s.Raw())
	}

	t.mu.Lock()
	trackID, exists := t.streamTracks[streamKey]
	if !exists {
		t.nextTrackID++
		trackID = t.nextTrackID
		t.streamTracks[streamKey] = trackID
		if err := t.write(func() error { return t.pw.WriteTrackDescriptor(trackID, fmt.Sprintf("Stream %d", streamKey), 0) }); err != nil {
			t.mu.Unlock()
			return fmt.Errorf("cudatrace: write track descriptor: %w", err)
		}
	}
	t.mu.Unlock()

	nowNs := uint64(time.Now().UnixNano())
	return t.write(func() error { return t.pw.WriteInstant(trackID, nowNs, name, category) })
}

// RegisterTimeline creates a dedicated named timeline track, returning its unique track UUID.
func (t *Tracer) RegisterTimeline(name string, parentUUID uint64) (uint64, error) {
	t.mu.Lock()
	defer t.mu.Unlock()

	t.nextTrackID++
	trackID := t.nextTrackID
	if err := t.write(func() error { return t.pw.WriteTrackDescriptor(trackID, name, parentUUID) }); err != nil {
		return 0, fmt.Errorf("cudatrace: register timeline: %w", err)
	}
	return trackID, nil
}

// RecordSpan records an explicitly timestamped completed span. The caller owns
// timestamp calibration and ordering.
func (t *Tracer) RecordSpan(trackID uint64, startNs, endNs uint64, name, category string, annotations ...host_perfetto.DebugAnnotation) error {
	if nvtx.Enabled() {
		nvtx.Mark(name)
	}

	var loc *host_perfetto.SourceLocation
	if endNs < startNs {
		return fmt.Errorf("cudatrace: span end %d before start %d", endNs, startNs)
	}
	if err := t.write(func() error {
		return t.pw.WriteSliceBeginWithAnnotations(trackID, startNs, name, category, annotations, loc)
	}); err != nil {
		return err
	}
	if err := t.write(func() error { return t.pw.WriteSliceEnd(trackID, endNs) }); err != nil {
		return err
	}

	t.mu.Lock()
	record := SpanRecord{
		TrackID:  trackID,
		StartNs:  startNs,
		EndNs:    endNs,
		Name:     name,
		Category: category,
	}
	if len(t.ringBuffer) < t.ringCap {
		t.ringBuffer = append(t.ringBuffer, record)
	} else {
		t.ringBuffer[t.ringHead] = record
		t.ringHead = (t.ringHead + 1) % t.ringCap
	}
	t.mu.Unlock()

	return nil
}

// RegisterCounter registers a continuous counter track with units (e.g. bytes, count).
func (t *Tracer) RegisterCounter(name, unitName string, parentUUID uint64) (uint64, error) {
	t.mu.Lock()
	defer t.mu.Unlock()

	t.nextTrackID++
	counterID := t.nextTrackID
	if err := t.write(func() error { return t.pw.WriteCounterDescriptor(counterID, name, unitName, parentUUID) }); err != nil {
		return 0, fmt.Errorf("cudatrace: register counter: %w", err)
	}
	return counterID, nil
}

// RecordCounter records a numerical counter sample on counterID at timestamp tsNs.
func (t *Tracer) RecordCounter(counterID uint64, tsNs uint64, val int64) error {
	return t.write(func() error { return t.pw.WriteCounterValue(counterID, tsNs, val) })
}

// RecordDoubleCounter records a floating-point counter sample on counterID at timestamp tsNs.
func (t *Tracer) RecordDoubleCounter(counterID uint64, tsNs uint64, val float64) error {
	return t.write(func() error { return t.pw.WriteDoubleCounterValue(counterID, tsNs, val) })
}

// DumpPostMortem immediately serializes the in-memory flight recording ring buffer to dest.
// This executes safely without invoking any CUDA driver API calls even if CUcontext is invalidated.
func (t *Tracer) DumpPostMortem(dest io.Writer) error {
	t.mu.Lock()
	defer t.mu.Unlock()

	pw := host_perfetto.NewWriter(dest)

	// Write tracks
	for streamKey, trackID := range t.streamTracks {
		if err := pw.WriteTrackDescriptor(trackID, fmt.Sprintf("Stream %d (Post-Mortem)", streamKey), 0); err != nil {
			return fmt.Errorf("cudatrace: write post-mortem track descriptor: %w", err)
		}
	}

	// Dump all buffered slices
	for _, rec := range t.ringBuffer {
		if err := pw.WriteSliceBegin(rec.TrackID, rec.StartNs, rec.Name, rec.Category); err != nil {
			return fmt.Errorf("cudatrace: write post-mortem slice begin: %w", err)
		}
		if err := pw.WriteSliceEnd(rec.TrackID, rec.EndNs); err != nil {
			return fmt.Errorf("cudatrace: write post-mortem slice end: %w", err)
		}
	}

	return nil
}

// DumpToCrashFile writes post-mortem trace records to ~/tmp/cuda-crash-<timestamp>.pftrace.
func (t *Tracer) DumpToCrashFile() (string, error) {
	home, err := os.UserHomeDir()
	if err != nil {
		return "", err
	}
	dir := filepath.Join(home, "tmp")
	_ = os.MkdirAll(dir, 0755)

	path := filepath.Join(dir, fmt.Sprintf("cuda-crash-%d.pftrace", time.Now().UnixNano()))
	f, err := os.Create(path)
	if err != nil {
		return "", err
	}

	if err := t.DumpPostMortem(f); err != nil {
		f.Close()
		return "", err
	}
	if err := f.Close(); err != nil {
		return "", fmt.Errorf("cudatrace: close crash file: %w", err)
	}
	return path, nil
}
