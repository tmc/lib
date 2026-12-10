package cudaprof

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"os/signal"
	"runtime/pprof"
	"slices"
	"sort"
	"sync"
	"syscall"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/host/timing"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

var (
	// ErrEmptyStepCapture reports that a step capture completed with zero
	// device kernel or memory activity records.
	ErrEmptyStepCapture = errors.New("cudaprof: empty step capture")

	// ErrUnattributedStep reports that a step capture required op-attributed
	// device records, or disallowed unattributed records, and failed that check.
	ErrUnattributedStep = errors.New("cudaprof: step has no attributed op records")

	// ErrStepLosses reports that CUPTI dropped activity records during the step.
	ErrStepLosses = errors.New("cudaprof: step capture dropped activity records")
)

// DoOp calls [Do] with an "op" label set to opName.
func DoOp(ctx context.Context, opName string, f func(ctx context.Context)) {
	Do(ctx, Labels("op", opName), f)
}

// StepConfig configures an in-process [StepProfiler] or [AnalyzeStepRecordsWithConfig].
type StepConfig struct {
	// CorrelationKind is the CUPTI external correlation namespace pushed by Do.
	// When zero, Custom0 is used.
	CorrelationKind cupti.ExternalCorrelationKind

	// OpLabel is the pprof label key naming the operation (for example "op").
	// When empty, "op" is used.
	OpLabel string

	// StepLabel is the pprof label key naming the step index (for example "step").
	// When empty, "step" is used.
	StepLabel string

	// RequireMatchedOps makes EndStep/Stop and AnalyzeStepRecordsWithConfig fail
	// with ErrUnattributedStep when zero device records are attributed to an OpLabel.
	RequireMatchedOps bool

	// DisallowUnattributed makes EndStep/Stop and AnalyzeStepRecordsWithConfig fail
	// with ErrUnattributedStep when any device record has an empty OpLabel.
	DisallowUnattributed bool

	// DisableGraphNodeTracking disables automatic CUPTI resource callback
	// tracking for CUDA graph node creation and cloning in StartStepProfiler.
	DisableGraphNodeTracking bool

	// RequireGraphNodeAttribution makes EndStep/Stop and AnalyzeStepRecordsWithConfig
	// fail with ErrGraphNodesHidden or ErrUnattributedGraphNode when a
	// graph launch emits envelope/collapsed records or unmapped graph node records.
	RequireGraphNodeAttribution bool

	// GraphNodeExternalIDs optionally supplies an explicit nodeID -> externalID
	// table for offline analysis, checked before the package graph node table.
	GraphNodeExternalIDs map[uint64]uint64

	// Activities overrides the default CUPTI activity kinds enabled by
	// StartStepProfiler. When empty, ConcurrentKernel, Memcpy, Memset, Driver,
	// Runtime, and ExternalCorrelation are enabled.
	Activities []cupti.ActivityKind

	// BufferBytes sets the CUPTI activity buffer size in bytes.
	BufferBytes int

	// MaxBuffers sets the maximum number of pooled CUPTI activity buffers.
	MaxBuffers int

	// MaxRecords caps the number of retained activity records.
	MaxRecords int

	// Firewall configures ordered CUDA driver API activity filtering. When nil
	// and UnfilteredDriverAPIs is false, cuptiactivity's DefaultDriverAPIFirewall
	// is used.
	Firewall *cuptix.DriverAPIFirewall

	// UnfilteredDriverAPIs disables the default driver API firewall so all
	// driver API activity records are retained.
	UnfilteredDriverAPIs bool

	// DisableSIGTERMFinalize disables the automatic SIGTERM handler registered
	// while a step capture is active. By default, receiving SIGTERM flushes
	// active CUPTI activity buffers, writes any configured Finalize* paths,
	// invokes OnFinalize, and re-raises SIGTERM.
	DisableSIGTERMFinalize bool

	// SuppressSIGTERMReraise prevents the SIGTERM handler from re-raising
	// SIGTERM after flushing and finalizing the active step capture.
	SuppressSIGTERMReraise bool

	// FinalizePerfettoPath, when non-empty, receives the finalized Perfetto
	// trace JSON when the step profiler stops or is finalized by SIGTERM.
	FinalizePerfettoPath string

	// FinalizePprofPath, when non-empty, receives the finalized pprof profile
	// when the step profiler stops or is finalized by SIGTERM.
	FinalizePprofPath string

	// FinalizeSummaryPath, when non-empty, receives the finalized StepSummary
	// JSON when the step profiler stops or is finalized by SIGTERM.
	FinalizeSummaryPath string

	// OnFinalize, when non-nil, is called with the finalized StepSummary and
	// error when the step profiler stops or is finalized by SIGTERM.
	OnFinalize func(*StepSummary, error)

	// SyntheticSession enables an in-memory activity session without loading
	// libcupti, used by host tests and offline/synthetic step replay.
	SyntheticSession bool
}

func (c StepConfig) withDefaults() StepConfig {
	if c.CorrelationKind == cupti.ExternalCorrelationKindInvalid {
		c.CorrelationKind = cupti.ExternalCorrelationKindCustom0
	}
	if c.OpLabel == "" {
		c.OpLabel = "op"
	}
	if c.StepLabel == "" {
		c.StepLabel = "step"
	}
	if len(c.Activities) == 0 {
		c.Activities = []cupti.ActivityKind{
			cupti.ActivityKindConcurrentKernel,
			cupti.ActivityKindMemcpy,
			cupti.ActivityKindMemset,
			cupti.ActivityKindDriver,
			cupti.ActivityKindRuntime,
			cupti.ActivityKindExternalCorrelation,
		}
	}
	if c.BufferBytes <= 0 {
		c.BufferBytes = 1 << 20
	}
	if c.MaxBuffers <= 0 {
		c.MaxBuffers = 64
	}
	if c.MaxRecords <= 0 {
		c.MaxRecords = 65536
	}
	return c
}

// StepDeviceRecord is one device execution activity (kernel, memcpy, or memset)
// joined with its [Do] external correlation scope, labels, and Go call stack.
type StepDeviceRecord struct {
	Record     cuptix.ActivityRecord `json:"record"`
	ExternalID uint64                `json:"external_id"`
	Op         string                `json:"op"`
	Step       string                `json:"step"`
	Labels     map[string]string     `json:"labels,omitempty"`
	Stack      []string              `json:"stack,omitempty"`
	DurationNs uint64                `json:"duration_ns"`
}

// OpSummary summarizes device execution within one (Step, Op) scope.
type OpSummary struct {
	Op               string   `json:"op"`
	Step             string   `json:"step"`
	Launches         int      `json:"launches"`
	KernelCount      int      `json:"kernel_count"`
	MemoryCount      int      `json:"memory_count"`
	KernelDurationNs uint64   `json:"kernel_duration_ns"`
	MemoryDurationNs uint64   `json:"memory_duration_ns"`
	TotalDurationNs  uint64   `json:"total_duration_ns"`
	MinNs            uint64   `json:"min_ns"`
	P50Ns            uint64   `json:"p50_ns"`
	MaxNs            uint64   `json:"max_ns"`
	Share            float64  `json:"share"`
	Kernels          []string `json:"kernels,omitempty"`
}

// KernelSummary summarizes device execution across launches of one kernel or
// memory activity name.
type KernelSummary struct {
	Name            string             `json:"name"`
	Kind            cupti.ActivityKind `json:"kind"`
	Instances       int                `json:"instances"`
	TotalDurationNs uint64             `json:"total_duration_ns"`
	AvgNs           uint64             `json:"avg_ns"`
	MinNs           uint64             `json:"min_ns"`
	P50Ns           uint64             `json:"p50_ns"`
	MaxNs           uint64             `json:"max_ns"`
	Share           float64            `json:"share"`
	Ops             []string           `json:"ops,omitempty"`
}

// StepSummary holds the attributed per-op and per-kernel device breakdown for
// one or more profiled steps.
type StepSummary struct {
	Ops                         []OpSummary             `json:"ops"`
	Kernels                     []KernelSummary         `json:"kernels"`
	Records                     []StepDeviceRecord      `json:"records"`
	RawRecords                  []cuptix.ActivityRecord `json:"raw_records,omitempty"`
	KernelSpanNs                uint64                  `json:"kernel_span_ns"`
	StepSpanNs                  uint64                  `json:"step_span_ns"`
	UnionSpanNs                 uint64                  `json:"union_span_ns"`
	WallSpanNs                  uint64                  `json:"wall_span_ns"`
	AttributedDurationNs        uint64                  `json:"attributed_duration_ns"`
	UnattributedDurationNs      uint64                  `json:"unattributed_duration_ns"`
	AttributedLaunches          int                     `json:"attributed_launches"`
	UnattributedLaunches        int                     `json:"unattributed_launches"`
	ExternalCorrelationCoverage float64                 `json:"external_correlation_coverage"`
	UnmatchedKernels            []string                `json:"unmatched_kernels,omitempty"`
	Dropped                     uint64                  `json:"dropped"`
	TotalDriverAPIs             uint64                  `json:"total_driver_apis,omitempty"`
	KeptDriverAPIs              uint64                  `json:"kept_driver_apis,omitempty"`
	DroppedDriverAPIs           uint64                  `json:"dropped_driver_apis,omitempty"`
	CallbackNanos               uint64                  `json:"callback_nanos,omitempty"`
	FinalizedBySIGTERM          bool                    `json:"finalized_by_sigterm,omitempty"`
}

// StepReport is an alias for [StepSummary].
type StepReport = StepSummary

// CheckAccounting verifies that the step summary is non-empty, suffered no
// dropped CUPTI records, has zero unattributed kernel launches, and that the
// sum of per-op kernel durations (and total durations) matches the step's
// device kernel span within maxGapRatio (defaults to 0.02 = 2% when <= 0).
func (r *StepSummary) CheckAccounting(maxGapRatio float64) error {
	if r == nil || len(r.Records) == 0 || r.StepSpanNs == 0 {
		return ErrEmptyStepCapture
	}
	if maxGapRatio < 0 {
		maxGapRatio = 0.02
	}
	if r.Dropped > 0 {
		return fmt.Errorf("%w: dropped %d records", ErrStepLosses, r.Dropped)
	}
	if r.UnattributedLaunches > 0 || r.UnattributedDurationNs > 0 {
		return fmt.Errorf("%w: %d unattributed launches (%d ns)", ErrUnattributedStep, r.UnattributedLaunches, r.UnattributedDurationNs)
	}
	if len(r.Ops) == 0 {
		return ErrUnattributedStep
	}
	var sumOpKernelNs, sumOpTotalNs uint64
	for _, op := range r.Ops {
		sumOpKernelNs += op.KernelDurationNs
		sumOpTotalNs += op.TotalDurationNs
	}
	var recKernelSpanNs uint64
	for _, rec := range r.Records {
		if rec.Record.Kind == cupti.ActivityKindConcurrentKernel || rec.Record.Kind == cupti.ActivityKindKernel {
			recKernelSpanNs += rec.DurationNs
		}
	}
	if recKernelSpanNs > 0 {
		gap := math.Abs(float64(recKernelSpanNs)-float64(sumOpKernelNs)) / float64(recKernelSpanNs)
		if gap > maxGapRatio {
			return fmt.Errorf("%w: op kernel duration sum %d ns differs from step kernel span %d ns by %.2f%% (max %.2f%%)",
				ErrUnattributedStep, sumOpKernelNs, recKernelSpanNs, gap*100, maxGapRatio*100)
		}
	}
	totalGap := math.Abs(float64(r.StepSpanNs)-float64(sumOpTotalNs)) / float64(r.StepSpanNs)
	if totalGap > maxGapRatio {
		return fmt.Errorf("%w: op total duration sum %d ns differs from step span %d ns by %.2f%% (max %.2f%%)",
			ErrUnattributedStep, sumOpTotalNs, r.StepSpanNs, totalGap*100, maxGapRatio*100)
	}
	return nil
}

// StepProfiler runs an in-process CUPTI activity capture correlated with [Do]
// scopes and produces a [StepSummary].
type StepProfiler struct {
	mu               sync.Mutex
	cfg              StepConfig
	session          *cuptix.ActivitySession
	graphTracker     *GraphNodeTracker
	prevCor          cupti.ExternalCorrelationKind
	syntheticRecords []cuptix.ActivityRecord
	sigCh            chan os.Signal
	sigDone          chan struct{}
	finalizedRep     *StepSummary
	finalizedErr     error
	hasFinalized     bool
	stopped          bool
}

// NewStepProfiler creates a [StepProfiler] configured with cfg. Call
// [StepProfiler.BeginStep] and [StepProfiler.EndStep] around each step.
func NewStepProfiler(cfg StepConfig) (*StepProfiler, error) {
	cfg = cfg.withDefaults()
	return &StepProfiler{
		cfg:     cfg,
		prevCor: obsprofcore.CurrentCorrelationKind(),
	}, nil
}

// StartStepProfiler enables [Do] external correlation for cfg.CorrelationKind
// and starts an in-process CUPTI activity session immediately.
func StartStepProfiler(cfg StepConfig) (*StepProfiler, error) {
	p, err := NewStepProfiler(cfg)
	if err != nil {
		return nil, err
	}
	if _, err := p.BeginStep(context.Background(), ""); err != nil {
		return nil, err
	}
	return p, nil
}

// AppendRecords appends synthetic or externally decoded CUPTI activity records
// to the active step capture.
func (p *StepProfiler) AppendRecords(records ...cuptix.ActivityRecord) {
	if p == nil {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	p.syntheticRecords = append(p.syntheticRecords, records...)
}

// BeginStep starts (or restarts) the in-process CUPTI activity session for a
// step and returns a context labeled with step when step is non-empty.
func (p *StepProfiler) BeginStep(ctx context.Context, step string) (context.Context, error) {
	if p == nil {
		return nil, fmt.Errorf("cudaprof: nil step profiler")
	}
	if ctx == nil {
		ctx = context.Background()
	}
	p.mu.Lock()
	defer p.mu.Unlock()

	p.stopSignalWatcherLocked()
	if p.session != nil {
		_ = p.session.Close()
		p.session = nil
	}
	p.syntheticRecords = nil
	p.finalizedRep = nil
	p.finalizedErr = nil
	p.hasFinalized = false
	if _, active := ActiveExternalID(p.cfg.CorrelationKind); !active {
		ResetExternalLabels()
		ResetExternalStacks()
	}

	p.prevCor = obsprofcore.CurrentCorrelationKind()
	Correlate(p.cfg.CorrelationKind)

	if !p.cfg.SyntheticSession {
		if !p.cfg.DisableGraphNodeTracking && p.graphTracker == nil {
			tracker, err := StartGraphNodeTracker(p.cfg.CorrelationKind)
			if err != nil && p.cfg.RequireGraphNodeAttribution {
				Correlate(p.prevCor)
				return nil, fmt.Errorf("cudaprof: start step profiler: %w", err)
			}
			p.graphTracker = tracker
		}

		sess, err := startPlatformActivitySession(p.cfg)
		if err != nil {
			_ = p.graphTracker.Close()
			p.graphTracker = nil
			Correlate(p.prevCor)
			return nil, fmt.Errorf("cudaprof: start step profiler: %w", err)
		}
		p.session = sess
	}
	p.stopped = false
	p.startSignalWatcherLocked()

	if step != "" {
		ctx = pprof.WithLabels(ctx, pprof.Labels(p.cfg.StepLabel, step))
	}
	return ctx, nil
}

func (p *StepProfiler) startSignalWatcherLocked() {
	if p.cfg.DisableSIGTERMFinalize {
		return
	}
	sigCh := make(chan os.Signal, 1)
	sigDone := make(chan struct{})
	signal.Notify(sigCh, syscall.SIGTERM)
	p.sigCh = sigCh
	p.sigDone = sigDone
	go func() {
		select {
		case <-sigDone:
			return
		case <-sigCh:
			p.finalizeOnSIGTERM(sigDone)
		}
	}()
}

func (p *StepProfiler) stopSignalWatcherLocked() {
	if p.sigCh != nil {
		signal.Stop(p.sigCh)
		p.sigCh = nil
	}
	if p.sigDone != nil {
		close(p.sigDone)
		p.sigDone = nil
	}
}

func (p *StepProfiler) finalizeOnSIGTERM(sigDone chan struct{}) {
	p.mu.Lock()
	if p.sigDone != sigDone {
		// The watcher was stopped or replaced while the signal was in flight.
		p.mu.Unlock()
		return
	}
	if p.sigCh != nil {
		signal.Stop(p.sigCh)
		p.sigCh = nil
	}
	if p.sigDone != nil {
		close(p.sigDone)
		p.sigDone = nil
	}
	rep, err := p.stopLocked(true)
	suppressReraise := p.cfg.SuppressSIGTERMReraise
	p.mu.Unlock()

	if !suppressReraise {
		_ = syscall.Kill(os.Getpid(), syscall.SIGTERM)
		os.Exit(128 + int(syscall.SIGTERM))
	}
	_ = rep
	_ = err
}

// EndStep flushes and closes the current step's CUPTI activity session and
// returns the attributed [StepSummary]. If zero device kernel or memory records
// were collected, EndStep returns [ErrEmptyStepCapture].
func (p *StepProfiler) EndStep() (*StepSummary, error) {
	return p.Stop()
}

// Stop flushes and closes the in-process CUPTI activity session and returns the
// attributed [StepSummary].
func (p *StepProfiler) Stop() (*StepSummary, error) {
	if p == nil {
		return nil, fmt.Errorf("cudaprof: nil step profiler")
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	p.stopSignalWatcherLocked()
	if p.hasFinalized {
		return p.finalizedRep, p.finalizedErr
	}
	return p.stopLocked(false)
}

func (p *StepProfiler) stopLocked(fromSIGTERM bool) (*StepSummary, error) {
	if p.stopped || (p.session == nil && !p.cfg.SyntheticSession) {
		if p.hasFinalized {
			return p.finalizedRep, p.finalizedErr
		}
		return nil, fmt.Errorf("cudaprof: step profiler already stopped")
	}
	p.stopped = true
	sess := p.session
	p.session = nil
	tracker := p.graphTracker
	p.graphTracker = nil
	synth := p.syntheticRecords
	p.syntheticRecords = nil
	defer Correlate(p.prevCor)

	trackerErr := tracker.Close()
	var closeErr, firstErr error
	var records []cuptix.ActivityRecord
	var dropped uint64
	var totalDriverAPIs, keptDriverAPIs, droppedDriverAPIs, callbackNanos uint64
	if sess != nil {
		closeErr = sess.Close()
		res := sess.Result()
		firstErr = res.FirstError
		records = append(records, res.Records...)
		dropped = res.DroppedRecords + res.DiscardedRecords + res.IncompleteRecords + res.RefusedBuffers
		totalDriverAPIs = res.TotalDriverAPIs
		keptDriverAPIs = res.KeptDriverAPIs
		droppedDriverAPIs = res.DroppedDriverAPIs
		callbackNanos = res.CallbackNanos
	}
	if len(synth) > 0 {
		records = append(records, synth...)
	}

	if err := errors.Join(trackerErr, closeErr, firstErr); err != nil {
		outErr := fmt.Errorf("cudaprof: stop step profiler: %w", err)
		p.recordFinalizedLocked(nil, outErr)
		return nil, outErr
	}
	if dropped > 0 {
		outErr := fmt.Errorf("%w: dropped %d records", ErrStepLosses, dropped)
		p.recordFinalizedLocked(nil, outErr)
		return nil, outErr
	}

	labels := ExternalLabelsSnapshot(p.cfg.CorrelationKind)
	stacks := ExternalStacksSnapshot(p.cfg.CorrelationKind)
	report, err := AnalyzeStepRecordsWithConfig(records, labels, stacks, p.cfg)
	if report != nil {
		report.Dropped = dropped
		report.TotalDriverAPIs = totalDriverAPIs
		report.KeptDriverAPIs = keptDriverAPIs
		report.DroppedDriverAPIs = droppedDriverAPIs
		report.CallbackNanos = callbackNanos
		report.FinalizedBySIGTERM = fromSIGTERM
	}
	if writeErr := p.writeFinalizeArtifactsLocked(report); writeErr != nil && err == nil {
		err = writeErr
	}
	p.recordFinalizedLocked(report, err)
	return report, err
}

func (p *StepProfiler) recordFinalizedLocked(report *StepSummary, err error) {
	p.finalizedRep = report
	p.finalizedErr = err
	p.hasFinalized = true
	if p.cfg.OnFinalize != nil {
		p.cfg.OnFinalize(report, err)
	}
}

func (p *StepProfiler) writeFinalizeArtifactsLocked(report *StepSummary) error {
	if report == nil {
		return nil
	}
	var errs []error
	if p.cfg.FinalizePerfettoPath != "" {
		var buf bytes.Buffer
		if err := report.WritePerfetto(&buf); err != nil {
			errs = append(errs, fmt.Errorf("cudaprof: finalize perfetto: %w", err))
		} else if err := os.WriteFile(p.cfg.FinalizePerfettoPath, buf.Bytes(), 0o600); err != nil {
			errs = append(errs, fmt.Errorf("cudaprof: write finalize perfetto: %w", err))
		}
	}
	if p.cfg.FinalizePprofPath != "" {
		var buf bytes.Buffer
		if err := report.WritePprof(&buf); err != nil {
			errs = append(errs, fmt.Errorf("cudaprof: finalize pprof: %w", err))
		} else if err := os.WriteFile(p.cfg.FinalizePprofPath, buf.Bytes(), 0o600); err != nil {
			errs = append(errs, fmt.Errorf("cudaprof: write finalize pprof: %w", err))
		}
	}
	if p.cfg.FinalizeSummaryPath != "" {
		data, err := json.Marshal(report)
		if err != nil {
			errs = append(errs, fmt.Errorf("cudaprof: finalize summary json: %w", err))
		} else if err := os.WriteFile(p.cfg.FinalizeSummaryPath, data, 0o600); err != nil {
			errs = append(errs, fmt.Errorf("cudaprof: write finalize summary: %w", err))
		}
	}
	return errors.Join(errs...)
}

// Close stops any active session and releases CUPTI callback subscriptions.
func (p *StepProfiler) Close() error {
	if p == nil {
		return nil
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	p.stopSignalWatcherLocked()
	var errs []error
	if p.graphTracker != nil {
		errs = append(errs, p.graphTracker.Close())
		p.graphTracker = nil
	}
	if p.session != nil {
		errs = append(errs, p.session.Close())
		p.session = nil
	}
	p.stopped = true
	Correlate(p.prevCor)
	return errors.Join(errs...)
}

// AnalyzeStepRecords joins recorded CUPTI activity records with [Do] label maps
// using default [StepConfig] settings (Custom0, op label "op", step label
// "step", RequireMatchedOps enabled when labelsByExternalID is non-empty).
func AnalyzeStepRecords(records []cuptix.ActivityRecord, labelsByExternalID map[uint64]map[string]string) (*StepSummary, error) {
	cfg := StepConfig{
		CorrelationKind:   cupti.ExternalCorrelationKindCustom0,
		OpLabel:           "op",
		StepLabel:         "step",
		RequireMatchedOps: len(labelsByExternalID) > 0,
	}
	return AnalyzeStepRecordsWithConfig(records, labelsByExternalID, nil, cfg)
}

// AnalyzeStepRecordsWithConfig joins recorded CUPTI activity records with [Do]
// label maps and Go call stacks according to cfg.
func AnalyzeStepRecordsWithConfig(
	records []cuptix.ActivityRecord, labelsByExternalID map[uint64]map[string]string,
	stacksByExternalID map[uint64][]string,
	cfg StepConfig,
) (*StepSummary, error) {
	cfg = cfg.withDefaults()
	if labelsByExternalID == nil {
		labelsByExternalID = ExternalLabelsSnapshot(cfg.CorrelationKind)
	}
	if stacksByExternalID == nil {
		stacksByExternalID = ExternalStacksSnapshot(cfg.CorrelationKind)
	}

	// Build correlationId -> ordered list of external correlation IDs in cfg.CorrelationKind,
	// and detect cuGraphLaunch / cudaGraphLaunch API invocations and GRAPH_TRACE envelope records.
	extByCorr := make(map[uint32][]uint64)
	graphLaunchCorr := make(map[uint32]bool)
	var collapsedGraphRecords int

	for _, r := range records {
		if (r.Kind == cupti.ActivityKindDriver || r.Kind == cupti.ActivityKindRuntime) && r.CorrelationID != 0 {
			if isGraphLaunchAPIRecord(r) {
				graphLaunchCorr[r.CorrelationID] = true
			}
		}
		if r.Kind == cupti.ActivityKindGraphTrace || r.Kind == cupti.ActivityKindDeviceGraphTrace {
			collapsedGraphRecords++
			continue
		}
		if r.Kind != cupti.ActivityKindExternalCorrelation || r.CorrelationID == 0 {
			continue
		}
		if r.ExternalKind != cfg.CorrelationKind {
			continue
		}
		extByCorr[r.CorrelationID] = append(extByCorr[r.CorrelationID], r.ExternalID)
	}

	report := &StepSummary{
		RawRecords: append([]cuptix.ActivityRecord(nil), records...),
	}

	type interval struct {
		start, end uint64
	}
	var intervals []interval
	var minStart, maxEnd uint64

	type opKey struct {
		step string
		op   string
	}
	type opAccum struct {
		key         opKey
		launches    int
		kernelCount int
		memoryCount int
		kernelNs    uint64
		memoryNs    uint64
		totalNs     uint64
		durations   []uint64
		kernels     []string
		kernelSeen  map[string]bool
	}
	opMap := make(map[opKey]*opAccum)
	var opOrder []opKey

	type kernAccum struct {
		name      string
		kind      cupti.ActivityKind
		instances int
		totalNs   uint64
		durations []uint64
		ops       map[string]struct{}
	}
	kernMap := make(map[string]*kernAccum)
	var kernOrder []string

	var unattributedGraphNodes int
	graphLaunchNodeCounts := make(map[uint32]int)
	var totalKernelLaunches, matchedKernelLaunches int

	for _, r := range records {
		if !isStepDeviceActivity(r.Kind) {
			continue
		}
		var dur uint64
		if r.End > r.Start {
			dur = r.End - r.Start
		}
		if r.End > r.Start && r.Start > 0 {
			intervals = append(intervals, interval{start: r.Start, end: r.End})
			if minStart == 0 || r.Start < minStart {
				minStart = r.Start
			}
			if r.End > maxEnd {
				maxEnd = r.End
			}
		}

		extID, mergedLabels, stack, graphState := resolveStepRecordAttribution(
			r,
			extByCorr[r.CorrelationID],
			graphLaunchCorr[r.CorrelationID],
			labelsByExternalID,
			stacksByExternalID,
			cfg,
		)
		switch graphState {
		case graphRecordCollapsed:
			collapsedGraphRecords++
		case graphRecordUnattributedNode:
			unattributedGraphNodes++
		case graphRecordAttributedNode:
			if r.CorrelationID != 0 {
				graphLaunchNodeCounts[r.CorrelationID]++
			}
		}
		opName := mergedLabels[cfg.OpLabel]
		stepName := mergedLabels[cfg.StepLabel]

		devRec := StepDeviceRecord{
			Record:     r,
			ExternalID: extID,
			Op:         opName,
			Step:       stepName,
			Labels:     mergedLabels,
			Stack:      stack,
			DurationNs: dur,
		}
		report.Records = append(report.Records, devRec)
		report.StepSpanNs += dur
		isKernel := r.Kind == cupti.ActivityKindConcurrentKernel || r.Kind == cupti.ActivityKindKernel
		if isKernel {
			report.KernelSpanNs += dur
		}

		kName := stepActivityName(r)
		if isKernel {
			totalKernelLaunches++
			if extID != 0 && (opName != "" || stepName != "") {
				matchedKernelLaunches++
			} else {
				report.UnmatchedKernels = append(report.UnmatchedKernels, kName)
			}
		}

		if opName != "" {
			report.AttributedDurationNs += dur
			report.AttributedLaunches++
			k := opKey{step: stepName, op: opName}
			acc := opMap[k]
			if acc == nil {
				acc = &opAccum{key: k, kernelSeen: make(map[string]bool)}
				opMap[k] = acc
				opOrder = append(opOrder, k)
			}
			acc.launches++
			if isKernel {
				acc.kernelCount++
				acc.kernelNs += dur
				if !acc.kernelSeen[kName] {
					acc.kernelSeen[kName] = true
					acc.kernels = append(acc.kernels, kName)
				}
			} else {
				acc.memoryCount++
				acc.memoryNs += dur
			}
			acc.totalNs += dur
			acc.durations = append(acc.durations, dur)
		} else {
			report.UnattributedDurationNs += dur
			report.UnattributedLaunches++
		}

		ka := kernMap[kName]
		if ka == nil {
			ka = &kernAccum{
				name: kName,
				kind: r.Kind,
				ops:  make(map[string]struct{}),
			}
			kernMap[kName] = ka
			kernOrder = append(kernOrder, kName)
		}
		ka.instances++
		ka.totalNs += dur
		ka.durations = append(ka.durations, dur)
		if opName != "" {
			ka.ops[opName] = struct{}{}
		}
	}

	for corrID := range graphLaunchCorr {
		if graphLaunchNodeCounts[corrID] == 0 && unattributedGraphNodes == 0 {
			collapsedGraphRecords++
		}
	}

	if collapsedGraphRecords > 0 && (cfg.RequireGraphNodeAttribution || cfg.RequireMatchedOps || cfg.DisallowUnattributed) {
		return report, fmt.Errorf("%w: %d graph envelope/collapsed records without per-node attribution", ErrGraphNodesHidden, collapsedGraphRecords)
	}
	if unattributedGraphNodes > 0 && (cfg.RequireGraphNodeAttribution || cfg.RequireMatchedOps || cfg.DisallowUnattributed) {
		return report, fmt.Errorf("%w: %d unattributed graph node records", ErrUnattributedGraphNode, unattributedGraphNodes)
	}
	if len(report.Records) == 0 {
		return nil, ErrEmptyStepCapture
	}
	if totalKernelLaunches > 0 {
		report.ExternalCorrelationCoverage = float64(matchedKernelLaunches) / float64(totalKernelLaunches)
	} else {
		report.ExternalCorrelationCoverage = float64(report.AttributedLaunches) / float64(len(report.Records))
	}

	if maxEnd > minStart {
		report.WallSpanNs = maxEnd - minStart
	}
	if len(intervals) > 0 {
		slices.SortFunc(intervals, func(a, b interval) int {
			if a.start != b.start {
				if a.start < b.start {
					return -1
				}
				return 1
			}
			if a.end < b.end {
				return -1
			}
			if a.end > b.end {
				return 1
			}
			return 0
		})
		cur := intervals[0]
		for _, iv := range intervals[1:] {
			if iv.start <= cur.end {
				if iv.end > cur.end {
					cur.end = iv.end
				}
			} else {
				report.UnionSpanNs += cur.end - cur.start
				cur = iv
			}
		}
		report.UnionSpanNs += cur.end - cur.start
	}

	// Preserve capture/execution op order within each step so eager and CUDA
	// Graph replays report the exact same ordered op sequence.
	for _, k := range opOrder {
		acc := opMap[k]
		minNs, p50Ns, maxNs := durationQuantiles(acc.durations)
		var share float64
		if report.StepSpanNs > 0 {
			share = float64(acc.totalNs) / float64(report.StepSpanNs)
		}
		report.Ops = append(report.Ops, OpSummary{
			Op:               acc.key.op,
			Step:             acc.key.step,
			Launches:         acc.launches,
			KernelCount:      acc.kernelCount,
			MemoryCount:      acc.memoryCount,
			KernelDurationNs: acc.kernelNs,
			MemoryDurationNs: acc.memoryNs,
			TotalDurationNs:  acc.totalNs,
			MinNs:            minNs,
			P50Ns:            p50Ns,
			MaxNs:            maxNs,
			Share:            share,
			Kernels:          acc.kernels,
		})
	}

	for _, kName := range kernOrder {
		ka := kernMap[kName]
		minNs, p50Ns, maxNs := durationQuantiles(ka.durations)
		var avgNs uint64
		if ka.instances > 0 {
			avgNs = ka.totalNs / uint64(ka.instances)
		}
		var share float64
		if report.StepSpanNs > 0 {
			share = float64(ka.totalNs) / float64(report.StepSpanNs)
		}
		var ops []string
		for op := range ka.ops {
			ops = append(ops, op)
		}
		sort.Strings(ops)
		report.Kernels = append(report.Kernels, KernelSummary{
			Name:            ka.name,
			Kind:            ka.kind,
			Instances:       ka.instances,
			TotalDurationNs: ka.totalNs,
			AvgNs:           avgNs,
			MinNs:           minNs,
			P50Ns:           p50Ns,
			MaxNs:           maxNs,
			Share:           share,
			Ops:             ops,
		})
	}
	sort.Slice(report.Kernels, func(i, j int) bool {
		if report.Kernels[i].TotalDurationNs != report.Kernels[j].TotalDurationNs {
			return report.Kernels[i].TotalDurationNs > report.Kernels[j].TotalDurationNs
		}
		return report.Kernels[i].Name < report.Kernels[j].Name
	})

	if cfg.RequireMatchedOps && report.AttributedLaunches == 0 {
		return report, ErrUnattributedStep
	}
	if cfg.DisallowUnattributed && report.UnattributedLaunches > 0 {
		return report, fmt.Errorf("%w: %d launches (%d ns) unattributed", ErrUnattributedStep, report.UnattributedLaunches, report.UnattributedDurationNs)
	}
	return report, nil
}

func isStepDeviceActivity(kind cupti.ActivityKind) bool {
	switch kind {
	case cupti.ActivityKindConcurrentKernel,
		cupti.ActivityKindKernel,
		cupti.ActivityKindMemcpy,
		cupti.ActivityKindMemset:
		return true
	default:
		return false
	}
}

func stepActivityName(r cuptix.ActivityRecord) string {
	if r.Name != "" {
		return r.Name
	}
	switch r.Kind {
	case cupti.ActivityKindMemcpy:
		return "memcpy"
	case cupti.ActivityKindMemset:
		return "memset"
	case cupti.ActivityKindConcurrentKernel, cupti.ActivityKindKernel:
		return "kernel"
	default:
		return r.Kind.String()
	}
}

func durationQuantiles(durations []uint64) (minNs, p50Ns, maxNs uint64) {
	if len(durations) == 0 {
		return 0, 0, 0
	}
	sorted := slices.Clone(durations)
	slices.Sort(sorted)
	return sorted[0], uint64(timing.Median(sorted)), sorted[len(sorted)-1]
}
