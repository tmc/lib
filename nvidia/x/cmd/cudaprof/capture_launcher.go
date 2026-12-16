package main

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/tmc/lib/nvidia/internal/capturefiles"

	obs_cudaprof "github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/diff"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/parity"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
	"github.com/tmc/lib/nvidia/x/obs/diag"
)

const (
	captureProtocolVersion    = 1
	captureStatePlanned       = "planned"
	captureStateSpawned       = "spawned"
	captureStateFinalized     = "finalized"
	captureOutcomeNoCUDA      = "no-cuda-unverified"
	captureOutcomeObserved    = "no_cuda_observed"
	captureOutcomeCollected   = "collected"
	captureOutcomeUnsupported = "unsupported"
	captureOutcomeInjection   = "injection-failed"
	captureOutcomeTransport   = "transport-failed"
	// captureOutcomeLoss reports a target whose agent bootstrapped,
	// collected and finalized, and whose finalized record reports records
	// it dropped and no other failure. The capture holds everything but
	// the counted records; it is not successful, and it is not an
	// injection failure, which is what such a run was once labelled.
	captureOutcomeLoss = "records-dropped"
	// captureOutcomeNotFinalized reports a target whose journal decoded
	// completely and whose producer never wrote a finalized record. It is
	// split out of transport-failed because the transport is exactly what did
	// work: the handshake completed and records arrived. Reporting it as a
	// transport failure sent at least one reader hunting the channel for a
	// fault that was never there, with transport_ready:false agreeing.
	captureOutcomeNotFinalized = "not-finalized"
	// captureOutcomePartialRecovered reports totals that include records read
	// from generations that never wrote a finalized record. Such a generation
	// decoded completely and passed every identity and ordering check, but its
	// own outcome is unknown, so the capture is explicitly partial and never
	// successful. See observeOptions.recoverUnfinalized.
	captureOutcomePartialRecovered = "partial-recovered"
	// captureOutcomePartialPCSampling reports a capture whose activity stream
	// finalized cleanly while its PC sampling table or hardware buffer dropped
	// samples or overflowed.
	captureOutcomePartialPCSampling = "partial-pcsampling"
	// CompletionReasonPartialHWTrace reports a capture that requested hardware
	// event system (HES) kernel timestamp tracing (--hw-trace) where HES failed
	// to activate or fell back to software/semaphore tracing.
	CompletionReasonPartialHWTrace = "partial-hw-trace"
	captureOutcomePartialHWTrace   = CompletionReasonPartialHWTrace
)

// Whole-run completeness. CaptureSuccess qualifies the target generation only:
// a target can produce a complete profile while a worker generation fails to
// inject, to finalize or to admit its records. These values report the run as a
// whole so target success can never imply that every generation qualified.
//
// A generation qualifies only when it finalized and reported no failure. Zero
// retained records is not a fault in a generation: a finalized generation that
// ran no GPU work qualifies, and nothing here infers lost work from a count.
// A run that retained no records at all is not complete either, though: it is
// empty, and "complete" on zero records would certify a capture that observed
// nothing.
const (
	// runComplete means every observed generation qualified, no records
	// were dropped, and at least one activity record was retained.
	runComplete = "complete"
	// runEmpty means every observed generation qualified and nothing was
	// dropped, but the run retained no activity records. It is not a claim
	// that work was lost, nor that the run did no device work.
	runEmpty = "empty"
	// runPartial means the target finalized but at least one generation did
	// not qualify or records were lost. Totals are a floor, never a run total.
	runPartial = "partial"
	// runFailed means the target generation itself never finalized, so no
	// generation in the run can be qualified from this capture.
	runFailed = "failed"
	// runUnknown means no transport was established, so the capture carries no
	// evidence either way. It is not a claim that work was lost.
	runUnknown = "unknown"
)

// captureLoss is the breakdown of records the producer never wrote, as the
// agent's finalized record already reports it. A single dropped_records total
// says a capture is truncated but not by which mechanism, and the mechanisms
// do not share a remedy: CUPTI discarding records before the agent sees them
// is not the agent's pending ring overflowing. Neither is addressed by
// --max-records, which bounds how many journal frames the reader decodes and
// cannot recover a record that was never written.
type captureLoss struct {
	byKind          *captureKindLosses
	Native          uint64 `json:"native_dropped,omitempty"`
	Queue           uint64 `json:"queue_dropped,omitempty"`
	QueueOversize   uint64 `json:"queue_oversize_dropped,omitempty"`
	QueueContention uint64 `json:"queue_contention_dropped,omitempty"`
	QueueCapacity   uint64 `json:"queue_capacity_dropped,omitempty"`
	Offered         uint64 `json:"offered_records,omitempty"`
	Retained        uint64 `json:"retained_records,omitempty"`
	// BackpressureMaxNanos and DrainWriteMaxNanos are the longest admission
	// wait and the longest batch write the producer saw. A capacity drop is an
	// admission that waited out ADMIT_WAIT_NANOS, and the wait ends only when
	// a batch write returns, so these two are what say whether the loss was
	// journal write latency. The agent records them for that purpose; without
	// them a capacity drop is a count with no cause.
	BackpressureMaxNanos uint64 `json:"backpressure_max_nanos,omitempty"`
	DrainWriteMaxNanos   uint64 `json:"drain_write_max_nanos,omitempty"`
	// LaunchSlots reports activity in the launch table, including runs
	// with no misses. A hit may still have an unknown module. An unused
	// table or a producer without these counters leaves the field nil.
	LaunchSlots *captureLaunchSlots `json:"launch_slots,omitempty"`
	// BufferPool is present when CUPTI asked for an activity buffer and
	// every buffer in the agent's pool was held. CUPTI drops records for as
	// long as such a request goes unmet, and those drops are in Native; this
	// says which mechanism they came from.
	BufferPool *captureBufferPool `json:"buffer_pool,omitempty"`
}

// offeredOf returns " of N offered" when l counts the records offered,
// and "" otherwise.
func (l *captureLoss) offeredOf() string {
	if l == nil || l.Offered == 0 {
		return ""
	}
	return fmt.Sprintf(" of %d offered", l.Offered)
}

// captureBufferPool is the agent's activity buffer pool accounting from the
// finalized record. Touched x BufferBytes is the pool's resident cost.
type captureBufferPool struct {
	Buffers     uint64 `json:"buffers"`
	BufferBytes uint64 `json:"buffer_bytes"`
	Granted     uint64 `json:"granted"`
	Exhausted   uint64 `json:"exhausted"`
	HighWater   uint64 `json:"high_water"`
	Touched     uint64 `json:"touched"`
}

// captureLaunchSlots is the agent's launch-slot accounting from the finalized
// record.
type captureLaunchSlots struct {
	Capacity    uint64 `json:"capacity"`
	Launches    uint64 `json:"launches"`
	Hits        uint64 `json:"hits"`
	Overwritten uint64 `json:"overwritten"`
	Unfilled    uint64 `json:"unfilled"`
	ExitMisses  uint64 `json:"exit_misses"`
}

// admitWaitNanos mirrors ADMIT_WAIT_NANOS in cupti_agent.c: how long admission
// waits for a freed slot before charging the record to queue_capacity_dropped.
const admitWaitNanos = 100 * 1000 * 1000

// maxCrashTrace mirrors CRASH_RING in cupti_agent.c: the most API callbacks
// the agent keeps for a crash trace.
const maxCrashTrace = 4096

// maxHostSampleHz mirrors HOST_SAMPLE_MAX_HZ in cupti_agent.c.
const maxHostSampleHz = 1000

// writeLatencyNote reports whether the producer's own timings say the loss was
// journal write latency, which is the question a capacity drop count raises and
// cannot answer.
func (l captureLoss) writeLatencyNote() string {
	if l.BackpressureMaxNanos == 0 && l.DrainWriteMaxNanos == 0 {
		return ""
	}
	note := fmt.Sprintf(" (longest admission wait %s, longest batch write %s",
		time.Duration(l.BackpressureMaxNanos), time.Duration(l.DrainWriteMaxNanos))
	if l.BackpressureMaxNanos >= admitWaitNanos {
		note += fmt.Sprintf(", at the %s admission deadline: the journal writes, not the record count, are what lost these", time.Duration(admitWaitNanos))
	}
	return note + ")"
}

// poolNote says how often CUPTI found the agent's buffer pool exhausted,
// which is the mechanism behind native drops that a larger pool removes.
func (l captureLoss) poolNote() string {
	p := l.BufferPool
	if p == nil || p.Exhausted == 0 {
		return ""
	}
	return fmt.Sprintf(" (%d buffer request(s) found all %d buffers of %d MiB held; CUDAPROF_BUFFER_POOL raises the count)", p.Exhausted, p.Buffers, p.BufferBytes>>20)
}

// orNil omits the breakdown when the producer reported no activity.
func (l captureLoss) orNil() *captureLoss {
	if l == (captureLoss{}) {
		return nil
	}
	c := l
	return &c
}

// dominant names the mechanism that lost the most records, and what to do
// about it. It is the sentence a caller can act on; the counts alone are not.
// The capability block decides the remedy rather than decorating it: the
// lever below only exists for a run that collected API attribution, and
// offering it to a run that already declined it would be wrong advice.
func (l captureLoss) dominant(capability json.RawMessage) string {
	switch {
	case l.Native == 0 && l.Queue == 0 && l.QueueCapacity == 0:
		return ""
	case l.QueueCapacity >= l.Native && l.QueueCapacity >= l.Queue:
		return fmt.Sprintf("%d lost to the agent's pending ring filling up: the producer outran the drain%s%s", l.QueueCapacity, l.writeLatencyNote(), volumeRemedy(capability))
	case l.Native >= l.Queue:
		return fmt.Sprintf("%d dropped by CUPTI before the agent saw them: the device outran the activity buffers%s%s", l.Native, l.poolNote(), volumeRemedy(capability))
	default:
		return fmt.Sprintf("%d refused by the agent queue (%d oversize, %d contention, %d capacity)", l.Queue, l.QueueOversize, l.QueueContention, l.QueueCapacity)
	}
}

// volumeRemedy names the one lever that reduces journal volume by an order of
// magnitude. Runtime and driver API attribution dominates the record stream --
// the agent's note at cupti_agent.c:880 puts it at 92% of the measured
// journals, and ds4 captures put it at 87% -- and a kernel timeline does not
// need it. Nothing outside the C source says so, which leaves a caller staring
// at a drop count with no reachable action. The lever is named as the flag
// that pulls it rather than as CUDAPROF_API_ACTIVITY=0, the variable the flag
// exports: advice that asks a caller to edit the target's environment by hand
// is advice about the implementation.
//
// It stops short of promising fewer drops, because that does not follow and
// has been measured not to hold. A capacity drop is admission finding the ring
// full, and the wait ends only when the drain publishes a freed tail after its
// batch write returns, so the deadline at cupti_agent.c:50 is really a bound on
// journal write latency: "a write slower than this deadline is what a capacity
// drop is made of". Total volume does not set that latency. Six measured runs
// agree -- cutting volume eightfold left retention anywhere from 1% to 77%,
// a spread wider than the difference between the configurations.
//
// An agent that reports api_record_mode "referenced" already kept only the
// API records activity records name and counted the rest, so the order of
// magnitude is spent; what is left is the referenced records themselves.
func volumeRemedy(capability json.RawMessage) string {
	if !apiRecordsEnabled(capability) {
		return ", and this run already collected no API attribution, so the remaining levers are a shorter workload or fewer captured generations"
	}
	if apiRecordMode(capability) == "referenced" {
		return ", and this run already kept only the API records that activity records name (the rest are counted per cbid), so --api-records=off, which drops those too, buys a smaller journal; that buys smaller inputs, not fewer drops, which on this path track journal write latency rather than record count"
	}
	return ", so re-run with --api-activity=false for a journal roughly an order of magnitude smaller (API attribution is ~87-92% of records and a kernel timeline does not need it); that buys smaller inputs, not fewer drops, which on this path track journal write latency rather than record count"
}

// apiRecordsEnabled reports whether the agent collected runtime and driver API
// records. A producer that reports no capability block is treated as having
// collected them, which is the agent's default when the variable is unset.
func apiRecordsEnabled(capability json.RawMessage) bool {
	if len(capability) == 0 {
		return true
	}
	var c struct {
		APIRecords *bool `json:"api_records"`
	}
	if err := json.Unmarshal(capability, &c); err != nil || c.APIRecords == nil {
		return true
	}
	return *c.APIRecords
}

// apiRecordMode is the agent's api_record_mode, or "" for an agent that
// predates it and kept every API record it collected.
func apiRecordMode(capability json.RawMessage) string {
	var c struct {
		Mode string `json:"api_record_mode"`
	}
	if len(capability) == 0 || json.Unmarshal(capability, &c) != nil {
		return ""
	}
	return c.Mode
}

// retainedFraction is the share of offered records that reached the journal.
// It is the number that says how truncated a capture is; a raw drop count
// beside an unknown total does not.
func (l captureLoss) retainedFraction() (float64, bool) {
	if l.Offered == 0 {
		return 0, false
	}
	return float64(l.Retained) / float64(l.Offered) * 100, true
}

// captureOptions is the policy for one capture invocation. command contains
// the target argv after the -- separator and is never interpreted by a shell.
type captureOptions struct {
	ParityChecksums        bool
	GraphsOff              bool
	ConfigFile             string
	ProcessGroup           string // new (default) or inherited: caller owns group cleanup
	CapturePlanFile        string
	CapturePlanCooperative bool

	// Iterations, when set, runs the iterations gate on the written
	// capture, and the capture fails when the gate does.
	Iterations *iterationsOptions

	// Preset records the named capture preset selected via --preset (e.g. "parity").
	Preset                 string
	presetObserveIsolation bool

	Trace     bool
	Stacks    bool
	stacksSet bool
	Replay    string
	Exclude   []string
	// FollowChildren keeps the generations of processes the target spawned in
	// this capture's totals and projection. It does not decide whether a child
	// is instrumented: the launcher sets only LD_PRELOAD (DYLD_INSERT_LIBRARIES
	// on darwin), which every exec'd process inherits, so a child loads the
	// agent and writes its own generation whatever this says. False leaves
	// those records out of the totals and the pprof while the generations stay
	// listed in worker_generations and their raw journals stay attached, so
	// nothing is hidden by not following them.
	FollowChildren bool
	// APIActivity collects runtime and driver API attribution alongside device
	// activity. It is on by default because the agent's default is on; setting
	// it false exports CUDAPROF_API_ACTIVITY=0, which is the one lever that
	// cuts journal volume by an order of magnitude. apiActivitySet records
	// whether the caller said anything, so an untouched flag leaves the
	// target's own environment alone, as the collection policy below does.
	APIActivity          bool
	apiActivitySet       bool
	APIFirewall          *cuptix.DriverAPIFirewall
	UnfilteredDriverAPIs bool
	// APIRecords, when set, is exported as CUDAPROF_API_RECORDS: "all"
	// keeps every API record, "referenced" (the agent's default) keeps the
	// ones activity records name and counts the rest per cbid, and "off"
	// collects none. Empty leaves the target's environment alone.
	APIRecords string
	// HostSampleHz samples thread run states and CPU tick counters from the
	// native agent. It does not collect host stack traces. hostSampleSet lets
	// zero explicitly disable sampling inherited from the caller's environment.
	HostSampleHz  int
	hostSampleSet bool
	// Memsets collects memset activity. It is off by default: with the kind
	// enabled, cuGraphLaunch has faulted inside libcuda for a CUDA-graph MLX
	// workload on GB10. The launcher always exports CUDAPROF_MEMSETS, so a
	// value inherited from the caller's environment cannot turn it on.
	Memsets        bool
	UnifiedMemory  bool
	MemoryPolicy   bool
	MemoryTimeline bool
	// PCSampling turns on the agent's program-counter sampler, which is what
	// turns a capture into per-line counts. It is off by default because it is
	// not free: measured on GB10 it costs 25-27 microseconds of host drain per
	// launch, which a kernel timeline should not pay for work it never reads.
	PCSampling bool
	// PCSamplingPeriod is the agent's sampling period exponent, 5 to 31. Zero
	// leaves the agent's own default.
	PCSamplingPeriod int
	// PMSampling enables periodic hardware performance monitor sampling via
	// CUPTI PM Sampling (cuptiPmSamplingEnable). Off by default so zero
	// overhead is paid when not requested.
	PMSampling    bool
	pmSamplingSet bool
	// PMSamplingIntervalUS sets the PM sampling interval in microseconds
	// (exported as CUDAPROF_PM_SAMPLING_INTERVAL_US, default 1000 us).
	PMSamplingIntervalUS uint64
	// PMMetrics overrides the comma-separated PM sampling metric list
	// (exported as CUDAPROF_PM_METRICS; defaults to SM active, tensor pipe,
	// and NVLink RX/TX throughput).
	PMMetrics string
	// CrashTrace is how many of the target's last CUDA API callbacks the
	// agent writes to standard error if the target dies of a fault, exported
	// as CUDAPROF_CRASH_TRACE. Zero leaves the agent's default, off.
	CrashTrace int
	// GEMMs records each cuBLASLt matmul the target makes -- shape, types,
	// beta and algorithm -- and the kernels it launched. Off by default:
	// the library formats a log line per call.
	GEMMs bool
	// HWTrace enables CUPTI Hardware Event System (HES) kernel timestamps
	// (--hw-trace, exported as CUDAPROF_HW_TRACE=1). Off by default.
	HWTrace    bool
	hwTraceSet bool
	// Dependencies and GraphLifecycle turn on the agent's driver callback
	// receipts for stream, event and graph dependencies and its graph
	// handle lifecycle, exported as CUDAPROF_DEPENDENCIES and
	// CUDAPROF_GRAPH_LIFECYCLE. Off by default; an inherited value is
	// refused (see nativeKnobs).
	Dependencies   bool
	GraphLifecycle bool
	// Args copies each kernel launch's argument bytes, exported as
	// CUDAPROF_ARGS. Off by default: the copy is on the target's launch
	// path, and the bytes are the target's data.
	Args bool
	// APICallbacks is exported as CUDAPROF_API_CALLBACKS: "all" records
	// every runtime and driver call through the callback API, a diagnostic
	// configuration; "" or "off" enables none.
	APICallbacks string
	// DiagTiming records the agent's own journal writes, CUPTI flushes,
	// buffer completions, admission waits and argument copies with their
	// CLOCK_MONOTONIC times, exported as CUDAPROF_DIAG_TIMING. Off by
	// default: it is a diagnostic, and its records cost journal bytes.
	DiagTiming              bool
	OverheadCounters        bool
	Markers, DriverActivity string
	// Budgets holds the agent budgets a flag set (--args-queue,
	// --args-launch-bytes, --args-total-bytes, --buffer-pool), by variable
	// name. Every other budget is exported at its default; none is taken
	// from the caller's environment. See nativeKnobs.
	Budgets           map[string]string
	RequireComplete   bool
	IsolationReceipt  string
	ObserveIsolation  bool
	RequireIsolation  bool
	StampDevice       bool
	WitnessCompletion bool
	deviceStamp       *diag.SystemInfo
	NoInject          bool
	JSON              bool
	// KeepScratch leaves the session directories in place after the command
	// has published or failed, and names them on stderr.
	KeepScratch bool
	// scratch, when set, is told each session directory this capture
	// creates, so that the command that owns it can remove them.
	scratch *captureScratch
	// LaunchManifest enables the bounded, metadata-only launch manifest in the
	// capture status. It never enables parameter decoding by itself.
	LaunchManifest bool
	// CaptureFileBytes is the per-file budget for artifacts attached to the
	// written capture. Zero means captureFileBytes. The capture records the
	// budget it was written under, and cudaprof's readers admit it from
	// there; a reader that does not trust the capture keeps the cudacapture
	// defaults.
	CaptureFileBytes int64
	// CaptureTotalBytes is the total budget for raw attachments plus generated
	// content. Zero means captureTotalBytes. It is recorded as
	// CaptureFileBytes is.
	CaptureTotalBytes int64
	// ModuleCodeBudget bounds total module CUBIN bytes retained in the capture
	// (default defaultModuleCodeBudget, 128 MiB). Exported to the agent as
	// CUDAPROF_MODULE_TOTAL_BYTES (or a higher staging cap when selective or
	// active-module filtering defers retention until finalize).
	ModuleCodeBudget int64
	// ModuleCodeMaxEntry bounds a single module CUBIN image in bytes (default
	// CaptureFileBytes). Exported to the agent as CUDAPROF_MODULE_FILE_BYTES.
	ModuleCodeMaxEntry int64
	// ModuleFilter is an optional regexp matching target kernel names, ELF
	// .text.<kernel> symbols, or module file/ID names (--module-filter /
	// --code-kernel-filter).
	ModuleFilter string
	// CaptureActiveModules retains only modules referenced by launched kernels
	// in the capture window (--capture-active-modules-only).
	CaptureActiveModules bool
	// AllowPartial accepts a capture that omitted an attachment or holds a
	// journal over MaxJournalRecords. Without it such a capture is still
	// written, but the command exits nonzero naming the flags to rerun with.
	AllowPartial bool
	// AllowIncomplete accepts a capture whose --hw-trace request fell back to
	// software/semaphore tracing (run_completeness="partial", outcome="partial-hw-trace").
	AllowIncomplete bool
	// RecoverUnfinalized admits records from readable generations that carry no
	// finalized record, as an explicitly labelled partial. It never makes a
	// capture successful and never affects a finalized generation.
	RecoverUnfinalized bool
	// CaptureRange, Finalize and FlushInterval are the agent's collection
	// policy. They are launcher options only in the sense that the launcher is
	// what puts them in the target's environment; every one of them is read and
	// enforced inside the injected agent, and a value this launcher accepts is
	// still inert against an agent that does not know it. The names are the
	// contract: CUDAPROF_CAPTURE_RANGE, CUDAPROF_FINALIZE and
	// CUDAPROF_FLUSH_INTERVAL_MS.
	CaptureRange string
	// Dormant arms the agent in dormant mode (CUDAPROF_DORMANT=1) when
	// CaptureRange is cudaProfilerApi*, keeping high-rate driver/runtime API
	// callbacks and activity kinds disabled until a capture range opens.
	// When CaptureRange is cudaProfilerApi* and --dormant was not explicitly
	// passed, dormant mode defaults ON.
	Dormant    bool
	dormantSet bool
	Finalize   string
	// FinalizeRequest arms the controller-owned finalize: the path whose
	// appearance, or a SIGUSR1 to the controller, finalizes every process
	// generation of the capture while the target keeps running. See
	// sessionWatch.
	FinalizeRequest string
	// FinalizeAfter raises the same finalize by itself this long after the
	// target starts; zero leaves the timer off.
	FinalizeAfter time.Duration
	// Processes is the --processes selection of which child generations are
	// part of the capture. Empty selects them all.
	Processes string
	// SummaryFile receives the controller summary; see captureSummary.
	SummaryFile string
	// SummaryDir, when set, receives compact JSON summaries (processes.json,
	// kernels.json, advise.json, launches.json, fleet-sample.json) on finalize
	// so text summaries can leave a Pod without pulling the full .pprof capture.
	SummaryDir string
	// termCh, when set, triggers controller-owned SIGTERM finalization:
	// broadcast finalize to every live agent, wait for acknowledgements, stop
	// the target, write capture + status/summary, and exit 0.
	termCh <-chan struct{}
	// GraphTrace is how the agent traces CUDA graph replays, exported as
	// CUDAPROF_GRAPH_TRACE. Empty leaves the agent's default, graph mode.
	GraphTrace            graphTraceMode
	GraphNodeSampleEvery  string
	GraphNodeSampleWindow string
	// AnnotateGraphs controls capture-only Python module NVTX annotation during
	// CUDA graph capture: "auto" (default: active for SGLang targets, off
	// otherwise), "on", or "off".
	AnnotateGraphs    string
	FlushInterval     time.Duration
	MaxJournalRecords int64
	// StampEnv names environment variables whose values are recorded in the
	// capture, by exact name or by a trailing-* prefix. Nothing is disclosed
	// unless it is named here: an environment carries credentials, and a
	// profile is an artifact people attach to bug reports. The digest below
	// discriminates arms without this.
	StampEnv              []string
	Timeout, DrainTimeout time.Duration
	Output                string
	Inject                string
	// agentSearched lists the paths the default search for the agent tried
	// when it found none. It is empty when the agent was named, found, or
	// not wanted.
	agentSearched []string
	// InjectMode is how the agent is loaded: injectModePreload, the
	// default when empty, or injectModeCUDA.
	InjectMode     string
	Dir            string
	Env            []string
	Stdin          io.Reader
	Stdout, Stderr io.Writer
	// Log receives cudaprof's own warnings, which are not the target's
	// output. Nil means os.Stderr.
	Log     io.Writer
	command []string

	// openGPU opens the GPUs whose clocks are read at capture-range edges.
	// Nil reads them through NVML.
	openGPU gpuOpener

	// newMemSampler constructs the host memory sampler when --preset=parity
	// is active. Nil uses parity.NewMemSampler.
	newMemSampler func(pid int, interval time.Duration) hostMemSampler

	// Metrics is the --metrics value: named sets and counter names, or
	// "off". Empty collects the default set. MetricsExclude is a POSIX
	// extended regular expression naming kernels never to sample.
	Metrics        string
	MetricsExclude string
	// metricsBackend configures counters. Nil asks the loaded CUPTI.
	metricsBackend metricsBackend
	// metricsDir is the request directory given to the agent, set by
	// runCapture when the request could be met.
	metricsDir string

	// producer overrides buildProducer() in tests that exercise version
	// checks from a test binary that carries no vcs.revision of its own.
	producer *producerIdentity

	// ReplaceEmptyOutput records that Output exists and holds no activity
	// records, so this run may take the name. The removal is deliberately not
	// done at parse time: parsing arguments must not delete a file, and the
	// command does it once, before the target runs.
	ReplaceEmptyOutput bool

	// OutputDigestFile names a file the target writes a digest of its
	// output to, such as a hash of its logits (--output-digest-file, or
	// CUDAPROF_OUTPUT_DIGEST_FILE). It is read after the target exits and
	// recorded as output_digest.
	OutputDigestFile string

	// RunIdentity carries run-level join keys (run_id, harness_commit,
	// pod_uid, profiler_mode, generation_id) across captures, summaries,
	// fleet samples, and OTLP traces.
	RunIdentity RunIdentity
}

// hostMemSampler samples host and target memory while a parity-preset
// capture target is running. *parity.MemSampler implements this interface.
type hostMemSampler interface {
	Start()
	Stop() diff.MemoryInput
}

func (o captureOptions) producerIdentity() producerIdentity {
	if o.producer != nil {
		return *o.producer
	}
	return buildProducer()
}

// The values --capture-range and --finalize accept. They are the agent's
// vocabulary, not this command's: each is compared byte for byte against the
// corresponding variable in cupti_agent.c, so a spelling this launcher invents
// would turn the feature off while reading as if it turned it on.
//
// The two are independent requests even though both watch the profiler API.
// Gating asks what to collect; finalizing on a stop asks when to publish it. A
// target that calls only cuProfilerStop, to hand the agent the flush its exit
// path will never run, wants the second and not the first, so neither value
// implies the other and neither is refused without the other.
// The values --inject-mode accepts. Preload puts the agent in LD_PRELOAD, so
// every process the target starts loads it; cuda-injection names it in
// CUDA_INJECTION64_PATH, which the driver loads during cuInit, so only a
// process that initializes CUDA does. The agent is the same library either
// way.
const (
	injectModePreload = "preload"
	injectModeCUDA    = "cuda-injection"
)

const (
	captureRangeNone              = "none"
	captureRangeProfilerAPI       = "cudaProfilerApi"
	captureRangeProfilerAPIGlobal = "cudaProfilerApi:global"
	finalizeExit                  = "exit"
	finalizeProfilerStop          = "profiler-stop"
	finalizeExitGroup             = "exit-group"
	annotateGraphsAuto            = "auto"
	annotateGraphsOn              = "on"
	annotateGraphsOff             = "off"
)

// captureAnnotateGraphs records whether capture-only CUDA graph module NVTX
// annotation (--annotate-graphs=auto|on|off) was configured and active for the
// run, so comparability gates can distinguish annotated from unannotated runs.
type captureAnnotateGraphs struct {
	Mode   string `json:"mode"`
	Active bool   `json:"active"`
}

func parseAnnotateGraphsMode(v string) (string, error) {
	switch strings.ToLower(strings.TrimSpace(v)) {
	case annotateGraphsAuto, annotateGraphsOn, annotateGraphsOff:
		return strings.ToLower(strings.TrimSpace(v)), nil
	default:
		return "", fmt.Errorf("invalid --annotate-graphs mode %q (%s, %s or %s)", v, annotateGraphsAuto, annotateGraphsOn, annotateGraphsOff)
	}
}

func isSGLangTargetCommand(cmd []string) bool {
	for _, arg := range cmd {
		if strings.Contains(strings.ToLower(arg), "sglang") {
			return true
		}
	}
	return false
}

func resolveAnnotateGraphs(o captureOptions) captureAnnotateGraphs {
	mode := o.AnnotateGraphs
	if mode == "" {
		mode = annotateGraphsOff
	}
	return captureAnnotateGraphs{Mode: mode, Active: mode == annotateGraphsOn}
}

// captureResult records target termination beside capture status. A capture
// can fail while its target succeeds, but not the other way round: a complete
// capture of a target that died or exited nonzero is reported as
// captureOutcomeTargetFailed, with capture_success false, because its records
// stop where the target did.
type captureResult struct {
	ParityChecksums     bool                   `json:"parity_checksums,omitempty"`
	ProcessGroup        string                 `json:"process_group,omitempty"`
	ProcessCleanupScope string                 `json:"process_cleanup_scope,omitempty"`
	StacksRequested     bool                   `json:"stacks_requested,omitempty"`
	AnnotateGraphs      *captureAnnotateGraphs `json:"annotate_graphs,omitempty"`
	RunIdentity         *RunIdentity           `json:"run_identity,omitempty"`
	Isolation           *obs_cudaprof.Result   `json:"gpu_isolation,omitempty"`
	IsolationBinding    obs_cudaprof.Binding   `json:"isolation_binding"`
	isolationRaw        []byte
	descriptors         []obs_cudaprof.MetricDescriptor
	observations        []obs_cudaprof.Observation
	planBudget          *obs_cudaprof.CaptureBudget
	// keepScratch says the session directory outlives the command, so a
	// written capture may name it.
	keepScratch bool

	CapturePlanManifest json.RawMessage `json:"capture_plan_manifest,omitempty"`
	CapturePlanError    string          `json:"capture_plan_error,omitempty"`

	Protocol       int    `json:"protocol"`
	Session        string `json:"session"`
	State          string `json:"state"`
	Outcome        string `json:"outcome"`
	CaptureSuccess bool   `json:"capture_success"`
	TargetPID      int    `json:"target_pid"`
	TargetExitCode int    `json:"target_exit_code"`
	TargetSignal   string `json:"target_signal,omitempty"`
	// TargetEndNanos is CLOCK_MONOTONIC when the controller's wait for the
	// target returned: an upper bound on when the target ended, on the
	// timeline of each generation's finalize_monotonic_nanos. Zero when the
	// system has no such clock.
	TargetEndNanos       uint64   `json:"target_end_monotonic_nanos,omitempty"`
	Cancelled            bool     `json:"cancelled,omitempty"`
	ControllerSIGTERM    bool     `json:"controller_sigterm,omitempty"`
	TransportReady       bool     `json:"transport_ready"`
	BootstrapSeen        bool     `json:"bootstrap_seen"`
	CollectorFinalized   bool     `json:"collector_finalized"`
	FinalizeTrigger      string   `json:"finalize_trigger,omitempty"`
	UnfinalizedChildPIDs []uint64 `json:"unfinalized_child_pids,omitempty"`
	ActivityRecords      uint64   `json:"activity_records"`
	ExternalRecords      uint64   `json:"external_records,omitempty"`
	// HostSampleRecords counts the producer's per-thread host run-state
	// records. It is not device work and is deliberately separate from
	// ActivityRecords: it is what says whether the host was running, blocked
	// on I/O, or asleep during a device gap.
	HostSampleRecords uint64          `json:"host_sample_records,omitempty"`
	TotalDriverAPIs   uint64          `json:"total_driver_apis,omitempty"`
	KeptDriverAPIs    uint64          `json:"kept_driver_apis,omitempty"`
	DroppedDriverAPIs uint64          `json:"dropped_driver_apis,omitempty"`
	APIRecords        []captureAPI    `json:"api_records,omitempty"`
	WorkerGenerations []captureWorker `json:"worker_generations,omitempty"`
	// ProcessCompleteness classifies every process generation of the run
	// and says which of them the capture's completeness rests on. See
	// processCompleteness.
	ProcessCompleteness *processCompleteness `json:"process_completeness,omitempty"`
	// FinalizeRequest is the controller's receipt of a finalize it issued
	// itself (--finalize-request). Nil when none was issued.
	FinalizeRequest *finalizeReceipt `json:"finalize_request,omitempty"`
	// targetGeneration is the target's own qualified generation, which is
	// not among WorkerGenerations.
	targetGeneration captureWorker
	// processSelection is the --processes value the capture ran under.
	processSelection string
	// RecordLoss breaks down what the producer never wrote, when the agent
	// reported it. It is nil when nothing was lost or when the capture came
	// from a producer that does not publish the breakdown.
	RecordLoss *captureLoss `json:"record_loss,omitempty"`
	// RunCompleteness reports whole-run qualification independently of
	// CaptureSuccess, and UnqualifiedGenerations counts the generations that
	// cost it. Per-generation detail stays in WorkerGenerations.
	RunCompleteness        string `json:"run_completeness"`
	UnqualifiedGenerations uint64 `json:"unqualified_generations,omitempty"`
	// ChildrenFollowed says whether the totals above include the generations
	// of processes the target spawned. It carries no omitempty: a reader that
	// cannot see this field cannot tell a whole-run total from a target-only
	// one, and the dangerous value is the false one.
	ChildrenFollowed bool `json:"children_followed"`
	// InjectMode records how the agent was loaded when one was: "preload"
	// or "cuda-injection". Under cuda-injection a process that never
	// initialized CUDA writes no journal, so a target with no generation of
	// its own is expected there and is not a transport failure.
	InjectMode string `json:"inject_mode,omitempty"`
	// ExcludedPatterns, ExcludedRecords and ExcludedNanos report what --exclude
	// removed from the projection. The totals above stay journal totals, so
	// activity_samples == activity_records - excluded_records, less the
	// records of Metrics.SetAside when counters were sampled.
	ExcludedPatterns []string `json:"excluded_patterns,omitempty"`
	ExcludedRecords  uint64   `json:"excluded_records,omitempty"`
	ExcludedNanos    uint64   `json:"excluded_nanos,omitempty"`
	// OmittedFiles records artifacts left out of the written capture because
	// they exceeded the per-file budget. Their exact size and digest are kept
	// so an omission is always visible and the original stays identifiable.
	OmittedFiles []captureOmittedFile `json:"omitted_files,omitempty"`
	// Limits records the bounds the capture was written under and the sizes
	// that decide what a reader needs to decode it.
	Limits *captureLimits `json:"limits,omitempty"`
	// Modules records every device module image the agent saw the driver
	// load, including the ones it declined to store. It is the census the
	// embedded cubins are drawn from: a module missing from the capture is
	// either absent here, meaning the target never loaded it, or present with
	// Stored false, meaning the capture chose not to keep it.
	Modules []captureModule `json:"modules,omitempty"`
	// ModuleCode records the effective module code capture policy and exact
	// counts/bytes of stored, skipped-by-filter, and skipped-by-budget modules.
	ModuleCode *capturefiles.ModuleCodeAccounting `json:"module_code,omitempty"`
	// ModuleJoin says how many kernel records carry the digest of the image
	// they ran from, out of all kernel records, and why the rest do not. It
	// is present when the capture collected modules.
	ModuleJoin *captureModuleJoin `json:"module_join,omitempty"`
	// APICalls counts, per cbid, the runtime and driver API calls whose
	// records the agent did not keep because no activity record names them.
	// It is absent when the agent kept every API record or collected none.
	APICalls *captureAPICalls `json:"api_calls,omitempty"`
	// Args says how many kernel records carry the argument bytes they were
	// launched with, out of all kernel records, by path and by every reason
	// bytes are missing. It is present when the capture asked for arguments.
	Args *captureArgsJoin `json:"args,omitempty"`
	// APICallbacks puts the agent's callback records of every API call
	// beside the activity API records. It is present when the capture
	// asked for all-API callbacks (--api-callbacks all).
	APICallbacks *captureAPICallbacks `json:"api_callbacks,omitempty"`
	// Diagnostic says the agent was asked for a diagnostic configuration,
	// whose overhead is not the default's, and DiagnosticKnobs names the
	// switches; see nativeKnob.Diagnostic.
	Diagnostic      bool     `json:"diagnostic,omitempty"`
	DiagnosticKnobs []string `json:"diagnostic_knobs,omitempty"`
	// PCSamples and PCSampling report the agent's program-counter sampler:
	// one entry per distinct sampled PC and one summary of what the sampler
	// itself saw. They are absent unless the capture asked for sampling.
	PCSamples  []capturePCSample  `json:"pc_samples,omitempty"`
	PCSampling *capturePCSampling `json:"pc_sampling,omitempty"`
	// PMSampling reports timeline-aligned periodic hardware PM sampling
	// summaries (SM active, tensor pipe, NVLink throughput) and collector
	// overhead stats when --pm-sampling was requested.
	PMSampling *timeline.PMSamplingSummary `json:"pm_sampling,omitempty"`
	// HWTrace reports the outcome of --hw-trace (CUPTI Hardware Event System
	// kernel timestamp tracing) when requested.
	HWTrace *HWTraceSummary `json:"hw_trace,omitempty"`
	// Metrics reports the hardware counters sampled per kernel, or why
	// there are none. It is absent when no agent was injected.
	Metrics *captureMetrics `json:"metrics,omitempty"`
	// GraphReplayAttribution summarizes per-graph and per-node durations alongside
	// launch-vs-timed coverage and attribution source ("kernel" vs "graph_trace").
	GraphReplayAttribution *GraphReplayAttribution `json:"graph_replay_attribution,omitempty"`
	// GraphTraceMode is the active graph trace mode ("node", "graph", "off", or
	// "requested_unavailable"), surfaced at the top level of capture-status.json
	// so summaries and fleet consumers do not have to unpack capability JSON.
	GraphTraceMode string `json:"graph_trace_mode,omitempty"`
	// OutputDigest is the digest of the target's output read from
	// --output-digest-file after the target exited. Two captures whose
	// digests differ ran different computations, and cudaprof delta does not
	// score their difference as a speedup. Empty when no file was given.
	OutputDigest string `json:"output_digest,omitempty"`
	// OutputDigestError says why the digest file could not be read.
	OutputDigestError string `json:"output_digest_error,omitempty"`
	// RecoveredGenerations and RecoveredActivityRecords count only what came
	// from unfinalized generations, so a reader can subtract the recovered
	// contribution from the totals above. They are zero unless recovery was
	// explicitly requested and at least one generation was recovered.
	RecoveredGenerations     uint64               `json:"recovered_generations,omitempty"`
	RecoveredActivityRecords uint64               `json:"recovered_activity_records,omitempty"`
	RecoveredDroppedRecords  uint64               `json:"recovered_dropped_records,omitempty"`
	DroppedRecords           uint64               `json:"dropped_records"`
	ActivityNanos            uint64               `json:"activity_nanos"`
	CopyBytes                uint64               `json:"copy_bytes"`
	Activities               []captureActivity    `json:"activities,omitempty"`
	LaunchManifest           json.RawMessage      `json:"launch_manifest,omitempty"`
	PhaseReceipt             *capturePhaseReceipt `json:"phase_receipt,omitempty"`
	// GPUTelemetry summarizes unprivileged NVML clock, power, thermal, and
	// throttle telemetry sampled across the capture. Nil when NVML is
	// unavailable (for example on macOS or hosts without libnvidia-ml.so.1).
	GPUTelemetry *gpuTelemetrySummary `json:"gpu_telemetry,omitempty"`
	// GlobalRange records cross-process capture-range coordination when
	// --capture-range=cudaProfilerApi:global is active: which process opened
	// and closed each phase, per-process edge timestamps, and whether phase
	// boundaries are clock-aligned across participating processes.
	GlobalRange *captureGlobalRange `json:"global_range,omitempty"`
	// WallClock places the capture's CLOCK_MONOTONIC timestamps, the range
	// edges among them, in wall time. It is nil where the controller has no
	// CLOCK_MONOTONIC.
	WallClock  *captureWallClock `json:"wall_clock,omitempty"`
	Capability json.RawMessage   `json:"capability,omitempty"`
	// NativeKnobs is every CUDAPROF_ variable the agent reads, with the
	// value the target was given and where it came from; see nativeKnobs.
	// NativeKnobMismatch names each budget the agent's capability record
	// reports at another value, and each switch it reports taken otherwise
	// than the exported value asks (see checkNativeKnobs).
	NativeKnobs        map[string]nativeKnobValue `json:"native_knobs,omitempty"`
	NativeKnobMismatch []string                   `json:"native_knob_mismatch,omitempty"`
	// NVTX says whether the target's NVTX ranges reach the agent; see
	// nvtxInjection. It is absent when no agent was injected.
	NVTX              *nvtxInjection     `json:"nvtx_injection,omitempty"`
	CompletionWitness *captureCompletion `json:"completion_witness,omitempty"`
	CompletionError   string             `json:"completion_witness_error,omitempty"`
	SystemInfo        *diag.SystemInfo   `json:"system_info,omitempty"`
	Target            *targetEnvironment `json:"target_environment,omitempty"`
	CaptureError      string             `json:"capture_error,omitempty"`
	ScratchDir        string             `json:"scratch_dir,omitempty"`
}

// HWTraceSummary records whether CUPTI Hardware Event System (HES) kernel
// timestamp tracing (--hw-trace) was requested, whether it became active, how
// it was enabled, and why it fell back to software/semaphore tracing if not.
// BufferMB / BufferMBRequested / BufferSetResult record CUPTI_ACTIVITY_ATTR_HES_BUFFER_SIZE
// (configured via CUDAPROF_HW_TRACE_BUFFER_MB; on CUPTI 2026.4.0 / sm_121a,
// zero-timestamp failures are invariant to buffer size across 128/512/1024 MB),
// and ZeroTSKernels counts kernel records emitted with start=0, end=0.
type HWTraceSummary struct {
	Requested         bool   `json:"requested"`
	Active            bool   `json:"active"`
	Method            string `json:"method,omitempty"`
	EnableResult      int    `json:"enable_result,omitempty"`
	EnableError       string `json:"enable_error,omitempty"`
	FallbackReason    string `json:"fallback_reason,omitempty"`
	BufferMB          uint64 `json:"buffer_mb,omitempty"`
	BufferMBRequested uint64 `json:"buffer_mb_requested,omitempty"`
	BufferSetResult   int    `json:"buffer_set_result,omitempty"`
	ZeroTSKernels     int    `json:"zero_ts_kernels,omitempty"`
}

// captureActivity represents one observed GPU kernel execution or memory copy.
type captureActivity = obs_cudaprof.ActivityRecord

// ActivityRecord is exported for callers inspecting captured activities.
type ActivityRecord = obs_cudaprof.ActivityRecord

// captureAPI retains driver/runtime launch context separately from GPU
// activity totals. Its timestamps describe the host API call, not GPU work.
type captureAPI = obs_cudaprof.APIRecord

// captureArtifactBudget bounds the artifact a capture writes. It is a producer
// policy, applied before anything is embedded, not a limit discovered at the
// end: an attachment that does not fit is omitted with its exact size and
// digest so the capture is still written. A zero field means the capture
// default, captureFileBytes or captureTotalBytes.
type captureArtifactBudget struct {
	FileBytes            int64
	TotalBytes           int64
	ModuleCodeBudget     int64
	ModuleCodeMaxEntry   int64
	ModuleFilter         string
	CaptureActiveModules bool
}

// effective substitutes the package default for every unset field.
func (b captureArtifactBudget) effective() captureArtifactBudget {
	if b.ModuleCodeBudget <= 0 {
		b.ModuleCodeBudget = defaultModuleCodeBudget
	}
	if b.FileBytes <= 0 {
		b.FileBytes = max(captureFileBytes, b.ModuleCodeMaxEntry)
	}
	if b.ModuleCodeMaxEntry <= 0 {
		b.ModuleCodeMaxEntry = b.FileBytes
	}
	if b.TotalBytes <= 0 {
		b.TotalBytes = max(captureTotalBytes, b.ModuleCodeBudget)
	}
	return b
}

// captureOmittedFile identifies one artifact that was not attached. The
// digest is of the complete file on disk, so a separately retained copy can be
// matched to the capture that omitted it.
type captureOmittedFile struct {
	Name   string `json:"name"`
	Bytes  int64  `json:"bytes"`
	SHA256 string `json:"sha256"`
	Reason string `json:"reason"`
}

// captureWorker records child process generations without merging them into
// the target's identity-qualified profile.
type captureWorker struct {
	Process         uint64 `json:"process"`
	Generation      uint64 `json:"generation"`
	Records         uint64 `json:"records"`
	ActivityRecords uint64 `json:"activity_records"`
	Finalized       bool   `json:"finalized"`
	Failure         string `json:"failure,omitempty"`
	Disposition     string `json:"disposition"`
	// FinalizeTrigger is the route that finalized this generation, as its
	// finalized record names it; empty when it never finalized.
	FinalizeTrigger string `json:"finalize_trigger,omitempty"`
	// FinalizeNanos is the CLOCK_MONOTONIC stamp of the finalized record,
	// taken by the agent after everything CUPTI held was flushed; zero when
	// the generation never finalized.
	FinalizeNanos uint64 `json:"finalize_monotonic_nanos,omitempty"`
	// NoDeviceWork says the generation finalized having recorded no kernel,
	// copy or set: it initialized CUDA, or did not, and launched nothing.
	NoDeviceWork bool `json:"no_device_work,omitempty"`
	// DeviceActive reports the producer's note that CUPTI asked this
	// generation for an activity buffer: it had device work to record.
	DeviceActive bool `json:"device_active,omitempty"`
	// Command is the generation's command line as the controller read it
	// while the process ran; empty when it was not read. See --processes.
	Command string `json:"command,omitempty"`
	// Unselected says --processes left this generation out of the capture.
	Unselected bool `json:"unselected,omitempty"`
	// Schedstat records the Linux /proc/<pid>/schedstat delta sampled while
	// the process was watched; nil when unavailable.
	Schedstat *processSchedstat `json:"schedstat,omitempty"`
}

// parseCaptureArgs parses only the launcher options before --. This preserves
// every target argument, including strings beginning with a dash.
func parseCaptureArgs(args []string) (captureOptions, error) {
	o := captureOptions{ProcessGroup: "new", Trace: true, APIActivity: true, FollowChildren: true, Replay: "off", Timeout: 0, DrainTimeout: 2 * time.Second}
	for j := 0; j < len(args); j++ {
		if args[j] == "--" {
			break
		}
		name, value, hasValue := strings.Cut(args[j], "=")
		if name == "--config" || name == "-config" {
			cfgPath, next, err := captureValue(args, j, value, hasValue)
			if err != nil {
				return o, err
			}
			j = next
			cfg, err := LoadCollectorConfig(cfgPath)
			if err != nil {
				return o, err
			}
			o.ConfigFile = cfgPath
			cfg.applyToCaptureOptions(&o)
		}
	}
	for j := 0; j < len(args); j++ {
		if args[j] == "--" {
			break
		}
		name, value, hasValue := strings.Cut(args[j], "=")
		if name == "--preset" || name == "-preset" {
			preset, next, err := captureValue(args, j, value, hasValue)
			if err != nil {
				return o, err
			}
			j = next
			if err := applyCapturePreset(&o, preset); err != nil {
				return o, err
			}
		}
	}
	var i int
	for i < len(args) {
		arg := args[i]
		if arg == "--" {
			i++
			break
		}
		if !strings.HasPrefix(arg, "-") {
			return o, fmt.Errorf("capture option %q must appear before --", arg)
		}
		name, value, hasValue := strings.Cut(arg, "=")
		switch name {
		case "-h", "-help", "--help":
			return o, flag.ErrHelp
		case "--config", "-config":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			o.ConfigFile = v
		case "--preset", "-preset":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			o.Preset = v
		case "--trace":
			o.Trace = true
		case "--stacks":
			v, err := captureBool(name, value, hasValue)
			if err != nil {
				return o, err
			}
			o.Stacks, o.stacksSet = v, true
		case "--follow-children", "-follow-children":
			v, err := captureBool(name, value, hasValue)
			if err != nil {
				return o, err
			}
			o.FollowChildren = v
		case "--api-activity", "-api-activity":
			v, err := captureBool(name, value, hasValue)
			if err != nil {
				return o, err
			}
			o.APIActivity, o.apiActivitySet = v, true
		case "--api-firewall", "-api-firewall":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			fw, unfiltered, err := parseAPIFirewallSpec(v)
			if err != nil {
				return o, err
			}
			o.APIFirewall = fw
			o.UnfilteredDriverAPIs = unfiltered
		case "--memsets", "-memsets":
			v, err := captureBool(name, value, hasValue)
			if err != nil {
				return o, err
			}
			o.Memsets = v
		case "--memory-policy", "-memory-policy":
			v, err := captureBool(name, value, hasValue)
			if err != nil {
				return o, err
			}
			o.MemoryPolicy = v
		case "--memory-timeline", "-memory-timeline":
			v, err := captureBool(name, value, hasValue)
			if err != nil {
				return o, err
			}
			o.MemoryTimeline = v
		case "--unified-memory", "-unified-memory":
			v, err := captureBool(name, value, hasValue)
			if err != nil {
				return o, err
			}
			o.UnifiedMemory = v
		case "--pcsampling", "-pcsampling":
			v, err := captureBool(name, value, hasValue)
			if err != nil {
				return o, err
			}
			o.PCSampling = v
		case "--pm-sampling", "-pm-sampling":
			v, err := captureBool(name, value, hasValue)
			if err != nil {
				return o, err
			}
			o.PMSampling, o.pmSamplingSet = v, true
		case "--pm-sampling-interval-us", "-pm-sampling-interval-us":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			n, err := strconv.ParseUint(v, 10, 64)
			if err != nil || n < 1 || n > 1000000 {
				return o, fmt.Errorf("invalid %s %q (1 to 1000000)", name, v)
			}
			o.PMSamplingIntervalUS = n
			o.PMSampling, o.pmSamplingSet = true, true
		case "--pm-metrics", "-pm-metrics":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			v = strings.TrimSpace(v)
			if v == "" {
				return o, fmt.Errorf("invalid %s: metric list is empty", name)
			}
			o.PMMetrics = v
			o.PMSampling, o.pmSamplingSet = true, true
		case "--host-sample-hz", "-host-sample-hz":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			n, err := strconv.Atoi(v)
			if err != nil || n < 0 || n > maxHostSampleHz {
				return o, fmt.Errorf("invalid %s %q (0 to %d)", name, v, maxHostSampleHz)
			}
			o.HostSampleHz, o.hostSampleSet = n, true
		case "--gemms", "-gemms":
			v, err := captureBool(name, value, hasValue)
			if err != nil {
				return o, err
			}
			o.GEMMs = v
		case "--hw-trace", "-hw-trace":
			v, err := captureBool(name, value, hasValue)
			if err != nil {
				return o, err
			}
			o.HWTrace, o.hwTraceSet = v, true
		case "--dependencies", "-dependencies":
			v, err := captureBool(name, value, hasValue)
			if err != nil {
				return o, err
			}
			o.Dependencies = v
		case "--graph-lifecycle", "-graph-lifecycle":
			v, err := captureBool(name, value, hasValue)
			if err != nil {
				return o, err
			}
			o.GraphLifecycle = v
		case "--args", "-args":
			v, err := captureBool(name, value, hasValue)
			if err != nil {
				return o, err
			}
			o.Args = v
		case "--markers", "--driver-activity":
			v, err := captureBool(name, value, hasValue)
			if err != nil {
				return o, err
			}
			if name == "--markers" {
				o.Markers = onOff(v)
			} else {
				o.DriverActivity = onOff(v)
			}
		case "--overhead-counters":
			v, err := captureBool(name, value, hasValue)
			if err != nil {
				return o, err
			}
			o.OverheadCounters = v
		case "--diag-timing", "-diag-timing":
			v, err := captureBool(name, value, hasValue)
			if err != nil {
				return o, err
			}
			o.DiagTiming = v
		case "--args-queue", "--args-launch-bytes", "--args-total-bytes", "--buffer-pool":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			if o.Budgets == nil {
				o.Budgets = map[string]string{}
			}
			if err := parseNativeBudget(o.Budgets, strings.TrimPrefix(name, "--"), v); err != nil {
				return o, err
			}
		case "--metrics", "-metrics":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			if v != metricsOff && v != metricsOn {
				if _, err := parseMetricsSpec(v); err != nil {
					return o, fmt.Errorf("invalid %s: %w", name, err)
				}
			}
			o.Metrics = v
		case "--metrics-exclude", "-metrics-exclude":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			if err := validateMetricsExclude(v); err != nil {
				return o, fmt.Errorf("invalid %s %q: %w", name, v, err)
			}
			o.MetricsExclude = v
		case "--pcsampling-period":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			n, err := strconv.Atoi(v)
			if err != nil || n < 5 || n > 31 {
				return o, fmt.Errorf("invalid %s %q", name, v)
			}
			o.PCSamplingPeriod, o.PCSampling = n, true
		case "--crash-trace":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			n, err := strconv.Atoi(v)
			if err != nil || n < 1 || n > maxCrashTrace {
				return o, fmt.Errorf("invalid %s %q (1 to %d)", name, v, maxCrashTrace)
			}
			o.CrashTrace = n
		case "--stamp-device":
			o.StampDevice = true
		case "--witness-device-completion":
			o.WitnessCompletion = true
		case "--observe-isolation":
			o.ObserveIsolation = true
			o.presetObserveIsolation = false
		case "--require-isolation":
			o.RequireIsolation = true
		case "--isolation-receipt":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			o.IsolationReceipt = v
			if o.presetObserveIsolation {
				o.ObserveIsolation = false
				o.presetObserveIsolation = false
			}
		case "--require-complete":
			o.RequireComplete = true
		case "--allow-partial":
			o.AllowPartial = true
		case "--allow-incomplete", "-allow-incomplete":
			o.AllowIncomplete = true
		case "--recover-unfinalized":
			o.RecoverUnfinalized = true
		case "--capture-total-bytes":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			n, err := strconv.ParseInt(v, 10, 64)
			if err != nil || n <= 0 {
				return o, fmt.Errorf("invalid %s %q", name, v)
			}
			o.CaptureTotalBytes = n
		case "--capture-file-bytes":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			n, err := strconv.ParseInt(v, 10, 64)
			if err != nil || n <= 0 {
				return o, fmt.Errorf("invalid %s %q", name, v)
			}
			o.CaptureFileBytes = n
		case "--module-code-budget", "-module-code-budget":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			n, err := parseByteSize(v)
			if err != nil {
				return o, fmt.Errorf("invalid %s %q", name, v)
			}
			o.ModuleCodeBudget = n
		case "--module-code-max-entry", "-module-code-max-entry":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			n, err := parseByteSize(v)
			if err != nil {
				return o, fmt.Errorf("invalid %s %q", name, v)
			}
			o.ModuleCodeMaxEntry = n
		case "--module-filter", "-module-filter", "--code-kernel-filter", "-code-kernel-filter":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			if v == "" {
				return o, fmt.Errorf("invalid %s: pattern is empty", name)
			}
			if _, err := regexp.Compile(v); err != nil {
				return o, fmt.Errorf("invalid %s %q: %w", name, v, err)
			}
			o.ModuleFilter = v
		case "--capture-active-modules-only", "-capture-active-modules-only":
			v, err := captureBool(name, value, hasValue)
			if err != nil {
				return o, err
			}
			o.CaptureActiveModules = v
		case "--max-records", "-max-records":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			n, err := strconv.ParseInt(v, 10, 64)
			if err != nil || n <= 0 {
				return o, fmt.Errorf("invalid %s %q", name, v)
			}
			o.MaxJournalRecords = n
		case "--capture-range", "-capture-range":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			if v != captureRangeNone && v != captureRangeProfilerAPI && v != captureRangeProfilerAPIGlobal {
				return o, fmt.Errorf("invalid capture range %q (%s, %s or %s)", v, captureRangeNone, captureRangeProfilerAPI, captureRangeProfilerAPIGlobal)
			}
			o.CaptureRange = v
		case "--dormant", "-dormant":
			v, err := captureBool(name, value, hasValue)
			if err != nil {
				return o, err
			}
			o.Dormant = v
			o.dormantSet = true
		case "--graphs":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			if v != "off" {
				return o, errors.New("--graphs accepts only off")
			}
			o.GraphsOff = true
		case "--parity-checksums":
			v, err := captureBool(name, value, hasValue)
			if err != nil {
				return o, err
			}
			o.ParityChecksums = v
		case "--graph-trace", "-graph-trace":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			m, err := parseGraphTraceMode(v)
			if err != nil {
				return o, err
			}
			o.GraphTrace = m
		case "--graph-node-sample-every", "-graph-node-sample-every", "--graph-node-sample-window", "-graph-node-sample-window":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			n, err := strconv.ParseUint(v, 10, 64)
			window := strings.HasSuffix(name, "-window")
			if err != nil || (window && n == 0) {
				return o, fmt.Errorf("invalid %s value %q", name, v)
			}
			if window {
				o.GraphNodeSampleWindow = strconv.FormatUint(n, 10)
			} else {
				o.GraphNodeSampleEvery = strconv.FormatUint(n, 10)
			}
		case "--annotate-graphs", "-annotate-graphs":
			v := annotateGraphsOn
			if hasValue {
				v = value
			} else if i+1 < len(args) && !strings.HasPrefix(args[i+1], "-") {
				i++
				v = args[i]
			}
			m, err := parseAnnotateGraphsMode(v)
			if err != nil {
				return o, err
			}
			o.AnnotateGraphs = m
		case "--run-id", "-run-id":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			o.RunIdentity.RunID = v
		case "--harness-commit", "-harness-commit":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			o.RunIdentity.HarnessCommit = v
		case "--pod-uid", "-pod-uid":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			o.RunIdentity.PodUID = v
		case "--generation-id", "-generation-id":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			o.RunIdentity.GenerationID = v
		case "--finalize", "-finalize":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			if v != finalizeExit && v != finalizeProfilerStop && v != finalizeExitGroup {
				return o, fmt.Errorf("invalid finalize trigger %q (%s, %s or %s)", v, finalizeExit, finalizeProfilerStop, finalizeExitGroup)
			}
			o.Finalize = v
		case "--finalize-request", "-finalize-request":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			if v == "" {
				return o, fmt.Errorf("%s requires a path", name)
			}
			o.FinalizeRequest = v
		case "--finalize-after", "-finalize-after":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			d, err := time.ParseDuration(v)
			if err != nil || d <= 0 {
				return o, fmt.Errorf("invalid %s %q: want a duration such as 30s", name, v)
			}
			o.FinalizeAfter = d
		case "--processes", "-processes":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			if _, err := parseProcessSelection(v); err != nil {
				return o, err
			}
			o.Processes = v
		case "--summary", "-summary":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			if v == "" {
				return o, fmt.Errorf("%s requires a path", name)
			}
			o.SummaryFile = v
		case "--summary-dir", "-summary-dir":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			if v == "" {
				return o, fmt.Errorf("%s requires a directory path", name)
			}
			o.SummaryDir = v
		case "--flush-interval", "-flush-interval":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			d, err := time.ParseDuration(v)
			if err != nil || d <= 0 {
				return o, fmt.Errorf("invalid %s %q", name, v)
			}
			// The agent takes whole milliseconds, so a sub-millisecond interval
			// would round to zero and read as "no periodic flush" -- the exact
			// state the caller was asking to leave.
			if d < time.Millisecond {
				return o, fmt.Errorf("flush interval %q is below the agent's 1ms resolution", v)
			}
			o.FlushInterval = d
		case "--exclude", "-exclude":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			o.Exclude = append(o.Exclude, v)
		case "--api-callbacks", "-api-callbacks":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			if v != "all" && v != "off" {
				return o, fmt.Errorf("invalid api callbacks mode %q (all or off)", v)
			}
			o.APICallbacks = v
		case "--api-records":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			if v != "all" && v != "referenced" && v != "off" {
				return o, fmt.Errorf("invalid api records mode %q", v)
			}
			o.APIRecords = v
		case "--replay":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			if v != "off" && v != "application" && v != "kernel" {
				return o, fmt.Errorf("invalid replay mode %q", v)
			}
			o.Replay = v
		case "--process-group":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			if v != "new" && v != "inherited" {
				return o, fmt.Errorf("invalid process group policy %q", v)
			}
			o.ProcessGroup = v
		case "--timeout", "--drain-timeout":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			d, err := time.ParseDuration(v)
			if err != nil || d <= 0 {
				return o, fmt.Errorf("invalid %s %q", name, v)
			}
			if name == "--timeout" {
				o.Timeout = d
			} else {
				o.DrainTimeout = d
			}
		case "--output", "-o":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			o.Output = v
		case "--output-digest-file":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			o.OutputDigestFile = v
		case "--inject":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			o.Inject = v
		case "--stamp-env":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			for _, name := range strings.Split(v, ",") {
				if name = strings.TrimSpace(name); name != "" {
					o.StampEnv = append(o.StampEnv, name)
				}
			}
		case "--inject-mode", "-inject-mode":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			if v != injectModePreload && v != injectModeCUDA {
				return o, fmt.Errorf("invalid inject mode %q (%s or %s)", v, injectModePreload, injectModeCUDA)
			}
			o.InjectMode = v
		case "--no-inject":
			o.NoInject = true
		case "--json":
			o.JSON = true
		case "--keep-scratch":
			o.KeepScratch = true
		case "--capture-plan-cooperative":
			o.CapturePlanCooperative = true
		case "--capture-plan":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			if v == "" {
				return o, fmt.Errorf("capture plan path is empty")
			}
			o.CapturePlanFile = v
		case "--launch-manifest":
			o.LaunchManifest = true
		case "--iteration-marker", "--skip-iterations", "--expect-markers":
			v, next, err := captureValue(args, i, value, hasValue)
			if err != nil {
				return o, err
			}
			i = next
			if o.Iterations == nil {
				o.Iterations = &iterationsOptions{skip: 1}
			}
			switch name {
			case "--iteration-marker":
				if _, err := regexp.Compile(v); err != nil {
					return o, fmt.Errorf("invalid %s: %w", name, err)
				}
				o.Iterations.marker = v
			case "--skip-iterations":
				o.Iterations.skip, err = strconv.Atoi(v)
				if err != nil || o.Iterations.skip < 0 {
					return o, fmt.Errorf("invalid %s %q", name, v)
				}
			case "--expect-markers":
				o.Iterations.expect, err = strconv.Atoi(v)
				if err != nil || o.Iterations.expect < 1 {
					return o, fmt.Errorf("invalid %s %q", name, v)
				}
			}
		default:
			return o, unknownCaptureOption(name)
		}
		i++
	}
	if i == 0 || i >= len(args) {
		return o, errors.New("capture requires -- followed by a target command")
	}
	if o.CapturePlanCooperative && o.CapturePlanFile == "" {
		return o, errors.New("--capture-plan-cooperative requires --capture-plan")
	}
	if o.Iterations != nil {
		switch {
		case o.Iterations.marker == "":
			return o, errors.New("--skip-iterations and --expect-markers need --iteration-marker")
		case o.Output == "":
			return o, errors.New("--iteration-marker needs -o: the gate reads the written capture")
		}
	}
	o.command = append([]string(nil), args[i:]...)
	if o.ParityChecksums {
		o.GraphsOff = true
		o.GraphTrace = graphTraceNode
		if !o.Trace || o.NoInject {
			return o, errors.New("--parity-checksums requires injected activity capture")
		}
	}
	if o.GraphsOff && isSGLangTargetCommand(o.command) && !slices.Contains(o.command, "--disable-cuda-graph") {
		o.command = append(o.command, "--disable-cuda-graph")
	}

	if o.Output != "" {
		if _, err := os.Stat(o.Output); err == nil {
			records, holds := outputHoldsWork(o.Output)
			if holds {
				return o, fmt.Errorf("capture output already exists and holds %s: %s\n"+
					"\tOnly a capture that observed nothing is replaced automatically. Move this one aside or choose another -o path.", records, o.Output)
			}
			o.ReplaceEmptyOutput = true
		} else if !errors.Is(err, os.ErrNotExist) {
			return o, fmt.Errorf("check capture output: %w", err)
		}
	}
	if o.OutputDigestFile == "" {
		o.OutputDigestFile = os.Getenv("CUDAPROF_OUTPUT_DIGEST_FILE")
	}
	if o.ModuleCodeBudget == 0 {
		if raw := strings.TrimSpace(os.Getenv("CUDAPROF_MODULE_TOTAL_BYTES")); raw != "" {
			n, err := parseByteSize(raw)
			if err != nil {
				return o, fmt.Errorf("invalid CUDAPROF_MODULE_TOTAL_BYTES %q: %w", raw, err)
			}
			o.ModuleCodeBudget = n
		}
	}
	o.RunIdentity = resolveRunIdentity(o.RunIdentity, os.Getenv, deriveCaptureProfilerMode(o))
	if o.Inject == "" && !o.NoInject {
		if env := os.Getenv("CUDAPROF_INJECT"); env != "" {
			o.Inject = env
		} else if env := os.Getenv("CUDAPROF_AGENT"); env != "" {
			o.Inject = env
		} else {
			var dir string
			if exe, err := os.Executable(); err == nil {
				dir = filepath.Dir(exe)
			}
			if o.Inject = findAgent(dir, os.Getenv); o.Inject == "" {
				o.agentSearched = agentCandidates(dir, os.Getenv)
			}
		}
	}
	if o.Inject != "" {
		if fi, err := os.Stat(o.Inject); err != nil {
			return o, fmt.Errorf("check injection library: %w", err)
		} else if fi.IsDir() {
			return o, fmt.Errorf("injection library is a directory: %s", o.Inject)
		}
	}
	if o.WitnessCompletion && (!o.StampDevice || !o.ObserveIsolation || o.NoInject || !o.Trace || !o.APIActivity ||
		!o.FollowChildren || o.APIRecords != "all" || o.CaptureRange != "" && o.CaptureRange != captureRangeNone) {
		return o, errors.New("--witness-device-completion requires --stamp-device, --observe-isolation, --api-records=all and full injected activity capture")
	}
	if o.ObserveIsolation && o.IsolationReceipt != "" {
		return o, fmt.Errorf("--observe-isolation and --isolation-receipt select different observers; use one")
	}
	return o, nil
}

// captureRetired maps an option this command once accepted to what replaced
// it. Nothing here is parsed: an option is either implemented or unknown, and
// an accepted-then-refused flag is what this table exists to prevent a return
// to. It is a diagnosis, not a compatibility shim -- the replacement is not
// guessable from the name, and "unknown capture option" alone sends a caller
// hunting for a spelling when what they want is a different knob or a
// different tool.
var captureRetired = map[string]string{
	"--deep":       "runtime and driver API attribution is collected by default, so there is no deeper mode to ask for; --api-activity=false turns it off",
	"--exhaustive": "runtime and driver API attribution is collected by default, so there is no deeper mode to ask for; --api-activity=false turns it off",
	"--collect":    "use --metrics: capture samples hardware counters per kernel without replay (cudaprof icache reads them); counters for a whole workload under replay are what github.com/tmc/lib/nvidia/x/cuptirange does in-process for a Go program (Plan.Capture), and cuptimetrics lists the metrics a chip offers",
}

func unknownCaptureOption(name string) error {
	if note, ok := captureRetired[name]; ok {
		return fmt.Errorf("unknown capture option %q: %s", name, note)
	}
	return fmt.Errorf("unknown capture option %q", name)
}

const (
	capturePresetParity       = "parity"
	parityPresetHostSampleHz  = 20
)

func applyCapturePreset(o *captureOptions, name string) error {
	switch name {
	case capturePresetParity:
		o.Preset = capturePresetParity
		o.Trace = true
		o.APIActivity = true
		o.GEMMs = true
		o.Markers = "on"
		o.UnifiedMemory = true
		o.MemoryTimeline = true
		o.GraphLifecycle = true
		o.CaptureActiveModules = true
		o.StampDevice = true
		o.ObserveIsolation = true
		o.presetObserveIsolation = true
		o.HostSampleHz = parityPresetHostSampleHz
		o.hostSampleSet = true
		return nil
	default:
		return fmt.Errorf("unknown capture preset %q (supported: %s)", name, capturePresetParity)
	}
}

// captureBool parses a boolean option. Like the flag package, a boolean takes
// a value only in the -x=v form: a separated value cannot be told apart from
// the target command, and an option whose meaning depends on what follows it
// is worse than one spelling fewer.
func captureBool(name, value string, hasValue bool) (bool, error) {
	if !hasValue {
		return true, nil
	}
	v, err := strconv.ParseBool(value)
	if err != nil {
		return false, fmt.Errorf("invalid %s %q", name, value)
	}
	return v, nil
}

func captureValue(args []string, i int, value string, hasValue bool) (string, int, error) {
	if !hasValue {
		i++
		if i >= len(args) {
			return "", i, errors.New("capture option requires a value")
		}
		value = args[i]
	}
	if value == "" {
		return "", i, errors.New("capture option requires a non-empty value")
	}
	return value, i, nil
}

// captureScratchEnv names the directory session directories are created in.
const captureScratchEnv = "CUDAPROF_CAPTURE_SCRATCH"

// captureScratchRoot returns the directory session directories are created
// in: the one captureScratchEnv names, or tmp/cudaprof-capture under the home
// directory.
func captureScratchRoot() (string, error) {
	if root := os.Getenv(captureScratchEnv); root != "" {
		return root, nil
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return "", fmt.Errorf("find home directory: %w", err)
	}
	return filepath.Join(home, "tmp", "cudaprof-capture"), nil
}

// A captureScratch records the session directories one command created. A
// session directory holds what the target's processes wrote while they ran;
// once the command has written its output from them, or has none to write,
// nothing reads them again, and a directory left for every capture is tens
// of thousands of them within weeks. A capture plan runs one session per
// pass, so there can be several.
type captureScratch struct {
	dirs []string
}

func (s *captureScratch) add(dir string) {
	if s != nil {
		s.dirs = append(s.dirs, dir)
	}
}

// release removes the session directories. A non-empty keep is the reason
// they are wanted instead: they are left in place and named on w with it.
// It reports whether the directories were removed.
func (s *captureScratch) release(w io.Writer, keep string) bool {
	if s == nil {
		return false
	}
	dirs := s.dirs
	s.dirs = nil
	if keep != "" {
		for _, dir := range dirs {
			fmt.Fprintf(w, "cudaprof: kept capture scratch %s: %s\n", dir, keep)
		}
		return false
	}
	for _, dir := range dirs {
		if err := os.RemoveAll(dir); err != nil {
			fmt.Fprintf(w, "cudaprof: remove capture scratch: %v\n", err)
		}
	}
	return true
}

func newCaptureSession() (string, string, error) {
	root, err := captureScratchRoot()
	if err != nil {
		return "", "", err
	}
	if err := os.MkdirAll(root, 0700); err != nil {
		return "", "", fmt.Errorf("create capture scratch: %w", err)
	}
	dir, err := os.MkdirTemp(root, "session-")
	if err != nil {
		return "", "", fmt.Errorf("create capture session: %w", err)
	}
	var nonce [16]byte
	if _, err := rand.Read(nonce[:]); err != nil {
		os.RemoveAll(dir)
		return "", "", fmt.Errorf("create capture nonce: %w", err)
	}
	return hex.EncodeToString(nonce[:]), dir, nil
}

// targetEnvironment records what the target was run as.
//
// Two arms of the same program can differ only in an environment variable,
// produce different output, and pass every gate the capture applies -- and
// nothing in the capture said which arm it profiled. That cost a reader a day.
//
// Command and Dir are recorded in full: they are already visible to anyone who
// can read the capture's process list. The environment is not, so only its
// DIGEST is recorded by default. A digest answers the question that was
// actually being asked -- are these two captures the same arm -- without
// disclosing a single value, and it discriminates on variables nobody thought
// to name in advance, which is the case that bites. Values are recorded only
// for variables the operator named with --stamp-env.
type targetEnvironment struct {
	Command []string `json:"command,omitempty"`
	Dir     string   `json:"dir,omitempty"`
	// EnvDigest is over every NAME=VALUE the target received, sorted, so it is
	// stable across the map ordering the environment does not have.
	EnvDigest string `json:"env_digest,omitempty"`
	EnvCount  int    `json:"env_count,omitempty"`
	// Env holds the variables named by --stamp-env. A named variable that was
	// not set is recorded as absent rather than empty: "" is a value a program
	// can branch on differently than unset.
	Env        map[string]string `json:"env,omitempty"`
	EnvUnset   []string          `json:"env_unset,omitempty"`
	StampedFor []string          `json:"env_stamped_for,omitempty"`

	// Executable is the program the command ran, read through a leading
	// env(1), and Agent the injection library it was given. Both are
	// identified before the target starts.
	Executable *executableIdentity `json:"executable,omitempty"`
	Agent      *executableIdentity `json:"agent,omitempty"`
}

// stampTargetEnvironment records the environment the target actually received,
// which is the one captureEnvironment returned, not the parent's.
func stampTargetEnvironment(command []string, workDir string, env, stampFor []string) *targetEnvironment {
	t := &targetEnvironment{
		Command:  append([]string(nil), command...),
		Dir:      workDir,
		EnvCount: len(env),
	}
	sorted := slices.Sorted(slices.Values(env))
	h := sha256.New()
	for _, item := range sorted {
		h.Write([]byte(item))
		h.Write([]byte{0})
	}
	t.EnvDigest = hex.EncodeToString(h.Sum(nil))
	if len(stampFor) == 0 {
		return t
	}
	t.StampedFor = append([]string(nil), stampFor...)
	for _, want := range stampFor {
		prefix, isPrefix := strings.CutSuffix(want, "*")
		matched := false
		for _, item := range env {
			name, value, ok := strings.Cut(item, "=")
			if !ok {
				continue
			}
			if (isPrefix && strings.HasPrefix(name, prefix)) || (!isPrefix && name == want) {
				if t.Env == nil {
					t.Env = make(map[string]string)
				}
				t.Env[name] = value
				matched = true
			}
		}
		if !matched {
			t.EnvUnset = append(t.EnvUnset, want)
		}
	}
	return t
}

func captureEnvironment(o captureOptions, session, dir string) []string {
	env, _ := captureLaunchEnvironment(o, session, dir)
	return env
}

// captureLaunchEnvironment is the target's environment and, when an agent
// is injected, what was done to get the target's NVTX ranges to it.
func captureLaunchEnvironment(o captureOptions, session, dir string) ([]string, *nvtxInjection) {
	env := append([]string(nil), o.Env...)
	if env == nil {
		env = os.Environ()
	}
	env = setCaptureEnv(env, "CUDAPROF_PROTOCOL", strconv.Itoa(captureProtocolVersion))
	env = setCaptureEnv(env, "CUDAPROF_SESSION", session)
	env = setCaptureEnv(env, "CUDAPROF_TRANSPORT", dir)
	// A nested file capture owns a new transport, even when its caller streams.
	env = setCaptureEnv(env, "CUDAPROF_STREAM", "")
	if o.GraphsOff {
		env = setCaptureEnv(env, "CUDAPROF_GRAPHS", "off")
	}
	if o.ParityChecksums {
		env = setCaptureEnv(env, "CUDA_LAUNCH_BLOCKING", "1")
		env = setCaptureEnv(env, "CUDAPROF_PARITY_DIR", filepath.Join(dir, "parity"))
	}
	ag := resolveAnnotateGraphs(o)
	pythonPathAdded := false
	if o.Stacks {
		env = setCaptureEnv(env, "CUDAPROF_STACK_DIR", filepath.Join(dir, "stacks"))
		env = setCaptureEnv(env, "CUDAPROF_GO_STACKS", "1")
		env = setCaptureEnv(env, "CUDAPROF_PYTHON_STACKS", "1")
		pythonPath := filepath.Join(dir, "python")
		if inherited := lookupEnv(env, "PYTHONPATH"); inherited != "" {
			pythonPath += string(os.PathListSeparator) + inherited
		}
		env = setCaptureEnv(env, "PYTHONPATH", pythonPath)
		pythonPathAdded = true
	} else if o.stacksSet {
		env = setCaptureEnv(env, "CUDAPROF_GO_STACKS", "0")
		env = setCaptureEnv(env, "CUDAPROF_PYTHON_STACKS", "0")
	}
	if ag.Active {
		env = setCaptureEnv(env, "CUDAPROF_ANNOTATE_GRAPHS", "1")
		if !pythonPathAdded {
			pythonPath := filepath.Join(dir, "python")
			if inherited := lookupEnv(env, "PYTHONPATH"); inherited != "" {
				pythonPath += string(os.PathListSeparator) + inherited
			}
			env = setCaptureEnv(env, "PYTHONPATH", pythonPath)
		}
	} else {
		env = setCaptureEnv(env, "CUDAPROF_ANNOTATE_GRAPHS", "0")
	}
	env = setCaptureEnv(env, obs_cudaprof.ExternalStacksEnv, filepath.Join(dir, obs_cudaprof.ExternalStacksName))
	if !hasCaptureEnv(env, "CUDAPROF_CORRELATE") {
		env = setCaptureEnv(env, "CUDAPROF_CORRELATE", "1")
	}
	// The collection policy is exported only when the caller asked for it, so
	// an unset flag leaves whatever the caller's own environment said and the
	// agent keeps its own default. "none" is exported like any other value: it
	// is how a caller turns off gating that the surrounding environment
	// enabled, and silently dropping it would leave the run gated.
	if o.CaptureRange != "" {
		env = setCaptureEnv(env, "CUDAPROF_CAPTURE_RANGE", o.CaptureRange)
	}
	if o.Finalize != "" {
		env = setCaptureEnv(env, "CUDAPROF_FINALIZE", o.Finalize)
	}
	if o.GraphTrace != "" {
		env = setCaptureEnv(env, "CUDAPROF_GRAPH_TRACE", string(o.GraphTrace))
	}
	if o.GraphNodeSampleEvery != "" {
		env = setCaptureEnv(env, "CUDAPROF_GRAPH_NODE_SAMPLE_EVERY", o.GraphNodeSampleEvery)
	}
	if o.GraphNodeSampleWindow != "" {
		env = setCaptureEnv(env, "CUDAPROF_GRAPH_NODE_SAMPLE_WINDOW", o.GraphNodeSampleWindow)
	}
	if !ag.Active && isSGLangTargetCommand(o.command) && !hasCaptureEnv(env, "CUDAPROF_MARKERS") {
		env = setCaptureEnv(env, "CUDAPROF_MARKERS", "0")
	}
	for k, v := range map[string]string{"CUDAPROF_MARKERS": o.Markers, "CUDAPROF_DRIVER_ACTIVITY": o.DriverActivity} {
		if v != "" {
			env = setCaptureEnv(env, k, v)
		}
	}
	env = pinNativeSwitches(env, captureSwitchPins(o))
	// The agents watch a file in the transport directory, which every
	// process of the capture already shares, not the caller's path: the
	// controller relays the request there. Arm it whenever an agent is
	// injected (not only under --finalize-request/--finalize-after) so a
	// controller SIGTERM can always broadcast finalize to every live agent.
	if o.finalizeArmed() || o.Inject != "" {
		env = setCaptureEnv(env, "CUDAPROF_FINALIZE_REQUEST", finalizeRequestFile(dir))
	}
	env = pinNativeBudgets(env, captureBudgetFlags(o), captureBudgetDefaults(o))
	// PC sampling is exported only when asked for, and asking for it is what
	// makes the agent write the record kind this process has just learned to
	// decode. An agent that predates the kind ignores the variable.
	if o.PCSampling {
		env = setCaptureEnv(env, "CUDAPROF_PCSAMPLING", "1")
	}
	if o.PMSampling {
		env = setCaptureEnv(env, "CUDAPROF_PM_SAMPLING", "1")
		if o.PMMetrics != "" {
			env = setCaptureEnv(env, "CUDAPROF_PM_METRICS", o.PMMetrics)
		} else {
			env = setCaptureEnv(env, "CUDAPROF_PM_METRICS", strings.Join(timeline.DefaultPMMetrics, ","))
		}
	} else if o.pmSamplingSet {
		env = setCaptureEnv(env, "CUDAPROF_PM_SAMPLING", "0")
	}
	if o.hostSampleSet {
		env = setCaptureEnv(env, "CUDAPROF_HOST_SAMPLE", strconv.Itoa(o.HostSampleHz))
	}
	if o.CrashTrace > 0 {
		env = setCaptureEnv(env, "CUDAPROF_CRASH_TRACE", strconv.Itoa(o.CrashTrace))
	}
	// cuBLASLt calls, like PC samples, arrive under a kind only this process
	// knows, so they are asked for only when wanted.
	if o.GEMMs {
		env = setCaptureEnv(env, "CUDAPROF_GEMMS", "1")
	}
	if o.HWTrace {
		env = setCaptureEnv(env, "CUDAPROF_HW_TRACE", "1")
	} else if o.hwTraceSet {
		env = setCaptureEnv(env, "CUDAPROF_HW_TRACE", "0")
	}
	if o.Dependencies {
		env = setCaptureEnv(env, "CUDAPROF_DEPENDENCIES", "1")
	}
	if o.GraphLifecycle || ag.Active {
		env = setCaptureEnv(env, "CUDAPROF_GRAPH_LIFECYCLE", "1")
	}
	// The agent reads this variable as "off only when it is exactly 0", so an
	// explicit --api-activity exports 1 rather than relying on absence: the
	// caller's own environment may already hold a 0 that the flag is being
	// used to override.
	if o.apiActivitySet {
		value := "1"
		if !o.APIActivity {
			value = "0"
		}
		env = setCaptureEnv(env, "CUDAPROF_API_ACTIVITY", value)
	}
	if o.APIRecords != "" {
		env = setCaptureEnv(env, "CUDAPROF_API_RECORDS", o.APIRecords)
	}
	if o.Inject != "" && o.InjectMode == injectModeCUDA {
		// The driver dlopens this path from whatever directory the target
		// runs in, so a relative one would name a different file or none.
		path := o.Inject
		if abs, err := filepath.Abs(path); err == nil {
			path = abs
		}
		env = setCaptureEnv(env, "CUDA_INJECTION64_PATH", path)
	} else if o.Inject != "" {
		key := "LD_PRELOAD"
		if runtime.GOOS == "darwin" {
			key = "DYLD_INSERT_LIBRARIES"
		}
		old := lookupEnv(env, key)
		if old != "" {
			o.Inject += ":" + old
		}
		env = setCaptureEnv(env, key, o.Inject)
	}
	if o.Inject == "" {
		return env, nil
	}
	env, nvtx := armNVTXInjection(env, o.Inject)
	return env, &nvtx
}

// captureSwitchPins is the value capture exports for each pinned switch.
// Module images are requested by this process because this process is the
// one that can decode the record kind they arrive under; an agent old enough
// to ignore the variable simply writes no modules. Arguments, memsets,
// unified memory and memory policy are opt-in and exported either way, so a
// value the caller's environment carries cannot turn them on.
// dormantActive reports whether dormant mode should be armed for o.
// When capture-range gating is active and the caller did not explicitly pass
// --dormant=false, dormant mode defaults ON to avoid paying hot launch
// callback overhead while the capture range is closed.
func (o captureOptions) dormantActive() bool {
	if o.dormantSet {
		return o.Dormant
	}
	if o.Dormant {
		return true
	}
	return o.CaptureRange == captureRangeProfilerAPI || o.CaptureRange == captureRangeProfilerAPIGlobal
}

func captureSwitchPins(o captureOptions) map[string]string {
	return map[string]string{
		"CUDAPROF_ANNOTATE_GRAPHS":   onOff(resolveAnnotateGraphs(o).Active),
		"CUDAPROF_MODULES":           "1",
		"CUDAPROF_SIGTERM_RECHAIN":   "1",
		"CUDAPROF_ARGS":              onOff(o.Args),
		"CUDAPROF_DIAG_TIMING":       onOff(o.DiagTiming),
		"CUDAPROF_OVERHEAD_COUNTERS": onOff(o.OverheadCounters),
		"CUDAPROF_DORMANT":           onOff(o.dormantActive()),
		"CUDAPROF_API_CALLBACKS":     apiCallbacksMode(o.APICallbacks),
		"CUDAPROF_MEMSETS":           onOff(o.Memsets),
		"CUDAPROF_UNIFIED_MEMORY":    onOff(o.UnifiedMemory),
		"CUDAPROF_MEMORY_POLICY":     onOff(o.MemoryPolicy),
		"CUDAPROF_MEMORY_TIMELINE":   onOff(o.MemoryTimeline),
		"CUDAPROF_METRICS":           metricsSwitch(o.metricsDir),
	}
}

// metricsSwitch is the value exported for CUDAPROF_METRICS: the request
// directory, or 0 when there is no request to hand the agent.
func metricsSwitch(dir string) string {
	if dir == "" {
		return "0"
	}
	return dir
}

// captureKnobSources says where each knob a capture flag set came from:
// the budgets the flags gave and the switches a flag exported.
func captureKnobSources(o captureOptions) map[string]string {
	s := flagSources(captureBudgetFlags(o))
	set := map[string]bool{
		"CUDAPROF_CAPTURE_RANGE":            o.CaptureRange != "",
		"CUDAPROF_DORMANT":                  o.dormantSet || o.Dormant,
		"CUDAPROF_MARKERS":                  o.Markers != "",
		"CUDAPROF_DRIVER_ACTIVITY":          o.DriverActivity != "",
		"CUDAPROF_OVERHEAD_COUNTERS":        o.OverheadCounters,
		"CUDAPROF_FINALIZE":                 o.Finalize != "",
		"CUDAPROF_FINALIZE_REQUEST":         o.finalizeArmed(),
		"CUDAPROF_GRAPH_TRACE":              o.GraphTrace != "",
		"CUDAPROF_GRAPH_NODE_SAMPLE_EVERY":  o.GraphNodeSampleEvery != "",
		"CUDAPROF_GRAPH_NODE_SAMPLE_WINDOW": o.GraphNodeSampleWindow != "",
		"CUDAPROF_PCSAMPLING":               o.PCSampling,
		"CUDAPROF_PM_SAMPLING":              o.pmSamplingSet,
		"CUDAPROF_PM_METRICS":               o.PMSampling,
		"CUDAPROF_HOST_SAMPLE":              o.hostSampleSet,
		"CUDAPROF_CRASH_TRACE":              o.CrashTrace > 0,
		"CUDAPROF_GEMMS":                    o.GEMMs,
		"CUDAPROF_HW_TRACE":                 o.hwTraceSet,
		"CUDAPROF_DEPENDENCIES":             o.Dependencies,
		"CUDAPROF_GRAPH_LIFECYCLE":          o.GraphLifecycle || resolveAnnotateGraphs(o).Active,
		"CUDAPROF_API_ACTIVITY":             o.apiActivitySet,
		"CUDAPROF_API_RECORDS":              o.APIRecords != "",
	}
	for k, ok := range set {
		if ok {
			s[k] = "flag"
		}
	}
	return s
}

// captureBudgetFlags is every budget a capture flag set: the budget flags,
// --flush-interval and --pcsampling-period.
func captureBudgetFlags(o captureOptions) map[string]string {
	flags := map[string]string{}
	for k, v := range o.Budgets {
		flags[k] = v
	}
	if o.FlushInterval > 0 {
		flags["CUDAPROF_FLUSH_INTERVAL_MS"] = strconv.FormatInt(o.FlushInterval.Milliseconds(), 10)
	}
	if o.PCSampling && o.PCSamplingPeriod > 0 {
		flags["CUDAPROF_PCSAMPLING_PERIOD"] = strconv.Itoa(o.PCSamplingPeriod)
	}
	if o.PMSampling && o.PMSamplingIntervalUS > 0 {
		flags["CUDAPROF_PM_SAMPLING_INTERVAL_US"] = strconv.FormatUint(o.PMSamplingIntervalUS, 10)
	}
	if o.ModuleCodeMaxEntry > 0 {
		flags["CUDAPROF_MODULE_FILE_BYTES"] = strconv.FormatInt(o.ModuleCodeMaxEntry, 10)
	}
	if o.CaptureActiveModules || o.ModuleFilter != "" {
		// Stage modules in temporary scratch above the default 128 MiB cap so
		// cold startup modules do not evict hot/matching modules before
		// finalization filters and enforces ModuleCodeBudget.
		stage := max(int64(defaultModuleStageBytes), o.ModuleCodeBudget, o.CaptureTotalBytes)
		flags["CUDAPROF_MODULE_TOTAL_BYTES"] = strconv.FormatInt(stage, 10)
	} else if o.ModuleCodeBudget > 0 {
		flags["CUDAPROF_MODULE_TOTAL_BYTES"] = strconv.FormatInt(o.ModuleCodeBudget, 10)
	}
	return flags
}

// captureBudgetDefaults is where capture's defaults differ from the
// agent's. The agent keeps a module image only up to its own per-module
// limit, 16 MB by default, well under the file budget this process then
// applies to it: sys1's 40.8 MB and 34.9 MB modules were dropped although
// they fit. Capture's limit is the file budget.
func captureBudgetDefaults(o captureOptions) map[string]string {
	b := captureArtifactBudget{FileBytes: o.CaptureFileBytes}.effective()
	return map[string]string{"CUDAPROF_MODULE_FILE_BYTES": strconv.FormatInt(b.FileBytes, 10)}
}

func hasCaptureEnv(env []string, name string) bool {
	for _, item := range env {
		if key, _, ok := strings.Cut(item, "="); ok && key == name {
			return true
		}
	}
	return false
}

// apiCallbacksMode is CUDAPROF_API_CALLBACKS for a flag's value: all, or
// off when the flag was not given.
func apiCallbacksMode(v string) string {
	if v == "all" {
		return v
	}
	return "off"
}

// onOff is a boolean knob's value in the agent's environment.
func onOff(on bool) string {
	if on {
		return "1"
	}
	return "0"
}

func setCaptureEnv(env []string, key, value string) []string {
	prefix := key + "="
	out := env[:0]
	for _, item := range env {
		if !strings.HasPrefix(item, prefix) {
			out = append(out, item)
		}
	}
	return append(out, prefix+value)
}

func lookupEnv(env []string, key string) string {
	prefix := key + "="
	for _, item := range env {
		if strings.HasPrefix(item, prefix) {
			return strings.TrimPrefix(item, prefix)
		}
	}
	return ""
}

// runCapture launches exactly one owned target. It reports target failures in
// captureResult; errors are reserved for launcher/preflight failures.
func runCapture(ctx context.Context, o captureOptions) (captureResult, error) {
	if o.ProcessGroup == "" {
		o.ProcessGroup = "new"
	}
	if o.ProcessGroup != "new" && o.ProcessGroup != "inherited" {
		return captureResult{}, fmt.Errorf("invalid process group policy %q", o.ProcessGroup)
	}
	if err := ctx.Err(); err != nil {
		return captureResult{}, err
	}
	if len(o.command) == 0 {
		return captureResult{}, errors.New("capture target is empty")
	}
	if o.Replay != "" && o.Replay != "off" {
		return captureResult{}, fmt.Errorf("replay mode %q is not implemented", o.Replay)
	}
	if o.Replay == "" {
		o.Replay = "off"
	}
	if o.DrainTimeout <= 0 {
		o.DrainTimeout = 2 * time.Second
	}
	selection, err := parseProcessSelection(o.Processes)
	if err != nil {
		return captureResult{}, err
	}
	if err := prepareFinalizeRequest(o.FinalizeRequest); err != nil {
		return captureResult{}, err
	}
	session, dir, err := newCaptureSession()
	if err != nil {
		return captureResult{}, err
	}
	o.scratch.add(dir)
	outcome := captureOutcomeNoCUDA
	if o.Inject != "" {
		outcome = captureOutcomeInjection
	}
	ag := resolveAnnotateGraphs(o)
	getenv := os.Getenv
	if o.Env != nil {
		getenv = func(k string) string { return lookupEnv(o.Env, k) }
	}
	runID := resolveRunIdentity(o.RunIdentity, getenv, deriveCaptureProfilerMode(o))
	initialGraphTraceMode := string(graphTraceGraph)
	if o.NoInject {
		initialGraphTraceMode = "off"
	} else if o.GraphTrace != "" {
		initialGraphTraceMode = string(o.GraphTrace)
	}
	result := captureResult{SystemInfo: o.deviceStamp, ParityChecksums: o.ParityChecksums, Protocol: captureProtocolVersion, Session: session, State: captureStatePlanned, Outcome: outcome, ChildrenFollowed: o.FollowChildren, ScratchDir: dir, StacksRequested: o.Stacks, AnnotateGraphs: &ag, RunIdentity: runID.orNil(), GraphTraceMode: initialGraphTraceMode}
	result.ProcessGroup = o.ProcessGroup
	result.ProcessCleanupScope = "owned_process_group"
	if o.ProcessGroup == "inherited" {
		result.ProcessCleanupScope = "target_only_group_cleanup_delegated"
	}
	if o.Stacks || ag.Active {
		if err := prepareStackTransport(dir); err != nil {
			return result, err
		}
	}
	if o.Inject == "" && !o.NoInject {
		result.CaptureError = missingAgent(o.agentSearched)
		result.RunCompleteness = runUnknown
		return result, nil
	}
	if o.Inject != "" {
		if o.InjectMode == "" {
			o.InjectMode = injectModePreload
		}
		result.InjectMode = o.InjectMode
	}
	// The driver loads one injection library. Replacing one the caller's
	// environment already names would silently unload another tool.
	if o.Inject != "" && o.InjectMode == injectModeCUDA {
		base := o.Env
		if base == nil {
			base = os.Environ()
		}
		if v := lookupEnv(base, "CUDA_INJECTION64_PATH"); v != "" {
			return result, fmt.Errorf("--inject-mode=%s: CUDA_INJECTION64_PATH is already set to %q", injectModeCUDA, v)
		}
	}
	// Counters are asked for only of an injected agent; a backend a test
	// supplies stands for a target that carries the agent itself. The
	// request is resolved here, before the target starts, and a request
	// that cannot be met is recorded with its reason and costs the capture
	// nothing.
	if o.Inject != "" || o.metricsBackend != nil {
		backend := o.metricsBackend
		if backend == nil && o.Metrics != "" && o.Metrics != metricsOff {
			backend = cuptiMetrics{}
		}
		begin := time.Now()
		result.Metrics, o.metricsDir = prepareMetrics(backend, dir, o.Metrics, o.MetricsExclude)
		if backend != nil && result.Metrics.Reason != "off" {
			result.Metrics.PrepareNanos = uint64(time.Since(begin))
		}
		defer result.Metrics.abandon("the capture ended before the agent's counter report was read")
	}
	cmd := exec.Command(o.command[0], o.command[1:]...)
	cmd.Dir = o.Dir
	cmd.Env, result.NVTX = captureLaunchEnvironment(o, session, dir)
	base := o.Env
	if base == nil {
		base = os.Environ()
	}
	result.NativeKnobs = nativeKnobReceipt(base, cmd.Env, captureKnobSources(o))
	if err := refuseInheritedSwitches(result.NativeKnobs); err != nil {
		return result, err
	}
	result.Target = stampTargetEnvironment(o.command, o.Dir, cmd.Env, o.StampEnv)
	if cmd.Err != nil {
		result.Target.Executable = &executableIdentity{Path: o.command[0], Error: cmd.Err.Error()}
	} else {
		result.Target.Executable = identifyTarget(cmd.Path, o.command, cmd.Env, o.Dir)
	}
	if o.WitnessCompletion {
		name := completionMarker(session, result.Target.Executable.SHA256)
		if name == "" {
			return result, errors.New("completion witness requires a stamped target executable")
		}
		cmd.Env = setCaptureEnv(cmd.Env, captureCompletionEnv, name)
		target := stampTargetEnvironment(o.command, o.Dir, cmd.Env, o.StampEnv)
		target.Executable = result.Target.Executable
		result.Target = target
	}
	if o.Inject != "" {
		result.Target.Agent = identifyExecutable(o.Inject)
		if err := checkAgentPair(o.producerIdentity(), result.Target.Agent, ""); err != nil {
			result.Outcome = captureOutcomeInjection
			result.CaptureError = err.Error()
			result.RunCompleteness = runUnknown
			return result, nil
		}
	}
	log := o.Log
	if log == nil {
		log = os.Stderr
	}
	goExit := o.Inject != "" && goExitRisk(result.Target.Executable, lookupEnv(cmd.Env, "CUDAPROF_FINALIZE"))
	if goExit {
		fmt.Fprintf(log, "cudaprof: warning: %s\n", goExitWarning(result.Target.Executable))
	}
	if o.Inject != "" && o.Memsets {
		fmt.Fprintf(log, "cudaprof: warning: %s\n", memsetsWarning)
	}
	if result.NVTX != nil && result.NVTX.State != nvtxArmed {
		fmt.Fprintf(log, "cudaprof: warning: %s; the target's NVTX ranges are not collected\n", result.NVTX)
	}
	cmd.Stdin, cmd.Stdout, cmd.Stderr = o.Stdin, o.Stdout, o.Stderr
	if cmd.Stdin == nil {
		cmd.Stdin = os.Stdin
	}
	if cmd.Stdout == nil {
		cmd.Stdout = os.Stdout
	}
	if cmd.Stderr == nil {
		cmd.Stderr = os.Stderr
	}
	if err := configureCaptureProcess(cmd, o.ProcessGroup); err != nil {
		return result, err
	}
	// Open NVML before the target starts so initialization cost is not paid
	// while the target runs. Gated captures follow the journal for capture-range
	// edges and also collect periodic telemetry; ungated captures collect start,
	// periodic, and end NVML telemetry (gracefully omitted when NVML is absent).
	captureRangeEnv := lookupEnv(cmd.Env, "CUDAPROF_CAPTURE_RANGE")
	globalRangeMode := captureRangeEnv == captureRangeProfilerAPIGlobal
	gatedRangeMode := captureRangeEnv == captureRangeProfilerAPI || globalRangeMode
	clocks := openEdgeClocks(o.openGPU)
	var globalRange *globalRangeWatch
	if globalRangeMode {
		globalRange = startGlobalRangeWatch(dir, selection, log)
	}
	var isolationObserver *isolationWatch
	if o.ObserveIsolation {
		isolationObserver = startIsolationWatch()
	}
	result.WallClock = readWallClock()
	captureAdmission, captureClockKnown := monotonicNanos()
	if err := ctx.Err(); err != nil {
		if globalRange != nil {
			globalRange.stop()
		}
		if clocks != nil {
			clocks.finish()
		}
		if isolationObserver != nil {
			isolationObserver.finish(&result)
		}
		return result, err
	}
	// Bound ordinary pipe draining after the target is reaped. Caller-supplied
	// stdin readers and output writers must return: WaitDelay cannot interrupt
	// an arbitrary blocked Read or Write.
	cmd.WaitDelay = o.DrainTimeout
	// The watch is running before the target exists: SIGUSR1 is the finalize
	// request, and one sent before the handler is installed would end the
	// controller instead.
	watch := startSessionWatch(dir, o, selection, log)
	if err := cmd.Start(); err != nil {
		watch.stop()
		if globalRange != nil {
			globalRange.stop()
		}
		if clocks != nil {
			clocks.finish()
		}
		if isolationObserver != nil {
			isolationObserver.finish(&result)
		}
		return result, fmt.Errorf("start capture target: %w", err)
	}
	result.State, result.TargetPID = captureStateSpawned, cmd.Process.Pid
	var memSampler hostMemSampler
	if o.Preset == capturePresetParity {
		interval := 50 * time.Millisecond
		if o.HostSampleHz > 0 {
			interval = time.Second / time.Duration(o.HostSampleHz)
		}
		if o.newMemSampler != nil {
			memSampler = o.newMemSampler(cmd.Process.Pid, interval)
		} else {
			memSampler = parity.NewMemSampler(cmd.Process.Pid, interval)
		}
		if memSampler != nil {
			memSampler.Start()
		}
	}
	stopMemSampler := func() {
		if memSampler == nil {
			return
		}
		mem := memSampler.Stop()
		memSampler = nil
		descs, obs := parity.MemoryObservations(mem)
		result.descriptors = append(result.descriptors, descs...)
		result.observations = append(result.observations, obs...)
	}
	if globalRange != nil {
		globalRange.setTargetPID(cmd.Process.Pid)
	}
	result.IsolationBinding = obs_cudaprof.Binding{Session: session, Process: captureProcessIdentity(cmd.Process.Pid), Scope: "capture_process_lifetime"}
	if captureClockKnown {
		result.IsolationBinding.Window = obs_cudaprof.IsolationWindow{Domain: "CLOCK_MONOTONIC", Start: int64(captureAdmission)}
	}
	if clocks != nil {
		if gatedRangeMode {
			clocks.watch(dir, cmd.Process.Pid)
		} else {
			clocks.watchPeriodic()
		}
	}
	runctx := ctx
	cancel := func() {}
	if o.Timeout > 0 {
		runctx, cancel = context.WithTimeout(ctx, o.Timeout)
	}
	defer cancel()
	targetCtx, stopTarget := context.WithCancel(runctx)
	defer stopTarget()
	targetDone := make(chan struct{})
	var termTriggered bool
	var termDone chan struct{}
	if o.termCh != nil {
		termDone = make(chan struct{})
		go func() {
			defer close(termDone)
			select {
			case <-o.termCh:
				termTriggered = true
				fmt.Fprintf(log, "cudaprof: received SIGTERM; finalizing live agents before stopping target\n")
				if watch != nil {
					watch.triggerAndWait("sigterm")
				} else {
					_ = os.WriteFile(finalizeRequestFile(dir), nil, 0600)
				}
				stopTarget()
			case <-targetDone:
			}
		}()
	}
	cancelled, waitErr, ownershipErr := waitCaptureCommand(targetCtx, cmd, o.DrainTimeout)
	close(targetDone)
	if termDone != nil {
		<-termDone
	}
	if termTriggered {
		result.ControllerSIGTERM = true
		cancelled = false
	}
	result.Cancelled = cancelled
	if end, ok := monotonicNanos(); ok {
		result.TargetEndNanos = end
	}
	if ownershipErr != nil {
		result.CaptureError = ownershipErr.Error()
		if cmd.ProcessState != nil {
			result.TargetExitCode = cmd.ProcessState.ExitCode()
			if status, ok := cmd.ProcessState.Sys().(syscall.WaitStatus); ok && status.Signaled() {
				result.TargetSignal = status.Signal().String()
			}
		}
		if globalRange != nil {
			globalRange.stop()
		}
		if clocks != nil {
			clocks.finish()
		}
		if isolationObserver != nil {
			isolationObserver.finish(&result)
		}
		stopMemSampler()
		watch.stop()
		return result, errors.Join(context.Cause(runctx), ownershipErr)
	}
	if end, ok := monotonicNanos(); ok && captureClockKnown {
		result.IsolationBinding.Window.End = int64(end)
	}
	result.State = captureStateFinalized
	stopMemSampler()
	var edgeSamples map[edgeKey]*gpuEdgeSample
	if clocks != nil {
		edgeSamples = clocks.finish()
		result.GPUTelemetry = clocks.summary()
	}
	var targetTermBySIGTERM bool
	if waitErr != nil {
		var ee *exec.ExitError
		if errors.As(waitErr, &ee) {
			if status, ok := ee.Sys().(syscall.WaitStatus); ok {
				if status.Signaled() && status.Signal() == syscall.SIGTERM {
					targetTermBySIGTERM = true
				} else if !status.Signaled() && status.ExitStatus() == 128+int(syscall.SIGTERM) {
					targetTermBySIGTERM = true
				}
			}
		}
	}
	hb := startFinalizeHeartbeat(log, "draining child workers")
	defer hb.stop()
	waitForChildWorkers(dir, session, cmd.Process.Pid, targetTermBySIGTERM, o.DrainTimeout)
	selection.commands, selection.first, result.FinalizeRequest = watch.stop()
	selection.schedstats = watch.schedstats()
	var globalPhases []globalRangeControllerPhase
	if globalRange != nil {
		globalPhases = globalRange.stop()
	}
	hb.setStage("reading journals")
	observe := observeOptions{agentSearched: o.agentSearched, injectionRequested: o.Inject != "", cudaInjection: o.Inject != "" && o.InjectMode == injectModeCUDA, noInject: o.NoInject, targetOnly: !o.FollowChildren, recoverUnfinalized: o.RecoverUnfinalized, maxJournalRecords: o.MaxJournalRecords, producer: o.producer, selection: selection, globalRange: globalRangeMode, globalPhases: globalPhases}
	if goExit {
		observe.goTarget = result.Target.Executable
	}
	result = observeCaptureSession(result, dir, session, observe)
	hb.stop()
	if o.WitnessCompletion && waitErr == nil {
		witness, err := captureCompletionWitness(&result)
		if err != nil {
			result.CompletionError = err.Error()
		} else {
			result.CompletionWitness = witness
		}
	}
	result.Activities = result.Metrics.collect(result.Activities)
	if isolationObserver != nil {
		isolationObserver.finish(&result)
	}
	if clocks != nil {
		if gatedRangeMode {
			attachEdgeClocks(result.PhaseReceipt, edgeSamples)
		}
		attachPhaseGPUTelemetry(result.PhaseReceipt, clocks)
	}
	result = excludeKernels(result, o.Exclude)
	if o.APIFirewall != nil {
		filtered, fwErr := filterCaptureDriverAPIs(result, o.APIFirewall, nil)
		result = filtered
		if fwErr != nil {
			result.CaptureSuccess = false
			if result.CaptureError == "" {
				result.CaptureError = fwErr.Error()
			}
		}
	}
	if o.RequireComplete && result.RunCompleteness != runComplete {
		result.CaptureSuccess = false
		if result.CaptureError == "" {
			if result.DroppedRecords > 0 {
				result.CaptureError = fmt.Sprintf("dropped %d records", result.DroppedRecords)
			} else if result.UnqualifiedGenerations > 0 {
				result.CaptureError = fmt.Sprintf("%d unqualified worker generation(s): processes the target spawned, such as a JIT compiler, loaded the agent and did not publish a finalized journal; see worker_generations", result.UnqualifiedGenerations)
			} else {
				result.CaptureError = fmt.Sprintf("run completeness is %s", result.RunCompleteness)
			}
		}
	}
	if waitErr == nil {
		result.TargetExitCode = 0
		result = stampTargetEnd(result, log)
		if result.Cancelled {
			return result, context.Cause(runctx)
		}
		return result, nil
	}
	var ee *exec.ExitError
	if errors.As(waitErr, &ee) {
		result.TargetExitCode = -1
		if status, ok := ee.Sys().(syscall.WaitStatus); ok {
			if status.Signaled() {
				result.TargetSignal = status.Signal().String()
			} else {
				result.TargetExitCode = status.ExitStatus()
			}
		}
		result = stampTargetEnd(markTargetFailed(result), log)
		if result.Cancelled {
			return result, context.Cause(runctx)
		}
		return result, nil
	}
	return result, fmt.Errorf("wait for capture target: %w", waitErr)
}

func waitForChildWorkers(dir, session string, targetPID int, targetTermBySIGTERM bool, timeout time.Duration) {
	if timeout <= 0 {
		timeout = 2 * time.Second
	}
	deadline := time.Now().Add(timeout)
	signaled := make(map[uint64]bool)
	for time.Now().Before(deadline) {
		matches, err := filepath.Glob(filepath.Join(dir, "process-*", "handshake.json"))
		if err != nil || len(matches) == 0 {
			return
		}
		if !targetTermBySIGTERM {
			for _, p := range matches {
				data, err := os.ReadFile(p)
				if err != nil {
					continue
				}
				var h captureHandshake
				if json.Unmarshal(data, &h) != nil || h.Process != uint64(targetPID) {
					continue
				}
				_, st, _, _, _, _, jerr := observeJournal(filepath.Join(filepath.Dir(p), "capture.journal"), session, targetPID, 0)
				if jerr == nil && st.finalizeTrigger == "signal" {
					targetTermBySIGTERM = true
				}
			}
		}
		pending := false
		for _, p := range matches {
			data, err := os.ReadFile(p)
			if err != nil {
				continue
			}
			var h captureHandshake
			if json.Unmarshal(data, &h) != nil || h.Process == 0 || h.Process == uint64(targetPID) {
				continue
			}
			jpath := filepath.Join(filepath.Dir(p), "capture.journal")
			_, st, _, _, _, _, jerr := observeJournal(jpath, session, int(h.Process), 0)
			if jerr == nil && st.finalized {
				continue
			}
			if !childProcessAlive(int(h.Process)) {
				continue
			}
			pending = true
			if targetTermBySIGTERM && !signaled[h.Process] {
				signaled[h.Process] = true
				_ = syscall.Kill(int(h.Process), syscall.SIGTERM)
			}
		}
		if !pending {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
}

func childProcessAlive(pid int) bool {
	if pid <= 0 {
		return false
	}
	if err := syscall.Kill(pid, 0); err != nil {
		return false
	}
	if runtime.GOOS == "linux" {
		if data, err := os.ReadFile(fmt.Sprintf("/proc/%d/stat", pid)); err == nil {
			s := string(data)
			if idx := strings.LastIndexByte(s, ')'); idx >= 0 && idx+2 < len(s) {
				state := s[idx+2]
				if state == 'Z' || state == 'X' {
					return false
				}
			}
		}
	}
	return true
}

// finalizeHeartbeatInterval controls how often finalize progress heartbeats
// are written to stderr during long journal-read and pprof-write stages.
var finalizeHeartbeatInterval = 5 * time.Second

// finalizeHeartbeat periodically logs capture finalization progress to stderr
// so long journal reads or multi-hundred-MB pprof writes do not look hung to
// supervisors. Fast captures that finish before the first tick emit nothing.
type finalizeHeartbeat struct {
	w       io.Writer
	started time.Time
	stopCh  chan struct{}
	doneCh  chan struct{}

	mu      sync.Mutex
	stage   string
	emitted bool
	stopped bool
}

func startFinalizeHeartbeat(w io.Writer, initialStage string) *finalizeHeartbeat {
	interval := finalizeHeartbeatInterval
	if w == nil || interval <= 0 {
		return nil
	}
	h := &finalizeHeartbeat{
		w:       w,
		started: time.Now(),
		stopCh:  make(chan struct{}),
		doneCh:  make(chan struct{}),
		stage:   initialStage,
	}
	go h.run(interval)
	return h
}

func (h *finalizeHeartbeat) run(interval time.Duration) {
	defer close(h.doneCh)
	tick := time.NewTicker(interval)
	defer tick.Stop()
	for {
		select {
		case <-h.stopCh:
			return
		case <-tick.C:
			h.mu.Lock()
			if !h.stopped {
				h.emitLocked()
			}
			h.mu.Unlock()
		}
	}
}

func (h *finalizeHeartbeat) setStage(stage string) {
	if h == nil {
		return
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.stopped || stage == h.stage {
		return
	}
	h.stage = stage
	if h.emitted {
		h.emitLocked()
	}
}

func (h *finalizeHeartbeat) emitLocked() {
	elapsed := time.Since(h.started)
	var dur string
	if elapsed >= time.Second {
		dur = fmt.Sprintf("%.0fs", elapsed.Seconds())
	} else {
		dur = fmt.Sprintf("%dms", elapsed.Milliseconds())
	}
	fmt.Fprintf(h.w, "cudaprof: finalize: %s (%s)\n", h.stage, dur)
	h.emitted = true
}

func (h *finalizeHeartbeat) stop() {
	if h == nil {
		return
	}
	h.mu.Lock()
	if h.stopped {
		h.mu.Unlock()
		return
	}
	h.stopped = true
	close(h.stopCh)
	h.mu.Unlock()
	<-h.doneCh
}

// excludeKernels drops the kernels named by --exclude from this capture's
// projection: the pprof, the activity samples and the aggregates computed from
// them.
//
// It is a projection filter and not a collection one, because by the time this
// runs the target has exited and the agent has written everything it saw.
// Nothing here can keep a kernel out of the capture: the raw journals stay
// attached, and journal-based analysis (cudaprof gaps) still sees every
// excluded kernel, which is right -- a timeline with a kernel cut out of it
// would report idle gaps that never happened.
//
// So the totals stay journal totals. ActivityRecords, ActivityNanos, CopyBytes
// and the loss breakdown keep describing what the producer wrote, and what the
// exclusion removed is reported beside them as ExcludedRecords and
// ExcludedNanos. The identity a reader can check is
// activity_samples == activity_records - excluded_records. Subtracting from
// the totals instead would publish numbers that disagree with the journal in
// the same file, and with the producer's own retained count, with nothing in
// the capture to say which convention produced them.
//
// A pattern matches when it appears anywhere in the kernel name. Mangled names
// are long and an exact match is unusable by hand. Only kernels are matched: a
// memcpy has no kernel name, so no --exclude can remove one.
func excludeKernels(result captureResult, patterns []string) captureResult {
	if len(patterns) == 0 {
		return result
	}
	result.ExcludedPatterns = append([]string(nil), patterns...)
	// A fresh slice rather than a filter in place: captureResult is passed by
	// value, so reusing the storage would rewrite the activities of the result
	// the caller still holds.
	kept := make([]captureActivity, 0, len(result.Activities))
	for _, a := range result.Activities {
		if a.Subtype == "kernel" && matchesAnyPattern(a.Name, patterns) {
			result.ExcludedRecords++
			if a.Valid && a.End >= a.Start {
				result.ExcludedNanos += a.End - a.Start
			}
			continue
		}
		kept = append(kept, a)
	}
	result.Activities = kept
	return result
}

func matchesAnyPattern(name string, patterns []string) bool {
	for _, p := range patterns {
		if strings.Contains(name, p) {
			return true
		}
	}
	return false
}

// outputHoldsWork reports whether the capture already at path holds a
// measurement, and describes what it holds. The description is returned even
// when it holds nothing so the caller never has to re-derive it.
//
// Refusing to overwrite exists to protect a capture someone paid a run under
// GPU lock for. A capture that observed nothing cost that run too, but there
// is no measurement in it to lose, and it is precisely the artifact a failed
// run leaves behind -- so the refusal lands on the retry, under the name the
// retry wants. The operator then renames the output, and two captures of one
// workload that differ by name stop being comparable by the tooling that pairs
// them, or deletes the file by hand, which is the operation the refusal was
// trying to make deliberate.
//
// The predicate is the file's own record count and nothing else: not a --force
// flag, not the name, not whether the previous run reported failure. A retry
// path keyed on the request rather than on the file can take a good capture
// whose run merely looks similar, and an outcome token can say "failed" about
// a run that still retained records. A file whose count cannot be read holds
// work by default -- an artifact cudaprof cannot parse is not one it may
// delete.
func outputHoldsWork(path string) (string, bool) {
	cap, err := readCapturePathLimits(path, obs_cudaprof.Limits{})
	if err != nil || cap == nil {
		return "a capture cudaprof cannot read, so its record count is unknown", true
	}
	status := capturefiles.Status(cap)
	if status == nil {
		return "no capture status, so its record count is unknown", true
	}
	records, ok := status["activity_records"].(float64)
	if !ok {
		return "a capture status with no activity_records field, so its record count is unknown", true
	}
	if records == 0 {
		return "no activity records", false
	}
	return fmt.Sprintf("%.0f activity records", records), true
}

// captureGlobalRange records cross-process capture-range coordination for
// --capture-range=cudaProfilerApi:global.
type captureGlobalRange struct {
	Mode         string               `json:"mode"`
	ClockAligned bool                 `json:"clock_aligned"`
	Reason       string               `json:"reason,omitempty"`
	Phases       []captureGlobalPhase `json:"phases,omitempty"`
}

// captureGlobalPhase records one globally broadcast capture-range phase.
type captureGlobalPhase struct {
	Index             uint32                          `json:"index"`
	OpenerPID         uint64                          `json:"opener_pid"`
	CloserPID         uint64                          `json:"closer_pid,omitempty"`
	OpenAPI           string                          `json:"open_api,omitempty"`
	CloseAPI          string                          `json:"close_api,omitempty"`
	OpenTimestamp     uint64                          `json:"open_timestamp,omitempty"`
	CloseTimestamp    uint64                          `json:"close_timestamp,omitempty"`
	DurationNanos     uint64                          `json:"duration_nanos,omitempty"`
	ClockAligned      bool                            `json:"clock_aligned"`
	ClockAlignReason  string                          `json:"clock_align_reason,omitempty"`
	MaxOpenSkewNanos  uint64                          `json:"max_open_skew_nanos,omitempty"`
	MaxCloseSkewNanos uint64                          `json:"max_close_skew_nanos,omitempty"`
	Participants      []captureGlobalPhaseParticipant `json:"participants,omitempty"`
}

// captureGlobalPhaseParticipant records one process's observed boundaries for a
// global capture-range phase.
type captureGlobalPhaseParticipant struct {
	Process        uint64 `json:"process"`
	OpenTimestamp  uint64 `json:"open_timestamp,omitempty"`
	CloseTimestamp uint64 `json:"close_timestamp,omitempty"`
	ClocksUnified  bool   `json:"clocks_unified"`
	ToggleFailures uint32 `json:"toggle_failures,omitempty"`
}

type globalRangeControllerPhase struct {
	Index          uint32
	OpenerPID      uint64
	CloserPID      uint64
	OpenAPI        string
	CloseAPI       string
	OpenTimestamp  uint64
	CloseTimestamp uint64
}

type rangeTriggerEvent struct {
	Action     string `json:"action"`
	API        string `json:"api"`
	PID        uint64 `json:"pid"`
	Generation uint64 `json:"generation"`
	Seq        uint32 `json:"seq"`
	Timestamp  uint64 `json:"timestamp"`
}

// rangeControlFile is the transport-directory control file every agent polls
// under --capture-range=cudaProfilerApi:global.
func rangeControlFile(dir string) string { return filepath.Join(dir, "range.control") }

const globalRangePollInterval = 2 * time.Millisecond

// globalRangeWatch watches the transport directory for range-trigger-*.json
// files emitted by any selected process and broadcasts open/close transitions
// through range.control to every live agent.
type globalRangeWatch struct {
	dir       string
	selection processSelection
	log       io.Writer
	stopc     chan struct{}
	done      chan struct{}

	mu        sync.Mutex
	targetPID uint64
	seen      map[string]bool
	open      bool
	index     uint32
	epoch     uint64
	phases    []globalRangeControllerPhase
}

func startGlobalRangeWatch(dir string, selection processSelection, log io.Writer) *globalRangeWatch {
	w := &globalRangeWatch{
		dir:       dir,
		selection: selection,
		log:       log,
		stopc:     make(chan struct{}),
		done:      make(chan struct{}),
		seen:      make(map[string]bool),
	}
	go w.run()
	return w
}

func (w *globalRangeWatch) setTargetPID(pid int) {
	if w == nil || pid <= 0 {
		return
	}
	w.mu.Lock()
	w.targetPID = uint64(pid)
	w.mu.Unlock()
}

func (w *globalRangeWatch) run() {
	defer close(w.done)
	tick := time.NewTicker(globalRangePollInterval)
	defer tick.Stop()
	for {
		w.poll()
		select {
		case <-w.stopc:
			w.poll()
			return
		case <-tick.C:
		}
	}
}

func (w *globalRangeWatch) stop() []globalRangeControllerPhase {
	if w == nil {
		return nil
	}
	close(w.stopc)
	<-w.done
	w.mu.Lock()
	defer w.mu.Unlock()
	out := make([]globalRangeControllerPhase, len(w.phases))
	copy(out, w.phases)
	return out
}

func (w *globalRangeWatch) poll() {
	entries, err := os.ReadDir(w.dir)
	if err != nil {
		return
	}
	type pendingTrigger struct {
		name string
		ev   rangeTriggerEvent
	}
	w.mu.Lock()
	defer w.mu.Unlock()

	var pending []pendingTrigger
	for _, e := range entries {
		name := e.Name()
		if !strings.HasPrefix(name, "range-trigger-") || !strings.HasSuffix(name, ".json") {
			continue
		}
		if w.seen[name] {
			continue
		}
		data, err := os.ReadFile(filepath.Join(w.dir, name))
		if err != nil {
			continue
		}
		var ev rangeTriggerEvent
		if err := json.Unmarshal(data, &ev); err != nil {
			continue
		}
		w.seen[name] = true
		pending = append(pending, pendingTrigger{name: name, ev: ev})
	}
	if len(pending) == 0 {
		return
	}
	slices.SortFunc(pending, func(a, b pendingTrigger) int {
		if a.ev.Timestamp != b.ev.Timestamp {
			if a.ev.Timestamp < b.ev.Timestamp {
				return -1
			}
			return 1
		}
		if a.ev.PID != b.ev.PID {
			if a.ev.PID < b.ev.PID {
				return -1
			}
			return 1
		}
		if a.ev.Seq != b.ev.Seq {
			if a.ev.Seq < b.ev.Seq {
				return -1
			}
			return 1
		}
		return strings.Compare(a.name, b.name)
	})
	for _, item := range pending {
		ev := item.ev
		isTarget := w.targetPID != 0 && ev.PID == w.targetPID
		cmd := ""
		if !isTarget && w.selection.needsCommands() {
			cmd = processCommand(int(ev.PID))
		}
		if !w.selection.selects(isTarget, cmd) {
			continue
		}
		switch ev.Action {
		case "start":
			if w.open {
				continue
			}
			w.open = true
			w.epoch++
			api := ev.API
			if api == "" {
				api = "cudaProfilerStart"
			}
			w.phases = append(w.phases, globalRangeControllerPhase{
				Index:         w.index,
				OpenerPID:     ev.PID,
				OpenAPI:       api,
				OpenTimestamp: ev.Timestamp,
			})
			w.broadcast("open", w.index, ev.PID, api, ev.Timestamp)
		case "stop":
			if !w.open {
				continue
			}
			w.open = false
			w.epoch++
			api := ev.API
			if api == "" {
				api = "cudaProfilerStop"
			}
			if len(w.phases) > 0 {
				last := &w.phases[len(w.phases)-1]
				last.CloserPID = ev.PID
				last.CloseAPI = api
				last.CloseTimestamp = ev.Timestamp
			}
			closedIndex := w.index
			w.index++
			w.broadcast("closed", closedIndex, ev.PID, api, ev.Timestamp)
		}
	}
}

func (w *globalRangeWatch) broadcast(state string, index uint32, pid uint64, api string, ts uint64) {
	body := fmt.Sprintf("epoch=%d\nstate=%s\nindex=%d\npid=%d\napi=%s\nts=%d\n",
		w.epoch, state, index, pid, api, ts)
	if err := writeFileAtomic(rangeControlFile(w.dir), []byte(body)); err != nil && w.log != nil {
		fmt.Fprintf(w.log, "cudaprof: global range broadcast: %v\n", err)
	}
}
