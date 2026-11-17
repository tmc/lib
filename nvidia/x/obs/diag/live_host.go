package diag

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"time"

	"github.com/tmc/lib/ebpfhost"
	"github.com/tmc/lib/nvidia/x/obs/bpf"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/tracecontract"
	"github.com/tmc/lib/nvidia/x/obs/iket"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprobe"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsworkload"
)

// HostEvidence retains an actual collector's host observations. Receipt.Partial
// remains true: late attachment and unquantified tracefs transport loss prevent
// exact totals and causal GPU attribution. HostCalls are API intervals, never
// GPU execution intervals. RawSHA256 hashes the JSON lines written to the sink. Records counts
// serialized results, including coverage attempts. Final manifest and counter
// metadata are returned in this envelope; the raw stream remains Result JSONL.
type HostEvidence struct {
	// StopStats preserves the collector's final counters. StopError makes any
	// partial/failed counter acquisition explicit; ring counters do not establish
	// complete call, scheduler or thread coverage.
	StopStats    *bpf.StopStats `json:",omitempty"`
	StopError    string         `json:",omitempty"`
	CleanupError string         `json:",omitempty"`
	Manifest     bpf.Manifest
	Process      obsworkload.ProcessGenID
	TID          uint64
	RawSHA256    string
	Records      int
	HostCalls    []HostCallEvent
	Scheduler    SchedEvidence
	Receipt      tracecontract.Receipt
	Findings     []tracecontract.Finding
}

// CollectHostEvidence attaches real CUDA API and scheduler probes for cfg.PID.
// A finite context deadline is required. Raw bytes are capped at 64 MiB. The optional
// running flight recorder receives decoded host observations with explicit raw
// clock labels; it does not receive fabricated kernel names or GPU durations.
// Library permissions/ABI failures are returned, never replaced by fixtures.
func CollectHostEvidence(ctx context.Context, cfg bpf.TraceHostConfig, tid uint64, maxRecords int, raw io.Writer, recorder *iket.Recorder) (out HostEvidence, err error) {
	if raw == nil || tid == 0 || maxRecords <= 0 || maxRecords > 65536 || len(cfg.Symbols) == 0 {
		return out, fmt.Errorf("host evidence: invalid sink, thread or record limit")
	}
	if _, ok := ctx.Deadline(); !ok {
		return out, fmt.Errorf("host evidence: finite capture deadline required")
	}
	if e := ctx.Err(); e != nil {
		return out, e
	}
	cfg.Scheduler = true
	collector, err := bpf.Open(cfg)
	if err != nil {
		return out, err
	}
	return collectHostEvidence(ctx, collector, func() (obsworkload.ProcessGenID, error) {
		generation, err := ebpfhost.ProcessStartTime(cfg.PID)
		if err != nil {
			return obsworkload.ProcessGenID{}, err
		}
		if _, err := os.Stat(fmt.Sprintf("/proc/%d/task/%d", cfg.PID, tid)); err != nil {
			return obsworkload.ProcessGenID{}, fmt.Errorf("host evidence: target thread membership: %w", err)
		}
		return obsworkload.ProcessGenID{PID: uint32(cfg.PID), Generation: generation}, nil
	}, tid, maxRecords, raw, recorder)
}

type hostEvidenceCollector interface {
	Next(context.Context) (bpf.TraceHostResult, error)
	Manifest() bpf.Manifest
	StopAndStats() (bpf.StopStats, error)
	Close() error
}

// collectHostEvidence is the live consumer loop, shared with controlled host
// tests. The public wrapper resolves the real process and opens the collector.
func collectHostEvidence(ctx context.Context, collector hostEvidenceCollector, process func() (obsworkload.ProcessGenID, error), tid uint64, maxRecords int, raw io.Writer, recorder *iket.Recorder) (out HostEvidence, err error) {
	defer func() {
		stats, stopErr := collector.StopAndStats()
		out.StopStats = &stats
		if stopErr != nil {
			out.StopError = stopErr.Error()
		}
		final := collector.Manifest()
		var identityErr error
		if out.Process.PID != 0 && (final.Process.PID != out.Process.PID || final.Process.Generation != out.Process.Generation) {
			identityErr = fmt.Errorf("host evidence: final process generation mismatch")
		}
		out.Manifest = final
		closeErr := collector.Close()
		if closeErr != nil {
			out.CleanupError = closeErr.Error()
		}
		// Early errors may precede receipt construction. They are still partial,
		// never evidence of an empty complete observation population.
		out.Receipt.Partial = true
		err = errors.Join(err, stopErr, identityErr, closeErr)
	}()
	out.Process, err = process()
	if err != nil {
		return out, err
	}
	out.TID = tid
	out.Manifest = collector.Manifest()
	if out.Manifest.Process.PID != out.Process.PID || out.Manifest.Process.Generation != out.Process.Generation {
		return out, fmt.Errorf("host evidence: attachment process generation mismatch")
	}
	hash := sha256.New()
	encoder := json.NewEncoder(io.MultiWriter(&hostRawWriter{writer: raw}, hash))
	var sched []SchedulerEvent
	var warnings []string
	for out.Records < maxRecords {
		result, nextErr := collector.Next(ctx)
		if result.Raw != "" || result.Native != nil || result.Capture != nil || result.Call != nil || result.ThreadRescan != nil {
			if e := encoder.Encode(result); e != nil {
				return out, fmt.Errorf("host evidence: write raw record: %w", e)
			}
			out.Records++
		}
		if nextErr != nil {
			err = nextErr
			break
		}
		if result.Scheduler {
			ev, e := bpf.ParseScheduler(result.Raw)
			if e != nil || ev.Timestamp > math.MaxInt64 {
				if e == nil {
					e = fmt.Errorf("scheduler timestamp overflows signed interval")
				}
				warnings = append(warnings, e.Error())
				continue
			}
			// Events from other threads remain raw but cannot alter target intervals.
			if uint64(ev.PreviousTID) == tid || uint64(ev.NextTID) == tid || uint64(ev.WakeTID) == tid {
				sched = append(sched, SchedulerEvent{Kind: ev.Kind, Timestamp: int64(ev.Timestamp), CPU: int(ev.CPU), PreviousTID: uint64(ev.PreviousTID), NextTID: uint64(ev.NextTID), WakeTID: uint64(ev.WakeTID), PreviousState: ev.PrevState})
			}
			continue
		}
		if result.Capture == nil {
			continue
		}
		event, e := obsprobe.DecodeProbe(*result.Capture)
		if e != nil {
			warnings = append(warnings, e.Error())
			continue
		}
		if event.Identity.Process.PID != out.Process.PID || event.Identity.Process.Generation != out.Process.Generation {
			return out, fmt.Errorf("host evidence: process generation mismatch")
		}
		if result.Call != nil && uint64(result.Call.TID) == tid {
			call, e := observedHostCall(event.Identity.Symbol, result.Call, out.Manifest)
			if e != nil {
				return out, e
			}
			out.HostCalls = append(out.HostCalls, call)
		}
		if recorder != nil {
			record, e := event.Record(time.Now())
			if e != nil {
				return out, e
			}
			record.Labels["probe.clock"] = out.Manifest.Clock
			record.Labels["probe.clock_epoch"] = out.Manifest.Epoch
			record.Labels["probe.backend"] = out.Manifest.Backend
			record.Labels["probe.exact_gpu_join"] = "unavailable"
			recorder.Push(record)
		}
	}
	if out.Records == maxRecords {
		err = errors.Join(err, fmt.Errorf("host evidence: record limit reached"))
	}
	out.RawSHA256 = hex.EncodeToString(hash.Sum(nil))
	var e error
	out.Scheduler, e = SchedulerEvidence(out.Process, tid, "linux_monotonic", sched, 0, true)
	if e != nil {
		warnings = append(warnings, e.Error())
		err = errors.Join(err, e)
	}
	out.Receipt = hostReceipt(out, warnings)
	if named, ok := raw.(interface{ Name() string }); ok && named.Name() != "" {
		out.Receipt.InputPath = named.Name()
	}
	value := float64(out.Records)
	out.Findings = []tracecontract.Finding{tracecontract.Admit("received-host-records", "received_host_records", tracecontract.FindingObserved, "raw result records, including coverage attempts, retained; not a complete API or GPU count", &value, "received_records", []tracecontract.Requirement{{Name: "raw_artifact", ArtifactDigest: out.RawSHA256}}, tracecontract.EvidenceContext{Receipt: out.Receipt, Artifacts: []string{out.RawSHA256}})}
	return out, err
}

func hostReceipt(out HostEvidence, warnings []string) tracecontract.Receipt {
	gates := map[string]tracecontract.Gate{}
	for _, name := range []string{"collector", "import", "workload", "stationarity", "shape", "correctness"} {
		gates[name] = tracecontract.Gate{Disposition: "unavailable", Reason: "host tracefs observations do not establish native GPU qualification", Provenance: "actual host collector"}
	}
	gates["collector"] = tracecontract.Gate{Disposition: "unavailable", Reason: "late attach and transport loss unquantified", Provenance: "linux tracefs"}
	gates["import"] = tracecontract.Gate{Disposition: "passed", Reason: "raw bytes retained and hashed", Provenance: "actual host collector"}
	return tracecontract.Receipt{Version: 1, Command: "CollectHostEvidence", InputPath: "caller raw JSONL sink", InputSHA256: out.RawSHA256, Kind: "capture", Backends: []tracecontract.Backend{{Name: "linux_" + out.Manifest.Backend + "_uprobe", Version: "host-abi-v1"}}, Gates: gates, Warnings: warnings, Partial: true, ClockDomain: "linux_monotonic", ClockProvenance: out.Manifest.Clock + " epoch=" + out.Manifest.Epoch, LostRecords: map[string]tracecontract.Loss{"call": {Unknown: true}, "sched": {Unknown: true}}, ProbeCoverage: map[string]tracecontract.ProbeCoverage{"sched": {Present: true}, "cuda_api": {Present: true}}}
}

// hostRawWriter also bounds raw bytes, independently of event count.
type hostRawWriter struct {
	writer  io.Writer
	written int64
}

func (w *hostRawWriter) Write(p []byte) (int, error) {
	const maxBytes = 64 << 20
	if int64(len(p)) > maxBytes-w.written {
		return 0, fmt.Errorf("host evidence: raw byte limit reached")
	}
	n, err := w.writer.Write(p)
	w.written += int64(n)
	if err == nil && n != len(p) {
		err = io.ErrShortWrite
	}
	return n, err
}

// observedHostCall accepts structured transport timing without interpreting raw
// BPF JSON as tracefs text. Unverified thread lifetimes retain candidate spans
// but cannot satisfy diagnosis return-timing admission.
func observedHostCall(name string, call *bpf.CallInterval, manifest bpf.Manifest) (HostCallEvent, error) {
	if call == nil || call.Process != manifest.Process || call.Clock != manifest.Clock || call.Epoch != manifest.Epoch || call.Clock != "linux_monotonic" || call.Epoch == "" || call.ReturnTimestamp < call.EntryTimestamp || call.ReturnTimestamp > math.MaxInt64 {
		return HostCallEvent{}, fmt.Errorf("host evidence: invalid structured call identity or clock")
	}
	verified := call.PairingStatus == "verified_thread_lifetime" && call.ThreadGenerationKnown
	if call.PairingStatus != "unverified_thread_lifetime" && !verified {
		return HostCallEvent{}, fmt.Errorf("host evidence: contradictory thread pairing status")
	}
	return HostCallEvent{Name: name, HasReturn: verified, Span: tracecontract.Interval{Start: int64(call.EntryTimestamp), End: int64(call.ReturnTimestamp), Clock: call.Clock}}, nil
}
