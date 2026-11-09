// Cudatracehost records Linux CUDA host API calls in a running process with
// BPF or tracefs uprobes, as JSON lines and, with -otlp, as spans for the
// serving trace.
//
// Usage:
//
//	cudatracehost -pid P -library /abs/libcuda.so.1 -version V [-duration 30s] [-otlp host.jsonl]
//	    [-steps serve-otlp.jsonl [-calibration cal.json] [-clock-target host_mono|device_globaltimer]]
//
// Collection runs until -duration elapses or the command is interrupted.
// With -otlp it writes span JSONL for why-slower/otlpsend (or an OTLP/JSON
// request with -otlp-format json): one host.cuda_api span per call and a
// host.cuda_capture span with thread coverage and ring losses. Timestamps
// stay in host CLOCK_MONOTONIC (clock.calibrated=false) unless a measured
// calibration is given, by -calibration or from the -steps file's
// calibration attributes; then calls nest under the step spans read from
// -steps, each step gaining a host.cuda_step summary.
//
// Collection needs Linux, root or CAP_BPF and CAP_PERFMON with write access
// to tracefs. Linux/arm64 attachment is unqualified and is refused unless
// -allow-unqualified-arm64 is set.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"runtime"
	"strings"
	"syscall"
	"time"

	"github.com/tmc/lib/nvidia/x/cudaotlp"
	"github.com/tmc/lib/nvidia/x/cudaprobe"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
	"github.com/tmc/lib/nvidia/x/cudatracehost"
)

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func run() (err error) {
	var cfg cudatracehost.Config
	var symbols string
	var declarations interpositionFlags
	var (
		duration   time.Duration
		otlpPath   string
		exp        exportOptions
		stepsPath  string
		calPath    string
		maxCalls   int
		raw        bool
		allowARM64 bool
	)
	flag.Var(&declarations, "interposition", "repeat symbol=declared_active|declared_inactive=evidence (caller-reported; omitted symbols unknown)")
	flag.StringVar(&cfg.Backend, "backend", "bpf", "bpf or tracefs; no automatic fallback")
	flag.IntVar(&cfg.PID, "pid", 0, "target process ID")
	flag.StringVar(&cfg.Library, "library", "", "absolute mapped CUDA library path")
	flag.StringVar(&cfg.Version, "version", "", "caller-reported CUDA library version")
	flag.StringVar(&cfg.Layer, "layer", "driver", "driver or runtime; exactly one layer")
	flag.StringVar(&symbols, "symbols", "", "comma-separated exact symbols (default: the layer's serving set, including graph launch)")
	flag.StringVar(&cfg.TraceRoot, "tracefs", "/sys/kernel/tracing", "tracefs mount")
	flag.BoolVar(&cfg.Scheduler, "scheduler", true, "capture scheduler evidence for current target threads")
	flag.BoolVar(&cfg.UserStack, "user-stack", false, "capture bounded frame-pointer user stacks (bpf only)")
	flag.DurationVar(&cfg.ThreadRescanInterval, "thread-rescan-interval", 0, "opt-in bounded CUDA thread rescan interval (bpf only)")
	flag.IntVar(&cfg.MaxThreadRescans, "max-thread-rescans", 32, "maximum rescan attempts, 1 to 128")
	flag.DurationVar(&duration, "duration", 0, "collection window; 0 collects until interrupted")
	flag.StringVar(&otlpPath, "otlp", "", "write host CUDA API spans to `file` when collection stops")
	flag.StringVar(&exp.format, "otlp-format", "jsonl", "jsonl (otlpsend input) or json (OTLP/JSON request)")
	flag.StringVar(&exp.traceID, "trace-id", "", "trace ID for the spans (default: the -steps trace, else derived from the capture)")
	flag.StringVar(&exp.parentID, "parent-span-id", "", "parent span ID of the capture span")
	flag.StringVar(&stepsPath, "steps", "", "span JSONL `file` whose step spans the calls nest under")
	flag.StringVar(&calPath, "calibration", "", "iket.ClockCalibration JSON `file` (%globaltimer to host CLOCK_MONOTONIC)")
	flag.StringVar(&exp.clockTarget, "clock-target", cudaotlp.ClockHostMono, "time domain of the -steps spans: host_mono or device_globaltimer")
	flag.IntVar(&maxCalls, "max-calls", 30000, "stop after this many calls, keeping the export under the 32000-span cap; 0 is unlimited")
	flag.BoolVar(&raw, "raw", true, "write raw observations as JSON lines to stdout")
	flag.BoolVar(&allowARM64, "allow-unqualified-arm64", false, "collect on linux/arm64, whose privileged attachment is unqualified")
	flag.Parse()
	cfg.Symbols = cudatracehost.DefaultSymbols(cfg.Layer)
	if symbols != "" {
		cfg.Symbols = strings.Split(symbols, ",")
	}
	cfg.Interposition = declarations

	if err := preflight(currentHost(runtime.GOOS, runtime.GOARCH, cfg.TraceRoot), cfg.Backend, allowARM64); err != nil {
		return err
	}
	if calPath != "" {
		if exp.calibration, err = readCalibration(calPath); err != nil {
			return err
		}
	}
	if stepsPath != "" {
		f, err := os.Open(stepsPath)
		if err != nil {
			return err
		}
		src, err := readSteps(f, exp.traceID)
		f.Close()
		if err != nil {
			return err
		}
		if exp.calibration == nil {
			exp.calibration = src.calibration
		}
		if exp.calibration == nil {
			return errors.New("cudatracehost: -steps needs a measured calibration: pass -calibration, or a steps file stamped with clock.samples")
		}
		exp.traceID, exp.steps = src.traceID, src.steps
	}

	c, err := cudatracehost.Open(cfg)
	if err != nil {
		return privileged(err)
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	if duration > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, duration)
		defer cancel()
	}
	startNs, err := iket.MonotonicNanos()
	if err != nil {
		c.Close()
		return err
	}
	out := json.NewEncoder(os.Stdout)
	encode := func(v any) error {
		if !raw {
			return nil
		}
		return out.Encode(v)
	}
	coll := collection{maxCalls: maxCalls}
	var writtenNative uint64
	defer func() {
		endNs, _ := iket.MonotonicNanos()
		stats, statsErr := c.StopAndStats()
		closeErr := c.Close()
		err = errors.Join(err, statsErr, closeErr)
		status := "closed"
		if closeErr != nil {
			status = "error"
		}
		reason := coll.stopReason
		if err != nil {
			reason = err.Error()
		}
		err = errors.Join(err, encode(map[string]any{"schema": "cudatracehost/v1", "kind": "completion", "complete": false, "reason": reason, "cleanup_status": status, "ring": stats, "written_native": writtenNative, "lifecycle_loss_status": "unknown", "manifest": c.Manifest()}))
		if otlpPath != "" {
			err = errors.Join(err, writeOTLPFile(otlpPath, coll.calls, hostCapture(c.Manifest(), stats, startNs, endNs, reason), exp))
		}
		if len(exp.steps) > 0 && exp.calibration != nil {
			if clock, cerr := cudaotlp.NewHostClock(*exp.calibration, exp.clockTarget); cerr == nil {
				if sums, serr := cudaotlp.SummarizeHostSteps(coll.calls, exp.steps, clock); serr == nil {
					fmt.Fprintln(os.Stderr, attribution(sums))
				}
			}
		}
	}()
	allocation := "unavailable"
	ring := "unavailable"
	if cfg.Backend == "bpf" {
		allocation = "per_record_status"
		ring = "kernel_counters"
	}
	if err := encode(map[string]any{"manifest": c.Manifest(), "schema": "cudatracehost/v1", "backend": cfg.Backend, "clock": "linux_monotonic", "late_attach": true, "complete": false, "loss_accounting": ring, "lifecycle_loss_status": "unknown", "allocation_output": allocation, "scheduler_thread_scope": "attachment_snapshot"}); err != nil {
		return err
	}
	for {
		r, err := c.Next(ctx)
		if r.Raw != "" || r.Native != nil || r.Capture != nil || r.Call != nil || r.ThreadRescan != nil {
			if writeErr := encode(r); writeErr != nil {
				return writeErr
			}
			if r.Native != nil {
				writtenNative++
			}
		}
		if err == nil && !coll.add(r) {
			return nil
		}
		if err != nil {
			coll.stop(err)
			if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
				return nil
			}
			return err
		}
	}
}

func writeOTLPFile(path string, calls []cudaotlp.HostAPICall, capture cudaotlp.HostAPICapture, o exportOptions) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	if err := writeOTLP(f, calls, capture, o); err != nil {
		f.Close()
		return fmt.Errorf("cudatracehost: write %s: %w", path, err)
	}
	return f.Close()
}

type interpositionFlags []cudatracehost.InterpositionDeclaration

func (v *interpositionFlags) String() string { return "" }
func (v *interpositionFlags) Set(value string) error {
	fields := strings.SplitN(value, "=", 3)
	if len(fields) != 3 || len(fields[0]) == 0 || len(fields[0]) > 256 || len(*v) >= 128 {
		return fmt.Errorf("interposition: expected symbol=status=evidence")
	}
	d := cudatracehost.InterpositionDeclaration{Symbol: fields[0], Interposition: cudaprobe.Interposition{Status: fields[1], Evidence: fields[2]}}
	if err := d.Interposition.Validate(); err != nil {
		return err
	}
	for _, old := range *v {
		if old.Symbol == d.Symbol {
			return fmt.Errorf("interposition: duplicate symbol")
		}
	}
	*v = append(*v, d)
	return nil
}
