// Cudatracehost records Linux CUDA host API calls in a running process with
// BPF or tracefs uprobes, as JSON lines and, with -otlp, as spans for the
// serving trace.
//
// Usage:
//
//	cudatracehost -pid P -library /abs/libcuda.so.1 -version V [-duration 30s] [-otlp host.jsonl]
//	    [-symbols serving|launch-sync|graph-sync|sym,sym...] [-tids T,T... | -select-threads 2s]
//	    [-steps serve-otlp.jsonl [-calibration cal.json] [-clock-target host_mono|device_globaltimer]]
//
// BPF probes are per thread: each symbol costs two of 256 attachments on
// every probed thread, so the default 8-symbol serving set fits 16 threads.
// A larger set is refused before anything is attached, with the counts that
// fit. For a Go server with more threads, -select-threads probes only the
// threads seen calling a selected symbol during a discovery window, -tids
// lists threads, and -symbols graph-sync (3 symbols, 42 threads) or
// launch-sync (5 symbols, 25 threads) probes fewer symbols. Excluded threads
// are unobserved; the capture span records host.thread_selection,
// host.threads_total and host.threads_excluded.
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
package tracehostcmd

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"runtime"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/bpf"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/diag"
	"github.com/tmc/lib/nvidia/x/obs/iket"
)

func Run(args []string) int {
	if err := run(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	return 0
}

func run(args []string) (err error) {
	fs := flag.NewFlagSet("cudatracehost", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	var cfg bpf.TraceHostConfig
	var symbols, tids string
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
	fs.Var(&declarations, "interposition", "repeat symbol=declared_active|declared_inactive=evidence (caller-reported; omitted symbols unknown)")
	fs.StringVar(&cfg.Backend, "backend", "bpf", "bpf or tracefs; no automatic fallback")
	fs.IntVar(&cfg.PID, "pid", 0, "target process ID")
	fs.StringVar(&cfg.Library, "library", "", "absolute mapped CUDA library path")
	fs.StringVar(&cfg.Version, "version", "", "caller-reported CUDA library version")
	fs.StringVar(&cfg.Layer, "layer", "driver", "driver or runtime; exactly one layer")
	fs.StringVar(&symbols, "symbols", "serving", "symbol set (serving, launch-sync or graph-sync) or comma-separated exact symbols")
	fs.StringVar(&tids, "tids", "", "comma-separated thread IDs to probe (bpf only)")
	fs.DurationVar(&cfg.SelectWindow, "select-threads", 0, "probe only threads seen calling a selected symbol during this discovery window (bpf only)")
	fs.StringVar(&cfg.TraceRoot, "tracefs", "/sys/kernel/tracing", "tracefs mount")
	fs.BoolVar(&cfg.Scheduler, "scheduler", true, "capture scheduler evidence for current target threads")
	fs.BoolVar(&cfg.UserStack, "user-stack", false, "capture bounded frame-pointer user stacks (bpf only)")
	fs.DurationVar(&cfg.ThreadRescanInterval, "thread-rescan-interval", 0, "opt-in bounded CUDA thread rescan interval (bpf only)")
	fs.IntVar(&cfg.MaxThreadRescans, "max-thread-rescans", 32, "maximum rescan attempts, 1 to 128")
	fs.DurationVar(&duration, "duration", 0, "collection window; 0 collects until interrupted")
	fs.StringVar(&otlpPath, "otlp", "", "write host CUDA API spans to `file` when collection stops")
	fs.StringVar(&exp.format, "otlp-format", "jsonl", "jsonl (otlpsend input) or json (OTLP/JSON request)")
	fs.StringVar(&exp.traceID, "trace-id", "", "trace ID for the spans (default: the -steps trace, else derived from the capture)")
	fs.StringVar(&exp.parentID, "parent-span-id", "", "parent span ID of the capture span")
	fs.StringVar(&stepsPath, "steps", "", "span JSONL `file` whose step spans the calls nest under")
	fs.StringVar(&calPath, "calibration", "", "iket.ClockCalibration JSON `file` (%globaltimer to host CLOCK_MONOTONIC)")
	fs.StringVar(&exp.clockTarget, "clock-target", cudaprof.ClockHostMono, "time domain of the -steps spans: host_mono or device_globaltimer")
	fs.IntVar(&maxCalls, "max-calls", 30000, "stop after this many calls, keeping the export under the 32000-span cap; 0 is unlimited")
	fs.BoolVar(&raw, "raw", true, "write raw observations as JSON lines to stdout")
	fs.BoolVar(&allowARM64, "allow-unqualified-arm64", false, "collect on linux/arm64, whose privileged attachment is unqualified")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if cfg.Symbols, err = parseSymbols(cfg.Layer, symbols); err != nil {
		return err
	}
	if cfg.Threads, err = parseTIDs(tids); err != nil {
		return err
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

	c, err := bpf.Open(cfg)
	if err != nil {
		return budgetHint(privileged(err))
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
			if clock, cerr := cudaprof.NewHostClock(*exp.calibration, exp.clockTarget); cerr == nil {
				if sums, serr := cudaprof.SummarizeHostSteps(coll.calls, exp.steps, clock); serr == nil {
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

func writeOTLPFile(path string, calls []cudaprof.HostAPICall, capture cudaprof.HostAPICapture, o exportOptions) error {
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

type interpositionFlags []bpf.InterpositionDeclaration

func (v *interpositionFlags) String() string { return "" }
func (v *interpositionFlags) Set(value string) error {
	fields := strings.SplitN(value, "=", 3)
	if len(fields) != 3 || len(fields[0]) == 0 || len(fields[0]) > 256 || len(*v) >= 128 {
		return fmt.Errorf("interposition: expected symbol=status=evidence")
	}
	d := bpf.InterpositionDeclaration{Symbol: fields[0], Interposition: diag.Interposition{Status: fields[1], Evidence: fields[2]}}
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

// parseSymbols returns the named symbol set for layer, or the exact symbols
// of a comma-separated list.
func parseSymbols(layer, value string) ([]string, error) {
	if set := bpf.SymbolSet(layer, value); set != nil {
		return set, nil
	}
	if value == "" {
		return nil, errors.New("cudatracehost: empty -symbols")
	}
	syms := strings.Split(value, ",")
	for _, s := range syms {
		if _, l, ok := bpf.Arguments(s); !ok || l != layer {
			return nil, fmt.Errorf("cudatracehost: -symbols %q is neither a %s symbol set nor a %s symbol", s, layer, layer)
		}
	}
	return syms, nil
}

// parseTIDs parses the -tids list; empty means every thread.
func parseTIDs(value string) ([]int, error) {
	if value == "" {
		return nil, nil
	}
	var out []int
	for _, f := range strings.Split(value, ",") {
		tid, err := strconv.Atoi(strings.TrimSpace(f))
		if err != nil || tid <= 0 {
			return nil, fmt.Errorf("cudatracehost: -tids: invalid thread ID %q", f)
		}
		out = append(out, tid)
	}
	return out, nil
}

// budgetHint names the flags that fit an over-budget probe set.
func budgetHint(err error) error {
	var be *bpf.BudgetError
	if !errors.As(err, &be) {
		return err
	}
	return fmt.Errorf("%w (pass -select-threads 2s, -tids, or -symbols graph-sync)", err)
}
