// cudatracehost records Linux CUDA host observations as JSON lines.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"github.com/tmc/lib/nvidia/x/cudaprobe"
	"os"
	"os/signal"
	"strings"
	"syscall"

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
	flag.Parse()
	cfg.Symbols = cudatracehost.DefaultSymbols(cfg.Layer)
	if symbols != "" {
		cfg.Symbols = strings.Split(symbols, ",")
	}
	cfg.Interposition = declarations
	c, err := cudatracehost.Open(cfg)
	if err != nil {
		return err
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	out := json.NewEncoder(os.Stdout)
	var writtenNative uint64
	defer func() {
		stats, statsErr := c.StopAndStats()
		closeErr := c.Close()
		err = errors.Join(err, statsErr, closeErr)
		status := "closed"
		if closeErr != nil {
			status = "error"
		}
		reason := "stopped"
		if err != nil {
			reason = err.Error()
		}
		err = errors.Join(err, out.Encode(map[string]any{"schema": "cudatracehost/v1", "kind": "completion", "complete": false, "reason": reason, "cleanup_status": status, "ring": stats, "written_native": writtenNative, "lifecycle_loss_status": "unknown", "manifest": c.Manifest()}))
	}()
	allocation := "unavailable"
	ring := "unavailable"
	if cfg.Backend == "bpf" {
		allocation = "per_record_status"
		ring = "kernel_counters"
	}
	if err := out.Encode(map[string]any{"manifest": c.Manifest(), "schema": "cudatracehost/v1", "backend": cfg.Backend, "clock": "linux_monotonic", "late_attach": true, "complete": false, "loss_accounting": ring, "lifecycle_loss_status": "unknown", "allocation_output": allocation, "scheduler_thread_scope": "attachment_snapshot"}); err != nil {
		return err
	}
	for {
		r, err := c.Next(ctx)
		if r.Raw != "" || r.Native != nil || r.Capture != nil || r.Call != nil || r.ThreadRescan != nil {
			if writeErr := out.Encode(r); writeErr != nil {
				return writeErr
			}
			if r.Native != nil {
				writtenNative++
			}
		}
		if err != nil {
			return err
		}
	}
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
