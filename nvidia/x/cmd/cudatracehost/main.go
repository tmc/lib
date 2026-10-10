// cudatracehost records Linux CUDA host observations as JSON lines.
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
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
func run() error {
	var cfg cudatracehost.Config
	var symbols string
	flag.IntVar(&cfg.PID, "pid", 0, "target process ID")
	flag.StringVar(&cfg.Library, "library", "", "absolute mapped CUDA library path")
	flag.StringVar(&cfg.Version, "version", "", "observed CUDA library version")
	flag.StringVar(&cfg.Layer, "layer", "driver", "driver or runtime; exactly one layer")
	flag.StringVar(&symbols, "symbols", "cuLaunchKernel,cuMemcpyHtoD_v2,cuMemcpyDtoH_v2,cuCtxSynchronize,cuMemAlloc_v2,cuMemFree_v2", "comma-separated exact symbols")
	flag.StringVar(&cfg.TraceRoot, "tracefs", "/sys/kernel/tracing", "tracefs mount")
	flag.BoolVar(&cfg.Scheduler, "scheduler", true, "capture scheduler evidence for current target threads")
	flag.Parse()
	cfg.Symbols = strings.Split(symbols, ",")
	c, err := cudatracehost.Open(cfg)
	if err != nil {
		return err
	}
	defer c.Close()
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	out := json.NewEncoder(os.Stdout)
	if err := out.Encode(map[string]any{"schema": "cudatracehost/v1", "backend": "tracefs", "clock": "linux_monotonic", "late_attach": true, "complete": false, "loss_accounting": "unavailable", "allocation_output": "unavailable", "scheduler_thread_scope": "attachment_snapshot"}); err != nil {
		return err
	}
	for {
		r, err := c.Next(ctx)
		if r.Raw != "" {
			if writeErr := out.Encode(r); writeErr != nil {
				return writeErr
			}
		}
		if err != nil {
			return err
		}
	}
}
