// Command cudalock provides exclusive GPU locking via an atomic directory mutex.
//
// Usage:
//
//	cudalock [flags] [--] <command> [args...]
//	cudalock -status
//
// Flags:
//
//	-dir string
//	    Lock directory path (default $GPU_LOCKDIR or $HOME/ml-explore/.gpu-lock/lock)
//	-label string
//	    Descriptive label recorded in lock (default $GPU_LOCK_LABEL or current PID)
//	-timeout duration
//	    Maximum duration to wait for lock acquisition; 0 waits indefinitely
//	-poll duration
//	    Interval between lock acquisition attempts (default 250ms)
//	-status
//	    Inspect and print filesystem mutex and device compute application status
//	-quiet
//	    Suppress lock acquisition and release log messages to stderr
package lockcmd

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda/lock"
)

func Run(args []string) int {
	return run(args)
}

func run(cmdArgs []string) int {
	fs := flag.NewFlagSet("cudalock", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	var (
		dirFlag     = fs.String("dir", "", "Lock directory path (overrides $GPU_LOCKDIR)")
		labelFlag   = fs.String("label", "", "Label recorded in lock owner file")
		timeoutFlag = fs.Duration("timeout", 0, "Maximum time to wait for lock acquisition (0 = wait forever)")
		pollFlag    = fs.Duration("poll", 250*time.Millisecond, "Interval between acquire polling attempts")
		statusFlag  = fs.Bool("status", false, "Print current lock and device compute status and exit")
		quietFlag   = fs.Bool("quiet", false, "Suppress acquire and release messages on stderr")
	)

	fs.Usage = func() {
		fmt.Fprintf(os.Stderr, "Usage: cudalock [flags] [--] <command> [args...]\n")
		fmt.Fprintf(os.Stderr, "       cudalock -status\n\n")
		fs.PrintDefaults()
	}
	if err := fs.Parse(cmdArgs); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}

	if *statusFlag {
		targetDir := *dirFlag
		if targetDir == "" {
			targetDir = lock.DefaultDir()
		}
		rep, err := lock.Status(targetDir)
		if err != nil {
			fmt.Fprintf(os.Stderr, "cudalock: status check failed: %v\n", err)
			return 1
		}
		fmt.Print(rep.String())
		return 0
	}

	args := fs.Args()
	if len(args) > 0 && args[0] == "--" {
		args = args[1:]
	}
	if len(args) == 0 {
		fs.Usage()
		return 2
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	if *timeoutFlag > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, *timeoutFlag)
		defer cancel()
	}

	opts := []lock.Option{
		lock.WithPollInterval(*pollFlag),
	}
	if *dirFlag != "" {
		opts = append(opts, lock.WithDir(*dirFlag))
	}
	if *labelFlag != "" {
		opts = append(opts, lock.WithLabel(*labelFlag))
	}

	if !*quietFlag {
		fmt.Fprintf(os.Stderr, "cudalock: waiting for GPU lock... (%s)\n", args[0])
	}

	handle, err := lock.Acquire(ctx, opts...)
	if err != nil {
		fmt.Fprintf(os.Stderr, "cudalock: %v\n", err)
		return 1
	}

	if !*quietFlag {
		fmt.Fprintf(os.Stderr, "cudalock: acquired (label=%s, pid=%d) — running: %v\n",
			handle.Owner().Label, handle.Owner().PID, args)
	}

	exitCode, err := lock.Run(ctx, args, opts...)
	if err != nil {
		fmt.Fprintf(os.Stderr, "cudalock: command error: %v\n", err)
	}
	if releaseErr := handle.Release(); releaseErr != nil {
		fmt.Fprintf(os.Stderr, "cudalock: %v\n", releaseErr)
		if exitCode == 0 {
			exitCode = 1
		}
	} else if !*quietFlag {
		fmt.Fprintf(os.Stderr, "cudalock: released (rc=%d)\n", exitCode)
	}
	return exitCode
}
