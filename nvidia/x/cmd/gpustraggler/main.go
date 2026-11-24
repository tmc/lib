package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/straggler"
)

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	if err := run(ctx, os.Args[1:], os.Stdout, os.Stderr, nil); err != nil {
		fmt.Fprintf(os.Stderr, "gpustraggler: %v\n", err)
		os.Exit(1)
	}
}

func run(ctx context.Context, args []string, stdout, stderr io.Writer, backendOverride straggler.WorkloadBackend) error {
	defCfg := straggler.DefaultRunConfig()
	defThr := straggler.DefaultThresholds()

	fs := flag.NewFlagSet("gpustraggler", flag.ContinueOnError)
	fs.SetOutput(stderr)

	var (
		stepDur       = fs.Duration("step-dur", defCfg.StepDuration, "duration of the step workload")
		matmulDur     = fs.Duration("matmul-dur", defCfg.MatmulDuration, "duration of the matmul workload")
		copyDur       = fs.Duration("copy-dur", defCfg.CopyDuration, "duration of the D2D copy workload")
		streamDur     = fs.Duration("stream-dur", defCfg.StreamDuration, "duration of the SM stream workload")
		windowDur     = fs.Duration("window", defCfg.Window, "measurement window duration")
		idleGap       = fs.Duration("idle-gap", defCfg.IdleGap, "idle gap between step iterations")
		repeat        = fs.Int("repeat", 1, "number of full repeat passes for consensus filtering")
		cooldown      = fs.Duration("cooldown", 2*time.Minute, "cooldown between repeat passes")
		baselineFlag  = fs.String("baseline", "", "comma-separated baseline JSON files for 1-2 node comparison")
		jsonOut       = fs.String("json", "", "write raw runs and report to JSON file")
		layers        = fs.Int("layers", defCfg.Layers, "number of BF16 GEMM layers per step")
		hidden        = fs.Int("hidden", defCfg.Hidden, "hidden dimension for step workload")
		seqlen        = fs.Int("seqlen", defCfg.SeqLen, "sequence length for step workload")
		devicesFlag   = fs.String("devices", "", "comma-separated GPU indices to test (default all)")
		outlierZ      = fs.Float64("outlier", defThr.OutlierZ, "minimum modified z-score for straggler flag")
		slowPct       = fs.Float64("threshold", defThr.SlowPct, "minimum p90 % slower than node median GPU")
		unsteadyPct   = fs.Float64("unsteady", defThr.UnsteadyPct, "minimum p90 % slower than GPU own median")
		slowNodePct   = fs.Float64("slow-node", defThr.SlowNodePct, "minimum p90 % slower than median node")
		unflaggedRows = fs.Int("unflagged-rows", straggler.DefaultUnflaggedRows, "max healthy GPU rows to print (-1 for all)")
		analyzeFlag   = fs.String("analyze", "", "comma-separated saved JSON files to analyze offline")
		nodeFlag      = fs.String("node", "", "node name override (default hostname)")
		gatherListen  = fs.String("gather-listen", "", "coordinator HTTP listen address for multi-node gather")
		gatherAddr    = fs.String("gather-addr", "", "worker mode: coordinator HTTP address to submit runs")
		gatherNodes   = fs.Int("gather-nodes", 1, "expected total nodes when -gather-listen is set")
		gatherToken   = fs.String("gather-token", "", "optional bearer token for HTTP gather")
	)

	if err := fs.Parse(args); err != nil {
		return err
	}

	thr := straggler.Thresholds{
		OutlierZ:    *outlierZ,
		SlowPct:     *slowPct,
		UnsteadyPct: *unsteadyPct,
		SlowNodePct: *slowNodePct,
	}

	baselines, err := loadJSONRuns(splitCSV(*baselineFlag))
	if err != nil {
		return err
	}

	// Offline analysis mode: -analyze <json-files>
	if analyzeFiles := splitCSV(*analyzeFlag); len(analyzeFiles) > 0 {
		runs, err := loadJSONRuns(analyzeFiles)
		if err != nil {
			return err
		}
		rep, err := straggler.Analyze(runs, baselines, thr)
		if err != nil {
			return err
		}
		if *jsonOut != "" {
			snap := &straggler.JSONSnapshot{
				Version:   1,
				Timestamp: time.Now().UTC(),
				Runs:      runs,
				Report:    rep,
			}
			if err := straggler.WriteJSONFile(*jsonOut, snap); err != nil {
				return err
			}
		}
		return straggler.FormatReportWithLimit(stdout, rep, *unflaggedRows)
	}

	if *repeat < 1 {
		return fmt.Errorf("-repeat must be >= 1, got %d", *repeat)
	}

	devs, err := parseIntCSV(*devicesFlag)
	if err != nil {
		return fmt.Errorf("invalid -devices: %w", err)
	}

	node := *nodeFlag
	if node == "" {
		if h, err := os.Hostname(); err == nil && h != "" {
			node = h
		} else {
			node = "local"
		}
	}

	cfg := straggler.RunConfig{
		Node:           node,
		Devices:        devs,
		StepDuration:   *stepDur,
		MatmulDuration: *matmulDur,
		CopyDuration:   *copyDur,
		StreamDuration: *streamDur,
		Window:         *windowDur,
		IdleGap:        *idleGap,
		Layers:         *layers,
		Hidden:         *hidden,
		SeqLen:         *seqlen,
		MatmulSize:     defCfg.MatmulSize,
		CopyBytes:      defCfg.CopyBytes,
		StreamBytes:    defCfg.StreamBytes,
	}

	backend := backendOverride
	if backend == nil {
		backend, err = straggler.NewPuregoBackend(node)
		if err != nil {
			return err
		}
	}

	var reports []*straggler.Report
	var lastRuns []straggler.GPURun
	var lastRep *straggler.Report

	for pass := 0; pass < *repeat; pass++ {
		if pass > 0 && *cooldown > 0 {
			fmt.Fprintf(stderr, "gpustraggler: cooling down %s before repeat %d/%d...\n", *cooldown, pass+1, *repeat)
			timer := time.NewTimer(*cooldown)
			select {
			case <-ctx.Done():
				timer.Stop()
				return ctx.Err()
			case <-timer.C:
			}
		}

		var gs *straggler.GatherServer
		if *gatherListen != "" {
			gs, err = straggler.NewGatherServer(*gatherListen, *gatherToken, *gatherNodes)
			if err != nil {
				return err
			}
		}

		localRuns, err := straggler.RunAll(ctx, backend, cfg)
		if err != nil {
			if gs != nil {
				_ = gs.Close()
			}
			return err
		}

		if *gatherAddr != "" {
			if err := straggler.SubmitRuns(ctx, *gatherAddr, *gatherToken, node, localRuns); err != nil {
				return err
			}
			fmt.Fprintf(stdout, "submitted %d GPU run(s) from %s to %s\n", len(localRuns), node, *gatherAddr)
			continue
		}

		runs := localRuns
		if gs != nil {
			gs.AddLocal(node, localRuns)
			runs, err = gs.Wait(ctx)
			_ = gs.Close()
			if err != nil {
				return err
			}
		}

		rep, err := straggler.Analyze(runs, baselines, thr)
		if err != nil {
			return err
		}
		reports = append(reports, rep)
		lastRuns = runs
		lastRep = rep

		if *repeat > 1 {
			fmt.Fprintf(stdout, "=== Repeat %d/%d ===\n", pass+1, *repeat)
		}
		if err := straggler.FormatReportWithLimit(stdout, rep, *unflaggedRows); err != nil {
			return err
		}
	}

	if *gatherAddr != "" {
		return nil
	}

	if len(reports) > 1 {
		fmt.Fprintln(stdout)
		if err := straggler.FormatConsensus(stdout, straggler.Consensus(reports)); err != nil {
			return err
		}
	}

	if *jsonOut != "" && lastRep != nil {
		snap := &straggler.JSONSnapshot{
			Version:   1,
			Timestamp: time.Now().UTC(),
			Config:    cfg,
			Runs:      lastRuns,
			Report:    lastRep,
		}
		if err := straggler.WriteJSONFile(*jsonOut, snap); err != nil {
			return err
		}
	}
	return nil
}

func loadJSONRuns(paths []string) ([]straggler.GPURun, error) {
	var out []straggler.GPURun
	for _, p := range paths {
		snap, err := straggler.ReadBaselineFile(p)
		if err != nil {
			return nil, err
		}
		out = append(out, snap.Runs...)
	}
	return out, nil
}

func splitCSV(s string) []string {
	if strings.TrimSpace(s) == "" {
		return nil
	}
	parts := strings.Split(s, ",")
	var out []string
	for _, p := range parts {
		p = strings.TrimSpace(p)
		if p != "" {
			out = append(out, p)
		}
	}
	return out
}

func parseIntCSV(s string) ([]int, error) {
	parts := splitCSV(s)
	if len(parts) == 0 {
		return nil, nil
	}
	out := make([]int, 0, len(parts))
	for _, p := range parts {
		v, err := strconv.Atoi(p)
		if err != nil {
			return nil, fmt.Errorf("device %q: %w", p, err)
		}
		out = append(out, v)
	}
	return out, nil
}
