package main

import (
	"bytes"
	"context"
	"fmt"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/straggler"
)

func TestCLIAnalyzeMode(t *testing.T) {
	dir := t.TempDir()
	runPath := filepath.Join(dir, "run.json")
	basePath := filepath.Join(dir, "baseline.json")
	outPath := filepath.Join(dir, "out.json")

	makeSnap := func(node string, baseDur float64, slowGPU int) *straggler.JSONSnapshot {
		var runs []straggler.GPURun
		for gpu := 0; gpu < 8; gpu++ {
			ws := make([]straggler.WindowSample, 10)
			for w := range ws {
				d := baseDur + float64((gpu+w)%3-1)*0.1
				if gpu == slowGPU {
					d = baseDur * 1.05
				}
				ws[w] = straggler.WindowSample{
					WindowIndex: w,
					DurationMS:  d,
					Rate:        1000,
					ClockMHz:    1950,
					PowerW:      700,
					TempC:       65,
				}
			}
			runs = append(runs, straggler.GPURun{
				Device: straggler.DeviceIdentity{
					Node:     node,
					GPU:      gpu,
					UUID:     fmt.Sprintf("GPU-%s-%d", node, gpu),
					Serial:   fmt.Sprintf("SER-%s-%d", node, gpu),
					PCIBusID: fmt.Sprintf("0000:0%d:00.0", gpu+1),
				},
				Workload: straggler.WorkloadStep,
				Windows:  ws,
			})
		}
		return &straggler.JSONSnapshot{
			Version:   1,
			Timestamp: time.Now().UTC(),
			Runs:      runs,
		}
	}

	if err := straggler.WriteJSONFile(runPath, makeSnap("target-node", 104.5, 4)); err != nil {
		t.Fatalf("write run.json: %v", err)
	}
	if err := straggler.WriteJSONFile(basePath, makeSnap("base-node", 100.0, -1)); err != nil {
		t.Fatalf("write baseline.json: %v", err)
	}

	var stdout, stderr bytes.Buffer
	args := []string{
		"-analyze", runPath,
		"-baseline", basePath,
		"-json", outPath,
		"-unflagged-rows", "4",
	}
	if err := run(context.Background(), args, &stdout, &stderr, nil); err != nil {
		t.Fatalf("run -analyze failed: %v\nstderr: %s", err, stderr.String())
	}

	out := stdout.String()
	for _, want := range []string{
		"slow_node",
		"GPU-target-node-4",
		"SER-target-node-4",
		"0000:05:00.0",
		"RMA summary (flagged GPUs):",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("CLI output missing %q:\n%s", want, out)
		}
	}

	saved, err := straggler.ReadBaselineFile(outPath)
	if err != nil {
		t.Fatalf("read saved output json: %v", err)
	}
	if saved.Report == nil || len(saved.Report.FlaggedGPUs) != 1 || len(saved.Report.FlaggedNodes) != 1 {
		t.Fatalf("unexpected saved report: %+v", saved.Report)
	}
}

type fakeCLIBackend struct {
	pass atomic.Int32
}

func (f *fakeCLIBackend) Devices(ctx context.Context) ([]straggler.DeviceIdentity, error) {
	devs := make([]straggler.DeviceIdentity, 8)
	for i := range devs {
		devs[i] = straggler.DeviceIdentity{
			Node:     "mock-node",
			GPU:      i,
			UUID:     fmt.Sprintf("GPU-MOCK-%d", i),
			Serial:   fmt.Sprintf("SN-MOCK-%d", i),
			PCIBusID: fmt.Sprintf("0000:1%d:00.0", i),
		}
	}
	return devs, nil
}

func (f *fakeCLIBackend) RunWorkload(ctx context.Context, dev straggler.DeviceIdentity, w straggler.Workload, cfg straggler.RunConfig) (straggler.GPURun, error) {
	if dev.GPU == 0 && w == straggler.WorkloadStep {
		f.pass.Add(1)
	}
	ws := make([]straggler.WindowSample, 10)
	for i := range ws {
		d := 100.0 + float64((dev.GPU+i)%3-1)*0.1
		if dev.GPU == 3 {
			d = 104.5
		}
		ws[i] = straggler.WindowSample{
			WindowIndex: i,
			DurationMS:  d,
			Rate:        1100,
			ClockMHz:    1950,
			PowerW:      650,
			TempC:       64,
		}
	}
	return straggler.GPURun{Device: dev, Workload: w, Windows: ws}, nil
}

func TestCLIMockBackendRepeatAndConsensus(t *testing.T) {
	var stdout, stderr bytes.Buffer
	args := []string{
		"-node", "mock-node",
		"-step-dur", "2s",
		"-matmul-dur", "0s",
		"-copy-dur", "0s",
		"-stream-dur", "0s",
		"-repeat", "3",
		"-cooldown", "0s",
	}
	if err := run(context.Background(), args, &stdout, &stderr, &fakeCLIBackend{}); err != nil {
		t.Fatalf("run repeat failed: %v\nstderr: %s", err, stderr.String())
	}
	out := stdout.String()
	for _, want := range []string{
		"=== Repeat 3/3 ===",
		"Consensus across 3 repeats:",
		"CONFIRMED GPU mock-node:3 uuid=GPU-MOCK-3",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("repeat output missing %q:\n%s", want, out)
		}
	}
}
