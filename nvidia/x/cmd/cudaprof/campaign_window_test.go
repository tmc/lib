package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/diag"
)

const windowTestGPU = "GPU-01000000-0000-0000-0000-000000000001"

func TestVerifyOptimizerWindow(t *testing.T) {
	for _, tt := range []struct {
		name   string
		change func(*campaignReport, *optimizerWindowReceipt)
		want   string
	}{
		{"all forty-eight arms sampled but approval missing", nil, "lacks independent"},
		{"different generation", func(_ *campaignReport, r *optimizerWindowReceipt) { r.Target.Start = "boot:8" }, "unbound"},
		{"changed campaign bytes", func(_ *campaignReport, r *optimizerWindowReceipt) { r.CampaignSHA256 = "different" }, "unbound"},
		{"wrong physical GPU", func(c *campaignReport, _ *optimizerWindowReceipt) { c.WindowGPU = "GPU-elsewhere" }, "unbound"},
		{"observer lost lease", func(_ *campaignReport, r *optimizerWindowReceipt) { r.Errors = []string{"lease changed"} }, "successful bracket"},
		{"unbracketed exit", func(_ *campaignReport, r *optimizerWindowReceipt) { r.End++ }, "does not bracket"},
		{"foreign residency", func(_ *campaignReport, r *optimizerWindowReceipt) {
			r.Samples[3].Outside = []cudaprof.Process{{PID: 90}}
		}, "observed foreign"},
		{"long polling gap", func(_ *campaignReport, r *optimizerWindowReceipt) {
			r.Samples = append(r.Samples[:8], r.Samples[18:]...)
		}, "sampling has gaps"},
		{"short ordinary arm missed", func(_ *campaignReport, r *optimizerWindowReceipt) {
			r.Samples = append(r.Samples[:1], r.Samples[2:]...)
		}, "no in-arm GPU residency sample"},
		{"ordinary arm omitted", func(c *campaignReport, _ *optimizerWindowReceipt) { c.Blocks[2].Runs = c.Blocks[2].Runs[1:] }, "malformed"},
		{"profiled order swapped", func(c *campaignReport, _ *optimizerWindowReceipt) { c.Blocks[2].Runs[2].Profiled = true }, "time binding"},
		{"unqualified block", func(c *campaignReport, _ *optimizerWindowReceipt) { c.Blocks[3].Excluded = []string{"bad"} }, "unqualified"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			c, r := optimizerWindowFixture()
			if tt.change != nil {
				tt.change(&c, &r)
			}
			d := verifyOptimizerWindow(c, "campaign", r, windowTestGPU)
			if d.State != "hold" || d.Independent || !strings.Contains(d.Reason, tt.want) {
				t.Fatalf("window verifier = %+v", d)
			}
			if tt.change == nil {
				if !d.SampledWindowValid || d.Arms != 48 {
					t.Fatalf("valid local window = %+v", d)
				}
			} else if d.SampledWindowValid {
				t.Fatalf("invalid local window = %+v", d)
			}
		})
	}
}

func TestOptimizerWindowRefusesForgedLeaseBeforeLaunch(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("GPU_LOCKDIR", dir)
	t.Setenv("GPU_LOCK_HELD", "1")
	receipt := filepath.Join(dir, "window.json")
	err := runOptimizerWindow([]string{receipt, windowTestGPU, "--", "<not-an-executable>",
		"optimizer-campaign", "-native", "-plan", "<no-plan>"}, nil, io.Discard, io.Discard)
	if !errors.Is(err, lock.ErrNotInherited) {
		t.Fatalf("lease verification error = %v", err)
	}
	if _, err := os.Stat(receipt); !os.IsNotExist(err) {
		t.Fatalf("forged lease published a receipt: %v", err)
	}
}

func TestWindowVerifyCLIAlwaysRequiresIndependentApproval(t *testing.T) {
	dir := t.TempDir()
	c, r := optimizerWindowFixture()
	raw, err := json.Marshal(c)
	if err != nil {
		t.Fatal(err)
	}
	r.CampaignSHA256 = campaignDigest(raw)
	a, b := filepath.Join(dir, "campaign.json"), filepath.Join(dir, "window.json")
	if err := os.WriteFile(a, raw, 0600); err != nil {
		t.Fatal(err)
	}
	if err := writeOptimizerWindow(b, r); err != nil {
		t.Fatal(err)
	}
	if err := writeOptimizerWindow(b, r); err == nil {
		t.Fatal("overwrote window receipt")
	}
	var out bytes.Buffer
	if err := runVerifyOptimizerWindow([]string{a, b, windowTestGPU}, &out); err == nil {
		t.Fatal("built-in observer qualified a campaign")
	}
	var d optimizerWindowDisposition
	if err := json.Unmarshal(out.Bytes(), &d); err != nil || !d.SampledWindowValid || d.Independent {
		t.Fatalf("result = %+v, %v", d, err)
	}
}

func TestSampleOptimizerWindowRefusesForeignAndMissingDevice(t *testing.T) {
	query := func(arg string) ([][]string, error) {
		// The real query starts a process. Keep this stub wider than the
		// kernel clock's tick so the sample retains a measurable interval.
		time.Sleep(time.Millisecond)
		if arg == "--query-gpu=uuid" {
			return [][]string{{windowTestGPU}}, nil
		}
		return [][]string{{windowTestGPU, "999999", "100"}}, nil
	}
	s := sampleOptimizerWindow(windowTestGPU, cudaprof.Process{}, query)
	if s.Error == "query clock unavailable" {
		t.Skip(s.Error)
	}
	if s.Error != "" || len(s.Outside) != 1 || s.Outside[0].PID != 999999 {
		t.Fatalf("outside sample = %+v", s)
	}
	if s := sampleOptimizerWindow("GPU-absent", cudaprof.Process{}, query); !strings.Contains(s.Error, "UUID was not observed") {
		t.Fatalf("missing device = %+v", s)
	}
}

func optimizerWindowFixture() (campaignReport, optimizerWindowReceipt) {
	target := cudaprof.Process{Host: "host", PID: 57, Start: "boot:7"}
	const gap = int64(250 * time.Millisecond)
	n := gap
	c := campaignReport{
		Version: 1, WindowGPU: windowTestGPU, WindowProcess: &target, OptimizerPlanSHA256: "plan",
		ShapeGate: "nvtx", ExpectedSHA256: "output",
	}
	r := optimizerWindowReceipt{
		Schema: "cudaprof-campaign-window/v1", Method: "local-nvidia-smi-sampled-residency",
		Clock: optimizerWindowClock, GPU: windowTestGPU, Target: target, PlanSHA256: "plan", CampaignSHA256: "campaign", Start: n,
		Lease:   cudaprof.Process{Host: "host", PID: 8, Start: "boot:2"},
		Samples: []optimizerWindowSample{{Start: 1, End: 2}},
	}
	for i := range 6 {
		effect := 1.
		block := campaignBlock{Number: i + 1, DeviceWindowEffectPct: &effect}
		for j := range 8 {
			arm := j / 2
			block.Runs = append(block.Runs, campaignRun{
				Arm: qualifyArms[arm], Profiled: (j%2 == 1) != (arm >= 2), Outcome: diag.Passed,
				OutputSHA256: "output", WallNanos: gap - 1, WindowNanos: gap / 2, CaptureSHA256: "capture",
				HostWindow: &cudaprof.IsolationWindow{Domain: optimizerWindowClock, Start: n, End: n + gap - 1},
			})
			r.Samples = append(r.Samples, optimizerWindowSample{Start: n + 1, End: n + 2, Owned: 1})
			n += gap
		}
		c.Blocks = append(c.Blocks, block)
	}
	r.End = n
	r.Samples = append(r.Samples, optimizerWindowSample{Start: n, End: n + 1})
	return c, r
}
