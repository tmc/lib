package main

import (
	"bytes"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
)

func TestKernelReportLimiter(t *testing.T) {
	in := KernelReportInput{
		KernelName: "argmax",
		DeviceName: "NVIDIA GB10",
		Arch:       "sm_121",
		Counters: map[string]float64{
			"gpu__time_duration.sum":                              20e3,
			"lts__t_sectors_srcunit_tex_lookup_miss.sum":          16e3,
			"lts__t_sectors.avg.pct_of_peak_sustained_elapsed":    1,
			"smsp__issue_active.avg.pct_of_peak_sustained_active": 3,
			"sm__warps_active.avg.pct_of_peak_sustained_active":   60,
			"sm__cycles_active.avg":                               1e3,
			"sm__cycles_elapsed.avg":                              40e3,
		},
		OccupancyConfig: &OccupancyLaunchConfig{BlockSize: 1024, GridSize: 1, RegistersPerThread: 32},
		PCSamples: []cuptix.SASSMetric{{
			PC: 0x40, TotalSamples: 100, Selected: 10,
			Stalls: []cuptix.PipelineStall{{Name: "long_scoreboard", RawName: "smsp__pcsamp_warps_issue_stalled_long_scoreboard", Samples: 90}},
		}},
	}
	rep, err := BuildKernelReport(in)
	if err != nil {
		t.Fatal(err)
	}
	if rep.Limiter == nil {
		t.Fatal("report has no limiter verdict")
	}
	// One block on a device of many SMs: the grid starves the device.
	if rep.Limiter.Limiter != limiter.Occupancy {
		t.Errorf("limiter = %s", rep.Limiter.Limiter)
	}
	var text bytes.Buffer
	if err := rep.WriteText(&text); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(text.String(), "== Limiter ==") {
		t.Errorf("text report has no limiter section:\n%s", text.String())
	}
}
