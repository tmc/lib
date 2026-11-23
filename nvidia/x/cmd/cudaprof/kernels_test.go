package main

import (
	"bytes"
	"reflect"
	"regexp"
	"strings"
	"testing"
)

func TestKernelReport(t *testing.T) {
	cfg := &LaunchConfig{Grid: [3]uint32{4, 1, 1}, Block: [3]uint32{128, 1, 1}}
	recs := []rec{
		{subtype: "kernel", name: "LayerNorm", start: 1000, end: 1010, config: cfg},
		{subtype: "kernel", name: "LayerNorm", start: 1020, end: 1040, config: cfg},
		{subtype: "kernel", name: "LayerNorm", start: 1050, end: 1080, config: cfg},
		{subtype: "kernel", name: "LayerNormBackward", start: 1100, end: 1200},
		{subtype: "kernel", name: "gemm", start: 1200, end: 1300, config: cfg},
	}
	r, err := kernelReport(compareCapture(recs, phaseStatus(1000, 2000)), regexp.MustCompile("LayerNorm"), compareOptions{phase: -1}, kernelOptions{})
	if err != nil {
		t.Fatal(err)
	}
	var got []KernelStat
	for _, k := range r.Kernels {
		k.Configs, k.Resources, k.Code = nil, KernelResources{}, KernelCode{}
		got = append(got, k)
	}
	want := []KernelStat{
		{Kernel: "LayerNormBackward", Launches: 1, SummedNanos: 100, ExclusiveNanos: 100, MeanNanos: 100, MedianNanos: 100, P90Nanos: 100, MinNanos: 100, MaxNanos: 100, UnrecordedConfigs: 1, UnrecordedConfigSummedNanos: 100, UnrecordedConfigExclusiveNanos: 100},
		{Kernel: "LayerNorm", Launches: 3, SummedNanos: 60, ExclusiveNanos: 60, MeanNanos: 20, MedianNanos: 20, P90Nanos: 30, MinNanos: 10, MaxNanos: 30},
	}
	if len(got) != len(want) {
		t.Fatalf("kernels = %+v, want %+v", got, want)
	}
	for i := range want {
		if !reflect.DeepEqual(got[i], want[i]) {
			t.Errorf("kernel %d = %+v, want %+v", i, got[i], want[i])
		}
	}
	if n := len(r.Kernels[1].Configs); n != 1 || r.Kernels[1].Configs[0].Launches != 3 {
		t.Errorf("LayerNorm configs = %+v, want one config with 3 launches", r.Kernels[1].Configs)
	}
	var out bytes.Buffer
	if err := r.write(&out); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"3 60 60 20 20 30 10 30 unknown unknown+0 unknown 1: grid 4x1x1 block 128x1x1 smem 0 LayerNorm", "1 100 100 100 100 100 100 100 unknown unknown+unknown unknown - LayerNormBackward"} {
		if !strings.Contains(squash(out.String()), want) {
			t.Errorf("output lacks %q:\n%s", want, out.String())
		}
	}
	if strings.Contains(out.String(), "gemm") {
		t.Errorf("output lists a kernel -grep excludes:\n%s", out.String())
	}
}

func TestKernelConfigTiming(t *testing.T) {
	wide := LaunchConfig{Grid: [3]uint32{8, 1, 1}, Block: [3]uint32{128, 1, 1}}
	narrow := LaunchConfig{Grid: [3]uint32{2, 1, 1}, Block: [3]uint32{128, 1, 1}}
	records := []rec{
		{subtype: "kernel", name: "projection", start: 1000, end: 1040, stream: 1, config: &wide},
		{subtype: "kernel", name: "projection", start: 1035, end: 1050, stream: 2, config: &narrow},
		{subtype: "kernel", name: "projection", start: 1070, end: 1080, config: &wide},
		{subtype: "kernel", name: "projection", start: 1090, end: 1110},
	}
	report, err := kernelReport(compareCapture(records, phaseStatus(1000, 2000)), regexp.MustCompile("projection"), compareOptions{phase: -1}, kernelOptions{})
	if err != nil {
		t.Fatal(err)
	}
	kernel := report.Kernels[0]
	want := []KernelConfigTiming{{LaunchConfigCount{wide, 2}, 50, 50}, {LaunchConfigCount{narrow, 1}, 15, 10}}
	if !reflect.DeepEqual(kernel.Configs, want) {
		t.Errorf("configuration timing = %+v, want %+v", kernel.Configs, want)
	}
	if kernel.UnrecordedConfigs != 1 || kernel.UnrecordedConfigSummedNanos != 20 ||
		kernel.UnrecordedConfigExclusiveNanos != 20 || kernel.SummedNanos != 85 || kernel.ExclusiveNanos != 80 {
		t.Errorf("incorrect kernel and unrecorded timing: %+v", kernel)
	}
}
