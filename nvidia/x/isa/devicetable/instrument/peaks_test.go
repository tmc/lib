package instrument

import (
	"encoding/json"
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/diag/obsmodel"
	"github.com/tmc/lib/nvidia/x/tile/tcgen05"
)

func TestPeakKernels(t *testing.T) {
	fma := peakFMA()
	if got := strings.Count(fma, "fma.rn.f32"); got != fmaChains*peakUnroll {
		t.Fatalf("FP32 loop contains %d FMA instructions", got)
	}
	loopEnd := strings.Index(fma, "out[")
	if loopEnd < 0 || strings.Contains(fma[:loopEnd], "ld.global") ||
		strings.Contains(fma[:loopEnd], "st.global") {
		t.Fatal("FP32 inner loop accesses global memory")
	}
	for _, want := range []string{"kind::f16", "0x8200490u", "=0x3f80", "mbarrier.try_wait",
		"tcgen05.commit", "tcgen05.wait::ld", "tcgen05.dealloc"} {
		if !strings.Contains(peakMMA(), want) {
			t.Errorf("BF16 source lacks %q", want)
		}
	}
	if got := peakFLOPs(4, 8, false); got != 262144 {
		t.Errorf("FP32 FLOPs = %d", got)
	}
	desc, err := tcgen05.DecodeInstDesc(tcgen05.KindF16, 0x8200490)
	if err != nil || desc.M != mmaM || desc.N != mmaN || desc.K != mmaK ||
		desc.AType != tcgen05.ElemBF16 || desc.BType != tcgen05.ElemBF16 || desc.DType != tcgen05.ElemF32 || desc.Sparse {
		t.Fatalf("wrong dense BF16 descriptor: %+v, %v", desc, err)
	}
	if got := peakFLOPs(4, 8, true); got != 16777216 {
		t.Errorf("BF16 FLOPs = %d", got)
	}
}

func TestPeakReceipt(t *testing.T) {
	m := PeakFLOPSMeasurement{Min: 10, Median: 20, Max: 30, Samples: []float64{30, 10, 20}, Grid: 152, Block: 256, Iters: 8}
	bf := m
	m.FLOPsPerLaunch = peakFLOPs(m.Grid, m.Iters, false)
	bf.FLOPsPerLaunch = peakFLOPs(bf.Grid, bf.Iters, true)
	bf.M, bf.N, bf.K, bf.Opcode = 128, 128, 16, "tcgen05.mma"
	r := PeakFLOPSReceipt{Schema: peakSchema, DeviceName: "NVIDIA GB300", Arch: "sm_103a",
		SMCount: 152, DriverVersion: "580.00", CUDAVersion: "13.5", NVCCVersion: "13.5", GitRev: "fixture",
		FP32: m, BF16: bf}
	raw, err := json.Marshal(r)
	if err != nil {
		t.Fatal(err)
	}
	var decoded PeakFLOPSReceipt
	if err := json.Unmarshal([]byte(`{}`), &decoded); err == nil {
		t.Fatal("accepted missing provenance")
	}
	if err := json.Unmarshal(raw, &decoded); err != nil {
		t.Fatal(err)
	}
	c, err := decoded.ToDeviceCeiling()
	if err != nil {
		t.Fatal(err)
	}
	if c.PeakTFLOPS != 20 || c.PeakMemoryGBps != 7545 || c.ComputeProvenance != obsmodel.Measured ||
		c.PrecisionPeaks[obsmodel.BF16Tensor].PeakTFLOPS != 20 {
		t.Fatalf("unexpected ceiling: %+v", c)
	}
	for _, tt := range []struct {
		name string
		edit func(*PeakFLOPSReceipt)
	}{
		{"arch", func(r *PeakFLOPSReceipt) { r.Arch = "" }},
		{"driver", func(r *PeakFLOPSReceipt) { r.DriverVersion = " " }},
		{"zero", func(r *PeakFLOPSReceipt) { r.FP32.Samples = []float64{0} }},
		{"negative", func(r *PeakFLOPSReceipt) { r.FP32.Samples = []float64{-1} }},
		{"nan", func(r *PeakFLOPSReceipt) { r.FP32.Samples = []float64{math.NaN()} }},
		{"inf", func(r *PeakFLOPSReceipt) { r.FP32.Samples = []float64{math.Inf(1)} }},
		{"flops", func(r *PeakFLOPSReceipt) { r.BF16.FLOPsPerLaunch++ }},
	} {
		t.Run(tt.name, func(t *testing.T) {
			bad := r
			tt.edit(&bad)
			if _, err := json.Marshal(bad); err == nil {
				t.Fatal("accepted invalid receipt")
			}
		})
	}
}
