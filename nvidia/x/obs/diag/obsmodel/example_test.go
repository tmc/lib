package obsmodel_test

import (
	"errors"
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/diag/obsmodel"
	"log"
	"time"
)

func Example_roofline() {
	// ds4 reads its weights from an mmap'd model file, so the bytes travel
	// through host page tables, not device memory.
	model, err := obsmodel.NewModel("sm_121", obsmodel.HostPageTableResident)
	if err != nil {
		log.Fatal(err)
	}

	// Q8_0 matrix-vector launch: 2,000,000 FLOPs over 1,000,000 bytes in
	// 7,000 nanoseconds.
	pt := model.Evaluate("ds4_q8_0_matvec", 2000000, 1000000, 7000)

	fmt.Printf("%s: %.1f TFLOPS, %.1f FLOP/B, %s (%.0f%% efficiency)\n",
		pt.Name, pt.AttainedTFLOPS, pt.Intensity, pt.Classification, pt.Efficiency*100)

	// Output:
	// ds4_q8_0_matvec: 0.3 TFLOPS, 2.0 FLOP/B, memory_bound (88% efficiency)
}

// ExampleModel_Evaluate shows a launch that beats its ceiling. The efficiency
// is reported as it was computed; the verdict is about the ceiling.
func ExampleModel_Evaluate() {
	model := obsmodel.NewModelWithCeiling(obsmodel.Ceiling{
		Architecture:      "sm_121a",
		Residency:         obsmodel.HostPageTableResident,
		PeakTFLOPS:        40.0,
		PeakMemoryGBps:    162.0,
		ComputeProvenance: obsmodel.Unverified,
		MemoryProvenance:  obsmodel.Measured,
	})

	// 1,648,000 bytes in 10,000 nanoseconds: 164.8 GB/s.
	pt := model.Evaluate("ds4_q8_0_matvec", 3296000, 1648000, 10000)

	fmt.Printf("%.1f GB/s, %.1f%% of ceiling, %s\n",
		pt.AttainedGBps, pt.Efficiency*100, pt.Classification)

	// Output:
	// 164.8 GB/s, 101.7% of ceiling, above_ceiling
}

// ExampleLookupCeiling shows the same part reaching different bandwidth on
// different memory paths.
func ExampleLookupCeiling() {
	for _, r := range []obsmodel.Residency{
		obsmodel.DeviceResident,
		obsmodel.HostPageTableResident,
	} {
		c, err := obsmodel.LookupCeiling("sm_121a", r)
		if err != nil {
			log.Fatal(err)
		}
		fmt.Printf("%-16s %.1f GB/s (%s)\n", c.Residency, c.PeakMemoryGBps, c.MemoryProvenance)
	}

	// Output:
	// device           239.6 GB/s (measured)
	// host_page_table  162.4 GB/s (measured)
}

// ExampleLookupDeviceCeiling judges a kernel against the bandwidth measured on
// the product it ran on, named as nvidia-smi reports it, rather than against
// the architecture's datasheet row.
func ExampleLookupDeviceCeiling() {
	c, err := obsmodel.LookupDeviceCeiling("NVIDIA H200", obsmodel.DeviceResident)
	if err != nil {
		panic(err)
	}
	m := obsmodel.NewModelWithCeiling(c)
	// 8,617,984 bytes in 16,608 ns.
	j := m.Judge(obsmodel.Operation{Name: "attention", Bytes: 8617984, Precision: obsmodel.BF16Tensor}, 16608)
	fmt.Printf("%s %s: floor %.0f ns against %.0f GB/s (%s), %s\n", c.Device, c.Architecture, j.FloorNs, c.PeakMemoryGBps, c.MemoryProvenance, j.Verdict)

	_, err = obsmodel.LookupDeviceCeiling("NVIDIA H100 80GB HBM3", obsmodel.DeviceResident)
	fmt.Println(err != nil)
	// Output:
	// NVIDIA H200 sm_90: floor 3145 ns against 2740 GB/s (measured), accepted
	// true
}

func ExampleColdRingPlan() {
	slots, totalBytes, err := obsmodel.ColdRingPlan(16<<20, obsmodel.DefaultMinWorkingSetBytes)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("slots=%d total=%d MiB\n", slots, totalBytes>>20)
	// Output:
	// slots=32 total=512 MiB
}

func ExampleModel_CheckColdBenchmark() {
	c, err := obsmodel.LookupDeviceCeiling("NVIDIA L4", obsmodel.DeviceResident)
	if err != nil {
		log.Fatal(err)
	}
	m := obsmodel.NewModelWithCeiling(c)

	slots, totalBytes, err := obsmodel.ColdRingPlan(16<<20, obsmodel.DefaultMinWorkingSetBytes)
	if err != nil {
		log.Fatal(err)
	}

	// Cold 32-buffer ring rotation on NVIDIA L4: passes self-check.
	cold, err := m.CheckColdBenchmark(obsmodel.ColdCheckInput{
		Name:              "qkv_m16",
		BytesPerIter:      16 << 20,
		FLOPsPerIter:      (16 << 20) * 16,
		Precision:         obsmodel.BF16Tensor,
		DistinctBuffers:   slots,
		WorkingSetBytes:   totalBytes,
		DurationPerIterNs: 83180,
	})
	fmt.Println(cold.Format, "err:", err)

	// Reusing a single 16 MiB buffer stays in L4's 48 MiB L2 at 750 GB/s:
	// rejected by both ErrWarmBufferReuse and ErrAboveCeiling.
	_, warmErr := m.CheckColdBenchmark(obsmodel.ColdCheckInput{
		Name:              "qkv_m16_warm",
		BytesPerIter:      16 << 20,
		DistinctBuffers:   1,
		WorkingSetBytes:   16 << 20,
		DurationPerIterNs: float64(16<<20) / 750.0,
	})
	fmt.Printf("warm reuse: warm=%v above_ceiling=%v\n",
		errors.Is(warmErr, obsmodel.ErrWarmBufferReuse),
		errors.Is(warmErr, obsmodel.ErrAboveCeiling))

	// Output:
	// qkv_m16: 16.78 MB / 83.2 us = 201.7 GB/s (77.1% of 261.6 GB/s ceiling, 32 cold buffers = 536.9 MB) err: <nil>
	// warm reuse: warm=true above_ceiling=true
}

func ExampleModel_EvaluatePrecision() {
	c, err := obsmodel.LookupDeviceCeiling("NVIDIA L4", obsmodel.DeviceResident)
	if err != nil {
		log.Fatal(err)
	}
	m := obsmodel.NewModelWithCeiling(c)
	pt, err := m.EvaluatePrecision("gemm_bf16", obsmodel.BF16Tensor, 137_438_953_472, 100_663_296, 2_021_160)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("%s: %.1f TFLOPS (%s, %.0f%% of %s ceiling)\n",
		pt.Name, pt.AttainedTFLOPS, pt.Classification, pt.Efficiency*100, pt.CeilingProvenance)
	// Output:
	// gemm_bf16: 68.0 TFLOPS (compute_bound, 85% of measured ceiling)
}

func ExampleNewHostModel() {
	// With no record for this host, the model divides by the table's
	// value for the part and says it is nominal.
	m, err := obsmodel.NewHostModel("gpu-host", "NVIDIA GB10", "sm_121", obsmodel.DeviceResident, nil)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(m.Ceiling.PeakMemoryGBps, m.Ceiling.MemoryBasis())

	// A record measured on this host replaces it.
	rec := obsmodel.BandwidthRecord{
		Version: obsmodel.BandwidthRecordVersion,
		Host:    "gpu-host", Device: "NVIDIA GB10", Architecture: "sm_121",
		Residency: obsmodel.DeviceResident, Driver: 13000,
		Commit: "20b2486a8", Date: time.Date(2026, 11, 10, 0, 0, 0, 0, time.UTC),
		Method:   "example record",
		TotalSMs: 48, BufferBytes: 4 << 30, GBps: 231.5,
		Sweep: []obsmodel.BandwidthPoint{
			{SMs: 48, BytesInFlightPerSM: 65536, Runs: 5, MinGBps: 230.9, MedianGBps: 231.5, MaxGBps: 231.8},
		},
	}
	m, err = obsmodel.NewHostModel("gpu-host", "NVIDIA GB10", "sm_121", obsmodel.DeviceResident, []obsmodel.BandwidthRecord{rec})
	if err != nil {
		log.Fatal(err)
	}
	pt := m.Evaluate("stream", 1, 115_750_000, 1_000_000) // 115.75 GB/s
	fmt.Println(m.Ceiling.PeakMemoryGBps, pt.CeilingBasis, pt.Efficiency)
	// Output:
	// 239.6 nominal
	// 231.5 host_measured 0.5
}
