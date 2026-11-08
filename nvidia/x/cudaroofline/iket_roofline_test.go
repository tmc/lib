package cudaroofline_test

import (
	"bytes"
	"fmt"
	"log"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaprofile"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
	"github.com/tmc/lib/nvidia/x/cudaroofline"
)

func sampleIKETTraceForRoofline(t *testing.T) *iket.Trace {
	t.Helper()
	tr := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: 8},
		Events: []cudaprofile.Event{
			// serve_DecodeAttention: 2 invocations, 5,000 ns each -> 10,000 ns total
			{Start: 1000, End: 6000, SM: 0, Block: 0, Warp: 0, ID: 1},
			{Start: 7000, End: 12000, SM: 0, Block: 0, Warp: 0, ID: 1},
			// train_Forward: 2 invocations, 14,000 ns each -> 28,000 ns total
			{Start: 1000, End: 15000, SM: 0, Block: 1, Warp: 0, ID: 2},
			{Start: 16000, End: 30000, SM: 0, Block: 1, Warp: 0, ID: 2},
			// train_step_done: marker only (zero duration)
			{Start: 30000, End: 30000, SM: 0, Block: 1, Warp: 0, ID: 3},
		},
	}
	names := map[uint16]string{
		1: "serve_DecodeAttention",
		2: "train_Forward",
		3: "train_step_done",
	}
	it, err := iket.FromSpanTrace(tr, "cudamega_partitioned_tri_worker_iket", [3]int{2, 1, 1}, [3]int{64, 1, 1}, names)
	if err != nil {
		t.Fatalf("FromSpanTrace: %v", err)
	}
	return it
}

func TestEvaluateIKETTrace(t *testing.T) {
	trace := sampleIKETTraceForRoofline(t)

	// Per-invocation work:
	// serve_DecodeAttention: 2 invocations * (2,000,000 FLOPs, 1,000,000 B) = 4,000,000 FLOPs, 2,000,000 B over 10,000 ns
	//   -> Intensity = 2.0 FLOP/B, AttainedGBps = 200.0 GB/s
	//   -> On sm_121a DeviceResident (239.6 GB/s): 83.5% efficiency -> ClassMemoryBound
	//   -> On sm_121a HostPageTableResident (162.4 GB/s): 123.2% efficiency -> ClassAboveCeiling
	// train_Forward: total work (PerInvocation: false) = 1,000,000,000 FLOPs, 1,000,000 B over 28,000 ns
	//   -> Intensity = 1000.0 FLOP/B, AttainedTFLOPS = 35.71 TFLOPS
	//   -> On sm_121a (40.0 TFLOPS): 89.3% efficiency -> ClassComputeBound
	work := map[string]cudaroofline.RegionWork{
		"serve_DecodeAttention": {
			FLOPs:         2_000_000,
			Bytes:         1_000_000,
			PerInvocation: true,
		},
		"train_Forward": {
			FLOPs:         1_000_000_000,
			Bytes:         1_000_000,
			PerInvocation: false,
		},
	}

	for _, tc := range []struct {
		name           string
		residency      cudaroofline.Residency
		wantServeClass string
		wantTrainClass string
	}{
		{
			name:           "sm_121a_device_resident",
			residency:      cudaroofline.DeviceResident,
			wantServeClass: cudaroofline.ClassMemoryBound,
			wantTrainClass: cudaroofline.ClassComputeBound,
		},
		{
			name:           "sm_121a_host_page_table_resident",
			residency:      cudaroofline.HostPageTableResident,
			wantServeClass: cudaroofline.ClassAboveCeiling,
			wantTrainClass: cudaroofline.ClassComputeBound,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			model, err := cudaroofline.NewModel("sm_121a", tc.residency)
			if err != nil {
				t.Fatalf("NewModel: %v", err)
			}
			pts, err := model.EvaluateIKETTrace(trace, work)
			if err != nil {
				t.Fatalf("EvaluateIKETTrace: %v", err)
			}
			if len(pts) != 2 {
				t.Fatalf("len(pts) = %d, want 2", len(pts))
			}

			// Deterministic lexicographic order: serve_DecodeAttention then train_Forward.
			servePt := pts[0]
			if servePt.Summary.Name != "serve_DecodeAttention" {
				t.Fatalf("pts[0].Summary.Name = %q, want serve_DecodeAttention", servePt.Summary.Name)
			}
			if servePt.TotalFLOPs != 4_000_000 || servePt.TotalBytes != 2_000_000 {
				t.Errorf("serve totals = (%d FLOPs, %d B), want (4000000, 2000000)", servePt.TotalFLOPs, servePt.TotalBytes)
			}
			if servePt.Point.Classification != tc.wantServeClass {
				t.Errorf("serve Classification = %q, want %q (eff=%.3f)", servePt.Point.Classification, tc.wantServeClass, servePt.Point.Efficiency)
			}

			trainPt := pts[1]
			if trainPt.Summary.Name != "train_Forward" {
				t.Fatalf("pts[1].Summary.Name = %q, want train_Forward", trainPt.Summary.Name)
			}
			if trainPt.TotalFLOPs != 1_000_000_000 || trainPt.TotalBytes != 1_000_000 {
				t.Errorf("train totals = (%d FLOPs, %d B), want (1000000000, 1000000)", trainPt.TotalFLOPs, trainPt.TotalBytes)
			}
			if trainPt.Point.Classification != tc.wantTrainClass {
				t.Errorf("train Classification = %q, want %q (eff=%.3f)", trainPt.Point.Classification, tc.wantTrainClass, trainPt.Point.Efficiency)
			}

			kpts := cudaroofline.KernelPoints(pts)
			if len(kpts) != 2 || kpts[0].Name != "serve_DecodeAttention" || kpts[1].Name != "train_Forward" {
				t.Fatalf("KernelPoints = %+v", kpts)
			}

			var svg bytes.Buffer
			if err := model.RenderSVG(&svg, kpts); err != nil {
				t.Fatalf("RenderSVG: %v", err)
			}
			out := svg.String()
			for _, wantSub := range []string{"<svg", "serve_DecodeAttention", "train_Forward"} {
				if !strings.Contains(out, wantSub) {
					t.Errorf("RenderSVG output missing %q", wantSub)
				}
			}
		})
	}
}

func TestEvaluateIKETTraceErrors(t *testing.T) {
	trace := sampleIKETTraceForRoofline(t)
	model, err := cudaroofline.NewModel("sm_121a", cudaroofline.DeviceResident)
	if err != nil {
		t.Fatal(err)
	}
	validWork := map[string]cudaroofline.RegionWork{
		"train_Forward": {FLOPs: 1000, Bytes: 100},
	}

	var nilModel *cudaroofline.Model
	if _, err := nilModel.EvaluateIKETTrace(trace, validWork); err == nil {
		t.Error("nil model accepted")
	}
	if _, err := model.EvaluateIKETTrace(nil, validWork); err == nil {
		t.Error("nil trace accepted")
	}
	badTrace := &iket.Trace{
		StringTable: []string{""},
	}
	if _, err := model.EvaluateIKETTrace(badTrace, validWork); err == nil {
		t.Error("invalid trace accepted")
	}
	if _, err := model.EvaluateIKETTrace(trace, nil); err == nil {
		t.Error("empty work map accepted")
	}
	if _, err := model.EvaluateIKETTrace(trace, map[string]cudaroofline.RegionWork{
		"nonexistent_region": {FLOPs: 1000, Bytes: 100},
	}); err == nil || !strings.Contains(err.Error(), "no matching IKET regions") {
		t.Errorf("unmatched work map err = %v, want no matching IKET regions", err)
	}
	if _, err := model.EvaluateIKETTrace(trace, map[string]cudaroofline.RegionWork{
		"train_step_done": {FLOPs: 1000, Bytes: 100},
	}); err == nil || !strings.Contains(err.Error(), "zero total duration") {
		t.Errorf("marker-only region err = %v, want zero total duration", err)
	}
}

func ExampleModel_EvaluateIKETTrace() {
	tr := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: 4},
		Events: []cudaprofile.Event{
			{Start: 1000, End: 6000, Block: 0, Warp: 0, ID: 1},
			{Start: 7000, End: 12000, Block: 0, Warp: 0, ID: 1},
			{Start: 1000, End: 29000, Block: 1, Warp: 0, ID: 2},
		},
	}
	names := map[uint16]string{
		1: "serve_DecodeAttention",
		2: "train_Forward",
	}
	it, err := iket.FromSpanTrace(tr, "megakernel_iket", [3]int{2, 1, 1}, [3]int{64, 1, 1}, names)
	if err != nil {
		log.Fatal(err)
	}

	model, err := cudaroofline.NewModel("sm_121a", cudaroofline.DeviceResident)
	if err != nil {
		log.Fatal(err)
	}

	pts, err := model.EvaluateIKETTrace(it, map[string]cudaroofline.RegionWork{
		"serve_DecodeAttention": {FLOPs: 2_000_000, Bytes: 1_000_000, PerInvocation: true},
		"train_Forward":         {FLOPs: 1_000_000_000, Bytes: 1_000_000},
	})
	if err != nil {
		log.Fatal(err)
	}

	for _, p := range pts {
		fmt.Printf("%s: ranges=%d %s (%.1f%% of %s ceiling)\n",
			p.Summary.Name, p.Summary.Ranges, p.Point.Classification, p.Point.Efficiency*100, p.Point.LimitingAxis)
	}

	// Output:
	// serve_DecodeAttention: ranges=2 memory_bound (83.5% of memory ceiling)
	// train_Forward: ranges=1 compute_bound (89.3% of compute ceiling)
}
