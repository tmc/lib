package ikettrace_test

import (
	"bytes"
	"fmt"
	iket "github.com/tmc/lib/nvidia/x/obs/iket/ikettrace"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestWritePerfettoTrackTree(t *testing.T) {
	docPath := filepath.Join("testdata", "cutlass_doc_example.trace.json")
	f, err := os.Open(docPath)
	if err != nil {
		t.Fatalf("open %s: %v", docPath, err)
	}
	defer f.Close()

	it, err := iket.ParseTrace(f)
	if err != nil {
		t.Fatalf("ParseTrace: %v", err)
	}

	var buf bytes.Buffer
	if err := it.WritePerfetto(&buf); err != nil {
		t.Fatalf("WritePerfetto: %v", err)
	}

	got, err := iket.SummarizePerfettoTrace(bytes.NewReader(buf.Bytes()))
	if err != nil {
		t.Fatalf("SummarizePerfettoTrace: %v", err)
	}

	wantBytes, err := os.ReadFile(filepath.Join("testdata", "cutlass_doc_example.pftrace.txt"))
	if err != nil {
		t.Fatalf("read cutlass_doc_example.pftrace.txt: %v", err)
	}
	want := string(wantBytes)
	if got != want {
		t.Fatalf("Perfetto track tree summary mismatch:\ngot:\n%s\nwant:\n%s", got, want)
	}

	// Multi-range fixture exercising WarpLifeTime, StackedRanges (push/pop),
	// start/end <rangeName>, and Marker with FP32 3.5 and I8 7 payloads.
	multi := &iket.Trace{
		StringTable: []string{"outer_push", "inner_push", "tma_load", "checkpoint_fp32", "checkpoint_i8"},
		LocationTable: []iket.Location{
			{SMID: 2, TPCID: 1, GPCID: 0, CTAID: [3]int{1, 0, 0}, WarpID: 3},
		},
		Launches: []iket.Launch{
			{
				ContextID: 7, GridID: 42, KernelName: "gemm_kernel",
				GridDimX: 2, GridDimY: 1, GridDimZ: 1,
				BlockDimX: 128, BlockDimY: 1, BlockDimZ: 1,
				WarpLifetimes: []iket.WarpLifetime{
					{StartTs: 500, EndTs: 5000, LocIdx: 0},
				},
				Ranges: []iket.Range{
					{
						RangeID: 0, RangeNameIdx: 0, RangeType: iket.RangePushPop,
						StartTs: 1000, EndTs: 3000, WarpLocIdxs: []int{0},
						PayloadType: iket.PayloadI32, PayloadVal: iket.Int64Payload(10),
					},
					{
						RangeID: 1, RangeNameIdx: 1, RangeType: iket.RangePushPop,
						StartTs: 1500, EndTs: 2500, WarpLocIdxs: []int{0},
					},
					{
						RangeID: 2, RangeNameIdx: 2, RangeType: iket.RangeStartEnd,
						StartTs: 3200, EndTs: 4200, WarpLocIdxs: []int{0},
						PayloadType: iket.PayloadFP32, PayloadVal: iket.Float64Payload(3.5),
					},
				},
				Markers: []iket.Marker{
					{
						MarkerNameIdx: 3, Timestamp: 2000, LocIdx: 0,
						PayloadType: iket.PayloadFP32, PayloadVal: iket.Float64Payload(3.5),
					},
					{
						MarkerNameIdx: 4, Timestamp: 2100, LocIdx: 0,
						PayloadType: iket.PayloadI8, PayloadVal: iket.Int64Payload(7),
					},
				},
			},
		},
	}

	var multiBuf bytes.Buffer
	if err := multi.WritePerfetto(&multiBuf); err != nil {
		t.Fatalf("multi.WritePerfetto: %v", err)
	}
	multiSummary, err := iket.SummarizePerfettoTrace(bytes.NewReader(multiBuf.Bytes()))
	if err != nil {
		t.Fatalf("SummarizePerfettoTrace(multi): %v", err)
	}
	for _, wantLine := range []string{
		"launch 0: gemm_kernel (gridId=42)/sm2/CTA (1,0,0)/warp 3/WarpLifeTime\tslice_begin=1 slice_end=1 instant=0 annotations=0",
		"launch 0: gemm_kernel (gridId=42)/sm2/CTA (1,0,0)/warp 3/StackedRanges\tslice_begin=2 slice_end=2 instant=0 annotations=1 [payload=10]",
		"launch 0: gemm_kernel (gridId=42)/sm2/CTA (1,0,0)/warp 3/tma_load\tslice_begin=1 slice_end=1 instant=0 annotations=1 [payload=3.5]",
		"launch 0: gemm_kernel (gridId=42)/sm2/CTA (1,0,0)/warp 3/Marker\tslice_begin=0 slice_end=0 instant=2 annotations=2 [payload=3.5, payload=7]",
	} {
		if !strings.Contains(multiSummary, wantLine) {
			t.Fatalf("multiSummary missing %q:\n%s", wantLine, multiSummary)
		}
	}

	// Mutate "StackedRanges" -> "FlatRanges___" in the protobuf wire bytes (same length: 13 bytes)
	// and verify the summary comparison fails.
	mutatedBytes := bytes.ReplaceAll(multiBuf.Bytes(), []byte("StackedRanges"), []byte("FlatRanges___"))
	if bytes.Equal(mutatedBytes, multiBuf.Bytes()) {
		t.Fatal("mutation did not alter protobuf bytes")
	}
	mutatedSummary, err := iket.SummarizePerfettoTrace(bytes.NewReader(mutatedBytes))
	if err != nil {
		t.Fatalf("SummarizePerfettoTrace(mutated): %v", err)
	}
	if mutatedSummary == multiSummary {
		t.Fatal("mutation check failed: renaming StackedRanges did not change summary")
	}
	if strings.Contains(mutatedSummary, "/StackedRanges\t") {
		t.Fatalf("mutated summary still contains StackedRanges:\n%s", mutatedSummary)
	}

	if dir := os.Getenv("IKET_CUTLASS_FIXTURE_DIR"); dir != "" {
		matches, err := filepath.Glob(filepath.Join(dir, "*.pftrace"))
		if err != nil {
			t.Fatalf("glob %s: %v", dir, err)
		}
		if len(matches) == 0 {
			t.Fatalf("IKET_CUTLASS_FIXTURE_DIR=%q contains no *.pftrace files", dir)
		}
		for _, p := range matches {
			pf, err := os.Open(p)
			if err != nil {
				t.Fatalf("open %s: %v", p, err)
			}
			sum, err := iket.SummarizePerfettoTrace(pf)
			pf.Close()
			if err != nil {
				t.Fatalf("SummarizePerfettoTrace(%s): %v", p, err)
			}
			if strings.TrimSpace(sum) == "" {
				t.Fatalf("SummarizePerfettoTrace(%s) returned empty summary", p)
			}
		}
	}
}

func TestWritePerfettoCUTLASSGB10(t *testing.T) {
	f, err := os.Open(filepath.Join("testdata", "cutlass_gb10.trace.json"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()

	it, err := iket.ParseTrace(f)
	if err != nil {
		t.Fatalf("ParseTrace(cutlass_gb10.trace.json): %v", err)
	}

	var buf bytes.Buffer
	if err := it.WritePerfetto(&buf); err != nil {
		t.Fatalf("WritePerfetto: %v", err)
	}
	got, err := iket.SummarizePerfettoTrace(bytes.NewReader(buf.Bytes()))
	if err != nil {
		t.Fatalf("SummarizePerfettoTrace: %v", err)
	}
	for _, wantSub := range []string{
		"launch 0: kernel_cutlass_gb10_iket_kernel_ptri32gmemalign16_0 (gridId=1)/sm1/CTA (1,0,0)/warp 0/Marker\tslice_begin=0 slice_end=0 instant=4 annotations=4 [payload=1, payload=3.5, payload=4294967296, payload=6.25]",
		"launch 0: kernel_cutlass_gb10_iket_kernel_ptri32gmemalign16_0 (gridId=1)/sm1/CTA (1,0,0)/warp 0/tma_issue\tslice_begin=1 slice_end=1 instant=2 annotations=3 [payload=1, eventId=7, eventId=7]",
		"graph graph_exec_2:0 launch 0: kernel_cutlass_gb10_iket_kernel_ptri32gmemalign16_0 (gridId=0)/sm1/CTA (1,0,0)/warp 0/Marker\tslice_begin=0 slice_end=0 instant=4 annotations=4 [payload=1, payload=3.5, payload=4294967296, payload=6.25]",
	} {
		if !strings.Contains(got, wantSub) {
			t.Fatalf("WritePerfetto(cutlass_gb10.trace.json) summary missing %q:\n%s", wantSub, got)
		}
	}

	wantGB10Summary, err := os.ReadFile(filepath.Join("testdata", "cutlass_gb10.pftrace.txt"))
	if err != nil {
		t.Fatalf("read cutlass_gb10.pftrace.txt: %v", err)
	}
	for _, wantSub := range []string{
		"Root/Grid1/GPC0/TPC0|VSM1/CTA(1, 0, 0)/Warp00/Marker\tslice_begin=0 slice_end=0 instant=4 annotations=8 [payload_type=I32, payload_val=1, payload_type=FP32, payload_val=3.5, payload_type=I64, payload_val=4294967296, payload_type=FP64, payload_val=6.25]",
		"Root/GraphExec2 Launch0/Node0: kernel_cutlass_gb10_iket_kernel_ptri32gmemalign16_0, gridId: 0/GPC0/TPC0|VSM1/CTA(1, 0, 0)/Warp00/StackedRanges\tslice_begin=2 slice_end=2 instant=0 annotations=4",
	} {
		if !strings.Contains(string(wantGB10Summary), wantSub) {
			t.Fatalf("cutlass_gb10.pftrace.txt missing %q:\n%s", wantSub, string(wantGB10Summary))
		}
	}

	if dir := os.Getenv("IKET_CUTLASS_FIXTURE_DIR"); dir != "" {
		matches, err := filepath.Glob(filepath.Join(dir, "*.pftrace"))
		if err != nil {
			t.Fatalf("glob %s: %v", dir, err)
		}
		for _, p := range matches {
			pf, err := os.Open(p)
			if err != nil {
				t.Fatalf("open %s: %v", p, err)
			}
			sum, err := iket.SummarizePerfettoTrace(pf)
			pf.Close()
			if err != nil {
				t.Fatalf("SummarizePerfettoTrace(%s): %v", p, err)
			}
			if strings.Contains(p, "out-cluster") && sum != string(wantGB10Summary) {
				t.Fatalf("SummarizePerfettoTrace(%s) mismatch:\ngot:\n%s\nwant:\n%s", p, sum, string(wantGB10Summary))
			}
		}
	}
}

func ExampleTrace_WritePerfetto() {
	it := &iket.Trace{
		StringTable: []string{"setup", "mainloop", "done"},
		LocationTable: []iket.Location{
			{SMID: 0, CTAID: [3]int{0, 0, 0}, WarpID: 0},
		},
		Launches: []iket.Launch{
			{
				ContextID: 1, GridID: 0, KernelName: "gemm_kernel",
				GridDimX: 1, GridDimY: 1, GridDimZ: 1,
				BlockDimX: 128, BlockDimY: 1, BlockDimZ: 1,
				WarpLifetimes: []iket.WarpLifetime{
					{StartTs: 100, EndTs: 1000, LocIdx: 0},
				},
				Ranges: []iket.Range{
					{
						RangeID: 0, RangeNameIdx: 0, RangeType: iket.RangePushPop,
						StartTs: 200, EndTs: 400, WarpLocIdxs: []int{0},
					},
					{
						RangeID: 1, RangeNameIdx: 1, RangeType: iket.RangeStartEnd,
						StartTs: 450, EndTs: 900, WarpLocIdxs: []int{0},
						PayloadType: iket.PayloadI32, PayloadVal: iket.Int64Payload(4),
					},
				},
				Markers: []iket.Marker{
					{
						MarkerNameIdx: 2, Timestamp: 950, LocIdx: 0,
					},
				},
			},
		},
	}

	var buf bytes.Buffer
	if err := it.WritePerfetto(&buf); err != nil {
		fmt.Println("error:", err)
		return
	}
	summary, err := iket.SummarizePerfettoTrace(&buf)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Print(summary)
	// Output:
	// launch 0: gemm_kernel (gridId=0)	slice_begin=0 slice_end=0 instant=0 annotations=0
	// launch 0: gemm_kernel (gridId=0)/sm0	slice_begin=0 slice_end=0 instant=0 annotations=0
	// launch 0: gemm_kernel (gridId=0)/sm0/CTA (0,0,0)	slice_begin=0 slice_end=0 instant=0 annotations=0
	// launch 0: gemm_kernel (gridId=0)/sm0/CTA (0,0,0)/warp 0	slice_begin=0 slice_end=0 instant=0 annotations=0
	// launch 0: gemm_kernel (gridId=0)/sm0/CTA (0,0,0)/warp 0/Marker	slice_begin=0 slice_end=0 instant=1 annotations=0
	// launch 0: gemm_kernel (gridId=0)/sm0/CTA (0,0,0)/warp 0/StackedRanges	slice_begin=1 slice_end=1 instant=0 annotations=0
	// launch 0: gemm_kernel (gridId=0)/sm0/CTA (0,0,0)/warp 0/WarpLifeTime	slice_begin=1 slice_end=1 instant=0 annotations=0
	// launch 0: gemm_kernel (gridId=0)/sm0/CTA (0,0,0)/warp 0/mainloop	slice_begin=1 slice_end=1 instant=0 annotations=1 [payload=4]
}
