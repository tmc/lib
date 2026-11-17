package ikettrace_test

import (
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/timing"
	iket "github.com/tmc/lib/nvidia/x/obs/iket/ikettrace"
)

func makeJitterTrace(t *testing.T, graphMode bool, spans map[string][]uint64) *iket.Trace {
	t.Helper()
	names := make([]string, 0, len(spans))
	for name := range spans {
		names = append(names, name)
	}
	slices.Sort(names)

	var ranges []iket.Range
	var curTs uint64 = 1_000
	for idx, name := range names {
		for _, dur := range spans[name] {
			ranges = append(ranges, iket.Range{
				RangeID:        len(ranges),
				RangeNameIdx:   idx,
				RangeType:      iket.RangeStartEnd,
				StartTs:        curTs,
				EndTs:          curTs + dur,
				InternalEvents: []iket.InternalEvent{},
				WarpLocIdxs:    []int{0},
			})
			curTs += dur + 100
		}
	}
	launch := iket.Launch{
		ContextID:     1,
		GridID:        1,
		KernelName:    "decode_step",
		GridDimX:      1,
		GridDimY:      1,
		GridDimZ:      1,
		BlockDimX:     128,
		BlockDimY:     1,
		BlockDimZ:     1,
		Ranges:        ranges,
		Markers:       []iket.Marker{},
		WarpLifetimes: []iket.WarpLifetime{},
	}
	it := &iket.Trace{
		StringTable:   names,
		LocationTable: []iket.Location{{CTAID: [3]int{0, 0, 0}, WarpID: 0}},
	}
	if graphMode {
		it.GraphLaunches = map[string][]iket.Launch{
			"graph_exec_1:0": {launch},
		}
	} else {
		it.Launches = []iket.Launch{launch}
	}
	return it
}

func TestCompareReplayJitterABBA(t *testing.T) {
	sched := timing.ABBASchedule(2)
	wantSched := []string{"A", "B", "B", "A", "A", "B", "B", "A"}
	if !slices.Equal(sched, wantSched) {
		t.Fatalf("pairedtiming.ABBASchedule(2) = %v, want %v", sched, wantSched)
	}

	// Non-ABBA schedules (AABB and ABAB) must be rejected.
	traceOK := makeJitterTrace(t, true, map[string][]uint64{"qkv_gemm": {100}})
	for _, badArms := range [][]string{
		{"A", "B"},
		{"A", "A", "B", "B"},
		{"A", "B", "A", "B"},
		{"B", "A", "A", "B"},
	} {
		steps := make([]iket.ABBAStep, len(badArms))
		for i, arm := range badArms {
			steps[i] = iket.ABBAStep{Trial: i, Arm: arm, Trace: traceOK}
		}
		if _, err := iket.CompareReplayJitterABBA(steps); err == nil {
			t.Fatalf("iket.CompareReplayJitterABBA(%v) succeeded, want non-ABBA schedule error", badArms)
		}
	}

	// Nil trace in an otherwise valid ABBA schedule must be rejected.
	nilTraceSteps := []iket.ABBAStep{
		{Trial: 0, Arm: "A", Trace: traceOK},
		{Trial: 1, Arm: "B", Trace: nil},
		{Trial: 2, Arm: "B", Trace: traceOK},
		{Trial: 3, Arm: "A", Trace: traceOK},
	}
	if _, err := iket.CompareReplayJitterABBA(nilTraceSteps); err == nil || !strings.Contains(err.Error(), "nil") {
		t.Fatalf("iket.CompareReplayJitterABBA(nil trace) = %v, want nil trace error", err)
	}

	// 4 ABBA quartets = 16 steps (8 arm A graph replays, 8 arm B eager launches).
	// Arm A durations (sorted): [98, 99, 100, 100, 100, 100, 101, 102]
	//   -> MedianANs = 100, Q25 = 99.75, Q75 = 100.25, IQRANs = 0.5
	// Arm B durations (sorted): [110, 120, 130, 140, 150, 160, 170, 180]
	//   -> MedianBNs = 145, Q25 = 127.5, Q75 = 162.5, IQRBNs = 35.0
	// Every paired comparison (A_k vs B_k) across all 8 pairs has A_k < B_k:
	//   -> SignWinsA = 8, SignWinsB = 0, SignTies = 0, SignTestPValue = 2 / 256 = 0.0078125.
	dursA := []uint64{100, 98, 101, 100, 99, 102, 100, 100}
	dursB := []uint64{120, 170, 110, 180, 140, 150, 130, 160}

	fullSched := timing.ABBASchedule(4)
	steps := make([]iket.ABBAStep, len(fullSched))
	var idxA, idxB int
	for i, arm := range fullSched {
		if arm == "A" {
			steps[i] = iket.ABBAStep{
				Trial: i,
				Arm:   "A",
				Trace: makeJitterTrace(t, true, map[string][]uint64{
					"qkv_gemm": {dursA[idxA]},
					"rope":     {50},
				}),
			}
			idxA++
		} else {
			steps[i] = iket.ABBAStep{
				Trial: i,
				Arm:   "B",
				Trace: makeJitterTrace(t, false, map[string][]uint64{
					"qkv_gemm": {dursB[idxB]},
					"rope":     {50},
				}),
			}
			idxB++
		}
	}

	rep, err := iket.CompareReplayJitterABBA(steps)
	if err != nil {
		t.Fatalf("CompareReplayJitterABBA: %v", err)
	}
	if rep.Pairs != 8 {
		t.Fatalf("rep.Pairs = %d, want 8", rep.Pairs)
	}
	if len(rep.Regions) != 2 {
		t.Fatalf("len(rep.Regions) = %d, want 2", len(rep.Regions))
	}

	qkv := rep.Regions[0]
	if qkv.Region != "qkv_gemm" {
		t.Fatalf("rep.Regions[0].Region = %q, want qkv_gemm", qkv.Region)
	}
	if qkv.CountA != 8 || qkv.CountB != 8 {
		t.Fatalf("qkv counts = (%d, %d), want (8, 8)", qkv.CountA, qkv.CountB)
	}
	if math.Abs(qkv.MedianANs-100.0) > 1e-9 || math.Abs(qkv.IQRANs-0.5) > 1e-9 {
		t.Fatalf("qkv arm A (median, IQR) = (%v, %v), want (100, 0.5)", qkv.MedianANs, qkv.IQRANs)
	}
	if math.Abs(qkv.MedianBNs-145.0) > 1e-9 || math.Abs(qkv.IQRBNs-35.0) > 1e-9 {
		t.Fatalf("qkv arm B (median, IQR) = (%v, %v), want (145, 35)", qkv.MedianBNs, qkv.IQRBNs)
	}
	if math.Abs(qkv.MedianDeltaNs-(-45.0)) > 1e-9 {
		t.Fatalf("qkv MedianDeltaNs = %v, want -45", qkv.MedianDeltaNs)
	}
	if math.Abs(qkv.IQRRatio-(0.5/35.0)) > 1e-9 {
		t.Fatalf("qkv IQRRatio = %v, want %v", qkv.IQRRatio, 0.5/35.0)
	}
	if qkv.SignWinsA != 8 || qkv.SignWinsB != 0 || qkv.SignTies != 0 {
		t.Fatalf("qkv sign counts = (winsA=%d, winsB=%d, ties=%d), want (8, 0, 0)",
			qkv.SignWinsA, qkv.SignWinsB, qkv.SignTies)
	}
	wantP := 2.0 / 256.0
	if math.Abs(qkv.SignTestPValue-wantP) > 1e-12 {
		t.Fatalf("qkv SignTestPValue = %v, want %v", qkv.SignTestPValue, wantP)
	}

	rope := rep.Regions[1]
	if rope.Region != "rope" || rope.SignWinsA != 0 || rope.SignWinsB != 0 || rope.SignTies != 8 || rope.SignTestPValue != 1.0 {
		t.Fatalf("rope stats = %+v, want all 8 ties with p=1.0", rope)
	}
}

func ExampleCompareReplayJitterABBA() {
	sched := timing.ABBASchedule(2)
	dursA := []uint64{100, 100, 100, 100}
	dursB := []uint64{140, 160, 150, 170}

	makeTrace := func(dur uint64) *iket.Trace {
		return &iket.Trace{
			StringTable:   []string{"attn_op"},
			LocationTable: []iket.Location{{WarpID: 0}},
			Launches: []iket.Launch{{
				ContextID:  1,
				GridID:     1,
				KernelName: "decode",
				GridDimX:   1,
				GridDimY:   1,
				GridDimZ:   1,
				BlockDimX:  128,
				BlockDimY:  1,
				BlockDimZ:  1,
				Ranges: []iket.Range{{
					RangeID:        0,
					RangeNameIdx:   0,
					RangeType:      iket.RangeStartEnd,
					StartTs:        1000,
					EndTs:          1000 + dur,
					InternalEvents: []iket.InternalEvent{},
					WarpLocIdxs:    []int{0},
				}},
			}},
		}
	}

	steps := make([]iket.ABBAStep, len(sched))
	var ia, ib int
	for i, arm := range sched {
		if arm == "A" {
			steps[i] = iket.ABBAStep{Trial: i, Arm: arm, Trace: makeTrace(dursA[ia])}
			ia++
		} else {
			steps[i] = iket.ABBAStep{Trial: i, Arm: arm, Trace: makeTrace(dursB[ib])}
			ib++
		}
	}

	rep, err := iket.CompareReplayJitterABBA(steps)
	if err != nil {
		panic(err)
	}
	r := rep.Regions[0]
	fmt.Printf("region=%s pairs=%d medA=%.0fns iqrA=%.0fns medB=%.0fns iqrB=%.0fns winsA=%d winsB=%d p=%.4f\n",
		r.Region, rep.Pairs, r.MedianANs, r.IQRANs, r.MedianBNs, r.IQRBNs, r.SignWinsA, r.SignWinsB, r.SignTestPValue)
	// Output:
	// region=attn_op pairs=4 medA=100ns iqrA=0ns medB=155ns iqrB=15ns winsA=4 winsB=0 p=0.1250
}
