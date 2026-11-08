package iket_test

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaprofile"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

func TestCalibrateTrace(t *testing.T) {
	tests := []struct {
		name    string
		cal     iket.ClockCalibration
		inTs    uint64
		wantTs  uint64
		wantErr bool
	}{
		{
			name:   "identity zero scale",
			cal:    iket.ClockCalibration{Rank: 0},
			inTs:   1500,
			wantTs: 1500,
		},
		{
			name: "affine offset and scale",
			cal: iket.ClockCalibration{
				Rank:         1,
				HostBaseNs:   10_000,
				DeviceBaseNs: 1_000,
				Scale:        1.5,
			},
			inTs:   1_200,
			wantTs: 10_300,
		},
		{
			name: "device before base without underflow",
			cal: iket.ClockCalibration{
				Rank:         0,
				HostBaseNs:   5_000,
				DeviceBaseNs: 2_000,
				Scale:        1.0,
			},
			inTs:   1_500,
			wantTs: 4_500,
		},
		{
			name: "device before base clamped to zero on underflow",
			cal: iket.ClockCalibration{
				Rank:         0,
				HostBaseNs:   100,
				DeviceBaseNs: 2_000,
				Scale:        1.0,
			},
			inTs:   500,
			wantTs: 0,
		},
		{
			name:    "negative rank error",
			cal:     iket.ClockCalibration{Rank: -1},
			wantErr: true,
		},
		{
			name:    "negative scale error",
			cal:     iket.ClockCalibration{Rank: 0, Scale: -0.5},
			wantErr: true,
		},
		{
			name:    "nan scale error",
			cal:     iket.ClockCalibration{Rank: 0, Scale: math.NaN()},
			wantErr: true,
		},
		{
			name:    "inf scale error",
			cal:     iket.ClockCalibration{Rank: 0, Scale: math.Inf(1)},
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := tc.cal.Validate()
			if tc.wantErr {
				if err == nil {
					t.Fatalf("Validate(%+v) = nil, want error", tc.cal)
				}
				return
			}
			if err != nil {
				t.Fatalf("Validate(%+v): %v", tc.cal, err)
			}
			got := tc.cal.MapTimestamp(tc.inTs)
			if got != tc.wantTs {
				t.Fatalf("MapTimestamp(%d) = %d, want %d", tc.inTs, got, tc.wantTs)
			}
		})
	}

	raw := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: 4},
		Events: []cudaprofile.Event{
			{Start: 1000, End: 1200, SM: 0, Block: 0, Warp: 0, ID: 1},
			{Start: 1250, End: 1250, SM: 0, Block: 0, Warp: 0, ID: 2},
		},
	}
	it, err := iket.FromSpanTrace(raw, "megakernel", [3]int{1, 1, 1}, [3]int{128, 1, 1}, map[uint16]string{
		1: "dma_load",
		2: "doorbell",
	})
	if err != nil {
		t.Fatalf("FromSpanTrace: %v", err)
	}
	it.Launches[0].Ranges[0].InternalEvents = []iket.InternalEvent{
		{Timestamp: 1100, EventID: 1},
	}
	if err := it.AppendGraphSpanTrace(7, raw, "graph_node", [3]int{1, 1, 1}, [3]int{128, 1, 1}, map[uint16]string{
		1: "dma_load",
		2: "doorbell",
	}); err != nil {
		t.Fatalf("AppendGraphSpanTrace: %v", err)
	}

	cal := iket.ClockCalibration{
		Rank:         0,
		HostBaseNs:   1_000_000,
		DeviceBaseNs: 1000,
		Scale:        2.0,
	}
	calibrated, err := iket.CalibrateTrace(it, cal)
	if err != nil {
		t.Fatalf("CalibrateTrace: %v", err)
	}
	// Ensure original trace was not mutated.
	if it.Launches[0].Ranges[0].StartTs != 1000 {
		t.Fatalf("original trace mutated: StartTs = %d", it.Launches[0].Ranges[0].StartTs)
	}
	gotRange := calibrated.Launches[0].Ranges[0]
	if gotRange.StartTs != 1_000_000 || gotRange.EndTs != 1_000_400 {
		t.Fatalf("calibrated range = [%d, %d], want [1000000, 1000400]", gotRange.StartTs, gotRange.EndTs)
	}
	gotMarker := calibrated.Launches[0].Markers[0]
	if gotMarker.Timestamp != 1_000_500 {
		t.Fatalf("calibrated marker timestamp = %d, want 1000500", gotMarker.Timestamp)
	}
	gotWL := calibrated.Launches[0].WarpLifetimes[0]
	if gotWL.StartTs != 1_000_000 || gotWL.EndTs != 1_000_500 {
		t.Fatalf("calibrated warpLifetime = [%d, %d], want [1000000, 1000500]", gotWL.StartTs, gotWL.EndTs)
	}
	gotIE := calibrated.Launches[0].Ranges[0].InternalEvents[0]
	if gotIE.Timestamp != 1_000_200 {
		t.Fatalf("calibrated internalEvent timestamp = %d, want 1000200", gotIE.Timestamp)
	}
	gotGraphRange := calibrated.GraphLaunches["graph_exec_7:0"][0].Ranges[0]
	if gotGraphRange.StartTs != 1_000_000 || gotGraphRange.EndTs != 1_000_400 {
		t.Fatalf("calibrated graph range = [%d, %d], want [1000000, 1000400]", gotGraphRange.StartTs, gotGraphRange.EndTs)
	}
}

func TestMergeMultiRankTraces(t *testing.T) {
	// Rank 0 device clock starts around 10_000, Rank 1 device clock has +50_000 skew.
	t0 := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: 4},
		Events: []cudaprofile.Event{
			{Start: 10_100, End: 10_300, SM: 0, Block: 0, Warp: 0, ID: 1},
		},
	}
	t1 := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: 4},
		Events: []cudaprofile.Event{
			{Start: 60_350, End: 60_500, SM: 0, Block: 0, Warp: 0, ID: 1},
		},
	}
	it0, err := iket.FromSpanTrace(t0, "gin_allreduce", [3]int{1, 1, 1}, [3]int{128, 1, 1}, map[uint16]string{1: "gin_put"})
	if err != nil {
		t.Fatalf("rank 0 FromSpanTrace: %v", err)
	}
	it1, err := iket.FromSpanTrace(t1, "gin_allreduce", [3]int{1, 1, 1}, [3]int{128, 1, 1}, map[uint16]string{1: "gin_wait"})
	if err != nil {
		t.Fatalf("rank 1 FromSpanTrace: %v", err)
	}

	merged, err := iket.MergeMultiRankTraces(
		map[int]*iket.Trace{
			1: it1,
			0: it0,
		},
		map[int]iket.ClockCalibration{
			0: {Rank: 0, HostBaseNs: 1_000_000, DeviceBaseNs: 10_000, Scale: 1.0},
			1: {Rank: 1, HostBaseNs: 1_000_000, DeviceBaseNs: 60_000, Scale: 1.0},
		},
	)
	if err != nil {
		t.Fatalf("MergeMultiRankTraces: %v", err)
	}
	if err := merged.Validate(); err != nil {
		t.Fatalf("merged.Validate: %v", err)
	}
	if len(merged.Launches) != 2 {
		t.Fatalf("len(merged.Launches) = %d, want 2", len(merged.Launches))
	}
	r0 := merged.Launches[0].Ranges[0]
	r1 := merged.Launches[1].Ranges[0]
	if r0.StartTs != 1_000_100 || r0.EndTs != 1_000_300 {
		t.Fatalf("rank 0 calibrated range = [%d, %d], want [1000100, 1000300]", r0.StartTs, r0.EndTs)
	}
	if r1.StartTs != 1_000_350 || r1.EndTs != 1_000_500 {
		t.Fatalf("rank 1 calibrated range = [%d, %d], want [1000350, 1000500]", r1.StartTs, r1.EndTs)
	}
	// Regression test (P2): rank 0 at blockZ=1 and rank 1 at blockZ=0 must
	// merge to two distinct locations without BlockZ aliasing.
	z0 := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: 4},
		Events: []cudaprofile.Event{
			{Start: 1000, End: 1200, SM: 0, Block: 1, Warp: 0, ID: 1}, // grid [1,1,2] -> blockZ=1
		},
	}
	z1 := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: 4},
		Events: []cudaprofile.Event{
			{Start: 1000, End: 1200, SM: 0, Block: 0, Warp: 0, ID: 1}, // grid [1,1,2] -> blockZ=0
		},
	}
	iz0, err := iket.FromSpanTrace(z0, "grid3d", [3]int{1, 1, 2}, [3]int{128, 1, 1}, map[uint16]string{1: "op"})
	if err != nil {
		t.Fatal(err)
	}
	iz1, err := iket.FromSpanTrace(z1, "grid3d", [3]int{1, 1, 2}, [3]int{128, 1, 1}, map[uint16]string{1: "op"})
	if err != nil {
		t.Fatal(err)
	}
	merged3D, err := iket.MergeMultiRankTraces(
		map[int]*iket.Trace{0: iz0, 1: iz1},
		nil,
	)
	if err != nil {
		t.Fatal(err)
	}
	if len(merged3D.LocationTable) != 2 {
		t.Fatalf("len(merged3D.LocationTable) = %d, want 2 distinct locations (got %+v)", len(merged3D.LocationTable), merged3D.LocationTable)
	}
	if merged3D.LocationTable[0].Rank != 0 || merged3D.LocationTable[0].CTAID[2] != 1 {
		t.Fatalf("merged3D.LocationTable[0] = %+v, want Rank=0 CTAID[2]=1", merged3D.LocationTable[0])
	}
	if merged3D.LocationTable[1].Rank != 1 || merged3D.LocationTable[1].CTAID[2] != 0 {
		t.Fatalf("merged3D.LocationTable[1] = %+v, want Rank=1 CTAID[2]=0", merged3D.LocationTable[1])
	}
	loc0 := merged.LocationTable[r0.PrimaryLocIdx()]
	loc1 := merged.LocationTable[r1.PrimaryLocIdx()]
	if loc0.Rank != 0 || loc1.Rank != 1 {
		t.Fatalf("locations Rank = (%d, %d), want (0, 1)", loc0.Rank, loc1.Rank)
	}
	if loc0.CTAID[2] != 0 || loc1.CTAID[2] != 0 {
		t.Fatalf("locations CTAID[2] = (%d, %d), want (0, 0) unmodified", loc0.CTAID[2], loc1.CTAID[2])
	}
}

func TestWritePerfettoFlowJSON(t *testing.T) {
	raw := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: 8},
		Events: []cudaprofile.Event{
			{Start: 1000, End: 1400, SM: 0, Block: 0, Warp: 0, ID: 1},
			{Start: 1450, End: 1450, SM: 0, Block: 0, Warp: 0, ID: 3},
			{Start: 1500, End: 1900, SM: 0, Block: 0, Warp: 0, ID: 2},
		},
	}
	it, err := iket.FromSpanTrace(raw, "persistent_gemm", [3]int{1, 1, 1}, [3]int{128, 1, 1}, map[uint16]string{
		1: "tma_load",
		2: "mma_compute",
		3: "barrier_arrive",
	})
	if err != nil {
		t.Fatalf("FromSpanTrace: %v", err)
	}
	it.Launches[0].Ranges[0].PayloadType = iket.PayloadI64
	it.Launches[0].Ranges[0].PayloadVal = iket.Int64Payload(42)

	dag, err := iket.NewDAG("gemm_pipeline")
	if err != nil {
		t.Fatalf("NewDAG: %v", err)
	}
	if err := dag.AddEdge("tma_load", "mma_compute", "smem_ready", "mbarrier"); err != nil {
		t.Fatalf("AddEdge: %v", err)
	}

	var buf bytes.Buffer
	if err := iket.WritePerfettoFlowJSON(&buf, it, dag); err != nil {
		t.Fatalf("WritePerfettoFlowJSON: %v", err)
	}

	var doc struct {
		DisplayTimeUnit string `json:"displayTimeUnit"`
		TraceEvents     []struct {
			Ph   string         `json:"ph"`
			Bp   string         `json:"bp"`
			S    string         `json:"s"`
			Name string         `json:"name"`
			Cat  string         `json:"cat"`
			ID   uint64         `json:"id"`
			Args map[string]any `json:"args"`
		} `json:"traceEvents"`
	}
	if err := json.Unmarshal(buf.Bytes(), &doc); err != nil {
		t.Fatalf("json.Unmarshal Perfetto flow JSON: %v\nraw:\n%s", err, buf.String())
	}

	var countX, countI, countS, countF int
	var flowStartID, flowEndID uint64
	for _, ev := range doc.TraceEvents {
		switch ev.Ph {
		case "X":
			countX++
		case "i":
			if ev.S == "t" {
				countI++
			}
		case "s":
			if ev.Cat == "iket_flow" {
				countS++
				flowStartID = ev.ID
			}
		case "f":
			if ev.Cat == "iket_flow" && ev.Bp == "e" {
				countF++
				flowEndID = ev.ID
			}
		}
	}
	if countX != 2 {
		t.Fatalf("complete events (ph=X) = %d, want 2", countX)
	}
	if countI != 1 {
		t.Fatalf("instant events (ph=i,s=t) = %d, want 1", countI)
	}
	if countS != 1 || countF != 1 {
		t.Fatalf("flow events (ph=s: %d, ph=f: %d), want (1, 1)", countS, countF)
	}
	if flowStartID == 0 || flowStartID != flowEndID {
		t.Fatalf("flow IDs = (%d, %d), want matching non-zero ID", flowStartID, flowEndID)
	}
}

func ExampleCalibrateTrace() {
	raw := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: 4},
		Events: []cudaprofile.Event{
			{Start: 2_000, End: 2_500, SM: 0, Block: 0, Warp: 0, ID: 1},
		},
	}
	it, err := iket.FromSpanTrace(raw, "megakernel", [3]int{1, 1, 1}, [3]int{128, 1, 1}, map[uint16]string{
		1: "prefetch",
	})
	if err != nil {
		panic(err)
	}
	cal := iket.ClockCalibration{
		Rank:         0,
		HostBaseNs:   100_000,
		DeviceBaseNs: 2_000,
		Scale:        1.0,
	}
	calibrated, err := iket.CalibrateTrace(it, cal)
	if err != nil {
		panic(err)
	}
	r := calibrated.Launches[0].Ranges[0]
	fmt.Printf("%s start=%d end=%d\n", calibrated.StringTable[r.RangeNameIdx], r.StartTs, r.EndTs)
	// Output:
	// prefetch start=100000 end=100500
}
