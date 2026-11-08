package iket

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudahostemu"
	"github.com/tmc/lib/nvidia/x/cudaprofile"
)

func TestCheckTraceScoped(t *testing.T) {
	dag, err := NewDAG("scoped_pipe")
	if err != nil {
		t.Fatal(err)
	}
	if err := dag.AddEdge("tma_produce", "mma_consume", "smem_pipe", "mbarrier"); err != nil {
		t.Fatal(err)
	}

	// Warp-specialized trace:
	// - CTA 0: Warp 0 (producer) runs [1000, 1200], Warp 1 (consumer) runs [1250, 1600] (gap +50)
	// - CTA 1: Warp 0 (producer) runs [1100, 1400], Warp 1 (consumer) runs [1300, 1700] (gap -100, violation)
	events := []cudaprofile.Event{
		{Start: 1000, End: 1200, Block: 0, Warp: 0, ID: 1},
		{Start: 1250, End: 1600, Block: 0, Warp: 1, ID: 2},
		{Start: 1100, End: 1400, Block: 1, Warp: 0, ID: 1},
		{Start: 1300, End: 1700, Block: 1, Warp: 1, ID: 2},
	}
	tr := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: len(events)},
		Events: events,
	}
	it, err := FromSpanTrace(tr, "ws_gemm", [3]int{2, 1, 1}, [3]int{64, 1, 1}, map[uint16]string{
		1: "tma_produce",
		2: "mma_consume",
	})
	if err != nil {
		t.Fatal(err)
	}

	// 1. ScopeWarp: producer and consumer live on different warps, so 0 pairs match per warp -> unpaired_edge violation.
	warpSums, warpViols, err := dag.CheckTraceScoped(it, ScopeWarp)
	if err != nil {
		t.Fatalf("ScopeWarp: %v", err)
	}
	if warpSums[0].Count != 0 || len(warpViols) != 1 || warpViols[0].Kind != ViolationUnpairedEdge {
		t.Errorf("ScopeWarp = (%+v, %+v), want 0 pairs and 1 unpaired_edge violation", warpSums, warpViols)
	}

	// 2. ScopeBlock: pairs Warp 0 and Warp 1 within CTA 0 (+50) and CTA 1 (-100 violation).
	blockSums, blockViols, err := dag.CheckTraceScoped(it, ScopeBlock)
	if err != nil {
		t.Fatalf("ScopeBlock: %v", err)
	}
	wantBlockSum := []DAGEdgeSummary{
		{
			Source:     "tma_produce",
			Target:     "mma_consume",
			Label:      "smem_pipe",
			Via:        "mbarrier",
			Count:      2,
			Violations: 1,
			MinGapNs:   -100,
			MaxGapNs:   50,
			TotalGapNs: -50,
		},
	}
	wantBlockViols := []DAGViolation{
		{
			Kind:        ViolationOrdering,
			LaunchIndex: 0,
			Location:    Location{SMID: 0, CTAID: [3]int{1, 0, 0}, WarpID: 1, BlockX: 1},
			Source:      "tma_produce",
			Target:      "mma_consume",
			SourceEnd:   1400,
			TargetStart: 1300,
		},
	}
	if !reflect.DeepEqual(blockSums, wantBlockSum) {
		t.Errorf("ScopeBlock summaries:\n got %+v\nwant %+v", blockSums, wantBlockSum)
	}
	if !reflect.DeepEqual(blockViols, wantBlockViols) {
		t.Errorf("ScopeBlock violations:\n got %+v\nwant %+v", blockViols, wantBlockViols)
	}

	// 3. ScopeGrid: pairs cross-CTA producer on CTA 0 [1000, 1200] with consumer on CTA 1 [1280, 1500].
	gridEvents := []cudaprofile.Event{
		{Start: 1000, End: 1200, Block: 0, Warp: 0, ID: 1},
		{Start: 1280, End: 1500, Block: 1, Warp: 0, ID: 2},
	}
	gridTr := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: len(gridEvents)},
		Events: gridEvents,
	}
	gridIT, err := FromSpanTrace(gridTr, "grid_handoff", [3]int{2, 1, 1}, [3]int{32, 1, 1}, map[uint16]string{
		1: "tma_produce",
		2: "mma_consume",
	})
	if err != nil {
		t.Fatal(err)
	}
	// Under ScopeBlock, CTA 0 has only producer and CTA 1 has only consumer -> Count == 0.
	bSums, _, err := dag.CheckTraceScoped(gridIT, ScopeBlock)
	if err != nil {
		t.Fatal(err)
	}
	if bSums[0].Count != 0 {
		t.Errorf("cross-CTA trace under ScopeBlock Count = %d, want 0", bSums[0].Count)
	}
	// Under ScopeGrid, CTA 0 producer pairs with CTA 1 consumer -> Count == 1, gap == +80.
	gSums, gViols, err := dag.CheckTraceScoped(gridIT, ScopeGrid)
	if err != nil {
		t.Fatalf("ScopeGrid: %v", err)
	}
	if gSums[0].Count != 1 || gSums[0].MinGapNs != 80 || len(gViols) != 0 {
		t.Errorf("ScopeGrid = (%+v, %+v), want Count=1 MinGapNs=80 Violations=0", gSums, gViols)
	}

	if _, _, err := dag.CheckTraceScoped(gridIT, DAGScope("bogus")); err == nil {
		t.Error("CheckTraceScoped accepted invalid scope")
	}
}

func TestDAGFailClosedAndPayloadPairing(t *testing.T) {
	dag, err := NewDAG("fail_closed_dag")
	if err != nil {
		t.Fatal(err)
	}
	if err := dag.AddEdge("produce", "consume", "step_handoff", "mbarrier"); err != nil {
		t.Fatal(err)
	}

	// Case 1: target never runs (Count == 0 over the whole trace) -> must report a violation.
	unpairedTr := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: 2},
		Events: []cudaprofile.Event{
			{Start: 1000, End: 1200, Block: 0, Warp: 0, ID: 1},
		},
	}
	unpairedIT, err := FromSpanTrace(unpairedTr, "unpaired_kernel", [3]int{1, 1, 1}, [3]int{32, 1, 1}, map[uint16]string{
		1: "produce",
		2: "consume",
	})
	if err != nil {
		t.Fatal(err)
	}
	_, unpairedViols, err := dag.CheckTrace(unpairedIT)
	if err != nil {
		t.Fatal(err)
	}
	if len(unpairedViols) != 1 || unpairedViols[0].Kind != ViolationUnpairedEdge {
		t.Fatalf("CheckTrace on unpaired edge (Count==0) = %+v, want 1 ViolationUnpairedEdge", unpairedViols)
	}

	// Case 2: drop one source event (step 0 produce dropped; steps 1 and 2 produce remain,
	// while steps 0, 1, 2 consume all exist).
	// Positional pairing shifts pairs (pairing step 1 produce [2000,2200] with step 0 consume [1300,1500])
	// and reports both ViolationCountMismatch and false ViolationOrdering.
	// Payload pairing joins step 1->1 and step 2->2 and reports 0 violations.
	droppedTr := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: 8},
		Events: []cudaprofile.Event{
			// step 0 produce [1000, 1200] was dropped!
			{Start: 1300, End: 1500, Block: 0, Warp: 0, ID: 2}, // step 0 consume (payload 0)
			{Start: 2000, End: 2200, Block: 0, Warp: 0, ID: 1}, // step 1 produce (payload 1)
			{Start: 2300, End: 2500, Block: 0, Warp: 0, ID: 2}, // step 1 consume (payload 1)
			{Start: 3000, End: 3200, Block: 0, Warp: 0, ID: 1}, // step 2 produce (payload 2)
			{Start: 3300, End: 3500, Block: 0, Warp: 0, ID: 2}, // step 2 consume (payload 2)
		},
	}
	droppedIT, err := FromSpanTrace(droppedTr, "dropped_kernel", [3]int{1, 1, 1}, [3]int{32, 1, 1}, map[uint16]string{
		1: "produce",
		2: "consume",
	})
	if err != nil {
		t.Fatal(err)
	}
	payloads := []int64{0, 1, 1, 2, 2}
	for idx, pv := range payloads {
		if err := droppedIT.SetRangePayload(0, idx, PayloadI64, Int64Payload(pv)); err != nil {
			t.Fatal(err)
		}
	}

	_, posViols, err := dag.CheckTraceWithOptions(droppedIT, DAGCheckOptions{
		Scope:         ScopeWarp,
		PairByPayload: false,
	})
	if err != nil {
		t.Fatal(err)
	}
	hasMismatch := false
	for _, v := range posViols {
		if v.Kind == ViolationCountMismatch && v.SourceCount == 2 && v.TargetCount == 3 {
			hasMismatch = true
		}
	}
	if !hasMismatch {
		t.Fatalf("positional pairing on dropped source event did not report ViolationCountMismatch: %+v", posViols)
	}

	paySums, payViols, err := dag.CheckTraceWithOptions(droppedIT, DAGCheckOptions{
		Scope:         ScopeWarp,
		PairByPayload: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(payViols) != 0 {
		t.Fatalf("payload pairing reported %d false violations, want 0: %+v", len(payViols), payViols)
	}
	if paySums[0].Count != 2 || paySums[0].MinGapNs != 100 || paySums[0].MaxGapNs != 100 {
		t.Fatalf("payload pairing summary = %+v, want Count=2 MinGapNs=100 MaxGapNs=100", paySums[0])
	}

	// Case 3: clock resolution tolerance.
	tieTr := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: 4},
		Events: []cudaprofile.Event{
			{Start: 1000, End: 1216, Block: 0, Warp: 0, ID: 1},
			{Start: 1200, End: 1400, Block: 0, Warp: 0, ID: 2}, // -16 ns sub-tick jitter
		},
	}
	tieIT, err := FromSpanTrace(tieTr, "tie_kernel", [3]int{1, 1, 1}, [3]int{32, 1, 1}, map[uint16]string{
		1: "produce",
		2: "consume",
	})
	if err != nil {
		t.Fatal(err)
	}
	_, zeroTolViols, err := dag.CheckTraceWithOptions(tieIT, DAGCheckOptions{ToleranceNs: 0})
	if err != nil {
		t.Fatal(err)
	}
	if len(zeroTolViols) != 1 || zeroTolViols[0].Kind != ViolationOrdering {
		t.Fatalf("ToleranceNs=0 violations = %+v, want 1 ViolationOrdering", zeroTolViols)
	}
	_, tolViols, err := dag.CheckTraceWithOptions(tieIT, DAGCheckOptions{ToleranceNs: 32})
	if err != nil {
		t.Fatal(err)
	}
	if len(tolViols) != 0 {
		t.Fatalf("ToleranceNs=32 violations = %+v, want 0", tolViols)
	}
}

func TestDAGPartialCTADropout(t *testing.T) {
	dag, err := NewDAG("partial_cta_dropout")
	if err != nil {
		t.Fatal(err)
	}
	if err := dag.AddEdge("producer", "consumer", "smem", "mbarrier"); err != nil {
		t.Fatal(err)
	}

	// CTA 0 has both producer and consumer; CTA 1 has producer but its consumer range was dropped.
	tr := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: 4},
		Events: []cudaprofile.Event{
			{Start: 1000, End: 1200, Block: 0, Warp: 0, ID: 1},
			{Start: 1250, End: 1500, Block: 0, Warp: 0, ID: 2},
			{Start: 1100, End: 1300, Block: 1, Warp: 0, ID: 1},
		},
	}
	it, err := FromSpanTrace(tr, "dropout_kernel", [3]int{2, 1, 1}, [3]int{32, 1, 1}, map[uint16]string{
		1: "producer",
		2: "consumer",
	})
	if err != nil {
		t.Fatal(err)
	}

	_, warpViols, err := dag.CheckTrace(it)
	if err != nil {
		t.Fatalf("CheckTrace: %v", err)
	}
	if len(warpViols) != 1 || warpViols[0].Kind != ViolationCountMismatch || warpViols[0].Location.CTAID[0] != 1 || warpViols[0].SourceCount != 1 || warpViols[0].TargetCount != 0 {
		t.Errorf("CheckTrace partial CTA dropout violations = %+v, want 1 ViolationCountMismatch on CTAID[0]=1 (1 vs 0)", warpViols)
	}

	_, blockViols, err := dag.CheckTraceScoped(it, ScopeBlock)
	if err != nil {
		t.Fatalf("CheckTraceScoped(ScopeBlock): %v", err)
	}
	if len(blockViols) != 1 || blockViols[0].Kind != ViolationCountMismatch || blockViols[0].Location.CTAID[0] != 1 || blockViols[0].SourceCount != 1 || blockViols[0].TargetCount != 0 {
		t.Errorf("CheckTraceScoped(ScopeBlock) partial CTA dropout violations = %+v, want 1 ViolationCountMismatch on CTAID[0]=1 (1 vs 0)", blockViols)
	}
}

func TestCriticalPath(t *testing.T) {
	dag, err := NewDAG("diamond_pipeline")
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range [][2]string{
		{"prologue", "dma_heavy"},
		{"prologue", "dma_light"},
		{"dma_heavy", "epilogue"},
		{"dma_light", "epilogue"},
	} {
		if err := dag.AddEdge(e[0], e[1], "", ""); err != nil {
			t.Fatal(err)
		}
	}

	// Durations:
	// - prologue:  [1000, 1100] -> 100 ns
	// - dma_heavy: [1100, 1600] -> 500 ns (critical)
	// - dma_light: [1100, 1300] -> 200 ns (300 ns slack)
	// - epilogue:  [1600, 1750] -> 150 ns
	events := []cudaprofile.Event{
		{Start: 1000, End: 1100, Block: 0, Warp: 0, ID: 1},
		{Start: 1100, End: 1600, Block: 0, Warp: 0, ID: 2},
		{Start: 1100, End: 1300, Block: 0, Warp: 1, ID: 3},
		{Start: 1600, End: 1750, Block: 0, Warp: 1, ID: 4},
	}
	tr := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: len(events)},
		Events: events,
	}
	it, err := FromSpanTrace(tr, "diamond_kernel", [3]int{1, 1, 1}, [3]int{64, 1, 1}, map[uint16]string{
		1: "prologue",
		2: "dma_heavy",
		3: "dma_light",
		4: "epilogue",
	})
	if err != nil {
		t.Fatal(err)
	}

	rep, err := dag.CriticalPath(it)
	if err != nil {
		t.Fatalf("CriticalPath: %v", err)
	}
	if rep.DAGName != "diamond_pipeline" || rep.MakespanNs != 750 || rep.BottleneckRegion != "dma_heavy" {
		t.Errorf("report header = %+v, want makespan=750 bottleneck=dma_heavy", rep)
	}
	wantChain := []string{"prologue", "dma_heavy", "epilogue"}
	if !reflect.DeepEqual(rep.CriticalChain, wantChain) {
		t.Errorf("CriticalChain = %v, want %v", rep.CriticalChain, wantChain)
	}
	wantNodes := []CriticalPathNode{
		{
			Region: "prologue", Count: 1, MeanDurNs: 100, TotalDurNs: 100,
			EarliestStartNs: 0, EarliestFinishNs: 100, LatestStartNs: 0, LatestFinishNs: 100,
			SlackNs: 0, OnCriticalPath: true,
		},
		{
			Region: "dma_heavy", Count: 1, MeanDurNs: 500, TotalDurNs: 500,
			EarliestStartNs: 100, EarliestFinishNs: 600, LatestStartNs: 100, LatestFinishNs: 600,
			SlackNs: 0, OnCriticalPath: true,
		},
		{
			Region: "dma_light", Count: 1, MeanDurNs: 200, TotalDurNs: 200,
			EarliestStartNs: 100, EarliestFinishNs: 300, LatestStartNs: 400, LatestFinishNs: 600,
			SlackNs: 300, OnCriticalPath: false,
		},
		{
			Region: "epilogue", Count: 1, MeanDurNs: 150, TotalDurNs: 150,
			EarliestStartNs: 600, EarliestFinishNs: 750, LatestStartNs: 600, LatestFinishNs: 750,
			SlackNs: 0, OnCriticalPath: true,
		},
	}
	if !reflect.DeepEqual(rep.Nodes, wantNodes) {
		t.Errorf("Nodes:\n got %+v\nwant %+v", rep.Nodes, wantNodes)
	}

	// Cycle detection control.
	cyclic, err := NewDAG("cyclic")
	if err != nil {
		t.Fatal(err)
	}
	_ = cyclic.AddEdge("prologue", "dma_heavy", "", "")
	_ = cyclic.AddEdge("dma_heavy", "prologue", "", "")
	if _, err := cyclic.CriticalPath(it); err == nil || !strings.Contains(err.Error(), "cycle") {
		t.Errorf("cyclic CriticalPath err = %v, want cycle error", err)
	}
}

func TestAnalysis(t *testing.T) {
	events := []cudaprofile.Event{
		{Start: 1000, End: 1400, Block: 0, Warp: 0, ID: 1},
		{Start: 1400, End: 1400, Block: 0, Warp: 0, ID: 2},
		{Start: 1410, End: 1450, Block: 0, Warp: 0, ID: 3},
	}
	tr := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: len(events)},
		Events: events,
	}
	it, err := FromSpanTrace(tr, "payload_kernel", [3]int{1, 1, 1}, [3]int{32, 1, 1}, map[uint16]string{
		1: "mma_tile",
		2: "tile_k_idx",
		3: "smem_flush",
	})
	if err != nil {
		t.Fatal(err)
	}

	if err := it.SetRangePayload(0, 0, PayloadFP64, Float64Payload(3.5)); err != nil {
		t.Fatalf("SetRangePayload: %v", err)
	}
	if got, err := it.Launches[0].Ranges[0].PayloadVal.Float(); err != nil || got != 3.5 {
		t.Errorf("PayloadVal.Float() = (%v, %v), want 3.5", got, err)
	}
	if err := it.SetMarkerPayload(0, 0, PayloadI64, Int64Payload(-42)); err != nil {
		t.Fatalf("SetMarkerPayload: %v", err)
	}
	if err := it.SetRangePayload(0, 0, 99, Int64Payload(0)); err == nil {
		t.Error("SetRangePayload accepted invalid payloadType 99")
	}
	if err := it.SetRangePayload(5, 0, PayloadI64, Int64Payload(1)); err == nil {
		t.Error("SetRangePayload accepted out-of-range launchIdx")
	}
	if err := it.SetMarkerPayload(0, 5, PayloadI64, Int64Payload(1)); err == nil {
		t.Error("SetMarkerPayload accepted out-of-range markerIdx")
	}

	flushes, flushNs, err := it.PromoteFlushRangesToInternalEvents("smem_flush")
	if err != nil {
		t.Fatalf("PromoteFlushRangesToInternalEvents: %v", err)
	}
	if flushes != 1 || flushNs != 40 {
		t.Errorf("flushes=%d flushNs=%d, want 1 and 40", flushes, flushNs)
	}
	if len(it.Launches[0].Ranges) != 1 {
		t.Errorf("remaining ranges = %d, want 1", len(it.Launches[0].Ranges))
	}
	wantIE := []InternalEvent{
		{Timestamp: 1410, EventID: InternalFlushStart},
		{Timestamp: 1450, EventID: InternalFlushEnd},
	}
	if !reflect.DeepEqual(it.Launches[0].Ranges[0].InternalEvents, wantIE) {
		t.Errorf("InternalEvents = %+v, want %+v", it.Launches[0].Ranges[0].InternalEvents, wantIE)
	}

	var chromeBuf bytes.Buffer
	if err := it.WriteChromeTrace(&chromeBuf); err != nil {
		t.Fatalf("Trace.WriteChromeTrace: %v", err)
	}
	var doc chromeDoc
	if err := json.Unmarshal(chromeBuf.Bytes(), &doc); err != nil {
		t.Fatalf("Unmarshal chrome trace: %v\n%s", err, chromeBuf.String())
	}
	outStr := chromeBuf.String()
	for _, sub := range []string{`"payload_type":"fp64","payload":3.5`, `"payload_type":"i64","payload":-42`, `"smem_flush_start"`, `"smem_flush_end"`} {
		if !strings.Contains(outStr, sub) {
			t.Errorf("Chrome trace missing %s:\n%s", sub, outStr)
		}
	}
}

const smemRingKernelSource = `
#include "cudaprofile.cuh"
__global__ void smem_ring_kernel(unsigned char* prof, float* out) {
    cudaprofile_smem_ring sring;
    cudaprofile_smem_init(&sring);

    float acc = float(threadIdx.x);
    for (int iter = 0; iter < 4; iter++) {
        unsigned long long t0 = cudaprofile_now();
        for (int k = 0; k < 200; k++) acc = acc * 0.999f + 1.0f;
        unsigned long long t1 = cudaprofile_now();
        cudaprofile_smem_record(&sring, 1, t0, t1);
    }
    cudaprofile_smem_flush(prof, &sring, 99);
    out[blockIdx.x * blockDim.x + threadIdx.x] = acc;
}
`

func TestSMEMRing(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "cudaprofile.cuh"), []byte(cudaprofile.Header), 0o644); err != nil {
		t.Fatal(err)
	}
	buf, err := cudaprofile.NewBuffer(cudaprofile.Config{Rings: 2, Capacity: 64})
	if err != nil {
		t.Fatal(err)
	}
	const blocks = 2
	out, err := cudahostemu.Run(context.Background(), dir, cudahostemu.Program{
		Source: smemRingKernelSource,
		Flags:  []string{"-I", dir},
		Launch: fmt.Sprintf("eg_emu_launch(dim3(%d), dim3(64), 0, smem_ring_kernel, prof, out)", blocks),
		Buffers: []cudahostemu.Buffer{
			{Name: "prof", CType: "unsigned char", Data: buf},
			{Name: "out", CType: "float", Data: make([]byte, blocks*64*4)},
		},
	})
	if errors.Is(err, cudahostemu.ErrNoCompiler) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	tr, err := cudaprofile.Decode(out["prof"])
	if err != nil {
		t.Fatalf("Decode: %v", err)
	}
	// 2 blocks * 2 warps * (4 buffered spans + 1 flush span) = 20 events.
	if len(tr.Events) != 20 {
		t.Fatalf("len(Events) = %d, want 20", len(tr.Events))
	}
	it, err := FromSpanTrace(tr, "smem_ring_kernel", [3]int{blocks, 1, 1}, [3]int{64, 1, 1}, map[uint16]string{
		1:  "hot_loop_iter",
		99: "smem_flush",
	})
	if err != nil {
		t.Fatal(err)
	}
	flushes, _, err := it.PromoteFlushRangesToInternalEvents("smem_flush")
	if err != nil {
		t.Fatal(err)
	}
	if flushes != 4 {
		t.Errorf("flushes = %d, want 4 (2 blocks * 2 warps)", flushes)
	}
	if len(it.Launches[0].Ranges) != 16 {
		t.Errorf("remaining hot_loop_iter ranges = %d, want 16", len(it.Launches[0].Ranges))
	}
	var totalIE int
	for _, r := range it.Launches[0].Ranges {
		totalIE += len(r.InternalEvents)
	}
	if totalIE != 8 {
		t.Errorf("InternalEvents = %d, want 8 (4 start + 4 end)", totalIE)
	}
}

func TestGlobalTimerResolutionAndDefaultTolerance(t *testing.T) {
	// Consecutive %globaltimer readings with repeated ticks (0 delta) and 1024 ns steps,
	// plus occasional 2048 ns and 3072 ns steps.
	samples := []uint64{
		1000, 1000, 2024, 2024, 3048, 4072, 5096, 6120,
		7144, 8168, 9192, 10216, 11240, 13288, 16360,
	}
	minD, p50D, p99D, maxD, hist := SummarizeGlobalTimerDeltas(samples)
	if minD != 1024 || p50D != 1024 || p99D != 3072 || maxD != 3072 {
		t.Fatalf("SummarizeGlobalTimerDeltas = (min=%d, p50=%d, p99=%d, max=%d), want (1024, 1024, 3072, 3072)",
			minD, p50D, p99D, maxD)
	}
	if hist[1024] != 10 || hist[2048] != 1 || hist[3072] != 1 || hist[0] != 0 {
		t.Fatalf("SummarizeGlobalTimerDeltas hist = %v, want {1024:10, 2048:1, 3072:1}", hist)
	}

	if minEmpty, p50Empty, p99Empty, maxEmpty, histEmpty := SummarizeGlobalTimerDeltas([]uint64{42, 42}); minEmpty != 0 || p50Empty != 0 || p99Empty != 0 || maxEmpty != 0 || len(histEmpty) != 0 {
		t.Fatalf("SummarizeGlobalTimerDeltas(constant) = (%d, %d, %d, %d, %v), want all zero",
			minEmpty, p50Empty, p99Empty, maxEmpty, histEmpty)
	}

	if DefaultGlobalTimerToleranceNs != 1024 {
		t.Fatalf("DefaultGlobalTimerToleranceNs = %d, want 1024", DefaultGlobalTimerToleranceNs)
	}
	defOpts := DefaultDAGCheckOptions()
	if defOpts.Scope != ScopeWarp || defOpts.ToleranceNs != DefaultGlobalTimerToleranceNs {
		t.Fatalf("DefaultDAGCheckOptions() = %+v, want Scope=warp ToleranceNs=%d", defOpts, DefaultGlobalTimerToleranceNs)
	}

	dag, err := NewDAG("globaltimer_tol_dag")
	if err != nil {
		t.Fatal(err)
	}
	if err := dag.AddEdge("produce", "consume", "pipe", "mbarrier"); err != nil {
		t.Fatal(err)
	}

	// Sub-tick jitter of 1024 ns (1 %globaltimer quantum) passes under DefaultDAGCheckOptions /
	// CheckTraceWithDefaultTolerance, while 1025 ns (> 1 tick) fails closed.
	withinTickTr := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: 4},
		Events: []cudaprofile.Event{
			{Start: 1000, End: 3024, Block: 0, Warp: 0, ID: 1},
			{Start: 2000, End: 4000, Block: 0, Warp: 0, ID: 2},
		},
	}
	withinTickIT, err := FromSpanTrace(withinTickTr, "within_tick", [3]int{1, 1, 1}, [3]int{32, 1, 1}, map[uint16]string{
		1: "produce",
		2: "consume",
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, viols, err := dag.CheckTraceWithDefaultTolerance(withinTickIT); err != nil || len(viols) != 0 {
		t.Fatalf("CheckTraceWithDefaultTolerance(1024ns jitter) = (%v, %v), want 0 violations", viols, err)
	}

	beyondTickTr := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: 4},
		Events: []cudaprofile.Event{
			{Start: 1000, End: 3025, Block: 0, Warp: 0, ID: 1},
			{Start: 2000, End: 4000, Block: 0, Warp: 0, ID: 2},
		},
	}
	beyondTickIT, err := FromSpanTrace(beyondTickTr, "beyond_tick", [3]int{1, 1, 1}, [3]int{32, 1, 1}, map[uint16]string{
		1: "produce",
		2: "consume",
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, viols, err := dag.CheckTraceWithDefaultTolerance(beyondTickIT); err != nil || len(viols) != 1 || viols[0].Kind != ViolationOrdering {
		t.Fatalf("CheckTraceWithDefaultTolerance(1025ns jitter) = (%v, %v), want 1 ViolationOrdering", viols, err)
	}
}

func TestTraceTimerResolutionNsOverride(t *testing.T) {
	dag, err := NewDAG("trace_res_dag")
	if err != nil {
		t.Fatal(err)
	}
	if err := dag.AddEdge("produce", "consume", "pipe", "mbarrier"); err != nil {
		t.Fatal(err)
	}

	// 100 ns ordering inversion: Target.StartTs (2000) < Source.EndTs (2100).
	tr := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: 4},
		Events: []cudaprofile.Event{
			{Start: 1000, End: 2100, Block: 0, Warp: 0, ID: 1},
			{Start: 2000, End: 3000, Block: 0, Warp: 0, ID: 2},
		},
	}
	it, err := FromSpanTrace(tr, "res_override", [3]int{1, 1, 1}, [3]int{32, 1, 1}, map[uint16]string{
		1: "produce",
		2: "consume",
	})
	if err != nil {
		t.Fatal(err)
	}

	// When trace.TimerResolutionNs == 0, CheckTraceWithDefaultTolerance falls back
	// to DefaultGlobalTimerToleranceNs (1024 ns), so a 100 ns inversion is tolerated.
	if _, viols, err := dag.CheckTraceWithDefaultTolerance(it); err != nil || len(viols) != 0 {
		t.Fatalf("CheckTraceWithDefaultTolerance(TimerResolutionNs=0, 100ns inversion) = (%v, %v), want 0 violations", viols, err)
	}

	// When trace.TimerResolutionNs = 32 (e.g. a 32 ns %globaltimer device), a 100 ns
	// inversion (> 32 ns) must be caught by CheckTraceWithDefaultTolerance.
	it.TimerResolutionNs = 32
	if _, viols, err := dag.CheckTraceWithDefaultTolerance(it); err != nil || len(viols) != 1 || viols[0].Kind != ViolationOrdering {
		t.Fatalf("CheckTraceWithDefaultTolerance(TimerResolutionNs=32, 100ns inversion) = (%v, %v), want 1 ViolationOrdering", viols, err)
	}
}
