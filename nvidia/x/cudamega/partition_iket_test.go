package cudamega_test

import (
	"bytes"
	"context"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudamega"
	"github.com/tmc/lib/nvidia/x/cudaprofile"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

func TestPartitionedProgramIKET(t *testing.T) {
	split := cudamega.RoleSplit{
		TrainSMs:      36,
		ServeSMs:      8,
		SimSMs:        4,
		BlocksPerSM:   1,
		ThreadsPerCTA: 128,
	}
	prog, err := cudamega.DefaultPartitionedProgram(split, 6, 4, 3)
	if err != nil {
		t.Fatalf("DefaultPartitionedProgram failed: %v", err)
	}

	names, err := prog.PhaseEventNames()
	if err != nil {
		t.Fatalf("PhaseEventNames failed: %v", err)
	}
	wantNames := map[uint16]string{
		100: "train_Forward",
		101: "train_Backward",
		102: "train_AdamW",
		199: "train_step_done",
		200: "serve_EmbedLN",
		201: "serve_DecodeProj",
		202: "serve_ArgmaxEmit",
		299: "serve_token_done",
		300: "sim_GameTick",
		301: "sim_RaycastColumns",
		302: "sim_FrameCommit",
		399: "sim_frame_done",
	}
	for id, want := range wantNames {
		if got := names[id]; got != want {
			t.Errorf("names[%d] = %q, want %q", id, got, want)
		}
	}

	dag, err := prog.IKETDAG()
	if err != nil {
		t.Fatalf("IKETDAG failed: %v", err)
	}
	if err := dag.Validate(); err != nil {
		t.Fatalf("dag.Validate failed: %v", err)
	}
	if dag.Name != "cudamega_partitioned" {
		t.Errorf("dag.Name = %q, want \"cudamega_partitioned\"", dag.Name)
	}
	wantRegions := []string{
		"train_Forward",
		"train_Backward",
		"train_AdamW",
		"serve_EmbedLN",
		"serve_DecodeProj",
		"serve_ArgmaxEmit",
		"sim_GameTick",
		"sim_RaycastColumns",
		"sim_FrameCommit",
	}
	for _, r := range wantRegions {
		if !slices.Contains(dag.Regions, r) {
			t.Errorf("dag.Regions missing %q (got %v)", r, dag.Regions)
		}
	}
	// 2 train edges + 2 serve edges + 2 sim edges + 1 cross-role weight publish edge = 7 edges.
	if len(dag.Edges) != 7 {
		t.Fatalf("len(dag.Edges) = %d, want 7", len(dag.Edges))
	}

	var dagBuf bytes.Buffer
	if err := dag.WriteJSON(&dagBuf); err != nil {
		t.Fatalf("dag.WriteJSON failed: %v", err)
	}
	parsedDAG, err := iket.ParseDAG(&dagBuf)
	if err != nil {
		t.Fatalf("ParseDAG failed: %v", err)
	}
	if len(parsedDAG.Regions) != len(dag.Regions) || len(parsedDAG.Edges) != len(dag.Edges) {
		t.Errorf("parsedDAG mismatch: regions=%d edges=%d", len(parsedDAG.Regions), len(parsedDAG.Edges))
	}

	iketTrace, err := prog.SimulateIKETTrace()
	if err != nil {
		t.Fatalf("SimulateIKETTrace failed: %v", err)
	}
	if err := iketTrace.Validate(); err != nil {
		t.Fatalf("iketTrace.Validate failed: %v", err)
	}
	if len(iketTrace.Launches) != 1 {
		t.Fatalf("len(iketTrace.Launches) = %d, want 1", len(iketTrace.Launches))
	}
	launch := iketTrace.Launches[0]
	if launch.KernelName != "cudamega_partitioned_tri_worker" {
		t.Errorf("KernelName = %q, want \"cudamega_partitioned_tri_worker\"", launch.KernelName)
	}

	rangeCounts := make(map[string]int)
	for _, r := range launch.Ranges {
		if !(r.StartTs < r.EndTs) {
			t.Errorf("range has StartTs=%d >= EndTs=%d", r.StartTs, r.EndTs)
		}
		if r.PayloadType != iket.PayloadUI32 {
			t.Errorf("range %q PayloadType = %v, want %v", iketTrace.StringTable[r.RangeNameIdx], r.PayloadType, iket.PayloadUI32)
		}
		name := iketTrace.StringTable[r.RangeNameIdx]
		rangeCounts[name]++
	}
	for _, phaseName := range wantRegions {
		if rangeCounts[phaseName] <= 0 {
			t.Errorf("missing ranges for phase %q", phaseName)
		}
	}

	markerCounts := make(map[string]int)
	for _, m := range launch.Markers {
		if m.PayloadType != iket.PayloadUI32 {
			t.Errorf("marker %q PayloadType = %v, want %v", iketTrace.StringTable[m.MarkerNameIdx], m.PayloadType, iket.PayloadUI32)
		}
		name := iketTrace.StringTable[m.MarkerNameIdx]
		markerCounts[name]++
	}
	if markerCounts["train_step_done"] != 6 {
		t.Errorf("markerCounts[train_step_done] = %d, want 6", markerCounts["train_step_done"])
	}
	if markerCounts["serve_token_done"] != 4 {
		t.Errorf("markerCounts[serve_token_done] = %d, want 4", markerCounts["serve_token_done"])
	}
	if markerCounts["sim_frame_done"] != 3 {
		t.Errorf("markerCounts[sim_frame_done] = %d, want 3", markerCounts["sim_frame_done"])
	}

	var traceBuf bytes.Buffer
	if err := iketTrace.WriteJSON(&traceBuf); err != nil {
		t.Fatalf("iketTrace.WriteJSON failed: %v", err)
	}
	parsedTrace, err := iket.ParseTrace(&traceBuf)
	if err != nil {
		t.Fatalf("ParseTrace failed: %v", err)
	}
	if len(parsedTrace.Launches) != 1 {
		t.Fatalf("len(parsedTrace.Launches) = %d, want 1", len(parsedTrace.Launches))
	}
	if len(parsedTrace.Launches[0].Ranges) != len(launch.Ranges) || len(parsedTrace.Launches[0].Markers) != len(launch.Markers) {
		t.Errorf("parsedTrace mismatch: ranges=%d markers=%d", len(parsedTrace.Launches[0].Ranges), len(parsedTrace.Launches[0].Markers))
	}

	summaries, err := iketTrace.SummarizeRegions()
	if err != nil {
		t.Fatalf("SummarizeRegions failed: %v", err)
	}
	if len(summaries) != 12 {
		t.Fatalf("len(summaries) = %d, want 12 (9 phases + 3 markers)", len(summaries))
	}

	edgeSummaries, violations, err := dag.CheckTrace(iketTrace)
	if err != nil {
		t.Fatalf("dag.CheckTrace failed: %v", err)
	}
	if len(violations) != 0 {
		t.Fatalf("dag.CheckTrace reported %d violations, want 0: %+v", len(violations), violations)
	}
	if len(edgeSummaries) != len(dag.Edges) {
		t.Fatalf("len(edgeSummaries) = %d, want %d", len(edgeSummaries), len(dag.Edges))
	}
	for i, es := range edgeSummaries {
		if es.Count == 0 || es.MinGapNs <= 0 {
			t.Errorf("edgeSummaries[%d] (%s -> %s) = %+v, want Count > 0 and MinGapNs > 0", i, es.Source, es.Target, es)
		}
	}

	tracedSrc, tracedEntry, err := prog.TracedKernelSource()
	if err != nil {
		t.Fatalf("TracedKernelSource failed: %v", err)
	}
	if tracedEntry != "cudamega_partitioned_tri_worker_iket" {
		t.Errorf("tracedEntry = %q, want \"cudamega_partitioned_tri_worker_iket\"", tracedEntry)
	}
	wantSnippets := []string{
		"struct cudaprofile_header",
		"struct iket_buffer_header",
		"extern \"C\" __global__ void cudamega_partitioned_tri_worker_iket(",
		"unsigned char* __restrict__ prof_buf",
		"unsigned char* __restrict__ iket_buf",
		"cudaprofile_range_start((unsigned short)(100u + ph))",
		"cudaprofile_range_start((unsigned short)(200u + ph))",
		"cudaprofile_range_start((unsigned short)(300u + ph))",
		"iket_range_start(iket_buf, (unsigned short)(100u + ph), step)",
		"iket_range_start(iket_buf, (unsigned short)(200u + ph), tok_step)",
		"iket_range_start(iket_buf, (unsigned short)(300u + ph), frame)",
		"if (threadIdx.x < 32u) cudaprofile_range_end(prof_buf, iket_tok);",
		"iket_range_end(iket_buf, dev_iket_tok, step);",
		"iket_range_end(iket_buf, dev_iket_tok, tok_step);",
		"iket_range_end(iket_buf, dev_iket_tok, frame);",
		"cudaprofile_mark(prof_buf, 199u);",
		"cudaprofile_mark(prof_buf, 299u);",
		"cudaprofile_mark(prof_buf, 399u);",
		"iket_mark(iket_buf, 199u, step);",
		"iket_mark(iket_buf, 299u, tok_step);",
		"iket_mark(iket_buf, 399u, frame);",
	}
	for _, snip := range wantSnippets {
		if !strings.Contains(tracedSrc, snip) {
			t.Errorf("TracedKernelSource missing snippet %q", snip)
		}
	}
	if got := strings.Count(tracedSrc, "cudaprofile_range_end(prof_buf, iket_tok)"); got != 3 {
		t.Errorf("cudaprofile_range_end count = %d, want 3", got)
	}
	if got := strings.Count(tracedSrc, "iket_range_end(iket_buf, dev_iket_tok,"); got != 3 {
		t.Errorf("iket_range_end count = %d, want 3", got)
	}
}

func TestPartitionedProgramIKETSinglePhaseAndErrors(t *testing.T) {
	var nilProg *cudamega.PartitionedProgram
	if _, err := nilProg.PhaseEventNames(); err == nil {
		t.Error("expected error on nilProg.PhaseEventNames()")
	}
	if _, err := nilProg.IKETDAG(); err == nil {
		t.Error("expected error on nilProg.IKETDAG()")
	}
	if _, err := nilProg.SimulateIKETTrace(); err == nil {
		t.Error("expected error on nilProg.SimulateIKETTrace()")
	}
	if _, _, err := nilProg.TracedKernelSource(); err == nil {
		t.Error("expected error on nilProg.TracedKernelSource()")
	}
	if _, err := cudamega.LaunchPartitionedProgramIKET(context.Background(), nil, nil, "sm_121a", nilProg, cudaprofile.Config{}, []float32{1}, []int32{1}, []int32{1}); err == nil {
		t.Error("expected error on LaunchPartitionedProgramIKET with nil device")
	}

	invalidProg := &cudamega.PartitionedProgram{}
	if _, err := invalidProg.PhaseEventNames(); err == nil {
		t.Error("expected error on invalidProg.PhaseEventNames()")
	}
	if _, err := invalidProg.IKETDAG(); err == nil {
		t.Error("expected error on invalidProg.IKETDAG()")
	}
	if _, err := invalidProg.SimulateIKETTrace(); err == nil {
		t.Error("expected error on invalidProg.SimulateIKETTrace()")
	}
	if _, _, err := invalidProg.TracedKernelSource(); err == nil {
		t.Error("expected error on invalidProg.TracedKernelSource()")
	}

	split := cudamega.RoleSplit{
		TrainSMs:      2,
		ServeSMs:      1,
		SimSMs:        1,
		BlocksPerSM:   1,
		ThreadsPerCTA: 64,
	}
	longPhase := []cudamega.PhaseSpec{
		{Name: strings.Repeat("VeryLongPhaseNameForTruncationTest", 2), Kind: 1, NumTasks: 1},
	}
	singleSim := []cudamega.PhaseSpec{
		{Name: "OnlySimPhase", Kind: 1, NumTasks: 1},
	}
	prog, err := cudamega.NewPartitionedProgram(split, longPhase, singleSim, singleSim, 1, 1, 1)
	if err != nil {
		t.Fatalf("NewPartitionedProgram failed: %v", err)
	}
	names, err := prog.PhaseEventNames()
	if err != nil {
		t.Fatalf("PhaseEventNames failed: %v", err)
	}
	if len(names[100]) != iket.MaxEventNameLen {
		t.Errorf("len(names[100]) = %d, want %d", len(names[100]), iket.MaxEventNameLen)
	}
	dag, err := prog.IKETDAG()
	if err != nil {
		t.Fatalf("IKETDAG failed: %v", err)
	}
	if !slices.Contains(dag.Regions, "sim_OnlySimPhase") {
		t.Errorf("single-phase sim region missing from dag.Regions: %v", dag.Regions)
	}
}

func TestPartitionedProgramCrossRolePayloadOrdering(t *testing.T) {
	split := cudamega.RoleSplit{
		TrainSMs:      36,
		ServeSMs:      8,
		SimSMs:        4,
		BlocksPerSM:   1,
		ThreadsPerCTA: 128,
	}
	prog, err := cudamega.DefaultPartitionedProgram(split, 6, 4, 3)
	if err != nil {
		t.Fatalf("DefaultPartitionedProgram failed: %v", err)
	}
	dag, err := prog.IKETDAG()
	if err != nil {
		t.Fatalf("IKETDAG failed: %v", err)
	}
	if len(dag.Edges) != 7 {
		t.Fatalf("len(dag.Edges) = %d, want 7", len(dag.Edges))
	}

	iketTrace, err := prog.SimulateIKETTrace()
	if err != nil {
		t.Fatalf("SimulateIKETTrace failed: %v", err)
	}
	_, viols, err := dag.CheckTrace(iketTrace)
	if err != nil {
		t.Fatalf("dag.CheckTrace(iketTrace) failed: %v", err)
	}
	if len(viols) != 0 {
		t.Fatalf("compliant trace reported violations: %+v", viols)
	}

	// Mutate a serve_ArgmaxEmit range so its StartTs is before the matching train_AdamW range's EndTs (same PayloadVal).
	var trainEndTs uint64
	var targetPayload iket.Payload
	for _, r := range iketTrace.Launches[0].Ranges {
		if iketTrace.StringTable[r.RangeNameIdx] == "train_AdamW" && r.PayloadType != iket.PayloadNone {
			trainEndTs = r.EndTs
			targetPayload = r.PayloadVal
			break
		}
	}
	if targetPayload.IsZero() {
		t.Fatalf("no train_AdamW range with payload found in iketTrace")
	}

	mutated := false
	for i := range iketTrace.Launches[0].Ranges {
		r := &iketTrace.Launches[0].Ranges[i]
		if iketTrace.StringTable[r.RangeNameIdx] == "serve_ArgmaxEmit" && r.PayloadType != iket.PayloadNone && r.PayloadVal == targetPayload {
			r.StartTs = trainEndTs - 50
			if r.EndTs <= r.StartTs {
				r.EndTs = r.StartTs + 100
			}
			mutated = true
			break
		}
	}
	if !mutated {
		t.Fatalf("no matching serve_ArgmaxEmit range with PayloadVal=%v found", targetPayload)
	}

	_, mutViols, err := dag.CheckTrace(iketTrace)
	if err != nil {
		t.Fatalf("dag.CheckTrace(mutTrace) failed: %v", err)
	}
	foundCrossRoleOrdering := false
	for _, v := range mutViols {
		if v.Kind == iket.ViolationOrdering && v.Source == "train_AdamW" && v.Target == "serve_ArgmaxEmit" {
			foundCrossRoleOrdering = true
			break
		}
	}
	if !foundCrossRoleOrdering {
		t.Fatalf("dag.CheckTrace(mutTrace) violations = %+v, want ViolationOrdering on train_AdamW -> serve_ArgmaxEmit", mutViols)
	}
}
