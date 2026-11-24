package timeline

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/internal/obsjournaltest"
)

func boolPtr(b bool) *bool { return &b }

func TestDetectWarmupMultiProcessUnifiedCut(t *testing.T) {
	// Rank 0 finishes module load + graph capture/instantiate at 40 ms, then runs
	// 6 steady graph replays every 10 ms starting at 50 ms.
	// Rank 1 finishes setup later at 70 ms, then runs 6 steady graph replays
	// starting at 80 ms.
	// A launcher process ran no CUDA and must be excluded from the device cut.
	const ms = int64(1_000_000)

	recs := Records{
		Journals: []Journal{
			{Name: "launcher.journal", Process: 100, Generation: 1, NoCUDA: true},
			{Name: "rank0.journal", Process: 101, Generation: 1},
			{Name: "rank1.journal", Process: 102, Generation: 1},
		},
		Calls: []Call{
			// rank0 setup
			{Journal: "rank0.journal", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuModuleLoadData), Start: 10 * ms, End: 20 * ms},
			{Journal: "rank0.journal", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuStreamBeginCapture), Start: 22 * ms, End: 23 * ms},
			{Journal: "rank0.journal", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuStreamEndCapture), Start: 30 * ms, End: 31 * ms},
			{Journal: "rank0.journal", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuGraphInstantiate), Start: 32 * ms, End: 40 * ms},
			// rank1 setup (slower startup)
			{Journal: "rank1.journal", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuModuleLoadData), Start: 15 * ms, End: 45 * ms},
			{Journal: "rank1.journal", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuStreamBeginCapture), Start: 50 * ms, End: 51 * ms},
			{Journal: "rank1.journal", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuStreamEndCapture), Start: 60 * ms, End: 61 * ms},
			{Journal: "rank1.journal", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuGraphInstantiate), Start: 62 * ms, End: 70 * ms},
		},
	}
	for i := int64(0); i < 6; i++ {
		recs.Graphs = append(recs.Graphs,
			Activity{Journal: "rank0.journal", Subtype: "graph_trace", GraphID: 1, Start: (50 + i*10) * ms, End: (50 + i*10 + 8) * ms},
			Activity{Journal: "rank1.journal", Subtype: "graph_trace", GraphID: 1, Start: (80 + i*10) * ms, End: (80 + i*10 + 8) * ms},
		)
	}

	cut := DetectWarmup(recs, WarmupOptions{})
	if !cut.Ready {
		t.Fatalf("Ready = false (%s), want true", cut.Reason)
	}
	if cut.UnifiedSteadyStart != 80*ms {
		t.Errorf("UnifiedSteadyStart = %d, want %d", cut.UnifiedSteadyStart, 80*ms)
	}
	if cut.LimitingProcess != "rank1.journal" {
		t.Errorf("LimitingProcess = %q, want rank1.journal", cut.LimitingProcess)
	}
	if !strings.Contains(cut.Reason, "no-CUDA") {
		t.Errorf("Reason = %q, want mention of excluded no-CUDA process", cut.Reason)
	}
	if len(cut.Processes) != 3 {
		t.Fatalf("len(Processes) = %d, want 3", len(cut.Processes))
	}

	byName := map[string]ProcessWarmup{}
	for _, p := range cut.Processes {
		byName[p.Name] = p
	}
	if !byName["launcher.journal"].NoCUDA {
		t.Errorf("launcher.journal NoCUDA = false, want true")
	}
	r0 := byName["rank0.journal"]
	if !r0.Detected || r0.SteadyStart != 50*ms {
		t.Errorf("rank0 = %+v, want Detected=true SteadyStart=%d", r0, 50*ms)
	}
	if r0.Evidence.ModuleLoads != 1 || r0.Evidence.GraphCaptures != 2 || r0.Evidence.GraphInstantiations != 1 {
		t.Errorf("rank0 evidence = %+v", r0.Evidence)
	}
	r1 := byName["rank1.journal"]
	if !r1.Detected || r1.SteadyStart != 80*ms {
		t.Errorf("rank1 = %+v, want Detected=true SteadyStart=%d", r1, 80*ms)
	}
}

func TestDetectWarmupSkipsSlowOutlierReplay(t *testing.T) {
	const ms = int64(1_000_000)
	recs := Records{
		Journals: []Journal{{Name: "rank0.journal", Process: 1, Generation: 1}},
		Calls: []Call{
			{Journal: "rank0.journal", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuGraphInstantiate), Start: 10 * ms, End: 20 * ms},
		},
		Graphs: []Activity{
			// First replay after instantiate is a 60 ms cold warm-up replay.
			{Journal: "rank0.journal", Subtype: "graph_trace", GraphID: 1, Start: 25 * ms, End: 85 * ms},
			// Subsequent 6 replays are steady: 8 ms duration, 10 ms period.
			{Journal: "rank0.journal", Subtype: "graph_trace", GraphID: 1, Start: 100 * ms, End: 108 * ms},
			{Journal: "rank0.journal", Subtype: "graph_trace", GraphID: 1, Start: 110 * ms, End: 118 * ms},
			{Journal: "rank0.journal", Subtype: "graph_trace", GraphID: 1, Start: 120 * ms, End: 128 * ms},
			{Journal: "rank0.journal", Subtype: "graph_trace", GraphID: 1, Start: 130 * ms, End: 138 * ms},
			{Journal: "rank0.journal", Subtype: "graph_trace", GraphID: 1, Start: 140 * ms, End: 148 * ms},
			{Journal: "rank0.journal", Subtype: "graph_trace", GraphID: 1, Start: 150 * ms, End: 158 * ms},
		},
	}

	cut := DetectWarmup(recs, WarmupOptions{})
	if !cut.Ready {
		t.Fatalf("Ready = false (%s), want true", cut.Reason)
	}
	if cut.UnifiedSteadyStart != 100*ms {
		t.Errorf("UnifiedSteadyStart = %d, want %d (after skipping cold replay)", cut.UnifiedSteadyStart, 100*ms)
	}
	p := cut.Processes[0]
	if p.Evidence.SkippedWarmupReplays != 1 || p.Evidence.SteadyReplays != 6 {
		t.Errorf("skipped=%d steady=%d, want 1, 6", p.Evidence.SkippedWarmupReplays, p.Evidence.SteadyReplays)
	}
	if !strings.Contains(p.Reason, "skipped 1 outlier warm-up replay") {
		t.Errorf("Reason = %q, want note about skipped outlier replay", p.Reason)
	}
}

func TestDetectWarmupRefusalsNeverGuessSilently(t *testing.T) {
	const ms = int64(1_000_000)

	tests := []struct {
		name       string
		records    Records
		wantReason string
	}{
		{
			name:       "empty records",
			records:    Records{},
			wantReason: "no process journals or records present",
		},
		{
			name: "setup only no replays",
			records: Records{
				Journals: []Journal{{Name: "r0", Process: 1, Generation: 1}},
				Calls: []Call{
					{Journal: "r0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuModuleLoadData), Start: 1 * ms, End: 5 * ms},
					{Journal: "r0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuGraphInstantiate), Start: 6 * ms, End: 10 * ms},
				},
			},
			wantReason: "no steady-state replays were recorded",
		},
		{
			name: "too few replays after setup",
			records: Records{
				Journals: []Journal{{Name: "r0", Process: 1, Generation: 1}},
				Calls: []Call{
					{Journal: "r0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuGraphInstantiate), Start: 6 * ms, End: 10 * ms},
				},
				Graphs: []Activity{
					{Journal: "r0", Subtype: "graph_trace", Start: 20 * ms, End: 25 * ms},
					{Journal: "r0", Subtype: "graph_trace", Start: 30 * ms, End: 35 * ms},
				},
			},
			wantReason: "only 2 graph_trace replay(s) after setup",
		},
		{
			name: "one rank fails blocks unified cut",
			records: Records{
				Journals: []Journal{
					{Name: "r0", Process: 1, Generation: 1},
					{Name: "r1", Process: 2, Generation: 1},
				},
				Graphs: []Activity{
					{Journal: "r0", Subtype: "graph_trace", Start: 10 * ms, End: 15 * ms},
					{Journal: "r0", Subtype: "graph_trace", Start: 20 * ms, End: 25 * ms},
					{Journal: "r0", Subtype: "graph_trace", Start: 30 * ms, End: 35 * ms},
					// r1 only has 1 replay
					{Journal: "r1", Subtype: "graph_trace", Start: 10 * ms, End: 15 * ms},
				},
			},
			wantReason: "r1",
		},
		{
			name: "chaotic non-steady replays",
			records: Records{
				Journals: []Journal{{Name: "r0", Process: 1, Generation: 1}},
				Graphs: []Activity{
					{Journal: "r0", Subtype: "graph_trace", Start: 10 * ms, End: 11 * ms},
					{Journal: "r0", Subtype: "graph_trace", Start: 20 * ms, End: 80 * ms},
					{Journal: "r0", Subtype: "graph_trace", Start: 200 * ms, End: 202 * ms},
					{Journal: "r0", Subtype: "graph_trace", Start: 205 * ms, End: 350 * ms},
					{Journal: "r0", Subtype: "graph_trace", Start: 900 * ms, End: 901 * ms},
				},
			},
			wantReason: "no steady graph_trace cadence found",
		},
		{
			name: "raw kernels without setup or graphs",
			records: Records{
				Journals: []Journal{{Name: "r0", Process: 1, Generation: 1}},
				Activities: []Activity{
					{Journal: "r0", Subtype: "kernel", Start: 10 * ms, End: 15 * ms},
					{Journal: "r0", Subtype: "kernel", Start: 20 * ms, End: 25 * ms},
					{Journal: "r0", Subtype: "kernel", Start: 30 * ms, End: 35 * ms},
				},
			},
			wantReason: "no graph replays or startup setup boundaries",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cut := DetectWarmup(tt.records, WarmupOptions{})
			if cut.Ready {
				t.Fatalf("Ready = true (UnifiedSteadyStart=%d), want false", cut.UnifiedSteadyStart)
			}
			if cut.UnifiedSteadyStart != 0 {
				t.Errorf("UnifiedSteadyStart = %d, want 0 when Ready=false", cut.UnifiedSteadyStart)
			}
			if !strings.Contains(cut.Reason, tt.wantReason) {
				t.Errorf("Reason = %q, want substring %q", cut.Reason, tt.wantReason)
			}
		})
	}
}

func TestDetectWarmupLifecycleAndJournalDecode(t *testing.T) {
	const ms = uint64(1_000_000)

	// Build a real CDW1 journal via obsjournaltest and decode it through Decode.
	b := obsjournaltest.NewProcess(701, 1).
		Call("driver", uint32(cupti.DriverCBIDCuModuleLoadData), 1, 5*ms, 15*ms, 1).
		Call("driver", uint32(cupti.DriverCBIDCuGraphInstantiate), 1, 20*ms, 30*ms, 2)
	for i := uint64(0); i < 5; i++ {
		st := (40 + i*10) * ms
		corr := uint32(10 + i)
		b.GraphTrace(0, st, st+6*ms, 1, corr).
			GraphNode(0, 1, st+1*ms, st+5*ms, corr, 1)
	}
	journal := b.Finalize()

	recs, err := Decode(map[string][]byte{"worker-process-701-1-capture.journal": journal}, MaxRecords, 1<<20)
	if err != nil {
		t.Fatal(err)
	}

	cut := DetectWarmup(recs, WarmupOptions{})
	if !cut.Ready {
		t.Fatalf("Ready = false (%s), want true", cut.Reason)
	}
	if cut.UnifiedSteadyStart != int64(40*ms) {
		t.Errorf("UnifiedSteadyStart = %d, want %d", cut.UnifiedSteadyStart, 40*ms)
	}

	// Also verify GraphLifecycle fallback when Graphs envelopes are absent.
	lifeRecs := Records{
		Journals: []Journal{{Name: "life.journal", Process: 801, Generation: 1}},
		GraphLifecycle: []GraphEvent{
			{Journal: "life.journal", Kind: "create", Start: 1000, End: 2000, Success: boolPtr(true)},
			{Journal: "life.journal", Kind: "instantiate", Start: 2500, End: 5000, Success: boolPtr(true)},
			{Journal: "life.journal", Kind: "replay", Start: 10_000, End: 14_000, Success: boolPtr(true)},
			{Journal: "life.journal", Kind: "replay", Start: 20_000, End: 24_000, Success: boolPtr(true)},
			{Journal: "life.journal", Kind: "replay", Start: 30_000, End: 34_000, Success: boolPtr(true)},
			{Journal: "life.journal", Kind: "replay", Start: 40_000, End: 44_000, Success: boolPtr(true)},
		},
	}
	lifeCut := DetectWarmup(lifeRecs, WarmupOptions{})
	if !lifeCut.Ready || lifeCut.UnifiedSteadyStart != 10_000 {
		t.Fatalf("lifecycle cut = %+v, want Ready=true UnifiedSteadyStart=10000", lifeCut)
	}
	if lifeCut.Processes[0].Evidence.ReplaySource != "graph_lifecycle" {
		t.Errorf("ReplaySource = %q, want graph_lifecycle", lifeCut.Processes[0].Evidence.ReplaySource)
	}
}
