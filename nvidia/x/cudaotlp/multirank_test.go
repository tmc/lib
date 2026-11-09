package cudaotlp

import (
	"fmt"
	"testing"
)

func collectiveFixture() CollectiveTrace {
	return CollectiveTrace{Capture: "capture", Communicator: "comm", Operation: "allreduce", Expected: []int{0, 1}, Ranks: []CollectiveRank{
		{Clock: RankClock{Rank: 0, Device: 0, Domain: "host/unix", Calibration: "gpu0", UncertaintyNs: 5}, Arrival: 100, DataReady: 160, Completion: 200},
		{Clock: RankClock{Rank: 1, Device: 1, Domain: "host/unix", Calibration: "gpu1", UncertaintyNs: 7}, Arrival: 150, DataReady: 160, Completion: 210},
	}}
}

func TestCollectiveResolution(t *testing.T) {
	for _, tt := range []struct {
		name              string
		change            func(*CollectiveTrace)
		wantErr, resolved bool
	}{
		{name: "delayed rank", resolved: true},
		{name: "incomplete", change: func(r *CollectiveTrace) { r.Expected = append(r.Expected, 2) }},
		{name: "unknown uncertainty", change: func(r *CollectiveTrace) { r.Ranks[0].Clock.UncertaintyNs = 0 }},
		{name: "below uncertainty", change: func(r *CollectiveTrace) { r.Ranks[0].Arrival = 149 }},
		{name: "tie", change: func(r *CollectiveTrace) { r.Ranks[0].Arrival = 150 }},
		{name: "clock mismatch", change: func(r *CollectiveTrace) { r.Ranks[0].Clock.Domain = "another-host" }, wantErr: true},
		{name: "missing mapping", change: func(r *CollectiveTrace) { r.Ranks[0].Clock.Calibration = "" }, wantErr: true},
		{name: "duplicate", change: func(r *CollectiveTrace) { r.Ranks[1].Clock.Rank = 0 }, wantErr: true},
		{name: "reversed", change: func(r *CollectiveTrace) { r.Ranks[0].DataReady = 99 }, wantErr: true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			r := collectiveFixture()
			if tt.change != nil {
				tt.change(&r)
			}
			s, err := CollectiveSpans("0123456789abcdef0123456789abcdef", "", r)
			if (err != nil) != tt.wantErr {
				t.Fatalf("error %v", err)
			}
			if err != nil {
				return
			}
			_, ok := s[0].Attrs["collective.wait_for_last_rank_ns"]
			if ok != tt.resolved {
				t.Fatalf("resolved %v attrs %v", ok, s[0].Attrs)
			}
			if _, ok := s[0].Attrs["collective.last_rank"]; ok != tt.resolved {
				t.Fatalf("last rank presence %v", s[0].Attrs)
			}
			if s[0].Attrs["collective.last_rank_unresolved"] != !tt.resolved {
				t.Fatal(s[0].Attrs)
			}
			if tt.name == "incomplete" && s[0].Attrs["collective.complete"] != false {
				t.Fatal("missing peer marked complete")
			}
			if tt.resolved && s[0].Attrs["collective.wait_uncertainty_ns"] != uint64(12) {
				t.Fatal(s[0].Attrs)
			}
			if _, err := InspectExport(s); err != nil {
				t.Fatal(err)
			}
			if tt.resolved {
				if s[0].Attrs["collective.wait_for_last_rank_ns"] != uint64(50) || s[0].Attrs["collective.last_rank"] != 1 {
					t.Fatal(s[0].Attrs)
				}
			}
			if _, err := MarshalTraces(s, nil); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func ExampleCollectiveSpans() {
	spans, err := CollectiveSpans("0123456789abcdef0123456789abcdef", "", collectiveFixture())
	fmt.Println(err, len(spans), spans[0].Attrs["collective.last_rank"])
	// Output: <nil> 2 1
}

func TestAnalyzeRankStep(t *testing.T) {
	r := collectiveFixture()
	ranks := []RankStep{{Clock: r.Ranks[0].Clock, Operations: []RankOperation{{"matmul", 100, 200}, {"reduce", 200, 300}}}, {Clock: r.Ranks[1].Clock, Operations: []RankOperation{{"matmul", 100, 250}, {"reduce", 250, 360}}}}
	got, err := AnalyzeRankStep(ranks)
	if err != nil || !got.Resolved || got.Rank != 1 || got.Operation != "matmul" {
		t.Fatalf("%+v %v", got, err)
	}
	ranks[1].Clock.UncertaintyNs = 100
	got, err = AnalyzeRankStep(ranks)
	if err != nil || got.Resolved || got.Rank != -1 || got.LeadNs != 0 {
		t.Fatalf("%+v %v", got, err)
	}
	ranks[1].Clock.Domain = "other"
	if _, err = AnalyzeRankStep(ranks); err == nil {
		t.Fatal("accepted mismatched clock")
	}
}

func ExampleAnalyzeRankStep() {
	c := RankClock{Domain: "host/unix", Calibration: "retained", UncertaintyNs: 1}
	a, b := c, c
	b.Rank = 1
	b.Device = 1
	b.Calibration = "other"
	result, err := AnalyzeRankStep([]RankStep{{Clock: a, Operations: []RankOperation{{"compute", 100, 200}}}, {Clock: b, Operations: []RankOperation{{"compute", 100, 240}}}})
	fmt.Println(err, result.Resolved, result.Rank, result.Operation)
	// Output: <nil> true 1 compute
}

func ExampleRankStepSpans() {
	c := RankClock{Domain: "host/unix", Calibration: "retained", UncertaintyNs: 1}
	a, b := c, c
	b.Rank = 1
	b.Device = 1
	b.Calibration = "other"
	spans, err := RankStepSpans("0123456789abcdef0123456789abcdef", "", "capture", 0, []RankStep{{Clock: a, Operations: []RankOperation{{"compute", 100, 200}}}, {Clock: b, Operations: []RankOperation{{"compute", 100, 240}}}})
	fmt.Println(err, len(spans), spans[0].Attrs["rank.straggler"])
	// Output: <nil> 4 1
}

func TestRankClockReceiptBinding(t *testing.T) {
	r := collectiveFixture()
	r.Ranks[1].Clock.Calibration = r.Ranks[0].Clock.Calibration
	if _, err := CollectiveSpans("0123456789abcdef0123456789abcdef", "", r); err == nil {
		t.Fatal("shared receipt on different devices accepted")
	}
	ranks := resourceRanks()
	ranks[1].Clock.Calibration = ranks[0].Clock.Calibration
	if _, err := AnalyzeRankStep(ranks); err == nil {
		t.Fatal("step shared receipt on different devices accepted")
	}
	r.Ranks[1].Clock.Device = r.Ranks[0].Clock.Device
	r.Ranks[1].Arrival = 108
	r.Ranks[1].Clock.UncertaintyNs = 5
	spans, err := CollectiveSpans("0123456789abcdef0123456789abcdef", "", r)
	if err != nil || spans[0].Attrs["collective.wait_uncertainty_ns"] != uint64(0) || spans[0].Attrs["collective.last_rank"] != 1 {
		t.Fatalf("shared clock offset did not cancel: %v %v", spans, err)
	}
	ranks[1].Clock.Device = ranks[0].Clock.Device
	ranks[0].Clock.UncertaintyNs = 5
	ranks[1].Clock.UncertaintyNs = 5
	ranks[1].Operations[0].End = 208
	got, err := AnalyzeRankStep(ranks)
	if err != nil || !got.Resolved || got.UncertaintyNs != 0 || got.LeadNs != 8 {
		t.Fatalf("shared step clock: %+v %v", got, err)
	}
}

func TestRankThirdPeerUncertainty(t *testing.T) {
	for _, uncertainty := range []uint64{0, 500} {
		ranks := resourceRanks()
		third := RankStep{Clock: RankClock{Rank: 2, Device: 4, Domain: "host/unix", Calibration: "third", UncertaintyNs: uncertainty}, Operations: []RankOperation{{"compute", 100, 190}}}
		got, err := AnalyzeRankStep(append(ranks, third))
		if err != nil || got.Resolved || got.Rank != -1 || got.LeadNs != 0 {
			t.Fatalf("third uncertainty %d: %+v %v", uncertainty, got, err)
		}
	}
}

func TestGrowthBelowUncertainty(t *testing.T) {
	ranks := resourceRanks()
	ranks[0].Clock.UncertaintyNs = 5
	ranks[1].Clock.UncertaintyNs = 5
	ranks[0].Operations = []RankOperation{{"first", 100, 200}, {"second", 200, 300}}
	ranks[1].Operations = []RankOperation{{"first", 100, 215}, {"second", 215, 330}}
	got, err := AnalyzeRankStep(ranks)
	if err != nil || !got.Resolved || got.LeadNs != 30 || got.Operation != "" {
		t.Fatalf("sub-2u growth resolved: %+v %v", got, err)
	}
}

func TestSingleRankStep(t *testing.T) {
	ranks := resourceRanks()[:1]
	spans, err := RankStepSpans("0123456789abcdef0123456789abcdef", "", "capture", 0, ranks)
	if err != nil || len(spans) != 2 || spans[0].Attrs["rank.straggler_unresolved"] != true {
		t.Fatalf("single rank: %v %v", spans, err)
	}
	if _, ok := spans[0].Attrs["rank.straggler"]; ok {
		t.Fatal("single rank named straggler")
	}
	if _, err := InspectExport(spans); err != nil {
		t.Fatal(err)
	}
}
