package policysearch

import (
	"testing"

	"github.com/tmc/lib/examples/internal/pdsim"
)

func TestNodeThetaEncoding(t *testing.T) {
	tests := []struct {
		in   string
		want NodeTheta
	}{
		{"roles=0P/0D/2M router=least-loaded", NodeTheta{Mixed: 2, Router: "least-loaded"}},
		{"roles=1P/1D/0M", NodeTheta{Prefill: 1, Decode: 1}},
		{"roles=1P/0D/1M", NodeTheta{Prefill: 1, Mixed: 1}},
		{"roles=0P/0D/2M router=pinned(1)", NodeTheta{Mixed: 2, Router: "pinned(1)"}},
		{"dynamic split>=4 merge<=1 router=least-loaded", NodeTheta{Dynamic: true, Split: 4, Merge: 1, Router: "least-loaded"}},
	}
	for _, tt := range tests {
		got, err := ParseNodeTheta(tt.in)
		if err != nil {
			t.Errorf("ParseNodeTheta(%q): %v", tt.in, err)
			continue
		}
		if got != tt.want {
			t.Errorf("ParseNodeTheta(%q) = %+v, want %+v", tt.in, got, tt.want)
		}
		if s := got.String(); s != tt.in {
			t.Errorf("String() = %q, want %q", s, tt.in)
		}
		if _, err := got.Candidate(2); err != nil {
			t.Errorf("%s.Candidate(2): %v", tt.in, err)
		}
	}
}

func TestNodeThetaRejects(t *testing.T) {
	parse := []string{
		"",
		"roles=1P/1D",
		"roles=1P/1D/0Mx",
		"mixed",
		"roles=1P/1D/0M split>=2",
		"dynamic split>=4 router=least-loaded",
		"dynamic split>=x merge<=0 router=least-loaded",
		"dynamic split>=4 split>=5 merge<=0 router=least-loaded",
		"roles=0P/0D/2M speed=fast",
	}
	for _, s := range parse {
		if th, err := ParseNodeTheta(s); err == nil {
			t.Errorf("ParseNodeTheta(%q) = %+v, want error", s, th)
		}
	}
	build := []NodeTheta{
		{Mixed: 2}, // mixed gpus without a router
		{Prefill: 1, Decode: 1, Router: "round-robin"}, // router with no mixed node
		{Prefill: 1, Decode: 0, Mixed: 0},              // roles do not sum to 2
		{Prefill: 2},                                   // nobody decodes
		{Decode: 1, Mixed: 1},                          // decode without prefill
		{Mixed: 2, Router: "random"},                   // unknown router
		{Mixed: 2, Router: "pinned(2)"},                // pinned out of range
		{Dynamic: true, Split: 2, Merge: 2, Router: "least-loaded"},
		{Dynamic: true, Split: 2, Merge: 0},
	}
	for _, th := range build {
		if _, err := th.Candidate(2); err == nil {
			t.Errorf("%s.Candidate(2): want error", th)
		}
	}
	if _, err := (NodeTheta{Mixed: 1, Router: "least-loaded"}).Candidate(1); err == nil {
		t.Error("one gpu: want error")
	}
}

func TestNodeCandidates(t *testing.T) {
	cands, err := NodeCandidates(2)
	if err != nil {
		t.Fatal(err)
	}
	want := []string{
		"roles=0P/0D/2M router=round-robin",
		"roles=0P/0D/2M router=least-loaded",
		"roles=1P/0D/1M",
		"roles=1P/1D/0M",
		"dynamic split>=2 merge<=0 router=least-loaded",
		"dynamic split>=2 merge<=1 router=least-loaded",
		"dynamic split>=4 merge<=0 router=least-loaded",
		"dynamic split>=4 merge<=1 router=least-loaded",
		"dynamic split>=8 merge<=0 router=least-loaded",
		"dynamic split>=8 merge<=1 router=least-loaded",
		"dynamic split>=16 merge<=0 router=least-loaded",
		"dynamic split>=16 merge<=1 router=least-loaded",
	}
	if len(cands) != len(want) {
		t.Fatalf("got %d candidates, want %d", len(cands), len(want))
	}
	for i, c := range cands {
		if c.Name != want[i] {
			t.Errorf("candidate %d = %q, want %q", i, c.Name, want[i])
		}
		th, err := ParseNodeTheta(c.Name)
		if err != nil || th.String() != c.Name {
			t.Errorf("candidate %q does not round-trip: %v", c.Name, err)
		}
	}
	if _, err := NodeCandidates(1); err == nil {
		t.Error("NodeCandidates(1): want error")
	}
}

func TestRoleSwitchThresholds(t *testing.T) {
	p := RoleSwitchPolicy{Split: 4, Merge: 1}
	mixed := pdsim.Allocation{MixedGPUs: 2}
	split := pdsim.Allocation{PrefillGPUs: 1, DecodeGPUs: 1}
	tests := []struct {
		name   string
		cur    pdsim.Allocation
		queued int
		want   pdsim.Allocation
	}{
		{"start below split", pdsim.Allocation{}, 3, mixed},
		{"start at split", pdsim.Allocation{}, 4, split},
		{"mixed below split", mixed, 3, mixed},
		{"mixed at split", mixed, 4, split},
		{"split above merge holds", split, 2, split},
		{"split at merge", split, 1, mixed},
		{"split empty queue", split, 0, mixed},
	}
	for _, tt := range tests {
		got := p.Decide(pdsim.ClusterState{NumGPUs: 2, Level: pdsim.LevelNode, CurrentAllocation: tt.cur, QueuedPrompts: tt.queued})
		if got != tt.want {
			t.Errorf("%s: Decide = %+v, want %+v", tt.name, got, tt.want)
		}
	}
}

// TestNoLoadShiftNoRoleChanges runs a light steady load that never queues
// enough prompts to split: dynamic roles must make zero role changes. The
// same policy under a heavy burst must change roles, so the count can move.
func TestNoLoadShiftNoRoleChanges(t *testing.T) {
	c, err := NodeTheta{Dynamic: true, Split: 8, Merge: 0, Router: "least-loaded"}.Candidate(2)
	if err != nil {
		t.Fatal(err)
	}
	sim := nodeSim(testSLO)
	steady := pdsim.GeneratePoisson(1, 2, 128, pdsim.UniformDist(200, 400), pdsim.FixedDist(128))
	sc, err := sim.Evaluate(c, Cell{Name: "poisson/2rps", Requests: steady})
	if err != nil {
		t.Fatal(err)
	}
	if n := sc.Metrics.ReconfigCount; n != 0 {
		t.Errorf("steady 2 req/s: %d role changes, want 0", n)
	}
	burst := pdsim.GeneratePoisson(1, 200, 128, pdsim.UniformDist(200, 400), pdsim.FixedDist(128))
	sc, err = sim.Evaluate(c, Cell{Name: "poisson/200rps", Requests: burst})
	if err != nil {
		t.Fatal(err)
	}
	if sc.Metrics.ReconfigCount == 0 {
		t.Error("200 req/s burst: no role changes; the control cannot see a change")
	}
}

func TestLane55Arms(t *testing.T) {
	arms := Lane55Arms()
	if len(arms) != 3 {
		t.Fatalf("got %d arms, want 3", len(arms))
	}
	dyn := arms[2].Policy
	tests := []struct {
		name string
		st   pdsim.ClusterState
		want pdsim.Allocation
	}{
		{"quiet", pdsim.ClusterState{}, pdsim.Allocation{MixedGPUs: 2}},
		// The reactive policy asks for 1P/0D/1M here; llama-infer has
		// only mixed and split, so the arm must split.
		{"deep queue", pdsim.ClusterState{QueuedPrompts: 20}, pdsim.Allocation{PrefillGPUs: 1, DecodeGPUs: 1}},
		{"shallow queue", pdsim.ClusterState{QueuedPrompts: 4}, pdsim.Allocation{PrefillGPUs: 1, DecodeGPUs: 1}},
	}
	for _, tt := range tests {
		tt.st.NumGPUs, tt.st.Level = 2, pdsim.LevelNode
		if got := dyn.Decide(tt.st); got != tt.want {
			t.Errorf("%s: Decide = %+v, want %+v", tt.name, got, tt.want)
		}
	}
	sim := nodeSim(testSLO)
	cell := Cell{Name: "var/c64", Requests: pdsim.VarWorkloadPointSet(1, 2), Concurrency: 64}
	for _, a := range arms {
		sc, err := sim.Evaluate(a, cell)
		if err != nil {
			t.Fatal(err)
		}
		if sc.Metrics.NumRequests != len(cell.Requests) {
			t.Errorf("%s completed %d of %d requests", a.Name, sc.Metrics.NumRequests, len(cell.Requests))
		}
	}
}

// TestNodeSearchPerGPUClocks checks that a search with per-GPU clocks runs
// the routed static candidates on them and every other candidate
// lockstep, rather than failing those it cannot clock.
func TestNodeSearchPerGPUClocks(t *testing.T) {
	cands, err := NodeCandidates(2)
	if err != nil {
		t.Fatal(err)
	}
	cfg := pdsim.DefaultSimConfig(nil, pdsim.LevelNode, 2)
	cfg.PerGPUClocks = true
	cell := Cell{Name: "var/c16", Requests: pdsim.VarWorkloadSet(1)[:64], Concurrency: 16}
	res, err := Search(&Simulator{Config: cfg, SLO: testSLO}, cands, []Cell{cell})
	if err != nil {
		t.Fatal(err)
	}
	direct := cfg
	direct.Router = cands[0].Router
	want := pdsim.RunClosedLoop(direct, cands[0].Policy, cell.Requests, cell.Concurrency)
	lock := direct
	lock.PerGPUClocks = false
	lockstep := pdsim.RunClosedLoop(lock, cands[0].Policy, cell.Requests, cell.Concurrency)
	if got := res.Scores[0][0].Metrics; got != want || got == lockstep {
		t.Fatalf("%s: search metrics %+v, per-GPU run %+v, lockstep %+v", cands[0].Name, got, want, lockstep)
	}
}
