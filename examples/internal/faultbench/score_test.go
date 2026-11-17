package faultbench

import (
	"bytes"
	"math"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/examples/internal/itltail"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise/advisecheck"
)

func TestDefaultCauseMap(t *testing.T) {
	m := DefaultCauseMap()
	rules, err := advisecheck.Rules()
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range rules {
		if _, ok := m.Classes(ToolAdvise, r.ID); !ok {
			t.Errorf("advise rule %s unmapped", r.ID)
		}
	}
	itl := []string{itltail.BurstAdmission, itltail.SinglePrompt, itltail.GraphCapture, itltail.HostStall,
		itltail.GPUClockDip, itltail.ClientChunking, itltail.Unjoined}
	for _, c := range itl {
		if _, ok := m.Classes(ToolITL, c); !ok {
			t.Errorf("itltail cause %s unmapped", c)
		}
	}
	if len(m.causes[ToolITL]) != len(itl) {
		t.Errorf("map lists %d itl causes, itltail has %d", len(m.causes[ToolITL]), len(itl))
	}
	// Every fault class must be nameable by some cause of some tool, or
	// the benchmark scores a class no tool can name.
	nameable := make(map[Class]bool)
	for _, tool := range []string{ToolAdvise, ToolITL} {
		for _, classes := range m.causes[tool] {
			if len(classes) == 1 {
				nameable[classes[0]] = true
			}
		}
	}
	for _, c := range Classes[:len(Classes)-1] {
		if !nameable[c] {
			t.Errorf("no cause names %s alone", c)
		}
	}
}

func TestParseCauseMapRejects(t *testing.T) {
	lines := strings.Split(strings.TrimRight(string(causesTSV), "\n"), "\n")
	edit := func(f func([]string) []string) []byte {
		return []byte(strings.Join(f(slices.Clone(lines)), "\n") + "\n")
	}
	tests := []struct {
		name string
		data []byte
	}{
		{"missing advise rule", edit(func(l []string) []string { return slices.Delete(l, 1, 2) })},
		{"extra advise rule", edit(func(l []string) []string { return append(l, "advise\tmade-up\t-") })},
		{"unknown class", edit(func(l []string) []string { return append(l, "itl\tH7\tslow-disk") })},
		{"no-fault as a class", edit(func(l []string) []string { return append(l, "itl\tH7\tno-fault") })},
		{"duplicate", edit(func(l []string) []string { return append(l, l[len(l)-1]) })},
		{"unknown tool", edit(func(l []string) []string { return append(l, "nsys\tx\t-") })},
		{"bad header", edit(func(l []string) []string { l[0] = "a\tb\tc"; return l })},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := ParseCauseMap(tt.data); err == nil {
				t.Error("parsed")
			}
		})
	}
	m, err := ParseCauseMap(edit(func(l []string) []string { return append(l, "itl\tH7\t-") }))
	if err != nil {
		t.Fatal(err)
	}
	if m.SHA256 == DefaultCauseMap().SHA256 {
		t.Error("an edited map has the default digest")
	}
}

func TestFromAdvise(t *testing.T) {
	r := &advise.Report{Items: []advise.Item{
		{Rule: "tensor-path", Severity: advise.SeverityContext},
		{Rule: "spill", Severity: advise.SeverityReadFirst, NoRuntimeAttribution: true},
		{Rule: "kernel-patterns", Severity: advise.SeverityCost, Patterns: []advise.Item{
			{Rule: "stall-mem", Severity: advise.SeverityCost},
			{Rule: "op-base", Severity: advise.SeverityCost},
		}},
		{Rule: "op-base", Severity: advise.SeverityCost},
		{Rule: "iteration-host-sync", Severity: advise.SeverityCost},
	}}
	got := FromAdvise("b001", r)
	want := []string{"stall-mem", "op-base", "iteration-host-sync"}
	if !slices.Equal(got.Causes, want) || got.P99Change != nil || got.Tool != ToolAdvise {
		t.Errorf("FromAdvise = %+v, want causes %v", got, want)
	}
	if got := FromAdvise("b002", &advise.Report{}); got.Causes == nil || len(got.Causes) != 0 {
		t.Errorf("empty report gave causes %#v", got.Causes)
	}
}

func TestFromITL(t *testing.T) {
	data, err := os.ReadFile("testdata/itl_point.json")
	if err != nil {
		t.Fatal(err)
	}
	got, err := FromITL("b001", data)
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"H5_gpu_clock_power_dip", "H2_single_prompt_mixed_cost", "H4_host_or_ipc_stall", "H1_burst_admission_prefill", "H3_cuda_graph_miss_or_capture"}
	if !slices.Equal(got.Causes, want) {
		t.Errorf("causes %v, want %v", got.Causes, want)
	}
	tie, err := FromITL("b002", []byte(`{"tail_above_p95":{"primary_share_pct":{"H4_host_or_ipc_stall":50,"H3_cuda_graph_miss_or_capture":50,"H6_client_sse_chunking":0}}}`))
	if err != nil {
		t.Fatal(err)
	}
	if want := []string{"H3_cuda_graph_miss_or_capture", "H4_host_or_ipc_stall"}; !slices.Equal(tie.Causes, want) {
		t.Errorf("tie causes %v, want %v", tie.Causes, want)
	}
	if _, err := FromITL("b003", []byte(`{"concurrency":4}`)); err == nil {
		t.Error("attribution without a tail decoded")
	}
}

// oracle names, for each class, an advise rule that names it alone, after
// a finding that names no class.
var oracle = map[Class][]string{
	DelayedKernel: {"family-dominance", "op-base"},
	LazyCapture:   {"family-dominance", "iteration-graph-rebuild"},
	ExtraSync:     {"family-dominance", "iteration-host-sync"},
	L2Neighbour:   {"family-dominance", "stall-mem"},
	WrongChunk:    {"family-dominance", "op-prefill-base"},
	NoFault:       {"family-dominance"},
}

func attribute(k *Key, tool string, f func(Fault) []string) []Attribution {
	var out []Attribution
	for _, r := range k.Blinded {
		out = append(out, Attribution{Tool: tool, Run: r.ID, Causes: f(k.Instances[r.Instance])})
	}
	return out
}

func tool(t *testing.T, sc *Scorecard, name string) ToolScore {
	t.Helper()
	for _, ts := range sc.Tools {
		if ts.Tool == name {
			return ts
		}
	}
	t.Fatalf("no score for %s", name)
	return ToolScore{}
}

func TestScore(t *testing.T) {
	k := plantDefault(t, testSeed)
	cmap := DefaultCauseMap()
	var attrs []Attribution
	attrs = append(attrs, attribute(k, ToolAdvise, func(f Fault) []string { return oracle[f.Class] })...)
	// The itl tool always blames the GPU clock, which names two classes.
	attrs = append(attrs, attribute(k, ToolITL, func(Fault) []string {
		return []string{"H5_gpu_clock_power_dip", "H3_cuda_graph_miss_or_capture"}
	})...)
	sc, err := Score(k, cmap, attrs, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	a := tool(t, sc, ToolAdvise)
	if a.InstancesCorrect != 10 || a.FaultInstances != 10 || a.NoFaultCaused != 0 || a.NoFaultScored != 4 {
		t.Errorf("oracle: %d of %d instances, no-fault caused %d of %d", a.InstancesCorrect, a.FaultInstances, a.NoFaultCaused, a.NoFaultScored)
	}
	for _, o := range a.Outcomes {
		if !o.Correct {
			t.Errorf("oracle missed %+v", o)
		}
	}
	itl := tool(t, sc, ToolITL)
	if itl.InstancesCorrect != 0 || itl.NoFaultCaused != 4 {
		t.Errorf("ambiguous tool: %d instances correct, no-fault caused %d", itl.InstancesCorrect, itl.NoFaultCaused)
	}
	for _, o := range itl.Outcomes {
		if o.Named != "H5_gpu_clock_power_dip" || len(o.Classes) != 2 {
			t.Errorf("ambiguous tool outcome %+v", o)
		}
	}
	if sc.Chance != 4 || sc.ChanceOf != 24 {
		t.Errorf("chance %d of %d, want 4 of 24", sc.Chance, sc.ChanceOf)
	}
	var buf bytes.Buffer
	if err := sc.WriteText(&buf); err != nil {
		t.Fatal(err)
	}
	for _, s := range []string{"fault instances named: 10 of 10", "fault instances named: 0 of 10", "no-fault runs given a cause: 4 of 4", "MISS", "GAP"} {
		if !strings.Contains(buf.String(), s) {
			t.Errorf("text lacks %q:\n%s", s, buf.String())
		}
	}
}

// TestScoreWrongClass checks that a cause naming another class, or one
// that names no class at all, is a miss.
func TestScoreWrongClass(t *testing.T) {
	k := plantDefault(t, testSeed)
	attrs := attribute(k, ToolAdvise, func(f Fault) []string {
		switch f.Class {
		case DelayedKernel:
			return oracle[ExtraSync]
		case LazyCapture:
			return []string{"family-dominance"}
		case NoFault:
			return oracle[L2Neighbour]
		}
		return oracle[f.Class]
	})
	sc, err := Score(k, DefaultCauseMap(), attrs, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	a := tool(t, sc, ToolAdvise)
	if a.InstancesCorrect != 6 || a.NoFaultCaused != 4 {
		t.Errorf("%d instances correct, no-fault caused %d; want 6 and 4", a.InstancesCorrect, a.NoFaultCaused)
	}
	for _, c := range a.Classes {
		want := c.Scored
		if c.Class == DelayedKernel || c.Class == LazyCapture || c.Class == NoFault {
			want = 0
		}
		if c.Correct != want {
			t.Errorf("class %s: %d of %d correct, want %d", c.Class, c.Correct, c.Scored, want)
		}
	}
}

// TestScoreControls checks the refusals that keep the analysis from
// grading itself.
func TestScoreControls(t *testing.T) {
	k := plantDefault(t, testSeed)
	cmap := DefaultCauseMap()
	good := attribute(k, ToolAdvise, func(f Fault) []string { return oracle[f.Class] })
	edited, err := ParseCauseMap(append(append([]byte(nil), causesTSV...), "itl\tH7\t-\n"...))
	if err != nil {
		t.Fatal(err)
	}
	blinded, held := k.Blinded[0].ID, k.HeldOut[0].ID
	tests := []struct {
		name     string
		cmap     *CauseMap
		attrs    []Attribution
		measured map[string]float64
		void     map[string]bool
	}{
		{"map edited after planting", edited, good, nil, nil},
		{"held-out run analysed", cmap, append(slices.Clone(good), Attribution{Tool: ToolAdvise, Run: held, Causes: []string{}}), nil, nil},
		{"analysed run measured", cmap, good, map[string]float64{blinded: 11}, nil},
		{"unknown run measured", cmap, good, map[string]float64{"h999": 11}, nil},
		{"unknown run attributed", cmap, append(slices.Clone(good), Attribution{Tool: ToolAdvise, Run: "b999"}), nil, nil},
		{"run attributed twice", cmap, append(slices.Clone(good), good[0]), nil, nil},
		{"unmapped cause", cmap, append(slices.Clone(good[1:]), Attribution{Tool: ToolAdvise, Run: blinded, Causes: []string{"made-up"}}), nil, nil},
		{"held-out run voided", cmap, good, nil, map[string]bool{held: true}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := Score(k, tt.cmap, tt.attrs, tt.measured, tt.void); err == nil {
				t.Error("scored")
			}
		})
	}
}

func TestScoreVoidAndNotRun(t *testing.T) {
	k := plantDefault(t, testSeed)
	attrs := attribute(k, ToolAdvise, func(f Fault) []string { return oracle[f.Class] })
	void := map[string]bool{attrs[0].Run: true}
	missing := attrs[1].Run
	sc, err := Score(k, DefaultCauseMap(), attrs[2:], nil, void)
	if err != nil {
		t.Fatal(err)
	}
	a := tool(t, sc, ToolAdvise)
	var nVoid, nNotRun, nScored int
	for _, c := range a.Classes {
		nVoid += c.Void
		nNotRun += c.NotRun
		nScored += c.Scored
	}
	if nVoid != 1 || nNotRun != 1 || nScored != len(k.Blinded)-2 {
		t.Errorf("void %d, not run %d, scored %d", nVoid, nNotRun, nScored)
	}
	for _, o := range a.Outcomes {
		if o.Run == attrs[0].Run && (!o.Void || o.Correct) || o.Run == missing && (!o.NotRun || o.Correct) {
			t.Errorf("outcome %+v", o)
		}
	}
	if !slices.Equal(sc.Void, []string{attrs[0].Run}) || sc.ChanceOf != len(k.Blinded)-1 {
		t.Errorf("void %v, chance of %d", sc.Void, sc.ChanceOf)
	}
}

func TestEffect(t *testing.T) {
	k := plantDefault(t, testSeed)
	inst := k.HeldOut[0].Instance
	measured := make(map[string]float64)
	for _, r := range k.HeldOut {
		if r.Instance != inst {
			continue
		}
		v := 20.0 // fault
		if r.Arm == ArmBase {
			v = 10.0 + float64(len(measured))*0.1
		}
		measured[r.ID] = v
	}
	// Base runs are 10.0 and 10.3 (first and fourth of the block), so the
	// base median is 10.15 and the change 20/10.15 - 1.
	wantChange := 20/10.15 - 1
	wantAA := 0.3 / 10.15
	tests := []struct {
		name   string
		pred   *float64
		within bool
	}{
		{"exact", ptr(wantChange), true},
		{"inside 10%", ptr(wantChange * 1.09), true},
		{"outside 10%", ptr(wantChange * 1.11), false},
		{"wrong sign", ptr(-wantChange), false},
		{"no prediction", nil, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var attrs []Attribution
			for _, r := range k.Blinded {
				attrs = append(attrs, Attribution{Tool: ToolAdvise, Run: r.ID, Causes: oracle[k.Instances[r.Instance].Class], P99Change: tt.pred})
			}
			sc, err := Score(k, DefaultCauseMap(), attrs, measured, nil)
			if err != nil {
				t.Fatal(err)
			}
			for _, e := range tool(t, sc, ToolAdvise).Effects {
				if e.Instance != inst {
					if !math.IsNaN(e.Measured) || e.Within {
						t.Errorf("unmeasured instance %d: %+v", e.Instance, e)
					}
					continue
				}
				if math.Abs(e.Measured-wantChange) > 1e-12 || math.Abs(e.AASpread-wantAA) > 1e-12 || e.BaseRuns != 2 || e.FaultRuns != 2 {
					t.Errorf("measured %v aa %v runs %d/%d, want %v %v 2/2", e.Measured, e.AASpread, e.BaseRuns, e.FaultRuns, wantChange, wantAA)
				}
				if e.Within != tt.within {
					t.Errorf("within %v, want %v (%+v)", e.Within, tt.within, e)
				}
				if tt.pred == nil && (e.Predictions != 0 || e.Gaps != 2) {
					t.Errorf("no prediction: %d predictions, %d gaps", e.Predictions, e.Gaps)
				}
			}
		})
	}
	// One base run short leaves the effect unmeasured.
	for _, r := range k.HeldOut {
		if r.Instance == inst && r.Arm == ArmBase {
			delete(measured, r.ID)
			break
		}
	}
	attrs := attribute(k, ToolAdvise, func(f Fault) []string { return oracle[f.Class] })
	attrs[0].P99Change = ptr(0.5)
	sc, err := Score(k, DefaultCauseMap(), attrs, measured, nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range tool(t, sc, ToolAdvise).Effects {
		if e.Instance == inst && (!math.IsNaN(e.Measured) || e.Within) {
			t.Errorf("one base run: %+v", e)
		}
	}
}

func ptr(v float64) *float64 { return &v }

func TestServebenchP99(t *testing.T) {
	tests := []struct {
		name string
		data string
		want float64
		ok   bool
	}{
		{"valid", `{"points":[{"concurrency":4,"valid":true,"summary":{"itl":{"n":9,"p99":0.5}}},{"concurrency":16,"valid":true,"summary":{"itl":{"n":9,"p99":0.0247}}}]}`, 24.7, true},
		{"invalid", `{"points":[{"concurrency":16,"valid":false,"invalid":"errors","summary":null}]}`, 0, false},
		{"invalid with summary", `{"points":[{"concurrency":16,"valid":false,"invalid":"errors","summary":{"itl":{"n":9,"p99":0.5}}}]}`, 0, false},
		{"no samples", `{"points":[{"concurrency":16,"valid":true,"summary":{"itl":{"n":0,"p99":0}}}]}`, 0, false},
		{"absent", `{"points":[{"concurrency":4,"valid":true,"summary":{"itl":{"n":9,"p99":0.5}}}]}`, 0, false},
		{"twice", `{"points":[{"concurrency":16,"valid":true,"summary":{"itl":{"n":9,"p99":0.5}}},{"concurrency":16,"valid":true,"summary":{"itl":{"n":9,"p99":0.5}}}]}`, 0, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := ServebenchP99([]byte(tt.data), 16)
			if (err == nil) != tt.ok || tt.ok && math.Abs(got-tt.want) > 1e-9 {
				t.Errorf("ServebenchP99 = %v, %v; want %v ok %v", got, err, tt.want, tt.ok)
			}
		})
	}
}

// TestScoreInstanceNeedsEveryRun checks that an instance counts as named
// only when every one of its scored runs named it.
func TestScoreInstanceNeedsEveryRun(t *testing.T) {
	k := plantDefault(t, testSeed)
	seen := make(map[int]bool)
	var attrs []Attribution
	for _, r := range k.Blinded {
		causes := oracle[k.Instances[r.Instance].Class]
		if k.Instances[r.Instance].Class == ExtraSync && !seen[r.Instance] {
			causes = oracle[NoFault] // the first run of each misses
		}
		seen[r.Instance] = true
		attrs = append(attrs, Attribution{Tool: ToolAdvise, Run: r.ID, Causes: causes})
	}
	sc, err := Score(k, DefaultCauseMap(), attrs, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if a := tool(t, sc, ToolAdvise); a.InstancesCorrect != 8 {
		t.Errorf("%d instances named, want 8", a.InstancesCorrect)
	}
}

// TestScoreNullGate checks that a tool claims only when it beats the
// planted classes shuffled among its runs.
func TestScoreNullGate(t *testing.T) {
	k := plantDefault(t, testSeed)
	byClass := func(f func(Fault) []string) []Attribution { return attribute(k, ToolAdvise, f) }
	tests := []struct {
		name  string
		attrs []Attribution
		claim bool
	}{
		{"oracle", byClass(func(f Fault) []string { return oracle[f.Class] }), true},
		{"always no fault", byClass(func(Fault) []string { return oracle[NoFault] }), false},
		{"always one class", byClass(func(Fault) []string { return oracle[ExtraSync] }), false},
		{"ambiguous", attribute(k, ToolITL, func(Fault) []string { return []string{"H5_gpu_clock_power_dip"} }), false},
	}
	for _, tt := range tests {
		sc, err := Score(k, DefaultCauseMap(), tt.attrs, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		g := sc.Tools[0].Null
		if g.Claim != tt.claim || len(g.Nulls) != NullRuns || g.Alpha != NullAlpha {
			t.Errorf("%s: accuracy %.3f, %d of %d nulls at least, claim %v; want claim %v", tt.name, g.Score, g.AtLeast, len(g.Nulls), g.Claim, tt.claim)
		}
		var buf bytes.Buffer
		if err := sc.WriteText(&buf); err != nil {
			t.Fatal(err)
		}
		want := "null gate: NO CLAIM"
		if tt.claim {
			want = "null gate: CLAIM"
		}
		if !strings.Contains(buf.String(), want) {
			t.Errorf("%s: text lacks %q:\n%s", tt.name, want, buf.String())
		}
	}

	// With every run void there is nothing to gate.
	void := make(map[string]bool)
	for _, r := range k.Blinded {
		void[r.ID] = true
	}
	sc, err := Score(k, DefaultCauseMap(), byClass(func(f Fault) []string { return oracle[f.Class] }), nil, void)
	if err != nil {
		t.Fatal(err)
	}
	if g := sc.Tools[0].Null; g.Nulls != nil || g.Claim {
		t.Errorf("all void: null gate %+v", g)
	}
}

func TestPredictions(t *testing.T) {
	k := plantDefault(t, testSeed)
	cmap := DefaultCauseMap()
	attrs := attribute(k, ToolAdvise, func(f Fault) []string { return oracle[f.Class] })
	attrs = append(attrs, Attribution{Tool: ToolITL, Run: k.Blinded[0].ID, Causes: []string{"H5_gpu_clock_power_dip"}})
	p, err := Predictions(cmap, attrs)
	if err != nil {
		t.Fatal(err)
	}
	sc, err := Score(k, cmap, attrs, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, ts := range sc.Tools {
		for _, o := range ts.Outcomes {
			got, ok := p[ts.Tool+"/"+o.Run]
			if o.NotRun != !ok || ok && (got == string(o.Planted.Class)) != o.Correct {
				t.Errorf("%s %s: prediction %q, outcome %+v", ts.Tool, o.Run, got, o)
			}
		}
	}
	if p[ToolITL+"/"+k.Blinded[0].ID] != Ambiguous || len(p) != len(k.Blinded)+1 {
		t.Errorf("predictions %v", p)
	}
	for name, bad := range map[string][]Attribution{
		"unmapped cause": {{Tool: ToolAdvise, Run: "b001", Causes: []string{"made-up"}}},
		"twice":          {attrs[0], attrs[0]},
	} {
		if _, err := Predictions(cmap, bad); err == nil {
			t.Errorf("%s: Predictions succeeded", name)
		}
	}
}
