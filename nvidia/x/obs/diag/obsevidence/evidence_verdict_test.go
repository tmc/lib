package obsevidence

import (
	"slices"
	"testing"
)

func TestJudge(t *testing.T) {
	plan := []Planned{{"base", 2}, {"target", 2}}
	pass := func(arm string) EvidenceRun { return EvidenceRun{Arm: arm, Outcome: Passed} }
	tests := []struct {
		name     string
		plan     []Planned
		runs     []EvidenceRun
		failures []string
		want     EvidenceVerdict
		target   ArmCount
	}{
		{"complete", plan, []EvidenceRun{pass("base"), pass("base"), pass("target"), pass("target")}, nil, Complete, ArmCount{"target", 2, 2, 0, 0, 0}},
		{"missing run", plan, []EvidenceRun{pass("base"), pass("base"), pass("target")}, nil, Incomplete, ArmCount{"target", 2, 1, 0, 0, 1}},
		{"errored run", plan, []EvidenceRun{pass("base"), pass("base"), pass("target"), {Arm: "target", Outcome: Errored, Reason: "exit status 1"}}, nil, Incomplete, ArmCount{"target", 2, 1, 0, 1, 0}},
		{"failed check", plan, []EvidenceRun{pass("base"), pass("base"), pass("target"), {Arm: "target", Outcome: Failed, Reason: "stdout differs"}}, nil, Fail, ArmCount{"target", 2, 1, 1, 0, 0}},
		{"failed beats missing", plan, []EvidenceRun{pass("base"), {Arm: "target", Outcome: Failed}}, nil, Fail, ArmCount{"target", 2, 0, 1, 0, 1}},
		{"failure outside runs", plan, []EvidenceRun{pass("base"), pass("base"), pass("target"), pass("target")}, []string{"postflight: agent changed"}, Fail, ArmCount{"target", 2, 2, 0, 0, 0}},
		{"surplus run", plan, []EvidenceRun{pass("base"), pass("base"), pass("target"), pass("target"), pass("target")}, nil, Fail, ArmCount{"target", 2, 3, 0, 0, 0}},
		{"unplanned arm", plan, []EvidenceRun{pass("base"), pass("base"), pass("target"), pass("target"), pass("control")}, nil, Fail, ArmCount{"target", 2, 2, 0, 0, 0}},
		{"unknown outcome", plan, []EvidenceRun{pass("base"), pass("base"), pass("target"), {Arm: "target", Outcome: "skipped"}}, nil, Fail, ArmCount{"target", 2, 1, 0, 0, 1}},
		{"empty plan", nil, nil, nil, Incomplete, ArmCount{}},
		{"zero planned", []Planned{{"base", 0}}, nil, nil, Fail, ArmCount{}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			j := Judge(tt.plan, tt.runs, tt.failures)
			if j.Verdict != tt.want {
				t.Errorf("verdict %s, want %s (reasons %q)", j.Verdict, tt.want, j.Reasons)
			}
			if j.Verdict != Complete && len(j.Reasons) == 0 {
				t.Errorf("verdict %s with no reason", j.Verdict)
			}
			if tt.target.Arm != "" {
				i := slices.IndexFunc(j.Arms, func(a ArmCount) bool { return a.Arm == "target" })
				if i < 0 || j.Arms[i] != tt.target {
					t.Errorf("arms %+v, want target %+v", j.Arms, tt.target)
				}
			}
		})
	}
}

// TestUnqualify: a check that could not be evaluated turns COMPLETE into
// UNQUALIFIED, never into a pass, and leaves FAIL and INCOMPLETE standing.
func TestUnqualify(t *testing.T) {
	plan := []Planned{{"base", 1}}
	tests := []struct {
		name string
		runs []EvidenceRun
		want EvidenceVerdict
	}{
		{"complete", []EvidenceRun{{Arm: "base", Outcome: Passed}}, Unqualified},
		{"incomplete", nil, Incomplete},
		{"fail", []EvidenceRun{{Arm: "base", Outcome: Failed, Reason: "stdout differs"}}, Fail},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			j := Judge(plan, tt.runs, nil)
			before := len(j.Reasons)
			u := j.Unqualify("shape gate not evaluated")
			if u.Verdict != tt.want || len(u.Reasons) != before+1 || u.Reasons[before] != "shape gate not evaluated" {
				t.Errorf("verdict %s reasons %q, want %s and the reason added", u.Verdict, u.Reasons, tt.want)
			}
			if len(j.Reasons) != before {
				t.Errorf("Unqualify changed its receiver's reasons: %q", j.Reasons)
			}
		})
	}
}

func TestMedian(t *testing.T) {
	tests := []struct {
		name   string
		values []float64
		status string
		median float64
	}{
		{"five", []float64{1, 2, 3, 4, 5}, StatusUnmeasured, 0},
		{"six", []float64{6, 1, 5, 2, 4, 3}, StatusMeasured, 3.5},
		{"seven", []float64{7, 1, 6, 2, 5, 3, 4}, StatusMeasured, 4},
		{"none", nil, StatusUnmeasured, 0},
		{"nan", []float64{1, 2, 3, 4, 5, 6, nan()}, StatusUnmeasured, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := Median(tt.values)
			if s.Status != tt.status || s.N != len(tt.values) || s.Need != MinRuns {
				t.Fatalf("Median = %+v, want status %s n=%d", s, tt.status, len(tt.values))
			}
			if tt.status == StatusUnmeasured {
				if s.Median != nil || s.Reason == "" {
					t.Errorf("unmeasured carries median %v, reason %q", s.Median, s.Reason)
				}
				return
			}
			if s.Median == nil || *s.Median != tt.median {
				t.Errorf("median %v, want %g", s.Median, tt.median)
			}
		})
	}
}

func nan() float64 { var z float64; return z / z }
