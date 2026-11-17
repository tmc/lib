package obsevidence_test

import (
	"encoding/json"
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/diag/obsevidence"
	"strings"
)

func ExampleEvidenceValue_UnmarshalJSON() {
	var value obsevidence.EvidenceValue
	err := json.Unmarshal([]byte(`{"class":"unread","number":null,"reason":"provider unavailable"}`), &value)
	fmt.Println(value.Record().Reason, err)
	// Output: provider unavailable <nil>
}

func Example_evidence() {
	var value obsevidence.EvidenceValue
	fmt.Println(value.Record().Reason)
	// Output: not read
}
func ExampleClass() {
	fmt.Println(obsevidence.EvidenceMeasured, obsevidence.Derived, obsevidence.Inferred, obsevidence.Modeled)
	// Output: measured derived inferred modeled
}
func ExampleEvidenceIdentity_Validate() {
	id := obsevidence.EvidenceIdentity{ArtifactDigest: strings.Repeat("1", 64), Entry: "kernel", Target: "sm_70", CompilerKey: strings.Repeat("2", 64), WorkloadKey: strings.Repeat("3", 64)}
	fmt.Println(id.Validate())
	// Output: <nil>
}
func ExampleNewEvidence() {
	n := 0.0
	v, err := obsevidence.NewEvidence(obsevidence.EvidenceRecord{Class: obsevidence.Derived, Number: &n, Basis: "sum of retained records", Source: obsevidence.EvidenceSource{Identity: obsevidence.EvidenceIdentity{ArtifactDigest: strings.Repeat("1", 64), Entry: "kernel", Target: "sm_70", CompilerKey: strings.Repeat("2", 64), WorkloadKey: strings.Repeat("3", 64)}, Producer: "analysis", Locator: "report/1"}})
	fmt.Println(v.Record().Class, *v.Record().Number, err)
	// Output: derived 0 <nil>
}
func ExampleEvidenceValue_Record() {
	var value obsevidence.EvidenceValue
	record := value.Record()
	fmt.Println(record.Number == nil, record.Reason)
	// Output: true not read
}
func ExampleEvidenceValue_MarshalJSON() {
	value, _ := obsevidence.NewEvidence(obsevidence.EvidenceRecord{Reason: "counter unavailable"})
	data, err := value.MarshalJSON()
	var record map[string]any
	_ = json.Unmarshal(data, &record)
	fmt.Println(record["class"], record["number"], record["reason"], err)
	// Output: unread <nil> counter unavailable <nil>
}
func ExampleDecodeEvidence() {
	value, err := obsevidence.DecodeEvidence([]byte(`{"class":"unread","number":null,"reason":"not sampled"}`))
	fmt.Println(value.Record().Reason, err)
	// Output: not sampled <nil>
}
func ExampleEvidenceValue_CheckClaim() {
	n := 12.0
	id := obsevidence.EvidenceIdentity{ArtifactDigest: strings.Repeat("1", 64), Entry: "kernel", Target: "sm_70", CompilerKey: strings.Repeat("2", 64), WorkloadKey: strings.Repeat("3", 64)}
	value, _ := obsevidence.NewEvidence(obsevidence.EvidenceRecord{Class: obsevidence.Inferred, Number: &n, Basis: "static interpretation", Source: obsevidence.EvidenceSource{Identity: id, Producer: "analysis", Locator: "report/1"}})
	fmt.Println(value.CheckClaim(obsevidence.Inferred, id) == nil)
	fmt.Println(value.CheckClaim(obsevidence.EvidenceMeasured, id) == nil)
	// Output:
	// true
	// false
}
func ExampleLoss() {
	loss := obsevidence.Loss{Dropped: 2, Total: 10}
	fmt.Println(loss.Dropped, loss.Total)
	// Output: 2 10
}
func ExampleEvidenceSource() {
	source := obsevidence.EvidenceSource{Identity: obsevidence.EvidenceIdentity{ArtifactDigest: strings.Repeat("1", 64), Entry: "kernel", Target: "sm_70", CompilerKey: strings.Repeat("2", 64), WorkloadKey: strings.Repeat("3", 64)}, Producer: "capture", Locator: "launch/7"}
	fmt.Println(source.Producer, source.Locator)
	// Output: capture launch/7
}
func ExampleEvidenceRecord() {
	record := obsevidence.EvidenceRecord{Reason: "producer unavailable"}
	value, err := obsevidence.NewEvidence(record)
	fmt.Println(value.Record().Reason, err)
	// Output: producer unavailable <nil>
}
func ExampleEvidenceValue() {
	var value obsevidence.EvidenceValue
	fmt.Println(value.Record().Class == obsevidence.Unread)
	// Output: true
}
func ExampleEvidenceIdentity() {
	id := obsevidence.EvidenceIdentity{ArtifactDigest: strings.Repeat("1", 64), Entry: "kernel", Target: "sm_70", CompilerKey: strings.Repeat("2", 64), WorkloadKey: strings.Repeat("3", 64)}
	fmt.Println(id.Entry, id.Target)
	// Output: kernel sm_70
}

func ExampleJudge() {
	plan := []obsevidence.Planned{{Arm: "base", Runs: 2}, {Arm: "target", Runs: 2}}
	runs := []obsevidence.EvidenceRun{
		{Arm: "base", Outcome: obsevidence.Passed},
		{Arm: "base", Outcome: obsevidence.Passed},
		{Arm: "target", Outcome: obsevidence.Passed},
		{Arm: "target", Outcome: obsevidence.Errored, Reason: "exit status 1"},
	}
	j := obsevidence.Judge(plan, runs, nil)
	fmt.Println("VERDICT", j.Verdict)
	for _, a := range j.Arms {
		fmt.Printf("%s: expected %d got %d\n", a.Arm, a.Expected, a.Got)
	}
	// Output:
	// VERDICT INCOMPLETE
	// base: expected 2 got 2
	// target: expected 2 got 1
}

func ExampleEvidenceJudgment_Unqualify() {
	plan := []obsevidence.Planned{{Arm: "base", Runs: 1}, {Arm: "target", Runs: 1}}
	runs := []obsevidence.EvidenceRun{{Arm: "base", Outcome: obsevidence.Passed}, {Arm: "target", Outcome: obsevidence.Passed}}
	j := obsevidence.Judge(plan, runs, nil).Unqualify("shape gate: no kernel carries NVTX application metadata")
	fmt.Println("VERDICT", j.Verdict)
	fmt.Println(j.Reasons[0])
	// Output:
	// VERDICT UNQUALIFIED
	// shape gate: no kernel carries NVTX application metadata
}

func ExampleMedian() {
	fmt.Println(obsevidence.Median([]float64{1.5, 2, 1, 3, 2.5}).Format("%+.2f%%"))
	fmt.Println(obsevidence.Median([]float64{1.5, 2, 1, 3, 2.5, 2}).Format("%+.2f%%"))
	// Output:
	// UNMEASURED (n=5, need 6)
	// +2.00% (n=6)
}
