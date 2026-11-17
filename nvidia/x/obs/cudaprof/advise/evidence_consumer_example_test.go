package advise_test

import (
	"encoding/json"
	"fmt"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/diag/obsevidence"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

func ExampleAnalyzeWithEvidence() {
	// An incomplete source is refused, even if the capture carries a number.
	cap := &obsprofcore.Capture{Profile: &profile.Profile{SampleType: []*profile.ValueType{{Type: "kernel_time", Unit: "nanoseconds"}}}}
	_, err := advise.AnalyzeWithEvidence(cap, obsevidence.EvidenceSource{})
	fmt.Println(err != nil)
	// Output: true
}

func ExampleAnalyze_classifiedShare() {
	// Compiler-only input has no profile or complete artifact/compiler identity.
	cap := &obsprofcore.Capture{Files: map[string][]byte{"remarks.yaml": []byte(`--- !Failure
Pass: Memory
Name: RemarkMemoryTmaLoadFailed
Function: kernel
Args:
  - Remark: example finding
...
`)}}
	report, err := advise.Analyze(cap)
	if err != nil {
		fmt.Println(err)
		return
	}
	text, err := report.JSON()
	if err != nil {
		fmt.Println(err)
		return
	}
	var decoded advise.Report
	if err := json.Unmarshal([]byte(text), &decoded); err != nil {
		fmt.Println(err)
		return
	}
	r := decoded.Items[0].ClassifiedShare.Record()
	fmt.Println(r.Number == nil, r.Reason)
	// Output: true profile unavailable
}
