package obsprofcore_test

import (
	"bytes"
	"context"
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
	"strings"
)

func Example_stack() {
	var output bytes.Buffer
	journal := obsprofcore.NewJournal(&output, obsprofcore.StackLimits{})
	r := obsprofcore.StackRecord{Version: 1, Process: "producer", PID: 1, Language: "go", Attribution: "submission", ExternalKind: 5, ExternalID: 1, Status: "attached", Frames: []obsprofcore.StackFrame{{Function: "main.launch"}}}
	journal.Record(r)
	records, _ := obsprofcore.ReadStackJournal(&output, obsprofcore.StackLimits{})
	fmt.Println(records[0].Frames[0].Function)
	// Output: main.launch
}

func ExampleNewJournal() {
	var output bytes.Buffer
	journal := obsprofcore.NewJournal(&output, obsprofcore.StackLimits{Records: 10})
	fmt.Println(journal != nil)
	// Output: true
}

func ExampleReadStackJournal() {
	records, err := obsprofcore.ReadStackJournal(strings.NewReader(""), obsprofcore.StackLimits{})
	fmt.Println(len(records), err)
	// Output: 0 <nil>
}

func ExampleReadSamples() {
	input := `{"version":1,"type":"sample","process":"generation","pid":1,"session":"session","generation":2,"language":"python","tid":3,"time":100,"clock":"monotonic","status":"clock_unavailable","provenance":"wall_stack_snapshot","frames":[{"function":"work"}]}` + "\n"
	samples, _ := obsprofcore.ReadSamples(strings.NewReader(input), obsprofcore.StackLimits{})
	fmt.Println(samples[0].Provenance)
	// Output: wall_stack_snapshot
}

func ExampleReadGoTraceDebug() {
	input := "M=1 P=0 G=2 StackSample Time=100\nStack=\n\tmain.work @ 0x123\n\t\twork.go:7\n"
	trace, _ := obsprofcore.ReadGoTraceDebug(strings.NewReader(input), obsprofcore.StackRecord{Process: "generation", PID: 1}, obsprofcore.StackLimits{})
	fmt.Println(trace.Samples[0].TraceTime)
	// Output: 100
}

func ExampleGoTraceDecoder_Validate() {
	_, err := new(obsprofcore.GoTraceDecoder).Validate(context.Background(), nil, obsprofcore.GoProducer{})
	fmt.Println(err)
	// Output: go trace decoder not selected
}

func ExampleQualifyGoMonotonic() {
	trace := &obsprofcore.GoTrace{ClockSnapshots: []obsprofcore.ClockSnapshot{{Trace: 100, Monotonic: 110}}, Samples: []obsprofcore.StackSample{{TraceTime: 150}}}
	obsprofcore.QualifyGoMonotonic(trace, "linux", "go1.27.1")
	fmt.Println(trace.Samples[0].Time, trace.ClockUncertaintyNs)
	// Output: 150 64
}

func ExampleWriteCoverage() {
	var b bytes.Buffer
	obsprofcore.WriteCoverage(&b, obsprofcore.StackRecord{Process: "generation", PID: 1, Language: "go"})
	fmt.Println(bytes.Contains(b.Bytes(), []byte(`"final":true`)))
	// Output: true
}

func ExampleGoTraceDecoder_Analyze() {
	_, err := new(obsprofcore.GoTraceDecoder).Analyze(context.Background(), nil, obsprofcore.GoProducer{}, obsprofcore.StackRecord{}, obsprofcore.StackLimits{})
	fmt.Println(err)
	// Output: go trace decoder not selected
}
