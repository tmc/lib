package cuptix_test

import (
	"bytes"
	"fmt"

	"github.com/tmc/lib/nvidia/cupti"
	host_perfetto "github.com/tmc/lib/nvidia/x/host/perfetto"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
)

func ExampleWriteRecordWithCallstack() {
	var trace bytes.Buffer
	w := host_perfetto.NewWriter(&trace)
	id, err := w.InternCallstack([]host_perfetto.StackFrame{{Function: "main.launch", File: "main.go", Line: 10}})
	if err != nil {
		fmt.Println(err)
		return
	}
	r := cuptix.ActivityRecord{Kind: cupti.ActivityKindDriver, Name: "cuLaunchKernel", Start: 100, End: 110, Complete: true}
	fmt.Println(cuptix.WriteRecordWithCallstack(w, 1, 100, r, id))
	// Output: <nil>
}
