package telemetry_test

import (
	"bytes"
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
)

func ExampleReadServingContextV2() {
	var b bytes.Buffer
	if err := telemetry.WriteServingContextV2(&b, servingContextV2Fixture(), telemetry.WorkloadLimits{}); err != nil {
		fmt.Println(err)
		return
	}
	raw := b.Bytes()
	_, c, err := telemetry.ReadServingContextV2(bytes.NewReader(raw), servingSource(), telemetry.WorkloadLimits{})
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(len(c.Attempts), c.Batches[0].ID, len(c.Batches[0].Members), c.Transfers[0].TransferID)
	_, _, err = telemetry.ReadServingContext(bytes.NewReader(raw), servingSource(), telemetry.WorkloadLimits{})
	fmt.Println(err)
	// Output:
	// 2 b1 2 t2
	// decode serving context: json: unknown field "routes"
}

func ExampleServingContextV2_V1() {
	s, err := telemetry.SummarizeServingContext(servingContextV2Fixture().V1(), telemetry.WorkloadLimits{})
	fmt.Println(s.Accepted, s.Failed, s.AcceptedOutputTokens, err)
	// Output: 1 1 9007199254740993 <nil>
}
