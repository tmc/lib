package telemetry_test

import (
	"bytes"
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
	"strings"
)

func ExampleWriteTrainingWorkloadOTLP_mlflow() {
	// Declared example; the regression uses an actual SDK file-store response.
	source := telemetry.WorkloadSource{Provider: "mlflow", Version: "2.22.0", RunID: "example", ClockDomain: "unix_utc"}
	e, err := telemetry.ReadMLflowHistory(strings.NewReader(`{"metrics":[{"key":"loss","value":0.5,"timestamp":1700000000000,"step":0}]}`), source, telemetry.WorkloadLimits{})
	if err != nil {
		panic(err)
	}
	var out bytes.Buffer
	err = telemetry.WriteTrainingWorkloadOTLP(&out, e, telemetry.TrainingWorkloadOTLPOptions{UnixClockProvenance: "caller-declared historical Unix milliseconds, no synchronization proof"})
	fmt.Println(err, strings.Contains(out.String(), `"timeUnixNano":"1700000000000000000"`), strings.Contains(out.String(), "supplied_page_only"))
	// Output:
	// <nil> true true
}
