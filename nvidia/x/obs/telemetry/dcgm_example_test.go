package telemetry_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
	"strings"
)

func ExampleReadDCGMJSON() {
	report, err := telemetry.ReadDCGMJSON(strings.NewReader(`{"metadata":{"version":"4.6.1"},"DCGM Diagnostic":{}}`), telemetry.DCGMLimits{})
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(report.Version, report.CategoriesAvailable)
	// Output: 4.6.1 false
}
