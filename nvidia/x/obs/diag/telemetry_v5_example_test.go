package diag_test

import (
	"bytes"
	"context"
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/diag"
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
)

func ExampleDiagnoseTelemetry_v5() {
	// A valid format and exact value do not supply independent evidence links.
	var stream bytes.Buffer
	writer := telemetry.NewWriter(&stream, telemetry.CollectorConfig{})
	manifest := telemetry.Manifest{SchemaVersion: telemetry.SchemaVersionV5,
		RunID: "example", Devices: []telemetry.DeviceMetadata{{UUID: "GPU-example"}}}
	if err := writer.WriteManifest(&manifest); err != nil {
		fmt.Println(err)
		return
	}
	value := uint64(1<<53 + 1)
	sample := telemetry.Sample{Seq: 1, QueryStartNanos: 1, QueryEndNanos: 2,
		Readings: []telemetry.Reading{{Name: "counter", DeviceUUID: "GPU-example",
			Evidence: telemetry.EvidenceMeasured, Number: &telemetry.Number{Uint: &value},
			Observation: &telemetry.Observation{Kind: "gauge", SourceClass: "synthetic",
				Observer: telemetry.Observer{SamplingCoverage: &telemetry.SamplingCoverage{Status: "unknown"}}}}}}
	if err := writer.WriteSample(&sample); err != nil {
		fmt.Println(err)
		return
	}
	manifest.IsComplete, manifest.TotalSamples = true, 1
	if err := writer.WriteManifest(&manifest); err != nil {
		fmt.Println(err)
		return
	}
	if _, _, _, err := telemetry.ReadStreamStrict(bytes.NewReader(stream.Bytes()), 1<<20); err != nil {
		fmt.Println(err)
		return
	}
	result, err := diag.DiagnoseTelemetry(context.Background(), bytes.NewReader(stream.Bytes()), diag.TelemetryOptions{})
	if err != nil {
		fmt.Println(err)
		return
	}
	finding := result.Observations[0]
	fmt.Println(*finding.Reading.Number.Uint)
	fmt.Println(finding.Finding.Admission.Status, finding.Finding.Admission.Reason)
	// Output:
	// 9007199254740993
	// withheld missing or mismatched workload identity
}
