package nvtelemetry_test

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"

	telemetry "github.com/tmc/lib/nvidia/x/nvtelemetry"
)

func TestExportEvidenceReceiver(t *testing.T) {
	for _, evidence := range []string{telemetry.EvidenceMeasured, telemetry.EvidenceDerived} {
		for _, known := range []bool{false, true} {
			r := telemetry.Reading{Name: "power_milliwatts", Unit: "milliwatts", DeviceUUID: "GPU-a", Evidence: evidence, Value: 12500, TimestampUnix: 100, HasWallClockUncertainty: known}
			opts := telemetry.ExportOptions{ClockDomain: "collector", HasClockCalibration: known}
			var b bytes.Buffer
			if err := telemetry.WriteOTLPMetrics(&b, []telemetry.Reading{r}, opts); err != nil {
				t.Fatal(err)
			}
			var request struct {
				ResourceMetrics []struct {
					ScopeMetrics []struct {
						Metrics []struct {
							Gauge struct {
								DataPoints []struct {
									Attributes []struct {
										Key   string
										Value struct {
											StringValue string
											IntValue    string
										}
									}
								}
							}
						}
					}
				}
			}
			if err := json.Unmarshal(b.Bytes(), &request); err != nil {
				t.Fatal(err)
			}
			attrs := map[string]string{}
			for _, a := range request.ResourceMetrics[0].ScopeMetrics[0].Metrics[0].Gauge.DataPoints[0].Attributes {
				attrs[a.Key] = a.Value.StringValue + a.Value.IntValue
			}
			if attrs["nvtelemetry.evidence"] != string(evidence) {
				t.Fatal(attrs)
			}
			want := "false"
			if known {
				want = "true"
			}
			if attrs["nvtelemetry.wall_uncertainty_known"] != want || attrs["nvtelemetry.calibration_known"] != want {
				t.Fatal(attrs)
			}
			_, present := attrs["nvtelemetry.wall_uncertainty_nanos"]
			if present != known {
				t.Fatal(attrs)
			}
			b.Reset()
			if err := telemetry.WriteExposition(&b, []telemetry.Reading{r}, opts); err != nil {
				t.Fatal(err)
			}
			samples, err := telemetry.ReadExposition(t.Context(), &b, telemetry.ExpositionOptions{})
			if err != nil {
				t.Fatal(err)
			}
			if samples[0].Labels["evidence"] != string(evidence) || samples[0].Labels["wall_uncertainty_known"] != want {
				t.Fatal(samples)
			}
		}
	}
}

func TestExportClockRefusal(t *testing.T) {
	r := telemetry.Reading{Name: "power_milliwatts", Unit: "milliwatts", DeviceUUID: "GPU-a", Evidence: telemetry.EvidenceMeasured, TimestampUnix: 100}
	for _, mutate := range []func(*telemetry.Reading){func(r *telemetry.Reading) { r.SourceTimestamp = 1 }, func(r *telemetry.Reading) { r.HasSourceTimestamp = true }, func(r *telemetry.Reading) { r.WallClockUncertaintyNanos = -1 }, func(r *telemetry.Reading) { r.Backend = "bad\nlabel" }} {
		bad := r
		mutate(&bad)
		for _, write := range []func(*bytes.Buffer) error{func(b *bytes.Buffer) error {
			return telemetry.WriteExposition(b, []telemetry.Reading{bad}, telemetry.ExportOptions{})
		}, func(b *bytes.Buffer) error {
			return telemetry.WriteOTLPMetrics(b, []telemetry.Reading{bad}, telemetry.ExportOptions{})
		}} {
			var b bytes.Buffer
			if write(&b) == nil || b.Len() != 0 {
				t.Fatal("invalid metadata admitted")
			}
		}
	}
	var b bytes.Buffer
	r.HasSourceTimestamp = true
	r.SourceTimestampDomain = "sensor"
	r.HasWallClockUncertainty = true
	if err := telemetry.WriteOTLPMetrics(&b, []telemetry.Reading{r}, telemetry.ExportOptions{ClockDomain: "collector", HasClockCalibration: true}); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(b.String(), `"intValue":"0"`) {
		t.Fatal(b.String())
	}
}

func TestExportManagedSourceReceiver(t *testing.T) {
	sample, err := telemetry.ReadManaged(t.Context(), strings.NewReader("# TYPE DCGM_FI_DEV_POWER_USAGE gauge\nDCGM_FI_DEV_POWER_USAGE{UUID=\"GPU-a\"} 12.5\n"), telemetry.ManagedImport{SourceID: "secret-incarnation", Producer: "dcgm", ProducerVersion: "exact-version", NativeOrigin: "shared-engine", Fields: telemetry.DCGMExporterFields(), TimestampUnix: 100})
	if err != nil {
		t.Fatal(err)
	}
	var b bytes.Buffer
	if err := telemetry.WriteExposition(&b, sample.Readings, telemetry.ExportOptions{}); err != nil {
		t.Fatal(err)
	}
	samples, err := telemetry.ReadExposition(t.Context(), &b, telemetry.ExpositionOptions{})
	if err != nil {
		t.Fatal(err)
	}
	labels := samples[0].Labels
	if labels["source_status"] != "reported" || labels["source_producer"] != "dcgm" || labels["source_version"] != "exact-version" || labels["source_native_origin"] != "shared-engine" {
		t.Fatal(labels)
	}
	b.Reset()
	if err := telemetry.WriteOTLPMetrics(&b, sample.Readings, telemetry.ExportOptions{}); err != nil {
		t.Fatal(err)
	}
	if strings.Contains(b.String(), "secret-incarnation") || !strings.Contains(b.String(), "shared-engine") {
		t.Fatal(b.String())
	}
	sample.Readings[0].Source.MappingDigest = "invalid"
	b.Reset()
	if telemetry.WriteExposition(&b, sample.Readings, telemetry.ExportOptions{}) == nil || b.Len() != 0 {
		t.Fatal("invalid source accepted")
	}
}

func TestExportCalibrationRequiresDomain(t *testing.T) {
	r := telemetry.Reading{Name: "power_milliwatts", Unit: "milliwatts", DeviceUUID: "GPU-a", Evidence: telemetry.EvidenceMeasured, TimestampUnix: 100}
	for _, write := range []func(*bytes.Buffer) error{
		func(b *bytes.Buffer) error {
			return telemetry.WriteExposition(b, []telemetry.Reading{r}, telemetry.ExportOptions{HasClockCalibration: true})
		},
		func(b *bytes.Buffer) error {
			return telemetry.WriteOTLPMetrics(b, []telemetry.Reading{r}, telemetry.ExportOptions{HasClockCalibration: true})
		},
	} {
		var b bytes.Buffer
		if write(&b) == nil || b.Len() != 0 {
			t.Fatal("domainless calibration admitted")
		}
	}
	r.HasSourceTimestamp = true
	r.SourceTimestampDomain = "opaque-sensor"
	r.SourceTimestamp = 7
	var b bytes.Buffer
	if err := telemetry.WriteOTLPMetrics(&b, []telemetry.Reading{r}, telemetry.ExportOptions{ClockDomain: "collector", HasClockCalibration: true}); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(b.String(), `"key":"nvtelemetry.sensor_timestamp"`) || strings.Contains(b.String(), "sensor_timestamp_nanos") {
		t.Fatal("invented sensor unit", b.String())
	}
}
