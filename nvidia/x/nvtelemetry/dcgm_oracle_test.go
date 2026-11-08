package nvtelemetry

import (
	"errors"
	"testing"
)

func TestTelemetryDCGMOracleParsersAndUnitConversion(t *testing.T) {
	smiCSV := "42, 2040, 6251, 29.18, 12, 5, 0, 0, 0x0000000000000000\n"
	smiSample, err := ParseNvidiaSMIQueryCSV(smiCSV)
	if err != nil {
		t.Fatalf("ParseNvidiaSMIQueryCSV: %v", err)
	}
	ParseNvidiaSMIQText(`
    PCI
        Tx Throughput                     : 128 KB/s
        Rx Throughput                     : 256 KB/s
    GPU Power Readings
        Total Energy Consumption          : 1500.50 J
`, smiSample)

	dcgmOut := `
# gpu   temp  smclk  mmclk  power  energy     pcierx   pcietx  gputl  mcutl  eccsbe  eccdbe  clkev
# Idx     C    MHz    MHz      W      mJ        B/s      B/s      %      %     cnt     cnt   mask
GPU 0    42   2040   6251  29.18  1500500    262144   131072     12      5       0       0      0
`
	dcgmSample, err := ParseDCGMDmonOutput(dcgmOut)
	if err != nil {
		t.Fatalf("ParseDCGMDmonOutput: %v", err)
	}

	readings := []Reading{
		{Name: MetricTemperatureC, Unit: UnitCelsius, Evidence: EvidenceMeasured, IsInt: true, IntValue: 42},
		{Name: MetricSMClockMHz, Unit: UnitMHz, Evidence: EvidenceMeasured, IsInt: true, IntValue: 2040},
		{Name: MetricMemoryClockMHz, Unit: UnitMHz, Evidence: EvidenceMeasured, IsInt: true, IntValue: 6251},
		{Name: MetricPowerUsageMW, Unit: UnitMilliwatts, Evidence: EvidenceMeasured, IsInt: true, IntValue: 29180},
		{Name: MetricTotalEnergyMJ, Unit: UnitMillijoules, Evidence: EvidenceMeasured, IsInt: true, IntValue: 1500500},
		{Name: MetricPCIeRxBytesPerSec, Unit: UnitBytesPerSec, Evidence: EvidenceMeasured, IsInt: true, IntValue: 262144},
		{Name: MetricPCIeTxBytesPerSec, Unit: UnitBytesPerSec, Evidence: EvidenceMeasured, IsInt: true, IntValue: 131072},
		{Name: MetricGPUUtilization, Unit: UnitPercent, Evidence: EvidenceMeasured, Value: 12},
		{Name: MetricMemoryUtilization, Unit: UnitPercent, Evidence: EvidenceMeasured, Value: 5},
		{Name: "ecc_corrected_errors", Unit: "count", Evidence: EvidenceMeasured, IsInt: true, IntValue: 0},
		{Name: "ecc_uncorrected_errors", Unit: "count", Evidence: EvidenceMeasured, IsInt: true, IntValue: 0},
		{Name: MetricClocksEventReasons, Unit: UnitBitmask, Evidence: EvidenceMeasured, IsInt: true, IntValue: 0},
	}

	comps, err := CompareOracleSamples(readings, readings, smiSample, dcgmSample)
	if err != nil {
		t.Fatalf("CompareOracleSamples failed: %v\n%s", err, FormatOracleComparisonTable("unit-test", comps))
	}
	if len(comps) != len(OracleMetricOrder()) {
		t.Fatalf("got %d comparisons, want %d", len(comps), len(OracleMetricOrder()))
	}

	// Negative control 1: W vs mW unit conversion error (reporting 29 W instead of 29180 mW).
	badPower := append([]Reading(nil), readings...)
	for i := range badPower {
		if badPower[i].Name == MetricPowerUsageMW {
			badPower[i].IntValue = 29
			badPower[i].Value = 29
		}
	}
	if _, err := CompareOracleSamples(badPower, badPower, smiSample, dcgmSample); !errors.Is(err, ErrOracleDivergence) {
		t.Fatalf("expected ErrOracleDivergence on W-vs-mW unit error, got %v", err)
	}

	// Negative control 2: temperature divergence beyond tolerance.
	badTemp := append([]Reading(nil), readings...)
	for i := range badTemp {
		if badTemp[i].Name == MetricTemperatureC {
			badTemp[i].IntValue = 65
			badTemp[i].Value = 65
		}
	}
	if _, err := CompareOracleSamples(badTemp, badTemp, smiSample, dcgmSample); !errors.Is(err, ErrOracleDivergence) {
		t.Fatalf("expected ErrOracleDivergence on temperature divergence, got %v", err)
	}
}
