package main

import (
	"testing"

	"github.com/tmc/lib/examples/internal/pdsim"
)

func TestCalibrationRejectsMissingAndCorruptedMetrics(t *testing.T) {
	if checkCalibration(nil) == nil {
		t.Fatal("missing calibration passed")
	}
	point := pdsim.CalibrationPoint{Workload: "synthetic-control", Concurrency: 4, MeasuredTokPerSec: 100, Simulated: pdsim.SimMetrics{ThroughputTokPerSec: 100}, MaxRelativeErrorPct: 1}
	if err := checkCalibration([]pdsim.CalibrationPoint{point}); err != nil {
		t.Fatal(err)
	}
	point.Simulated.ThroughputTokPerSec = 200
	if checkCalibration([]pdsim.CalibrationPoint{point}) == nil {
		t.Fatal("doubled throughput passed calibration")
	}
}
