package telemetry_test

import (
	"errors"
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
	"testing"
)

func TestPhasePublicHistoryWitness(t *testing.T) {
	c := telemetry.NewCollector("public-phase-bound", telemetry.NewFakeSampler(), telemetry.NewFakeClock(1, 1), telemetry.CollectorConfig{MaxRecordBudget: 2}, nil)
	for _, name := range []string{"a", "b"} {
		if err := c.SetPhase(name); err != nil {
			t.Fatal(err)
		}
	}
	if err := c.SetPhase("c"); !errors.Is(err, telemetry.ErrBudgetExceeded) {
		t.Fatalf("public phase cap escaped: %v", err)
	}
	m, err := c.Stop()
	if err != nil || !m.IsComplete || len(m.Phases) != 2 || m.Phases[0].Name != "a" || m.Phases[1].Name != "b" {
		t.Fatalf("public phase cap boundary: %+v %v", m, err)
	}
}
