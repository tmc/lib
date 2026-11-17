package timing_test

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/tile/layout"
)

func TestBulkcpySharedReadWriteUsesWARGenerator(t *testing.T) {
	bad, err := layout.GenerateTMASharedReadWriteScenario(false)
	if err != nil {
		t.Fatal(err)
	}
	if len(bad.Hazards) != 1 || bad.Hazards[0].Kind != "WAR" {
		t.Fatalf("bulkcpy/shared_readwrite_race generator has hazards %+v, want WAR", bad.Hazards)
	}
	wrong, err := layout.GenerateTMAScenario(false)
	if err != nil {
		t.Fatal(err)
	}
	if len(wrong.Hazards) == 0 || wrong.Hazards[0].Kind != "RAW" {
		t.Fatalf("negative control has hazards %+v, want RAW", wrong.Hazards)
	}
}
