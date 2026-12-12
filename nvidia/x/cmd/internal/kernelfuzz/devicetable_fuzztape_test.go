package kernelfuzz

import (
	"context"
	"os"
	"testing"
	"time"

	"github.com/tmc/fuzztape"
	"github.com/tmc/lib/nvidia/x/host/sys"
	"github.com/tmc/lib/nvidia/x/isa/devicetable"
)

func TestDeviceTableFuzztapeHostProperties(t *testing.T) {
	if err := CheckDeviceTableTableInvariants(); err != nil {
		t.Fatalf("table invariants: %v", err)
	}

	seeds := DefaultDeviceTableSeeds(128)
	for i, seed := range seeds {
		c := DecodeDeviceTableCase(fuzztape.New(seed))
		if err := CheckDeviceTableHostProperties(c); err != nil {
			t.Fatalf("seed=%d case=%+v: %v", i, c, err)
		}
	}

	// Exhaustively check every probed target against the core feature set.
	for _, target := range devicetable.Targets() {
		for _, feat := range coreDeviceTableFeatures {
			if err := checkAskInvariants(target, feat); err != nil {
				t.Fatalf("(%s, %s): %v", target, feat, err)
			}
		}
	}
}

func TestDeviceTableFuzztapePTXASOracle(t *testing.T) {
	if os.Getenv(DeviceTablePTXASOracleEnv) != "1" {
		t.Skip("native qualification pending: DEVICETABLE_PTXAS_ORACLE=1 required")
	}

	ptxasPath, err := sys.LookCUDATool("ptxas", "")
	if err != nil {
		t.Fatalf("DEVICETABLE_PTXAS_ORACLE=1 set but ptxas not found: %v", err)
	}

	seeds := DefaultDeviceTableSeeds(32)
	cases := make([]DeviceTableFuzzCase, 0, len(seeds))
	for _, seed := range seeds {
		cases = append(cases, DecodeDeviceTableCase(fuzztape.New(seed)))
	}

	ctx, cancel := context.WithTimeout(context.Background(), 90*time.Second)
	defer cancel()

	checked, err := CheckDeviceTablePTXASOracle(ctx, ptxasPath, cases)
	if err != nil {
		t.Fatalf("ptxas oracle: %v", err)
	}
	if checked == 0 {
		t.Fatal("ptxas oracle checked 0 (target, feature) pairs")
	}
}
