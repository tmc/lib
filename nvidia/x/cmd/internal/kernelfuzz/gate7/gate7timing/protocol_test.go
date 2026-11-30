package gate7timing

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"testing"
	"time"
)

func ExampleCheckProtocol() {
	plan, err := CheckProtocol(FrozenProtocol())
	if err != nil {
		panic(err)
	}
	fmt.Println(plan.LeaseLimit(), plan.MinFreeBytes())
	// Output: 20m0s 10737418240
}

func TestCheckProtocol(t *testing.T) {
	data := FrozenProtocol()
	plan, err := CheckProtocol(data)
	if err != nil {
		t.Fatal(err)
	}
	if plan.Digest() != sha256.Sum256(data) {
		t.Fatal("protocol digest does not name the exact bytes")
	}
	base := config(t, time.Now())
	badPins := base.Pins
	if _, err := plan.Config(badPins, base.LeaseID, base.LeaseStart, base.OutputDir); err == nil {
		t.Fatal("accepted build pins with a different protocol digest")
	}
	base.Pins.Protocol = plan.Digest()
	cfg, err := plan.Config(base.Pins, base.LeaseID, base.LeaseStart, base.OutputDir)
	if err != nil || cfg.Pins != base.Pins || cfg.Batch != 64 ||
		cfg.ConstantSeed != 19 || cfg.ShuffledSeed != 42 || cfg.NullSeed != 99 {
		t.Fatalf("config = %+v; err = %v", cfg, err)
	}
	for _, altered := range [][]byte{
		append(bytes.Clone(data), ' '),
		bytes.Replace(data, []byte(`"version": 2,`), []byte(`"version": 2, "version": 2,`), 1),
		bytes.Replace(data, []byte(`"batch": 64,`), []byte(`"batch": 32,`), 1),
	} {
		if _, err := CheckProtocol(altered); err == nil {
			t.Fatal("accepted bytes other than the signed protocol")
		}
	}
	data[0] = '['
	if _, err := CheckProtocol(FrozenProtocol()); err != nil {
		t.Fatal("returned bytes alias the embedded protocol")
	}
}

func TestValidateProtocolSemantics(t *testing.T) {
	for _, tt := range []struct {
		name   string
		mutate func(*protocolFile)
	}{
		{"short_budget", func(p *protocolFile) { p.Inputs-- }},
		{"wrong_order", func(p *protocolFile) { p.Arms[1], p.Arms[2] = p.Arms[2], p.Arms[1] }},
		{"missing_null", func(p *protocolFile) { p.Arms = p.Arms[:9] }},
		{"reused_seed", func(p *protocolFile) { p.NullSeed = p.GCSeed }},
		{"omitted_flush", func(p *protocolFile) { p.Includes = p.Includes[:4] }},
		{"unreported_runtime_build", func(p *protocolFile) { p.Separately = p.Separately[:2] }},
		{"outside_lease_runtime_build", func(p *protocolFile) { p.RuntimeBuild.Phase = "outside-lease" }},
		{"runtime_build_excluded_from_deadline", func(p *protocolFile) { p.RuntimeBuild.CountsTowardDeadlines = false }},
		{"runtime_build_in_arm_wall", func(p *protocolFile) { p.RuntimeBuild.IncludedInArmWall = true }},
		{"changed_null_band", func(p *protocolFile) { p.Null.Numerator++ }},
		{"calibrated_claim", func(p *protocolFile) { p.Null.BandCalibrated = true }},
		{"longer_lease", func(p *protocolFile) { p.Lease.MaxSeconds++ }},
		{"longer_cancellation", func(p *protocolFile) { p.Lease.CancelSeconds++ }},
		{"longer_teardown", func(p *protocolFile) { p.Lease.TeardownSeconds++ }},
		{"short_disk", func(p *protocolFile) { p.Lease.MinFreeBytes-- }},
		{"retry", func(p *protocolFile) { p.Retry = true }},
		{"scoring", func(p *protocolFile) { p.Scoring = true }},
	} {
		t.Run(tt.name, func(t *testing.T) {
			var p protocolFile
			if err := json.Unmarshal(FrozenProtocol(), &p); err != nil {
				t.Fatal(err)
			}
			tt.mutate(&p)
			if err := validateProtocol(p); err == nil {
				t.Fatal("accepted incompatible timing semantics")
			}
		})
	}
}

func TestRunRefusesChangedFrozenConfig(t *testing.T) {
	base := config(t, time.Now())
	plan, err := CheckProtocol(FrozenProtocol())
	if err != nil {
		t.Fatal(err)
	}
	base.Pins.Protocol = plan.Digest()
	cfg, err := plan.Config(base.Pins, base.LeaseID, base.LeaseStart, base.OutputDir)
	if err != nil {
		t.Fatal(err)
	}
	cfg.NullSeed++
	if _, err := Run(t.Context(), cfg, func(context.Context, Arm, string) (ArmReceipt, error) {
		t.Fatal("changed protocol started an arm")
		return ArmReceipt{}, nil
	}); err == nil {
		t.Fatal("accepted changed plan")
	}
	if _, err := os.Stat(cfg.OutputDir); !os.IsNotExist(err) {
		t.Fatalf("changed protocol created an output directory: %v", err)
	}
}
