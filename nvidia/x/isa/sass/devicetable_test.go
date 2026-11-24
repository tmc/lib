package sass_test

import (
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/isa/devicetable"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

// The DeviceProperties in arch.go are hand-entered from datasheets. Where a
// real device has been probed, the two must agree -- and until this test
// existed, nothing checked that they did. Two tables of the same hardware
// facts maintained in different files can disagree indefinitely, because a
// wrong capacity produces a plausible occupancy number rather than an error.
//
// This is a cross-check, not a source of truth: cudadevicetable holds only
// what somebody measured, so the overlap is small and grows as devices are
// probed. The test fails if the overlap is empty, because a comparison with
// nothing in it passes for the wrong reason.
var probedFields = []struct {
	attr string                            // key in cudadevicetable
	get  func(sass.DeviceProperties) int64 // the hand-entered counterpart
}{
	{"warpSize", func(d sass.DeviceProperties) int64 { return int64(d.WarpSize) }},
	{"maxThreadsPerBlock", func(d sass.DeviceProperties) int64 { return int64(d.MaxThreadsPerBlock) }},
	{"maxBlocksPerMultiprocessor", func(d sass.DeviceProperties) int64 { return int64(d.MaxBlocksPerSM) }},
	{"maxRegistersPerMultiprocessor", func(d sass.DeviceProperties) int64 { return int64(d.MaxRegistersPerSM) }},
	{"maxSharedMemoryPerMultiprocessor", func(d sass.DeviceProperties) int64 { return int64(d.MaxSharedMemoryPerSM) }},
	{"maxSharedMemoryPerBlock", func(d sass.DeviceProperties) int64 { return int64(d.MaxSharedMemoryPerBlock) }},
	{"maxSharedMemoryPerBlockOptin", func(d sass.DeviceProperties) int64 { return int64(d.MaxSharedMemoryOptin) }},
}

func TestHandTableAgreesWithProbedDevices(t *testing.T) {
	compared := 0
	for _, arch := range devicetable.Architectures() {
		rec, ok := devicetable.Lookup(arch)
		if !ok {
			t.Fatalf("%s listed but not found", arch)
		}
		hand, err := sass.LookupDevice(arch)
		if err != nil {
			t.Errorf("%s has been probed but cudaoccupancy does not know it: %v", arch, err)
			continue
		}
		for _, f := range probedFields {
			want, err := rec.ProbedAttr(f.attr)
			if err != nil {
				continue // not probed on this device; nothing to check against
			}
			compared++
			if got := f.get(hand); got != want {
				t.Errorf("%s %s: cudaoccupancy has %d, the device reports %d",
					arch, f.attr, got, want)
			}
		}
	}
	if compared == 0 {
		t.Fatal("no hand-entered value was checked against a probed one: either " +
			"devices.json has no probed attributes that probedFields names, or the " +
			"names have drifted apart. An empty comparison is not a passing one.")
	}
	t.Logf("checked %d hand-entered values against probed readings", compared)
}

// TestDerivedWarpsPerSMAgreesWithProbe checks the one hand-entered field that
// has no attribute of its own. MaxWarpsPerSM is not a device attribute; it is
// maxThreadsPerMultiprocessor divided by warpSize, and the division is the
// only thing that can confirm the hand-entered number.
func TestDerivedWarpsPerSMAgreesWithProbe(t *testing.T) {
	checked := 0
	for _, arch := range devicetable.Architectures() {
		rec, ok := devicetable.Lookup(arch)
		if !ok {
			continue
		}
		threads, err := rec.ProbedAttr("maxThreadsPerMultiprocessor")
		if err != nil {
			continue
		}
		warp, err := rec.ProbedAttr("warpSize")
		if err != nil || warp == 0 {
			continue
		}
		hand, err := sass.LookupDevice(arch)
		if err != nil {
			continue
		}
		checked++
		if want := threads / warp; int64(hand.MaxWarpsPerSM) != want {
			t.Errorf("%s MaxWarpsPerSM: cudaoccupancy has %d, the device implies %d (%d threads/SM / %d per warp)",
				arch, hand.MaxWarpsPerSM, want, threads, warp)
		}
	}
	if checked == 0 {
		t.Skip("no probed device reports both maxThreadsPerMultiprocessor and warpSize")
	}
}

// TestProbedArchitectureIsNotAliasedToAnother guards a defect found by
// inspection: knownArchitectures maps "sm_120" to the SM121 struct, whose
// Architecture field reads "sm_121". A caller asking about one architecture
// gets a report stamped with another, and nothing in the value says so.
func TestProbedArchitectureIsNotAliasedToAnother(t *testing.T) {
	for _, arch := range devicetable.Architectures() {
		hand, err := sass.LookupDevice(arch)
		if err != nil {
			continue
		}
		if got := devicetable.Normalize(hand.Architecture); got != arch {
			t.Errorf("LookupDevice(%q) returned properties stamped %q; a record that "+
				"misreports its own architecture cannot be attributed by a reader",
				arch, hand.Architecture)
		}
	}
}

func TestUnmeasuredRubinIsNotGivenOccupancyGeometry(t *testing.T) {
	for _, arch := range []string{"sm_107", "sm_107a"} {
		if _, err := sass.LookupDevice(arch); err == nil {
			t.Errorf("LookupDevice(%q) returned unmeasured occupancy geometry", arch)
		}
		if _, err := sass.LookupProbedDevice(arch); err == nil {
			t.Errorf("LookupProbedDevice(%q) accepted unmeasured occupancy geometry", arch)
		}
	}
}

// TestProbedLookupRefusesDatasheetRows is the gate the Source field exists to
// support. sm_90 and sm_121 render identically through LookupDevice -- same
// fields, same types, no marker -- and exactly one of them has been confirmed
// by hardware. A caller that cannot tell them apart will compute an H100
// occupancy ceiling from numbers nobody measured and report it beside a
// measured one.
func TestProbedLookupRefusesDatasheetRows(t *testing.T) {
	probed, unprobed := 0, 0
	for _, arch := range []string{"sm_70", "sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_90a", "sm_100", "sm_121", "sm_121a"} {
		plain, err := sass.LookupDevice(arch)
		if err != nil {
			t.Fatalf("LookupDevice(%q): %v", arch, err)
		}
		strict, strictErr := sass.LookupProbedDevice(arch)
		if _, ok := devicetable.Lookup(arch); ok {
			probed++
			if strictErr != nil {
				t.Errorf("LookupProbedDevice(%q) = %v, want the probed record", arch, strictErr)
			}
			if strict.Source == "" {
				t.Errorf("%s is probed but carries no Source", arch)
			}
			continue
		}
		unprobed++
		if plain.Source != "" {
			t.Errorf("%s has no probed device but claims Source %q", arch, plain.Source)
		}
		if strictErr == nil {
			t.Errorf("LookupProbedDevice(%q) succeeded for an unprobed architecture", arch)
		}
	}
	// Both populations must be non-empty or the test proves nothing: all
	// probed would never exercise the refusal, all unprobed would never
	// exercise the acceptance.
	if probed == 0 || unprobed == 0 {
		t.Fatalf("probed=%d unprobed=%d; the comparison needs both to discriminate", probed, unprobed)
	}
}

// gb300MaxQProbedFacts returns the exact sm_103 attributes probed on an
// NVIDIA GB300 Max-Q (compute capability 10.3, driver 580.178.04).
func gb300MaxQProbedFacts(t *testing.T) devicetable.Facts {
	t.Helper()
	const raw = `{
		"version": 1,
		"device": {
			"name": "NVIDIA GB300 Max-Q",
			"compute_capability": "10.3",
			"architecture": "sm_103"
		},
		"conditions": {
			"host": "gpu-host",
			"date": "2026-11-24T00:00:00Z",
			"tool": "cmd/cudadevicetable",
			"kernel_driver": "580.178.04"
		},
		"attributes": {
			"clockRate": {"value": 2070000, "source": "probed", "instrument": "DevAttrClockRate"},
			"globalMemoryBusWidth": {"value": 7936, "source": "probed", "instrument": "DevAttrGlobalMemoryBusWidth"},
			"l2CacheSize": {"value": 135528448, "source": "probed", "instrument": "DevAttrL2CacheSize"},
			"maxBlocksPerMultiprocessor": {"value": 32, "source": "probed", "instrument": "DevAttrMaxBlocksPerMultiprocessor"},
			"maxRegistersPerBlock": {"value": 65536, "source": "probed", "instrument": "DevAttrMaxRegistersPerBlock"},
			"maxRegistersPerMultiprocessor": {"value": 65536, "source": "probed", "instrument": "DevAttrMaxRegistersPerMultiprocessor"},
			"maxSharedMemoryPerBlock": {"value": 49152, "source": "probed", "instrument": "DevAttrMaxSharedMemoryPerBlock"},
			"maxSharedMemoryPerBlockOptin": {"value": 232448, "source": "probed", "instrument": "DevAttrMaxSharedMemoryPerBlockOptin"},
			"maxSharedMemoryPerMultiprocessor": {"value": 233472, "source": "probed", "instrument": "DevAttrMaxSharedMemoryPerMultiprocessor"},
			"maxThreadsPerBlock": {"value": 1024, "source": "probed", "instrument": "DevAttrMaxThreadsPerBlock"},
			"maxThreadsPerMultiprocessor": {"value": 2048, "source": "probed", "instrument": "DevAttrMaxThreadsPerMultiprocessor"},
			"memoryClockRate": {"value": 3996000, "source": "probed", "instrument": "DevAttrMemoryClockRate"},
			"multiprocessorCount": {"value": 152, "source": "probed", "instrument": "DevAttrMultiprocessorCount"},
			"pageableMemoryAccess": {"value": 1, "source": "probed", "instrument": "DevAttrPageableMemoryAccess"},
			"pageableMemoryAccessUsesHostPageTables": {"value": 1, "source": "probed", "instrument": "DevAttrPageableMemoryAccessUsesHostPageTables"},
			"reservedSharedMemoryPerBlock": {"value": 1024, "source": "probed", "instrument": "DevAttrReservedSharedMemoryPerBlock"},
			"totalConstantMemory": {"value": 65536, "source": "probed", "instrument": "DevAttrTotalConstantMemory"},
			"warpSize": {"value": 32, "source": "probed", "instrument": "DevAttrWarpSize"}
		}
	}`
	f, err := devicetable.DecodeFacts([]byte(raw))
	if err != nil {
		t.Fatalf("DecodeFacts(GB300 Max-Q): %v", err)
	}
	return f
}

// TestProbedSM103FromDeviceTable verifies that LookupDevice and
// LookupProbedDevice dynamically consume probed sm_103 attributes from
// devicetable across sm_103, sm_103a, sm_103f, and gb300 spellings.
func TestProbedSM103FromDeviceTable(t *testing.T) {
	f := gb300MaxQProbedFacts(t)
	if err := devicetable.Register(f); err != nil {
		t.Fatalf("Register(GB300 Max-Q): %v", err)
	}
	t.Cleanup(func() { devicetable.Unregister(f) })

	for _, arch := range []string{"sm_103", "sm_103a", "sm_103f", "SM_103A", "sm103", "gb300"} {
		dev, err := sass.LookupProbedDevice(arch)
		if err != nil {
			t.Fatalf("LookupProbedDevice(%q): %v", arch, err)
		}
		if dev.Architecture != "sm_103" {
			t.Errorf("LookupProbedDevice(%q).Architecture = %q, want sm_103", arch, dev.Architecture)
		}
		if !strings.Contains(dev.Source, "NVIDIA GB300 Max-Q") {
			t.Errorf("LookupProbedDevice(%q).Source = %q, want NVIDIA GB300 Max-Q", arch, dev.Source)
		}
		if dev.MaxThreadsPerBlock != 1024 || dev.WarpSize != 32 || dev.MaxWarpsPerSM != 64 ||
			dev.MaxBlocksPerSM != 32 || dev.MaxRegistersPerSM != 65536 ||
			dev.MaxSharedMemoryPerSM != 233472 || dev.MaxSharedMemoryPerBlock != 49152 ||
			dev.MaxSharedMemoryOptin != 232448 || dev.RegAllocationUnit != 256 ||
			dev.SmemAllocationUnit != 128 || dev.TMEMColumnsPerSM != 512 || dev.MaxClusterSize != 16 {
			t.Errorf("LookupProbedDevice(%q) = %+v, want GB300 Max-Q per-SM limits", arch, dev)
		}
		if !dev.HasTMEM() {
			t.Errorf("LookupProbedDevice(%q).HasTMEM() = false, want true", arch)
		}
	}

	// Product alias for already-probed sm_121 must also resolve as probed.
	gb10, err := sass.LookupProbedDevice("gb10")
	if err != nil {
		t.Fatalf("LookupProbedDevice(gb10): %v", err)
	}
	if gb10.Architecture != "sm_121" || gb10.Source == "" || gb10.HasTMEM() {
		t.Errorf("LookupProbedDevice(gb10) = %+v, want probed sm_121 without TMEM", gb10)
	}
}

// TestDynamicProbedArchitecture verifies that any architecture newly probed in
// devicetable (here sm_107, which is absent from the predefined table) becomes
// usable through LookupDevice and LookupProbedDevice without hardcoding it, and
// carries HasTMEM()=true via devicetable's tcgen05 target probe.
func TestDynamicProbedArchitecture(t *testing.T) {
	probed := func(v int64, inst string) devicetable.Value {
		return devicetable.Value{Value: v, Source: devicetable.Probed, Instrument: inst}
	}
	f := devicetable.Facts{
		Version: devicetable.FactsVersion,
		Device: devicetable.Identity{
			Name:              "NVIDIA Rubin Test",
			ComputeCapability: "10.7",
			Architecture:      "sm_107",
		},
		Conditions: devicetable.Conditions{
			Host: "rubin-host",
			Date: time.Date(2026, 11, 24, 0, 0, 0, 0, time.UTC),
			Tool: "cmd/cudadevicetable",
		},
		Attributes: map[string]devicetable.Value{
			"multiprocessorCount":              probed(224, "DevAttrMultiprocessorCount"),
			"maxThreadsPerBlock":               probed(1024, "DevAttrMaxThreadsPerBlock"),
			"warpSize":                         probed(32, "DevAttrWarpSize"),
			"maxThreadsPerMultiprocessor":      probed(1024, "DevAttrMaxThreadsPerMultiprocessor"),
			"maxBlocksPerMultiprocessor":       probed(16, "DevAttrMaxBlocksPerMultiprocessor"),
			"maxRegistersPerMultiprocessor":    probed(65536, "DevAttrMaxRegistersPerMultiprocessor"),
			"maxSharedMemoryPerMultiprocessor": probed(328<<10, "DevAttrMaxSharedMemoryPerMultiprocessor"),
			"maxSharedMemoryPerBlock":          probed(48<<10, "DevAttrMaxSharedMemoryPerBlock"),
			"maxSharedMemoryPerBlockOptin":     probed(327<<10, "DevAttrMaxSharedMemoryPerBlockOptin"),
		},
	}
	if err := devicetable.Register(f); err != nil {
		t.Fatalf("Register(sm_107): %v", err)
	}
	t.Cleanup(func() { devicetable.Unregister(f) })

	for _, arch := range []string{"sm_107", "sm_107a", "sm_107f"} {
		dev, err := sass.LookupProbedDevice(arch)
		if err != nil {
			t.Fatalf("LookupProbedDevice(%q): %v", arch, err)
		}
		if dev.Architecture != "sm_107" || dev.MaxWarpsPerSM != 32 || dev.MaxBlocksPerSM != 16 ||
			dev.MaxRegistersPerSM != 65536 || dev.MaxSharedMemoryPerSM != 328<<10 ||
			dev.MaxSharedMemoryOptin != 327<<10 {
			t.Errorf("LookupProbedDevice(%q) = %+v, unexpected limits", arch, dev)
		}
		if !dev.HasTMEM() {
			t.Errorf("LookupProbedDevice(%q).HasTMEM() = false, want true (tcgen05 target)", arch)
		}
	}

	devicetable.Unregister(f)
	if _, err := sass.LookupDevice("sm_107"); err == nil {
		t.Error("LookupDevice(sm_107) succeeded after unregister")
	}
}

// TestPartialProbeRefusedByLookupProbedDevice checks that a devicetable record
// missing required per-SM occupancy attributes is not accepted as probed for
// occupancy.
func TestPartialProbeRefusedByLookupProbedDevice(t *testing.T) {
	f := devicetable.Facts{
		Version: devicetable.FactsVersion,
		Device: devicetable.Identity{
			Name:              "NVIDIA Partial Test",
			ComputeCapability: "10.0",
			Architecture:      "sm_100",
		},
		Conditions: devicetable.Conditions{
			Host: "partial-host",
			Date: time.Date(2026, 11, 24, 0, 0, 0, 0, time.UTC),
			Tool: "cmd/cudadevicetable",
		},
		Attributes: map[string]devicetable.Value{
			"multiprocessorCount": {Value: 148, Source: devicetable.Probed, Instrument: "DevAttrMultiprocessorCount"},
		},
	}
	if err := devicetable.Register(f); err != nil {
		t.Fatalf("Register(partial sm_100): %v", err)
	}
	t.Cleanup(func() { devicetable.Unregister(f) })

	if _, err := sass.LookupProbedDevice("sm_100"); err == nil {
		t.Error("LookupProbedDevice(sm_100) accepted a probe missing per-SM occupancy attributes")
	}
}
