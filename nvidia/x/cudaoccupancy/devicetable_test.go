package cudaoccupancy_test

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/cudadevicetable"
	"github.com/tmc/lib/nvidia/x/cudaoccupancy"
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
	attr string                                     // key in cudadevicetable
	get  func(cudaoccupancy.DeviceProperties) int64 // the hand-entered counterpart
}{
	{"warpSize", func(d cudaoccupancy.DeviceProperties) int64 { return int64(d.WarpSize) }},
	{"maxThreadsPerBlock", func(d cudaoccupancy.DeviceProperties) int64 { return int64(d.MaxThreadsPerBlock) }},
	{"maxBlocksPerMultiprocessor", func(d cudaoccupancy.DeviceProperties) int64 { return int64(d.MaxBlocksPerSM) }},
	{"maxRegistersPerMultiprocessor", func(d cudaoccupancy.DeviceProperties) int64 { return int64(d.MaxRegistersPerSM) }},
	{"maxSharedMemoryPerMultiprocessor", func(d cudaoccupancy.DeviceProperties) int64 { return int64(d.MaxSharedMemoryPerSM) }},
	{"maxSharedMemoryPerBlock", func(d cudaoccupancy.DeviceProperties) int64 { return int64(d.MaxSharedMemoryPerBlock) }},
	{"maxSharedMemoryPerBlockOptin", func(d cudaoccupancy.DeviceProperties) int64 { return int64(d.MaxSharedMemoryOptin) }},
}

func TestHandTableAgreesWithProbedDevices(t *testing.T) {
	compared := 0
	for _, arch := range cudadevicetable.Architectures() {
		rec, ok := cudadevicetable.Lookup(arch)
		if !ok {
			t.Fatalf("%s listed but not found", arch)
		}
		hand, err := cudaoccupancy.LookupDevice(arch)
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
	for _, arch := range cudadevicetable.Architectures() {
		rec, ok := cudadevicetable.Lookup(arch)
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
		hand, err := cudaoccupancy.LookupDevice(arch)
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
	for _, arch := range cudadevicetable.Architectures() {
		hand, err := cudaoccupancy.LookupDevice(arch)
		if err != nil {
			continue
		}
		if got := cudadevicetable.Normalize(hand.Architecture); got != arch {
			t.Errorf("LookupDevice(%q) returned properties stamped %q; a record that "+
				"misreports its own architecture cannot be attributed by a reader",
				arch, hand.Architecture)
		}
	}
}

func TestUnmeasuredRubinIsNotGivenOccupancyGeometry(t *testing.T) {
	for _, arch := range []string{"sm_107", "sm_107a"} {
		if _, err := cudaoccupancy.LookupDevice(arch); err == nil {
			t.Errorf("LookupDevice(%q) returned unmeasured occupancy geometry", arch)
		}
		if _, err := cudaoccupancy.LookupProbedDevice(arch); err == nil {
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
		plain, err := cudaoccupancy.LookupDevice(arch)
		if err != nil {
			t.Fatalf("LookupDevice(%q): %v", arch, err)
		}
		strict, strictErr := cudaoccupancy.LookupProbedDevice(arch)
		if _, ok := cudadevicetable.Lookup(arch); ok {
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
