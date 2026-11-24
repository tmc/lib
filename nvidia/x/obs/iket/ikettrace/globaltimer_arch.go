package ikettrace

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// GlobalTimerResolutionSpec describes the PTX %globaltimer tick resolution for
// an SM architecture, separating hardware-measured values from architectural
// expectations that still require silicon verification.
type GlobalTimerResolutionSpec struct {
	// Arch is the canonical SM target name (for example, "sm_89", "sm_103a", "sm_121a").
	Arch string

	// NominalTickNs is the expected PTX %globaltimer tick quantum in nanoseconds
	// from architectural documentation (32 ns on Hopper/Blackwell; 1024 ns on L4).
	NominalTickNs uint64

	// MeasuredTickNs is the hardware-measured %globaltimer tick quantum in
	// nanoseconds, or 0 when no silicon measurement has been recorded for Arch.
	MeasuredTickNs uint64

	// Measured reports whether MeasuredTickNs was observed on real hardware.
	Measured bool

	// Provenance records the device/driver provenance when Measured is true, or
	// the exact hardware measurement required when Measured is false.
	Provenance string
}

var globalTimerArchTable = map[string]GlobalTimerResolutionSpec{
	"sm_89": {
		Arch:           "sm_89",
		NominalTickNs:  1024,
		MeasuredTickNs: 1024,
		Measured:       true,
		Provenance:     "measured 1024 ns (2^10 ns) on NVIDIA L4 (sm_89, driver 580.178.04)",
	},
	"sm_90": {
		Arch:          "sm_90",
		NominalTickNs: 32,
		Measured:      false,
		Provenance:    "unmeasured on sm_90 silicon; architectural Hopper PTX %globaltimer nominal tick is 32 ns; run SummarizeDeviceTimerResolution on target hardware",
	},
	"sm_90a": {
		Arch:          "sm_90a",
		NominalTickNs: 32,
		Measured:      false,
		Provenance:    "unmeasured on sm_90a silicon; architectural Hopper PTX %globaltimer nominal tick is 32 ns; run SummarizeDeviceTimerResolution on target hardware",
	},
	"sm_100": {
		Arch:          "sm_100",
		NominalTickNs: 32,
		Measured:      false,
		Provenance:    "unmeasured on sm_100 silicon; architectural Blackwell PTX %globaltimer nominal tick is 32 ns; run SummarizeDeviceTimerResolution on target hardware",
	},
	"sm_100a": {
		Arch:          "sm_100a",
		NominalTickNs: 32,
		Measured:      false,
		Provenance:    "unmeasured on sm_100a silicon; architectural Blackwell PTX %globaltimer nominal tick is 32 ns; run SummarizeDeviceTimerResolution on target hardware",
	},
	"sm_103": {
		Arch:          "sm_103",
		NominalTickNs: 32,
		Measured:      false,
		Provenance:    "unmeasured on sm_103 (GB300/B300 Blackwell Ultra) silicon; architectural Blackwell PTX %globaltimer nominal tick is 32 ns; measure single-SM tick quantum and cross-SM spread via SummarizeDeviceTimerResolution on sm_103 hardware",
	},
	"sm_103a": {
		Arch:          "sm_103a",
		NominalTickNs: 32,
		Measured:      false,
		Provenance:    "unmeasured on sm_103a (GB300/B300 Blackwell Ultra) silicon; architectural Blackwell PTX %globaltimer nominal tick is 32 ns; measure single-SM tick quantum and cross-SM spread via SummarizeDeviceTimerResolution on sm_103a hardware",
	},
	"sm_110": {
		Arch:          "sm_110",
		NominalTickNs: 32,
		Measured:      false,
		Provenance:    "unmeasured on sm_110 silicon; architectural Blackwell PTX %globaltimer nominal tick is 32 ns; run SummarizeDeviceTimerResolution on target hardware",
	},
	"sm_110a": {
		Arch:          "sm_110a",
		NominalTickNs: 32,
		Measured:      false,
		Provenance:    "unmeasured on sm_110a silicon; architectural Blackwell PTX %globaltimer nominal tick is 32 ns; run SummarizeDeviceTimerResolution on target hardware",
	},
	"sm_120": {
		Arch:          "sm_120",
		NominalTickNs: 32,
		Measured:      false,
		Provenance:    "unmeasured on sm_120 silicon; architectural Blackwell PTX %globaltimer nominal tick is 32 ns; run SummarizeDeviceTimerResolution on target hardware",
	},
	"sm_120a": {
		Arch:          "sm_120a",
		NominalTickNs: 32,
		Measured:      false,
		Provenance:    "unmeasured on sm_120a silicon; architectural Blackwell PTX %globaltimer nominal tick is 32 ns; run SummarizeDeviceTimerResolution on target hardware",
	},
	"sm_121": {
		Arch:           "sm_121",
		NominalTickNs:  32,
		MeasuredTickNs: 32,
		Measured:       true,
		Provenance:     "measured 32 ns on NVIDIA GB10 (sm_121a)",
	},
	"sm_121a": {
		Arch:           "sm_121a",
		NominalTickNs:  32,
		MeasuredTickNs: 32,
		Measured:       true,
		Provenance:     "measured 32 ns on NVIDIA GB10 (sm_121a)",
	},
}

var globalTimerArchAliases = map[string]string{
	"gb10":  "sm_121a",
	"gb200": "sm_100a",
	"b200":  "sm_100a",
	"gb300": "sm_103a",
	"b300":  "sm_103a",
	"l4":    "sm_89",
}

func normalizeGlobalTimerArch(arch string) string {
	s := strings.ToLower(strings.TrimSpace(arch))
	if alias, ok := globalTimerArchAliases[s]; ok {
		return alias
	}
	if strings.HasPrefix(s, "sm") && !strings.HasPrefix(s, "sm_") && len(s) > 2 {
		s = "sm_" + s[2:]
	}
	return s
}

// LookupGlobalTimerResolution returns the %globaltimer tick resolution
// specification for arch (for example "sm_103", "sm_103a", "gb300", "sm_121a",
// "sm_89"). Unknown architectures return an error wrapping [cuda.ErrUnsupported].
//
// A nil error reports only that arch is known; callers that require a silicon
// measurement must check spec.Measured or call [MeasuredGlobalTimerTickNs].
func LookupGlobalTimerResolution(arch string) (GlobalTimerResolutionSpec, error) {
	key := normalizeGlobalTimerArch(arch)
	spec, ok := globalTimerArchTable[key]
	if !ok {
		return GlobalTimerResolutionSpec{}, fmt.Errorf("iket: %%globaltimer resolution for %q: %w", arch, cuda.ErrUnsupported)
	}
	return spec, nil
}

// MeasuredGlobalTimerTickNs returns the hardware-measured %globaltimer tick
// quantum in nanoseconds for arch. Known architectures whose tick resolution
// has not yet been measured on silicon (including "sm_103" and "sm_103a")
// return an error wrapping [cuda.ErrHardwarePending]. Unknown architectures
// return an error wrapping [cuda.ErrUnsupported].
func MeasuredGlobalTimerTickNs(arch string) (uint64, error) {
	spec, err := LookupGlobalTimerResolution(arch)
	if err != nil {
		return 0, err
	}
	if !spec.Measured {
		return 0, fmt.Errorf("iket: %%globaltimer tick resolution on %s (%s): %w", spec.Arch, spec.Provenance, cuda.ErrHardwarePending)
	}
	return spec.MeasuredTickNs, nil
}
