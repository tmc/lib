package advise

import (
	"errors"
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/devicetable"
	"github.com/tmc/lib/nvidia/x/obs/diag/obsevidence"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

// Options configures optional inputs to [AnalyzeWithOptions].
type Options struct {
	// MaxTextBytes reports timed kernels whose retained ELF text section
	// exceeds this threshold. Zero disables the check.
	MaxTextBytes uint64

	// Evidence, when non-nil, binds caller-supplied artifact, compiler,
	// and workload provenance (as in [AnalyzeWithEvidence]).
	Evidence *obsevidence.EvidenceSource

	// DeviceOverride supplies an explicit source device product name (such as
	// "NVIDIA GB300 Max-Q" or "gb300") as a fallback/override when the capture
	// records none or when the caller explicitly overrides it. Capture device
	// records are always consulted first when empty; when set, provenance is
	// recorded explicitly as "explicit -device override".
	DeviceOverride string

	// KernelFilter, when non-nil, restricts code, SASS, occupancy, and
	// hardware-feature audits to the named kernels (for example, kernels
	// dispatched inside a selected -window).
	KernelFilter map[string]bool

	// FamilyMap supplies optional user-defined kernel-name-to-family rules
	// parsed from a TSV file (<pattern>\t<family>). Rules are evaluated in file
	// order before built-in kernel family classifiers.
	FamilyMap *FamilyMap

	// CalibrationLedger is an optional path to a user JSONL calibration ledger
	// merged on top of the embedded seed ledger. When empty, the embedded seed
	// ledger is used unless DisableCalibration is true.
	CalibrationLedger string

	// DisableCalibration disables calibration ledger attachment and ranking
	// down-ranking (useful for invariance controls and A/B comparisons).
	DisableCalibration bool
}

// AnalyzeWithOptions runs [Analyze] with optional code-size threshold,
// caller-supplied evidence provenance, and explicit source device override.
func AnalyzeWithOptions(cap *obsprofcore.Capture, opts Options) (*Report, error) {
	if opts.Evidence != nil {
		if err := opts.Evidence.Identity.Validate(); err != nil {
			return nil, fmt.Errorf("analyze evidence: %w", err)
		}
		if strings.TrimSpace(opts.Evidence.Producer) == "" || strings.TrimSpace(opts.Evidence.Locator) == "" {
			return nil, errors.New("analyze evidence: missing producer or locator")
		}
		if cap != nil && cap.Profile != nil {
			if err := cap.Profile.CheckValid(); err != nil {
				return nil, fmt.Errorf("analyze evidence profile: %w", err)
			}
			for _, t := range cap.Profile.SampleType {
				if t == nil {
					return nil, errors.New("analyze evidence profile: nil sample type")
				}
			}
		}
	}
	var deviceOverride *devicetable.Profile
	if strings.TrimSpace(opts.DeviceOverride) != "" {
		p, err := resolveDeviceOverride(opts.DeviceOverride)
		if err != nil {
			return nil, fmt.Errorf("analyze: %w", err)
		}
		deviceOverride = &p
	}
	var ledger *CalibrationLedger
	if !opts.DisableCalibration {
		var err error
		ledger, err = LoadCalibrationLedger(opts.CalibrationLedger)
		if err != nil {
			return nil, fmt.Errorf("analyze: %w", err)
		}
	}
	ptx := readPTX(cap)
	ptx.deviceOverride = deviceOverride
	ptx.familyMap = opts.FamilyMap
	ptx.calibrationLedger = ledger
	ptx.calibrationDisabled = opts.DisableCalibration
	report, err := analyzeWithCodeSizeAndFilter(cap, opts.Evidence, ptx, opts.MaxTextBytes, opts.KernelFilter)
	if err != nil {
		return nil, err
	}
	if deviceOverride != nil {
		report.DeviceOverride = deviceOverride.Product
		report.DeviceProvenance = deviceOverrideProvenance
	}
	return report, nil
}
