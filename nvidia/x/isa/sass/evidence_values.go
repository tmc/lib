package sass

import (
	"encoding/hex"
	"fmt"
	"math"
	"strings"
)

// EvidenceIdentity binds derived SASS or occupancy evidence to an artifact,
// entry point, target architecture, compiler key, and workload key.
type EvidenceIdentity struct {
	ArtifactDigest string `json:"artifact_digest"`
	Entry          string `json:"entry"`
	Target         string `json:"target"`
	CompilerKey    string `json:"compiler_key"`
	WorkloadKey    string `json:"workload_key"`
}

// Validate checks that all three SHA-256 digests are lowercase 64-hex-char
// strings and that Entry and Target are non-empty.
func (id EvidenceIdentity) Validate() error {
	for _, key := range []string{id.ArtifactDigest, id.CompilerKey, id.WorkloadKey} {
		b, err := hex.DecodeString(key)
		if err != nil || len(b) != 32 || key != strings.ToLower(key) {
			return fmt.Errorf("evidence identity: invalid digest")
		}
	}
	if strings.TrimSpace(id.Entry) == "" || strings.TrimSpace(id.Target) == "" {
		return fmt.Errorf("evidence identity: missing entry or target")
	}
	return nil
}

// EvidenceSource identifies the producer and locator of a derived SASS or
// occupancy fact.
type EvidenceSource struct {
	Identity EvidenceIdentity `json:"identity"`
	Producer string           `json:"producer"`
	Locator  string           `json:"locator"`
}

// EvidenceRecord holds a cycle-free derived or unavailable evidence fact ready
// for admission into [github.com/tmc/lib/nvidia/x/obs/diag].
type EvidenceRecord struct {
	Available bool           `json:"available"`
	Number    *float64       `json:"number,omitempty"`
	Unit      string         `json:"unit,omitempty"`
	Basis     string         `json:"basis,omitempty"`
	Source    EvidenceSource `json:"source"`
	Reason    string         `json:"reason,omitempty"`
}

// PeakGPREvidence derives peak live GPR count from [ParseLifeRangeCount] output.
// Only the exact entry is admitted. A missing or empty map is unavailable;
// a present zero count remains a real derived zero. This is not an allocated
// register count or compiler spill proof.
func PeakGPREvidence(pressure map[string]map[uint64]RegisterPressure, source EvidenceSource) (EvidenceRecord, error) {
	if err := source.Identity.Validate(); err != nil {
		return EvidenceRecord{}, err
	}
	if strings.TrimSpace(source.Producer) == "" || strings.TrimSpace(source.Locator) == "" {
		return EvidenceRecord{}, fmt.Errorf("pressure evidence: missing producer or locator")
	}
	rows, ok := pressure[source.Identity.Entry]
	if !ok || len(rows) == 0 {
		return EvidenceRecord{Source: source, Reason: "nvdisasm life-range rows unavailable for exact entry"}, nil
	}
	peak := 0
	for _, row := range rows {
		if row.GPR < 0 || row.Pred < 0 || row.UGPR < 0 || row.UPred < 0 {
			return EvidenceRecord{}, fmt.Errorf("pressure evidence: negative register count")
		}
		peak = max(peak, row.GPR)
	}
	number := float64(peak)
	return EvidenceRecord{
		Available: true,
		Number:    &number,
		Unit:      "registers",
		Source:    source,
		Basis:     "maximum GPR over parsed nvdisasm life-range rows for exact entry; static dataflow interpretation, not allocated registers or spill proof",
	}, nil
}

// OccupancyEvidence derives a theoretical occupancy ceiling from compiled
// resources and launch geometry. ResourcesKnown must describe all required
// resource metadata; absent metadata is not an observed zero allocation.
func (k KernelResource) OccupancyEvidence(source EvidenceSource, threads, dynamicShared int, resourcesKnown bool) (EvidenceRecord, error) {
	if err := source.Identity.Validate(); err != nil {
		return EvidenceRecord{}, err
	}
	if k.Name != source.Identity.Entry {
		return EvidenceRecord{}, fmt.Errorf("occupancy evidence: entry mismatch")
	}
	if strings.TrimSpace(source.Producer) == "" || strings.TrimSpace(source.Locator) == "" {
		return EvidenceRecord{}, fmt.Errorf("occupancy evidence: missing producer or locator")
	}
	if k.Registers < 0 || k.StaticSharedMem < 0 || k.StackFrameBytes < 0 || k.ConstantBankSize < 0 || dynamicShared < 0 || threads <= 0 {
		return EvidenceRecord{}, fmt.Errorf("occupancy evidence: invalid resources or launch geometry")
	}
	dev, err := LookupDevice(source.Identity.Target)
	if err != nil {
		return EvidenceRecord{}, err
	}
	if threads > dev.MaxThreadsPerBlock || dev.WarpSize <= 0 || dev.RegAllocationUnit <= 0 || dev.SmemAllocationUnit <= 0 {
		return EvidenceRecord{}, fmt.Errorf("occupancy evidence: invalid device or excessive block size")
	}
	if threads > math.MaxInt-(dev.WarpSize-1) || k.StaticSharedMem > math.MaxInt-dynamicShared {
		return EvidenceRecord{}, fmt.Errorf("occupancy evidence: resource addition overflows")
	}
	shared := k.StaticSharedMem + dynamicShared
	if shared > math.MaxInt-(dev.SmemAllocationUnit-1) || k.Registers > math.MaxInt/dev.WarpSize {
		return EvidenceRecord{}, fmt.Errorf("occupancy evidence: resource rounding or multiplication overflows")
	}
	registers := k.Registers * dev.WarpSize
	if registers > math.MaxInt-(dev.RegAllocationUnit-1) {
		return EvidenceRecord{}, fmt.Errorf("occupancy evidence: register rounding overflows")
	}
	warps := (threads + dev.WarpSize - 1) / dev.WarpSize
	registers = roundUp(registers, dev.RegAllocationUnit)
	if registers > math.MaxInt/warps {
		return EvidenceRecord{}, fmt.Errorf("occupancy evidence: block register count overflows")
	}
	if !resourcesKnown || !k.RegisterAllocation.available() {
		return EvidenceRecord{Source: source, Reason: "required compiled resource metadata unavailable"}, nil
	}
	report := k.CalculateDevice(dev, threads, dynamicShared)
	if !report.Available {
		reason := report.UnavailableReason
		if reason == "" {
			reason = "theoretical occupancy model unavailable"
		}
		return EvidenceRecord{Source: source, Reason: reason}, nil
	}
	number := report.Occupancy
	return EvidenceRecord{
		Available: true,
		Number:    &number,
		Unit:      "ratio",
		Source:    source,
		Basis:     fmt.Sprintf("Calculate: architecture=%s threads=%d registers=%d static_shared=%d dynamic_shared=%d; theoretical residency ceiling, not runtime occupancy", report.Architecture, threads, k.Registers, k.StaticSharedMem, dynamicShared),
	}, nil
}
