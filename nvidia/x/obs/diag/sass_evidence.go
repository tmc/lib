package diag

import (
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

// PeakGPRValue derives peak live GPR count from [sass.ParseLifeRangeCount] output.
// Only the exact entry is admitted. A missing or empty map is unavailable;
// a present zero count remains a real derived zero. This is not an allocated
// register count or compiler spill proof.
func PeakGPRValue(pressure map[string]map[uint64]sass.RegisterPressure, source EvidenceSource) (EvidenceValue, error) {
	rec, err := sass.PeakGPREvidence(pressure, sass.EvidenceSource{
		Identity: sass.EvidenceIdentity{
			ArtifactDigest: source.Identity.ArtifactDigest,
			Entry:          source.Identity.Entry,
			Target:         source.Identity.Target,
			CompilerKey:    source.Identity.CompilerKey,
			WorkloadKey:    source.Identity.WorkloadKey,
		},
		Producer: source.Producer,
		Locator:  source.Locator,
	})
	if err != nil {
		return EvidenceValue{}, err
	}
	if !rec.Available {
		return NewEvidence(EvidenceRecord{Source: source, Reason: rec.Reason})
	}
	return NewEvidence(EvidenceRecord{
		Class:  Derived,
		Number: rec.Number,
		Unit:   rec.Unit,
		Basis:  rec.Basis,
		Source: source,
	})
}

// OccupancyValue derives a theoretical occupancy ceiling from compiled
// resources and launch geometry. ResourcesKnown must describe all required
// resource metadata; absent metadata is not an observed zero allocation.
func OccupancyValue(k sass.KernelResource, source EvidenceSource, threads, dynamicShared int, resourcesKnown bool) (EvidenceValue, error) {
	rec, err := k.OccupancyEvidence(sass.EvidenceSource{
		Identity: sass.EvidenceIdentity{
			ArtifactDigest: source.Identity.ArtifactDigest,
			Entry:          source.Identity.Entry,
			Target:         source.Identity.Target,
			CompilerKey:    source.Identity.CompilerKey,
			WorkloadKey:    source.Identity.WorkloadKey,
		},
		Producer: source.Producer,
		Locator:  source.Locator,
	}, threads, dynamicShared, resourcesKnown)
	if err != nil {
		return EvidenceValue{}, err
	}
	if !rec.Available {
		return NewEvidence(EvidenceRecord{Source: source, Reason: rec.Reason})
	}
	return NewEvidence(EvidenceRecord{
		Class:  Derived,
		Number: rec.Number,
		Unit:   rec.Unit,
		Basis:  rec.Basis,
		Source: source,
	})
}
