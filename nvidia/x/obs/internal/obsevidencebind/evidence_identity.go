package obsevidencebind

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
	"github.com/tmc/lib/nvidia/x/obs/diag/obsevidence"
)

func BindEvidence(a *kernel.Artifact, w nvrtc.WorkloadIdentity, compilerKey string) (obsevidence.EvidenceIdentity, error) {
	if a == nil {
		return obsevidence.EvidenceIdentity{}, fmt.Errorf("bind evidence: nil artifact")
	}
	if kind := a.Kind(); kind < kernel.KindPTX || kind > kernel.KindTileIR {
		return obsevidence.EvidenceIdentity{}, fmt.Errorf("bind evidence: unknown artifact kind")
	}
	if err := a.Validate(); err != nil {
		return obsevidence.EvidenceIdentity{}, fmt.Errorf("bind evidence: %w", err)
	}
	if strings.TrimSpace(w.ProgramID) == "" || strings.TrimSpace(w.NumericalMode) == "" {
		return obsevidence.EvidenceIdentity{}, fmt.Errorf("bind evidence: incomplete workload")
	}
	for _, dim := range w.ShapeDims {
		if dim < 0 {
			return obsevidence.EvidenceIdentity{}, fmt.Errorf("bind evidence: negative workload extent")
		}
	}
	id := obsevidence.EvidenceIdentity{ArtifactDigest: a.Digest(), Entry: a.EntryPoint(), Target: a.Target(), CompilerKey: compilerKey, WorkloadKey: w.Key()}
	if err := id.Validate(); err != nil {
		return obsevidence.EvidenceIdentity{}, fmt.Errorf("bind evidence: %w", err)
	}
	return id, nil
}
