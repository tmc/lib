package httpapi

import (
	"encoding/json"
	"errors"
	"fmt"
	"slices"

	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/compile/hotswap/stage"
	"github.com/tmc/lib/nvidia/x/host/receipt"
)

// StageQualification authorizes one exact source and compile configuration.
// Its zero value is invalid. The embedding application supplies qualifications
// from its trusted receipt store.
type StageQualification struct {
	sourceDigest    string
	artifactSHA256  string
	kernelArtifacts []hotswap.StageKernelArtifact
}

// QualifyStage validates a passing receipt against the retained candidate
// artifact and binds it to the supplied stage source. The caller attests that
// source and artifact correspond. This check does not reproduce compilation,
// timings or correctness. For a native stage, the caller also supplies the
// approved CUBIN digest and entry for each named function.
func QualifyStage(source stage.Source, candidate []byte, r *receipt.Receipt, kernels ...hotswap.StageKernelArtifact) (StageQualification, error) {
	if source.Code == "" || len(candidate) == 0 || r == nil {
		return StageQualification{}, errors.New("httpapi: stage qualification requires source, candidate artifact and receipt")
	}
	if err := r.Validate(); err != nil {
		return StageQualification{}, fmt.Errorf("httpapi: invalid stage receipt: %w", err)
	}
	if r.Verdict != receipt.Pass {
		return StageQualification{}, errors.New("httpapi: stage receipt did not pass")
	}
	if receipt.DigestBytes(candidate) != r.Candidate.SHA256 {
		return StageQualification{}, errors.New("httpapi: stage receipt candidate digest mismatch")
	}
	hasStatic := false
	for _, check := range r.Checks {
		hasStatic = hasStatic || check.Name == receipt.CheckStaticContract
		if want, ok := receipt.ExpectedCheckDigest(r, check.Name); ok && check.DefinitionDigest != want {
			return StageQualification{}, fmt.Errorf("httpapi: stage receipt check digest mismatch for %q", check.Name)
		}
	}
	if !hasStatic {
		return StageQualification{}, errors.New("httpapi: stage receipt has no static contract check")
	}
	return StageQualification{sourceDigest: stageSourceDigest(source), artifactSHA256: r.Candidate.SHA256, kernelArtifacts: slices.Clone(kernels)}, nil
}

func stageSourceDigest(source stage.Source) string {
	// Byte slices keep the digest sensitive to exact source and flag bytes,
	// including non-UTF-8 data. Flag order is significant.
	fields := struct {
		Code  []byte
		Flags [][]byte
		CUDA  bool
	}{Code: []byte(source.Code), CUDA: source.CUDA}
	for _, flag := range source.Flags {
		fields.Flags = append(fields.Flags, []byte(flag))
	}
	b, _ := json.Marshal(fields)
	return receipt.DigestBytes(b)
}
