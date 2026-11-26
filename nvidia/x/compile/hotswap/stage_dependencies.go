package hotswap

import (
	"errors"
	"fmt"
	"strings"
)

// StageKernelArtifact identifies the CUBIN and entry point approved for one
// named function in a qualified stage's context. CUBINSHA256 accepts 64
// lowercase hexadecimal digits with an optional "sha256:" prefix.
type StageKernelArtifact struct {
	Function    string
	CUBINSHA256 string
	Entry       string
}

type stageQualification struct {
	library string
	kernels []StageKernelArtifact // In StageSpec.Functions order.
}

func qualifyStage(spec StageSpec, digest string, kernels []StageKernelArtifact) (stageQualification, error) {
	digest = strings.TrimPrefix(digest, "sha256:")
	if !validStageSHA256(digest) {
		return stageQualification{}, errors.New("invalid qualified artifact digest")
	}
	spec, err := validateStageSpec(spec)
	if err != nil {
		return stageQualification{}, err
	}
	if len(kernels) != len(spec.Functions) {
		return stageQualification{}, errors.New("qualified stage requires an artifact for every named function")
	}
	byName := make(map[string]StageKernelArtifact, len(kernels))
	for _, k := range kernels {
		k.CUBINSHA256 = strings.TrimPrefix(k.CUBINSHA256, "sha256:")
		if k.Function == "" || !validStageSHA256(k.CUBINSHA256) || k.Entry == "" || byName[k.Function].Function != "" {
			return stageQualification{}, fmt.Errorf("invalid or duplicate qualified kernel artifact for %q", k.Function)
		}
		byName[k.Function] = k
	}
	qualification := stageQualification{library: digest}
	for _, f := range spec.Functions {
		k, ok := byName[f.Name]
		if !ok {
			return stageQualification{}, fmt.Errorf("missing qualified kernel artifact for %q", f.Name)
		}
		qualification.kernels = append(qualification.kernels, k)
	}
	return qualification, nil
}

func checkStageKernelArtifact(want StageKernelArtifact, owner *nativeKernel) error {
	if owner.cubinSHA256 != want.CUBINSHA256 || owner.entry != want.Entry {
		return fmt.Errorf("stage function %q: loaded CUBIN or entry differs from qualified artifact", want.Function)
	}
	return nil
}

// stageDependencies retains the exact kernel generations used by one stage
// version, including retained versions available for revert.
type stageDependencies struct {
	pins []*generationPin
}

func (d *stageDependencies) Close() error {
	for i, p := range d.pins {
		if p == nil {
			continue
		}
		var err error
		if p.released.Load() {
			p.table.mu.Lock()
			err = p.table.collectLocked()
			p.table.mu.Unlock()
		} else {
			err = p.release()
		}
		if err != nil {
			return err
		}
		d.pins[i] = nil
	}
	return nil
}
