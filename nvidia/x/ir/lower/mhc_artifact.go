package lower

import (
	"context"
	"fmt"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	cudakernel "github.com/tmc/lib/nvidia/x/cuda/kernel"
)

func mhcSchema(names []string) (cudakernel.Schema, error) {
	var params []cudakernel.Param
	for _, name := range names {
		params = append(params, cudakernel.Param{Name: name, Type: "ptr", ByteWidth: 8, Alignment: 8, IsPointer: true})
	}
	params = append(params, cudakernel.Param{Name: "count", Type: "s32", ByteWidth: 4, Alignment: 4})
	return cudakernel.NewSchema(params...)
}

// CompileMHC compiles the specialized pair to immutable PTX artifacts with
// explicit parameter schemas. It performs no device load or launch. Resources
// not reported by the compiler remain unknown (zero), rather than estimates.
// ExecuteMHC compiles the identical source and flags for its stream's device.
func CompileMHC(c MHCConfig, major, minor int) ([2]*cudakernel.Artifact, error) {
	var out [2]*cudakernel.Artifact
	sources, err := MHCSource(c)
	if err != nil {
		return out, err
	}
	for i, s := range sources {
		cm, err := nvrtc.Compile(s.Source, nvrtc.WithArch(major, minor), nvrtc.WithFlag("--fmad=false"))
		if err != nil {
			return out, fmt.Errorf("cudafuse: compile mhc %s: %w", s.Name, err)
		}
		out[i], err = mhcModuleArtifact(cm, s, major, minor)
		if err != nil {
			return out, err
		}
	}
	return out, nil
}

func compileMHCArtifact(ctx context.Context, s FusedKernel, major, minor int, opts ...nvrtc.Option) (*cudakernel.Artifact, string, error) {
	cm, err := nvrtc.CompileContext(ctx, s.Source, opts...)
	if err != nil {
		return nil, "", err
	}
	art, err := mhcModuleArtifact(cm, s, major, minor)
	return art, cm.Key(), err
}

func mhcModuleArtifact(cm *nvrtc.CompiledModule, s FusedKernel, major, minor int) (*cudakernel.Artifact, error) {
	names := append(append([]string(nil), s.Inputs...), s.Outputs...)
	schema, err := mhcSchema(names)
	if err != nil {
		return nil, err
	}
	return cm.ToArtifact(s.Name, schema, fmt.Sprintf("compute_%d%d", major, minor))
}
