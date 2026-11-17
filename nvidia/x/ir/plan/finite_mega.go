package plan

import (
	"fmt"
	"math"
	"strings"

	cudakernel "github.com/tmc/lib/nvidia/x/cuda/kernel"
	cudashape "github.com/tmc/lib/nvidia/x/host/shape"
	cudair "github.com/tmc/lib/nvidia/x/ir/graph"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

func WithFiniteMega(enable bool) PlanOption {
	return func(c *planConfig) error {
		if c.countedCTAs != 0 {
			return fmt.Errorf("%w: finite and counted Mega are separate modes", ErrUnsupportedBackend)
		}
		c.finiteMega = enable
		return nil
	}
}

func finiteMegaArtifact(snap nodeSnapshot, target string) (*cudakernel.Artifact, []string, error) {
	return planMegaArtifact(snap, target, 0)
}

func planMegaArtifact(snap nodeSnapshot, target string, ctas uint32) (*cudakernel.Artifact, []string, error) {
	if ctas != 0 {
		major, _, _, err := cudakernel.ParseArch(target)
		if err != nil || !strings.HasPrefix(target, "sm_") || major < 8 || ctas < 2 || ctas > 1024 {
			return nil, nil, fmt.Errorf("%w: counted worker target or CTA count", ErrUnsupportedBackend)
		}
	}
	if snap == nil {
		return nil, nil, ErrUnsupportedBackend
	}
	order := snap.Order()
	if len(order) == 0 || len(order) > 256 {
		return nil, nil, fmt.Errorf("%w: finite worker requires 1..256 nodes", ErrUnsupportedBackend)
	}
	indices := make(map[string]int, len(order))
	var names []string
	steps := make([]mega.FiniteWorkerNode, len(order))
	for i, n := range order {
		if n.Type != cudair.Float32 || n.NumElements() <= 0 || uint64(n.NumElements()) > math.MaxUint32-uint64(mega.FiniteWorkerStride(ctas))+1 || !cudashape.IsContiguousRowMajor(n.Shape, n.Strides) {
			return nil, nil, fmt.Errorf("%w: finite worker requires nonempty contiguous FP32 node %s", ErrUnsupportedBackend, n.Name)
		}
		indices[n.Name] = i
		names = append(names, n.Name)
		steps[i] = mega.FiniteWorkerNode{IsInput: n.Kind == cudair.KindInput, Op: n.Op, NumElements: n.NumElements()}
	}
	for j, n := range order {
		if n.Kind == cudair.KindInput {
			continue
		}
		valid := false
		switch n.Kind {
		case cudair.KindUnary:
			valid = len(n.Inputs) == 1 && (n.Op == "neg" || n.Op == "relu")
		case cudair.KindBinary:
			valid = len(n.Inputs) == 2 && (n.Op == "add" || n.Op == "mul" || n.Op == "multiply") && n.Inputs[0].NumElements() == n.NumElements() && n.Inputs[1].NumElements() == n.NumElements()
		case cudair.KindReduce:
			valid = len(n.Inputs) == 1 && n.Op == "sum" && len(n.Axes) == 1 && n.Axes[0] >= 0 && n.Axes[0] < len(n.Inputs[0].Shape)
		}
		if !valid {
			return nil, nil, fmt.Errorf("%w: finite worker operation %s", ErrUnsupportedBackend, n.Op)
		}
		steps[j].Input0Idx = indices[n.Inputs[0].Name]
		if n.Kind == cudair.KindBinary {
			steps[j].Input1Idx = indices[n.Inputs[1].Name]
		} else if n.Kind == cudair.KindReduce {
			steps[j].IsReduce = true
			axis := n.Axes[0]
			stride := 1
			for _, extent := range n.Inputs[0].Shape[axis+1:] {
				stride *= extent
			}
			steps[j].ReduceStride = stride
			steps[j].ReduceExtent = n.Inputs[0].Shape[axis]
		}
	}
	ptxSrc, entry, params, err := mega.EmitFiniteMegaWorkerPTX(target, ctas, steps)
	if err != nil {
		return nil, nil, err
	}
	schema, err := cudakernel.NewSchema(params...)
	if err != nil {
		return nil, nil, err
	}
	art, err := cudakernel.NewArtifact(cudakernel.KindPTX, []byte(ptxSrc), entry, schema, target)
	if err != nil {
		return nil, nil, err
	}
	return art, names, nil
}
