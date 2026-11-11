package cudalower

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"strings"
)

// An Instance is one distinct kernel among the launches of a set of
// plans. Two launches are one instance when their kernel source and
// launcher are the same text once each kernel's name is replaced by a
// placeholder: they compile to the same code, so a compile cache keyed by
// source builds it once. Sizes passed as launch arguments, such as a
// GEMM's M, do not make instances distinct; sizes, buffer names and
// schedules emitted into the source do.
type Instance struct {
	Kind     string   `json:"kind"`     // gemm, tile, mma, umma, quant, row, rope, attention, topk, align or expert_sum
	Digest   string   `json:"digest"`   // SHA-256 of the name-free source and launcher
	Launches []string `json:"launches"` // plan/kernel of each launch, in plan order
}

// Instances returns the distinct kernels the plans launch, in order of
// first launch.
func Instances(plans ...*Plan) ([]Instance, error) {
	var out []Instance
	index := make(map[string]int)
	for _, p := range plans {
		for _, k := range p.Kernels {
			src, l, err := k.source()
			if err != nil {
				return nil, fmt.Errorf("instances: plan %s: %w", p.Name, err)
			}
			name := planKernelName(k)
			text := strings.ReplaceAll(src+"\n"+l, name, "\x00")
			sum := sha256.Sum256([]byte(text))
			key := planKernelKind(k) + ":" + hex.EncodeToString(sum[:])
			launch := p.Name + "/" + name
			if i, ok := index[key]; ok {
				out[i].Launches = append(out[i].Launches, launch)
				continue
			}
			index[key] = len(out)
			out = append(out, Instance{Kind: planKernelKind(k), Digest: hex.EncodeToString(sum[:]), Launches: []string{launch}})
		}
	}
	return out, nil
}

func planKernelKind(k PlanKernel) string {
	switch {
	case k.GEMM != nil:
		return "gemm"
	case k.Tile != nil:
		return "tile"
	case k.MMA != nil:
		return "mma"
	case k.UMMA != nil:
		return "umma"
	case k.Quant != nil:
		return "quant"
	case k.RoPE != nil:
		return "rope"
	case k.Attention != nil:
		return "attention"
	case k.TopK != nil:
		return "topk"
	case k.Align != nil:
		return "align"
	case k.ExpertSum != nil:
		return "expert_sum"
	default:
		return "row"
	}
}
