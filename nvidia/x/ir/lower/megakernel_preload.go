package lower

import (
	"fmt"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/tile/mega"
)

// The largest box a tensor map prefetches at once, in bytes along a row
// and in rows.
const preloadBox = 256

// preloadMap returns the shape of the byte tensor map an L2 preload of t
// prefetches through: rows of inner bytes, outer of them, read in boxes of
// boxInner by boxOuter. It returns why t has no such map, or "".
//
// The map views t as bytes, whatever its element type, with every
// dimension but the last folded into the rows.
func preloadMap(t Tensor) (inner, outer, boxInner, boxOuter int, refusal string) {
	if len(t.Shape) == 0 || size(t.Shape) <= 0 {
		return 0, 0, 0, 0, fmt.Sprintf("%s has no extent", t.Name)
	}
	inner = t.Shape[len(t.Shape)-1] * t.DType.Bits() / 8
	outer = size(t.Shape) / t.Shape[len(t.Shape)-1]
	if inner%16 != 0 {
		return 0, 0, 0, 0, fmt.Sprintf("rows of %s are %d bytes, and a tensor map needs a multiple of 16", t.Name, inner)
	}
	return inner, outer, min(inner, preloadBox), min(outer, preloadBox), ""
}

// preloadEmitRefusal returns why the plain emitter cannot issue the legal
// preload p of stage i, or "".
func (m Megakernel) preloadEmitRefusal(i int, p Preload) string {
	if p.Place != LoadL2 {
		return fmt.Sprintf("a preload to %s is not implemented", p.Place)
	}
	t := m.Inputs[slices.IndexFunc(m.Inputs, func(t Tensor) bool { return t.Name == p.Tensor })]
	_, _, _, _, refusal := preloadMap(t)
	return refusal
}

// l2Preloads returns the tensors the stages of m preload to L2, each once,
// in stage order, or an error naming a preload that is not legal or that
// the emitter cannot issue.
func (m Megakernel) l2Preloads() ([]Tensor, error) {
	var tensors []Tensor
	for i, st := range m.Stages {
		for j, p := range st.Impl.Preload {
			if p.Place != LoadL2 {
				continue
			}
			reason := m.preloadRefusal(i, p)
			if reason == "" && slices.ContainsFunc(st.Impl.Preload[:j], func(q Preload) bool { return q.Tensor == p.Tensor }) {
				reason = fmt.Sprintf("%s is preloaded twice", p.Tensor)
			}
			if reason == "" {
				reason = m.preloadEmitRefusal(i, p)
			}
			if reason != "" {
				return nil, fmt.Errorf("megakernel %s: stage %d: %s: %s", m.Name, i, p, reason)
			}
			if !slices.ContainsFunc(tensors, func(t Tensor) bool { return t.Name == p.Tensor }) {
				tensors = append(tensors, m.Inputs[slices.IndexFunc(m.Inputs, func(t Tensor) bool { return t.Name == p.Tensor })])
			}
		}
	}
	return tensors, nil
}

// preloadParam returns the name of the kernel parameter that holds the
// tensor map of the preloaded tensor named name.
func preloadParam(name string) string {
	return "eg_pl_" + name
}

// kernelParams returns the parameters of the megakernel's entry: those of
// its launchers ([Megakernel.params]) and then a tensor map for each
// tensor in preloads. The launchers encode the maps; their own parameters
// do not change.
func (m Megakernel) kernelParams(preloads []Tensor) []string {
	params := m.params()
	for _, t := range preloads {
		params = append(params, "EG_PL_TMAP "+preloadParam(t.Name))
	}
	return params
}

// preloadCUDA returns the statements that issue the L2 preloads of st.
// The stage's blocks divide a tensor's boxes among them, so that each box
// is asked for once in a launch and not once by every block: the first
// thread of the block with stage-local index eg_local asks for the boxes
// whose index, counting along rows first, is eg_local modulo the stage's
// blocks.
func preloadCUDA(ind string, st MegaStage, preloads []Tensor) string {
	var b strings.Builder
	for _, p := range st.Impl.Preload {
		if p.Place != LoadL2 {
			continue
		}
		t := preloads[slices.IndexFunc(preloads, func(t Tensor) bool { return t.Name == p.Tensor })]
		inner, outer, boxInner, boxOuter, _ := preloadMap(t)
		fmt.Fprintf(&b, "%sif (threadIdx.x == 0) eg_preload_l2(&%s, %d, %d, %d, %d, eg_local, %d);\n",
			ind, preloadParam(t.Name), inner, outer, boxInner, boxOuter, max(st.Blocks, 1))
	}
	return b.String()
}

// preloadPrelude returns the definitions the L2 preloads of a megakernel need.
func preloadPrelude() (string, error) {
	return mega.CUDALowerPreloadPrelude()
}
