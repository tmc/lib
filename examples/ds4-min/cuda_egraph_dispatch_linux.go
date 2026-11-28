package main

import (
	"errors"
	"fmt"
	"io"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/ir/egraph"
)

const (
	cudaEGraphWidth = 4096
	cudaEGraphMid   = 2048
	cudaEGraphSlots = 6
)

var cudaEGraphRoutedEntries = [...]struct{ op, entry string }{
	{"iq2_xxs_selected_matvec_q8_1", "ds4_egraph_iq2_q81"},
	{"fused_swiglu_q8_1", "ds4_egraph_swiglu_q81"},
	{"q2_k_selected_matvec_q8_1_raw_simd", "ds4_egraph_q2_q81"},
}

type cudaEGraphRoutedFFN struct {
	module          *cuda.Module
	iq2, swiglu, q2 *cuda.Kernel
	loadCleanup     io.Closer
}

func cudaEGraphRoutedSource() (string, error) {
	g := egraph.New()
	gw := g.Add(egraph.NewLeaf("gate_weights"))
	uw := g.Add(egraph.NewLeaf("up_weights"))
	dw := g.Add(egraph.NewLeaf("down_weights"))
	x := g.Add(egraph.NewLeaf("q81_input"))
	ids := g.Add(egraph.NewLeaf("expert_ids"))
	weights := g.Add(egraph.NewLeaf("routing_weights"))
	gate := g.Add(egraph.NewNode(cudaEGraphRoutedEntries[0].op, gw, x, ids))
	up := g.Add(egraph.NewNode(cudaEGraphRoutedEntries[0].op, uw, x, ids))
	mid := g.Add(egraph.NewNode(cudaEGraphRoutedEntries[1].op, gate, up, weights))
	down := g.Add(egraph.NewNode(cudaEGraphRoutedEntries[2].op, dw, mid, ids))
	var code strings.Builder
	for i, root := range []egraph.Id{gate, mid, down} {
		entry := cudaEGraphRoutedEntries[i]
		expr, _, err := egraph.ExtractBest(g, root, egraph.AstSizeCost{})
		if err != nil {
			return "", err
		}
		src, err := egraph.GenerateCUDA(expr, egraph.CodegenOptions{KernelName: entry.entry, Precision: "q8_1"})
		if err != nil {
			return "", err
		}
		code.WriteString(src)
		code.WriteByte('\n')
	}
	return code.String(), nil
}

func (r *cudaRuntime) loadEGraphRoutedFFN() error {
	p := &r.egraphRoutedFFN
	if p.q2 != nil {
		return nil
	}
	if p.loadCleanup != nil {
		if err := p.loadCleanup.Close(); err != nil {
			return fmt.Errorf("cuda: release failed e-graph load: %w", err)
		}
		p.loadCleanup = nil
	}
	if p.module == nil {
		source, err := cudaEGraphRoutedSource()
		if err != nil {
			return fmt.Errorf("cuda: lower routed FFN: %w", err)
		}
		opts := append(cudaMathCompileOptions(r.major, r.minor), nvrtc.WithName("ds4_egraph_routed_ffn.cu"))
		compiled, err := nvrtc.Compile(source, opts...)
		if err != nil {
			return fmt.Errorf("cuda: compile routed FFN: %w", err)
		}
		p.module, err = compiled.LoadOutputModule(r.device, nvrtc.OutputCUBIN)
		if err != nil {
			errors.As(err, &p.loadCleanup)
			return fmt.Errorf("cuda: load routed FFN: %w", err)
		}
	}
	for i, dst := range []**cuda.Kernel{&p.iq2, &p.swiglu, &p.q2} {
		entry := cudaEGraphRoutedEntries[i].entry
		fn, err := p.module.Function(entry)
		if err != nil {
			return fmt.Errorf("cuda: bind routed FFN kernel %q: %w", entry, err)
		}
		*dst = fn
	}
	return nil
}

func (r *cudaRuntime) admitEGraphRoutedFFN(s *cudaTokenState, l *cudaLayer, aligned, projected bool, extents [7]int) bool {
	if r.cudaFoundation == nil || !r.egraphRoutedDecode || !r.disableGraphs || projected || aligned || s != &r.state.cudaTokenState ||
		r.disableSIMDExperts || r.streamingExperts != nil || r.collectors != nil ||
		r.dspark != nil || r.steering != nil || r.phaseMark != nil ||
		r.major != 12 || r.minor != 1 {
		return false
	}
	gate, up, down := l.expertGate, l.expertUp, l.expertDown
	if cudaExpertProfile(gate, typeIQ2XXS, 66) != nil || cudaExpertProfile(up, typeIQ2XXS, 66) != nil ||
		cudaExpertProfile(down, typeQ2K, 84) != nil {
		return false
	}
	experts := gate.dimensions[2]
	return slices.Equal(gate.dimensions, []uint64{cudaEGraphWidth, cudaEGraphMid, experts}) &&
		slices.Equal(up.dimensions, gate.dimensions) &&
		slices.Equal(down.dimensions, []uint64{cudaEGraphMid, cudaEGraphWidth, experts}) &&
		extents == [7]int{
			cudaEGraphWidth / 32 * 36, cudaEGraphSlots, cudaEGraphSlots,
			cudaEGraphSlots * cudaEGraphMid, cudaEGraphSlots * cudaEGraphMid,
			cudaEGraphSlots * cudaEGraphMid / 32 * 36, cudaEGraphSlots * cudaEGraphWidth,
		}
}

func (r *cudaRuntime) encodeEGraphRoutedFFN(s *cudaTokenState, l *cudaLayer) error {
	if err := r.loadEGraphRoutedFFN(); err != nil {
		return err
	}
	p := &r.egraphRoutedFFN
	experts := int32(l.expertGate.dimensions[2])
	stream := r.stream()
	if err := p.iq2.Grid(cudaEGraphMid/2, cudaEGraphSlots, 1).Block(64, 1, 1).On(stream).Launch(
		l.expertGate.device, s.expertIDs, s.q81Input, s.expertGate, int32(cudaEGraphMid), int32(cudaEGraphWidth), experts,
	); err != nil {
		return fmt.Errorf("cuda: e-graph routed gate: %w", err)
	}
	if err := p.iq2.Grid(cudaEGraphMid/2, cudaEGraphSlots, 1).Block(64, 1, 1).On(stream).Launch(
		l.expertUp.device, s.expertIDs, s.q81Input, s.expertUp, int32(cudaEGraphMid), int32(cudaEGraphWidth), experts,
	); err != nil {
		return fmt.Errorf("cuda: e-graph routed up: %w", err)
	}
	if err := p.swiglu.Grid(cudaEGraphSlots*cudaEGraphMid/32, 1, 1).Block(32, 1, 1).On(stream).Launch(
		s.expertGate, s.expertUp, s.expertW, s.q81Experts, int32(cudaEGraphMid), int32(cudaEGraphSlots),
	); err != nil {
		return fmt.Errorf("cuda: e-graph routed SwiGLU: %w", err)
	}
	if err := p.q2.Grid(cudaEGraphWidth/2, cudaEGraphSlots, 1).Block(64, 1, 1).On(stream).Launch(
		l.expertDown.device, s.expertIDs, s.q81Experts, s.expertDown, int32(cudaEGraphWidth), int32(cudaEGraphMid), experts,
	); err != nil {
		return fmt.Errorf("cuda: e-graph routed down: %w", err)
	}
	return nil
}
