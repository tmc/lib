package egraph_test

import (
	"errors"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	cudashape "github.com/tmc/lib/nvidia/x/host/shape"
	"github.com/tmc/lib/nvidia/x/ir/egraph"
	cudair "github.com/tmc/lib/nvidia/x/ir/graph"
)

// TestDecodeFFNGraphIsCUDAAddressable is the S0 decode-only CPU gate.  It
// exercises saturation, extraction, and code generation over the Q8_1-shaped
// shared/routed FFN terminals used by ds4 decode.
func TestDecodeFFNGraphIsCUDAAddressable(t *testing.T) {
	// Exercise the real mandatory hoist proof before testing the selected
	// terminal.  A hand-written equivalent rule would miss this contract.
	g := egraph.New()
	gw := g.Add(egraph.NewLeaf("q2_weights"))
	gs := g.Add(egraph.NewLeaf("q2_scales"))
	gx := g.Add(egraph.NewLeaf("hidden_q8_1"))
	loadID := g.Add(egraph.NewNode("load_unhoisted_q2k", gw, gs))
	hoistRoot := g.Add(egraph.NewNode("q2_k_matvec", loadID, gx))
	state := egraph.NewSearchState(g, map[string]egraph.Id{"root": hoistRoot})
	shape, err := cudashape.New(256)
	if err != nil {
		t.Fatal(err)
	}
	meta := egraph.TypedMetadata{Shape: shape, DType: cudair.Float32, Layout: cudashape.LayoutRowMajor,
		Effect: cudair.EffectReadOnly, Alignment: 16, LoopInvariant: true, NumericalPolicy: "q2k"}
	for _, id := range []egraph.Id{gw, gs, gx, loadID, hoistRoot} {
		state.SetMetadata(id, meta)
	}
	actions := egraph.EnumerateActions(state.Graph, egraph.MandatoryRewriteRules())
	var hoist egraph.ActionCandidate
	found := false
	for _, action := range actions {
		if action.Rule.Name == "hoist_q2k_scales_weights" {
			hoist, found = action, true
			break
		}
	}
	if !found {
		t.Fatal("mandatory Q2_K hoist did not match the decode graph")
	}
	transition, err := state.ApplyAction(hoist)
	if err != nil {
		t.Fatalf("mandatory Q2_K hoist: %v", err)
	}
	canonical, ok := transition.State.CanonicalRoot("root")
	if !ok {
		t.Fatal("missing hoisted root")
	}
	hoisted, _, err := egraph.ExtractBest(transition.State.Graph, canonical, egraph.AstSizeCost{})
	if err != nil {
		t.Fatalf("extract hoisted root: %v", err)
	}
	if _, err := egraph.GenerateCUDA(hoisted, egraph.CodegenOptions{KernelName: "HoistedQ2K", Precision: "q8_1"}); err != nil {
		t.Fatalf("GenerateCUDA(hoisted): %v", err)
	}

	eg := egraph.New()
	x := eg.Add(egraph.NewLeaf("hidden_q8_1"))
	w := eg.Add(egraph.NewLeaf("expert_q2_k"))
	ids := eg.Add(egraph.NewLeaf("expert_ids"))
	load := eg.Add(egraph.NewNode("load_unhoisted_q2k", w, ids))
	root := eg.Add(egraph.NewNode("q2_k_selected_matvec_q8_1", load, x, ids))

	// These names mirror the mandatory ds4 decode rewrites while keeping this
	// S0 test independent of typed metadata required by the production proof.
	rules := []*egraph.Rewrite{
		egraph.MustRewrite("s0_hoist_q2k", "(load_unhoisted_q2k ?w ?ids)", "(hoist_block_q2k ?w ?ids)"),
	}
	egraph.Saturate(eg, rules, 8)
	best, _, err := egraph.ExtractBest(eg, root, egraph.AstSizeCost{})
	if err != nil {
		t.Fatalf("extract: %v", err)
	}
	src, err := egraph.GenerateCUDA(best, egraph.CodegenOptions{
		KernelName: "DecodeFFN",
		Precision:  "q8_1",
	})
	if err != nil {
		t.Fatalf("GenerateCUDA(%s): %v", best, err)
	}
	if !strings.Contains(src, "struct block_q8_1") || !strings.Contains(src, "static_assert(sizeof(block_q8_1) == 36") {
		t.Fatal("generated source does not carry the ds4 Q8_1 ABI")
	}

	for _, op := range []string{
		"rms_quant_q8_1",
		"fused_swiglu_q8_1",
		"q8_0_matvec_q8_1",
		"iq2_xxs_selected_matvec_q8_1",
		"q2_k_selected_matvec_q8_1",
	} {
		t.Run(op, func(t *testing.T) {
			src, err := egraph.GenerateCUDA(&egraph.Expr{Op: op}, egraph.CodegenOptions{
				KernelName: op,
				Precision:  "q8_1",
			})
			if err != nil {
				t.Fatalf("GenerateCUDA: %v", err)
			}
			if op == "rms_quant_q8_1" || op == "fused_swiglu_q8_1" {
				for _, marker := range []string{"block_q8_1* __restrict__ out", ".d =", ".sum ="} {
					if !strings.Contains(src, marker) {
						t.Fatalf("%s does not emit Q8_1 output marker %q", op, marker)
					}
				}
			}
			if op == "fused_swiglu_q8_1" {
				for _, marker := range []string{
					"__shfl_xor_sync(0xffffffff, magnitude, stride)",
					"__shfl_xor_sync(0xffffffff, sum, stride)",
					"roundf(__fdiv_rn(v, d))",
					".d = float_to_half(d)",
				} {
					if !strings.Contains(src, marker) {
						t.Fatalf("SwiGLU Q8_1 does not emit DS4 packing operation %q", marker)
					}
				}
				if strings.Contains(src, "half_to_float(out[") {
					t.Fatal("SwiGLU Q8_1 reloads the rounded storage scale")
				}
			}
			if strings.Contains(op, "selected") {
				for _, marker := range []string{"const int* __restrict__ ids", "blockIdx.y", "ids[slot]", "W +"} {
					if !strings.Contains(src, marker) {
						t.Fatalf("%s does not emit selected-expert marker %q", op, marker)
					}
				}
			}
			if op == "iq2_xxs_selected_matvec_q8_1" {
				for _, marker := range []string{
					"int rows, int cols, int experts",
					"expert < 0 || expert >= experts",
					"output = (size_t)slot * rows + warp",
					"y[output] = __int_as_float",
					"dot += code * (int)x[part].qs[group * 8 + i]",
					"(float)(dot * scale / 8)",
				} {
					if !strings.Contains(src, marker) {
						t.Fatalf("routed gate/up does not emit selected IQ2 operation %q", marker)
					}
				}
			}
			if op == "q2_k_selected_matvec_q8_1" {
				for _, marker := range []string{
					"int rows, int cols, int experts",
					"expert < 0 || expert >= experts",
					"slot_x = x + (size_t)slot * (cols / 32)",
					"q8_1_at(slot_x, b * 256 + elem)",
					"y[(size_t)slot * rows + warp] = __int_as_float",
				} {
					if !strings.Contains(src, marker) {
						t.Fatalf("routed down does not emit slot-local access %q", marker)
					}
				}
			}
			if strings.HasPrefix(op, "q8_0") || op == "q2_k_selected_matvec_q8_1" {
				if !strings.Contains(src, "q8_1_at") {
					t.Fatalf("%s does not load Q8_1 activations", op)
				}
			}
		})
	}
	// Mutation control: replacing a selected lowering with the ordinary matvec
	// must be observable through the selected ABI markers.
	nonSelected, err := egraph.GenerateCUDA(&egraph.Expr{Op: "q2_k_matvec_q8_1"}, egraph.CodegenOptions{
		KernelName: "MutatedSelected",
		Precision:  "q8_1",
	})
	if err != nil {
		t.Fatalf("GenerateCUDA mutation: %v", err)
	}
	if strings.Contains(nonSelected, "const int* __restrict__ ids") || strings.Contains(nonSelected, "ids[warp]") {
		t.Fatal("selected-expert mutation was not detected by the structural gate")
	}
}

func TestDecodeQ8_1GeneratedKernelsCompile(t *testing.T) {
	major, minor := cudatest.RequireNVRTC(t)
	for _, op := range []string{
		"q8_0_matvec_q8_1", "iq2_xxs_matvec_q8_1", "q2_k_matvec_q8_1",
		"iq2_xxs_selected_matvec_q8_1", "q2_k_selected_matvec_q8_1", "fused_swiglu_q8_1",
	} {
		t.Run(op, func(t *testing.T) {
			src, err := egraph.GenerateCUDA(&egraph.Expr{Op: op}, egraph.CodegenOptions{
				KernelName: op,
				Precision:  "q8_1",
			})
			if err != nil {
				t.Fatalf("GenerateCUDA: %v", err)
			}
			if _, err := cudatest.CompileSource(src, major, minor); err != nil {
				t.Fatalf("compile: %v", err)
			}
		})
	}
}

func TestDecodeFFNFullDAGSaturatesAndExtracts(t *testing.T) {
	g := egraph.New()
	hidden := g.Add(egraph.NewLeaf("hidden"))
	normWeight := g.Add(egraph.NewLeaf("norm_weight"))
	gateWeight := g.Add(egraph.NewLeaf("gate_weight"))
	upWeight := g.Add(egraph.NewLeaf("up_weight"))
	downWeight := g.Add(egraph.NewLeaf("down_weight"))
	ids := g.Add(egraph.NewLeaf("expert_ids"))
	norm := g.Add(egraph.NewNode("rmsnorm", hidden, normWeight))
	quant := g.Add(egraph.NewNode("quantize_q8", norm))
	gate := g.Add(egraph.NewNode("gemv", norm, gateWeight))
	up := g.Add(egraph.NewNode("gemv", norm, upWeight))
	unweighted := g.Add(egraph.NewNode("quantize_q8_1", g.Add(egraph.NewNode("mul", g.Add(egraph.NewNode("silu", gate)), up))))
	routingWeights := g.Add(egraph.NewLeaf("routing_weights"))
	routedGate := g.Add(egraph.NewNode("iq2_xxs_selected_matvec_q8_1", gateWeight, quant, ids))
	routedUp := g.Add(egraph.NewNode("iq2_xxs_selected_matvec_q8_1", upWeight, quant, ids))
	weighted := g.Add(egraph.NewNode("weighted_swiglu_clamp10", routedGate, routedUp, routingWeights))
	routedQuant := g.Add(egraph.NewNode("quantize_q8_1", weighted))
	routedDown := g.Add(egraph.NewNode("q2_k_selected_matvec_q8_1", downWeight, routedQuant, ids))

	state := egraph.NewSearchState(g, map[string]egraph.Id{
		"routed_quant": routedQuant, "unweighted": unweighted,
	})
	shape, err := cudashape.New(6, 2048)
	if err != nil {
		t.Fatal(err)
	}
	slotShape, err := cudashape.New(6)
	if err != nil {
		t.Fatal(err)
	}
	meta := egraph.TypedMetadata{Shape: shape, DType: cudair.Float32, Layout: cudashape.LayoutRowMajor,
		Effect: cudair.EffectReadOnly, Alignment: 16, LoopInvariant: true, NumericalPolicy: "swiglu-q8_1"}
	for _, id := range []egraph.Id{routedGate, routedUp, routedQuant} {
		state.SetMetadata(id, meta)
	}
	slotMeta := meta
	slotMeta.Shape = slotShape
	slotMeta.DType = cudair.Float16
	state.SetMetadata(routingWeights, slotMeta)
	var action egraph.ActionCandidate
	for _, candidate := range egraph.EnumerateActions(g, egraph.MandatoryRewriteRules()) {
		if candidate.Rule.Name == "fuse_swiglu_quant_q8_1" {
			action = candidate
			break
		}
	}
	if action.Rule == nil {
		t.Fatal("weighted routed quantizer did not match")
	}
	if _, err := state.ApplyAction(action); !errors.Is(err, egraph.ErrIncompatibleDType) {
		t.Fatalf("Float16 routing weights: got %v, want incompatible dtype", err)
	}
	slotMeta.DType = cudair.Float32
	state.SetMetadata(routingWeights, slotMeta)
	transition, err := state.ApplyAction(action)
	if err != nil {
		t.Fatal(err)
	}
	g = transition.State.Graph
	routedQuant, _ = transition.State.CanonicalRoot("routed_quant")
	unweighted, _ = transition.State.CanonicalRoot("unweighted")
	// Exercise the existing RMS source-lowering gate independently.
	rms := egraph.MustRewrite("s0_rms_quant", "(quantize_q8 (rmsnorm ?x ?w))", "(rms_quant_q8_1 ?x ?w)")
	egraph.Saturate(g, []*egraph.Rewrite{rms}, 8)

	fused, _, err := egraph.ExtractBest(g, routedQuant, egraph.AstSizeCost{})
	if err != nil {
		t.Fatal(err)
	}
	if fused.Op != "fused_swiglu_q8_1" || len(fused.Children) != 3 || fused.Children[2].Op != "routing_weights" {
		t.Fatalf("routed quantizer lost its projected inputs or routing weights: %s", fused)
	}
	plain, _, err := egraph.ExtractBest(g, unweighted, egraph.AstSizeCost{})
	if err != nil {
		t.Fatal(err)
	}
	if plain.Op != "quantize_q8_1" {
		t.Fatalf("unweighted SwiGLU was rewritten to the weighted terminal: %s", plain)
	}

	roots := []struct {
		name string
		id   egraph.Id
	}{
		{"rms", quant}, {"routed_gate", routedGate}, {"routed_up", routedUp}, {"routed_quant", routedQuant},
		{"routed_down", routedDown},
	}
	for _, root := range roots {
		t.Run(root.name, func(t *testing.T) {
			best, _, err := egraph.ExtractBest(g, root.id, egraph.AstSizeCost{})
			if err != nil {
				t.Fatalf("extract: %v", err)
			}
			if best.Op == "rmsnorm" || best.Op == "quantize_q8" || best.Op == "quantize_q8_1" || best.Op == "mul" || best.Op == "gemv" {
				t.Fatalf("%s root remained an unlowered FFN operation: %s", root.name, best)
			}
			if best.Op == "rms_quant_q8_1" || best.Op == "fused_swiglu_q8_1" || strings.Contains(best.Op, "q8_1") {
				if _, err := egraph.GenerateCUDA(best, egraph.CodegenOptions{KernelName: root.name, Precision: "q8_1"}); err != nil {
					t.Fatalf("GenerateCUDA(%s): %v", best, err)
				}
			}
		})
	}
}
