package plan

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/fabric/nvl72"
	"github.com/tmc/lib/nvidia/x/ir/egraph"
	"strings"
)

// RuleOptions parameterizes the step-plan equivalence rewrite rule set returned
// by [Rules].
type RuleOptions struct {
	TotalSMs           int
	SMSplits           []int
	DecodeLengths      []int
	ChunkLengths       []int
	LayerCount         int
	LayerSplitPoints   []int
	TPDegrees          []int
	EPDegrees          []int
	AllowFusedReduce   bool
	PDGroups           [2]string
	PDLengths          []int
	KVBytesPerPos      int
	IncludeCollectives bool
}

// DefaultRuleOptions returns the default [RuleOptions] used for step-plan
// equivalence saturation and soundness verification.
func DefaultRuleOptions() RuleOptions {
	return RuleOptions{
		TotalSMs:         56,
		SMSplits:         []int{14, 28, 42},
		DecodeLengths:    []int{2},
		ChunkLengths:     []int{2, 4, 8, 16},
		LayerCount:       2,
		LayerSplitPoints: []int{1},
		TPDegrees:        []int{2},
		EPDegrees:        []int{2},
		AllowFusedReduce: true,
		PDGroups:         [2]string{"prefill0", "decode1"},
		PDLengths:        []int{2, 4},
		KVBytesPerPos:    64,
	}
}

func (o RuleOptions) normalized() RuleOptions {
	def := DefaultRuleOptions()
	if o.TotalSMs <= 1 {
		o.TotalSMs = def.TotalSMs
	}
	if len(o.SMSplits) == 0 {
		q := o.TotalSMs / 4
		h := o.TotalSMs / 2
		t := o.TotalSMs - q
		for _, k := range []int{q, h, t} {
			if k > 0 && k < o.TotalSMs {
				o.SMSplits = append(o.SMSplits, k)
			}
		}
		if len(o.SMSplits) == 0 && o.TotalSMs > 1 {
			o.SMSplits = []int{1}
		}
	}
	if len(o.DecodeLengths) == 0 {
		o.DecodeLengths = def.DecodeLengths
	}
	if len(o.ChunkLengths) == 0 {
		o.ChunkLengths = def.ChunkLengths
	}
	if o.LayerCount <= 1 {
		o.LayerCount = def.LayerCount
	}
	if len(o.LayerSplitPoints) == 0 {
		o.LayerSplitPoints = []int{o.LayerCount / 2}
	}
	if len(o.TPDegrees) == 0 {
		o.TPDegrees = def.TPDegrees
	}
	if len(o.EPDegrees) == 0 {
		o.EPDegrees = def.EPDegrees
	}
	if o.PDGroups[0] == "" {
		o.PDGroups[0] = def.PDGroups[0]
	}
	if o.PDGroups[1] == "" {
		o.PDGroups[1] = def.PDGroups[1]
	}
	if len(o.PDLengths) == 0 {
		o.PDLengths = def.PDLengths
	}
	if o.KVBytesPerPos <= 0 {
		o.KVBytesPerPos = def.KVBytesPerPos
	}
	return o
}

// Rules returns the step-plan equivalence rewrites configured by opt:
//
//   - mixed/sequential equivalence: mixed(d, p) <=> seq(d, p)
//   - independent decode/prefill commutation: seq(d, p) <=> seq(p, d)
//   - temporal-to-spatial SM partition: seq(d, p) <=> par(part(k), d, part(N-k), p)
//   - chunked prefill split/merge: prefill(req, 0, L) <=> seq(prefill(req, 0, L1), prefill(req, L1, L2))
//   - layer slice composition: layer_slice(0, hi, w) <=> layer_slice(mid, hi, layer_slice(0, mid, w))
//   - TP sharding: layer_block(w) <=> shard_allreduce(tp, shard("tp", tp, "none", w))
//   - TP fused multimem reduction (when AllowFusedReduce): shard_allreduce(tp, shard("tp", tp, "none", w)) <=> shard("tp", tp, "red.add", w)
//   - EP MoE sharding: moe_layer(w) <=> ep_combine(ep, shard("ep", ep, "none", ep_dispatch(ep, w)))
//   - PD disaggregation: place(src, 1,1,1, serve(req, P, P)) <=> seq(kvxfer(place(src, 1,1,1, prefill(req, 0, P)), src, dst, req, 0, P, bytes), place(dst, 1,1,1, decode_slot(req, P)))
//
// Schedule rewrites instantiate canonical test-scale ground pairs
// (decode:M=m:ctx=m with 1 <= m <= 2, prefill:req=2:start=0:len=L) over
// disjoint request slots (0..m-1 vs req=2); runtime bucket compilation for
// arbitrary (M, P, ctx) widths is performed directly by [LowerPlan] and
// [LowerStep] without equality saturation.
func Rules(opt RuleOptions) []*egraph.Rewrite {
	opt = opt.normalized()
	var rules []*egraph.Rewrite

	// 1. Mixed <-> sequential substeps, decode/prefill commutation over disjoint
	// decode (slots 0..M-1, M <= 2) and prefill (slot 2) operands, and temporal <->
	// spatial SM partition splits. Both the decode and prefill operands are
	// constrained so neither causal prefill chains nor same-slot decode/decode_slot
	// sequences can be commuted or parallelized.
	var prefLengths []int
	seenPref := make(map[int]bool)
	for _, pLen := range append([]int{1}, opt.ChunkLengths...) {
		if pLen <= 0 || seenPref[pLen] {
			continue
		}
		seenPref[pLen] = true
		prefLengths = append(prefLengths, pLen)
	}

	seenDec := make(map[int]bool)
	for _, m := range opt.DecodeLengths {
		if m <= 0 || m > 2 || seenDec[m] {
			continue
		}
		seenDec[m] = true
		decOp := fmt.Sprintf("decode:M=%d:ctx=%d", m, m)
		for _, pLen := range prefLengths {
			prefOp := fmt.Sprintf("prefill:req=2:start=0:len=%d", pLen)
			mixedPat := fmt.Sprintf("(mixed %s %s)", decOp, prefOp)
			seqDPPat := fmt.Sprintf("(seq %s %s)", decOp, prefOp)
			seqPDPat := fmt.Sprintf("(seq %s %s)", prefOp, decOp)
			rules = append(rules,
				egraph.MustRewrite(fmt.Sprintf("mixed-to-seq-dp-M%d-P%d", m, pLen), mixedPat, seqDPPat),
				egraph.MustRewrite(fmt.Sprintf("seq-dp-to-mixed-M%d-P%d", m, pLen), seqDPPat, mixedPat),
				egraph.MustRewrite(fmt.Sprintf("seq-dp-to-pd-M%d-P%d", m, pLen), seqDPPat, seqPDPat),
				egraph.MustRewrite(fmt.Sprintf("seq-pd-to-dp-M%d-P%d", m, pLen), seqPDPat, seqDPPat),
			)

			seenSplit := make(map[int]bool)
			for _, k := range opt.SMSplits {
				if k <= 0 || k >= opt.TotalSMs || seenSplit[k] {
					continue
				}
				seenSplit[k] = true
				rem := opt.TotalSMs - k
				partA := fmt.Sprintf("part:sms=%d", k)
				partB := fmt.Sprintf("part:sms=%d", rem)
				parPat := fmt.Sprintf("(par %s %s %s %s)", partA, decOp, partB, prefOp)
				rules = append(rules,
					egraph.MustRewrite(fmt.Sprintf("seq-to-par-M%d-P%d-%d-%d", m, pLen, k, rem), seqDPPat, parPat),
					egraph.MustRewrite(fmt.Sprintf("par-to-seq-M%d-P%d-%d-%d", m, pLen, k, rem), parPat, seqDPPat),
				)
			}
		}
	}

	// 3. Chunked prefill split and merge over contiguous positions on request slot 2.
	seenChunk := make(map[int]bool)
	for _, total := range opt.ChunkLengths {
		if total < 2 || seenChunk[total] {
			continue
		}
		seenChunk[total] = true
		l1 := total / 2
		l2 := total - l1
		whole := fmt.Sprintf("prefill:req=2:start=0:len=%d", total)
		split := fmt.Sprintf("(seq prefill:req=2:start=0:len=%d prefill:req=2:start=%d:len=%d)", l1, l1, l2)
		rules = append(rules,
			egraph.MustRewrite(fmt.Sprintf("prefill-split-0-%d", total), whole, split),
			egraph.MustRewrite(fmt.Sprintf("prefill-merge-0-%d", total), split, whole),
		)
	}

	// 4. Layer-slice composition across [0, mid) and [mid, hi).
	seenMid := make(map[int]bool)
	for _, mid := range opt.LayerSplitPoints {
		if mid <= 0 || mid >= opt.LayerCount || seenMid[mid] {
			continue
		}
		seenMid[mid] = true
		whole := fmt.Sprintf("(layer_slice:lo=0:hi=%d ?w)", opt.LayerCount)
		split := fmt.Sprintf("(layer_slice:lo=%d:hi=%d (layer_slice:lo=0:hi=%d ?w))", mid, opt.LayerCount, mid)
		rules = append(rules,
			egraph.MustRewrite(fmt.Sprintf("layer-slice-split-0-%d-%d", mid, opt.LayerCount), whole, split),
			egraph.MustRewrite(fmt.Sprintf("layer-slice-merge-0-%d-%d", mid, opt.LayerCount), split, whole),
		)
	}

	// 5. Tensor-parallel sharding and optional multimem red.add epilogue fusion.
	seenTP := make(map[int]bool)
	for _, tp := range opt.TPDegrees {
		if tp <= 1 || seenTP[tp] {
			continue
		}
		seenTP[tp] = true
		unsharded := "(layer_block ?w)"
		shardedUnfused := fmt.Sprintf("(shard_allreduce:ways=%d (shard:axis=tp:ways=%d:fusion=none ?w))", tp, tp)
		rules = append(rules,
			egraph.MustRewrite(fmt.Sprintf("tp-shard-%d", tp), unsharded, shardedUnfused),
			egraph.MustRewrite(fmt.Sprintf("tp-unshard-%d", tp), shardedUnfused, unsharded),
		)
		if opt.AllowFusedReduce {
			shardedFused := fmt.Sprintf("(shard:axis=tp:ways=%d:fusion=red.add ?w)", tp)
			rules = append(rules,
				egraph.MustRewrite(fmt.Sprintf("tp-fuse-reduce-%d", tp), shardedUnfused, shardedFused),
				egraph.MustRewrite(fmt.Sprintf("tp-unfuse-reduce-%d", tp), shardedFused, shardedUnfused),
			)
		}
	}

	// 6. Expert-parallel MoE dispatch + shard + combine.
	seenEP := make(map[int]bool)
	for _, ep := range opt.EPDegrees {
		if ep <= 1 || seenEP[ep] {
			continue
		}
		seenEP[ep] = true
		unsharded := "(moe_layer ?w)"
		sharded := fmt.Sprintf("(ep_combine:ways=%d (shard:axis=ep:ways=%d:fusion=none (ep_dispatch:ways=%d ?w)))", ep, ep, ep)
		rules = append(rules,
			egraph.MustRewrite(fmt.Sprintf("ep-shard-%d", ep), unsharded, sharded),
			egraph.MustRewrite(fmt.Sprintf("ep-unshard-%d", ep), sharded, unsharded),
		)
	}

	// 7. Disaggregated prefill -> kvxfer -> decode placement equivalence (request slot 3).
	src, dst := opt.PDGroups[0], opt.PDGroups[1]
	seenPD := make(map[int]bool)
	for _, pLen := range opt.PDLengths {
		if pLen <= 0 || seenPD[pLen] {
			continue
		}
		seenPD[pLen] = true
		bytes := pLen * opt.KVBytesPerPos
		colocated := fmt.Sprintf("(place:group=%s:tp=1:ep=1:dp=1 serve:req=3:P=%d:ctx=%d)", src, pLen, pLen)
		disagg := fmt.Sprintf(
			"(seq (kvxfer:src=%s:dst=%s:req=3:start=0:len=%d:bytes=%d (place:group=%s:tp=1:ep=1:dp=1 prefill:req=3:start=0:len=%d)) (place:group=%s:tp=1:ep=1:dp=1 decode_slot:req=3:ctx=%d))",
			src, dst, pLen, bytes, src, pLen, dst, pLen,
		)
		rules = append(rules,
			egraph.MustRewrite(fmt.Sprintf("pd-disagg-%d", pLen), colocated, disagg),
			egraph.MustRewrite(fmt.Sprintf("pd-colocate-%d", pLen), disagg, colocated),
		)
	}

	if opt.IncludeCollectives {
		rules = append(rules, CollectiveRules()...)
	}

	return rules
}

// CollectiveRules returns the distributed collective-compute algebraic rewrites
// from [nvl72.AlgebraicCollectiveRules].
func CollectiveRules() []*egraph.Rewrite {
	return nvl72.AlgebraicCollectiveRules()
}

// checkCollectiveSequence verifies that rewriting before into after preserves
// the rank's ordered collective call sequence via [egraph.CheckCollectiveRewrite].
func checkCollectiveSequence(before, after []egraph.CollectiveCall) error {
	return egraph.CheckCollectiveRewrite(before, after)
}

// CheckShardingRewrite validates that rw preserves step-plan sharding and
// collective invariants:
//   - every non-variable node in LHS and RHS parses cleanly;
//   - any unfused TP shard (axis="tp", ways>1, fusion="none") paired against an
//     unsharded layer_block or fused red.add shard is enclosed by a matching
//     shard_allreduce:ways=<tp>;
//   - any unfused EP shard (axis="ep", ways>1, fusion="none") paired against an
//     unsharded moe_layer is enclosed by ep_combine:ways=<ep> and wraps
//     ep_dispatch:ways=<ep>;
//   - any explicit collective:... intents on LHS and RHS preserve their
//     collective sequence contract under [egraph.CheckCollectiveRewrite].
func CheckShardingRewrite(rw *egraph.Rewrite) error {
	if rw == nil || rw.LHS == nil || rw.RHS == nil {
		return fmt.Errorf("stepplan: nil rewrite pattern: %w", ErrUnsupported)
	}
	if err := validatePatternOps(rw.LHS); err != nil {
		return fmt.Errorf("stepplan: rule %q lhs: %w", rw.Name, err)
	}
	if err := validatePatternOps(rw.RHS); err != nil {
		return fmt.Errorf("stepplan: rule %q rhs: %w", rw.Name, err)
	}
	if err := checkPatternShardingSide(rw.Name, rw.LHS, rw.RHS); err != nil {
		return err
	}
	if err := checkPatternShardingSide(rw.Name, rw.RHS, rw.LHS); err != nil {
		return err
	}
	lhsCalls, err := extractPatternCollectiveCalls(rw.LHS)
	if err != nil {
		return fmt.Errorf("stepplan: rule %q lhs collectives: %w", rw.Name, err)
	}
	rhsCalls, err := extractPatternCollectiveCalls(rw.RHS)
	if err != nil {
		return fmt.Errorf("stepplan: rule %q rhs collectives: %w", rw.Name, err)
	}
	if len(lhsCalls) > 0 || len(rhsCalls) > 0 {
		if err := checkCollectiveSequence(lhsCalls, rhsCalls); err != nil {
			return fmt.Errorf("stepplan: rule %q collective check: %w", rw.Name, err)
		}
	}
	return nil
}

func validatePatternOps(p *egraph.Pattern) error {
	if p == nil || p.IsVar {
		return nil
	}
	for _, c := range p.Children {
		if err := validatePatternOps(c); err != nil {
			return err
		}
	}
	if isNVL72DistOp(p.Op) {
		return nil
	}
	if _, err := parseNodeOp(p.Op); err != nil {
		return err
	}
	return nil
}

func isNVL72DistOp(op string) bool {
	switch op {
	case nvl72.DistGemm, nvl72.DistAllReduceSum, nvl72.DistReduceScatter,
		nvl72.DistAllGather, nvl72.DistAdd, nvl72.DistRMSNorm,
		nvl72.FusedTileFabricRedGemm, nvl72.FusedMultimemLdReduceRMSNorm,
		nvl72.PipelinedFabricGetGemm, nvl72.TiledMultimemScatterGemm:
		return true
	}
	return false
}

func checkPatternShardingSide(ruleName string, side, other *egraph.Pattern) error {
	var check func(p *egraph.Pattern, ancestors []parsedOp) error
	check = func(p *egraph.Pattern, ancestors []parsedOp) error {
		if p == nil || p.IsVar || isNVL72DistOp(p.Op) {
			return nil
		}
		po, err := parseNodeOp(p.Op)
		if err != nil {
			return err
		}
		if po.Kind == "shard" && po.Ways > 1 {
			switch po.Axis {
			case "tp":
				if po.Fusion == "none" && !hasMatchingUnfusedShard(other, "tp", po.Ways) {
					hasAR := false
					for _, anc := range ancestors {
						if anc.Kind == "shard_allreduce" && anc.Ways == po.Ways {
							hasAR = true
							break
						}
					}
					if !hasAR {
						return fmt.Errorf("stepplan: rule %q has unfused tp=%d shard without enclosing shard_allreduce: %w",
							ruleName, po.Ways, egraph.ErrCollectiveMismatch)
					}
				}
			case "ep":
				if po.Fusion == "none" && !hasMatchingUnfusedShard(other, "ep", po.Ways) {
					hasCombine := false
					for _, anc := range ancestors {
						if anc.Kind == "ep_combine" && anc.Ways == po.Ways {
							hasCombine = true
							break
						}
					}
					hasDispatch := len(p.Children) == 1 && !p.Children[0].IsVar
					if hasDispatch {
						childOp, err := parseNodeOp(p.Children[0].Op)
						hasDispatch = err == nil && childOp.Kind == "ep_dispatch" && childOp.Ways == po.Ways
					}
					if !hasCombine || !hasDispatch {
						return fmt.Errorf("stepplan: rule %q has unfused ep=%d shard without matching ep_dispatch/ep_combine: %w",
							ruleName, po.Ways, egraph.ErrCollectiveMismatch)
					}
				}
			}
		}
		nextAnc := append(ancestors, po)
		for _, c := range p.Children {
			if err := check(c, nextAnc); err != nil {
				return err
			}
		}
		return nil
	}
	return check(side, nil)
}

func hasMatchingUnfusedShard(p *egraph.Pattern, axis string, ways int) bool {
	if p == nil || p.IsVar || isNVL72DistOp(p.Op) {
		return false
	}
	if po, err := parseNodeOp(p.Op); err == nil {
		if po.Kind == "shard" && po.Axis == axis && po.Ways == ways && po.Fusion == "none" {
			return true
		}
	}
	for _, c := range p.Children {
		if hasMatchingUnfusedShard(c, axis, ways) {
			return true
		}
	}
	return false
}

func extractPatternCollectiveCalls(p *egraph.Pattern) ([]egraph.CollectiveCall, error) {
	var calls []egraph.CollectiveCall
	var walk func(n *egraph.Pattern) error
	walk = func(n *egraph.Pattern) error {
		if n == nil || n.IsVar {
			return nil
		}
		for _, c := range n.Children {
			if err := walk(c); err != nil {
				return err
			}
		}
		if strings.HasPrefix(n.Op, "collective:") {
			po, err := parseNodeOp(n.Op)
			if err != nil {
				return err
			}
			buf := egraph.CollectiveBuffer{
				Address: 0x1000,
				Bytes:   po.Collective.Count * 4,
			}
			recv := buf
			if !po.Collective.InPlace {
				recv.Address = 0x1000 + buf.Bytes + 0x1000
			}
			calls = append(calls, egraph.CollectiveCall{
				CollectiveIntent: po.Collective,
				Reduction:        "sum",
				Root:             0,
				Layout:           "contiguous",
				Partition:        1,
				Send:             buf,
				Recv:             recv,
				Predecessor:      po.Collective.EffectToken - 1,
				Completion:       po.Collective.EffectToken,
				StreamState:      egraph.CollectiveStreamOrdered,
			})
		}
		return nil
	}
	if err := walk(p); err != nil {
		return nil, err
	}
	return calls, nil
}
