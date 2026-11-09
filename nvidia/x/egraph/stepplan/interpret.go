package stepplan

import (
	"fmt"
	"math/rand"
	"slices"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/x/egraph"
)

// ToyModel is a small exact-integer multi-layer transformer + MoE model used by
// [Interpret] to verify rewrite soundness over token outputs, intermediate
// activations, and per-group slotted KV cache state.
//
// Soundness scope: ToyModel proves token and KV-cache state equality on small
// exact-integer instances only; it does not prove floating-point rounding, PTX
// memory ordering, or hardware timing.
type ToyModel struct {
	Layers        int
	Hidden        int
	Inter         int
	Heads         int
	KVHeads       int
	HeadDim       int
	Vocab         int
	MaxSeq        int
	Experts       int
	TopK          int
	KVBytesPerPos int

	WEmbed      [][]int64
	WQ          [][][]int64
	WK          [][][]int64
	WV          [][][]int64
	WO          [][][]int64
	WGate       [][][]int64
	WUp         [][][]int64
	WDown       [][][]int64
	WRouter     [][][]int64
	WExpertGate [][][]int64
	WExpertUp   [][][]int64
	WExpertDown [][][]int64
	WLMHead     [][]int64
}

// NewToyModel constructs a deterministic exact-integer [ToyModel] with L>=2
// layers, GQA (Heads=4, KVHeads=2), bilinear gated MLP (Inter=4), and routed
// MoE (Experts=4, TopK=2) from seed. All weights are non-zero small integers in
// [-3, 3] so every shard, expert, and KV position contributes to the output.
func NewToyModel(seed int64) *ToyModel {
	rng := rand.New(rand.NewSource(seed))
	nonZero := func() int64 {
		vals := [...]int64{-3, -2, -1, 1, 2, 3}
		return vals[rng.Intn(len(vals))]
	}
	vec := func(n int) []int64 {
		out := make([]int64, n)
		for i := range out {
			out[i] = nonZero()
		}
		return out
	}
	mat := func(r, c int) [][]int64 {
		out := make([][]int64, r)
		for i := range out {
			out[i] = vec(c)
		}
		return out
	}

	m := &ToyModel{
		Layers:        2,
		Hidden:        4,
		Inter:         4,
		Heads:         4,
		KVHeads:       2,
		HeadDim:       1,
		Vocab:         16,
		MaxSeq:        16,
		Experts:       4,
		TopK:          2,
		KVBytesPerPos: 64,
	}
	m.WEmbed = mat(m.Vocab, m.Hidden)
	m.WQ = make([][][]int64, m.Layers)
	m.WK = make([][][]int64, m.Layers)
	m.WV = make([][][]int64, m.Layers)
	m.WO = make([][][]int64, m.Layers)
	m.WGate = make([][][]int64, m.Layers)
	m.WUp = make([][][]int64, m.Layers)
	m.WDown = make([][][]int64, m.Layers)
	m.WRouter = make([][][]int64, m.Layers)
	m.WExpertGate = make([][][]int64, m.Layers)
	m.WExpertUp = make([][][]int64, m.Layers)
	m.WExpertDown = make([][][]int64, m.Layers)
	for l := 0; l < m.Layers; l++ {
		m.WQ[l] = mat(m.Heads, m.Hidden)
		m.WK[l] = mat(m.KVHeads, m.Hidden)
		m.WV[l] = mat(m.KVHeads, m.Hidden)
		m.WO[l] = mat(m.Heads, m.Hidden)
		m.WGate[l] = mat(m.Inter, m.Hidden)
		m.WUp[l] = mat(m.Inter, m.Hidden)
		m.WDown[l] = mat(m.Inter, m.Hidden)
		m.WRouter[l] = mat(m.Experts, m.Hidden)
		m.WExpertGate[l] = mat(m.Experts, m.Hidden)
		m.WExpertUp[l] = mat(m.Experts, m.Hidden)
		m.WExpertDown[l] = mat(m.Experts, m.Hidden)
	}
	m.WLMHead = mat(m.Vocab, m.Hidden)
	return m
}

// KVPos holds the exact-integer key and value vectors for one sequence position
// at one layer.
type KVPos struct {
	Populated bool
	K         []int64
	V         []int64
}

// LayerKV holds the KV cache positions [0..MaxSeq) for one request slot at one
// transformer layer.
type LayerKV struct {
	Positions []KVPos
}

// ToyState holds the initial request tokens, context lengths, input activations,
// and per-group slotted KV cache before executing a step-plan expression.
type ToyState struct {
	DefaultGroup string
	DecodeSlots  []int
	PromptSlots  []int
	ServeSlot    int
	Tokens       map[int][]int64
	DecodeCtx    map[int]int
	InputHidden  []int64
	GroupKV      map[string]map[int][]LayerKV
	SliceHidden  map[string]map[int]map[int]map[int][]int64
	SliceTouch   map[string]map[int]map[int]int
}

// NewToyState creates a deterministic [ToyState] from seed for m.
func NewToyState(seed int64, m *ToyModel) *ToyState {
	if m == nil {
		m = NewToyModel(seed)
	}
	rng := rand.New(rand.NewSource(seed ^ 0x5a5a5a5a))
	st := &ToyState{
		DefaultGroup: "prefill0",
		DecodeSlots:  []int{0, 1},
		PromptSlots:  []int{2},
		ServeSlot:    3,
		Tokens:       make(map[int][]int64),
		DecodeCtx:    map[int]int{0: 2, 1: 3, 2: 0, 3: 2},
		InputHidden:  make([]int64, m.Hidden),
		GroupKV:      make(map[string]map[int][]LayerKV),
	}
	for d := 0; d < m.Hidden; d++ {
		st.InputHidden[d] = int64(rng.Intn(5) + 1)
	}
	for slot := 0; slot <= 3; slot++ {
		toks := make([]int64, m.MaxSeq)
		for pos := range toks {
			toks[pos] = int64(rng.Intn(m.Vocab))
		}
		st.Tokens[slot] = toks
	}
	for _, grp := range []string{"gpu0", "prefill0"} {
		for _, slot := range st.DecodeSlots {
			ctx := st.DecodeCtx[slot]
			for pos := 0; pos < ctx; pos++ {
				x := slices.Clone(m.WEmbed[st.Tokens[slot][pos]])
				for l := 0; l < m.Layers; l++ {
					kVec, vVec := m.projectKV(l, x)
					st.setKV(grp, slot, l, pos, kVec, vVec, m.Layers, m.MaxSeq)
					x = m.runLayerFull(l, x, st.GroupKV[grp][slot][l], pos)
				}
			}
		}
	}
	return st
}

func (st *ToyState) ensureSlotKV(group string, slot, layers, maxSeq int) []LayerKV {
	if st.GroupKV == nil {
		st.GroupKV = make(map[string]map[int][]LayerKV)
	}
	gm, ok := st.GroupKV[group]
	if !ok {
		gm = make(map[int][]LayerKV)
		st.GroupKV[group] = gm
	}
	lkv, ok := gm[slot]
	if !ok {
		lkv = make([]LayerKV, layers)
		for l := range lkv {
			lkv[l] = LayerKV{Positions: make([]KVPos, maxSeq)}
		}
		gm[slot] = lkv
	}
	return lkv
}

func (st *ToyState) setKV(group string, slot, layer, pos int, kVec, vVec []int64, layers, maxSeq int) {
	lkv := st.ensureSlotKV(group, slot, layers, maxSeq)
	lkv[layer].Positions[pos] = KVPos{
		Populated: true,
		K:         slices.Clone(kVec),
		V:         slices.Clone(vVec),
	}
}

func (st *ToyState) incSliceTouch(group string, slot, pos int) int {
	if st.SliceTouch == nil {
		st.SliceTouch = make(map[string]map[int]map[int]int)
	}
	gm, ok := st.SliceTouch[group]
	if !ok {
		gm = make(map[int]map[int]int)
		st.SliceTouch[group] = gm
	}
	sm, ok := gm[slot]
	if !ok {
		sm = make(map[int]int)
		gm[slot] = sm
	}
	occ := sm[pos]
	sm[pos] = occ + 1
	return occ
}

func (st *ToyState) setSliceHidden(group string, slot, pos, occ int, x []int64) {
	if st.SliceHidden == nil {
		st.SliceHidden = make(map[string]map[int]map[int]map[int][]int64)
	}
	gm, ok := st.SliceHidden[group]
	if !ok {
		gm = make(map[int]map[int]map[int][]int64)
		st.SliceHidden[group] = gm
	}
	sm, ok := gm[slot]
	if !ok {
		sm = make(map[int]map[int][]int64)
		gm[slot] = sm
	}
	pm, ok := sm[pos]
	if !ok {
		pm = make(map[int][]int64)
		sm[pos] = pm
	}
	pm[occ] = slices.Clone(x)
}

func (st *ToyState) getSliceHidden(group string, slot, pos, occ int) []int64 {
	if st.SliceHidden == nil {
		return nil
	}
	if gm, ok := st.SliceHidden[group]; ok {
		if sm, ok := gm[slot]; ok {
			if pm, ok := sm[pos]; ok {
				if x, ok := pm[occ]; ok {
					return slices.Clone(x)
				}
			}
		}
	}
	return nil
}

func (st *ToyState) clone() *ToyState {
	out := &ToyState{
		DefaultGroup: st.DefaultGroup,
		DecodeSlots:  slices.Clone(st.DecodeSlots),
		PromptSlots:  slices.Clone(st.PromptSlots),
		ServeSlot:    st.ServeSlot,
		Tokens:       make(map[int][]int64, len(st.Tokens)),
		DecodeCtx:    make(map[int]int, len(st.DecodeCtx)),
		InputHidden:  slices.Clone(st.InputHidden),
		GroupKV:      make(map[string]map[int][]LayerKV, len(st.GroupKV)),
		SliceHidden:  make(map[string]map[int]map[int]map[int][]int64, len(st.SliceHidden)),
		SliceTouch:   make(map[string]map[int]map[int]int, len(st.SliceTouch)),
	}
	for k, v := range st.Tokens {
		out.Tokens[k] = slices.Clone(v)
	}
	for k, v := range st.DecodeCtx {
		out.DecodeCtx[k] = v
	}
	for grp, gm := range st.GroupKV {
		cgm := make(map[int][]LayerKV, len(gm))
		for slot, layers := range gm {
			cl := make([]LayerKV, len(layers))
			for l, lkv := range layers {
				cp := make([]KVPos, len(lkv.Positions))
				for p, kp := range lkv.Positions {
					cp[p] = KVPos{
						Populated: kp.Populated,
						K:         slices.Clone(kp.K),
						V:         slices.Clone(kp.V),
					}
				}
				cl[l] = LayerKV{Positions: cp}
			}
			cgm[slot] = cl
		}
		out.GroupKV[grp] = cgm
	}
	for grp, gm := range st.SliceHidden {
		cgm := make(map[int]map[int]map[int][]int64, len(gm))
		for slot, sm := range gm {
			csm := make(map[int]map[int][]int64, len(sm))
			for pos, pm := range sm {
				cpm := make(map[int][]int64, len(pm))
				for occ, x := range pm {
					cpm[occ] = slices.Clone(x)
				}
				csm[pos] = cpm
			}
			cgm[slot] = csm
		}
		out.SliceHidden[grp] = cgm
	}
	for grp, gm := range st.SliceTouch {
		cgm := make(map[int]map[int]int, len(gm))
		for slot, sm := range gm {
			csm := make(map[int]int, len(sm))
			for pos, occ := range sm {
				csm[pos] = occ
			}
			cgm[slot] = csm
		}
		out.SliceTouch[grp] = cgm
	}
	return out
}

// ExecResult captures the observable post-step state produced by [Interpret]:
// emitted next-token IDs per slot, final hidden activations per slot, and final
// per-slot KV cache entries across all layers.
type ExecResult struct {
	NextTokens  map[int]int64
	Activations map[int][]int64
	SlotGroup   map[int]string
	FinalKV     map[int][]LayerKV
	GroupKV     map[string]map[int][]LayerKV
}

// EquivalentExec checks whether two [ExecResult] values are observationally
// identical across all emitted tokens, final per-slot activations, and
// populated KV cache entries on each slot's final placement group.
func EquivalentExec(a, b ExecResult) error {
	if len(a.NextTokens) != len(b.NextTokens) {
		return fmt.Errorf("stepplan: token slot count mismatch: have %d, want %d", len(a.NextTokens), len(b.NextTokens))
	}
	for slot, tokA := range a.NextTokens {
		tokB, ok := b.NextTokens[slot]
		if !ok {
			return fmt.Errorf("stepplan: missing token output for slot %d", slot)
		}
		if tokA != tokB {
			return fmt.Errorf("stepplan: token mismatch on slot %d: have %d, want %d", slot, tokA, tokB)
		}
	}
	if len(a.Activations) != len(b.Activations) {
		return fmt.Errorf("stepplan: activation slot count mismatch: have %d, want %d", len(a.Activations), len(b.Activations))
	}
	for slot, actA := range a.Activations {
		actB, ok := b.Activations[slot]
		if !ok {
			return fmt.Errorf("stepplan: missing activation for slot %d", slot)
		}
		if !slices.Equal(actA, actB) {
			return fmt.Errorf("stepplan: activation vector mismatch on slot %d: have %v, want %v", slot, actA, actB)
		}
	}
	if len(a.FinalKV) != len(b.FinalKV) {
		return fmt.Errorf("stepplan: final KV slot count mismatch: have %d, want %d", len(a.FinalKV), len(b.FinalKV))
	}
	for slot, kvA := range a.FinalKV {
		kvB, ok := b.FinalKV[slot]
		if !ok {
			return fmt.Errorf("stepplan: missing final KV for slot %d", slot)
		}
		if len(kvA) != len(kvB) {
			return fmt.Errorf("stepplan: slot %d layer KV count mismatch: %d vs %d", slot, len(kvA), len(kvB))
		}
		for l := range kvA {
			posA := kvA[l].Positions
			posB := kvB[l].Positions
			if len(posA) != len(posB) {
				return fmt.Errorf("stepplan: slot %d layer %d KV length mismatch: %d vs %d", slot, l, len(posA), len(posB))
			}
			for p := range posA {
				if posA[p].Populated != posB[p].Populated {
					return fmt.Errorf("stepplan: slot %d layer %d pos %d populated mismatch: %t vs %t",
						slot, l, p, posA[p].Populated, posB[p].Populated)
				}
				if !slices.Equal(posA[p].K, posB[p].K) || !slices.Equal(posA[p].V, posB[p].V) {
					return fmt.Errorf("stepplan: slot %d layer %d pos %d KV value mismatch: (%v,%v) vs (%v,%v)",
						slot, l, p, posA[p].K, posA[p].V, posB[p].K, posB[p].V)
				}
			}
		}
	}
	return nil
}

type evalValue struct {
	slot       int
	hidden     []int64
	tpPartials [][]int64
	epPartials [][]int64
	epWays     int
	nextLayer  int
}

// Interpret executes expr on a clone of init using exact integer arithmetic on
// model and returns the resulting [ExecResult].
func Interpret(expr *egraph.Expr, model *ToyModel, init *ToyState) (ExecResult, error) {
	if expr == nil {
		return ExecResult{}, fmt.Errorf("stepplan: interpret nil expr: %w", ErrUnsupported)
	}
	if model == nil {
		model = NewToyModel(1)
	}
	if init == nil {
		init = NewToyState(1, model)
	}
	st := init.clone()
	res, err := interpretInPlace(expr, model, st, 0, model.Layers, false)
	if err != nil {
		return ExecResult{}, err
	}
	return res, nil
}

func interpretInPlace(expr *egraph.Expr, model *ToyModel, st *ToyState, rootLayerLo, rootLayerHi int, inLayerSlice bool) (ExecResult, error) {
	res := ExecResult{
		NextTokens:  make(map[int]int64),
		Activations: make(map[int][]int64),
		SlotGroup:   make(map[int]string),
		FinalKV:     make(map[int][]LayerKV),
	}

	var eval func(e *egraph.Expr, group string, layerLo, layerHi int, inLayerSlice bool) (evalValue, error)
	eval = func(e *egraph.Expr, group string, layerLo, layerHi int, inLayerSlice bool) (evalValue, error) {
		if e == nil {
			return evalValue{}, fmt.Errorf("stepplan: nil subexpression: %w", ErrUnsupported)
		}
		if isSymbolicLeaf(e.Op) && len(e.Children) == 0 {
			return evalSymbolicLeaf(e.Op, group, layerLo, layerHi, model, st, &res)
		}

		po, err := parseNodeOp(e.Op)
		if err != nil {
			return evalValue{}, err
		}

		switch po.Kind {
		case "step":
			if len(e.Children) == 1 {
				return eval(e.Children[0], group, layerLo, layerHi, inLayerSlice)
			}
			return evalValue{
				slot:   st.ServeSlot,
				hidden: slices.Clone(st.InputHidden),
			}, nil

		case "part":
			return evalValue{
				slot:   st.ServeSlot,
				hidden: slices.Clone(st.InputHidden),
			}, nil

		case "place":
			if len(e.Children) != 1 {
				return evalValue{}, fmt.Errorf("stepplan: place expects 1 child, got %d: %w", len(e.Children), ErrUnsupported)
			}
			return eval(e.Children[0], po.Group, layerLo, layerHi, inLayerSlice)

		case "mixed", "seq":
			if len(e.Children) != 2 {
				return evalValue{}, fmt.Errorf("stepplan: %s expects 2 children, got %d: %w", po.Kind, len(e.Children), ErrUnsupported)
			}
			v0, err := eval(e.Children[0], group, layerLo, layerHi, inLayerSlice)
			if err != nil {
				return evalValue{}, err
			}
			v1, err := eval(e.Children[1], group, layerLo, layerHi, inLayerSlice)
			if err != nil {
				return evalValue{}, err
			}
			out := v1
			if len(out.hidden) == 0 {
				out.hidden = v0.hidden
			}
			return out, nil

		case "par":
			if len(e.Children) != 4 {
				return evalValue{}, fmt.Errorf("stepplan: par expects 4 children, got %d: %w", len(e.Children), ErrUnsupported)
			}
			p0, err := parseNodeOp(e.Children[0].Op)
			if err != nil || p0.Kind != "part" || p0.SMs <= 0 {
				return evalValue{}, fmt.Errorf("stepplan: par child 0 must be valid part: %w", ErrUnsupported)
			}
			p1, err := parseNodeOp(e.Children[2].Op)
			if err != nil || p1.Kind != "part" || p1.SMs <= 0 {
				return evalValue{}, fmt.Errorf("stepplan: par child 2 must be valid part: %w", ErrUnsupported)
			}
			// Concurrent branches execute against independent snapshots of the pre-par
			// state and must touch disjoint request slots.
			st0 := st.clone()
			st0.DefaultGroup = group
			res0, err := interpretInPlace(e.Children[1], model, st0, layerLo, layerHi, inLayerSlice)
			if err != nil {
				return evalValue{}, err
			}
			st1 := st.clone()
			st1.DefaultGroup = group
			res1, err := interpretInPlace(e.Children[3], model, st1, layerLo, layerHi, inLayerSlice)
			if err != nil {
				return evalValue{}, err
			}
			for slot := range res0.NextTokens {
				if _, dup := res1.NextTokens[slot]; dup {
					return evalValue{}, fmt.Errorf("stepplan: par branches concurrently modify slot %d: %w", slot, ErrUnsupported)
				}
			}
			type branchPair struct {
				res ExecResult
				st  *ToyState
			}
			var out evalValue
			for _, bp := range []branchPair{{res0, st0}, {res1, st1}} {
				var slots []int
				for slot := range bp.res.NextTokens {
					slots = append(slots, slot)
				}
				slices.Sort(slots)
				for _, slot := range slots {
					tok := bp.res.NextTokens[slot]
					res.NextTokens[slot] = tok
					res.Activations[slot] = slices.Clone(bp.res.Activations[slot])
					grp := bp.res.SlotGroup[slot]
					res.SlotGroup[slot] = grp
					if lkv, ok := bp.res.FinalKV[slot]; ok {
						dstLKV := st.ensureSlotKV(grp, slot, model.Layers, model.MaxSeq)
						for l := range lkv {
							for p, kp := range lkv[l].Positions {
								if kp.Populated {
									dstLKV[l].Positions[p] = KVPos{
										Populated: true,
										K:         slices.Clone(kp.K),
										V:         slices.Clone(kp.V),
									}
								}
							}
						}
					}
					if gm, ok := bp.st.SliceHidden[grp]; ok {
						if sm, ok := gm[slot]; ok {
							for pos, pm := range sm {
								for occ, x := range pm {
									st.setSliceHidden(grp, slot, pos, occ, x)
								}
							}
						}
					}
					if gm, ok := bp.st.SliceTouch[grp]; ok {
						if sm, ok := gm[slot]; ok {
							if st.SliceTouch == nil {
								st.SliceTouch = make(map[string]map[int]map[int]int)
							}
							if st.SliceTouch[grp] == nil {
								st.SliceTouch[grp] = make(map[int]map[int]int)
							}
							if st.SliceTouch[grp][slot] == nil {
								st.SliceTouch[grp][slot] = make(map[int]int)
							}
							for pos, occ := range sm {
								st.SliceTouch[grp][slot][pos] = occ
							}
						}
					}
					out = evalValue{
						slot:   slot,
						hidden: slices.Clone(bp.res.Activations[slot]),
					}
				}
			}
			return out, nil

		case "decode":
			rows := po.M
			var last evalValue
			for i := 0; i < rows; i++ {
				slot := i
				if i < len(st.DecodeSlots) {
					slot = st.DecodeSlots[i]
				}
				ctx := st.DecodeCtx[slot]
				if ctx <= 0 {
					ctx = po.Ctx
				}
				v, err := runDecodeSlot(slot, ctx, group, layerLo, layerHi, model, st, &res)
				if err != nil {
					return evalValue{}, err
				}
				last = v
			}
			return last, nil

		case "decode_slot":
			return runDecodeSlot(po.Req, po.Ctx, group, layerLo, layerHi, model, st, &res)

		case "prefill":
			return runPrefillRange(po.Req, po.Start, po.Len, group, layerLo, layerHi, model, st, &res)

		case "serve":
			if _, err := runPrefillRange(po.Req, 0, po.P, group, layerLo, layerHi, model, st, &res); err != nil {
				return evalValue{}, err
			}
			return runDecodeSlot(po.Req, po.Ctx, group, layerLo, layerHi, model, st, &res)

		case "kvxfer":
			if len(e.Children) != 1 {
				return evalValue{}, fmt.Errorf("stepplan: kvxfer requires 1 producer child, got %d: %w", len(e.Children), ErrUnsupported)
			}
			v, err := eval(e.Children[0], po.SrcGroup, layerLo, layerHi, inLayerSlice)
			if err != nil {
				return evalValue{}, err
			}
			slot := po.Req
			bytesPerPos := model.KVBytesPerPos
			if bytesPerPos <= 0 {
				bytesPerPos = 64
			}
			effectivePos := po.Len
			if maxByBytes := po.Bytes / bytesPerPos; maxByBytes < effectivePos {
				effectivePos = maxByBytes
			}
			srcKV := st.ensureSlotKV(po.SrcGroup, slot, model.Layers, model.MaxSeq)
			dstKV := st.ensureSlotKV(po.DstGroup, slot, model.Layers, model.MaxSeq)
			for l := 0; l < model.Layers; l++ {
				for p := po.Start; p < po.Start+effectivePos && p < model.MaxSeq; p++ {
					if !srcKV[l].Positions[p].Populated {
						return evalValue{}, fmt.Errorf("stepplan: kvxfer from %q to %q slot %d layer %d pos %d not populated on source",
							po.SrcGroup, po.DstGroup, slot, l, p)
					}
					dstKV[l].Positions[p] = KVPos{
						Populated: true,
						K:         slices.Clone(srcKV[l].Positions[p].K),
						V:         slices.Clone(srcKV[l].Positions[p].V),
					}
				}
			}
			res.SlotGroup[slot] = po.DstGroup
			return v, nil

		case "layer_slice":
			if inLayerSlice {
				return evalValue{}, fmt.Errorf("stepplan: nested layer_slice inside sliced body: %w", ErrUnsupported)
			}
			var sliceOps []parsedOp
			cur := e
			for cur != nil {
				cpo, err := parseNodeOp(cur.Op)
				if err != nil || cpo.Kind != "layer_slice" {
					break
				}
				if len(cur.Children) != 1 {
					return evalValue{}, fmt.Errorf("stepplan: layer_slice expects 1 child: %w", ErrUnsupported)
				}
				sliceOps = append(sliceOps, cpo)
				cur = cur.Children[0]
			}
			slices.Reverse(sliceOps)
			expectedLo := 0
			for _, s := range sliceOps {
				if s.Lo != expectedLo {
					return evalValue{}, fmt.Errorf("stepplan: layer_slice out of order: expected layer %d, got [%d,%d)",
						expectedLo, s.Lo, s.Hi)
				}
				if s.Hi > model.Layers {
					return evalValue{}, fmt.Errorf("stepplan: layer_slice hi=%d exceeds model layers=%d: %w",
						s.Hi, model.Layers, ErrUnsupported)
				}
				expectedLo = s.Hi
			}
			if isLayerSliceServeLeaf(cur) {
				v, err := eval(cur, group, 0, model.Layers, true)
				if err != nil {
					return evalValue{}, err
				}
				x := slices.Clone(v.hidden)
				if len(x) == 0 {
					x = slices.Clone(st.InputHidden)
				}
				slot := v.slot
				lkv := st.ensureSlotKV(group, slot, model.Layers, model.MaxSeq)
				pos := 0
				for _, s := range sliceOps {
					for l := s.Lo; l < s.Hi; l++ {
						kVec, vVec := model.projectKV(l, x)
						st.setKV(group, slot, l, pos, kVec, vVec, model.Layers, model.MaxSeq)
						x = model.runLayerFull(l, x, lkv[l], pos)
					}
					v.hidden = x
					v.nextLayer = s.Hi
				}
				res.Activations[slot] = slices.Clone(x)
				res.SlotGroup[slot] = group
				res.NextTokens[slot] = model.argmax(x)
				return v, nil
			}
			var lastVal evalValue
			for _, s := range sliceOps {
				st.SliceTouch = nil
				v, err := eval(cur, group, s.Lo, s.Hi, true)
				if err != nil {
					return evalValue{}, err
				}
				v.nextLayer = s.Hi
				lastVal = v
			}
			return lastVal, nil

		case "layer_block":
			if len(e.Children) != 1 {
				return evalValue{}, fmt.Errorf("stepplan: layer_block expects 1 child: %w", ErrUnsupported)
			}
			v, err := eval(e.Children[0], group, layerLo, layerHi, inLayerSlice)
			if err != nil {
				return evalValue{}, err
			}
			x := slices.Clone(v.hidden)
			if len(x) == 0 {
				x = slices.Clone(st.InputHidden)
			}
			slot := v.slot
			lkv := st.ensureSlotKV(group, slot, model.Layers, model.MaxSeq)
			for l := 0; l < model.Layers; l++ {
				kVec, vVec := model.projectKV(l, x)
				st.setKV(group, slot, l, 0, kVec, vVec, model.Layers, model.MaxSeq)
				x = model.runDenseBlock(l, x, lkv[l], 0)
			}
			v.hidden = x
			v.tpPartials = nil
			res.Activations[slot] = slices.Clone(x)
			res.SlotGroup[slot] = group
			res.NextTokens[slot] = model.argmax(x)
			return v, nil

		case "moe_layer":
			if len(e.Children) != 1 {
				return evalValue{}, fmt.Errorf("stepplan: moe_layer expects 1 child: %w", ErrUnsupported)
			}
			v, err := eval(e.Children[0], group, layerLo, layerHi, inLayerSlice)
			if err != nil {
				return evalValue{}, err
			}
			x := slices.Clone(v.hidden)
			if len(x) == 0 {
				x = slices.Clone(st.InputHidden)
			}
			slot := v.slot
			for l := 0; l < model.Layers; l++ {
				x = model.runMoEFull(l, x)
			}
			v.hidden = x
			v.epPartials = nil
			res.Activations[slot] = slices.Clone(x)
			res.SlotGroup[slot] = group
			res.NextTokens[slot] = model.argmax(x)
			return v, nil

		case "ep_dispatch":
			if len(e.Children) != 1 {
				return evalValue{}, fmt.Errorf("stepplan: ep_dispatch expects 1 child: %w", ErrUnsupported)
			}
			v, err := eval(e.Children[0], group, layerLo, layerHi, inLayerSlice)
			if err != nil {
				return evalValue{}, err
			}
			v.epWays = po.Ways
			return v, nil

		case "ep_combine":
			if len(e.Children) != 1 {
				return evalValue{}, fmt.Errorf("stepplan: ep_combine expects 1 child: %w", ErrUnsupported)
			}
			v, err := eval(e.Children[0], group, layerLo, layerHi, inLayerSlice)
			if err != nil {
				return evalValue{}, err
			}
			if len(v.epPartials) != po.Ways {
				return evalValue{}, fmt.Errorf("stepplan: ep_combine ways=%d without matching ep_dispatch/shard (got %d partials): %w",
					po.Ways, len(v.epPartials), egraph.ErrCollectiveMismatch)
			}
			combined := make([]int64, model.Hidden)
			for r := 0; r < po.Ways; r++ {
				for d := 0; d < model.Hidden; d++ {
					combined[d] += v.epPartials[r][d]
				}
			}
			v.hidden = combined
			v.epPartials = nil
			v.epWays = 0
			res.Activations[v.slot] = slices.Clone(combined)
			res.NextTokens[v.slot] = model.argmax(combined)
			return v, nil

		case "shard":
			if len(e.Children) != 1 {
				return evalValue{}, fmt.Errorf("stepplan: shard expects 1 child: %w", ErrUnsupported)
			}
			v, err := eval(e.Children[0], group, layerLo, layerHi, inLayerSlice)
			if err != nil {
				return evalValue{}, err
			}
			x := slices.Clone(v.hidden)
			if len(x) == 0 {
				x = slices.Clone(st.InputHidden)
			}
			slot := v.slot
			switch po.Axis {
			case "tp":
				if model.Heads%po.Ways != 0 || model.KVHeads%po.Ways != 0 || model.Inter%po.Ways != 0 {
					return evalValue{}, fmt.Errorf("stepplan: tp=%d does not divide model dimensions: %w", po.Ways, ErrUnsupported)
				}
				lkv := st.ensureSlotKV(group, slot, model.Layers, model.MaxSeq)
				if po.Fusion == "red.add" {
					cur := slices.Clone(x)
					for l := 0; l < model.Layers; l++ {
						kVec, vVec := model.projectKV(l, cur)
						st.setKV(group, slot, l, 0, kVec, vVec, model.Layers, model.MaxSeq)
						partials := model.runDenseBlockTPPartials(l, cur, lkv[l], 0, po.Ways)
						next := slices.Clone(cur)
						for r := 0; r < po.Ways; r++ {
							for d := 0; d < model.Hidden; d++ {
								next[d] += partials[r][d]
							}
						}
						cur = next
					}
					v.hidden = cur
					v.tpPartials = nil
					res.Activations[slot] = slices.Clone(cur)
					res.SlotGroup[slot] = group
					res.NextTokens[slot] = model.argmax(cur)
					return v, nil
				}
				partials := make([][]int64, po.Ways)
				cur := slices.Clone(x)
				for l := 0; l < model.Layers; l++ {
					kVec, vVec := model.projectKV(l, cur)
					st.setKV(group, slot, l, 0, kVec, vVec, model.Layers, model.MaxSeq)
					layerParts := model.runDenseBlockTPPartials(l, cur, lkv[l], 0, po.Ways)
					if l < model.Layers-1 {
						next := slices.Clone(cur)
						for r := 0; r < po.Ways; r++ {
							for d := 0; d < model.Hidden; d++ {
								next[d] += layerParts[r][d]
							}
						}
						cur = next
					} else {
						for r := 0; r < po.Ways; r++ {
							partials[r] = make([]int64, model.Hidden)
							for d := 0; d < model.Hidden; d++ {
								partials[r][d] = layerParts[r][d]
							}
							if r == 0 {
								for d := 0; d < model.Hidden; d++ {
									partials[r][d] += cur[d]
								}
							}
						}
					}
				}
				v.hidden = slices.Clone(partials[0])
				v.tpPartials = partials
				res.Activations[slot] = slices.Clone(v.hidden)
				res.SlotGroup[slot] = group
				res.NextTokens[slot] = model.argmax(v.hidden)
				return v, nil

			case "ep":
				if v.epWays != po.Ways && po.Ways > 1 {
					return evalValue{}, fmt.Errorf("stepplan: ep shard ways=%d requires matching ep_dispatch: %w",
						po.Ways, egraph.ErrCollectiveMismatch)
				}
				cur := slices.Clone(x)
				var lastPartials [][]int64
				for l := 0; l < model.Layers; l++ {
					parts := model.runMoEEPPartials(l, cur, po.Ways)
					if l < model.Layers-1 {
						next := make([]int64, model.Hidden)
						for r := 0; r < po.Ways; r++ {
							for d := 0; d < model.Hidden; d++ {
								next[d] += parts[r][d]
							}
						}
						cur = next
					} else {
						lastPartials = parts
					}
				}
				v.hidden = slices.Clone(lastPartials[0])
				v.epPartials = lastPartials
				res.Activations[slot] = slices.Clone(v.hidden)
				res.SlotGroup[slot] = group
				res.NextTokens[slot] = model.argmax(v.hidden)
				return v, nil
			default:
				return evalValue{}, fmt.Errorf("stepplan: unknown shard axis %q: %w", po.Axis, ErrUnsupported)
			}

		case "shard_allreduce":
			if len(e.Children) != 1 {
				return evalValue{}, fmt.Errorf("stepplan: shard_allreduce expects 1 child: %w", ErrUnsupported)
			}
			v, err := eval(e.Children[0], group, layerLo, layerHi, inLayerSlice)
			if err != nil {
				return evalValue{}, err
			}
			if len(v.tpPartials) != po.Ways {
				return evalValue{}, fmt.Errorf("stepplan: shard_allreduce ways=%d got %d partials: %w",
					po.Ways, len(v.tpPartials), egraph.ErrCollectiveMismatch)
			}
			reduced := make([]int64, model.Hidden)
			for r := 0; r < po.Ways; r++ {
				for d := 0; d < model.Hidden; d++ {
					reduced[d] += v.tpPartials[r][d]
				}
			}
			v.hidden = reduced
			v.tpPartials = nil
			res.Activations[v.slot] = slices.Clone(reduced)
			res.NextTokens[v.slot] = model.argmax(reduced)
			return v, nil

		case "collective":
			if len(e.Children) != 1 {
				return evalValue{}, fmt.Errorf("stepplan: collective expects 1 child: %w", ErrUnsupported)
			}
			return eval(e.Children[0], group, layerLo, layerHi, inLayerSlice)

		default:
			return evalValue{}, fmt.Errorf("stepplan: unsupported op %q in interpreter: %w", po.Kind, ErrUnsupported)
		}
	}

	if _, err := eval(expr, st.DefaultGroup, rootLayerLo, rootLayerHi, inLayerSlice); err != nil {
		return ExecResult{}, err
	}

	for slot, grp := range res.SlotGroup {
		if gm, ok := st.GroupKV[grp]; ok {
			if lkv, ok := gm[slot]; ok {
				cloned := make([]LayerKV, len(lkv))
				for l := range lkv {
					cp := make([]KVPos, len(lkv[l].Positions))
					for p, kp := range lkv[l].Positions {
						cp[p] = KVPos{
							Populated: kp.Populated,
							K:         slices.Clone(kp.K),
							V:         slices.Clone(kp.V),
						}
					}
					cloned[l] = LayerKV{Positions: cp}
				}
				res.FinalKV[slot] = cloned
			}
		}
	}
	res.GroupKV = st.GroupKV
	return res, nil
}

func isLayerSliceServeLeaf(e *egraph.Expr) bool {
	if e == nil || len(e.Children) > 0 {
		return false
	}
	if isSymbolicLeaf(e.Op) {
		switch strings.TrimPrefix(e.Op, "?") {
		case "d", "a", "p", "b":
			return false
		default:
			return true
		}
	}
	po, err := parseNodeOp(e.Op)
	return err == nil && po.Kind == "step"
}

func isSymbolicLeaf(op string) bool {
	if strings.HasPrefix(op, "?") {
		return true
	}
	switch op {
	case "w", "req", "r", "d", "p", "a", "b":
		return true
	}
	return false
}

func evalSymbolicLeaf(op, group string, layerLo, layerHi int, model *ToyModel, st *ToyState, res *ExecResult) (evalValue, error) {
	name := strings.TrimPrefix(op, "?")
	switch name {
	case "d", "a":
		slot := st.DecodeSlots[0]
		return runDecodeSlot(slot, st.DecodeCtx[slot], group, layerLo, layerHi, model, st, res)
	case "p", "b":
		slot := st.PromptSlots[0]
		return runPrefillRange(slot, 0, 2, group, layerLo, layerHi, model, st, res)
	default:
		return evalValue{
			slot:   st.ServeSlot,
			hidden: slices.Clone(st.InputHidden),
		}, nil
	}
}

func runPrefillRange(slot, start, length int, group string, layerLo, layerHi int, model *ToyModel, st *ToyState, res *ExecResult) (evalValue, error) {
	if start < 0 || length <= 0 || start+length > model.MaxSeq {
		return evalValue{}, fmt.Errorf("stepplan: invalid prefill range [%d, %d) for maxSeq=%d: %w",
			start, start+length, model.MaxSeq, ErrUnsupported)
	}
	lkv := st.ensureSlotKV(group, slot, model.Layers, model.MaxSeq)
	toks := st.Tokens[slot]
	if len(toks) == 0 {
		toks = st.Tokens[0]
	}
	var lastHidden []int64
	for pos := start; pos < start+length; pos++ {
		occ := st.incSliceTouch(group, slot, pos)
		var x []int64
		if layerLo == 0 {
			x = slices.Clone(model.WEmbed[toks[pos]])
		} else {
			x = st.getSliceHidden(group, slot, pos, occ)
			if len(x) == 0 {
				return evalValue{}, fmt.Errorf("stepplan: prefill on group %q slot %d pos %d missing slice hidden state at layer %d",
					group, slot, pos, layerLo)
			}
		}
		for l := layerLo; l < layerHi; l++ {
			for prev := 0; prev < pos; prev++ {
				if !lkv[l].Positions[prev].Populated {
					return evalValue{}, fmt.Errorf("stepplan: prefill on group %q slot %d layer %d pos %d missing causal KV at %d",
						group, slot, l, pos, prev)
				}
			}
			kVec, vVec := model.projectKV(l, x)
			st.setKV(group, slot, l, pos, kVec, vVec, model.Layers, model.MaxSeq)
			x = model.runLayerFull(l, x, lkv[l], pos)
		}
		st.setSliceHidden(group, slot, pos, occ, x)
		lastHidden = x
	}
	res.SlotGroup[slot] = group
	res.Activations[slot] = slices.Clone(lastHidden)
	res.NextTokens[slot] = model.argmax(lastHidden)
	return evalValue{
		slot:   slot,
		hidden: lastHidden,
	}, nil
}

func runDecodeSlot(slot, ctx int, group string, layerLo, layerHi int, model *ToyModel, st *ToyState, res *ExecResult) (evalValue, error) {
	if ctx < 0 || ctx >= model.MaxSeq {
		return evalValue{}, fmt.Errorf("stepplan: decode ctx %d out of range [0, %d): %w",
			ctx, model.MaxSeq, ErrUnsupported)
	}
	lkv := st.ensureSlotKV(group, slot, model.Layers, model.MaxSeq)
	for l := layerLo; l < layerHi; l++ {
		for prev := 0; prev < ctx; prev++ {
			if !lkv[l].Positions[prev].Populated {
				return evalValue{}, fmt.Errorf("stepplan: decode on group %q slot %d layer %d missing prior KV at pos %d (ctx=%d)",
					group, slot, l, prev, ctx)
			}
		}
	}
	toks := st.Tokens[slot]
	if len(toks) == 0 {
		toks = st.Tokens[0]
	}
	occ := st.incSliceTouch(group, slot, ctx)
	var x []int64
	if layerLo == 0 {
		tok := toks[ctx]
		x = slices.Clone(model.WEmbed[tok])
	} else {
		x = st.getSliceHidden(group, slot, ctx, occ)
		if len(x) == 0 {
			return evalValue{}, fmt.Errorf("stepplan: decode on group %q slot %d pos %d missing slice hidden state at layer %d",
				group, slot, ctx, layerLo)
		}
	}
	for l := layerLo; l < layerHi; l++ {
		kVec, vVec := model.projectKV(l, x)
		st.setKV(group, slot, l, ctx, kVec, vVec, model.Layers, model.MaxSeq)
		x = model.runLayerFull(l, x, lkv[l], ctx)
	}
	st.setSliceHidden(group, slot, ctx, occ, x)
	res.SlotGroup[slot] = group
	res.Activations[slot] = slices.Clone(x)
	res.NextTokens[slot] = model.argmax(x)
	return evalValue{
		slot:   slot,
		hidden: x,
	}, nil
}

func dotInt64(a, b []int64) int64 {
	var s int64
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}

func (m *ToyModel) projectKV(layer int, x []int64) (kVec, vVec []int64) {
	kVec = make([]int64, m.KVHeads)
	vVec = make([]int64, m.KVHeads)
	for kh := 0; kh < m.KVHeads; kh++ {
		kVec[kh] = dotInt64(m.WK[layer][kh], x)
		vVec[kh] = dotInt64(m.WV[layer][kh], x)
	}
	return kVec, vVec
}

func (m *ToyModel) runLayerFull(layer int, x []int64, lkv LayerKV, pos int) []int64 {
	dense := m.runDenseBlock(layer, x, lkv, pos)
	return m.runMoEFull(layer, dense)
}

func (m *ToyModel) runDenseBlock(layer int, x []int64, lkv LayerKV, pos int) []int64 {
	partials := m.runDenseBlockTPPartials(layer, x, lkv, pos, 1)
	out := slices.Clone(x)
	for d := 0; d < m.Hidden; d++ {
		out[d] += partials[0][d]
	}
	return out
}

func (m *ToyModel) runDenseBlockTPPartials(layer int, x []int64, lkv LayerKV, pos, ways int) [][]int64 {
	partials := make([][]int64, ways)
	headsPerRank := m.Heads / ways
	interPerRank := m.Inter / ways
	for r := 0; r < ways; r++ {
		part := make([]int64, m.Hidden)
		hLo := r * headsPerRank
		hHi := hLo + headsPerRank
		for h := hLo; h < hHi; h++ {
			kvH := h * m.KVHeads / m.Heads
			q := dotInt64(m.WQ[layer][h], x)
			var attn int64
			for p := 0; p <= pos; p++ {
				kp := lkv.Positions[p]
				if !kp.Populated {
					continue
				}
				score := q * kp.K[kvH]
				attn += score * kp.V[kvH]
			}
			for d := 0; d < m.Hidden; d++ {
				part[d] += m.WO[layer][h][d] * attn
			}
		}
		jLo := r * interPerRank
		jHi := jLo + interPerRank
		for j := jLo; j < jHi; j++ {
			gate := dotInt64(m.WGate[layer][j], x)
			up := dotInt64(m.WUp[layer][j], x)
			prod := gate * up
			for d := 0; d < m.Hidden; d++ {
				part[d] += m.WDown[layer][j][d] * prod
			}
		}
		partials[r] = part
	}
	return partials
}

func (m *ToyModel) topKExperts(layer int, x []int64) ([]int, []int64) {
	type scored struct {
		idx   int
		score int64
	}
	scores := make([]scored, m.Experts)
	for e := 0; e < m.Experts; e++ {
		scores[e] = scored{idx: e, score: dotInt64(m.WRouter[layer][e], x)}
	}
	sort.Slice(scores, func(i, j int) bool {
		if scores[i].score != scores[j].score {
			return scores[i].score > scores[j].score
		}
		return scores[i].idx < scores[j].idx
	})
	k := m.TopK
	if k > m.Experts {
		k = m.Experts
	}
	idxs := make([]int, k)
	wts := make([]int64, k)
	for i := 0; i < k; i++ {
		idxs[i] = scores[i].idx
		wts[i] = scores[i].score
		if wts[i] == 0 {
			wts[i] = 1
		}
	}
	return idxs, wts
}

func (m *ToyModel) runMoEFull(layer int, x []int64) []int64 {
	parts := m.runMoEEPPartials(layer, x, 1)
	return parts[0]
}

func (m *ToyModel) runMoEEPPartials(layer int, x []int64, ways int) [][]int64 {
	idxs, wts := m.topKExperts(layer, x)
	parts := make([][]int64, ways)
	for r := 0; r < ways; r++ {
		parts[r] = make([]int64, m.Hidden)
		if r == 0 {
			copy(parts[r], x)
		}
	}
	for i, e := range idxs {
		owner := e % ways
		gate := dotInt64(m.WExpertGate[layer][e], x)
		up := dotInt64(m.WExpertUp[layer][e], x)
		act := wts[i] * gate * up
		for d := 0; d < m.Hidden; d++ {
			parts[owner][d] += m.WExpertDown[layer][e][d] * act
		}
	}
	return parts
}

func (m *ToyModel) argmax(x []int64) int64 {
	bestIdx := 0
	bestScore := dotInt64(m.WLMHead[0], x)
	for v := 1; v < m.Vocab; v++ {
		s := dotInt64(m.WLMHead[v], x)
		if s > bestScore {
			bestScore = s
			bestIdx = v
		}
	}
	return int64(bestIdx)
}
