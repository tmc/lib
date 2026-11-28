package ptxsync

import (
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxpass"
)

// ReductionReport is the source-level synchronization check for a scoped
// warp and shared-memory reduction kernel entry.
type ReductionReport struct {
	Entry      string
	Status     Status
	Barriers   []Barrier
	WarpSyncs  []int // PTX lines of proved full-warp shfl.sync / bar.warp.sync instructions
	SharedSync bool  // true when shared stores and loads are separated by a full-CTA barrier
	Findings   []Finding
}

// CheckReduction parses source and checks each kernel entry for a scoped
// warp/shared-memory reduction contract:
//   - Entry parameters loaded via ld.param.* are CTA-uniform.
//   - Every full-CTA bar.sync has an immediate ID in [0, 15], no participant
//     count, and executes under CTA-uniform control flow (never inside a
//     warp-divergent, lane-divergent, or data-dependent branch).
//   - Every shfl.sync.* or bar.warp.sync has a full-warp immediate member mask
//     (0xffffffff / -1) and executes under warp-uniform or CTA-uniform control
//     flow (never inside a lane-divergent or data-dependent branch).
//   - The %tid.x >> 5 (and %tid.x / 32) warp-uniformity rule assumes a
//     warp-aligned CTA launch where blockDim.x % 32 == 0 so threads sharing
//     %tid.x >> 5 belong to the same hardware warp.
//   - Registers assigned under a divergent branch arm inherit that branch's
//     divergence scope so joins/phis across divergent arms cannot synthesize
//     false CTA- or warp-uniformity.
//   - When both st.shared.* and ld.shared.* appear, no CFG path from any
//     st.shared.* to any ld.shared.* may bypass a proved full-CTA bar.sync.
//   - Unmodeled ordering or collective instructions (mbarrier, async copy,
//     tcgen05, mma/wgmma, multimem, vote/match/redux/elect, setmaxnreg,
//     griddepcontrol, volatile, atomics, fences, acquire/release/relaxed) are
//     always rejected as UNKNOWN.
//
// An entry with no proved warp or CTA synchronization is reported as UNKNOWN.
func CheckReduction(source []byte) ([]ReductionReport, error) {
	module, err := ptxast.Parse(source)
	if err != nil {
		return nil, err
	}
	var opaque []*ptxast.Raw
	for _, decl := range module.Decls {
		if raw, ok := decl.(*ptxast.Raw); ok {
			fields := strings.Fields(raw.Text)
			if len(fields) >= 2 && fields[0] == ".section" && strings.HasPrefix(fields[1], ".debug_") {
				continue
			}
			opaque = append(opaque, raw)
		}
	}
	var reports []ReductionReport
	for _, decl := range module.Decls {
		f, ok := decl.(*ptxast.Func)
		if !ok || !f.Entry {
			continue
		}
		r := ReductionReport{Entry: f.Name}
		for _, raw := range opaque {
			r.note(raw.Line, "opaque module declaration")
		}
		r.check(f)
		reports = append(reports, r)
	}
	return reports, nil
}

func (r *ReductionReport) note(line int, reason string) {
	r.Findings = append(r.Findings, Finding{line, reason})
}

// scopeLevel is the thread-uniformity lattice: CTA-uniform < Warp-uniform < Varying.
type scopeLevel uint8

const (
	scopeCTA scopeLevel = iota
	scopeWarp
	scopeVarying
)

func joinScope(a, b scopeLevel) scopeLevel {
	if a > b {
		return a
	}
	return b
}

func (r *ReductionReport) check(f *ptxast.Func) {
	if f.Body == nil {
		r.note(f.Line, "entry has no body")
		return
	}
	labels := make(map[string]bool)
	ptxast.Inspect(f.Body, func(s ptxast.Stmt) bool {
		switch s := s.(type) {
		case *ptxast.Raw:
			r.note(s.Line, "opaque statement")
		case *ptxast.Directive:
			if s.Name != ".loc" && s.Name != ".pragma" {
				r.note(s.Line, "unmodeled directive "+s.Name)
			}
		case *ptxast.Label:
			if labels[s.Name] {
				r.note(s.Line, "duplicate label "+s.Name)
			}
			labels[s.Name] = true
		case *ptxast.Instr:
			if reason := orderingGap(s); reason != "" {
				r.note(s.Line, s.Opcode()+": "+reason)
			}
		}
		return true
	})
	if len(r.Findings) != 0 {
		return
	}

	g := ptxpass.NewCFG(f)
	if len(g.Blocks) == 0 || len(g.Blocks[0].Instrs) == 0 {
		r.note(f.Line, "empty entry")
		return
	}

	// Step 1-3: Compute reachable blocks, post-dominators, and coupled
	// register/block uniformity via fixed-point dataflow over the CFG.
	// Any register written inside a divergent branch arm (or joined from
	// divergent arms) inherits that branch's divergence scope.
	reach := reachableBlocks(g)
	ipdom := computePostDominators(g, reach)
	_, blockScope := computeUniformity(g, reach, ipdom)

	// Step 4: Validate all synchronization and control-flow instructions on
	// reachable blocks.
	var barriers []Barrier
	var warpSyncs []int
	hasSharedStore := false
	hasSharedLoad := false
	for _, b := range g.Blocks {
		if !reach[b.Index] {
			continue
		}
		for _, in := range b.Instrs {
			op := in.Opcode()
			switch {
			case op == "brx" || strings.HasPrefix(op, "brx.") || op == "call" || strings.HasPrefix(op, "call.") || op == "trap":
				r.note(in.Line, "unmodeled control flow "+op)
				return
			case op == "bar.sync" || op == "bar.cta.sync" || op == "barrier.sync" ||
				op == "barrier.cta.sync" || op == "barrier.sync.aligned" || op == "barrier.cta.sync.aligned":
				id, ok := fullBarrier(in)
				if !ok {
					r.note(in.Line, "barrier needs an unpredicated immediate ID and no participant count")
					return
				}
				if blockScope[b.Index] != scopeCTA {
					r.note(in.Line, "bar.sync under non-CTA-uniform control flow")
					return
				}
				barriers = append(barriers, Barrier{Line: in.Line, ID: id})
			case strings.HasPrefix(op, "bar.warp.sync"):
				if in.Guard != nil || len(in.Args) != 1 || !isFullWarpMask(in.Args[0]) {
					r.note(in.Line, "bar.warp.sync requires unpredicated full-warp mask")
					return
				}
				if blockScope[b.Index] == scopeVarying {
					r.note(in.Line, "bar.warp.sync under lane-divergent control flow")
					return
				}
				warpSyncs = append(warpSyncs, in.Line)
			case strings.HasPrefix(op, "bar.") || strings.HasPrefix(op, "barrier."):
				r.note(in.Line, "unmodeled barrier "+op)
				return
			case strings.HasPrefix(op, "shfl.sync"):
				if in.Guard != nil || len(in.Args) < 5 || !isFullWarpMask(in.Args[len(in.Args)-1]) {
					r.note(in.Line, "shfl.sync requires unpredicated full-warp mask")
					return
				}
				if blockScope[b.Index] == scopeVarying {
					r.note(in.Line, "shfl.sync under lane-divergent control flow")
					return
				}
				warpSyncs = append(warpSyncs, in.Line)
			case strings.Contains(op, ".sync") || strings.Contains(op, ".aligned") ||
				in.Mnemonic == "mma" || in.Mnemonic == "wgmma" || in.Mnemonic == "multimem" ||
				in.Mnemonic == "vote" || in.Mnemonic == "match" || in.Mnemonic == "redux" ||
				in.Mnemonic == "elect" || in.Mnemonic == "setmaxnreg" || in.Mnemonic == "griddepcontrol":
				r.note(in.Line, "unmodeled collective or sync instruction "+op)
				return
			case in.HasMod("volatile"):
				r.note(in.Line, "volatile memory ordering is unproved for "+op)
				return
			case in.Mnemonic == "st" && hasSharedMod(in):
				hasSharedStore = true
			case in.Mnemonic == "ld" && hasSharedMod(in):
				hasSharedLoad = true
			case op == "ret" || op == "exit":
				if in.Guard != nil {
					r.note(in.Line, "predicated termination is unmodeled")
					return
				}
			}
		}
		if len(b.Instrs) > 0 {
			last := b.Instrs[len(b.Instrs)-1]
			if last.Mnemonic != "ret" && last.Mnemonic != "exit" && len(b.Succs) == 0 {
				r.note(last.Line, "unresolved target or implicit exit")
				return
			}
		}
	}

	// Step 5: If both st.shared and ld.shared exist, verify that no path from
	// any st.shared to any ld.shared bypasses a proved full-CTA bar.sync.
	if hasSharedStore && hasSharedLoad {
		if line := findUnsyncedSharedRead(g, reach); line > 0 {
			r.note(line, "shared load reachable from shared store without full-CTA barrier")
			return
		}
		r.SharedSync = true
	}

	if len(barriers) == 0 && len(warpSyncs) == 0 {
		r.note(f.Line, "no warp or CTA reduction synchronization")
		return
	}
	r.Status = Checked
	r.Barriers = barriers
	r.WarpSyncs = warpSyncs
}

func isFullWarpMask(op ptxast.Operand) bool {
	imm, ok := op.(*ptxast.Imm)
	if !ok {
		return false
	}
	if u, ok := imm.Uint(); ok && u == 0xffffffff {
		return true
	}
	if s, ok := imm.Int(); ok && (s == -1 || s == 0xffffffff) {
		return true
	}
	return false
}

func reachableBlocks(g *ptxpass.CFG) []bool {
	reach := make([]bool, len(g.Blocks))
	if len(g.Blocks) == 0 {
		return reach
	}
	reach[0] = true
	queue := []int{0}
	for len(queue) > 0 {
		cur := queue[0]
		queue = queue[1:]
		for _, s := range g.Blocks[cur].Succs {
			if !reach[s.Index] {
				reach[s.Index] = true
				queue = append(queue, s.Index)
			}
		}
	}
	return reach
}

func lookupReg(m map[string]scopeLevel, name string) scopeLevel {
	if s, ok := m[name]; ok {
		return s
	}
	return scopeVarying
}

func hasSharedMod(in *ptxast.Instr) bool {
	for _, m := range in.Mods {
		if m == "shared" || strings.HasPrefix(m, "shared::") {
			return true
		}
	}
	return false
}

func computeUniformity(g *ptxpass.CFG, reach []bool, ipdom []int) (map[string]scopeLevel, []scopeLevel) {
	n := len(g.Blocks)
	reg := make(map[string]scopeLevel)
	blockScope := make([]scopeLevel, n)
	// Seed known PTX special registers.
	ctaSpecials := []string{
		"%ctaid.x", "%ctaid.y", "%ctaid.z",
		"%nctaid.x", "%nctaid.y", "%nctaid.z",
		"%ntid.x", "%ntid.y", "%ntid.z",
	}
	for _, s := range ctaSpecials {
		reg[s] = scopeCTA
	}
	reg["%warpid"] = scopeWarp
	// Track which registers hold %tid.x (or a copy of it) so shr.u32/s32 by >= 5
	// yields scopeWarp (assuming blockDim.x % 32 == 0).
	isTidX := map[string]bool{"%tid.x": true}

	changed := true
	for changed {
		changed = false
		for _, b := range g.Blocks {
			if !reach[b.Index] {
				continue
			}
			bScope := blockScope[b.Index]
			for _, in := range b.Instrs {
				dsts := instrDstRegs(in)
				if len(dsts) == 0 {
					continue
				}
				sc := joinScope(evalInstrScope(in, reg, isTidX), bScope)
				if in.Guard != nil {
					sc = joinScope(sc, lookupReg(reg, in.Guard.Pred))
				}
				for _, d := range dsts {
					prev, exists := reg[d]
					next := sc
					if exists {
						next = joinScope(prev, sc)
					}
					if !exists || next != prev {
						reg[d] = next
						changed = true
					}
					if bScope == scopeCTA && in.Mnemonic == "mov" && len(in.Args) == 2 {
						if src, ok := in.Args[1].(*ptxast.Reg); ok && isTidX[src.Name] && !isTidX[d] {
							isTidX[d] = true
							changed = true
						}
					}
				}
			}
		}
		for _, b := range g.Blocks {
			if !reach[b.Index] || len(b.Instrs) == 0 || len(b.Succs) < 2 {
				continue
			}
			last := b.Instrs[len(b.Instrs)-1]
			var brScope scopeLevel
			if last.Guard == nil {
				brScope = scopeVarying
			} else {
				brScope = joinScope(lookupReg(reg, last.Guard.Pred), blockScope[b.Index])
			}
			if brScope == scopeCTA {
				continue
			}
			join := ipdom[b.Index]
			visited := make([]bool, n)
			queue := make([]int, 0, len(b.Succs))
			for _, s := range b.Succs {
				if s.Index != join && !visited[s.Index] {
					visited[s.Index] = true
					queue = append(queue, s.Index)
				}
			}
			for len(queue) > 0 {
				cur := queue[0]
				queue = queue[1:]
				nextScope := joinScope(blockScope[cur], brScope)
				if nextScope != blockScope[cur] {
					blockScope[cur] = nextScope
					changed = true
				}
				for _, s := range g.Blocks[cur].Succs {
					if s.Index != join && !visited[s.Index] {
						visited[s.Index] = true
						queue = append(queue, s.Index)
					}
				}
			}
		}
	}
	return reg, blockScope
}

func instrDstRegs(in *ptxast.Instr) []string {
	if len(in.Args) == 0 {
		return nil
	}
	switch in.Mnemonic {
	case "st", "bra", "ret", "exit", "bar", "barrier", "fence", "membar", "prefetch":
		return nil
	}
	switch a := in.Args[0].(type) {
	case *ptxast.Reg:
		if a.Name == "_" {
			return nil
		}
		return []string{a.Name}
	case *ptxast.Pair:
		var out []string
		if r, ok := a.A.(*ptxast.Reg); ok && r.Name != "_" {
			out = append(out, r.Name)
		}
		if r, ok := a.B.(*ptxast.Reg); ok && r.Name != "_" {
			out = append(out, r.Name)
		}
		return out
	case *ptxast.Vec:
		var out []string
		for _, elem := range a.Elems {
			if r, ok := elem.(*ptxast.Reg); ok && r.Name != "_" {
				out = append(out, r.Name)
			}
		}
		return out
	}
	return nil
}

func evalInstrScope(in *ptxast.Instr, reg map[string]scopeLevel, isTidX map[string]bool) scopeLevel {
	if in.Mnemonic == "ld" {
		if localParamLoad(in) {
			return scopeCTA
		}
		return scopeVarying
	}
	if in.Mnemonic == "shr" && len(in.Args) == 3 {
		if src, ok := in.Args[1].(*ptxast.Reg); ok && isTidX[src.Name] {
			if imm, ok := in.Args[2].(*ptxast.Imm); ok {
				if shift, ok := imm.Uint(); ok && shift >= 5 {
					return scopeWarp
				}
			}
		}
	}
	if in.Mnemonic == "div" && len(in.Args) == 3 {
		if src, ok := in.Args[1].(*ptxast.Reg); ok && isTidX[src.Name] {
			if imm, ok := in.Args[2].(*ptxast.Imm); ok {
				if d, ok := imm.Uint(); ok && d >= 32 && d%32 == 0 {
					return scopeWarp
				}
			}
		}
	}
	if !slices.Contains([]string{
		"mov", "add", "sub", "mul", "mad", "fma", "div", "rem",
		"and", "or", "xor", "not", "neg", "abs", "shl", "shr",
		"min", "max", "setp", "selp", "cvt", "cvta",
	}, in.Mnemonic) {
		return scopeVarying
	}
	sc := scopeCTA
	for _, arg := range in.Args[1:] {
		sc = joinScope(sc, operandScope(arg, reg))
	}
	return sc
}

func operandScope(arg ptxast.Operand, reg map[string]scopeLevel) scopeLevel {
	switch a := arg.(type) {
	case *ptxast.Imm, *ptxast.Sym:
		return scopeCTA
	case *ptxast.Reg:
		return lookupReg(reg, a.Name)
	default:
		return scopeVarying
	}
}

// computePostDominators returns the immediate post-dominator index for each
// block, using virtual exit index len(g.Blocks) for exit blocks.
func computePostDominators(g *ptxpass.CFG, reach []bool) []int {
	n := len(g.Blocks)
	exit := n
	pdom := make([][]bool, n+1)
	for i := range pdom {
		pdom[i] = make([]bool, n+1)
		if i == exit {
			pdom[i][exit] = true
		} else {
			for j := range pdom[i] {
				pdom[i][j] = true
			}
		}
	}
	changed := true
	for changed {
		changed = false
		for i := n - 1; i >= 0; i-- {
			if !reach[i] {
				continue
			}
			succs := g.Blocks[i].Succs
			next := make([]bool, n+1)
			if len(succs) == 0 {
				next[exit] = true
			} else {
				for j := range next {
					next[j] = true
				}
				for _, s := range succs {
					for j := range next {
						next[j] = next[j] && pdom[s.Index][j]
					}
				}
			}
			next[i] = true
			if !slices.Equal(pdom[i], next) {
				pdom[i] = next
				changed = true
			}
		}
	}
	// Immediate post-dominator is the strict post-dominator that is
	// post-dominated by all other strict post-dominators.
	ipdom := make([]int, n)
	for i := 0; i < n; i++ {
		ipdom[i] = exit
		if !reach[i] {
			continue
		}
		for cand := 0; cand <= n; cand++ {
			if cand == i || !pdom[i][cand] {
				continue
			}
			isImm := true
			for other := 0; other <= n; other++ {
				if other == i || other == cand || !pdom[i][other] {
					continue
				}
				if !pdom[cand][other] {
					isImm = false
					break
				}
			}
			if isImm {
				ipdom[i] = cand
				break
			}
		}
	}
	return ipdom
}

// findUnsyncedSharedRead returns the line number of the first ld.shared.*
// reachable from any st.shared.* along a CFG path that does not pass through
// a full-CTA bar.sync, or 0 if all shared reads are barrier-separated.
func findUnsyncedSharedRead(g *ptxpass.CFG, reach []bool) int {
	n := len(g.Blocks)
	// dirtyIn[i] is true if a st.shared can reach entry of block i without bar.sync.
	// dirtyOut[i] is true if a st.shared can reach exit of block i without bar.sync.
	dirtyIn := make([]bool, n)
	dirtyOut := make([]bool, n)

	changed := true
	for changed {
		changed = false
		for _, b := range g.Blocks {
			if !reach[b.Index] {
				continue
			}
			d := dirtyIn[b.Index]
			for _, in := range b.Instrs {
				op := in.Opcode()
				switch {
				case op == "bar.sync" || op == "bar.cta.sync" || op == "barrier.sync" ||
					op == "barrier.cta.sync" || op == "barrier.sync.aligned" || op == "barrier.cta.sync.aligned":
					d = false
				case in.Mnemonic == "st" && hasSharedMod(in):
					d = true
				case in.Mnemonic == "ld" && hasSharedMod(in):
					if d {
						return in.Line
					}
				}
			}
			if d && !dirtyOut[b.Index] {
				dirtyOut[b.Index] = true
				changed = true
			}
			if dirtyOut[b.Index] {
				for _, s := range b.Succs {
					if !dirtyIn[s.Index] {
						dirtyIn[s.Index] = true
						changed = true
					}
				}
			}
		}
	}
	return 0
}
