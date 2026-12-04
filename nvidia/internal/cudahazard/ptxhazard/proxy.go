package ptxhazard

import (
	"maps"
	"math"
	"slices"

	"github.com/tmc/lib/nvidia/internal/cudahazard"
	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxpass"
)

// PTX ISA 9.5 §§9.7.10.28.2, 9.7.17.4 and 9.7.18.6.5 put bulk
// copies and the shared reads of both MMA families in the async proxy.
// §9.7.15.4 defines the state spaces covered by each proxy fence.
func checkProxy(c *ptxCheck) {
	if !slices.ContainsFunc(c.ins, proxyConsumer) {
		return
	}

	// Only separately allocated shared symbols identify disjoint objects.
	// Dynamic shared declarations can name the same launch allocation.
	shared := make(map[string]proxyAddress)
	addVar := func(v *ptxast.Var) {
		if v.Space != "shared" {
			return
		}
		for _, d := range v.Declared {
			var a proxyAddress
			if !slices.Contains(v.Linkage, "extern") && !slices.Contains(d.Dims, -1) {
				a = proxyAddress{object: d.Name, exact: true}
			}
			shared[d.Name] = a
		}
	}
	for _, decl := range c.module.Decls {
		if v, ok := decl.(*ptxast.Var); ok {
			addVar(v)
		}
	}
	ptxast.Inspect(c.fn.Body, func(stmt ptxast.Stmt) bool {
		if v, ok := stmt.(*ptxast.Var); ok {
			addVar(v)
		}
		return true
	})
	sharedParam := make(map[string]bool)
	for _, p := range c.fn.Params {
		if p.Ptr != nil && p.Ptr.Space == "shared" {
			for _, d := range p.Declared {
				sharedParam[d.Name] = true
			}
		}
	}

	step := func(s proxyState, pc int, in *ptxast.Instr) {
		if in.Mnemonic == "fence" || in.Mnemonic == "membar" {
			// .shared::cluster also covers the local CTA (§5.1.7).
			if in.HasMod("proxy") && in.HasMod("async") && !in.HasMod("global") {
				for w := range s.writes {
					if !in.HasMod("shared::cta") || w.space == cudahazard.MemoryShared {
						delete(s.writes, w)
					}
				}
			}
			return
		}
		if len(in.Args) == 0 {
			return
		}
		if cpAsyncShared(in) {
			// A non-bulk cp.async writes shared memory through the
			// generic proxy (§9.7.9.25.3).
			a, _ := s.address(in.Args[0], shared)
			var size uint32
			if n, ok := in.Args[2].(*ptxast.Imm); ok {
				if v, ok := n.Uint(); ok && v <= 16 {
					size = uint32(v)
				}
			}
			s.writes[proxyWrite{a, size, cudahazard.MemoryShared}] = true
			return
		}
		if in.Mnemonic == "st" {
			a, known := s.address(in.Args[0], shared)
			space := cudahazard.MemoryShared
			switch {
			case in.HasMod("shared::cluster"):
				space = cudahazard.MemoryDSMEM
			case in.HasMod("shared") || in.HasMod("shared::cta"):
			case !known || in.HasMod("global") || in.HasMod("local") || in.HasMod("param"):
				return
			case a.cluster:
				space = cudahazard.MemoryDSMEM
			}
			s.writes[proxyWrite{a, proxyStoreSize(in), space}] = true
			return
		}
		if proxyConsumer(in) {
			var src proxyAddress
			var size uint64
			if in.Mnemonic == "cp" {
				src, _ = s.address(in.Args[1], shared)
				if !in.HasMod("tensor") && len(in.Args) > 2 {
					if n, ok := in.Args[2].(*ptxast.Imm); ok {
						size, _ = n.Uint()
						if size == 0 {
							return
						}
					}
				}
			}
			// MMA operands encode tile layouts. Without decoding them,
			// any outstanding write to shared memory can overlap a tile.
			for w := range s.writes {
				if w.overlaps(src, size) {
					c.report(pc, ruleProxy, "async-proxy read may overlap an unfenced generic store to shared memory")
					break
				}
			}
		}

		// Evaluate sources before killing destinations (mov r, r).
		var a proxyAddress
		var known bool
		if len(in.Args) >= 2 {
			switch in.Mnemonic {
			case "mov", "cvt":
				a, known = s.address(in.Args[1], shared)
			case "cvta":
				if in.HasMod("shared") || in.HasMod("shared::cta") || in.HasMod("shared::cluster") {
					a, _ = s.address(in.Args[1], shared)
					a.cluster = in.HasMod("shared::cluster")
					known = true
				}
			case "add", "sub":
				a, known = s.address(in.Args[1], shared)
				if !known && in.Mnemonic == "add" && len(in.Args) == 3 {
					a, known = s.address(in.Args[2], shared)
				}
				// Retain the allocation, not an unbounded loop offset.
				a.offset, a.exact = 0, false
			case "ld":
				if ptr, ok := in.Args[1].(*ptxast.Addr); ok && in.HasMod("param") {
					known = sharedParam[ptxast.FormatOperand(ptr.Base)]
				}
			}
		}
		defs, _, _ := ptxpass.Access(in)
		for _, name := range defs {
			delete(s.ptrs, name)
		}
		dst := ptxast.FormatOperand(in.Args[0])
		// PTX also allows register names without a '%' prefix.
		delete(s.ptrs, dst)
		if known {
			s.ptrs[dst] = a
		}
	}

	start := proxyState{make(map[string]proxyAddress), make(map[proxyWrite]bool)}
	flow(c, start, proxyState.clone, proxyState.merge, nil, step, nil)
	checkProxyRoles(c)
}

// cpAsyncShared reports whether in is a non-bulk cp.async to shared memory.
func cpAsyncShared(in *ptxast.Instr) bool {
	return in.Mnemonic == "cp" && in.HasMod("async") && !in.HasMod("bulk") &&
		(in.HasMod("ca") || in.HasMod("cg")) && in.HasMod("shared") && len(in.Args) >= 3
}

// checkProxyRoles connects warp roles that the path-based check cannot.
// One role copies with cp.async and signals an mbarrier with
// cp.async.mbarrier.arrive; another waits on that mbarrier and then reads
// shared memory through the async proxy. The arrive orders the copies
// before the wait in the generic proxy only, so the reader needs
// fence.proxy.async between its wait and the read (PTX ISA 9.5 §8.6.2,
// proxies). An mbarrier is identified by the text of its address operand,
// so a role that computes the same address differently is not matched.
func checkProxyRoles(c *ptxCheck) {
	reported := make(map[int]bool)
	for f := range c.findings {
		if f.Rule == ruleProxy {
			reported[f.pc] = true
		}
	}
	var copies []int
	for pc, in := range c.ins {
		if cpAsyncShared(in) {
			copies = append(copies, pc)
		}
	}
	if len(copies) == 0 {
		return
	}
	// Barriers that a thread arrives on after a cp.async.
	signalled := make(map[string]bool)
	for _, pc := range copies {
		for i := range c.successors(pc, nil) {
			in := c.ins[i]
			if in.Mnemonic == "cp" && in.HasMod("async") && in.HasMod("mbarrier") && in.HasMod("arrive") && len(in.Args) == 1 {
				signalled[ptxast.FormatOperand(in.Args[0])] = true
			}
		}
	}
	fenced := func(in *ptxast.Instr) bool {
		return (in.Mnemonic == "fence" || in.Mnemonic == "membar") && in.HasMod("proxy") &&
			in.HasMod("async") && !in.HasMod("global") && in.Guard == nil
	}
	for pc, in := range c.ins {
		if in.Mnemonic != "mbarrier" || !(in.HasMod("try_wait") || in.HasMod("test_wait")) || len(in.Args) < 2 {
			continue
		}
		if !signalled[ptxast.FormatOperand(in.Args[1])] {
			continue
		}
		for i := range c.successors(pc, fenced) {
			if proxyConsumer(c.ins[i]) && !reported[i] {
				reported[i] = true
				c.report(i, ruleProxy, "async-proxy read after a wait on an mbarrier that cp.async arrives on, with no fence.proxy.async after the wait")
			}
		}
	}
}

// successors returns the instructions reachable from just after pc
// without passing an instruction for which stop reports true.
func (c *ptxCheck) successors(pc int, stop func(*ptxast.Instr) bool) map[int]bool {
	seen := make(map[int]bool)
	stack := []int{pc}
	for len(stack) > 0 {
		i := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		next := c.jumps[i]
		if _, jumps := c.jumps[i]; !jumps || c.ins[i].Guard != nil {
			next = append(slices.Clip(next), i+1)
		}
		for _, j := range next {
			if j < 0 || j >= len(c.ins) || seen[j] {
				continue
			}
			seen[j] = true
			if stop == nil || !stop(c.ins[j]) {
				stack = append(stack, j)
			}
		}
	}
	return seen
}

// proxyConsumer selects operations that read shared memory. The two
// state-space qualifiers of cp.async.bulk are destination, then source.
func proxyConsumer(in *ptxast.Instr) bool {
	switch in.Mnemonic {
	case "wgmma":
		return in.HasMod("mma_async")
	case "tcgen05":
		return in.HasMod("mma")
	case "cp":
		if !in.HasMod("async") || !in.HasMod("bulk") || len(in.Args) < 2 {
			return false
		}
		seen := false
		for _, mod := range in.Mods {
			switch mod {
			case "global", "shared", "shared::cta", "shared::cluster":
				if seen {
					return mod != "global"
				}
				seen = true
			}
		}
	}
	return false
}

type proxyAddress struct {
	object  string // static shared allocation, empty if unknown
	offset  int64
	exact   bool
	cluster bool
}

type proxyWrite struct {
	addr  proxyAddress
	size  uint32
	space cudahazard.MemorySpace
}

func (w proxyWrite) overlaps(src proxyAddress, size uint64) bool {
	if w.addr.object == "" || src.object == "" {
		return true
	}
	if w.addr.object != src.object {
		return false
	}
	if !w.addr.exact || !src.exact || w.addr.offset < 0 || src.offset < 0 || w.size == 0 || size == 0 || size > math.MaxUint32 {
		return true
	}
	return cudahazard.ByteRangeOverlap(uint64(w.addr.offset), w.size, uint64(src.offset), uint32(size))
}

func proxyStoreSize(in *ptxast.Instr) uint32 {
	bits, lanes := 0, 1
	for _, mod := range in.Mods {
		switch mod {
		case "v2":
			lanes = 2
		case "v4":
			lanes = 4
		case "v8":
			lanes = 8
		default:
			if n := ptx.TypeBitSize(mod); n != 0 {
				bits = n
			}
		}
	}
	return uint32(bits * lanes / 8)
}

type proxyState struct {
	ptrs   map[string]proxyAddress // registers possibly derived from a shared address
	writes map[proxyWrite]bool
}

func (s proxyState) address(op ptxast.Operand, shared map[string]proxyAddress) (proxyAddress, bool) {
	var offset int64
	if p, ok := op.(*ptxast.Addr); ok {
		offset = p.Offset
		op = p.Base
	}
	var name string
	switch x := op.(type) {
	case *ptxast.Reg:
		name = x.Name
	case *ptxast.Sym:
		name = x.Name
		offset += x.Offset
	default:
		return proxyAddress{}, false
	}
	a, ok := s.ptrs[name]
	if !ok {
		a, ok = shared[name]
	}
	if a.exact {
		a.offset += offset
	}
	return a, ok
}

func (s proxyState) clone() proxyState {
	return proxyState{maps.Clone(s.ptrs), maps.Clone(s.writes)}
}

func (s proxyState) merge(t proxyState) bool {
	n := len(s.writes)
	maps.Copy(s.writes, t.writes)
	changed := n != len(s.writes)
	for name, a := range s.ptrs {
		b, ok := t.ptrs[name]
		if !ok || a != b {
			joined := proxyAddress{cluster: a.cluster || b.cluster}
			if ok && a.object == b.object {
				joined.object = a.object
			}
			if a != joined {
				s.ptrs[name] = joined
				changed = true
			}
		}
	}
	for name, a := range t.ptrs {
		if _, ok := s.ptrs[name]; !ok {
			s.ptrs[name] = proxyAddress{cluster: a.cluster}
			changed = true
		}
	}
	return changed
}
