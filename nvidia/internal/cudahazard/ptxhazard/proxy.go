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
