package sass

import (
	"fmt"
	"strings"
)

// A SharedLimit bounds the shared memory window of one CTA.
type SharedLimit struct {
	// Bytes is the minimum size of the window a launch allocates, counted
	// from its start. On sm_90 and
	// later the window starts with 1 KB the system reserves, which
	// .nv.shared.<kernel> includes, and the kernel's static and then
	// dynamic shared memory follow it.
	Bytes int64

	// MaxBytes is the maximum size of the window. Zero means the size
	// is exactly Bytes.
	MaxBytes int64

	// BlockX is blockDim.x when the launch fixes it, as EIATTR_REQNTID
	// or a known launch does, or 0. A thread with threadIdx.x = BlockX-1
	// exists only when it is known.
	BlockX int

	// MaxBlockX bounds blockDim.x when BlockX is 0; zero means 1024.
	MaxBlockX int
}

// A SharedVerdict says what is known of one shared memory access.
type SharedVerdict int

const (
	SharedUnknown     SharedVerdict = iota // neither bound is shown
	SharedInBounds                         // every thread stays below SharedLimit.Bytes
	SharedOutOfBounds                      // some thread that runs the access goes past it
)

func (v SharedVerdict) String() string {
	switch v {
	case SharedInBounds:
		return "in bounds"
	case SharedOutOfBounds:
		return "out of bounds"
	case SharedUnknown:
		return "unknown"
	}
	return fmt.Sprintf("SharedVerdict(%d)", int(v))
}

// A SharedAccess is the verdict on one instruction that reads or writes
// shared memory.
type SharedAccess struct {
	Address uint64
	Opcode  string
	Width   int // bytes one thread touches
	Verdict SharedVerdict

	// For SharedOutOfBounds: the thread that goes past the limit and the
	// least offset in the window its access can start at.
	Thread int
	Offset int64

	// Reason says why the verdict is SharedUnknown.
	Reason string
}

func (a SharedAccess) String() string {
	switch a.Verdict {
	case SharedOutOfBounds:
		return fmt.Sprintf("%#x %s: thread %d touches %d bytes at window offset %#x or above", a.Address, a.Opcode, a.Thread, a.Width, a.Offset)
	case SharedUnknown:
		return fmt.Sprintf("%#x %s: unknown: %s", a.Address, a.Opcode, a.Reason)
	}
	return fmt.Sprintf("%#x %s: in bounds", a.Address, a.Opcode)
}

// sharedAccess returns the shared address operand of inst and the bytes
// one thread touches through it. lanes reports that every thread's
// address is used, which LDSM and STSM of fewer than four matrices do
// not do.
func sharedAccess(inst Instruction) (addr string, width int, lanes, ok bool) {
	op, mods, _ := strings.Cut(inst.Opcode, ".")
	switch op {
	case "LDS", "STS", "ATOMS", "LDGSTS":
		width, lanes = accessWidth(op, mods), true
	case "LDSM", "STSM":
		width, lanes = 16, strings.HasSuffix("."+mods, ".4")
	default:
		return "", 0, false, false
	}
	for _, tok := range splitOperands(inst.Operands) {
		if tok = strings.TrimSpace(tok); strings.HasPrefix(tok, "[") {
			return tok, width, lanes, true
		}
	}
	return "", 0, false, false
}

// windowBits is the width of a CTA's shared memory window. The shared
// address of a CTA in a cluster is its rank shifted left by windowBits
// plus the offset in its own window (ULEA UR5, UR6, UR5, 0x18 with UR6
// from SR_CgaCtaId), so a term of the rank that is a multiple of
// 1<<windowBits does not move an address within the window.
const windowBits = 24

// window returns the address s as an offset in the CTA's window, dropping
// the cluster rank, and reports whether it could.
func window(s sym) (sym, bool) {
	if s.unknown {
		return s, false
	}
	out := sym{c: s.c}
	for _, t := range s.terms {
		if t.key == "sr:SR_CgaCtaId" && t.coef%(1<<windowBits) == 0 {
			continue
		}
		out.terms = append(out.terms, t)
	}
	return out, true
}

// span returns the least and greatest value of s over threadIdx.x in
// [lo, hi], and false if s depends on anything other than threadIdx.x,
// shifts of it, and masked bits, whose ranges bound it.
func span(s sym, lo, hi int64) (int64, int64, string, bool) {
	min, max := s.c, s.c
	for _, t := range s.terms {
		var a, b int64 // range of the atom
		switch {
		case t.key == "tid":
			a, b = lo, hi
		case t.tidShift != 0:
			a, b = lo>>t.tidShift, hi>>t.tidShift
		case t.deps != nil:
			a, b = 0, t.mask
		case t.hasRange:
			a, b = t.rangeLo, t.rangeHi
		default:
			return 0, 0, "depends on " + t.key, false
		}
		addLo, addHi := t.coef*a, t.coef*b
		if t.coef < 0 {
			addLo, addHi = addHi, addLo
		}
		var ok bool
		min, ok = addNoOverflow(min, addLo)
		if !ok {
			return 0, 0, "address range overflows int64", false
		}
		max, ok = addNoOverflow(max, addHi)
		if !ok {
			return 0, 0, "address range overflows int64", false
		}
	}
	return min, max, "", true
}

func addNoOverflow(a, b int64) (int64, bool) {
	s := a + b
	return s, b <= 0 && s <= a || b >= 0 && s >= a
}

// CheckSharedBounds returns the verdict on each shared memory access of
// fn, in address order, against lim.
//
// An address is followed as a symbolic value of threadIdx.x and
// constants, as for the asynchronous copy check: anything else, such as a
// value loaded from memory, a parameter, blockIdx or a register that
// paths disagree on, leaves it unknown. A register a guarded instruction
// writes is known to an access under the same guard later in the block,
// as ptxas writes a short if. An address of threadIdx.x and masks of it,
// such as (4*threadIdx.x) ^ 0x3fc, is evaluated for each thread;
// otherwise a mask and(X, M) is taken to range over [0, M].
//
// An access is in bounds if every thread's address, over every
// threadIdx.x below blockDim.x, stays in [0, lim.Bytes). Threads that
// definitely exit at a dominating EXIT are excluded, and so are threads
// that a comparison of threadIdx.x with a constant keeps off every path
// to the access, such as a branch around it taken when threadIdx.x > 31,
// or that fail its guard. It is out of
// bounds only if a thread that exists in every launch the limit allows
// runs it and touches a byte at or past the maximum window size: its block is on every
// path from the entry to an exit, nothing earlier in the block can leave,
// and the instruction is unguarded or its guard is an ISETP of the block
// that holds for that thread. A thread can still fail to reach it by
// faulting or hanging first. The threads that exist are threadIdx.x = 0,
// and all of [0, lim.BlockX) when BlockX is set. LDSM and STSM of one or
// two matrices read the addresses of only some threads, so they are never
// out of bounds.
//
// The window includes the 1 KB the system reserves at its start on sm_90
// and later, so an access that underflows into it is in bounds here.
//
// The accesses are LDS, STS, ATOMS, LDSM, STSM and the shared side of
// LDGSTS. Bulk copies (UBLKCP, UTMALDG) and mbarrier operations (SYNCS)
// are not checked.
func CheckSharedBounds(fn *Function, lim SharedLimit) ([]SharedAccess, error) {
	if fn == nil {
		return nil, fmt.Errorf("check shared bounds: nil function")
	}
	maxBytes := lim.MaxBytes
	if maxBytes == 0 {
		maxBytes = lim.Bytes
	}
	if lim.Bytes < 0 || maxBytes < lim.Bytes {
		return nil, fmt.Errorf("check shared bounds: invalid window size range [%d, %d]", lim.Bytes, maxBytes)
	}
	g, err := NewCFG(fn)
	if err != nil {
		return nil, err
	}
	if g.IsDegenerate {
		return nil, ErrDegenerate
	}
	maxX := int64(lim.MaxBlockX)
	if lim.BlockX > 0 {
		maxX = int64(lim.BlockX)
	}
	if maxX <= 0 || maxX > 1024 {
		maxX = 1024
	}
	ntidVal := symUnknown
	if fn.ntidX != "" {
		if lim.BlockX > 0 {
			ntidVal = symConst(int64(lim.BlockX))
		} else {
			ntidVal = symBounded("ntid.x", 1, maxX, true)
		}
	}
	f, err := newSymFlowWithNTID(g, fn.ntidX, ntidVal)
	if err != nil {
		return nil, err
	}
	exist := int64(0) // highest threadIdx.x every launch has
	if lim.BlockX > 0 {
		exist = int64(lim.BlockX) - 1
	}
	exitCond := make(map[int]pcond)
	for b, block := range g.Blocks {
		last := len(block.Instructions) - 1
		inst := block.Instructions[last]
		always, never := guard(inst.Predicate)
		if !f.seen[b] || always || never || BaseOpcode(inst.Opcode) != "EXIT" {
			continue
		}
		f.each(b, func(i int, inst Instruction, c *instCtx) {
			if i != last {
				return
			}
			if cond, ok := c.guardCond(inst.Predicate); ok {
				exitCond[b] = cond
			}
		})
	}
	var dominators []int
	if len(exitCond) > 0 {
		dominators = g.Dominators()
	}
	const top = 1 << windowBits
	var out []SharedAccess
	for b := range g.Blocks {
		if !f.seen[b] {
			continue
		}
		var precedingExits []pcond
		for x := b; len(dominators) > 0 && x != 0; {
			x = dominators[x]
			if cond, ok := exitCond[x]; ok {
				precedingExits = append(precedingExits, cond)
			}
		}
		all := f.postDominates(b, 0)
		f.each(b, func(i int, inst Instruction, c *instCtx) {
			tok, w, lanes, ok := sharedAccess(inst)
			if !ok {
				return
			}
			a := SharedAccess{Address: inst.Address, Opcode: inst.Opcode, Width: w}
			defer func() { out = append(out, a) }()
			// run is the range of threadIdx.x that can reach the access
			// and pass its guard, from the comparisons of tid on the paths
			// to it.
			run := c.st.guardTid(inst.Predicate).meet(tidRange{0, maxX - 1})
			if run.empty() {
				a.Verdict = SharedInBounds
				return
			}
			addr, ok := window(c.under(inst.Predicate).sharedAddress(tok))
			if !ok {
				a.Reason = "address not followed"
				return
			}
			// bounds returns the least and greatest address of thread t.
			bounds := func(t int64) (int64, int64, bool) {
				if v, ok := evalTidMasked(addr, t); ok {
					return v, v, true
				}
				l, h, _, ok := span(addr, t, t)
				return l, h, ok
			}
			lo, hi, why, ok := span(addr, run.lo, run.hi)
			if !ok {
				if hi, bounded := f.countedSharedUpper(b, i, tok); bounded &&
					hi+int64(w) <= lim.Bytes && hi+int64(w) <= top {
					a.Verdict = SharedInBounds
					return
				}
				rel, hasRel := c.guardTidRel(inst.Predicate)
				if pLo, pHi, bounded := f.phiSpan(addr, run.lo, run.hi, maxX, rel, hasRel); bounded &&
					pLo >= 0 && pHi+int64(w) <= lim.Bytes && pHi+int64(w) <= top {
					a.Verdict = SharedInBounds
					return
				}
				a.Reason = "address " + why
				return
			}
			if _, exact := evalTidMasked(addr, 0); exact {
				// An exit or guard can exclude a lane only when its outcome
				// is known for that lane.
				cond, known := c.guardCond(inst.Predicate)
				lo, hi = 1<<62, -1<<62
			threads:
				for t := run.lo; t <= run.hi; t++ {
					for _, exit := range precedingExits {
						if taken, ok := exit.eval(t); ok && taken {
							continue threads
						}
					}
					if known {
						if run, ok := cond.eval(t); ok && !run {
							continue
						}
					}
					v, _ := evalTidMasked(addr, t)
					lo, hi = min(lo, v), max(hi, v)
				}
				if lo > hi { // no thread runs it
					lo, hi = 0, 0
				}
			}
			if lo >= 0 && hi+int64(w) <= lim.Bytes {
				a.Verdict = SharedInBounds
				return
			}
			if maxBytes == lim.Bytes {
				a.Reason = fmt.Sprintf("window offsets [%#x, %#x) reach outside [0, %#x)", lo, hi+int64(w), lim.Bytes)
			} else {
				a.Reason = fmt.Sprintf("window offsets [%#x, %#x) reach outside guaranteed size %#x (upper bound %#x)",
					lo, hi+int64(w), lim.Bytes, maxBytes)
			}
			if !all || !lanes || !f.reaches(b, i) {
				a.Reason += ", but the access is not shown to run in every thread"
				return
			}
			cond, ok := c.guardCond(inst.Predicate)
			if !ok {
				a.Reason += ", but its guard is not known"
				return
			}
			for t := min(exist, run.hi); t >= run.lo; t-- {
				l, h, ok := bounds(t)
				if !ok || l+int64(w) <= maxBytes || h >= top {
					continue
				}
				if run, ok := cond.eval(t); ok && run {
					a.Verdict, a.Thread, a.Offset, a.Reason = SharedOutOfBounds, int(t), l, ""
					return
				}
			}
			a.Reason += ", but not for a thread every launch has that runs it"
		})
	}
	return out, nil
}
