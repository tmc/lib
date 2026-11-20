package sass

import (
	"bytes"
	"errors"
	"fmt"
	"strings"

	host_elf "github.com/tmc/lib/nvidia/x/host/elf"
)

// A Clause is one part of a kernel's effect contract.
type Clause int

const (
	ClauseTarget    Clause = iota // the target the cubin was compiled for
	ClauseResources               // registers, static shared memory, local memory
	ClauseAlignment               // the alignment each pointer parameter needs
	ClauseAccess                  // what each pointer parameter is read or written through
	ClauseAsync                   // every asynchronous copy waited for before use
	ClauseWaits                   // every device-side wait ends: a deadline or a spin count
)

// Clauses lists every clause, in order.
var Clauses = []Clause{ClauseTarget, ClauseResources, ClauseAlignment, ClauseAccess, ClauseAsync, ClauseWaits}

func (c Clause) String() string {
	switch c {
	case ClauseTarget:
		return "target"
	case ClauseResources:
		return "resources"
	case ClauseAlignment:
		return "alignment"
	case ClauseAccess:
		return "access"
	case ClauseAsync:
		return "async"
	case ClauseWaits:
		return "waits"
	}
	return fmt.Sprintf("Clause(%d)", int(c))
}

// A Contract is what one kernel's cubin and SASS require of a launch. It
// is read from the instructions, not declared, and it is keyed by the
// SHA-256 of the cubin: a kernel with the same name and parameters in
// another cubin has another contract.
type Contract struct {
	Kernel      string
	CubinSHA256 [32]byte
	Target      Target // zero if [ReadTarget] failed; then Derived says why
	Layout      ParamLayout

	Registers   int // per thread, EIATTR_REGCOUNT
	SharedBytes int // static shared memory
	LocalOps    int // LDL and STL instructions: spills and local arrays

	// Effects are the kernel's global memory effects through its
	// parameters, or nil if extraction failed; then Err says why.
	// A *MissingWaitError is a race in the kernel, not a gap in the
	// analysis; an *UnprovedWaitError is a gap in the analysis.
	Effects *Effects
	Err     error

	// MaxGPR is the highest general register the instructions name, or -1.
	MaxGPR int

	// Waits are the kernel's device-side waits other than CTA-local
	// barriers ([CFG.Waits]). A kernel whose control flow graph cannot
	// be built has one unclassified wait saying why.
	Waits []Wait

	targetErr error
}

// Contract reads the contract of kernel from im and fn, the kernel's
// disassembly. It fails only if the cubin does not describe kernel; a
// kernel whose effects cannot be extracted has a contract whose
// [Contract.Derived] says which clauses are missing.
func (im *CubinImage) Contract(fn *Function, kernel string) (*Contract, error) {
	if fn == nil {
		return nil, fmt.Errorf("contract %s: no disassembly", kernel)
	}
	c := &Contract{Kernel: kernel, CubinSHA256: im.SHA256(), MaxGPR: -1}
	c.Target, c.targetErr = ReadTarget(bytes.NewReader(im.data))
	var err error
	if c.Layout, err = im.ParamLayout(kernel); err != nil {
		return nil, fmt.Errorf("contract %s: %w", kernel, err)
	}
	ks, err := host_elf.Kernels(im.file)
	if err != nil {
		return nil, fmt.Errorf("contract %s: %w", kernel, err)
	}
	threads := 0
	for _, k := range ks {
		if k.Name == kernel {
			c.Registers, c.SharedBytes = k.Registers, k.SharedBytes
			threads = maxThreadsX(k)
		}
	}
	for _, inst := range fn.Instructions {
		op, _, _ := strings.Cut(inst.Opcode, ".")
		if op == "LDL" || op == "STL" {
			c.LocalOps++
		}
		c.MaxGPR = max(c.MaxGPR, maxGPR(inst))
	}
	c.Effects, c.Err = extractEffects(fn, c.Layout, threads)
	if g, err := NewCFG(fn); err != nil {
		c.Waits = []Wait{{Function: fn.Name, Class: WaitUnclassified, Reason: err.Error()}}
	} else {
		for _, w := range g.Waits() {
			if w.Class != WaitLocal {
				c.Waits = append(c.Waits, w)
			}
		}
	}
	return c, nil
}

// maxThreadsX returns the bound the cubin puts on threadIdx.x, or 0.
func maxThreadsX(k host_elf.Kernel) int {
	if k.ReqNTID[0] > 0 {
		return k.ReqNTID[0]
	}
	if k.MaxNTID[0] > 0 {
		// blockDim.y and blockDim.z are at least 1, so blockDim.x is at
		// most the product.
		return k.MaxNTID[0] * max(k.MaxNTID[1], 1) * max(k.MaxNTID[2], 1)
	}
	return 0
}

// maxGPR returns the highest general register inst names, counting the
// whole run of registers a wide operand names, or -1.
func maxGPR(inst Instruction) int {
	n := -1
	if defs, uses, ok := DefsUses(inst); ok {
		for _, r := range append(defs, uses...) {
			if r.Class == GPR && !r.Sink() {
				n = max(n, r.Num)
			}
		}
		return n
	}
	for _, tok := range splitOperands(inst.Operands) {
		for _, f := range strings.FieldsFunc(tok, func(r rune) bool { return strings.ContainsRune("[]+- ,", r) }) {
			if r, ok := parseRegister(f); ok && r.Class == GPR && !r.Sink() {
				n = max(n, r.Num)
			}
		}
	}
	return n
}

// Derived reports whether clause cl of c was read from the instructions
// and, if not, why. Alignment and access are derived only when every
// global access resolves to a parameter or a module global: one access
// through a pointer loaded from memory leaves the parameter it came from
// unknown. Async is derived when extraction found every copy waited for
// before each shared read it may touch: a read proved apart from a copy in
// flight needs no wait, and one neither proved apart nor proved to overlap
// leaves the clause underived as unproved, not as a race.
// Waits is derived when no wait is unbounded or unclassified: an unbounded
// wait, like a missing copy wait, is a defect in the kernel, and the
// contract does not hold for it.
func (c *Contract) Derived(cl Clause) (bool, string) {
	switch cl {
	case ClauseTarget:
		switch {
		case c.targetErr != nil:
			return false, c.targetErr.Error()
		case c.Target.SM == 0:
			return false, "no target"
		}
		return true, ""
	case ClauseResources:
		switch {
		case c.Registers == 0:
			return false, "no EIATTR_REGCOUNT"
		case c.MaxGPR >= c.Registers:
			return false, fmt.Sprintf("instructions name R%d but the cubin records %d registers", c.MaxGPR, c.Registers)
		}
		return true, ""
	case ClauseAlignment, ClauseAccess:
		switch {
		case c.Err != nil:
			return false, c.Err.Error()
		case len(c.Effects.Unresolved) > 0:
			return false, fmt.Sprintf("%d global accesses resolve to no parameter", len(c.Effects.Unresolved))
		}
		return true, ""
	case ClauseAsync:
		var mw *MissingWaitError
		var uw *UnprovedWaitError
		switch {
		case errors.As(c.Err, &mw):
			return false, "missing wait: " + c.Err.Error()
		case errors.As(c.Err, &uw):
			return false, "async wait unproved: " + c.Err.Error()
		case c.Err != nil:
			return false, c.Err.Error()
		}
		return true, ""
	case ClauseWaits:
		var bad []Wait
		for _, w := range c.Waits {
			if w.Class == WaitUnbounded || w.Class == WaitUnclassified {
				bad = append(bad, w)
			}
		}
		if len(bad) > 0 {
			return false, (&WaitError{bad}).Error()
		}
		return true, ""
	}
	return false, "unknown clause"
}

// Complete reports whether every clause of c is derived.
func (c *Contract) Complete() bool {
	for _, cl := range Clauses {
		if ok, _ := c.Derived(cl); !ok {
			return false
		}
	}
	return true
}
