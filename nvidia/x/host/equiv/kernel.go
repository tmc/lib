package equiv

import (
	"fmt"
	"strings"
)

// A Role says how a kernel argument is used.
type Role int

const (
	In    Role = iota + 1 // pointer to a buffer of N elements that is only read
	Out                   // pointer to a buffer of N elements that is only written
	Count                 // the element count N
)

// An Arg is one argument of the launch contract shared by the reference
// and the candidate.
type Arg struct {
	Name      string
	Role      Role
	ElemBytes int // element size of an In or Out buffer
}

// A Contract is the input contract under which two kernels are compared.
//
// Every buffer holds N elements, is aligned as the Launch of each kernel
// says, does not wrap the address space and does not overlap another
// buffer. N ranges over [0, NMax] and is a multiple of NMultiple.
type Contract struct {
	Args      []Arg
	NMax      uint64 // largest element count; at most 1<<31 - 1
	NMultiple uint64 // N is a multiple of this; 0 or 1 means no constraint
}

// A Launch is how one kernel is launched: a one-dimensional grid of
// one-dimensional blocks.
type Launch struct {
	Block int // threads per block

	// ElemsPerBlock, if positive, launches ceil(N/ElemsPerBlock) blocks.
	// Otherwise Grid, if positive, launches that many blocks, and if Grid
	// is zero too, the grid is any size in [1, GridMax].
	ElemsPerBlock int
	Grid          uint64
	GridMax       uint64

	// Params maps each kernel parameter to the index of a contract
	// argument, or to -1 for a parameter the contract does not describe;
	// such a parameter may hold any value.
	Params []int

	// Align and Offset give each In and Out buffer's address modulo
	// Align: an address is Offset[i] past a multiple of Align. Align is
	// 256 (the CUDA allocation alignment) if zero; Offset entries
	// default to zero.
	Align  uint64
	Offset map[int]uint64 // contract argument index → byte offset
}

// A Thread names the values one thread of a launch sees. Kernel.Effect
// expresses a thread's accesses in terms of them.
type Thread struct {
	Prefix string // unique among the threads of one query

	CTAID, NCTAID, TID, NTID *Term // 32-bit x components; y and z are 0 (ids) and 1 (counts)

	// Iter is the 64-bit iteration of the kernel's loop the effect
	// describes. A kernel without a loop ignores it.
	Iter *Term

	Params []*Term // kernel parameter values, by parameter position

	// Load returns the n-byte little-endian value at a 64-bit address.
	Load func(addr *Term, n int) *Term
}

// An Effect is what one thread does: its guarded global memory accesses,
// plus obligations the front end needs discharged for the effect to be
// exact.
type Effect struct {
	Loads  []Access
	Stores []Access

	// Loop reports that the accesses are those of iteration Thread.Iter
	// of the kernel's one loop, and Guard includes "that iteration runs".
	Loop bool

	// Obligations must hold for every thread of the launch for the
	// effect to describe the kernel exactly.
	Obligations []Obligation

	// Unsupported, if non-empty, says why the effect is not exact. Any
	// verdict that depends on it is Unknown.
	Unsupported []string
}

// An Access is one guarded memory instruction of a thread.
type Access struct {
	Site      string // source position and instruction text
	Guard     *Term  // the access happens iff Guard holds
	Addr      *Term  // 64-bit address of lane 0
	ElemBytes int    // bytes per lane
	Lanes     int    // vector width
	Values    []*Term
}

// An Obligation is a formula the front end needs to be valid.
type Obligation struct {
	Name    string
	Formula *Term
}

// A Kernel is a kernel under a semantics: it gives the effect of one
// thread.
type Kernel interface {
	// Name names the kernel in reports.
	Name() string
	// Effect returns the effect of thread th, building terms with b.
	Effect(b *Builder, th *Thread) (*Effect, error)
}

func (c *Contract) validate() error {
	if c.NMax > 1<<31-1 {
		return fmt.Errorf("NMax %d exceeds 1<<31 - 1", c.NMax)
	}
	nc := 0
	for i, a := range c.Args {
		switch a.Role {
		case In, Out:
			if a.ElemBytes <= 0 {
				return fmt.Errorf("arg %d (%s): element size %d", i, a.Name, a.ElemBytes)
			}
		case Count:
			nc++
		default:
			return fmt.Errorf("arg %d (%s): bad role", i, a.Name)
		}
	}
	if nc != 1 {
		return fmt.Errorf("contract has %d count arguments, want 1", nc)
	}
	return nil
}

func (l *Launch) validate(c *Contract) error {
	if l.Block <= 0 || l.Block > 1024 {
		return fmt.Errorf("block size %d not in [1, 1024]", l.Block)
	}
	if l.ElemsPerBlock <= 0 && l.Grid == 0 && (l.GridMax == 0 || l.GridMax > 1<<31-1) {
		return fmt.Errorf("any-size grid needs GridMax in [1, 1<<31 - 1], got %d", l.GridMax)
	}
	seen := make(map[int]bool)
	for i, p := range l.Params {
		if p < -1 || p >= len(c.Args) {
			return fmt.Errorf("param %d maps to arg %d of %d", i, p, len(c.Args))
		}
		if p >= 0 {
			if seen[p] {
				return fmt.Errorf("arg %d mapped twice", p)
			}
			seen[p] = true
		}
	}
	for i := range c.Args {
		if !seen[i] {
			return fmt.Errorf("arg %d (%s) not mapped to a parameter", i, c.Args[i].Name)
		}
	}
	align := l.align()
	if align&(align-1) != 0 {
		return fmt.Errorf("alignment %d is not a power of two", align)
	}
	for i, off := range l.Offset {
		if off >= align {
			return fmt.Errorf("arg %d offset %d not below alignment %d", i, off, align)
		}
	}
	return nil
}

func (l *Launch) align() uint64 {
	if l.Align == 0 {
		return 256
	}
	return l.Align
}

// String formats l like "block 128, ceil(n/1024) blocks".
func (l *Launch) String() string {
	var s strings.Builder
	fmt.Fprintf(&s, "block %d, ", l.Block)
	switch {
	case l.ElemsPerBlock > 0:
		fmt.Fprintf(&s, "ceil(n/%d) blocks", l.ElemsPerBlock)
	case l.Grid > 0:
		fmt.Fprintf(&s, "%d blocks", l.Grid)
	default:
		fmt.Fprintf(&s, "any grid in [1, %d]", l.GridMax)
	}
	if len(l.Offset) > 0 {
		fmt.Fprintf(&s, ", offsets %v mod %d", l.Offset, l.align())
	}
	return s.String()
}
